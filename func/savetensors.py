import json
import os
import sys

import torch
from datasets import load_dataset
from fire import Fire
from safetensors.torch import save_file
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import CLIPImageProcessorFast, GPT2TokenizerFast

from data.data_handle import build_sample_tensors, longest_caption
from hyperparam import (
    ANNOTATIONS_FOLDER, FOLDER_DIFF, HF_NAMESPACE, NUM_DIFF_IMAGES, PROJECT_DIR, gen_dir_name, tensors_dir
)

VIS_MODEL_ID = "openai/clip-vit-base-patch32"
TXT_MODEL_ID = "openai-community/gpt2"
PAD_TOKEN = "<|pad|>"
IMAGE_TOKEN = "<|image|>"


def load_processors(vis_model_id=VIS_MODEL_ID, txt_model_id=TXT_MODEL_ID):
    image_processor = CLIPImageProcessorFast.from_pretrained(vis_model_id)
    tokenizer = GPT2TokenizerFast.from_pretrained(txt_model_id)
    tokenizer.add_special_tokens({'pad_token': PAD_TOKEN})
    tokenizer.add_tokens([IMAGE_TOKEN])
    return image_processor, tokenizer


class _BuildDataset(Dataset):
    def __init__(self, hf_dataset, tokenizer, image_processor, out_dir, gen_dir, num_gen, overwrite):
        self.data = hf_dataset
        self.tokenizer = tokenizer
        self.image_processor = image_processor
        self.out_dir = out_dir
        self.gen_dir = gen_dir
        self.num_gen = num_gen
        self.overwrite = overwrite

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]
        image_id = str(item['image_id'])
        out_path = os.path.join(self.out_dir, f"{image_id}.safetensors")
        if os.path.exists(out_path) and not self.overwrite:
            return 0
        gen_paths = None
        if self.gen_dir is not None:
            gen_paths = [os.path.join(self.gen_dir, f"{image_id}_{k}.jpg") for k in range(self.num_gen)]
            missing = [p for p in gen_paths if not os.path.exists(p)]
            if missing:
                print(f"[skip] {image_id}: {len(missing)} generated images missing (run func.gen first)")
                return -1
        tensors = build_sample_tensors(item, self.tokenizer, self.image_processor, gen_paths)
        save_file(tensors, out_path + ".tmp")
        os.replace(out_path + ".tmp", out_path)
        return 1


def build(dataset="flickr30k-karpathy", split="train", with_gen=None, num_gen=NUM_DIFF_IMAGES,
          num_workers=16, overwrite=False, start_index=0, end_index=None):
    with_gen = (split == "train") if with_gen is None else with_gen
    image_processor, tokenizer = load_processors()
    hf_dataset = load_dataset(f"{HF_NAMESPACE}/{dataset}", split=split)
    end_index = len(hf_dataset) if end_index is None else min(end_index, len(hf_dataset))
    hf_dataset = hf_dataset.select(range(start_index, end_index))
    out_dir = tensors_dir(dataset)
    os.makedirs(out_dir, exist_ok=True)
    gen_dir = os.path.join(FOLDER_DIFF, gen_dir_name(dataset)) if with_gen else None
    print(f"Building {dataset}/{split} [{start_index}:{end_index}] -> {out_dir} | gen targets: {gen_dir} (K={num_gen})")

    num_workers = 0 if 'debugpy' in sys.modules else num_workers
    loader = DataLoader(
        _BuildDataset(hf_dataset, tokenizer, image_processor, out_dir, gen_dir, num_gen, overwrite),
        batch_size=1, num_workers=num_workers, collate_fn=lambda x: x[0])
    stats = {1: 0, 0: 0, -1: 0}
    for status in tqdm(loader):
        stats[status] += 1
    print(f"written: {stats[1]} | already existed: {stats[0]} | skipped (missing gen images): {stats[-1]}")


def annotations(dataset="flickr30k-karpathy", splits=("test", "validation")):
    os.makedirs(ANNOTATIONS_FOLDER, exist_ok=True)
    splits = (splits,) if isinstance(splits, str) else splits
    for split in splits:
        hf_dataset = load_dataset(f"{HF_NAMESPACE}/{dataset}", split=split).remove_columns("image")
        images, annos = [], []
        for item in tqdm(hf_dataset, desc=f"annotations {split}"):
            image_id = int(item['image_id'])
            images.append({"id": image_id})
            for caption in item['captions']:
                annos.append({"image_id": image_id, "id": len(annos), "caption": caption.strip()})
        name = dataset if split == "test" else f"{dataset}-{split}"
        path = os.path.join(ANNOTATIONS_FOLDER, f"{name}.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"info": {}, "licenses": [], "type": "captions", "images": images, "annotations": annos}, f)
        print(f"Saved {len(images)} images / {len(annos)} captions to {path}")


def val_subset(dataset="flickr30k-karpathy", split="validation", val_len=100):
    image_processor, tokenizer = load_processors()
    hf_dataset = load_dataset(f"{HF_NAMESPACE}/{dataset}", split=split)
    stride = max(1, len(hf_dataset) // val_len)
    indices = list(range(0, len(hf_dataset), stride))[:val_len]
    image_ids, stacked = [], {}
    for idx in tqdm(indices, desc="val subset"):
        item = hf_dataset[idx]
        image_ids.append(str(item['image_id']))
        for key, value in build_sample_tensors(item, tokenizer, image_processor).items():
            stacked.setdefault(key, []).append(value)
    os.makedirs(PROJECT_DIR, exist_ok=True)
    base = os.path.join(PROJECT_DIR, f"{dataset}_val_{val_len}")
    with open(base + ".json", "w", encoding="utf-8") as f:
        json.dump(image_ids, f, indent=4)
    save_file({k: torch.stack(v).contiguous() for k, v in stacked.items()}, base + ".safetensors")
    with open(base + ".split", "w") as f:
        f.write(split)
    print(f"Saved {len(image_ids)} samples from {dataset}/{split} to {base}.(json|safetensors)")


def prompts(dataset="flickr30k-karpathy", split="train"):
    hf_dataset = load_dataset(f"{HF_NAMESPACE}/{dataset}", split=split).remove_columns("image")
    for item in hf_dataset.select(range(5)):
        print(item['image_id'], "|", longest_caption(item['captions']))


if __name__ == "__main__":
    Fire({"build": build, "annotations": annotations, "val_subset": val_subset, "prompts": prompts})
