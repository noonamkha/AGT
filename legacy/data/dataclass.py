import os


from typing import List
import torch
from torch.utils.data import DataLoader, Dataset, Subset
from accelerate import Accelerator
from datasets import load_dataset
from transformers import (
    AutoProcessor,
    DeepseekVLHybridForConditionalGeneration,
    DeepseekVLHybridImageProcessor
)
import random
from peft import (
    LoraConfig,
    get_peft_model,
)
from PIL import Image
from tqdm.auto import tqdm
from typing import Dict, Any
from functools import partial
from func.random_seed import fix_seed
import torch.nn.functional as F
# ----------------------------
# Config
# ----------------------------
MODEL_ID = "deepseek-community/deepseek-vl-7b-chat"
DATASET_ID = "namkha1032/coco-mini"
OUTPUT_DIR = ".models_saved/deepseek-base"
BATCH_SIZE = 2
EPOCHS = 2
LR = 2e-4
MAX_TOKENS = 512
MAX_TARGET_LEN = 64
FP16 = True
LORA_R = 8
LORA_ALPHA = 16
LORA_DROPOUT = 0.1
VISION_OVERRIDE = None  # e.g. "siglip" if auto-detection fails
SEED = 42
DEVICE = "cuda:0"
GROUNDTRUTH_LENGTH=64
IMAGE_FOLDER = "/hpcfs/users/a1956473/data/coco-diff"


class ImageCaptioningDataset(Dataset):
    """
    PyTorch Dataset wrapping the 'namkha1032/coco-mini' dataset
    for image captioning fine-tuning of DeepSeek-VL (or any vision-language model).

    Each item returns a dictionary of tensors compatible with the model forward() call:
        {
            "input_ids": tensor,
            "attention_mask": tensor,
            "labels": tensor,
            "pixel_values": tensor (if used by model),
        }
    """

    def __init__(self, dataset_name, split: str, processor, is_diff = False):
        super().__init__()
        self.dataset = load_dataset(f"namkha1032/{dataset_name}", split=split)
        self.is_diff = is_diff
        self.split = split
        self.processor = processor
    def __len__(self):
        return len(self.dataset)


    def __getitem__(self, idx: int) -> Dict[str, Any]:

        item = self.dataset[idx]
        image = item["image"]
        caption = f"{item['captions'].strip()}{self.processor.tokenizer.eos_token}"
        
        prompt = "Write a short caption for this image."
        # Create chat-style prompt for DeepSeek-VL
        question = [
            {
                "role":"user",
                "content":[
                    {
                        "type":"text",
                        "text": prompt
                    },
                    {
                        "type":"image",
                        "image": image
                    }
                ]
            },
        ]
        answer = [
            {
                "role": "assistant",
                "content":[
                    {
                        "type":"text",
                        "text": caption
                    }
                ]
            }
        ]

        inputs = self.processor.apply_chat_template(
            conversation=question + answer,
            add_generation_prompt=False,
            add_special_tokens=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
            padding="max_length",
            max_length=701,
            truncation=True
        )
        labels = self.processor.tokenizer(
            caption, 
            return_tensors="pt",
            add_special_tokens=False,
            padding="max_length",
            max_length=100,
            truncation=True
        )

        inputs["labels"] = labels['input_ids']
        inputs = {k: v.squeeze(0) for k, v in inputs.items()}
        inputs['input_ids'] = inputs['input_ids'][:-1]
        inputs['attention_mask'] = inputs['attention_mask'][:-1]
        inputs["labels"][inputs["labels"] == self.processor.tokenizer.pad_token_id] = -100

        test_inputs = 0
        if self.split == "test":
            test_inputs = self.processor.apply_chat_template(
                question,
                add_generation_prompt=True,
                tokenize=True,
                return_dict=True,
                return_tensors="pt",
                padding="max_length",
                add_special_tokens=True,
                max_length=700,
                truncation=True
            )
            test_inputs = {k: v.squeeze(0) for k, v in test_inputs.items()}


        diff_values = 0
        if self.is_diff and self.split == "train":
            sample_path = os.path.join(IMAGE_FOLDER, str(item['id']))
            image_paths = [
                os.path.join(sample_path, f)
                for f in os.listdir(sample_path)
                if f.lower().endswith((".jpg", ".jpeg", ".png", ".bmp"))
            ]
            images = [Image.open(p).convert("RGB") for p in image_paths]
            imgs_tensors = self.processor.image_processor(images=images, return_tensors="pt")
            diff_values = imgs_tensors['pixel_values']

        return inputs, str(item['id']), diff_values, test_inputs

