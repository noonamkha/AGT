from bdb import Breakpoint
from typing import List
import torch
from torch.utils.data import DataLoader, Dataset, Subset
from transformers import (
    AutoProcessor,
    LlavaForConditionalGeneration,
    LlavaConfig,
    DataCollatorForSeq2Seq,
    set_seed
)
import random

from peft import (
    LoraConfig,
    get_peft_model,
    PeftModel
)
from PIL import Image
from tqdm.auto import tqdm
from typing import Dict, Any
from functools import partial
from func.random_seed import fix_seed
import torch.nn.functional as F
from logab import log_wrap
from fire import Fire
import os
import time
import sys
from data.data_handle import ImageCaptioningDataset, collate_fn_image_cap
from hyperparam import *
import json
from lightning.fabric import Fabric
from safetensors.torch import load_file, load_model
from models.custom import CustomLlavaForConditionalGeneration



os.environ["TOKENIZERS_PARALLELISM"] = "false"
torch.set_float32_matmul_precision('high')
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

def run_test_llava(
        model_name="",
        epoch="epoch_0",
        batch_size=32,
        dataset="coco-karpathy",
        devices=[0]):
    pass
    # fix_seed()
    model_id = "llava-hf/llava-1.5-7b-hf"
    for name, value in locals().items():
        print(f"{name}: {value}")

    fabric = Fabric(accelerator="cuda", devices=devices, precision='bf16-true',strategy="auto")
    fabric.launch()
    # fix_seed(42)
    set_seed(42)
    fabric.seed_everything(42)
    # Start Debugging tools
    # End Debugging tools

    

    config = LlavaConfig.from_pretrained("llava-hf/llava-1.5-7b-hf" if model_name == "" else os.path.join(CHECKPOINTS_FOLDER, model_name, epoch))
    # config = LlavaConfig.from_pretrained(model_id)
    processor = AutoProcessor.from_pretrained(model_id)
    is_lora = os.path.isfile(os.path.join(CHECKPOINTS_FOLDER, model_name, epoch, "adapter_config.json"))
    with fabric.init_module():
        model = LlavaForConditionalGeneration.from_pretrained(
            model_id,
            config=config
        ) if is_lora else CustomLlavaForConditionalGeneration.from_pretrained(
            model_id,
            config=config
        )
        if model_name != "":
            model_path = os.path.join(CHECKPOINTS_FOLDER, model_name, epoch)
            if is_lora:
                model = PeftModel.from_pretrained(model, os.path.join(CHECKPOINTS_FOLDER, model_name, epoch))
            else:
                load_model(model.mylayer, f"{model_path}/mylayer.safetensors")
                # model.mylayer.load_state_dict(load_file(f"{model_path}/mylayer.safetensors"))
                pass
        

    
    # train_dataset = ImageCaptioningDataset( split="train", processor=processor)
    test_dataset = ImageCaptioningDataset(dataset=f"namkha1032/{dataset}", split="test")
    # test_dataset = load_dataset(f"namkha1032/{DATASET_COCO}", split="test")
    # test_dataset = test_dataset.map(partial(preprocess, split="test", processor=processor), batched=False)
    if 'debugpy' in sys.modules:
        num_workers = 0
    else:
        num_workers = 2
    test_loader = DataLoader(
        test_dataset, 
        shuffle=False, 
        batch_size=batch_size, 
        collate_fn=lambda x: collate_fn_image_cap(x, processor),
        num_workers=num_workers,
        prefetch_factor=4 if num_workers > 0 else None,
        pin_memory=True,
        persistent_workers=True if num_workers > 0 else False)

    model = fabric.setup(model)
    test_loader = fabric.setup_dataloaders(test_loader)
    model.mark_forward_method("generate")

    gen_list = []
    model.eval()
    with torch.inference_mode():
        for test_idx, (image_ids, batch_test, inputs_test) in enumerate(test_loader):
            start_time = time.perf_counter()
            test_encoded = model.generate(**inputs_test, max_new_tokens=200)
            test_result = processor.tokenizer.batch_decode(test_encoded, skip_special_tokens=True)
            # eval_gen_list.extend([text.replace('USER:  \nWrite a short caption for this image. ASSISTANT:', '').strip() for text in test_result])
            new_result = [{
                    "image_id": int(img),
                    "caption": text.replace('USER:  \nProvide a short caption for this image. ASSISTANT:', '').replace('\n', '').strip()
                } for img, text in zip(image_ids, test_result)
            ]
            gen_list.extend(new_result)
            end_time = time.perf_counter()
            exetime = end_time - start_time
            print(f"{exetime:.4f} {test_idx}/{len(test_loader)}: {new_result[0]['caption']}")
    
    with open(os.path.join(RESULT_FOLDER, f"{dataset}-{model_name}-{epoch}.json"), "w") as f:
        json.dump(gen_list, f, indent=4)
    print("finish testing")

if __name__ == "__main__":
    with log_wrap():
        Fire(run_test_llava)
