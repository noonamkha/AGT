import torch
from torch.utils.data import DataLoader
from datasets import load_dataset
from transformers import (
    AutoProcessor,
    LlavaForConditionalGeneration,
    LlavaConfig,
    get_cosine_schedule_with_warmup,
    DataCollatorForSeq2Seq,
    AutoModel,
    set_seed,
    CLIPVisionModel,
    CLIPProcessor,
    CLIPImageProcessorFast
)
import copy

from datetime import datetime
from peft import (
    LoraConfig,
    get_peft_model,
)
from func.random_seed import fix_seed
import torch.nn.functional as F
import torch.nn as nn
from logab import log_wrap
from fire import Fire
import os
import time
import sys
from data.data_handle import ImageSynDataset, collate_fn_image_syn
from hyperparam import *
from lightning.fabric import Fabric
from functools import partial
import math
from models.custom import CustomCLIPVisionModel

# from models.llava_custom import CustomLlavaForConditionalGeneration

os.environ["TOKENIZERS_PARALLELISM"] = "false"
torch.set_float32_matmul_precision('high')
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

def run_train_enc(
        batch_size = 2,
        dataset="coco-mini-15k",
        training_mode="ema", # ema / freeze / mix_grad / stop_grad
        finetune_mode="lora", # lora / mylayer
        learning_rate=2e-4,
        weight_decay=0.01,
        encoder_range = (0,24),
        lora_rank=64,
        lora_alpha=128,
        lora_dropout=0.05,
        epochs=1
):
    for name, value in locals().items():
        print(f"{name}: {value}")
    fabric = Fabric(accelerator="cuda", devices=[0], precision='bf16-true',strategy="auto")
    fabric.launch()
    set_seed(42)
    fabric.seed_everything(42)
    model_id = "llava-hf/llava-1.5-7b-hf"
    config = LlavaConfig.from_pretrained(model_id)
    
    processor=CLIPImageProcessorFast.from_pretrained("openai/clip-vit-large-patch14-336")
    train_dataset = ImageSynDataset(dataset=f"namkha1032/{dataset}", split="train")

    
    if 'debugpy' in sys.modules:
        num_workers = 0
    else:
        num_workers = 2
    print(f'Num workers: {num_workers}')
    train_loader = DataLoader(
        train_dataset, 
        shuffle=False, 
        batch_size=batch_size, 
        num_workers=num_workers,
        collate_fn=lambda x: collate_fn_image_syn(x, processor),
        prefetch_factor=4 if num_workers > 0 else None,
        pin_memory=True,
        persistent_workers=True if num_workers > 0 else False)
    # train_loader = DataLoader(
    #     train_dataset, 
    #     shuffle=False, 
    #     batch_size=batch_size, 
    #     collate_fn=lambda x: collate_fn_image_cap(x, processor),
    #     num_workers=num_workers,
    #     prefetch_factor=4 if num_workers > 0 else None,
    #     pin_memory=True,
    #     persistent_workers=True if num_workers > 0 else False)
    encoder_range = range(encoder_range[0], encoder_range[1])
    all_q = [f"vision_model.encoder.layers.{i}.self_attn.q_proj" for i in encoder_range]
    all_k = [f"vision_model.encoder.layers.{i}.self_attn.k_proj" for i in encoder_range]
    all_v = [f"vision_model.encoder.layers.{i}.self_attn.v_proj" for i in encoder_range]
    all_o = [f"vision_model.encoder.layers.{i}.self_attn.out_proj" for i in encoder_range]
    all_mlp = [f"vision_model.encoder.layers.{a}.mlp.fc{b}" for a in encoder_range for b in range(1,3)]

    with fabric.init_module():
        # model = CLIPVisionModel.from_pretrained("openai/clip-vit-large-patch14-336")
        model = CustomCLIPVisionModel.from_pretrained("openai/clip-vit-large-patch14-336")
        for param in model.parameters():
            param.requires_grad = False
        if finetune_mode == "lora":
            trainable = all_q + all_k + all_v + all_o + all_mlp
            lora_config = LoraConfig(
                r=lora_rank,
                target_modules= trainable,
                lora_alpha=lora_alpha,
                lora_dropout=lora_dropout
            ) 
            model = get_peft_model(model, lora_config)
            model.print_trainable_parameters()
        elif finetune_mode == "mylayer":
            pass
        
        if training_mode == "ema":
            model.add_adapter("ema", lora_config)
            all_params = dict(model.named_parameters())
            for name, param in all_params.items():
                if "lora" in name and "ema" in name:
                    param.data.copy_(all_params[name.replace("ema", "default")].data)
                    param.requires_grad = False
    max_train_steps=len(train_loader)

    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()), 
        lr=learning_rate, 
        weight_decay=weight_decay,
        fused=True)
    print("fabric setup")
    model, optimizer = fabric.setup(model, optimizer)
    train_loader = fabric.setup_dataloaders(train_loader)
    
    scheduler = get_cosine_schedule_with_warmup(
        optimizer=optimizer,
        num_warmup_steps=int(0.03 * max_train_steps),
        num_training_steps=max_train_steps
    )
    
    for epoch in range(epochs):
        llm_loss_list = []
        diff_loss_list = []
        for batch_idx, (batch_train, image_train_id, diff_values_train) in enumerate(train_loader):
            pass

if __name__ == "__main__":
    with log_wrap():
        Fire(run_train_enc)
