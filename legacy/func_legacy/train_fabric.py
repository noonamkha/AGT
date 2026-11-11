from bdb import Breakpoint
from typing import List
import torch
from torch.utils.data import DataLoader, Dataset, Subset
from datasets import load_dataset
from transformers import (
    AutoProcessor,
    LlavaForConditionalGeneration,
    LlavaConfig,
    get_cosine_schedule_with_warmup,
    DataCollatorForSeq2Seq
)
from data.dataclass import ImageCaptioningDataset

from datetime import datetime
from peft import (
    LoraConfig,
    get_peft_model,
)
from func.random_seed import fix_seed
import torch.nn.functional as F
from logab import log_wrap
from fire import Fire
import os
import time
import sys
from data.data_handle import custom_collate_fn, ImageCaptioningDataset, preprocess
from hyperparam import *
from lightning.fabric import Fabric
torch.set_float32_matmul_precision('high')
def run_train_llava(
        is_diff=False, 
        is_avg=False,
        model_name="llava-test",
        scale=1,
        grad=True,
        # settings
        devices=[0],
        is_lora=True,
        epochs=1,
        batch_size=1,
        learning_rate=2e-4,
        weight_decay=0.01,
        accumulated_steps=32,
        lora_rank=64,
        lora_alpha=128,
        lora_dropout=0.05):
    print(f"dataset diff: {DATASET_DIFF} | is_diff: {is_diff} | is_avg {is_avg} | model_name {model_name}")
    model_id = "llava-hf/llava-1.5-7b-hf"
    fabric = Fabric(accelerator="cuda", devices=devices, precision='bf16-true',strategy="auto")
    fabric.launch()
    fix_seed(42)
    fabric.seed_everything(42)
    device = fabric.device

    config = LlavaConfig.from_pretrained(model_id, vision_feature_layer=-1)
    
    processor = AutoProcessor.from_pretrained(model_id)


    print("Loading dataset...")
    # Old dataset
    train_dataset = ImageCaptioningDataset( split="train", processor=processor)
    test_dataset = ImageCaptioningDataset(split="test", processor=processor)

    # # Dataset
    # train_dataset = load_dataset(f"namkha1032/{DATASET_COCO}", split="train")
    # train_dataset = train_dataset.map(partial(preprocess, split="train", processor=processor), batched=False)
    # test_dataset = load_dataset(f"namkha1032/{DATASET_COCO}", split="test")
    # test_dataset = test_dataset.map(partial(preprocess, split="test", processor=processor), batched=False)

    # print("Creating dataloader...")
    cpu_count = os.cpu_count() or 4
    num_workers = min(8, cpu_count)
    base_collator = DataCollatorForSeq2Seq(tokenizer=processor.tokenizer)
    train_loader = DataLoader(
        train_dataset, 
        shuffle=False, 
        batch_size=batch_size, 
        collate_fn=lambda x: custom_collate_fn(x, base_collator),
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=True if num_workers > 0 else False)
    test_loader = DataLoader(
        test_dataset, 
        shuffle=False, 
        batch_size=batch_size, 
        collate_fn=lambda x: custom_collate_fn(x, base_collator),
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=True if num_workers > 0 else False)


    print("Loading model...")
    with fabric.init_module():
        model = LlavaForConditionalGeneration.from_pretrained(
            model_id,
            config=config,
            # attn_implementation="flash_attention_2"
        )



    all_q = [f"vision_tower.vision_model.encoder.layers.{i}.self_attn.q_proj" for i in range(24)]
    all_k = [f"vision_tower.vision_model.encoder.layers.{i}.self_attn.k_proj" for i in range(24)]
    all_v = [f"vision_tower.vision_model.encoder.layers.{i}.self_attn.v_proj" for i in range(24)]
    all_o = [f"vision_tower.vision_model.encoder.layers.{i}.self_attn.out_proj" for i in range(24)]
    all_mlp = [f"vision_tower.vision_model.encoder.layers.{a}.mlp.fc{b}" for a in range(24) for b in range(1,3)]

    print("Loading lora...")
    for param in model.parameters():
        param.requires_grad = False
    if is_lora:
        lora_config = LoraConfig(
            r=lora_rank,
            target_modules= all_q + all_k + all_v + all_o + all_mlp,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout
        )
        model = get_peft_model(model, lora_config)
        model.print_trainable_parameters()
    else:
        for param in model.model.vision_tower.vision_model.encoder.layers[-1].mlp.fc1.parameters():
            param.requires_grad = True
        print("Trainable params:", sum(p.numel() for p in model.parameters() if p.requires_grad))
        pass

    print("Setup optimizer...")
    max_train_steps = epochs * len(train_loader) // accumulated_steps
    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()), 
        lr=learning_rate, 
        weight_decay=weight_decay,
        fused=True)
    scheduler = get_cosine_schedule_with_warmup(
        optimizer=optimizer,
        num_warmup_steps=int(0.03 * max_train_steps), # 3% Warmup
        num_training_steps=max_train_steps
    )
    print("fabric setup")
    model, optimizer = fabric.setup(model, optimizer)
    train_loader, test_loader = fabric.setup_dataloaders(train_loader, test_loader)
    model.mark_forward_method("generate")
    print("success")
    print("Starting training...")
    for epoch in range(epochs):
        llm_loss_list = []
        diff_loss_list = []
        for batch_idx, (batch_train, image_train_id, diff_values_train) in enumerate(train_loader):
            is_accumulating = (batch_idx + 1) % accumulated_steps != 0
            model.train()
            with fabric.no_backward_sync(model, enabled=is_accumulating):
                diff_loss = 0

                # Get diff loss
                if is_diff:
                    # diff_values_train = torch.tensor(diff_values_train, dtype=torch.bfloat16, device=accelerator.device)[:,:-1,:,:,:].flatten(start_dim=0, end_dim=1)
                    num_diff_images = diff_values_train.shape[1]
                    diff_values_train = diff_values_train.flatten(start_dim=0, end_dim=1)
                    if not is_lora:
                        diff_features = model.model.vision_tower(diff_values_train, output_hidden_states=False)
                        ori_features = model.model.vision_tower(batch_train['pixel_values'], output_hidden_states=False)
                    else:
                        ori_features = model.base_model.model.model.vision_tower(batch_train['pixel_values'], output_hidden_states=False)
                        if grad:
                            diff_features = model.base_model.model.model.vision_tower(diff_values_train, output_hidden_states=False)
                        else:
                            with torch.no_grad():
                                diff_features = model.base_model.model.model.vision_tower(diff_values_train, output_hidden_states=False)
                    diff_features = diff_features.last_hidden_state[:,1:,:]
                    ori_features = ori_features.last_hidden_state[:,1:,:]
                    if is_avg:
                        diff_features = diff_features.view(batch_size, num_diff_images, 576, 1024)
                        diff_features = diff_features.mean(dim=1)
                    else:
                        ori_features = torch.cat([item.unsqueeze(0).repeat(num_diff_images, 1, 1) for item in ori_features], dim=0)

                    diff_loss = F.mse_loss(ori_features, diff_features) / accumulated_steps
                    diff_loss_list.append(diff_loss.detach().item())
                
                # Get normal loss
                outputs = model(**batch_train, logits_to_keep=batch_train['labels'].shape[1])
                llm_loss = outputs.loss / accumulated_steps
                llm_loss_list.append(llm_loss.detach().item())

                # Calcualte total loss and backprop
                # scale=0.1 0.3 0.5
                loss = llm_loss + scale*diff_loss
                fabric.backward(loss)

            # Update weights
                
            if not is_accumulating:
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)

            # Print progress
            if batch_idx == 0 or ((batch_idx + 1) % (accumulated_steps/4) == 0):
                print(f"Batch: {batch_idx}/{len(train_loader)} | LLM loss: {llm_loss:.8f} | Diff loss: {diff_loss:.8f} | Total loss: {loss:.8f}")
            
            # Print eval
            if batch_idx == 0 or ((batch_idx + 1) % accumulated_steps == 0):
                model.eval()
                eval_loss_list = []
                eval_gen_list = []
                with torch.no_grad():
                    for test_idx, (batch_test, image_test_id, test_inputs_test) in enumerate(test_loader):
                        if test_idx >= 8:
                            break
                        outputs_test = model(**batch_test, logits_to_keep=batch_test['labels'].shape[1])
                        eval_loss = outputs_test.loss / accumulated_steps
                        eval_loss_list.append(eval_loss.detach().item())

                        
                        if (batch_idx == 0 or ((batch_idx + 1) % (accumulated_steps*2) == 0)) and test_idx < 4:
                            test_encoded = model.generate(**test_inputs_test, max_new_tokens=200)
                            test_result = processor.tokenizer.batch_decode(test_encoded, skip_special_tokens=True)
                            eval_gen_list.extend([text.replace('\n', '').strip() for text in test_result])
                        pass
                    print(f"Validation LLM loss: {sum(eval_loss_list) / len(eval_loss_list):.8f}")
                    if len(eval_gen_list) > 0:
                        print("\n".join(eval_gen_list[0:4]))

        epoch_llm_loss = 0 if len(llm_loss_list) == 0 else sum(llm_loss_list) / len(llm_loss_list)
        epoch_diff_loss = 0 if len(diff_loss_list) == 0 else sum(diff_loss_list) / len(diff_loss_list)
        epoch_total_loss = epoch_llm_loss + epoch_diff_loss
        print(f"Epoch {epoch+1}/{epochs} | Epoch llm loss: {epoch_llm_loss:.8f} | Epoch diff loss: {epoch_diff_loss:.8f} | Epoch total loss: {epoch_total_loss:.8f}")

        if fabric.global_rank == 0:
            print("Saving checkpoint...")
            unwrapped_model = model.module
            unwrapped_model.save_pretrained(os.path.join(CHECKPOINTS_FOLDER,model_name, f"epoch_{epoch}"))

    print("Finish training")

if __name__ == "__main__":
    with log_wrap():
        Fire(run_train_llava)