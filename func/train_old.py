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
    set_seed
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
from data.data_handle import custom_collate_fn, ImageCaptioningDataset, preprocess
from hyperparam import *
from lightning.fabric import Fabric
from functools import partial
import math

os.environ["TOKENIZERS_PARALLELISM"] = "false"
torch.set_float32_matmul_precision('high')
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

def update_ema_adapter(model, step, total_steps, base_tau=0.996):
    """
    Updates the 'ema' adapter weights based on the 'default' adapter.
    """
    tau = 1 - (1 - base_tau) * (math.cos(math.pi * step / total_steps) + 1) / 2
    with torch.no_grad():
        # Get all parameters
        all_params = dict(model.named_parameters())
        
        # Iterate over the student keys (default adapter)
        for key, student_param in all_params.items():
            if "lora" in key and "default" in key:
                # Construct the corresponding teacher key
                teacher_key = key.replace("default", "ema")
                
                if teacher_key in all_params:
                    teacher_param = all_params[teacher_key]
                    
                    # EMA Update: teacher = alpha * teacher + (1-alpha) * student
                    teacher_param.data.mul_(tau).add_(
                        student_param.data, alpha=(1 - tau)
                    )



def run_train_llava(
        is_diff=False, 
        model_name="llava-test",
        scale=1,
        proj=False,
        training_mode="ema", # ema / freeze / mix_grad / stop_grad
        feature_mode="full", # full / cls / pool
        is_avg=False,
        norm=True,
        loss_fn="mse",
        encoder_range = [0,24],
        # settings
        devices=[0],
        is_lora=True,
        epochs=1,
        batch_size=2,
        effective_batch_size = 32,
        learning_rate=2e-4,
        weight_decay=0.01,
        lora_rank=64,
        lora_alpha=128,
        lora_dropout=0.05):
    model_id = "llava-hf/llava-1.5-7b-hf"
    accumulated_steps= effective_batch_size // batch_size
    for name, value in locals().items():
        print(f"{name}: {value}")
    encoder_range = range(encoder_range[0], encoder_range[1])
    print("----------------------------------------------")
    fabric = Fabric(accelerator="cuda", devices=devices, precision='bf16-true',strategy="auto")
    fabric.launch()
    # fix_seed(42)
    set_seed(42)
    fabric.seed_everything(42)
    device = fabric.device

    config = LlavaConfig.from_pretrained(model_id)
    
    processor = AutoProcessor.from_pretrained(model_id, use_fast=True)


    print("Loading dataset...")
    # Old dataset
    train_dataset = ImageCaptioningDataset(dataset="namkha1032/coco-mini-15k", split="train", processor=processor)
    test_dataset = ImageCaptioningDataset(dataset="namkha1032/coco-mini-15k", split="test", processor=processor)
    print("load successfully")
    # # Dataset
    # train_dataset = load_dataset(f"namkha1032/{DATASET_COCO}", split="train")
    # train_dataset = train_dataset.map(partial(preprocess, split="train", processor=processor), batched=False)
    # test_dataset = load_dataset(f"namkha1032/{DATASET_COCO}", split="test")
    # test_dataset = test_dataset.map(partial(preprocess, split="test", processor=processor), batched=False)
    # sys.exit()
    # print("Creating dataloader...")
    base_collator = DataCollatorForSeq2Seq(tokenizer=processor.tokenizer)
    if 'debugpy' in sys.modules:
        num_workers = 0
    else:
        num_workers = 2
    print(f'Num workers: {num_workers}')
    train_loader = DataLoader(
        train_dataset, 
        shuffle=False, 
        batch_size=batch_size, 
        collate_fn=lambda x: custom_collate_fn(x, base_collator),
        num_workers=num_workers,
        prefetch_factor=4 if num_workers > 0 else None,
        pin_memory=True,
        persistent_workers=True if num_workers > 0 else False)
    test_loader = DataLoader(
        test_dataset, 
        shuffle=False, 
        batch_size=batch_size, 
        collate_fn=lambda x: custom_collate_fn(x, base_collator),
        num_workers=num_workers,
        prefetch_factor=4 if num_workers > 0 else None,
        pin_memory=True,
        persistent_workers=True if num_workers > 0 else False)


    print("Loading model...")
    with fabric.init_module():
        model = LlavaForConditionalGeneration.from_pretrained(
            model_id,
            config=config
        )

        # vision encoder
        all_q = [f"vision_tower.vision_model.encoder.layers.{i}.self_attn.q_proj" for i in encoder_range]
        all_k = [f"vision_tower.vision_model.encoder.layers.{i}.self_attn.k_proj" for i in encoder_range]
        all_v = [f"vision_tower.vision_model.encoder.layers.{i}.self_attn.v_proj" for i in encoder_range]
        all_o = [f"vision_tower.vision_model.encoder.layers.{i}.self_attn.out_proj" for i in encoder_range]
        all_mlp = [f"vision_tower.vision_model.encoder.layers.{a}.mlp.fc{b}" for a in encoder_range for b in range(1,3)]

        # LLM
        llm_all_q = [f"language_model.layers.{i}.self_attn.q_proj" for i in range(32)]
        llm_all_k = [f"language_model.layers.{i}.self_attn.k_proj" for i in range(32)]
        llm_all_v = [f"language_model.layers.{i}.self_attn.v_proj" for i in range(32)]
        llm_all_o = [f"language_model.layers.{i}.self_attn.o_proj" for i in range(32)]
        llm_all_gate = [f"language_model.layers.{i}.mlp.gate_proj" for i in range(32)]
        llm_all_up = [f"language_model.layers.{i}.mlp.up_proj" for i in range(32)]
        llm_all_down = [f"language_model.layers.{i}.mlp.down_proj" for i in range(32)]
        projector = [f"multi_modal_projector.linear_{a}" for a in range(1,3)]
        

        print("Loading lora...")
        for param in model.parameters():
            param.requires_grad = False

        if is_lora:
            lora_config = LoraConfig(
                r=lora_rank,
                target_modules= all_q + all_k + all_v + all_o + all_mlp,
                lora_alpha=lora_alpha,
                lora_dropout=lora_dropout
            ) if is_diff else LoraConfig(
                r=lora_rank,
                target_modules= llm_all_q + llm_all_k + llm_all_v + llm_all_o + llm_all_gate + llm_all_up + llm_all_down + projector,
                lora_alpha=lora_alpha,
                lora_dropout=lora_dropout
            )
            model = get_peft_model(model, lora_config)
            model.print_trainable_parameters()
        else:
            for param in model.multi_modal_projector.parameters():
                param.requires_grad = True
            print("Trainable params:", sum(p.numel() for p in model.parameters() if p.requires_grad))
            pass

        # if freeze:
        #     freeze_vision = copy.deepcopy(model.vision_tower)
        #     for param in freeze_vision.parameters():
        #         freeze_vision.requires_grad = False

        if training_mode == "ema":
            model.add_adapter("ema", lora_config)
            all_params = dict(model.named_parameters())
            for name, param in all_params.items():
                if "lora" in name and "ema" in name:
                    param.data.copy_(all_params[name.replace("ema", "default")].data)
                    param.requires_grad = False

    print("Setup optimizer...")
    max_train_steps = epochs * len(train_loader) // accumulated_steps
    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()), 
        lr=learning_rate, 
        weight_decay=weight_decay,
        fused=True)
    scheduler = get_cosine_schedule_with_warmup(
        optimizer=optimizer,
        num_warmup_steps=int(0.03 * max_train_steps),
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
            if batch_idx > 0:
                break
            start_time = time.perf_counter()
            is_accumulating = (batch_idx + 1) % accumulated_steps != 0
            model.train()
            model.set_adapter("default")
            with fabric.no_backward_sync(model, enabled=is_accumulating):
                diff_loss = 0

                # Get diff loss
                if is_diff:
                    # diff_values_train = torch.tensor(diff_values_train, dtype=torch.bfloat16, device=accelerator.device)[:,:-1,:,:,:].flatten(start_dim=0, end_dim=1)
                    # num_diff_images = diff_values_train.shape[1]
                    diff_values_train = diff_values_train.flatten(start_dim=0, end_dim=1)
                    # 1. CHOOSE PROJECTION OR NOT
                    if proj:
                        diff_features = model.get_image_features(diff_values_train)
                        ori_features = model.get_image_features(batch_train['pixel_values'])
                        diff_features = torch.stack(diff_features)
                        ori_features = torch.stack(ori_features)
                    else:
                        ori_features = model.vision_tower(batch_train['pixel_values'], output_hidden_states=False)
                        if training_mode == "ema":
                            model.set_adapter("ema")
                            with torch.no_grad():
                                diff_features = model.vision_tower(diff_values_train, output_hidden_states=False)
                            model.set_adapter("default")
                        elif training_mode == "freeze":
                            with torch.no_grad(), model.disable_adapter():
                                diff_features = model.vision_tower(diff_values_train, output_hidden_states=False)
                        elif training_mode == "mix_grad":
                            diff_features = model.vision_tower(diff_values_train, output_hidden_states=False)
                        elif training_mode == "stop_grad":
                            with torch.no_grad():
                                diff_features = model.vision_tower(diff_values_train, output_hidden_states=False)
                            
                        ori_features = ori_features.last_hidden_state
                        diff_features = diff_features.last_hidden_state
                    # 2. CHOOSE FEATURE SELECTION STRATEGY
                    if feature_mode == "cls":    
                        ori_features = ori_features[:,0,:]
                        diff_features = diff_features[:,0,:]
                    elif feature_mode == "pool":
                        ori_features = ori_features[:,1:,:].mean(dim=-2)
                        diff_features = diff_features[:,1:,:].mean(dim=-2)
                    elif feature_mode == "full":
                        ori_features = ori_features[:,1:,:]
                        diff_features = diff_features[:,1:,:]

                    # CONSIDER: norm first (step 4) or avg first (step 3)

                    # 3. CHOOSE AVG FIRST OR LOSS FIRST 
                    if is_avg:
                        diff_features = diff_features.view(batch_size, NUM_DIFF_IMAGES, *diff_features.shape[1:])
                        diff_features = diff_features.mean(dim=1)
                    else:
                        ori_features = ori_features.repeat_interleave(NUM_DIFF_IMAGES, dim=0) 
                    
                    # 4. CHOOSE IF NORM OR NOT
                    if norm:
                        ori_features = F.normalize(ori_features, dim=-1)
                        diff_features = F.normalize(diff_features, dim=-1)
                    
                    # 5. CHOOSE MSE OR SIM
                    if loss_fn=="mse":
                        diff_loss = F.mse_loss(ori_features, diff_features) / accumulated_steps
                    else:
                        diff_loss = (2 - 2*F.cosine_similarity(ori_features, diff_features, dim=-1).mean()) / accumulated_steps

                    diff_loss_list.append(diff_loss.detach().item())
                
                # Get normal loss
                outputs = model(**batch_train, logits_to_keep=batch_train['labels'].shape[1])
                llm_loss = outputs.loss / accumulated_steps
                llm_loss_list.append(llm_loss.detach().item())

                # Calcualte total loss and backprop
                # scale=0.1 0.3 0.5
                loss = (1-scale)*llm_loss + scale*diff_loss
                fabric.backward(loss)

            # Update weights
                
            if not is_accumulating:
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                update_ema_adapter(model, step=batch_idx, total_steps=len(train_loader))
                

            # Print progress
            end_time = time.perf_counter()
            exetime = end_time - start_time
            if batch_idx == 0 or ((batch_idx + 1) % (accumulated_steps/4) == 0):
                print(f"{exetime:.4f} Batch: {batch_idx}/{len(train_loader)} | LLM loss: {llm_loss:.8f} | Diff loss: {diff_loss:.8f} | Total loss: {loss:.8f}")
            
            # Print eval
            if batch_idx == 0 or ((batch_idx + 1) % (accumulated_steps*4) == 0):
                model.eval()
                eval_loss_list = []
                eval_gen_list = []
                with torch.inference_mode():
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
            unwrapped_model.save_pretrained(os.path.join(CHECKPOINTS_FOLDER,model_name, f"epoch_{epoch}"), selected_adapters =['default'])

    print("Finish training")

if __name__ == "__main__":
    with log_wrap():
        Fire(run_train_llava)