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
    DataCollatorWithPadding,
    DataCollatorForSeq2Seq
)
from data.dataclass import ImageCaptioningDataset
import random

from datetime import datetime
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
from logab import log_wrap
from fire import Fire
import os
import time
import sys
from data.data_handle import preprocess, custom_collate_fn, ImageCaptioningDataset
from hyperparam import *
# import trackio
# ----------------------------
# Config
# ----------------------------
def run_train_llava(
        is_diff=True, 
        is_avg=False,
        model_name="llava-base",
        is_lora=True,
        device="cuda:0"):
    fix_seed()
    # accelerator = Accelerator(mixed_precision="bf16")

    # if accelerator.is_main_process:
    #     trackio.init(
    #         project="vlm-diff",
    #         name=f"{model_name} {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
    #     )
    #     print("init trackio success")
    # End Debugging tools
    print(f"dataset diff: {DATASET_DIFF} | is_diff: {is_diff} | is_avg {is_avg} | model_name {model_name}")

    

    # if os.path.exists(LLAVA_MODEL_CONFIG_FOLDER):
    #     config = LlavaConfig.from_pretrained(LLAVA_MODEL_CONFIG_FOLDER)
    # else:
    #     config = LlavaConfig.from_pretrained(MODEL_ID, vision_feature_layer=-1)
    #     config.save_pretrained(LLAVA_MODEL_CONFIG_FOLDER)
    config = LlavaConfig.from_pretrained(MODEL_ID, vision_feature_layer=-1)
    
    processor = AutoProcessor.from_pretrained(MODEL_ID)


    print("Loading dataset...")
    # Old dataset
    train_dataset = ImageCaptioningDataset( split="train", processor=processor)
    test_dataset = ImageCaptioningDataset(split="test", processor=processor)

    # # Dataset
    # train_dataset = load_dataset(f"namkha1032/{DATASET_COCO}", split="train")
    # train_dataset = train_dataset.map(partial(preprocess, split="train", processor=processor), batched=False)
    # test_dataset = load_dataset(f"namkha1032/{DATASET_COCO}", split="test")
    # test_dataset = test_dataset.map(partial(preprocess, split="test", processor=processor), batched=False)

    print("Creating dataloader...")
    base_collator = DataCollatorForSeq2Seq(tokenizer=processor.tokenizer)
    train_loader = DataLoader(train_dataset, shuffle=False, batch_size=BATCH_SIZE, collate_fn=lambda x: custom_collate_fn(x, base_collator, device=device))
    test_loader = DataLoader(test_dataset, shuffle=False, batch_size=BATCH_SIZE, collate_fn=lambda x: custom_collate_fn(x, base_collator, device=device))

    # sys.exit()
    # Load models
    # accelerator.print("Loading model and processor...")

    print("Loading model...")
    model = LlavaForConditionalGeneration.from_pretrained(
        MODEL_ID,
        config=config,
        dtype=torch.bfloat16,
        device_map=device,
    )



    all_q = [f"vision_tower.vision_model.encoder.layers.{i}.self_attn.q_proj" for i in range(24)]
    all_k = [f"vision_tower.vision_model.encoder.layers.{i}.self_attn.k_proj" for i in range(24)]
    all_v = [f"vision_tower.vision_model.encoder.layers.{i}.self_attn.v_proj" for i in range(24)]
    all_o = [f"vision_tower.vision_model.encoder.layers.{i}.self_attn.out_proj" for i in range(24)]
    all_mlp = [f"vision_tower.vision_model.encoder.layers.{a}.mlp.fc{b}" for a in range(24) for b in range(1,3)]

    print("Loading lora...")
    lora_config = LoraConfig(
        r=64,
        target_modules= all_q + all_k + all_v + all_o + all_mlp,
        lora_alpha=128,
        lora_dropout=0.05,
        # bias="none",
        # task_type="CAUSAL_LM",
    )
    for param in model.parameters():
            param.requires_grad = False
    if is_lora:
        model = get_peft_model(model, lora_config)
        model.print_trainable_parameters()
    else:
        for param in model.vision_tower.vision_model.encoder.layers.parameters():
                param.requires_grad = True
        print("Trainable params:", sum(p.numel() for p in model.parameters() if p.requires_grad))
        pass

    print("Setup optimizer...")
    max_train_steps = EPOCHS * len(train_loader) // ACCUMULATED_STEPS

    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = get_cosine_schedule_with_warmup(
        optimizer=optimizer,
        num_warmup_steps=int(0.03 * max_train_steps), # 3% Warmup
        num_training_steps=max_train_steps
    )

    print("Starting training...")
    for epoch in range(EPOCHS):
        llm_loss_list = []
        diff_loss_list = []
        for batch_idx, (batch_train, image_train_id, diff_values_train) in enumerate(train_loader):
            model.train()
            # batch_train = {k: v.to(device=DEVICE, dtype=torch.bfloat16 if v.dtype == torch.float32 else v.dtype) for k, v in batch_train.items()}
            # diff_values_train = None if not is_diff else diff_values_train.to(device=DEVICE, dtype=torch.bfloat16)
            # Get diffusion loss
            diff_loss = 0
            if is_diff:
                # diff_values_train = torch.tensor(diff_values_train, dtype=torch.bfloat16, device=accelerator.device)[:,:-1,:,:,:].flatten(start_dim=0, end_dim=1)
                num_diff_images = diff_values_train.shape[1]
                diff_values_train = diff_values_train.flatten(start_dim=0, end_dim=1)
                if not is_lora:
                    diff_features = model.model.vision_tower(diff_values_train, output_hidden_states=False)
                    ori_features = model.model.vision_tower(batch_train['pixel_values'], output_hidden_states=False)
                else:
                    diff_features = model.base_model.model.model.vision_tower(diff_values_train, output_hidden_states=False)
                    ori_features = model.base_model.model.model.vision_tower(batch_train['pixel_values'], output_hidden_states=False)
                


                diff_features = diff_features.last_hidden_state[:,1:,:]
                ori_features = ori_features.last_hidden_state[:,1:,:]

                if is_avg:
                    diff_features = diff_features.view(BATCH_SIZE, num_diff_images, 576, 1024)
                    diff_features = diff_features.mean(dim=1)
                else:

                    ori_features = torch.cat([item.unsqueeze(0).repeat(num_diff_images, 1, 1) for item in ori_features], dim=0)
                    # ori_features = torch.cat([
                    #     ori_features[0].unsqueeze(0).repeat(4,1,1),
                    #     ori_features[1].unsqueeze(0).repeat(4,1,1)], dim=0)
                # with accelerator.autocast():
                diff_loss = F.mse_loss(ori_features, diff_features) / max(32, ACCUMULATED_STEPS)
                diff_loss_list.append(diff_loss.detach().item())
                
                
                pass
            # Get normal loss
            outputs = model(**batch_train, logits_to_keep=batch_train['labels'].shape[1])
            llm_loss = outputs.loss / max(32, ACCUMULATED_STEPS)
            llm_loss_list.append(llm_loss.detach().item())

            # Calcualte total loss and backprop
            loss = llm_loss + diff_loss
            # loss = llm_loss + 0.5 * diff_loss  (0.1, 0.3, 0.5)
            loss.backward()

            # Update weights
            if (batch_idx + 1) % ACCUMULATED_STEPS == 0:
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()

            # Print progress
            if batch_idx == 0 or ((batch_idx + 1) % (ACCUMULATED_STEPS/4) == 0):
                print(f"Batch: {batch_idx}/{len(train_loader)} | LLM loss: {llm_loss:.8f} | Diff loss: {diff_loss:.8f} | Total loss: {loss:.8f}")
            
            # Print eval
            if batch_idx == 0 or ((batch_idx + 1) % ACCUMULATED_STEPS == 0):
                model.eval()
                eval_loss_list = []
                eval_gen_list = []
                with torch.no_grad():
                    # indices = random.sample(range(len(test_loader.dataset)), 10)
                    # subset = Subset(test_loader.dataset, indices)
                    # sample_loader = DataLoader(subset, batch_size=1, shuffle=False)
                    for test_idx, (batch_test, image_test_id, test_inputs_test) in enumerate(test_loader):
                        if test_idx >= 8:
                            break


                        # batch_test = {k: v.to(device=DEVICE, dtype=torch.bfloat16 if v.dtype == torch.float32 else v.dtype) for k, v in batch_test.items()}
                        
                        outputs_test = model(**batch_test, logits_to_keep=batch_test['labels'].shape[1])
                        eval_loss = outputs_test.loss / max(32, ACCUMULATED_STEPS)
                        eval_loss_list.append(eval_loss.detach().item())

                        
                        if (batch_idx == 0 or ((batch_idx + 1) % (ACCUMULATED_STEPS*2) == 0)) and test_idx < 4:
                            # test_inputs_test = {k: v.to(device=accelerator.device, dtype=torch.bfloat16 if v.dtype == torch.float32 else v.dtype) for k, v in test_inputs_test[0].items()}
                            test_encoded = model.generate(**test_inputs_test, max_new_tokens=200)
                            test_result = processor.tokenizer.batch_decode(test_encoded, skip_special_tokens=True)
                            # eval_gen_list.extend([text.replace('USER:  \nWrite a short caption for this image. ASSISTANT:', '').strip() for text in test_result])
                            eval_gen_list.extend([text.replace('\n', '').strip() for text in test_result])
                        pass
                    print(f"Validation LLM loss: {sum(eval_loss_list) / len(eval_loss_list):.8f}")
                    if len(eval_gen_list) > 0:
                        print("\n".join(eval_gen_list[0:4]))

            
            # trackio.log({
            #     "total_loss": loss.detach().item(),
            #     "llm_loss": llm_loss.detach().item(),
            #     "diff_loss": diff_loss.detach().item(),
            #     "val_loss": total_eval_loss,
            # })       


        epoch_llm_loss = 0 if len(llm_loss_list) == 0 else sum(llm_loss_list) / len(llm_loss_list)
        epoch_diff_loss = 0 if len(diff_loss_list) == 0 else sum(diff_loss_list) / len(diff_loss_list)
        epoch_total_loss = epoch_llm_loss + epoch_diff_loss
        print(f"Epoch {epoch+1}/{EPOCHS} | Epoch llm loss: {epoch_llm_loss:.8f} | Epoch diff loss: {epoch_diff_loss:.8f} | Epoch total loss: {epoch_total_loss:.8f}")

        print("Saving checkpoint...")
        model.save_pretrained(os.path.join(CHECKPOINTS_FOLDER,model_name, f"epoch_{epoch}"))


    # trackio.finish()
    print("Finish training")
    # accelerator.print("Training complete!")

if __name__ == "__main__":
    with log_wrap():
        Fire(run_train_llava)
