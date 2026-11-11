from bdb import Breakpoint
from typing import List
import torch
from torch.utils.data import DataLoader, Dataset, Subset
from accelerate import Accelerator
from datasets import load_dataset
from transformers import (
    AutoProcessor,
    LlavaForConditionalGeneration,
    LlavaConfig
)
from data.dataclass import ImageCaptioningDataset
import random

from peft import (
    LoraConfig,
    get_peft_model,
)
from PIL import Image
from tqdm.auto import tqdm
from typing import Dict, Any
from functools import partial
import evaluate
from func.random_seed import fix_seed
import torch.nn.functional as F
from logab import log_wrap
import fire
import os
from peft import PeftConfig, PeftModel
# ----------------------------
# Config
# ----------------------------
MODEL_ID = "llava-hf/llava-1.5-7b-hf"
DATASET_ID = "namkha1032/coco-mini"
OUTPUT_DIR = ".models_saved/llava-base"
BATCH_SIZE = 2
EPOCHS = 1
LR = 1e-4
WEIGHT_DECAY = 0.01
MAX_TOKENS = 512
MAX_TARGET_LEN = 64
ACCUMULATED_STEPS = 32
FP16 = True
LORA_R = 8
LORA_ALPHA = 16
LORA_DROPOUT = 0.1
VISION_OVERRIDE = None  # e.g. "siglip" if auto-detection fails
SEED = 42
DEVICE = "cuda:0"
GROUNDTRUTH_LENGTH=64
IMAGE_FOLDER = "/hpcfs/users/a1956473/data/coco-diff"
LLAVA_MODEL_CONFIG_FOLDER = "/home/nam/projects/vlm-diff/configs/llava_model"
# ----------------------------

torch.manual_seed(SEED)

def preprocess(batch):
    pass


def run_eval_llava(
        lora_path=None,
        model_name="deepseek-zero",
        model_path="abc"):
    print(f"model_name {model_name} lora_path {lora_path}")
    # accelerator = Accelerator(mixed_precision="fp16" if FP16 else "no")
    fix_seed()

    if os.path.exists(LLAVA_MODEL_CONFIG_FOLDER):
        config = LlavaConfig.from_pretrained(LLAVA_MODEL_CONFIG_FOLDER)
    else:
        config = LlavaConfig.from_pretrained(model_path)
        config.save_pretrained(LLAVA_MODEL_CONFIG_FOLDER)
    processor = AutoProcessor.from_pretrained(model_path)
    # processor.clean_up_tokenization_spaces = False


    # Old dataset
    test_dataset = ImageCaptioningDataset("test", processor=processor)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

    # # Dataset
    # train_dataset = load_dataset("namkha1032/coco-mini", split="train")
    # train_dataset = train_dataset.map(preprocess, batched=True)
    # test_dataset = load_dataset("namkha1032/coco-mini", split="test")



    # for batch in tqdm(train_loader):
    #     pass

    # Load models
    # accelerator.print("Loading model and processor...")

    model = LlavaForConditionalGeneration.from_pretrained(
        MODEL_ID, 
        config=config,
        torch_dtype=torch.float16, 
        # low_cpu_mem_usage=True
    ).to(device="cuda")
    
    if lora_path:
        model = PeftModel.from_pretrained(model, lora_path)



    if is_lora:
        model = get_peft_model(model, lora_config)
        model.print_trainable_parameters()
    else:
        for name, param in model.named_parameters():
            param.requires_grad = False
        for param in model.model.vision_tower.parameters():
            param.requires_grad = True
        trainable_params = [n for n, p in model.named_parameters() if p.requires_grad]
        print("Trainable params:", len(trainable_params))




    # Only LoRA params trainable
    # accelerator.print(model.print_trainable_parameters())


    # Optimizer
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)

    # Prepare everything for accelerate
    # model, optimizer, train_loader, val_loader = accelerator.prepare(
    #     model, optimizer, train_loader, val_loader
    # )

    print("Starting training...")
    for epoch in range(EPOCHS):
        llm_loss_list = []
        diff_loss_list = []
        for batch_idx, (batch_train, diff_values_train, test_input_train) in enumerate(train_loader):
            # test
            # test_inputs = {k: v.to(device=DEVICE, dtype=torch.float16 if v.dtype == torch.float32 else v.dtype) for k, v in test_inputs.items()}
            # output_encoded = model.generate(**test_inputs, max_new_tokens=200)
            # result = processor.tokenizer.batch_decode(output_encoded, skip_special_tokens=True)
            # end test
            

            model.train()
            batch_train = {k: v.to(device=DEVICE, dtype=torch.float16 if v.dtype == torch.float32 else v.dtype) for k, v in batch_train.items()}
            diff_values_train = None if not is_diff else diff_values_train.to(device=DEVICE, dtype=torch.float16)
            # optimizer.zero_grad()
            # Get diffusion loss
            diff_loss = 0
            if is_diff:
                diff_features = model.model.vision_tower(diff_values_train.flatten(start_dim=0, end_dim=1), output_hidden_states=False)
                ori_features = model.model.vision_tower(batch_train['pixel_values'], output_hidden_states=False)

                diff_features = diff_features.last_hidden_state[:,1:,:]
                ori_features = ori_features.last_hidden_state[:,1:,:]

                if is_avg:
                    diff_features = diff_features.view(BATCH_SIZE, 5, 576, 1024)
                    diff_features = diff_features.mean(dim=1)
                else:
                    ori_features = torch.cat([ori_features[0].unsqueeze(0).repeat(5,1,1),
                             ori_features[1].unsqueeze(0).repeat(5,1,1)], dim=0)
                diff_loss = F.mse_loss(ori_features, diff_features) / ACCUMULATED_STEPS
                diff_loss_list.append(diff_loss.detach().float())
                
                
                pass
            
            # Get normal loss
            outputs = model(**batch_train)
            llm_loss = outputs.loss / ACCUMULATED_STEPS
            loss = llm_loss + diff_loss
            loss.backward()

            # Update weights
            if (batch_idx + 1) % ACCUMULATED_STEPS == 0:
                optimizer.step()
                optimizer.zero_grad()
            llm_loss_list.append(llm_loss.detach().float())

            # Print progress
            if (batch_idx + 1) % (ACCUMULATED_STEPS/4) == 0:
                llm_loss_sofar = sum(llm_loss_list)/len(llm_loss_list)
                diff_loss_sofar = 0 if len(diff_loss_list) == 0 else sum(diff_loss_list)/len(diff_loss_list)
                total_loss_sofar = llm_loss_sofar + diff_loss_sofar
                print(f"Batch: {batch_idx}/{len(train_loader)} Total loss: {total_loss_sofar:.4f} LLM loss: {llm_loss_sofar:.4f} Diff loss: {diff_loss_sofar:.4f}")

            # Print sample from test
            if (batch_idx + 1) % ACCUMULATED_STEPS == 0:
                model.eval()
                eval_loss_list = []
                eval_gen_list = []
                with torch.no_grad():
                    # indices = random.sample(range(len(test_loader.dataset)), 10)
                    # subset = Subset(test_loader.dataset, indices)
                    # sample_loader = DataLoader(subset, batch_size=1, shuffle=False)
                    for test_idx, (batch_test, diff_values_test, test_inputs_test) in enumerate(test_loader):
                        if test_idx >= 4:
                            break


                        batch_test = {k: v.to(device=DEVICE, dtype=torch.float16 if v.dtype == torch.float32 else v.dtype) for k, v in batch_test.items()}
                        
                        outputs_test = model(**batch_test)
                        eval_loss = outputs_test.loss / ACCUMULATED_STEPS
                        eval_loss_list.append(eval_loss.detach().float())

                        
                        if (batch_idx + 1) % (ACCUMULATED_STEPS*4) == 0:
                            test_inputs_test = {k: v.to(device=DEVICE, dtype=torch.float16 if v.dtype == torch.float32 else v.dtype) for k, v in test_inputs_test.items()}
                            test_encoded = model.generate(**test_inputs_test, max_new_tokens=200)
                            test_result = processor.tokenizer.batch_decode(test_encoded, skip_special_tokens=True)
                            eval_gen_list.extend([text.replace('USER:  \nWrite a short caption for this image. ASSISTANT:', '').strip() for text in test_result])
                        pass
                    print(f"Validation loss: {sum(eval_loss_list) / len(eval_loss_list):.4f}")
                    if len(eval_gen_list) > 0:
                        print("\n".join(eval_gen_list))
                        


        epoch_llm_loss = 0 if len(llm_loss_list) == 0 else sum(llm_loss_list) / len(llm_loss_list)
        epoch_diff_loss = 0 if len(diff_loss_list) == 0 else sum(diff_loss_list) / len(diff_loss_list)
        epoch_total_loss = epoch_llm_loss + epoch_diff_loss
        print(f"Epoch {epoch+1}/{EPOCHS} Epoch loss: {epoch_total_loss:.4f} Epoch llm loss: {epoch_llm_loss:.4f} Epoch diff loss: {epoch_diff_loss:.4f}")

        print("Saving checkpoint...")
        model.save_pretrained(os.path.join("/hpcfs/users/a1956473/projects/vlm-diff/models_saved",model_name, f"epoch_{epoch}"))

    print("Finish training")
    # accelerator.print("Training complete!")

