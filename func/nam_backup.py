import torch
from torch.utils.data import DataLoader
from datasets import load_dataset
from transformers import (
    AutoConfig,
    AutoProcessor,
    LlavaForConditionalGeneration,
    LlavaConfig,
    get_cosine_schedule_with_warmup,
    set_seed,
    CLIPImageProcessorFast,
    CLIPVisionModel,
    CLIPVisionConfig,
    GPT2Config,
    CLIPImageProcessorFast,
    GPT2TokenizerFast
)
import json
from peft import (
    LoraConfig,
    PeftModel
)
import numpy as np
import torch.nn.functional as F
import torch.nn as nn
from logab import log_wrap
from fire import Fire
import os
import time
import sys
from data.data_handle import ImageCaptioningDataset, ImageSynDataset, collate_fn_image_cap, collate_fn_image_syn, collate_fn_namcap
from hyperparam import *
from lightning.fabric import Fabric
import math
from models.custom import CustomCLIPVisionModel, CustomLlavaForConditionalGeneration, NamCapConfig, NamCapModel
from dataclasses import dataclass, asdict
import matplotlib.pyplot as plt

import trackio
from safetensors.torch import load_file, load_model, save_model
from contextlib import nullcontext

print("finish loading lib")

os.environ["TOKENIZERS_PARALLELISM"] = "false"
torch.set_float32_matmul_precision('high')
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True


@dataclass
class CustomClass:
    is_diff: any = False
    vis_model_id: any = "openai/clip-vit-base-patch32"
    txt_model_id: any = "openai-community/gpt2"
    model_id: any = "llava-hf/llava-1.5-7b-hf"
    pretrained_enc: any = ""
    model_name: any = "llava-test"
    diff_scale: any =1
    llm_scale: any =1
    architecture_type: any ="sym" # sym / asym
    distill_type: any ="ema" # ema / freeze / stop_grad
    feature_type: any ="full" # full / cls / pool /pooler
    target_layers: any=() # vision_model / vision_tower / multi_modal_projector / language_model
    is_avg: any =False
    norm: any =True
    loss_fn: any ="mse"
    dataset: any ="coco-mini-15k"
    encoder_range: any = (0,24)
    enc_layer: any =None
    input_layer: any =-1
    is_stop: any =False
    base_tau: any=0.996
    # settings
    pad_token: any = "<|pad|>"
    image_token: any = "<|image|>"
    is_test: any =False
    is_trackio: any =False
    devices: any =(0,)
    epochs: any =1
    batch_size: any =2
    effective_batch_size: any = 32
    learning_rate: any =2e-4
    weight_decay: any =0.01
    lora_rank: any =32
    lora_alpha: any =64
    lora_dropout: any =0.05
    accumulated_steps: any = None
    enc_layer: any = None
    model: any = None


    # Init function

    def __post_init__(self):
        self.accumulated_steps = self.effective_batch_size // self.batch_size
        self.enc_layer = self.encoder_range[1] if not self.enc_layer else self.enc_layer
        for key, value in asdict(self).items():
            print(f"{key}: {value}")
        print("------------------------------------------\n")
    
    def load_fabric(self):
        if self.is_trackio and 'debugpy' not in sys.modules:
            trackio.init(
                project=f"vlm-diff",
                name=f"train-{self.model_name}",
                config=asdict(self)
            )
        # precision = BitsandbytesPrecision(mode="nf4", dtype=torch.bfloat16)
        # fabric = Fabric(accelerator="cuda", devices=self.devices, plugins=precision)
        fabric = Fabric(accelerator="cuda", devices=self.devices, precision='bf16-true',strategy="auto")
        fabric.launch()
        set_seed(42)
        fabric.seed_everything(42)
        return fabric

    def get_namcap_layers(self, config):
        gpt2_layers = config.txt_config.n_layer
        clip_layers = config.vis_config.num_hidden_layers

        gpt2_attn_c_attn = [f"language_model.h.{i}.attn.c_attn" for i in range(gpt2_layers)]
        gpt2_attn_c_proj = [f"language_model.h.{i}.attn.c_proj" for i in range(gpt2_layers)]
        gpt2_mlp_c_fc = [f"language_model.h.{i}.mlp.c_fc" for i in range(gpt2_layers)]
        gpt2_mlp_c_proj = [f"language_model.h.{i}.mlp.c_proj" for i in range(gpt2_layers)]

        clip_q_proj = [f"vision_model.encoder.layers.{i}.self_attn.q_proj" for i in range(clip_layers)]
        clip_k_proj = [f"vision_model.encoder.layers.{i}.self_attn.k_proj" for i in range(clip_layers)]
        clip_v_proj = [f"vision_model.encoder.layers.{i}.self_attn.v_proj" for i in range(clip_layers)]
        clip_out_proj = [f"vision_model.encoder.layers.{i}.self_attn.out_proj" for i in range(clip_layers)]
        clip_mlp = [f"vision_model.encoder.layers.{a}.mlp.fc{b}" for a in range(clip_layers) for b in range(1,3)]

        clip_param = clip_q_proj + clip_k_proj + clip_v_proj + clip_out_proj + clip_mlp
        clip_param = [f"vision_tower.{nam}" for nam in clip_param]

        return gpt2_attn_c_attn + gpt2_attn_c_proj + gpt2_mlp_c_fc + gpt2_mlp_c_proj + clip_param

    def get_trainable_layers(self):
        enc_range = range(self.encoder_range[0], self.encoder_range[1])
        # encoder_range = range(0, 24)
        all_q = [f"vision_model.encoder.layers.{i}.self_attn.q_proj" for i in enc_range]
        all_k = [f"vision_model.encoder.layers.{i}.self_attn.k_proj" for i in enc_range]
        all_v = [f"vision_model.encoder.layers.{i}.self_attn.v_proj" for i in enc_range]
        all_o = [f"vision_model.encoder.layers.{i}.self_attn.out_proj" for i in enc_range]
        all_mlp = [f"vision_model.encoder.layers.{a}.mlp.fc{b}" for a in enc_range for b in range(1,3)]
        
        enc_param = all_q + all_k + all_v + all_o + all_mlp
        enc_param = [f"vision_tower.{nam}" for nam in enc_param]

        llm_all_q = [f"language_model.layers.{i}.self_attn.q_proj" for i in range(32)]
        llm_all_k = [f"language_model.layers.{i}.self_attn.k_proj" for i in range(32)]
        llm_all_v = [f"language_model.layers.{i}.self_attn.v_proj" for i in range(32)]
        llm_all_o = [f"language_model.layers.{i}.self_attn.o_proj" for i in range(32)]
        llm_all_gate = [f"language_model.layers.{i}.mlp.gate_proj" for i in range(32)]
        llm_all_up = [f"language_model.layers.{i}.mlp.up_proj" for i in range(32)]
        llm_all_down = [f"language_model.layers.{i}.mlp.down_proj" for i in range(32)]

        projector = [f"multi_modal_projector.linear_{a}" for a in range(1,3)]

        
        return all_q + all_k + all_v + all_o + all_mlp + enc_param + llm_all_q + llm_all_k + llm_all_v + llm_all_o + llm_all_gate + llm_all_up + llm_all_down + projector

    def print_trainable(self):
        total = 0
        trainable = 0
        for p in self.model.parameters():
            total += p.numel()
            if p.requires_grad:
                trainable += p.numel()
        # return sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        result = f"Trainable {trainable} / {total} ({trainable/total*100:.4f})%"
        print(result)
        return result

    # Load function
    def load_namcap_processor(self):
        image_processor = CLIPImageProcessorFast.from_pretrained(self.vis_model_id)
        tokenizer = GPT2TokenizerFast.from_pretrained(self.txt_model_id)
        tokenizer.add_special_tokens({
            'pad_token': self.pad_token
            })
        tokenizer.add_tokens([self.image_token])
        return image_processor, tokenizer

    def load_namcap_config(self, tokenizer):
        vis_config = CLIPVisionConfig.from_pretrained(self.vis_model_id)
        txt_config = GPT2Config.from_pretrained(self.txt_model_id)
        config = NamCapConfig(vis_config, txt_config, pad_token_id=tokenizer.convert_tokens_to_ids(self.pad_token), image_token_id=tokenizer.convert_tokens_to_ids(self.image_token))
        num_img_tokens = (config.vis_config.image_size // config.vis_config.patch_size)**2
        return config, num_img_tokens

    def transform_weights(self, model_path, key_a, key_b):
        weights = load_file(os.path.join(model_path, "adapter_model.safetensors"))
        
        new_weights = dict()
        for key, value in weights.items():
            if "vision_model" in key:
                new_key = key.replace(key_a, key_b)
                if "default" not in new_key:
                    new_key = new_key.replace(".weight", ".default.weight")
                new_weights[new_key] = value
        return new_weights
        pass

    def load_teacher(self, trainable_params):
        # trainable_clip = self.get_trainable_layers()
        lora_config_teacher = LoraConfig(
            r=self.lora_rank,
            target_modules= trainable_params,
            lora_alpha=self.lora_alpha,
            lora_dropout=self.lora_dropout
        )
        config_name = "adapter_config" if isinstance(self.model, CLIPVisionModel) else "peft_config"
        config_dict = {config_name: lora_config_teacher}
        self.model.add_adapter(adapter_name="ema", **config_dict)
        all_params = dict(self.model.named_parameters())
        for name, param in all_params.items():
            if "lora" in name and "ema" in name:
                param.data.copy_(all_params[name.replace("ema", "default")].data)
                param.requires_grad = False
        self.model.set_adapter("default")
        pass

    def load_model(self, config, SymModel, AsymModel):
        # quantization_config = BitsAndBytesConfig(
        #     load_in_4bit=True,
        #     bnb_4bit_quant_type="nf4",
        #     bnb_4bit_use_double_quant=True,
        #     bnb_4bit_compute_dtype=torch.bfloat16,
        #     bnb_4bit_quant_storage=torch.bfloat16,
        # )
        if self.architecture_type == "sym":
            self.model = SymModel.from_pretrained(
                self.model_id,
                config=config,
                # quantization_config=quantization_config
            )
        else:
            self.model = AsymModel.from_pretrained(
                self.model_id,
                config=config,
                # quantization_config=quantization_config
            )
            self.model.mylayer._init_weights()
            pass
        self.model.gradient_checkpointing_enable()
        self.model.enable_input_require_grads()
        # self.model = prepare_model_for_kbit_training(self.model, use_gradient_checkpointing =True)

        for name, param in self.model.named_parameters():
            param.requires_grad = False
        

        final_trainable = set()
        trainable_layers = self.get_trainable_layers()
        for lay in trainable_layers:
            if lay.startswith(tuple(self.target_layers)):
                final_trainable.add(lay)
            elif lay.startswith("vision_tower") and self.pretrained_enc != "":
                final_trainable.add(lay)
        final_trainable = list(final_trainable)
        lora_config = LoraConfig(
            r=self.lora_rank,
            target_modules= final_trainable,
            lora_alpha=self.lora_alpha,
            lora_dropout=self.lora_dropout,
            modules_to_save=[] if self.architecture_type == "sym" else ["mylayer"]
        )
        self.model = PeftModel(self.model, lora_config)
        if self.is_diff and self.distill_type == "ema":
            self.load_teacher(final_trainable)
        if self.pretrained_enc != "":
            model_path = os.path.join(CHECKPOINTS_FOLDER, self.pretrained_enc)
            
            new_weights = self.transform_weights(model_path, "base_model.model.", "base_model.model.model.vision_tower.")
            self.model = PeftModel(model=self.model, peft_config=lora_config)
            self.model.load_state_dict(new_weights, strict=False)

            if "vision_tower" not in self.target_layers:
                for name, param in self.model.named_parameters():
                    if "lora" in name and "vision_tower" in name:
                        param.requires_grad = False
            pass
        # self.print_trainable()
        self.model.print_trainable_parameters()


    def get_diff_loss(self, ori_values, syn_values):
        pass
        get_hidden_states = False
        forward_model = self.model.vision_tower if hasattr(self.model, "vision_tower") else self.model
        ori_results = forward_model(ori_values, output_hidden_states=get_hidden_states)

        with torch.no_grad(), self.model.disable_adapter() if self.distill_type == "freeze" else nullcontext():
            if self.distill_type == "ema":
                self.model.set_adapter("ema")
            syn_results = forward_model(syn_values, output_hidden_states=get_hidden_states)
            self.model.set_adapter("default")



        # ori_features = torch.stack(ori_results) if self.proj_flow else ori_results.hidden_states[self.enc_layer]
        # syn_features = torch.stack(syn_results) if self.proj_flow else syn_results.hidden_states[self.enc_layer]
        # ori_chosen_layer = self.enc_layer
        # syn_chosen_layer = self.enc_layer

        # ori_features = ori_results.hidden_states[self.enc_layer] if self.architecture_type == "sym" else ori_results.student_output
        # syn_features = syn_results.hidden_states[self.enc_layer]
        ori_features = ori_results.last_hidden_state if self.architecture_type == "sym" else ori_results.student_output
        syn_features = syn_results.last_hidden_state
        
        # 2. CHOOSE FEATURE SELECTION STRATEGY
        feature_initial_index = 1
        if self.feature_type == "cls":    
            ori_features = ori_features[:,0,:]
            syn_features = syn_features[:,0,:]
        elif self.feature_type == "pool":
            ori_features = ori_features[:,feature_initial_index:,:].mean(dim=-2)
            syn_features = syn_features[:,feature_initial_index:,:].mean(dim=-2)
        elif self.feature_type == "full":
            ori_features = ori_features[:,feature_initial_index:,:]
            syn_features = syn_features[:,feature_initial_index:,:]
        elif self.feature_type == "pooler":
            ori_features = ori_results.pooler_output
            syn_features = syn_results.pooler_output

        # CONSIDER: norm first (step 4) or avg first (step 3)

        # 3. CHOOSE AVG FIRST OR LOSS FIRST 
        if self.is_avg:
            syn_features = syn_features.view(self.batch_size, NUM_DIFF_IMAGES, *syn_features.shape[1:])
            syn_features = syn_features.mean(dim=1)
        else:
            ori_features = ori_features.repeat_interleave(NUM_DIFF_IMAGES, dim=0) 
        
        # 4. CHOOSE IF NORM OR NOT
        if self.norm:
            ori_features = F.normalize(ori_features, dim=-1)
            syn_features = F.normalize(syn_features, dim=-1)
        
        # 5. CHOOSE MSE OR SIM
        if self.loss_fn=="mse":
            diff_loss = F.mse_loss(ori_features, syn_features) / self.accumulated_steps
        else:
            diff_loss = (2 - 2*F.cosine_similarity(ori_features, syn_features.detach(), dim=-1).mean()) / self.accumulated_steps
        return diff_loss

    def update_ema_adapter(self, step, total_steps):
        """
        Updates the 'ema' adapter weights based on the 'default' adapter.
        """
        tau = 1 - (1 - self.base_tau) * (math.cos(math.pi * step / total_steps) + 1) / 2
        with torch.no_grad():
            # Get all parameters
            all_params = dict(self.model.named_parameters())
            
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

    def run_validation(self, test_loader):
        self.model.eval()
        # eval_gen_list = []
        val_loss_list = []
        with torch.inference_mode():
            for test_idx, (image_ids_test, batch_test, inputs_test) in enumerate(test_loader):
                if test_idx >= self.accumulated_steps:
                    break
                outputs_test = self.model(**batch_test, logits_to_keep=batch_test['labels'].shape[1])
                eval_loss = outputs_test.loss / self.accumulated_steps
                val_loss_list.append(eval_loss.detach().item())

            #     if self.is_test and ((batch_idx + 1) % (self.accumulated_steps*2) == 0) and test_idx < 4:
            #         test_encoded = self.model.generate(**inputs_test, max_new_tokens=200)
            #         test_result = processor.tokenizer.batch_decode(test_encoded, skip_special_tokens=True)
            #         eval_gen_list.extend([text.replace('\n', '').strip() for text in test_result])
            #     pass
            # if len(eval_gen_list) > 0:
            #     print("\n".join(eval_gen_list[0:4]))
        return val_loss_list

    def save_checkpoint(self, epoch, loss_dict, config=None):
        unwrapped_model = self.model.module
        saving_path = os.path.join(CHECKPOINTS_FOLDER, self.model_name, f"epoch_{epoch}")
        if config:
            config.save_pretrained(saving_path)
        if isinstance(unwrapped_model, NamCapModel):
            os.makedirs(saving_path, exist_ok=True)
            save_model(unwrapped_model.projector, os.path.join(saving_path, "projector.safetensors"))
        else:
            unwrapped_model.save_pretrained(saving_path, selected_adapters =['default'])
        for loss_list, loss_value in loss_dict.items():
            with open(os.path.join(saving_path, f"{loss_list}.json"), "w", encoding='utf-8') as f:
                json.dump(loss_value, f,  indent=4)
        print(f"Saving model to {saving_path}")
    
    # Main functions

    def train_image_cap(self):
        fabric = self.load_fabric()
        
        processor = AutoProcessor.from_pretrained(self.model_id, use_fast=True)

        # Old dataset
        train_dataset = ImageCaptioningDataset(dataset=f"namkha1032/{self.dataset}", split="train")
        test_dataset = ImageCaptioningDataset(dataset=f"namkha1032/{self.dataset}", split="test")
        # # Dataset
        # train_dataset = load_dataset(f"namkha1032/{DATASET_COCO}", split="train")
        # train_dataset = train_dataset.map(partial(preprocess, split="train", processor=processor), batched=False)
        # test_dataset = load_dataset(f"namkha1032/{DATASET_COCO}", split="test")
        # test_dataset = test_dataset.map(partial(preprocess, split="test", processor=processor), batched=False)

        
        if 'debugpy' in sys.modules:
            num_workers = 0
        else:
            num_workers = 2
        train_loader = DataLoader(
            train_dataset, 
            shuffle=False, 
            batch_size=self.batch_size, 
            collate_fn=lambda x: collate_fn_image_cap(x, processor),
            num_workers=num_workers,
            prefetch_factor=4 if num_workers > 0 else None,
            pin_memory=True,
            persistent_workers=True if num_workers > 0 else False)
        test_loader = DataLoader(
            test_dataset, 
            shuffle=False, 
            batch_size=self.batch_size, 
            collate_fn=lambda x: collate_fn_image_cap(x, processor),
            num_workers=num_workers,
            prefetch_factor=4 if num_workers > 0 else None,
            pin_memory=True,
            persistent_workers=True if num_workers > 0 else False)
        
        with fabric.init_module():
            config = LlavaConfig.from_pretrained(self.model_id)
            config.vision_feature_layer = self.input_layer
            self.load_model(config, LlavaForConditionalGeneration, CustomLlavaForConditionalGeneration)
        
        max_train_steps = self.epochs * len(train_dataset) // self.effective_batch_size
        optimizer = torch.optim.AdamW(
            filter(lambda p: p.requires_grad, self.model.parameters()), 
            lr=self.learning_rate, 
            weight_decay=self.weight_decay,
            fused=True)
        self.model, optimizer = fabric.setup(self.model, optimizer)
        self.model.mark_forward_method("generate")
        scheduler = get_cosine_schedule_with_warmup(
            optimizer=optimizer,
            num_warmup_steps=int(0.03 * max_train_steps),
            num_training_steps=max_train_steps
        )
        train_loader, test_loader = fabric.setup_dataloaders(train_loader, test_loader)
        
        print("start training")
        


        # gen_list = []
        # self.model.eval()
        # with torch.inference_mode():
        #     for test_idx, (image_ids, batch_test, inputs_test) in enumerate(test_loader):
        #         start_time = time.perf_counter()
        #         test_encoded = self.model.generate(**inputs_test, max_new_tokens=200)
        #         test_result = processor.tokenizer.batch_decode(test_encoded, skip_special_tokens=True)
        #         # eval_gen_list.extend([text.replace('USER:  \nWrite a short caption for this image. ASSISTANT:', '').strip() for text in test_result])
        #         new_result = [{
        #                 "image_id": int(img),
        #                 "caption": text.replace('USER:  \nProvide a short caption for this image. ASSISTANT:', '').replace('\n', '').strip()
        #             } for img, text in zip(image_ids, test_result)
        #         ]
        #         gen_list.extend(new_result)
        #         end_time = time.perf_counter()
        #         exetime = end_time - start_time
        #         print(f"{exetime:.4f} {test_idx}/{len(test_loader)}: {new_result[0]['caption']}")


        for epoch in range(self.epochs):
            loss_dict = {
                "llm_loss_list": [],
                "diff_loss_list": [],
                "val_loss_list": []
            }
            for batch_idx, (image_ids_train, batch_train, diff_values) in enumerate(train_loader):
                # if batch_idx >= accumulated_steps*2:
                #     break
                is_accumulating = (batch_idx + 1) % self.accumulated_steps != 0
                self.model.train()
                self.model.set_adapter("default")
                with fabric.no_backward_sync(self.model, enabled=is_accumulating):
                    diff_loss = 0

                    # Get diff loss
                    if self.is_diff:
                        diff_loss = self.get_diff_loss(ori_values=batch_train['pixel_values'], syn_values=diff_values)
                        loss_dict['diff_loss_list'].append(diff_loss.detach().item())
                    
                    # Get normal loss
                    outputs = self.model(**batch_train, logits_to_keep=batch_train['labels'].shape[1])
                    # outputs = model(**batch_train, logits_to_keep=batch_train['labels'].shape[1])
                    llm_loss = outputs.loss / self.accumulated_steps
                    loss_dict['llm_loss_list'].append(llm_loss.detach().item())

                    loss = self.llm_scale*llm_loss + self.diff_scale*diff_loss
                    fabric.backward(loss)

                end_time = time.perf_counter()
                # Update weights and test
                if not is_accumulating:
                    # all_grads = [param.grad.view(-1) for param in model.parameters() if param.grad is not None]
                    # mean_grad = torch.cat(all_grads).mean()

                    optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad(set_to_none=True)
                    if self.is_diff and self.distill_type == "ema":
                        self.update_ema_adapter(step=batch_idx, total_steps=len(train_loader))
                    
                    # run validation
                    if self.is_test:
                        loss_dict['val_loss_list'] += self.run_validation(test_loader)

                    # print progress
                    llm_loss_monitor = sum(loss_dict['llm_loss_list'][-self.accumulated_steps:])
                    diff_loss_monitor = sum(loss_dict['diff_loss_list'][-self.accumulated_steps:])
                    eval_loss_monitor = sum(loss_dict['val_loss_list'][-self.accumulated_steps:]) if self.is_test else 0
                    print(f"Batch: {batch_idx}/{len(train_loader)} | Diff loss: {diff_loss_monitor:.8f} | LLM loss: {llm_loss_monitor:.8f} | Eval loss: {eval_loss_monitor:.8f}")
                    
                    if self.is_trackio and 'debugpy' not in sys.modules:
                        trackio.log({
                            "diff_loss": diff_loss_monitor,
                            "llm_loss": llm_loss_monitor,
                            "eval_loss": eval_loss_monitor,
                        })
            
            print(f"Finish epoch {epoch+1}/{self.epochs}")
            if fabric.global_rank == 0:
                self.save_checkpoint(epoch, loss_dict, config=config)
        
        if self.is_trackio and 'debugpy' not in sys.modules:
            trackio.finish()
        print("Finish training")

    def train_enc(self):
        fabric = self.load_fabric()
        processor=CLIPImageProcessorFast.from_pretrained("openai/clip-vit-large-patch14-336")
        train_dataset = ImageSynDataset(dataset=f"namkha1032/{self.dataset}", split="train")
        
        if 'debugpy' in sys.modules:
            num_workers = 0
        else:
            num_workers = 2
        train_loader = DataLoader(
            train_dataset, 
            shuffle=False, 
            batch_size=self.batch_size, 
            num_workers=num_workers,
            collate_fn=lambda x: collate_fn_image_syn(x, processor),
            prefetch_factor=4 if num_workers > 0 else None,
            pin_memory=True,
            persistent_workers=True if num_workers > 0 else False)
        with fabric.init_module():
            config = CLIPVisionConfig.from_pretrained(self.model_id)
            self.load_model(config, CLIPVisionModel, CustomCLIPVisionModel)
        
        
        max_train_steps = self.epochs * len(train_dataset) // self.effective_batch_size
        optimizer = torch.optim.AdamW(
            filter(lambda p: p.requires_grad, self.model.parameters()), 
            lr=self.learning_rate, 
            weight_decay=self.weight_decay,
            fused=True)
        # optimizer = bnb.optim.AdamW8bit(
        #     filter(lambda p: p.requires_grad, self.model.parameters()), 
        #     lr=self.learning_rate, 
        #     weight_decay=self.weight_decay)
        self.model, optimizer = fabric.setup(self.model, optimizer)
        train_loader = fabric.setup_dataloaders(train_loader)
        # self.model = fabric.setup_module(self.model)
        # self.optimizer = fabric.setup_optimizers(optimizer)
        scheduler = get_cosine_schedule_with_warmup(
            optimizer=optimizer,
            num_warmup_steps=int(0.03 * max_train_steps),
            num_training_steps=max_train_steps
        )
        total_steps = self.epochs*len(train_loader)
        one_epoch_steps = len(train_loader)
        for epoch in range(self.epochs):
            loss_dict = {
                "diff_loss_list": [],
            }
            for batch_idx, (image_ids, ori_values, syn_values) in enumerate(train_loader):
                # if batch_idx > 0:
                #     break
                is_accumulating = (batch_idx + 1) % self.accumulated_steps != 0
                self.model.train()
                self.model.set_adapter("default")
                with fabric.no_backward_sync(self.model, enabled=is_accumulating):
                    diff_loss = self.get_diff_loss(ori_values, syn_values)
                    loss_dict['diff_loss_list'].append(diff_loss.detach().item())
                    fabric.backward(diff_loss)
                if not is_accumulating:
                    optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad(set_to_none=True)
                    if self.distill_type == "ema":
                        self.update_ema_adapter(step=epoch*one_epoch_steps + batch_idx, total_steps=total_steps)
                    
                    diff_loss_monitor = sum(loss_dict['diff_loss_list'][-self.accumulated_steps:])
                    print(f"Batch: {batch_idx}/{len(train_loader)} | Diff loss: {diff_loss_monitor:.8f}")
                    if self.is_trackio and 'debugpy' not in sys.modules:
                        trackio.log({
                            "diff_loss": diff_loss_monitor
                        })



            print(f"Finish epoch {epoch+1}/{self.epochs}")
            if fabric.global_rank == 0:
                self.save_checkpoint(epoch, loss_dict)

        if self.is_trackio and 'debugpy' not in sys.modules:
            trackio.finish()
        print("Finish training")

    def test_image_cap(self):
        fabric = self.load_fabric()
        model_path = None
        if self.model_name != "":
            model_path = os.path.join(CHECKPOINTS_FOLDER, self.model_name, self.epochs)
            projector_path = os.path.join(model_path, "projector.safetensors")
            lora_path = os.path.join(model_path, "adapter_config.json")
        # load processor
        if self.model_id == "namcap":
            image_processor, tokenizer = self.load_namcap_processor()
        else:
            processor = AutoProcessor.from_pretrained(self.model_id)
        
        # load config
        if self.model_id == "namcap":
            config, num_img_tokens = self.load_namcap_config(tokenizer)
        else:
            config = LlavaConfig.from_pretrained(self.model_id)
            config.vision_feature_layer = self.input_layer

        with fabric.init_module():
            if self.model_id == "namcap":
                self.model = NamCapModel(config, self.vis_model_id, self.txt_model_id)
                if os.path.exists(lora_path):
                    self.model = PeftModel.from_pretrained(self.model, model_path)
                elif os.path.exists(projector_path):
                    load_model(self.model.projector, projector_path)
            else:
                self.model = LlavaForConditionalGeneration.from_pretrained(
                    self.model_id,
                    config=config
                )
                if model_path:
                    if os.path.exists(lora_path):
                        lora_config_pretrained = LoraConfig.from_pretrained(model_path)
                        if "clip" in lora_config_pretrained.base_model_name_or_path:
                            final_trainable = set()
                            trainable_layers = self.get_trainable_layers()
                            for lay in trainable_layers:
                                if lay.startswith("vision_tower"):
                                    final_trainable.add(lay)
                            final_trainable = list(final_trainable)
                            lora_config = LoraConfig(
                                r=lora_config_pretrained.r,
                                target_modules= final_trainable,
                                lora_alpha=lora_config_pretrained.lora_alpha,
                                lora_dropout=lora_config_pretrained.lora_dropout
                            ) 
                            new_weights = self.transform_weights(model_path, "base_model.model.", "base_model.model.model.vision_tower.")
                            self.model = PeftModel(model=self.model, peft_config=lora_config)
                            self.model.load_state_dict(new_weights, strict=False)
                        else:
                            self.model = PeftModel.from_pretrained(self.model, model_path)
                
            

        
        # train_dataset = ImageCaptioningDataset( split="train", processor=processor)
        test_dataset = ImageCaptioningDataset(dataset=f"namkha1032/{self.dataset}", split="test")
        # test_dataset = load_dataset(f"namkha1032/{DATASET_COCO}", split="test")
        # test_dataset = test_dataset.map(partial(preprocess, split="test", processor=processor), batched=False)
        if 'debugpy' in sys.modules:
            num_workers = 0
        else:
            num_workers = 2
        test_loader = DataLoader(
            test_dataset, 
            shuffle=False, 
            batch_size=self.batch_size, 
            collate_fn=lambda x: (collate_fn_image_cap(x, processor) if self.model_id != "namcap" else collate_fn_namcap(x, tokenizer, image_processor, num_img_tokens)),
            num_workers=num_workers,
            prefetch_factor=4 if num_workers > 0 else None,
            pin_memory=True,
            persistent_workers=True if num_workers > 0 else False)

        self.model = fabric.setup(self.model)
        test_loader = fabric.setup_dataloaders(test_loader)
        self.model.mark_forward_method("generate")

        gen_list = []
        self.model.eval()
        with torch.inference_mode():
            for test_idx, (image_ids, batch_test, inputs_test) in enumerate(test_loader):
                start_time = time.perf_counter()
                test_encoded = self.model.generate(**inputs_test, max_new_tokens=200)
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
        
        with open(os.path.join(RESULT_FOLDER, f"{self.dataset}-{self.model_name if self.model_name != '' else 'llava-zero'}-{self.epochs}.json"), "w") as f:
            json.dump(gen_list, f, indent=4)
        print("finish testing")

    def train_namcap(self):
        fabric = self.load_fabric()
        is_lora = "vision_tower" in self.target_layers or "language_model" in self.target_layers

        # load processor
        image_processor, tokenizer = self.load_namcap_processor()
        
        # Load config
        config, num_img_tokens = self.load_namcap_config(tokenizer)

        # Load dataset & dataloader
        if 'debugpy' in sys.modules:
            num_workers = 0
        else:
            num_workers = 2
        train_dataset = ImageCaptioningDataset(dataset=f"namkha1032/{self.dataset}", split="train", load_diff=self.is_diff)
        test_dataset = ImageCaptioningDataset(dataset=f"namkha1032/coco-karpathy", split="validation", load_diff=self.is_diff)
        train_loader = DataLoader(
            train_dataset, 
            shuffle=True, 
            batch_size=self.batch_size,
            collate_fn=lambda x: collate_fn_namcap(x, tokenizer, image_processor, num_img_tokens),
            num_workers=num_workers,
            prefetch_factor=4 if num_workers > 0 else None,
            pin_memory=True,
            drop_last=True,
            persistent_workers=True if num_workers > 0 else False)
        test_loader = DataLoader(
            test_dataset, 
            shuffle=False, 
            batch_size=8,
            collate_fn=lambda x: collate_fn_namcap(x, tokenizer, image_processor, num_img_tokens),
            num_workers=1,
            prefetch_factor=1,
            pin_memory=True,
            drop_last=False,
            persistent_workers=True if num_workers > 0 else False)
        # load model
        with fabric.init_module():
            self.model = NamCapModel(config, self.vis_model_id, self.txt_model_id)
            self.model.projector.init_weights()
            self.model.language_model.resize_token_embeddings(len(tokenizer))

            # load lora
            if is_lora:
                final_trainable = set()
                trainable_layers = self.get_namcap_layers(config)
                for lay in trainable_layers:
                    if lay.startswith(tuple(self.target_layers)):
                        final_trainable.add(lay)
                    elif lay.startswith("vision_tower") and self.pretrained_enc != "":
                        final_trainable.add(lay)
                final_trainable = list(final_trainable)
                lora_config = LoraConfig(
                    r=self.lora_rank,
                    target_modules= final_trainable,
                    lora_alpha=self.lora_alpha,
                    lora_dropout=self.lora_dropout,
                    modules_to_save=["projector"]
                )
                self.model = PeftModel(self.model, lora_config)
                self.model.print_trainable_parameters()
            else:
                for name, param in self.model.named_parameters():
                    if "projector" in name:
                        param.requires_grad = True
                    else:
                        param.requires_grad = False
                self.print_trainable()
            pass


        # Setup optmizer + scheduler
        group_params = [
            {
                "params": [p for n, p in self.model.projector.named_parameters() if p.requires_grad], 
                "lr": 1e-3
            }
        ]
        if is_lora:
            group_params.append(
                {
                    "params": [p for n, p in self.model.named_parameters() if "lora" in n and p.requires_grad], 
                    "lr": 2e-4
                }
            )
        max_train_steps = (len(train_dataset) // self.effective_batch_size) * self.epochs
        test_frequency = (len(train_dataset) // self.batch_size) // 4
        optimizer = torch.optim.AdamW(
            group_params, 
            weight_decay=self.weight_decay,
            fused=True
        )
        self.model, optimizer = fabric.setup(self.model, optimizer)
        self.model.mark_forward_method("generate")
        scheduler = get_cosine_schedule_with_warmup(
            optimizer=optimizer,
            num_warmup_steps=int(0.03 * max_train_steps),
            num_training_steps=max_train_steps
        )
        train_loader, test_loader = fabric.setup_dataloaders(train_loader, test_loader)
        
        print("start training")
        for epoch in range(self.epochs):
            loss_dict = {
                "llm_loss_list": [],
                "diff_loss_list": []
            }
            for batch_idx, (train_image_ids, batch_train) in enumerate(train_loader):
                # start_time = time.perf_counter()
                # if batch_idx > 0:
                #     break
                is_accumulating = (batch_idx + 1) % self.accumulated_steps != 0
                self.model.train()

                # forward pass
                with fabric.no_backward_sync(self.model, enabled=is_accumulating):
                    
                    diff_loss = 0
                    # Get diff loss
                    if self.is_diff:
                        diff_loss = self.get_diff_loss(ori_values=batch_train['pixel_values'], syn_values=batch_train['syn_values'])
                        loss_dict['diff_loss_list'].append(diff_loss.detach().item())
                    
                    # Get normal loss
                    outputs = self.model(
                        input_ids=batch_train['input_ids'], 
                        attention_mask=batch_train['attention_mask'],
                        labels=batch_train['labels'],
                        pixel_values=batch_train['pixel_values']
                    )
                    # outputs = model(**batch_train, logits_to_keep=batch_train['labels'].shape[1])
                    llm_loss = outputs.loss / self.accumulated_steps
                    loss_dict['llm_loss_list'].append(llm_loss.detach().item())

                    loss = self.llm_scale*llm_loss + self.diff_scale*diff_loss
                    fabric.backward(loss)
                    # //////////////////////////////////////
                
                # Update param
                # end_time = time.perf_counter()
                if not is_accumulating:
                    optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad(set_to_none=True)

                    llm_loss_monitor = sum(loss_dict['llm_loss_list'][-self.accumulated_steps:])
                    diff_loss_monitor = sum(loss_dict['diff_loss_list'][-self.accumulated_steps:])
                    print(f"Batch: {batch_idx}/{len(train_loader)} | LLM loss: {llm_loss_monitor:.8f} | Diff loss: {diff_loss_monitor:.8f}")
                    
                # Run test
                if batch_idx == 0 or ((batch_idx + 1) % test_frequency == 0):
                    self.model.eval()
                    with torch.inference_mode():
                        for test_idx, (test_image_ids, batch_test) in enumerate(test_loader):
                            if test_idx > 0:
                                break
                            test_encoded = self.model.generate(batch_test['pixel_values'])
                            test_result = tokenizer.batch_decode(test_encoded, skip_special_tokens=True)
                            test_result = [text.replace('\n', '').strip() for text in test_result]
                            print("\n".join(test_result))
                # output = self.model(**inputs)
            if fabric.global_rank == 0:
                self.save_checkpoint(epoch, loss_dict, config=config)
                
    def test_namcap(self):
        fabric = self.load_fabric()
        model_path = None
        if self.model_name != "":
            model_path = os.path.join(CHECKPOINTS_FOLDER, self.model_name, self.epochs)
            projector_path = os.path.join(model_path, "projector.safetensors")
            lora_path = os.path.join(model_path, "adapter_config.json")
        # load processor
        image_processor, tokenizer = self.load_namcap_processor()
        
        # load config
        config, num_img_tokens = self.load_namcap_config(tokenizer)

        with fabric.init_module():
            self.model = NamCapModel(config, self.vis_model_id, self.txt_model_id)
            self.model.language_model.resize_token_embeddings(len(tokenizer))
            if os.path.exists(lora_path):
                self.model = PeftModel.from_pretrained(self.model, model_path)
            elif os.path.exists(projector_path):
                load_model(self.model.projector, projector_path)

        
        # train_dataset = ImageCaptioningDataset( split="train", processor=processor)
        test_dataset = ImageCaptioningDataset(dataset=f"namkha1032/{self.dataset}", split="test", load_diff=False)
        # test_dataset = load_dataset(f"namkha1032/{DATASET_COCO}", split="test")
        # test_dataset = test_dataset.map(partial(preprocess, split="test", processor=processor), batched=False)
        if 'debugpy' in sys.modules:
            num_workers = 0
        else:
            num_workers = 2
        test_loader = DataLoader(
            test_dataset, 
            shuffle=False, 
            batch_size=self.batch_size, 
            collate_fn=lambda x: collate_fn_namcap(x, tokenizer, image_processor, num_img_tokens),
            num_workers=num_workers,
            prefetch_factor=4 if num_workers > 0 else None,
            pin_memory=True,
            persistent_workers=True if num_workers > 0 else False)

        self.model = fabric.setup(self.model)
        test_loader = fabric.setup_dataloaders(test_loader)
        self.model.mark_forward_method("generate")

        gen_list = []
        self.model.eval()
        with torch.inference_mode():
            for test_idx, (image_ids, batch_test, syn_values) in enumerate(test_loader):
                start_time = time.perf_counter()
                test_encoded = self.model.generate(batch_test['pixel_values'])
                test_result = tokenizer.batch_decode(test_encoded, skip_special_tokens=True)
                # eval_gen_list.extend([text.replace('USER:  \nWrite a short caption for this image. ASSISTANT:', '').strip() for text in test_result])
                new_result = [{
                        "image_id": int(img),
                        "caption": text.replace('\n', '').strip()
                    } for img, text in zip(image_ids, test_result)
                ]
                gen_list.extend(new_result)
                end_time = time.perf_counter()
                exetime = end_time - start_time
                print(f"{exetime:.4f} {test_idx}/{len(test_loader)}: {new_result[0]['caption']}")
        
        with open(os.path.join(RESULT_FOLDER, f"{self.dataset}-{self.model_name if self.model_name != '' else 'llava-zero'}-{self.epochs}.json"), "w") as f:
            json.dump(gen_list, f, indent=4)
        print("finish testing")

if __name__ == "__main__":
    with log_wrap():
        Fire(CustomClass)

