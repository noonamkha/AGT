import torch
from torch.utils.data import DataLoader
from datasets import load_dataset
from transformers import (
    get_cosine_schedule_with_warmup,
    set_seed,
    CLIPImageProcessorFast,
    CLIPVisionModel,
    CLIPVisionConfig,
    GPT2Config,
    CLIPImageProcessorFast,
    GPT2TokenizerFast
)
from pycocotools.coco import COCO
from pycocoevalcap.eval import COCOEvalCap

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
from data.data_handle import ImageCaptioningDataset, collate_fn_namcap, NamCapDataset
from hyperparam import *
from lightning.fabric import Fabric
import math
from models.custom import NamCapConfig, NamCapModel
from dataclasses import dataclass, asdict
import matplotlib.pyplot as plt
import contextlib
import trackio
from safetensors.torch import load_file, save_file, load_model, save_model
from contextlib import nullcontext
print("finish loading lib")

os.environ["TOKENIZERS_PARALLELISM"] = "false"
torch.set_float32_matmul_precision('medium')
from func.lr_finder import LRFinder, TrainDataLoaderIter, ValDataLoaderIter
# torch.set_float32_matmul_precision('high')
# torch.backends.cuda.matmul.allow_tf32 = True
# torch.backends.cudnn.allow_tf32 = True



class CustomTrainIter(TrainDataLoaderIter):
    def inputs_labels_from_batch(self, batch_data):
        inputs = {key: value for key, value in batch_data[1].items() if key != 'syn_values'}
        labels = nn.functional.pad(batch_data[1]['labels'], (0, 1), value=-100)[..., 1:].contiguous().view(-1).to('cuda')
        pass
        return inputs, labels

@dataclass
class CustomClass:
    model_name: any = "namcap-pretrain"
    model_id: any = "namcap"
    vis_model_id: any = "openai/clip-vit-base-patch32"
    txt_model_id: any = "openai-community/gpt2"
    dataset: any ="coco-karpathy"
    target_layers: any=() # vision_model / vision_tower / multi_modal_projector / language_model
    pretrained_weight: any = ""

    is_diff: any = False
    finetune_type: any=() # lora / full
    architecture_type: any ="sym" # sym / asym
    distill_type: any ="ema" # ema / freeze / stop_grad
    feature_type: any ="full" # full / cls / pool /pooler
    loss_fn: any ="mse"

    lr_projector: any =2e-4
    lr_clip: any =2e-4
    wd_projector: any =0.01
    wd_clip: any =0.01
    warmup_ratio: any=0.03
    scheduler_factor: any=1
    diff_scale: any =1
    llm_scale: any =1
    
    epochs: any =1
    batch_size: any =2
    effective_batch_size: any = 32
    accumulated_steps: any = None
    num_workers: any = 4
    prefetch_factor: any = 8
    
    lora_rank: any =32
    lora_alpha: any =64
    lora_dropout: any =0.1
    
    precision: any='bf16-true'
    devices: any =(1,)
    is_val: any =False
    is_gen: any =False
    gen_freq: any =10
    is_trackio: any =False

    # legacy
    is_avg: any =False
    norm: any =True
    base_tau: any=0.996

    # Training variable
    pad_token: any = "<|pad|>"
    image_token: any = "<|image|>"
    model: any = None
    base_clip: any = None
    best_performance: any = 0

    # Init function

    def __post_init__(self):
        self.accumulated_steps = self.effective_batch_size // self.batch_size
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
        fabric = Fabric(accelerator="cuda", devices=self.devices, precision=self.precision,strategy="auto")
        fabric.launch()
        set_seed(42)
        fabric.seed_everything(42)
        return fabric

    def get_namcap_layers(self, config):
        gpt2_layers = config.txt_config.n_layer
        clip_layers = config.vis_config.num_hidden_layers

        gpt2_attn_c_attn = [f"language_model.transformer.h.{i}.attn.c_attn" for i in range(gpt2_layers)]
        gpt2_attn_c_proj = [f"language_model.transformer.h.{i}.attn.c_proj" for i in range(gpt2_layers)]
        gpt2_mlp_c_fc = [f"language_model.transformer.h.{i}.mlp.c_fc" for i in range(gpt2_layers)]
        gpt2_mlp_c_proj = [f"language_model.transformer.h.{i}.mlp.c_proj" for i in range(gpt2_layers)]

        clip_q_proj = [f"vision_model.encoder.layers.{i}.self_attn.q_proj" for i in range(clip_layers)]
        clip_k_proj = [f"vision_model.encoder.layers.{i}.self_attn.k_proj" for i in range(clip_layers)]
        clip_v_proj = [f"vision_model.encoder.layers.{i}.self_attn.v_proj" for i in range(clip_layers)]
        clip_out_proj = [f"vision_model.encoder.layers.{i}.self_attn.out_proj" for i in range(clip_layers)]
        clip_mlp = [f"vision_model.encoder.layers.{a}.mlp.fc{b}" for a in range(clip_layers) for b in range(1,3)]

        clip_param = clip_q_proj + clip_k_proj + clip_v_proj + clip_out_proj + clip_mlp
        clip_param = [f"vision_tower.{nam}" for nam in clip_param]

        return gpt2_attn_c_attn + gpt2_attn_c_proj + gpt2_mlp_c_fc + gpt2_mlp_c_proj + clip_param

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

    def get_diff_loss(self, ori_values, syn_values):
        if syn_values.ndim == 5:
            syn_values = syn_values.flatten(0, 1)  # merge dim 0 and 1
        pass
        get_hidden_states = False
        forward_model = self.model.vision_tower if hasattr(self.model, "vision_tower") else self.model
        ori_results = forward_model(ori_values, output_hidden_states=get_hidden_states)
        
        if self.finetune_type == "lora":
            with torch.no_grad(), self.model.disable_adapter() if self.distill_type == "freeze" else nullcontext():
                if self.distill_type == "ema":
                    self.model.set_adapter("ema")
                syn_results = forward_model(syn_values, output_hidden_states=get_hidden_states)
                self.model.set_adapter("default")
        else:
            with torch.no_grad():
                syn_results = self.base_clip(syn_values, output_hidden_states=get_hidden_states)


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

    def save_checkpoint(self, epoch, loss_dict, config=None, set_trainable=None):
        unwrapped_model = self.model.module
        saving_path = os.path.join(CHECKPOINTS_FOLDER, self.model_name, f"epoch_{epoch}")
        if config:
            config.save_pretrained(saving_path)
        if self.finetune_type == "lora":
            unwrapped_model.save_pretrained(saving_path, selected_adapters =['default'])
        # if isinstance(unwrapped_model, NamCapModel):
        else:
            set_trainable.add("projector")
            os.makedirs(saving_path, exist_ok=True)
            weight_tensors = {key: value for key, value in unwrapped_model.state_dict().items() if key.startswith(tuple(set_trainable))}
            save_file(weight_tensors,  os.path.join(saving_path, "namcap.safetensors"))
            # save_model(unwrapped_model.projector, os.path.join(saving_path, "projector.safetensors"))
        for loss_list, loss_value in loss_dict.items():
            with open(os.path.join(saving_path, f"{loss_list}.json"), "w", encoding='utf-8') as f:
                json.dump(loss_value, f,  indent=4)
        if epoch == "best":
            print("$"*200)
            print(f"Saving best model to {saving_path}")
        else:
            print(f"Saving model to {saving_path}")
    
    # Main functions
    def val_namcap(self, val_list):
        self.model.eval()
        val_loss_list = []
        with torch.inference_mode():
            for test_idx, (test_image_ids, batch_test) in enumerate(val_list):
                if test_idx > self.accumulated_steps:
                    break
                output_test = self.model(
                    input_ids=batch_test['input_ids'], 
                    attention_mask=batch_test['attention_mask'],
                    labels=batch_test['labels'],
                    pixel_values=batch_test['pixel_values']
                )
                eval_loss = output_test.loss / self.accumulated_steps
                val_loss_list.append(eval_loss.detach().item())
        return val_loss_list
        
    def train_namcap(self):
        fabric = self.load_fabric()
        # is_lora = "vision_tower" in self.target_layers or "language_model" in self.target_layers
        abc = nn.CrossEntropyLoss()
        # load processor
        image_processor, tokenizer = self.load_namcap_processor()
        
        # load model
        with fabric.init_module():
            config, num_img_tokens = self.load_namcap_config(tokenizer)
            self.model = NamCapModel(config, self.vis_model_id, self.txt_model_id)
            self.model.projector.init_weights()
            self.model.language_model.resize_token_embeddings(len(tokenizer))

            # set trainable weights
            set_trainable = set()
            trainable_layers = self.get_namcap_layers(config)
            for lay in trainable_layers:
                if lay.startswith(tuple(self.target_layers)):
                    set_trainable.add(lay)
                elif lay.startswith("vision_tower") and self.pretrained_weight != "":
                    set_trainable.add(lay)
            list_trainable = list(set_trainable)
            if self.finetune_type == "lora":
                lora_config = LoraConfig(
                    r=self.lora_rank,
                    target_modules= list_trainable,
                    lora_alpha=self.lora_alpha,
                    lora_dropout=self.lora_dropout,
                    modules_to_save=["projector"]
                )
                self.model = PeftModel(self.model, lora_config)
                self.model.print_trainable_parameters()
            else:
                if self.is_diff:
                    self.base_clip = CLIPVisionModel.from_pretrained(self.vis_model_id)
                    self.base_clip.eval()
                for name, param in self.model.named_parameters():
                    if name.startswith("language_model"):
                        pass
                    if "projector" in name or name.startswith(tuple(set_trainable)):
                        param.requires_grad = True
                    else:
                        param.requires_grad = False
                self.print_trainable()
            pass
        # Load dataset & dataloader
        if 'debugpy' in sys.modules:
        # if True:
            num_workers = 0
            prefetch_factor = None
            persistent_workers = False
        else:
            num_workers = self.num_workers
            prefetch_factor = self.prefetch_factor
            persistent_workers = True
        train_dataset = ImageCaptioningDataset(dataset=f"namkha1032/{self.dataset}", split="train", load_diff=self.is_diff)
        test_dataset = ImageCaptioningDataset(dataset=f"namkha1032/coco-karpathy", split="validation", load_diff=self.is_diff)
        # train_dataset = NamCapDataset(
        #     dataset=f"namkha1032/{self.dataset}", 
        #     split="train", 
        #     tokenizer=tokenizer,
        #     image_processor=image_processor,
        #     num_img_tokens=num_img_tokens,
        #     load_diff=self.is_diff)
        # test_dataset = NamCapDataset(
        #     dataset=f"namkha1032/coco-karpathy", 
        #     split="validation", 
        #     tokenizer=tokenizer,
        #     image_processor=image_processor,
        #     num_img_tokens=num_img_tokens,
        #     load_diff=self.is_diff)
        train_loader = DataLoader(
            train_dataset, 
            shuffle=False, 
            batch_size=self.batch_size,
            # collate_fn=lambda x: collate_fn_namcap(x, tokenizer, image_processor, num_img_tokens),
            num_workers=num_workers,
            prefetch_factor=prefetch_factor,
            pin_memory=True,
            drop_last=True,
            persistent_workers=persistent_workers)
        test_loader = DataLoader(
            test_dataset, 
            shuffle=False, 
            batch_size=self.batch_size,
            # collate_fn=lambda x: collate_fn_namcap(x, tokenizer, image_processor, num_img_tokens),
            # num_workers=num_workers if self.is_val else 0,
            # prefetch_factor=prefetch_factor if self.is_val else None,
            # pin_memory=True,
            # persistent_workers=persistent_workers if self.is_val else False,
            drop_last=False,
        )
        # Setup optmizer + scheduler
        group_params = [
            {
                "params": [p for n, p in self.model.projector.named_parameters() if p.requires_grad], 
                "lr": self.lr_projector,
                "weight_decay": self.wd_projector
            }
        ]
        if self.finetune_type=="lora":
            group_params.append(
                {
                    "params": [p for n, p in self.model.named_parameters() if "lora" in n and p.requires_grad], 
                    "lr": self.lr_clip,
                    "weight_decay": self.wd_clip
                }
            )
        else:
            if "vision_tower" in self.target_layers:
                group_params.append(
                    {
                        "params": [p for n, p in self.model.vision_tower.named_parameters() if p.requires_grad], 
                        "lr": 1e-5,
                        "weight_decay": self.wd_clip
                    }
                )
            if "language_model" in self.target_layers:
                group_params.append(
                    {
                        "params": [p for n, p in self.model.language_model.named_parameters() if p.requires_grad], 
                        "lr": 1e-5
                    }
                )

        max_train_steps = (len(train_dataset) // self.effective_batch_size) * (self.epochs // self.scheduler_factor)
        gen_frequency = (len(train_dataset) // self.batch_size) // self.gen_freq
        optimizer = torch.optim.AdamW(
            group_params,
            fused=True
        )
        self.model, optimizer = fabric.setup(self.model, optimizer)
        train_loader, test_loader = fabric.setup_dataloaders(train_loader, test_loader)
        self.model.mark_forward_method("generate")
        # test lr_finder
        # train_loader = CustomTrainIter(train_loader)
        # criterion = nn.CrossEntropyLoss()
        # lr_finder = LRFinder(self.model, optimizer, criterion, device="cuda")
        # lr_finder.range_test(
        #     train_loader, 
        #     # start_lr = 1e-7, 
        #     # end_lr=1, 
        #     # step_mode="linear",
        #     num_iter=100
        #     )
        # ax, suggest_lr = lr_finder.plot()
        # ax.figure.savefig("lr_plot.png", dpi=300, bbox_inches="tight")
        # print("suggest_lr: ", suggest_lr)
        # quit()
        # test lr_finder
        scheduler = get_cosine_schedule_with_warmup(
            optimizer=optimizer,
            num_warmup_steps=int(self.warmup_ratio * max_train_steps),
            num_training_steps=max_train_steps
        )
        batch_val_list = []
        for val_idx, (val_image_ids, batch_val) in enumerate(test_loader):
            if val_idx >= self.accumulated_steps:
                break
            batch_val_list.append((val_image_ids, batch_val))
        print("start training")
        coco_result = "coco-karpathy-val"
        for epoch in range(self.epochs):
            loss_dict = {
                "llm_loss_list": [],
                "diff_loss_list": [],
                "val_loss_list": []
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
                    fabric.clip_gradients(self.model, optimizer, max_norm=1.0)
                    # //////////////////////////////////////
                
                # Update param
                if not is_accumulating:
                    optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad(set_to_none=True)

                    # Run test
                    if self.is_val:
                        loss_dict['val_loss_list'].extend(self.val_namcap(batch_val_list))

                    llm_loss_monitor = sum(loss_dict['llm_loss_list'][-self.accumulated_steps:])
                    diff_loss_monitor = sum(loss_dict['diff_loss_list'][-self.accumulated_steps:])
                    eval_loss_monitor = sum(loss_dict['val_loss_list'][-self.accumulated_steps:]) if len(loss_dict['val_loss_list']) > 0 else 0
                    print(f"Batch: {batch_idx}/{len(train_loader)} | Diff loss: {diff_loss_monitor:.4f} | LLM loss: {llm_loss_monitor:.4f} | Val loss: {eval_loss_monitor:.4f} | Lr: {scheduler.get_lr()}")

                if self.is_gen and (batch_idx == 0 or ((batch_idx + 1) % gen_frequency == 0)):
                    print("Run generate...")
                    with torch.inference_mode():
                        gen_list = []
                        for test_idx, (test_image_ids, batch_test) in enumerate(batch_val_list):
                            # if test_idx > 0:
                            #     break
                            test_encoded = self.model.generate(batch_test['pixel_values'])
                            test_result = tokenizer.batch_decode(test_encoded, skip_special_tokens=True)
                            test_result = [text.replace('\n', '').strip() for text in test_result]
                            # print(test_encoded)
                            new_result = [{
                                    "image_id": int(img),
                                    "caption": text.replace('\n', '').strip()
                                } for img, text in zip(test_image_ids, test_result)
                            ]
                            if test_idx == 0:
                                print("\n".join(test_result[0:8]))
                            gen_list.extend(new_result)

                        start_time = time.perf_counter()
                        with open(os.devnull, 'w') as fnull:
                            with contextlib.redirect_stdout(fnull):
                                coco_result, my_result = self.load_coco(coco_result, gen_list)
                                coco_eval = self.bench_coco(coco_result, my_result)
                        end_time = time.perf_counter()
                        print(f"Benchmark time: {end_time-start_time:.2f}")
                        # val_loss = sum(self.val_namcap(batch_val_list))
                        if coco_eval['CIDEr'] > self.best_performance:
                            self.best_performance = coco_eval['CIDEr']
                            self.save_checkpoint("best", loss_dict, config=config, set_trainable=set_trainable)
            if fabric.global_rank == 0:
                print(f"Finish epoch {epoch}")
                self.save_checkpoint(epoch, loss_dict, config=config, set_trainable=set_trainable)
                
    def test_namcap(self):
        fabric = self.load_fabric()
        model_path = None
        if self.model_name != "":
            model_path = os.path.join(CHECKPOINTS_FOLDER, self.model_name, self.epochs)
            projector_path = os.path.join(model_path, "projector.safetensors")
            namcap_path = os.path.join(model_path, "namcap.safetensors")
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
            elif os.path.exists(namcap_path):
                model_weights = load_file(namcap_path)
                # load_model(self.model, namcap_path, strict=False)
                self.model.load_state_dict(model_weights, strict=False)

        
        # train_dataset = ImageCaptioningDataset( split="train", processor=processor)
        test_dataset = ImageCaptioningDataset(dataset=f"namkha1032/{self.dataset}", split="test", load_diff=False)
        # test_dataset = load_dataset(f"namkha1032/{DATASET_COCO}", split="test")
        # test_dataset = test_dataset.map(partial(preprocess, split="test", processor=processor), batched=False)
        
        if 'debugpy' in sys.modules:
            num_workers = 0
            prefetch_factor = None
            persistent_workers = False
        else:
            num_workers = 4
            prefetch_factor = 16
            persistent_workers = True

        test_loader = DataLoader(
            test_dataset, 
            shuffle=False, 
            batch_size=self.batch_size, 
            # collate_fn=lambda x: collate_fn_namcap(x, tokenizer, image_processor, num_img_tokens),
            num_workers=num_workers,
            prefetch_factor=prefetch_factor,
            pin_memory=True,
            persistent_workers=persistent_workers)

        self.model = fabric.setup(self.model)
        test_loader = fabric.setup_dataloaders(test_loader)
        self.model.mark_forward_method("generate")

        gen_list = []
        self.model.eval()
        with torch.inference_mode():
            for test_idx, (image_ids, batch_test) in enumerate(test_loader):
                test_encoded = self.model.generate(batch_test['pixel_values'])
                test_result = tokenizer.batch_decode(test_encoded, skip_special_tokens=True)
                # eval_gen_list.extend([text.replace('USER:  \nWrite a short caption for this image. ASSISTANT:', '').strip() for text in test_result])
                new_result = [{
                        "image_id": int(img),
                        "caption": text.replace('\n', '').strip()
                    } for img, text in zip(image_ids, test_result)
                ]
                gen_list.extend(new_result)
                print(f"{test_idx}/{len(test_loader)}: {new_result[0]['caption']}")
        
        file_path = os.path.join(RESULT_FOLDER, f"{self.dataset}-{self.model_name if self.model_name != '' else 'llava-zero'}-{self.epochs}.json")
        with open(file_path, "w") as f:
            json.dump(gen_list, f, indent=4)
        print("finish testing")
        print("Start benchmarking...")
        print(json.dumps(gen_list, indent=4))
        self.run_benchmark(result_file=gen_list, annotation_file=self.dataset)

    def load_coco(self, coco_result="coco-mini", my_result="llava-ema-cls-sim-first-01-epoch_0"):
        if isinstance(coco_result, str):
            anno_path = os.path.join(root_dir, f"projects/vlm-diff/annotations/{coco_result}.json")
            coco_result = COCO(anno_path)
        if isinstance(my_result, str):
            my_result = os.path.join(root_dir, f"projects/vlm-diff/results/{my_result}.json")
        my_result = coco_result.loadRes(my_result)
        return coco_result, my_result

    def bench_coco(self, coco_result, my_result):
        coco_eval = COCOEvalCap(coco_result, my_result)
        coco_eval.params['image_id'] = my_result.getImgIds()

        coco_eval.evaluate()
        result_str = " | ".join([f"{metric}: {score:.3f}" for metric, score in coco_eval.eval.items()])
        print(result_str)
        return coco_eval.eval

    def run_coco(self, coco_result="coco-mini", my_result="llava-ema-cls-sim-first-01-epoch_0"):
        coco_result, my_result = self.load_coco(coco_result, my_result)
        self.bench_coco(coco_result, my_result)

    def load_json(self):
        
        with open("/hpcfs/users/a1956473/projects/vlm-diff/cocokar/coco/dataset.json", 'r', encoding='utf-8') as file:
            # Parsing the file into a Python dictionary or list
            data = json.load(file)
        pass

if __name__ == "__main__":
    with log_wrap(ignore_libs=['pycocotools', 'pycocoevalcap']):
        Fire(CustomClass)
