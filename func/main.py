import torch
from torch.utils.data import DataLoader
from datasets import load_dataset
from transformers import (
    get_cosine_schedule_with_warmup,
    set_seed,
    CLIPImageProcessorFast,
    CLIPProcessor,
    CLIPModel,
    CLIPVisionModel,
    CLIPVisionConfig,
    GPT2Config,
    GPT2TokenizerFast,
    CLIPTextModelWithProjection,
    CLIPVisionModelWithProjection,
)
import copy
import json
from peft import (
    LoraConfig,
    PeftModel
)
from PIL import Image
from torchvision import transforms
import numpy as np
import torch.nn.functional as F
import torch.nn as nn
from fire import Fire
import os
import time
import sys
from hyperparam import *
import math
from models.custom import NamCapConfig, NamCapModel
from data.data_handle import ImageCaptioningDataset, collate_fn_namcap, NamCapDataset, ClipDataset, collate_fn_clip
from data.imagenet import *
from dataclasses import dataclass, asdict, fields
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from safetensors.torch import load_file, save_file, load_model, save_model
from contextlib import nullcontext
from multiprocessing import Process, Queue
from func.lr_finder import LRFinder, TrainDataLoaderIter, ValDataLoaderIter
from tqdm import tqdm
print("finish loading lib")
os.environ["TOKENIZERS_PARALLELISM"] = "false"
torch.set_float32_matmul_precision('high')


class CustomTrainIter(TrainDataLoaderIter):
    def inputs_labels_from_batch(self, batch_data):
        inputs = {key: value for key, value in batch_data[1].items() if key != 'syn_values'}
        labels = nn.functional.pad(batch_data[1]['labels'], (0, 1), value=-100)[..., 1:].contiguous().view(-1)
        pass
        return inputs, labels

@dataclass
class CustomClass:
    model_name: any = "namcap-pretrain"
    model_id: any = "namcap"
    vis_model_id: any = "openai/clip-vit-base-patch32"
    # vis_model_id: any = "openai/clip-vit-large-patch14"
    txt_model_id: any = "openai-community/gpt2-large"
    dataset: any ="coco-karpathy"
    target_layers: any=() # vision_model / vision_tower / multi_modal_projector / language_model
    pretrained_weight: any = ""
    variation: any = "32"
    is_augmented: any = False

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
    val_batch_size: any =2
    val_len: any=100
    accumulated_steps: any = None
    num_workers: any = 4
    prefetch_factor: any = 8
    is_shuffle: any = False
    
    lora_rank: any =32
    lora_alpha: any =64
    lora_dropout: any =0.1
    
    precision: any=32
    devices: any ="cuda:0"
    is_val: any =False
    is_gen: any =False
    gen_freq: any =10
    is_trackio: any =False
    is_find_lr: any =False

    gen_as_data: any = False
    max_train_samples: any = None
    max_steps: any = None
    log_freq: any = 10

    compare_base: any = True
    cls_dataset: any = "imagenet"
    cls_path: any = None
    cls_split: any = None
    cls_image_key: any = None
    cls_label_key: any = None

    # legacy
    is_avg: any =False
    norm: any =True
    base_tau: any=0.996

    # Training variable
    pad_token: any = "<|pad|>"
    image_token: any = "<|image|>"
    model: any = None
    base_clip: any = None
    best_cider: any = 0
    best_spice: any = 0
    best_all_cider: any = 0
    best_all_spice: any = 0

    # Test configuration
    do_sample: any=True
    num_beams: any=5
    top_p: any=0.9
    temperature: any=0.7
    repetition_penalty: any=1.0
    no_repeat_ngram_size: any=2

    def __post_init__(self):
        self.target_layers = self._as_tuple(self.target_layers)
        self.variation = self.vis_model_id[-2:]
        self.accumulated_steps = self.effective_batch_size // self.batch_size
        for key, value in asdict(self).items():
            print(f"{key}: {value}")
        print("------------------------------------------\n")
        self.precision = torch.float32 if self.precision == 32 else torch.bfloat16
    
    # def load_fabric(self):
    #     if self.is_trackio and 'debugpy' not in sys.modules:
    #         trackio.init(
    #             project=f"vlm-diff",
    #             name=f"train-{self.model_name}",
    #             config=asdict(self)
    #         )
    #     # precision = BitsandbytesPrecision(mode="nf4", dtype=torch.bfloat16)
    #     # fabric = Fabric(accelerator="cuda", devices=self.devices, plugins=precision)
    #     fabric = Fabric(accelerator="cuda", devices=self.devices, precision=self.precision,strategy="auto")
    #     fabric.launch()
    #     set_seed(42)
    #     fabric.seed_everything(42)
    #     return fabric

    @staticmethod
    def _as_tuple(value):
        if value is None:
            return ()
        if isinstance(value, str):
            return tuple(v.strip() for v in value.split(",") if v.strip())
        return tuple(v for v in value if v)

    def init_training(self):
        if self.is_trackio and 'debugpy' not in sys.modules:
            import trackio
            trackio.init(
                project=f"vlm-diff",
                name=f"train-{self.model_name}",
                config=asdict(self)
            )
        set_seed(42)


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
        config = NamCapConfig(
            vis_config, 
            txt_config, 
            pad_token_id=tokenizer.convert_tokens_to_ids(self.pad_token), 
            image_token_id=tokenizer.convert_tokens_to_ids(self.image_token),
            is_find_lr = self.is_find_lr)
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

    def transfer_tensor(self, tensor):
        return {key: value.to(device=self.devices, dtype=self.precision if value.dtype == torch.float32 else value.dtype) for key, value in tensor.items()}
    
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
            syn_features = F.normalize(syn_features, dim=-1)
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
        saving_path = os.path.join(CHECKPOINTS_FOLDER, self.model_name, epoch)
        if config:
            config.save_pretrained(saving_path)
        if self.finetune_type == "lora":
            self.model.save_pretrained(saving_path, selected_adapters =['default'])
        # if isinstance(unwrapped_model, NamCapModel):
        else:
            set_trainable.add("projector")
            os.makedirs(saving_path, exist_ok=True)
            weight_tensors = {key: value for key, value in self.model.state_dict().items() if key.startswith(tuple(set_trainable))}
            save_file(weight_tensors,  os.path.join(saving_path, "namcap.safetensors"))
            # save_model(unwrapped_model.projector, os.path.join(saving_path, "projector.safetensors"))
        for loss_list, loss_value in loss_dict.items():
            with open(os.path.join(saving_path, f"{loss_list}.json"), "w", encoding='utf-8') as f:
                json.dump(loss_value, f,  indent=4)
        print(f"Saving model {epoch} to {saving_path}")
    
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
        if not self.is_find_lr:
            self.init_training()
        # is_lora = "vision_tower" in self.target_layers or "language_model" in self.target_layers
        # load processor
        image_processor, tokenizer = self.load_namcap_processor()
        
        # load model
        config, num_img_tokens = self.load_namcap_config(tokenizer)
        self.model = NamCapModel(config, self.vis_model_id, self.txt_model_id).to(device=self.devices, dtype=self.precision)
        self.model.projector.init_weights()
        self.model.language_model.resize_token_embeddings(len(tokenizer))
        if self.pretrained_weight != "":
            namcap_path = os.path.join(CHECKPOINTS_FOLDER, self.pretrained_weight, "namcap.safetensors")
            model_weights = load_file(namcap_path)
            self.model.load_state_dict(model_weights, strict=False)
            # load_model(self.model, namcap_path, strict=False)
            pass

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
                modules_to_save=["projector"] if "projector" in self.target_layers else []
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
            persistent_workers = True if num_workers > 0 else False
        train_dataset = ImageCaptioningDataset(dataset=f"namkha1032/{self.dataset}", split="train", is_augmented = self.is_augmented, image_processor=image_processor)
        train_loader = DataLoader(
            train_dataset, 
            shuffle=self.is_shuffle, 
            batch_size=self.batch_size,
            num_workers=num_workers,
            prefetch_factor=prefetch_factor,
            pin_memory=True,
            drop_last=True,
            persistent_workers=persistent_workers)
        
        # Setup optmizer + scheduler
        group_params = []
        if "projector" in self.target_layers:
            group_params.append(
                {
                    "params": [p for n, p in self.model.projector.named_parameters() if p.requires_grad], 
                    "lr": self.lr_projector,
                    "weight_decay": self.wd_projector
                }
            )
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
        len_loader = len(train_loader)
        max_train_steps = (len(train_dataset) // self.effective_batch_size) * (self.epochs // self.scheduler_factor)
        gen_frequency = (len(train_dataset) // self.batch_size) // self.gen_freq
        optimizer = torch.optim.AdamW(
            group_params,
            fused=True
        )
        # test lr_finder
        if self.is_find_lr:
            train_loader = CustomTrainIter(train_loader)
            criterion = nn.CrossEntropyLoss()
            lr_finder = LRFinder(self.model, optimizer, criterion, device=self.devices)
            lr_finder.range_test(
                train_loader, 
                # start_lr = 1e-7,
                # end_lr=1, 
                # step_mode="linear",
                # num_iter=100,
                # accumulation_steps=self.accumulated_steps
                )
            ax, suggest_lr = lr_finder.plot()
            ax.figure.savefig("lr_plot.png", dpi=300, bbox_inches="tight")
            print("suggest_lr: ", suggest_lr)
            quit()
        # test lr_finder
        scheduler = get_cosine_schedule_with_warmup(
            optimizer=optimizer,
            num_warmup_steps=int(self.warmup_ratio * max_train_steps),
            num_training_steps=max_train_steps
        )

        # Load validation split
        val_len = self.val_len
        val_bs = self.val_batch_size
        val_step = val_len // val_bs
        with open(os.path.join(root_dir, 'projects/vlm-diff', f'coco_val_{val_len}.json'), 'r', encoding='utf-8') as file:
            id_list = json.load(file)
            id_list = [id_list[i:i+val_bs] for i in range(0, val_len, val_bs)]
        val_file = load_file(os.path.join(root_dir, 'projects/vlm-diff', f'coco_val_{val_len}.safetensors'))
        val_file = self.transfer_tensor(val_file)
        val_list = []
        for i in range(0, val_len, val_bs):
            val_item = {
                        "input_ids": val_file[f'input_ids_{self.variation}'][i: i+val_bs], 
                        "attention_mask": val_file[f'attention_mask_{self.variation}'][i: i+val_bs],
                        "labels": val_file['labels'][i: i+val_bs],
                        "pixel_values": val_file['pixel_values'][i: i+val_bs]
                    }
            val_list.append(val_item)


        # val_file = {
        #                 "input_ids": val_file[f'input_ids_{self.variation}'], 
        #                 "attention_mask": val_file[f'attention_mask_{self.variation}'],
        #                 "labels": val_file['labels'],
        #                 "pixel_values": val_file['pixel_values']
        #             }
        # val_file = {key: value.reshape(val_step, val_bs, *value.shape[1:]) for key, value in val_file.items()}
        

        print("start training")
        coco_result = "coco-karpathy"
        count_all = 0
        for epoch in range(self.epochs):
            loss_dict = {
                "llm_loss_list": [],
                "diff_loss_list": [],
                "val_loss_list": []
            }
            for batch_idx, (train_image_ids, batch_train) in enumerate(train_loader):
                batch_train = self.transfer_tensor(batch_train)
                # start_time = time.perf_counter()
                # if batch_idx > 0:
                #     break
                is_accumulating = (batch_idx + 1) % self.accumulated_steps != 0
                self.model.train()

                # forward pass
                diff_loss = 0
                # Get diff loss
                if self.is_diff:
                    diff_loss = self.get_diff_loss(ori_values=batch_train['pixel_values'], syn_values=batch_train['syn_values'])
                    loss_dict['diff_loss_list'].append(diff_loss.detach().item())
                
                # Get normal loss
                outputs = self.model(
                    input_ids=batch_train[f'input_ids_{self.variation}'], 
                    attention_mask=batch_train[f'attention_mask_{self.variation}'],
                    labels=batch_train['labels'],
                    pixel_values=batch_train['pixel_values']
                )
                llm_loss = outputs.loss / self.accumulated_steps
                loss_dict['llm_loss_list'].append(llm_loss.detach().item())

                loss = self.llm_scale*llm_loss + self.diff_scale*diff_loss
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                # //////////////////////////////////////
                
                # Update param
                if not is_accumulating:
                    optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad(set_to_none=True)

                    # Run test
                    if self.is_val:
                        self.model.eval()
                        with torch.inference_mode():
                            for val_idx in range(5):
                                batch_val = {key: value[val_idx] for key, value in val_file.items()}
                                output_test = self.model(**batch_val)
                                eval_loss = output_test.loss / self.accumulated_steps
                                loss_dict['val_loss_list'].append(eval_loss.detach().item())

                    llm_loss_monitor = sum(loss_dict['llm_loss_list'][-self.accumulated_steps:])
                    diff_loss_monitor = sum(loss_dict['diff_loss_list'][-self.accumulated_steps:])
                    eval_loss_monitor = sum(loss_dict['val_loss_list'][-self.accumulated_steps:]) if len(loss_dict['val_loss_list']) > 0 else 0
                    print(f"Batch: {batch_idx}/{len(train_loader)} | Diff loss: {diff_loss_monitor:.4f} | LLM loss: {llm_loss_monitor:.4f} | Val loss: {eval_loss_monitor:.4f} | Lr: {scheduler.get_lr()}")

                if self.is_gen and (batch_idx == 0 or ((batch_idx + 1) % gen_frequency == 0) or (batch_idx + 1 == len_loader)):
                    print(f"Run generate...{'for last epoch' if batch_idx + 1 == len_loader else ''}")
                    self.model.eval()
                    with torch.inference_mode():
                        gen_list = []
                        start_time = time.perf_counter()
                        for batch_idx, batch_val in zip(id_list, val_list):
                            # batch_val = {key: value[val_idx] for key, value in val_file.items()}
                            test_encoded = self.model.generate(batch_val['pixel_values'],
                                                                do_sample=self.do_sample,
                                                                num_beams=self.num_beams,
                                                                top_p=self.top_p,
                                                                temperature=self.temperature,
                                                                repetition_penalty=self.repetition_penalty,
                                                                no_repeat_ngram_size=self.no_repeat_ngram_size)
                            test_result = tokenizer.batch_decode(test_encoded, skip_special_tokens=True)
                            test_result = [text.replace('\n', '').strip() for text in test_result]
                            my_result = [{
                                    "image_id": int(img),
                                    "caption": text.replace('\n', '').strip()
                                } for img, text in zip(batch_idx, test_result)
                            ]
                            gen_list.extend(my_result)
                        end_time = time.perf_counter()
                        print(f"Generate time {end_time - start_time:.2f}")
                        print("\n".join([f"{item['image_id']} - {item['caption']}" for item in gen_list[0:8]]))
                        try:
                            q = Queue()
                            p = Process(target=self.run_coco, kwargs={
                                "coco_result": coco_result,
                                "my_result": gen_list,
                                "q": q
                            })
                            p.start()
                            p.join(timeout=300)
                            if p.is_alive():
                                print("Skipped: took longer than 300 seconds")
                                p.terminate()
                                p.join()
                            else:
                                coco_eval = q.get()
                                if coco_eval and (coco_eval['CIDEr'] > self.best_cider):
                                    self.best_cider = coco_eval['CIDEr']
                                    self.save_checkpoint("cider", loss_dict, config=config, set_trainable=set_trainable)
                                else:
                                    print(f"Weaker cider (best: {self.best_cider} | current: {coco_eval['CIDEr']})")
                                if coco_eval and (coco_eval['SPICE'] > self.best_spice):
                                    self.best_spice = coco_eval['SPICE']
                                    self.save_checkpoint("spice", loss_dict, config=config, set_trainable=set_trainable)
                                else:
                                    print(f"Weaker spice (best: {self.best_spice} | current: {coco_eval['SPICE']})")
                                best_all_condition = coco_eval and coco_eval['CIDEr'] > 1 and coco_eval['SPICE'] > 0.2
                                if best_all_condition:
                                    self.save_checkpoint(f"all/{count_all}", loss_dict, config=config, set_trainable=set_trainable)
                                    count_all += 1
                                else:
                                    print(f"Weaker all")
                        except Exception as e:
                            print(f"Error in coco val: {e}")
            print(f"Finish epoch {epoch}")
            self.save_checkpoint(f"{epoch}", loss_dict, config=config, set_trainable=set_trainable)
      
    def build_namcap(self, tokenizer):
        config, num_img_tokens = self.load_namcap_config(tokenizer)
        model = NamCapModel(config, self.vis_model_id, self.txt_model_id)
        model.projector.init_weights()
        model.language_model.resize_token_embeddings(len(tokenizer))
        if self.pretrained_weight:
            weight_path = os.path.join(CHECKPOINTS_FOLDER, self.pretrained_weight, "namcap.safetensors")
            weights = load_file(weight_path)
            model.load_state_dict(weights, strict=False)
            print(f"Loaded {len(weights)} pretrained tensors from {weight_path}")
        return config, model.to(device=self.devices, dtype=self.precision)

    def setup_trainable(self, model, config):
        train_projector = "projector" in self.target_layers
        train_vision = "vision_tower" in self.target_layers
        train_llm = "language_model" in self.target_layers
        for param in model.parameters():
            param.requires_grad = False
        lora_targets = [lay for lay in self.find_lora_targets(model) if lay.startswith(self.target_layers)]
        if self.finetune_type == "lora" and lora_targets:
            lora_config = LoraConfig(
                r=self.lora_rank,
                target_modules=lora_targets,
                lora_alpha=self.lora_alpha,
                lora_dropout=self.lora_dropout,
                modules_to_save=["projector"] if train_projector else None,
            )
            model = PeftModel(model, lora_config)
        else:
            for name, param in model.named_parameters():
                if (train_projector and name.startswith("projector")) \
                        or (train_vision and name.startswith("vision_tower")) \
                        or (train_llm and name.startswith("language_model")):
                    param.requires_grad = True
        self.model = model
        self.print_trainable()
        return model

    @staticmethod
    def find_lora_targets(model):
        vision_suffixes = (".self_attn.q_proj", ".self_attn.k_proj", ".self_attn.v_proj", ".self_attn.out_proj",
                           ".mlp.fc1", ".mlp.fc2")
        gpt2_suffixes = (".attn.c_attn", ".attn.c_proj", ".mlp.c_fc", ".mlp.c_proj")
        targets = []
        for name, _ in model.named_modules():
            if name.startswith("vision_tower") and ".encoder.layers." in name and name.endswith(vision_suffixes):
                targets.append(name)
            elif name.startswith("language_model") and ".h." in name and name.endswith(gpt2_suffixes):
                targets.append(name)
        return targets

    def build_optimizer(self):
        projector, others = [], []
        for name, param in self.model.named_parameters():
            if not param.requires_grad:
                continue
            (projector if "projector" in name else others).append(param)
        group_params = []
        if projector:
            group_params.append({"params": projector, "lr": self.lr_projector, "weight_decay": self.wd_projector})
        if others:
            group_params.append({"params": others, "lr": self.lr_clip, "weight_decay": self.wd_clip})
        print(f"Optimizer: {len(projector)} projector tensors (lr {self.lr_projector}) | "
              f"{len(others)} encoder tensors (lr {self.lr_clip})")
        return torch.optim.AdamW(group_params, fused=torch.cuda.is_available())

    def student_vision(self):
        return self.model.vision_tower

    def build_teacher(self):
        if self.distill_type == "stop_grad":
            return None
        if self.distill_type == "ema":
            teacher = copy.deepcopy(self.student_vision())
        else:
            teacher = CLIPVisionModel.from_pretrained(self.vis_model_id).to(device=self.devices, dtype=self.precision)
        teacher.eval()
        for param in teacher.parameters():
            param.requires_grad = False
        if self.distill_type == "ema":
            teacher_params = dict(teacher.named_parameters())
            self.ema_pairs = [(teacher_params[name], param) for name, param in self.student_vision().named_parameters()
                              if param.requires_grad]
            print(f"EMA teacher tracks {len(self.ema_pairs)} student tensors (base_tau={self.base_tau})")
        return teacher

    @torch.no_grad()
    def update_teacher(self, step, total_steps):
        if self.teacher is None or self.distill_type != "ema":
            return
        tau =1 - (1 - self.base_tau) * (math.cos(math.pi * step / total_steps) + 1) / 2
        for teacher_param, student_param in self.ema_pairs:
            teacher_param.data.mul_(tau).add_(student_param.data, alpha=1 - tau)

    @torch.no_grad()
    def teacher_forward(self, pixel_values):
        if self.teacher is not None:
            return self.teacher(pixel_values)
        student = self.student_vision()
        was_training = student.training
        student.eval()
        outputs = student(pixel_values)
        student.train(was_training)
        return outputs

    def select_feature(self, outputs):
        if self.feature_type == "cls":
            return outputs.last_hidden_state[:, 0, :]
        if self.feature_type == "pooler":
            return outputs.pooler_output
        if self.feature_type == "pool":
            return outputs.last_hidden_state[:, 1:, :].mean(dim=-2)
        return outputs.last_hidden_state[:, 1:, :]

    def get_syn_values(self, batch):
        if "syn_uint8" in batch:
            syn = batch["syn_uint8"].float().div_(255.0)
            mean = torch.tensor(self.image_mean, device=syn.device).view(1, 1, 3, 1, 1)
            std = torch.tensor(self.image_std, device=syn.device).view(1, 1, 3, 1, 1)
            return ((syn - mean) / std).to(self.precision)
        if "syn_values" in batch:
            return batch["syn_values"]
        return None

    def get_align_loss(self, v_real, syn_values):
        batch_size, num_gen = syn_values.shape[:2]
        with torch.no_grad():
            v_gen = self.select_feature(self.teacher_forward(syn_values.flatten(0, 1)))
            v_gen = F.normalize(v_gen.float(), dim=-1).view(batch_size, num_gen, *v_gen.shape[1:])
            if self.is_avg:
                v_gen = F.normalize(v_gen.mean(dim=1), dim=-1)
        v_real = F.normalize(v_real.float(), dim=-1)
        if not self.is_avg:
            v_real = v_real.unsqueeze(1).expand_as(v_gen)
        if self.loss_fn == "mse":
            return F.mse_loss(v_real, v_gen)
        return (2 - 2 * (v_real * v_gen).sum(dim=-1)).mean()

    def load_val_subset(self):
        base = os.path.join(PROJECT_DIR, f"{self.dataset}_val_{self.val_len}")
        split = open(base + ".split").read().strip() if os.path.exists(base + ".split") else "validation"
        annotation = self.dataset if split == "test" else f"{self.dataset}-{split}"
        if not os.path.exists(base + ".json") and "coco" in self.dataset:
            base, annotation = os.path.join(PROJECT_DIR, f"coco_val_{self.val_len}"), "coco-karpathy"
        with open(base + ".json", "r", encoding="utf-8") as f:
            image_ids = json.load(f)
        tensors = self.transfer_tensor(load_file(base + ".safetensors"))
        val_list, id_list = [], []
        for i in range(0, len(image_ids), self.val_batch_size):
            sl = slice(i, i + self.val_batch_size)
            val_list.append({
                "input_ids": tensors[f"input_ids_{self.variation}"][sl],
                "attention_mask": tensors[f"attention_mask_{self.variation}"][sl],
                "labels": tensors["labels"][sl],
                "pixel_values": tensors["pixel_values"][sl],
            })
            id_list.append(image_ids[sl])
        return id_list, val_list, annotation

    def val_caption_loss(self, val_list):
        self.model.eval()
        with torch.inference_mode():
            losses = [self.model(**batch).loss.item() for batch in val_list]
        return float(np.mean(losses))

    def generate_captions(self, id_list, val_list, tokenizer):
        gen_list = []
        for image_ids, batch_val in zip(id_list, val_list):
            encoded = self.model.generate(batch_val['pixel_values'],
                                          do_sample=self.do_sample,
                                          num_beams=self.num_beams,
                                          top_p=self.top_p,
                                          temperature=self.temperature,
                                          repetition_penalty=self.repetition_penalty,
                                          no_repeat_ngram_size=self.no_repeat_ngram_size)
            texts = tokenizer.batch_decode(encoded, skip_special_tokens=True)
            gen_list.extend({"image_id": int(img), "caption": text.replace('\n', '').strip()}
                            for img, text in zip(image_ids, texts))
        return gen_list

    def coco_metrics_subprocess(self, annotation, gen_list, timeout=300):
        q = Queue()
        p = Process(target=self.run_coco, kwargs={"coco_result": annotation, "my_result": gen_list, "q": q})
        p.start()
        p.join(timeout=timeout)
        if p.is_alive():
            print(f"Skipped: caption evaluation took longer than {timeout} seconds")
            p.terminate()
            p.join()
            return None
        return q.get() if not q.empty() else None

    def save_namcapdiff_checkpoint(self, tag, loss_dict, config):
        saving_path = os.path.join(CHECKPOINTS_FOLDER, self.model_name, str(tag))
        os.makedirs(saving_path, exist_ok=True)
        if isinstance(self.model, PeftModel):
            self.model.save_pretrained(saving_path)
        else:
            state = self.model.state_dict()
            keep = {name for name, param in self.model.named_parameters() if param.requires_grad}
            weights = {k: v.contiguous() for k, v in state.items() if k in keep or k.startswith("projector")}
            save_file(weights, os.path.join(saving_path, "namcap.safetensors"))
        try:
            config.save_pretrained(saving_path)
        except Exception as e:
            print(f"Could not save config: {e}")
        args = {f.name: (getattr(self, f.name) if isinstance(getattr(self, f.name), (int, float, str, bool, type(None), list, tuple))
                         else str(getattr(self, f.name)))
                for f in fields(self) if f.name not in ("model", "base_clip")}
        with open(os.path.join(saving_path, "train_args.json"), "w", encoding="utf-8") as f:
            json.dump(args, f, indent=4)
        for loss_name, loss_value in loss_dict.items():
            with open(os.path.join(saving_path, f"{loss_name}.json"), "w", encoding="utf-8") as f:
                json.dump(loss_value, f)
        print(f"Saving model {tag} to {saving_path}")

    def train_namcapdiff(self):
        self.init_training()
        image_processor, tokenizer = self.load_namcap_processor()
        self.image_mean, self.image_std = list(image_processor.image_mean), list(image_processor.image_std)

        config, model = self.build_namcap(tokenizer)
        self.setup_trainable(model, config)
        self.teacher = None
        if self.is_diff:
            self.teacher = self.build_teacher()

        debug = 'debugpy' in sys.modules
        num_workers = 0 if debug else self.num_workers
        need_targets = self.is_diff or self.gen_as_data
        train_dataset = ImageCaptioningDataset(
            dataset=f"{HF_NAMESPACE}/{self.dataset}", split="train", load_diff=need_targets,
            is_augmented=self.is_augmented, image_processor=image_processor, max_samples=self.max_train_samples)
        train_loader = DataLoader(
            train_dataset,
            shuffle=self.is_shuffle,
            batch_size=self.batch_size,
            num_workers=num_workers,
            prefetch_factor=self.prefetch_factor if num_workers > 0 else None,
            pin_memory=True,
            drop_last=True,
            persistent_workers=num_workers > 0)

        optimizer = self.build_optimizer()
        trainable_params = [p for p in self.model.parameters() if p.requires_grad]
        steps_per_epoch = len(train_loader) // self.accumulated_steps
        total_steps = max(1, steps_per_epoch * self.epochs // self.scheduler_factor)
        if self.max_steps:
            total_steps = min(total_steps, int(self.max_steps))
        scheduler = get_cosine_schedule_with_warmup(
            optimizer=optimizer,
            num_warmup_steps=int(self.warmup_ratio * total_steps),
            num_training_steps=total_steps)
        print(f"{len(train_dataset)} samples | {steps_per_epoch} optimizer steps/epoch | {total_steps} total steps | "
              f"L = {self.llm_scale}*L_cap" + (f" + {self.diff_scale}*L_align ({self.distill_type} teacher)" if self.is_diff else ""))

        if self.is_gen:
            id_list, val_list, annotation = self.load_val_subset()
            gen_every = max(1, len(train_loader) // max(1, self.gen_freq))

        global_step = 0
        stop = False
        for epoch in range(self.epochs):
            loss_dict = {"llm_loss_list": [], "diff_loss_list": [], "val_loss_list": []}
            self.model.train()
            for batch_idx, (train_image_ids, batch) in enumerate(train_loader):
                batch = self.transfer_tensor(batch)
                input_ids = batch[f'input_ids_{self.variation}']
                attention_mask = batch[f'attention_mask_{self.variation}']
                labels = batch['labels']
                pixel_values = batch['pixel_values']
                batch_size = pixel_values.shape[0]
                syn_values = self.get_syn_values(batch) if need_targets else None

                if self.gen_as_data:
                    pick = torch.randint(syn_values.shape[1], (batch_size,), device=syn_values.device)
                    gen_pixels = syn_values[torch.arange(batch_size, device=syn_values.device), pick]
                    pixel_values = torch.cat([pixel_values, gen_pixels])
                    input_ids, attention_mask, labels = (torch.cat([t, t]) for t in (input_ids, attention_mask, labels))

                outputs, vision_outputs = self.model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=labels,
                    pixel_values=pixel_values,
                    return_vision_outputs=True)
                llm_loss = outputs.loss
                loss = self.llm_scale * llm_loss
                if self.is_diff:
                    v_real = self.select_feature(vision_outputs)[:batch_size]
                    diff_loss = self.get_align_loss(v_real, syn_values)
                    loss = loss + self.diff_scale * diff_loss
                    loss_dict['diff_loss_list'].append(diff_loss.item())
                loss_dict['llm_loss_list'].append(llm_loss.item())
                (loss / self.accumulated_steps).backward()

                if (batch_idx + 1) % self.accumulated_steps == 0:
                    torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0)
                    optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad(set_to_none=True)
                    global_step += 1
                    self.update_teacher(global_step, total_steps)

                    if global_step % self.log_freq == 0 or global_step == 1:
                        n = self.accumulated_steps * self.log_freq
                        llm_avg = float(np.mean(loss_dict['llm_loss_list'][-n:]))
                        diff_avg = float(np.mean(loss_dict['diff_loss_list'][-n:])) if loss_dict['diff_loss_list'] else 0.0
                        msg = (f"Epoch {epoch} | Batch {batch_idx + 1}/{len(train_loader)} | Step {global_step}/{total_steps} | "
                               f"L_cap {llm_avg:.4f} | L_align {diff_avg:.4f} | lr {[round(lr, 8) for lr in scheduler.get_last_lr()]}")
                        if self.is_val and self.is_gen:
                            val_loss = self.val_caption_loss(val_list)
                            loss_dict['val_loss_list'].append(val_loss)
                            msg += f" | Val {val_loss:.4f}"
                            self.model.train()
                        print(msg, flush=True)
                        if self.is_trackio and not debug:
                            import trackio
                            trackio.log({"L_cap": llm_avg, "L_align": diff_avg, "step": global_step})
                    if self.max_steps and global_step >= int(self.max_steps):
                        stop = True

                is_last = stop or batch_idx + 1 == len(train_loader)
                if self.is_gen and ((epoch == 0 and batch_idx == 0) or (batch_idx + 1) % gen_every == 0 or is_last):
                    self.model.eval()
                    start_time = time.perf_counter()
                    with torch.inference_mode():
                        gen_list = self.generate_captions(id_list, val_list, tokenizer)
                    print(f"Generate time {time.perf_counter() - start_time:.2f}")
                    print("\n".join(f"{item['image_id']} - {item['caption']}" for item in gen_list[:8]))
                    coco_eval = self.coco_metrics_subprocess(annotation, gen_list)
                    if coco_eval:
                        if coco_eval['CIDEr'] > self.best_cider:
                            self.best_cider = coco_eval['CIDEr']
                            self.save_namcapdiff_checkpoint("cider", loss_dict, config)
                        if coco_eval['SPICE'] > self.best_spice:
                            self.best_spice = coco_eval['SPICE']
                            self.save_namcapdiff_checkpoint("spice", loss_dict, config)
                        print(f"Best CIDEr {self.best_cider:.4f} | best SPICE {self.best_spice:.4f}")
                    self.model.train()
                if stop:
                    break
            print(f"Finish epoch {epoch}")
            self.save_namcapdiff_checkpoint(f"{epoch}", loss_dict, config)
            if stop:
                break
        print("finish training")

    def test_namcap(self):
        self.init_training()
        model_path = None
        projector_path = namcap_path = lora_path = ""
        if self.model_name != "":
            model_path = os.path.join(CHECKPOINTS_FOLDER, self.model_name, str(self.epochs))
            projector_path = os.path.join(model_path, "projector.safetensors")
            namcap_path = os.path.join(model_path, "namcap.safetensors")
            lora_path = os.path.join(model_path, "adapter_config.json")
        # load processor
        image_processor, tokenizer = self.load_namcap_processor()
        
        # load config
        config, num_img_tokens = self.load_namcap_config(tokenizer)

        self.model = NamCapModel(config, self.vis_model_id, self.txt_model_id).to(device=self.devices, dtype=self.precision)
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
        test_dataset = ImageCaptioningDataset(dataset=f"{HF_NAMESPACE}/{self.dataset}", split="test", load_diff=False)
        # test_dataset = load_dataset(f"namkha1032/{DATASET_COCO}", split="test")
        # test_dataset = test_dataset.map(partial(preprocess, split="test", processor=processor), batched=False)
        
        if 'debugpy' in sys.modules:
            num_workers = 0
            prefetch_factor = None
            persistent_workers = False
        else:
            num_workers = self.num_workers
            prefetch_factor = self.prefetch_factor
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
        gen_list = []
        self.model.eval()
        with torch.inference_mode():
            for test_idx, (image_ids, batch_test) in enumerate(test_loader):
                batch_test = self.transfer_tensor(batch_test)
                test_encoded = self.model.generate(batch_test['pixel_values'],
                                                    do_sample=self.do_sample,
                                                    num_beams=self.num_beams,
                                                    top_p=self.top_p,
                                                    temperature=self.temperature,
                                                    repetition_penalty=self.repetition_penalty,
                                                    no_repeat_ngram_size=self.no_repeat_ngram_size)
                test_result = tokenizer.batch_decode(test_encoded, skip_special_tokens=True)
                # eval_gen_list.extend([text.replace('USER:  \nWrite a short caption for this image. ASSISTANT:', '').strip() for text in test_result])
                new_result = [{
                        "image_id": int(img),
                        "caption": text.replace('\n', '').strip()
                    } for img, text in zip(image_ids, test_result)
                ]
                gen_list.extend(new_result)
                print(f"{test_idx}/{len(test_loader)}: {new_result[0]['caption']}")
        
        os.makedirs(RESULT_FOLDER, exist_ok=True)
        file_path = os.path.join(RESULT_FOLDER, f"{self.dataset}-{self.model_name if self.model_name != '' else 'llava-zero'}-{self.epochs}.json")
        with open(file_path, "w") as f:
            json.dump(gen_list, f, indent=4)
        print("finish testing")
        print("Start benchmarking...")
        # print(json.dumps(gen_list, indent=4))
        self.run_coco(my_result=gen_list, coco_result=self.dataset)

    def load_coco(self, coco_result="coco-mini", my_result="llava-ema-cls-sim-first-01-epoch_0"):
        from pycocotools.coco import COCO
        if isinstance(coco_result, str):
            anno_path = os.path.join(ANNOTATIONS_FOLDER, f"{coco_result}.json")
            coco_result = COCO(anno_path)
        if isinstance(my_result, str):
            my_result = os.path.join(RESULT_FOLDER, f"{my_result}.json")
        my_result = coco_result.loadRes(my_result)
        return coco_result, my_result

    def bench_coco(self, coco_result, my_result):
        from pycocoevalcap.eval import COCOEvalCap
        coco_eval = COCOEvalCap(coco_result, my_result)
        coco_eval.params['image_id'] = my_result.getImgIds()

        coco_eval.evaluate()
        result_str = " | ".join([f"{metric}: {score:.3f}" for metric, score in coco_eval.eval.items()])
        print(result_str)
        return coco_eval.eval

    def run_coco(self, coco_result="coco-mini", my_result="llava-ema-cls-sim-first-01-epoch_0", q=None):
        start_time = time.perf_counter()
        coco_result, my_result = self.load_coco(coco_result, my_result)
        coco_eval = self.bench_coco(coco_result, my_result)
        end_time = time.perf_counter()
        print(f"Benchmark time: {end_time-start_time:.2f}")
        if q:
            q.put(coco_eval)

    def load_json(self):
        
        with open("/hpcfs/users/a1956473/projects/vlm-diff/cocokar/coco/dataset.json", 'r', encoding='utf-8') as file:
            # Parsing the file into a Python dictionary or list
            data = json.load(file)
        pass

    def checkpoint_path(self):
        return os.path.join(CHECKPOINTS_FOLDER, self.model_name, str(self.epochs)) if self.model_name else None

    @staticmethod
    def merge_student_weights(vision, model_path):
        adapter_cfg_path = os.path.join(model_path, "adapter_config.json")
        namcap_path = os.path.join(model_path, "namcap.safetensors")
        modules = dict(vision.named_modules())
        if os.path.isfile(adapter_cfg_path):
            with open(adapter_cfg_path) as f:
                cfg = json.load(f)
            r, alpha = cfg["r"], cfg["lora_alpha"]
            scaling = alpha / math.sqrt(r) if cfg.get("use_rslora") else alpha / r
            weights = {k.replace(".default.", "."): v for k, v in
                       load_file(os.path.join(model_path, "adapter_model.safetensors")).items()}
            merged = 0
            for key, lora_a in weights.items():
                if "vision_tower." not in key or not key.endswith(".lora_A.weight"):
                    continue
                prefix = key[:-len(".lora_A.weight")]
                lora_b = weights[prefix + ".lora_B.weight"]
                module = modules[CustomClass._resolve_vision_name(prefix.split("vision_tower.", 1)[1], modules)]
                delta = scaling * (lora_b.float() @ lora_a.float())
                module.weight.data += delta.to(device=module.weight.device, dtype=module.weight.dtype)
                merged += 1
            print(f"Merged {merged} LoRA modules (scaling {scaling}) from {model_path}")
        else:
            state_keys = vision.state_dict()
            weights = {CustomClass._resolve_vision_name(k.split("vision_tower.", 1)[1], state_keys): v
                       for k, v in load_file(namcap_path).items() if k.startswith("vision_tower.")}
            vision.load_state_dict(weights, strict=False)
            print(f"Loaded {len(weights)} vision tensors from {namcap_path}")
        return vision

    @staticmethod
    def _resolve_vision_name(name, available):
        for candidate in (name, f"vision_model.{name}", name.removeprefix("vision_model.")):
            if candidate in available:
                return candidate
        return name

    def load_aligned_vision(self, model_path=None):
        vision = CLIPVisionModelWithProjection.from_pretrained(self.vis_model_id)
        if model_path:
            self.merge_student_weights(vision, model_path)
        return vision.to(device=self.devices, dtype=self.precision).eval()

    def zero_shot_encoders(self):
        encoders = {}
        if self.compare_base:
            encoders["CLIP"] = self.load_aligned_vision(None)
        if self.model_name:
            encoders["CLIP + ours"] = self.load_aligned_vision(self.checkpoint_path())
        return encoders

    def _loader(self, data, collate_fn):
        num_workers = 0 if 'debugpy' in sys.modules else self.num_workers
        return DataLoader(data, batch_size=self.batch_size, shuffle=False, num_workers=num_workers,
                          prefetch_factor=self.prefetch_factor if num_workers > 0 else None, collate_fn=collate_fn)

    def run_retrieval(self, split="test"):
        self.init_training()
        processor = CLIPProcessor.from_pretrained(self.vis_model_id)
        data = load_dataset(f"{HF_NAMESPACE}/{self.dataset}", split=split)
        clip_text = CLIPTextModelWithProjection.from_pretrained(self.vis_model_id).to(device=self.devices, dtype=self.precision).eval()
        encoders = self.zero_shot_encoders()

        def collate(batch):
            pixel_values = processor(images=[x['image'].convert("RGB") for x in batch], return_tensors='pt')['pixel_values']
            return pixel_values, [[c.strip() for c in x['captions'][:5]] for x in batch]

        img_feats = {name: [] for name in encoders}
        txt_feats, txt2img = [], []
        num_images = 0
        with torch.inference_mode():
            for pixel_values, captions in tqdm(self._loader(data, collate), desc="retrieval"):
                pixel_values = pixel_values.to(device=self.devices, dtype=self.precision)
                for name, encoder in encoders.items():
                    img_feats[name].append(F.normalize(encoder(pixel_values=pixel_values).image_embeds.float(), dim=-1))
                flat = [c for caps in captions for c in caps]
                txt2img.extend(num_images + i for i, caps in enumerate(captions) for _ in caps)
                num_images += len(captions)
                tokens = processor.tokenizer(flat, padding=True, truncation=True, max_length=77, return_tensors='pt').to(self.devices)
                txt_feats.append(F.normalize(clip_text(**tokens).text_embeds.float(), dim=-1))
        txt_feats = torch.cat(txt_feats)
        txt2img = torch.tensor(txt2img, device=txt_feats.device)
        results = {}
        for name, feats in img_feats.items():
            sim = torch.cat(feats) @ txt_feats.T
            i2t_top = txt2img[sim.topk(10, dim=1).indices]
            t2i_top = sim.T.topk(10, dim=1).indices
            img_index = torch.arange(sim.shape[0], device=sim.device).unsqueeze(1)
            results[name] = {
                **{f"I2T_R@{k}": (i2t_top[:, :k] == img_index).any(1).float().mean().item() * 100 for k in (1, 5, 10)},
                **{f"T2I_R@{k}": (t2i_top[:, :k] == txt2img.unsqueeze(1)).any(1).float().mean().item() * 100 for k in (1, 5, 10)},
            }
            print(f"{name:>12} | " + " | ".join(f"{k}: {v:.2f}" for k, v in results[name].items()))
        self._save_eval_results(f"retrieval-{self.dataset}", results)
        return results

    ZS_CLS_DATASETS = {
        "imagenet": {"path": "ILSVRC/imagenet-1k", "split": "validation", "image_key": "image", "label_key": "label"},
        "caltech101": {"path": "flwrlabs/caltech101", "split": "train", "image_key": "image", "label_key": "label"},
        "sun397": {"path": "tanganke/sun397", "split": "test", "image_key": "image", "label_key": "label"},
    }

    @staticmethod
    def _clean_classname(name):
        name = name.split("/")[-1] if name.startswith("/") else name
        return name.replace("_", " ").strip()

    def image_classification(self):
        self.init_training()
        spec = dict(self.ZS_CLS_DATASETS.get(self.cls_dataset, {}))
        for key in ("path", "split", "image_key", "label_key"):
            if getattr(self, f"cls_{key}") is not None:
                spec[key] = getattr(self, f"cls_{key}")
        data = load_dataset(spec["path"], split=spec["split"])
        if self.cls_dataset == "imagenet":
            classnames, templates = imagenet_classes, imagenet_templates
        else:
            classnames = [self._clean_classname(n) for n in data.features[spec["label_key"]].names]
            templates = ["a photo of a {}.", "a photo of the {}.", "a photo of my {}.", "a good photo of a {}."]
        print(f"{self.cls_dataset}: {len(data)} images, {len(classnames)} classes, {len(templates)} templates")

        processor = CLIPProcessor.from_pretrained(self.vis_model_id)
        clip_text = CLIPTextModelWithProjection.from_pretrained(self.vis_model_id).to(device=self.devices, dtype=self.precision).eval()
        with torch.inference_mode():
            zeroshot_weights = []
            for classname in tqdm(classnames, desc="text classifier"):
                tokens = processor.tokenizer([t.format(classname) for t in templates], padding=True,
                                             truncation=True, max_length=77, return_tensors='pt').to(self.devices)
                emb = F.normalize(clip_text(**tokens).text_embeds.float(), dim=-1).mean(dim=0)
                zeroshot_weights.append(F.normalize(emb, dim=-1))
            zeroshot_weights = torch.stack(zeroshot_weights, dim=1)
        del clip_text
        encoders = self.zero_shot_encoders()

        def collate(batch):
            pixel_values = processor(images=[x[spec["image_key"]].convert("RGB") for x in batch], return_tensors='pt')['pixel_values']
            return pixel_values, torch.tensor([x[spec["label_key"]] for x in batch])

        correct = {name: 0 for name in encoders}
        total = 0
        with torch.inference_mode():
            for pixel_values, labels in tqdm(self._loader(data, collate), desc="classification"):
                pixel_values = pixel_values.to(device=self.devices, dtype=self.precision)
                labels = labels.to(self.devices)
                for name, encoder in encoders.items():
                    feats = F.normalize(encoder(pixel_values=pixel_values).image_embeds.float(), dim=-1)
                    correct[name] += ((feats @ zeroshot_weights).argmax(dim=-1) == labels).sum().item()
                total += labels.shape[0]
        results = {name: {"top1": 100 * c / total} for name, c in correct.items()}
        for name, res in results.items():
            print(f"{name:>12} | {self.cls_dataset} top-1: {res['top1']:.2f}")
        self._save_eval_results(f"classification-{self.cls_dataset}", results)
        return results

    def _save_eval_results(self, prefix, results):
        os.makedirs(RESULT_FOLDER, exist_ok=True)
        path = os.path.join(RESULT_FOLDER, f"{prefix}-{self.model_name or 'clip'}-{self.epochs}.json")
        with open(path, "w") as f:
            json.dump(results, f, indent=4)
        print(f"Saved results to {path}")

    def sampling(self):
        test_dataset = ImageCaptioningDataset(dataset=f"namkha1032/coco-karpathy", split="test", load_diff=False)
        result_dict = {
            'input_ids_32': [],
            'attention_mask_32': [],
            'input_ids_14': [],
            'attention_mask_14': [],
            'labels': [],
            'pixel_values': []
        }
        image_id_list = []
        count = 0
        for sam_idx, (image_id, sample) in enumerate(tqdm(test_dataset)):
            if (sam_idx + 1) % 50 == 0:
                pass
                image_id_list.append(image_id)
                for key, value in sample.items():
                    result_dict[key].append(value)
                pass
        
        with open("coco_val_100.json", "w", encoding='utf-8') as f:
            json.dump(image_id_list, f,  indent=4)
        for key, value in result_dict.items():
            result_dict[key] = torch.stack(value)
        save_file(result_dict,  os.path.join(f"coco_val_100.safetensors"))
        pass

    def saving_image(self):
        dataset = load_dataset("namkha1032/coco-karpathy", split="test")
        count = 0
        for batch_idx, sample in enumerate(tqdm(dataset)):
            if count >= 8:
                break
            if (batch_idx + 1) % 50 == 0:
                sample['image'].save(f'images_val/{sample["image_id"]}.jpeg')
                count += 1
            pass

    def plot_comparison_umap(self, text_feats, baseline_img_feats, method_img_feats, num_samples=1000, title="Modality Gap Comparison"):
        """
        Visualizes Baseline vs. Method vs. Text to show alignment improvement.
        
        Args:
            baseline_img_feats: [N, D] Features from standard/frozen encoder.
            method_img_feats:   [N, D] Features from your aligned encoder.
            text_feats:         [N, D] Ground truth text features.
        """
        
        # 1. Helper to cast and convert
        def to_numpy(x):
            if isinstance(x, torch.Tensor):
                return x.float().detach().cpu().numpy() # Cast to float32!
            return x

        # norm_shape = text_feats.shape[-1]
        # text_feats = F.layer_norm(text_feats, normalized_shape=[norm_shape])
        # baseline_img_feats = F.layer_norm(baseline_img_feats, normalized_shape=[norm_shape])
        # method_img_feats = F.layer_norm(method_img_feats, normalized_shape=[norm_shape])

        text_feats = F.normalize(text_feats, p=2, dim=1)
        baseline_img_feats = F.normalize(baseline_img_feats, p=2, dim=1)
        method_img_feats = F.normalize(method_img_feats, p=2, dim=1)

        baseline = to_numpy(baseline_img_feats)
        method = to_numpy(method_img_feats)
        text = to_numpy(text_feats)
        
        # 2. Subsample (Align indices to keep pairs valid)
        # We assume all 3 inputs correspond to the same dataset order
        total_samples = len(baseline)
        if total_samples > num_samples:
            idx = np.random.choice(total_samples, size=num_samples, replace=False)
            baseline = baseline[idx]
            method = method[idx]
            text = text[idx]
        
        # 3. Concatenate all data
        # Order: Baseline (0), Method (1), Text (2)
        combined_data = np.concatenate([baseline, method, text], axis=0)
        
        # Create labels
        # 0 = Baseline, 1 = Method, 2 = Text
        labels = np.array([0]*len(baseline) + [1]*len(method) + [2]*len(text))
        
        # 4. Fit UMAP
        # We fit on ALL data so they share the same projection space
        print(f"Fitting UMAP on {len(combined_data)} samples (this may take a moment)...")
        import umap
        reducer = umap.UMAP(
            n_neighbors=15,    # Slightly higher for better global structure
            min_dist=0.1, 
            metric='cosine', 
            random_state=42
        )
        embedding = reducer.fit_transform(combined_data)
        
        # 5. Plotting
        plt.figure(figsize=(12, 10), dpi=120)
        
        # Plot Baseline (Blue)
        plt.scatter(
            embedding[labels == 0, 0], embedding[labels == 0, 1],
            c='cornflowerblue', alpha=0.5, s=20, label='Baseline Image'
        )
        
        # Plot Your Method (Green)
        # Ideally, these should be closer to Orange than Blue is
        plt.scatter(
            embedding[labels == 1, 0], embedding[labels == 1, 1],
            c='mediumseagreen', alpha=0.6, s=20, label='Ours (Aligned Image)'
        )
        
        # Plot Text Target (Orange)
        plt.scatter(
            embedding[labels == 2, 0], embedding[labels == 2, 1],
            c='darkorange', alpha=0.6, s=20, label='Text Target'
        )

        # Optional: Draw arrows for the first few samples to show the "shift"
        # Arrow from Baseline -> Method (Did the image feature move toward text?)
        for i in range(10): # Just 10 to avoid clutter
            # Coordinates
            base_pt = embedding[i]                  # Baseline
            meth_pt = embedding[i + len(baseline)]  # Method
            text_pt = embedding[i + len(baseline) + len(method)] # Text
            
            # Draw Arrow: Baseline -> Method
            plt.arrow(
                base_pt[0], base_pt[1], 
                meth_pt[0] - base_pt[0], meth_pt[1] - base_pt[1], 
                color='gray', alpha=0.5, width=0.02, head_width=0.2
            )

        plt.title(title, fontsize=16)
        plt.legend(fontsize=12)
        # plt.axis('off')
        plt.tight_layout()
        
        # Save output
        filename = f"{self.dataset}_gap_comparison_{title}.png"
        plt.savefig(filename)
        print(f"Plot saved to {filename}")
        # plt.show() # Uncomment if running locally with a screen


    def draw_umap(self, e_txt, e_img_base, e_img_ours, title):
        pass
        # ==========================================
        # Analysis 2: UMAP Visualization (Figure 3 in Paper)
        # ==========================================
        print("\nGenerating UMAP Visualization...")
        
        # Combine data for UMAP projection
        # Order: [Text, Baseline Image, Student Image]

        combined_embeds = torch.cat([
            e_txt, 
            e_img_base, 
            e_img_ours
        ], dim=0).numpy()
        
        n_samples = e_txt.shape[0]
        
        # Create labels for plotting
        # 0: Text (Blue), 1: Baseline (Red), 2: Student (Green)
        labels = np.array(
            [0] * n_samples + 
            [1] * n_samples + 
            [2] * n_samples
        )
        
        # Fit UMAP
        neighbor=100
        import umap
        reducer = umap.UMAP(n_neighbors=15, min_dist=0.1, metric='cosine', random_state=42)

        embedding_2d = reducer.fit_transform(combined_embeds)
        
        # Plotting
        plt.figure(figsize=(10, 8))
        
        # Scatter plot for each type
        plt.scatter(embedding_2d[labels==0, 0], embedding_2d[labels==0, 1], 
                    c='blue', alpha=0.3, s=10, label='Text Embeddings')
        
        plt.scatter(embedding_2d[labels==1, 0], embedding_2d[labels==1, 1], 
                    c='red', alpha=0.3, s=10, label='Baseline Image Embeddings')
        
        plt.scatter(embedding_2d[labels==2, 0], embedding_2d[labels==2, 1], 
                    c='green', alpha=0.3, s=10, label='Our Image Embeddings')
        
        plt.title(title, fontsize=64)
        plt.legend()
        plt.grid(True, linestyle='--', alpha=0.5)
        
        save_path = f"{title}-{neighbor}.png"
        plt.savefig(save_path)
        plt.savefig("gap.pdf", format='pdf', bbox_inches='tight', dpi=300)
        print(f"UMAP plot saved to {save_path}")
        pass
        # plt.show()
    
    def evaluate_modality_gap(
        self,
        e_txt, 
        e_img_base, 
        e_img_ours, 
    ):
        def center_embeddings(embeddings):
            """
            Paper Section 3.2: The paper notes that subtracting the mean vector 
            helps center the embeddings for better alignment analysis [cite: 175-176].
            """
            mean_vec = torch.mean(embeddings, dim=0, keepdim=True)
            return embeddings - mean_vec

        def normalize_embeddings(embeddings):
            """
            L2 normalization ensures consistent magnitude[cite: 174].
            """
            return F.normalize(embeddings, p=2, dim=1)

        def get_cosine_sim(a, b):
            """
            Computes average cosine similarity between two sets of aligned embeddings.
            Assumes a and b are already L2 normalized.
            """
            # Dot product of normalized vectors is cosine similarity
            sim = F.cosine_similarity(a, b, dim=-1).mean().item()
            # sim = torch.sum(a * b, dim=1).mean().item()
            return sim
        
        def sim_text_1(embed_norm):
            embed_norm = embed_norm.reshape(embed_norm.shape[0] // 5, 5, embed_norm.shape[-1])
            N, C, D = embed_norm.shape
            sim_matrix = embed_norm @ embed_norm.mT 

            # Step 3: Create a mask to extract only the upper triangle (ignoring the diagonal)
            # This gives us the 10 unique caption pairs per sample
            mask = torch.triu(torch.ones(C, C, device=embed_norm.device), diagonal=1).bool()

            # Apply the mask. Shape becomes (5000, 10)
            unique_pairs_sim = sim_matrix[:, mask]

            # Step 4: Calculate the averages
            # Average similarity per sample (shape: (5000,))
            mean_sim_per_sample = unique_pairs_sim.mean(dim=-1)

            # Overall average across all 5000 samples (scalar)
            overall_mean_sim = mean_sim_per_sample.mean()

            print(f"Mean similarity per sample shape: {mean_sim_per_sample.shape}")
            print(f"Overall average cosine similarity: {overall_mean_sim.item():.4f}")
        
        def sim_text_2(normed):
            # Step 2: Compute pairwise cosine similarity matrices
            # (5000, 5, 5)
            normed = normed.reshape(normed.shape[0] // 5, 5, normed.shape[-1])
            sim_matrices = torch.matmul(normed, normed.transpose(1, 2))

            # Step 3: Extract upper triangle (excluding diagonal)
            # There are C(5,2) = 10 unique caption pairs per sample
            idx = torch.triu_indices(5, 5, offset=1)
            pairwise_sims = sim_matrices[:, idx[0], idx[1]]  # (5000, 10)

            # Step 4: Average per sample
            per_sample_avg = pairwise_sims.mean(dim=1)  # (5000,)

            # Step 5: Average across all samples
            final_average = per_sample_avg.mean()

            print(final_average)

        # ==========================================
        # Preprocessing (Centering & Normalization)
        # ==========================================
        # As per "Diffusion Bridge" Section 4.1, we center embeddings for analysis 
        e_txt_centered = center_embeddings(e_txt)
        e_img_base_centered = center_embeddings(e_img_base)
        e_img_ours_centered = center_embeddings(e_img_ours)

        # norm only
        e_txt_norm = normalize_embeddings(e_txt)
        e_img_base_norm = normalize_embeddings(e_img_base)
        e_img_ours_norm = normalize_embeddings(e_img_ours)
        
        # L2 Normalize for Cosine Similarity
        e_txt_centered_norm = normalize_embeddings(e_txt_centered)
        e_img_base_centered_norm = normalize_embeddings(e_img_base_centered)
        e_img_ours_centered_norm = normalize_embeddings(e_img_ours_centered)

        # ==========================================
        # Analysis 1: Cosine Similarity Table (Table 1 in Paper)
        # ==========================================
        if e_txt.shape[0] > e_img_base.shape[0]:
            print("\n=== Cosine Similarity Analysis [cite: 256] ===")
            sim_text_1(e_txt_norm)
            sim_text_2(e_txt_norm)
            sim_text_1(e_txt_centered)
            sim_text_2(e_txt_centered)
            sim_text_1(e_txt_centered_norm)
            sim_text_2(e_txt_centered_norm)
            
            e_txt_norm = e_txt_norm.reshape(e_txt_norm.shape[0] // 5, 5, -1).mean(dim=1)
            e_txt_centered = e_txt_centered.reshape(e_txt_centered.shape[0] // 5, 5, -1).mean(dim=1)
            e_txt_centered_norm = e_txt_centered_norm.reshape(e_txt_centered_norm.shape[0] // 5, 5, -1).mean(dim=1)


        sim_text_centered = get_cosine_sim(e_txt_centered, e_txt_norm)
        sim_base_centered = get_cosine_sim(e_txt_centered, e_img_base_centered)
        sim_ours_centered = get_cosine_sim(e_txt_centered, e_img_ours_centered)
        
        sim_text_norm = get_cosine_sim(e_txt_norm, e_txt_norm)
        sim_base_norm = get_cosine_sim(e_txt_norm, e_img_base_norm)
        sim_ours_norm = get_cosine_sim(e_txt_norm, e_img_ours_norm)
        
        sim_text_centerd_norm = get_cosine_sim(e_txt_centered_norm, e_txt_centered_norm)
        sim_base_centerd_norm = get_cosine_sim(e_txt_centered_norm, e_img_base_centered_norm)
        sim_ours_centerd_norm = get_cosine_sim(e_txt_centered_norm, e_img_ours_centered_norm)

        # print(f"(a) Baseline Gap (Text · Original Image): {sim_baseline:.4f}")
        # print(f"(b) Your Method  (Text · Student Image):  {sim_student:.4f}")
        # print(f"(c) Upper Bound  (Text · Text):           {sim_text_self:.4f}")

        print(f"Base Sim Centered: {sim_base_centered:.4f}")
        print(f"Ours Sim Centered: {sim_ours_centered:.4f}")
        print(f"Text Sim Centered: {sim_text_centered:.4f}")

        print(f"Base Sim Norm: {sim_base_norm:.4f}")
        print(f"Ours Sim Norm: {sim_ours_norm:.4f}")
        print(f"Text Sim Norm: {sim_text_norm:.4f}")

        print(f"Base Sim Centered Norm: {sim_base_centerd_norm:.4f}")
        print(f"Ours Sim Centered Norm: {sim_ours_centerd_norm:.4f}")
        print(f"Text Sim Centered Norm: {sim_text_centerd_norm:.4f}")
        
        # print("-" * 30)
        # if sim_student > sim_baseline:
        #     print(f"SUCCESS: Modality Gap reduced by {sim_student - sim_baseline:.4f}")
        # else:
        #     print("WARNING: Student model did not reduce the modality gap.")
        # self.draw_umap(e_txt_centered, e_img_base_centered, e_img_ours_centered, title=f"{self.dataset}-centered")
        self.draw_umap(e_txt_norm, e_img_base_norm, e_img_ours_norm, title=f"{self.dataset}-norm")

        self.plot_comparison_umap(e_txt_norm, e_img_base_norm, e_img_ours_norm, title=f"norm")
        self.plot_comparison_umap(e_txt_centered, e_img_base_centered, e_img_ours_centered, title=f"centered")
        self.plot_comparison_umap(e_txt_centered_norm, e_img_base_centered_norm, e_img_ours_centered_norm, title=f"centered-norm")

        self.draw_umap(e_txt_centered, e_img_base_centered, e_img_ours_centered, title=f"{self.dataset}-centered")
        self.draw_umap(e_txt_centered_norm, e_img_base_centered_norm, e_img_ours_centered_norm, title=f"{self.dataset}-centered-norm")


        # self.draw_umap(e_txt_centered_norm, e_img_base_centered_norm, e_img_ours_centered_norm, title=f"{self.dataset}-centered-norm")        
    
    
    def measure_modality_gap(self, image_features, text_features):
        """
        Calculates the geometric Modality Gap between image and text features.
        
        Args:
            image_features (torch.Tensor): Shape (N, D) - Batch of image embeddings.
            text_features (torch.Tensor): Shape (N, D) - Batch of paired text embeddings.
            
        Returns:
            float: The Euclidean distance between the modality centroids.
            float: The Cosine similarity between the modality centroids.
        """
        
        if text_features.shape[0] > image_features.shape[0]:
            print("\n=== Cosine Similarity Analysis [cite: 256] ===")
            
            text_features = text_features.reshape(text_features.shape[0] // 5, 5, -1).mean(dim=1)

        # 1. Normalize features to project onto the hypersphere (Standard VLM practice)
        #    This ensures we are measuring alignment, not magnitude differences.
        image_features = F.normalize(image_features, p=2, dim=1)
        text_features = F.normalize(text_features, p=2, dim=1)
        
        # 2. Compute the Centroids (Mean vectors) for each modality
        #    Shape becomes (D,)
        image_centroid = torch.mean(image_features, dim=0)
        text_centroid = torch.mean(text_features, dim=0)
        
        # 3. Compute Euclidean Distance (The "Gap")
        #    Delta_gap = || mean(V) - mean(T) ||_2
        diff_vector = image_centroid - text_centroid
        gap_distance = torch.norm(diff_vector, p=2).item()
        
        # 4. (Optional) Compute Cosine Similarity between centroids
        #    This gives an angular perspective (1.0 is perfect alignment)
        #    Note: We re-normalize the centroids because the mean of normalized vectors 
        #          is not necessarily normalized (it points inside the sphere).
        cos_sim = F.cosine_similarity(
            image_centroid.unsqueeze(0), 
            text_centroid.unsqueeze(0)
        ).item()
        
        return gap_distance, cos_sim


    def run_gap(self):
        self.init_training()
        model_path = os.path.join(CHECKPOINTS_FOLDER, self.model_name, str(self.epochs))
        image_processor, tokenizer = self.load_namcap_processor()
        # load model
        config, num_img_tokens = self.load_namcap_config(tokenizer)
        processor = CLIPProcessor.from_pretrained(self.vis_model_id, use_fast=True)
        # test_dataset = CLIPDataset(dataset=f"namkha1032/{dataset}", split="test", processor=processor)

        
        test_dataset = ClipDataset(dataset=f"{HF_NAMESPACE}/{self.dataset}", split="test", processor=processor)
        # test_dataset = load_dataset(f"namkha1032/{DATASET_COCO}", split="test")
        # test_dataset = test_dataset.map(partial(preprocess, split="test", processor=processor), batched=False)
        
        if 'debugpy' in sys.modules:
            num_workers = 0
            prefetch_factor = None
            persistent_workers = False
        else:
            num_workers = self.num_workers
            prefetch_factor = self.prefetch_factor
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

        
        clip_text = CLIPTextModelWithProjection.from_pretrained(self.vis_model_id).to(device=self.devices, dtype=self.precision)
        clip_vision_base = CLIPVisionModelWithProjection.from_pretrained(self.vis_model_id).to(device=self.devices, dtype=self.precision)
        clip_vision = self.load_aligned_vision(model_path if self.model_name != "" else None)

        clip_text.eval()
        clip_vision.eval()
        with torch.inference_mode():
            all_txt_feats = []
            all_txt_max = []
            all_img_feats = []
            all_img_bases = []
            total_len = len(test_loader)
            # --------------------------------------------------------------------------------
            for test_idx, (image_ids, batch) in enumerate(tqdm(test_loader)):
                batch = self.transfer_tensor(batch)
                # text_input = batch['captions'].flatten(0, 1)
                text_features = clip_text(batch['caption_all'].flatten(0, 1), output_hidden_states=True)['text_embeds']
                text_features_max = clip_text(batch['caption_max'], output_hidden_states=True)['text_embeds']
                visual_features = clip_vision(batch['pixel_values'], output_hidden_states=True)['image_embeds']
                visual_features_base = clip_vision_base(batch['pixel_values'], output_hidden_states=True)['image_embeds']
                
                all_txt_feats.append(text_features.cpu())
                all_txt_max.append(text_features_max.cpu())
                all_img_feats.append(visual_features.cpu())
                all_img_bases.append(visual_features_base.cpu())
                # print(f"Done {test_idx} / {total_len}")
                pass
            all_img_feats = torch.cat(all_img_feats, dim=0)
            all_txt_feats = torch.cat(all_txt_feats, dim=0)
            all_txt_max = torch.cat(all_txt_max, dim=0)
            all_img_bases = torch.cat(all_img_bases, dim=0)
            result_tensor = {
                "all_img_feats": all_img_feats,
                "all_txt_feats": all_txt_feats,
                "all_txt_max": all_txt_max,
                "all_img_bases": all_img_bases
            }
            # print("Saving...")
            # save_file(result_tensor,  os.path.join("result_tensor_32.safetensors"))
            # quit()
            # --------------------------------------------------------------------------------
            # result_tensor = load_file(os.path.join("clip_coco_32.safetensors"))
            # print(f"gap_dis_method: {gap_dis_method}, cos_sim_method: {cos_sim_method}")
            # print(f"gap_dis_base: {gap_dis_base}, cos_sim_base: {cos_sim_base}")
            gap_dis_method, cos_sim_method = self.measure_modality_gap(result_tensor['all_img_feats'], result_tensor['all_txt_feats'])
            gap_dis_base, cos_sim_base = self.measure_modality_gap(result_tensor['all_img_bases'], result_tensor['all_txt_feats'])
            gap_dis_txt, cos_sim_txt = self.measure_modality_gap(result_tensor['all_img_bases'], result_tensor['all_txt_feats'])
            print(f"gap_dis_method {gap_dis_method} cos_sim_method {cos_sim_method}")
            print(f"gap_dis_base {gap_dis_base} cos_sim_base {cos_sim_base}")
            self.evaluate_modality_gap(result_tensor['all_txt_feats'], result_tensor['all_img_bases'], result_tensor['all_img_feats'])
            # plot_comparison_umap(dataset, all_img_bases, all_img_feats, all_txt_feats)
            pass
    

    # def evaluate_modality_gap_old(
    #         self,
    #         e_txt, 
    #         e_img_base, 
    #         e_img_ours, 
    #     ):
    #         def center_embeddings(embeddings):
    #             """
    #             Paper Section 3.2: The paper notes that subtracting the mean vector 
    #             helps center the embeddings for better alignment analysis [cite: 175-176].
    #             """
    #             mean_vec = torch.mean(embeddings, dim=0, keepdim=True)
    #             return embeddings - mean_vec

    #         def normalize_embeddings(embeddings):
    #             """
    #             L2 normalization ensures consistent magnitude[cite: 174].
    #             """
    #             return F.normalize(embeddings, p=2, dim=1)

    #         def get_cosine_sim(a, b):
    #             """
    #             Computes average cosine similarity between two sets of aligned embeddings.
    #             Assumes a and b are already L2 normalized.
    #             """
    #             # Dot product of normalized vectors is cosine similarity
    #             sim = F.cosine_similarity(a, b, dim=-1).mean().item()
    #             # sim = torch.sum(a * b, dim=1).mean().item()
    #             return sim

    #         # ==========================================
    #         # Preprocessing (Centering & Normalization)
    #         # ==========================================
    #         # As per "Diffusion Bridge" Section 4.1, we center embeddings for analysis 
    #         e_txt_centered = center_embeddings(e_txt)
    #         e_img_base_centered = center_embeddings(e_img_base)
    #         e_img_ours_centered = center_embeddings(e_img_ours)

    #         # norm only
    #         e_txt_norm = normalize_embeddings(e_txt)
    #         e_img_base_norm = normalize_embeddings(e_img_base)
    #         e_img_ours_norm = normalize_embeddings(e_img_ours)
            
    #         # L2 Normalize for Cosine Similarity
    #         e_txt_centered_norm = normalize_embeddings(e_txt_centered)
    #         e_img_base_centered_norm = normalize_embeddings(e_img_base_centered)
    #         e_img_ours_centered_norm = normalize_embeddings(e_img_ours_centered)

    #         # ==========================================
    #         # Analysis 1: Cosine Similarity Table (Table 1 in Paper)
    #         # ==========================================
    #         print("\n=== Cosine Similarity Analysis [cite: 256] ===")
            
    #         sim_text_centerd = get_cosine_sim(e_txt_centered_norm, e_txt_centered_norm)
    #         sim_base_centered = get_cosine_sim(e_txt_centered_norm, e_img_base_centered_norm)
    #         sim_ours_centerd = get_cosine_sim(e_txt_centered_norm, e_img_ours_centered_norm)
            
    #         sim_text_norm = get_cosine_sim(e_txt_norm, e_txt_norm)
    #         sim_base_norm = get_cosine_sim(e_txt_norm, e_img_base_norm)
    #         sim_ours_norm = get_cosine_sim(e_txt_norm, e_img_ours_norm)

    #         # print(f"(a) Baseline Gap (Text · Original Image): {sim_baseline:.4f}")
    #         # print(f"(b) Your Method  (Text · Student Image):  {sim_student:.4f}")
    #         # print(f"(c) Upper Bound  (Text · Text):           {sim_text_self:.4f}")

    #         print(f"Base Sim Centered: {sim_base_centered:.4f}")
    #         print(f"Ours Sim Centered: {sim_ours_centerd:.4f}")
    #         print(f"Text Sim Centered: {sim_text_centerd:.4f}")

    #         print(f"Base Sim Norm: {sim_base_norm:.4f}")
    #         print(f"Ours Sim Norm: {sim_ours_norm:.4f}")
    #         print(f"Text Sim Norm: {sim_text_norm:.4f}")
            
    #         # print("-" * 30)
    #         # if sim_student > sim_baseline:
    #         #     print(f"SUCCESS: Modality Gap reduced by {sim_student - sim_baseline:.4f}")
    #         # else:
    #         #     print("WARNING: Student model did not reduce the modality gap.")
    #         # self.draw_umap(e_txt_centered, e_img_base_centered, e_img_ours_centered, title=f"{self.dataset}-centered")
    #         self.draw_umap(e_txt_norm, e_img_base_norm, e_img_ours_norm, title=f"{self.dataset}-norm")
    #         # self.draw_umap(e_txt_centered_norm, e_img_base_centered_norm, e_img_ours_centered_norm, title=f"{self.dataset}-centered-norm")

    # def run_gap_old(self):
    #         self.init_training()
    #         processor = CLIPProcessor.from_pretrained(self.vis_model_id, use_fast=True)
    #         # test_dataset = CLIPDataset(dataset=f"namkha1032/{dataset}", split="test", processor=processor)
    #         test_dataset = load_dataset(f"namkha1032/{self.dataset}", split="test")
    #         num_workers = 0 if 'debugpy' in sys.modules else 16
    #         test_loader = DataLoader(
    #             test_dataset, 
    #             shuffle=False, 
    #             batch_size=self.batch_size, 
    #             num_workers=num_workers,
    #             collate_fn=lambda x: collate_fn_clip(x, processor),
    #             # collate_fn=DataCollatorWithPadding(tokenizer=processor.tokenizer),
    #             prefetch_factor=8 if num_workers > 0 else None,
    #             pin_memory=True,
    #             persistent_workers=True if num_workers > 0 else False)

    #         clip_text = CLIPTextModelWithProjection.from_pretrained(self.vis_model_id).to(device=self.devices, dtype=self.precision)
    #         clip_vision_base = CLIPVisionModelWithProjection.from_pretrained(self.vis_model_id).to(device=self.devices, dtype=self.precision)
    #         clip_vision = CLIPVisionModelWithProjection.from_pretrained(self.vis_model_id).to(device=self.devices, dtype=self.precision)

            
    #         if self.model_name != "":
    #             model_path = os.path.join(CHECKPOINTS_FOLDER, self.model_name, self.epochs)
    #             is_lora = os.path.isfile(os.path.join(model_path, "adapter_config.json"))
    #             weight_file = "adapter_model.safetensors" if is_lora else "mylayer.safetensors"
    #             weights = load_file(os.path.join(model_path, weight_file))
    #             if is_lora:
    #                 lora_config = LoraConfig.from_pretrained(model_path)
    #                 # new_target_modules = {module_name.replace("vision_tower.", "") for module_name in lora_config.target_modules if "vision_tower" in module_name}
    #                 # lora_config.target_modules = new_target_modules
    #                 clip_vision = PeftModel(clip_vision, lora_config)
    #                 new_weights = dict()
    #                 for key, value in weights.items():
    #                     if "vision_tower" in key:
    #                         new_key = key.replace("base_model.model.vision_tower.", "base_model.model.")
    #                         if "default" not in new_key:
    #                             new_key = new_key.replace(".weight", ".default.weight")
    #                         new_weights[new_key] = value
    #                 clip_vision.load_state_dict(new_weights, strict=False)

            
    #         clip_text.eval()
    #         clip_vision_base.eval()
    #         clip_vision.eval()

    #         with torch.inference_mode():
    #             all_txt = []
    #             all_img_base = []
    #             all_img_ours = []
    #             total_len = len(test_loader)
    #             for test_idx, batch in enumerate(tqdm(test_loader)):
    #                 batch = self.transfer_tensor(batch)
    #                 text_features = clip_text(batch['input_ids'], output_hidden_states=False)['text_embeds']
    #                 vision_features_base = clip_vision_base(batch['pixel_values'], output_hidden_states=False)['image_embeds']
    #                 vision_features_ours = clip_vision(batch['pixel_values'], output_hidden_states=False)['image_embeds']
                    
    #                 all_txt.append(text_features.cpu())
    #                 all_img_base.append(vision_features_base.cpu())
    #                 all_img_ours.append(vision_features_ours.cpu())
    #                 # print(f"Done {test_idx} / {total_len}")
    #                 pass
    #             all_txt = torch.cat(all_txt, dim=0)
    #             all_img_base = torch.cat(all_img_base, dim=0)
    #             all_img_ours = torch.cat(all_img_ours, dim=0)
    #             # gap_dis_method, cos_sim_method = measure_modality_gap(all_img_feats, all_txt_feats)
    #             # gap_dis_base, cos_sim_base = measure_modality_gap(all_img_bases, all_txt_feats)
    #             # print(f"gap_dis_method: {gap_dis_method}, cos_sim_method: {cos_sim_method}")
    #             # print(f"gap_dis_base: {gap_dis_base}, cos_sim_base: {cos_sim_base}")

    #             self.evaluate_modality_gap_old(all_txt, all_img_base, all_img_ours)
    #             # plot_comparison_umap(dataset, all_img_bases, all_img_feats, all_txt_feats)
    #             pass



    def moving_average(self, data, window_size=100):
        return np.convolve(data, np.ones(window_size)/window_size, mode='valid')

    def draw_loss(self, 
                  loss1_path="/mnt/raid1/namkha/projects/vlm-diff/checkpoints/namcap-vip-base-0/0/diff_loss_list.json", 
                  loss2_path="/mnt/raid1/namkha/projects/vlm-diff/checkpoints/namcap-vip-aug-0/0/diff_loss_list.json",
                  loss3_path="/mnt/raid1/namkha/projects/vlm-diff/checkpoints/namcap-vip-base-0/0/llm_loss_list.json", 
                  loss4_path="/mnt/raid1/namkha/projects/vlm-diff/checkpoints/namcap-vip-aug-0/0/llm_loss_list.json"):
        with open(loss1_path, 'r', encoding='utf-8') as file:
            loss1_list = json.load(file)
        with open(loss2_path, 'r', encoding='utf-8') as file:
            loss2_list = json.load(file)
        with open(loss3_path, 'r', encoding='utf-8') as file:
            loss3_list = json.load(file)
        with open(loss4_path, 'r', encoding='utf-8') as file:
            loss4_list= json.load(file)
        # Generate epochs (x-axis) based on the length of the lists
        # Slice first 400 values
        # loss1 = loss1_list[0:400]
        # loss2 = loss2_list[0:400]
        # loss3 = loss3_list[0:400]
        # loss4 = loss4_list[0:400]

        # Apply smoothing
        window = 10  # increase for smoother curve
        loss1_smooth = self.moving_average(loss1_list)
        loss2_smooth = self.moving_average(loss2_list)
        loss3_smooth = self.moving_average(loss3_list)
        loss4_smooth = self.moving_average(loss4_list)

        # Adjust epochs (because moving average shortens the array)
        epochs = range(1, len(loss3_smooth) + 1)
        # Create the plot
        plt.figure(figsize=(10, 6))
        # plt.plot(epochs, loss1_smooth, label='Model 1 Loss', linestyle='-')
        # plt.plot(epochs, loss2_smooth, label='Model 2 Loss', linestyle='-')
        plt.plot(epochs, loss3_smooth, label='Model 3 Loss', linestyle='-')
        plt.plot(epochs, loss4_smooth, label='Model 4 Loss', linestyle='-')

        # Add labels, title, and legend
        plt.xlabel('Epochs')
        plt.ylabel('Loss Value')
        plt.title('Comparison of Training Loss')
        plt.legend()

        # Add a grid for better readability
        plt.grid(True)

        # Save the plot as an image
        plt.savefig('loss_comparison.png')

        # Show the plot
        plt.show()




if __name__ == "__main__":
    # with log_wrap(ignore_libs=['pycocotools', 'pycocoevalcap']):
        Fire(CustomClass)
