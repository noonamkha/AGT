import os
import torch
from transformers import AutoModelForCausalLM
import os
from datasets import load_from_disk
from deepseek_vl.models import VLChatProcessor, MultiModalityCausalLM
from deepseek_vl.utils.io import load_pil_images
from torch.utils.data import Dataset, DataLoader
from models.vision_encoder import VisionDifTower
from models.refit import TrainableDeepseekVLGen
from transformers import (
    DeepseekVLForConditionalGeneration,
    DeepseekVLConfig,
    DeepseekVLProcessor
)
from utils.timer import make_stamp
from collatefn import ds_make_collate
from mmlogger.logbooker import Attender
import torch.optim as optim
import pickle
from mmdata.distill import (
    DistillDataset,
    CocoDistillDataset
)
from utils import counter
import math
import random
import numpy as np
# torch.autograd.set_detect_anomaly(True)

def set_random_seed(seed: int = 42):
    random.seed(seed)              
    np.random.seed(seed)                
    torch.manual_seed(seed)               
    torch.cuda.manual_seed(seed)             
    torch.cuda.manual_seed_all(seed)     
    # return self.train_set[index]

def make_partial_trainable(model):
    for name, param in model.named_parameters():
        if name.find('upfc') >= 0 or name.find('downfc') >= 0:
            param.requires_grad = True
            continue
        param.requires_grad = False

def run(kwargs):
    set_random_seed(kwargs.get('random_state',42))
    model_path = 'deepseek-community/deepseek-vl-7b-chat'
    train_set = CocoDistillDataset(kwargs['train_set'],diff_path = 'coco10k-t2i')
    
    # ds: MultiModalityCausalLM = AutoModelForCausalLM.from_pretrained(model_path, trust_remote_code=True)
    # ds_config = DeepseekVLConfig()
    dtype = kwargs.get('dtype',torch.float32)
    # deepseekgen = DeepseekVLForConditionalGeneration.from_pretrained(
    #     pretrained_model_name_or_path = model_path,
    #     torch_dtype=torch.bfloat16,
    #     device_map="auto",
    #     attn_implementation="sdpa"  
    # )
    deepseekgen = DeepseekVLForConditionalGeneration.from_pretrained(
        pretrained_model_name_or_path = model_path,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        attn_implementation="sdpa"  
    )

    deepseek_processor = DeepseekVLProcessor.from_pretrained(model_path)
    image_processor,tokenizer = deepseek_processor.image_processor, deepseek_processor.tokenizer
    tokenizer.model_max_length = 2048
    distill_ds = TrainableDeepseekVLGen(deepseekgen, dtype = dtype, is_diff = kwargs.get('is_diff',True))
    make_partial_trainable(distill_ds)
    batch_size = kwargs.get('batch_size',4)
    # Load images from path and do average.
    train_loader = DataLoader(
        dataset = train_set,
        batch_size = batch_size,
        shuffle = True,
        collate_fn = ds_make_collate(
            processor = deepseek_processor, 
            image_processor = image_processor, 
            tokenizer = tokenizer,
            device = deepseekgen.device,
            dtype = dtype,
        ),
        drop_last = True,
    )
        
    logger = Attender(
        index = 'clip_distill',
        filePath = f'logs/{make_stamp()}.log'
    )
    optimizer = optim.AdamW(
        distill_ds.parameters(),
        lr = 1e-4,
        weight_decay=0.01
    )
    accumulated_steps = 16

    optimizer.zero_grad()
    for e in range(kwargs.get('epoch',5)):
        for step ,(inputs, diff_images) in enumerate(train_loader):
            outputs = distill_ds(inputs,diff_images['diff_images'])
            
            final_loss = outputs[0] 
            if outputs[1]:
                final_loss += outputs[1]
            # final_loss = outputs / 10
            final_loss /= accumulated_steps
            
            final_loss.backward()
            if (step + 1) % accumulated_steps == 0:
                optimizer.step()
                optimizer.zero_grad(set_to_none = True)
            if step % 10 == 0:
                logger.info(f'Epoch {e}, Step {step} gen loss:{outputs[0]}, ditillation loss:{outputs[1]}')
    # distill_ds.cpu()
    model_save_name = kwargs.get('model_save_name',f'undefined_{random.randint(0,100)}')
    torch.save(distill_ds.cpu().state_dict(), f'models_save/{model_save_name}.pth')
    

def check_tensor(t: torch.Tensor):
    # 检查 NaN 和 Inf
    has_nan = torch.isnan(t).any().item()
    has_inf = torch.isinf(t).any().item()
    
    # 计算最大最小
    t_min = t.min().item()
    t_max = t.max().item()
    t_mean = t.mean().item()
    
    print(f"min: {t_min}, max: {t_max}, has_nan: {has_nan}, has_inf: {has_inf}, t_mean:{t_mean}")
    return {"min": t_min, "max": t_max, "has_nan": has_nan, "has_inf": has_inf, 't_mean':t_mean}

if __name__ == '__main__':
    HOME_PATH = os.environ['HOME']
    data_path = os.path.join(HOME_PATH,'data','food101')
    # subset = load_from_disk(os.path.join(HOME_PATH, "data/coco10k-2000"))
    subset = load_from_disk(os.path.join(HOME_PATH, "data/coco10k-2000"))
    train_set = subset.select(range(1500))
    input_dict = {
        'data_path': data_path,
        'random_state':42,
        'device':'cuda:0',
        'train_subrate': 0.5,
        'test_subrate': 0.5,
        'epoch':6,
        'train_set':train_set,
        'batch_size':2,
        'dtype':torch.bfloat16,
        'is_diff': False,
        'model_save_name':'distillcoco',
    }
    run(input_dict)