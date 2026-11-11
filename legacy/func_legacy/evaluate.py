import os
import torch
from transformers import AutoModelForCausalLM
import os
from datasets import load_from_disk
# from deepseek_vl.models import VLChatProcessor, MultiModalityCausalLM
# from deepseek_vl.utils.io import load_pil_images
from torch.utils.data import Dataset, DataLoader
from models.vision_encoder import VisionDifTower
from models.refit import TrainableDeepseekVLGen
from torchvision import transforms
from transformers import (
    DeepseekVLForConditionalGeneration,
    DeepseekVLConfig,
    DeepseekVLProcessor
)
from utils.timer import make_stamp
from collatefn import ds_make_collate, ds_eval_collate
from mmlogger.logbooker import Attender
import torch.optim as optim
import pickle
from utils import counter
import math
import random
from models.eval import caption_eval
import torch.serialization as ts
import transformers
# torch.autograd.set_detect_anomaly(True)
import numpy as np
import argparse

def set_random_seed(seed: int = 42):
    random.seed(seed)              
    np.random.seed(seed)                
    torch.manual_seed(seed)               
    torch.cuda.manual_seed(seed)             
    torch.cuda.manual_seed_all(seed) 


class DistillDataset(Dataset):
    # Image, question, label
    def __init__(self, train_set, diff_path, indices):
        super().__init__()
        # self.maps = maps
        self.train_set = train_set
        self.image_transform =  transforms.Compose([
            transforms.CenterCrop((384, 384)),
            transforms.ToTensor()
        ])
        # self.diff_data = []
        self.diff_path = diff_path
        # for indice in indices:
        #     full_path = os.path.join(diff_path,f'{indice}.pkl')
            
        # with open(diff_path,'rb') as dp:
        #     pickle.load(dp)
        #     self.diff_data.append() 
            
    def __len__(self):
        return len(self.train_set)
    
    def __getitem__(self, index):
        return_dicts = {
            'image': self.train_set[index]['image'],
            # 'question': "<image_placeholder> Please describe this image.",
            'question':  " user: please describe this image.\n\n" + "<image_placeholder>" * 576 + 'assistant: ',
            'label': self.train_set[index]['text'],
            # 'diff_images': diff_data[index],
        }
        # img_tensor = self.image_transform(self.train_set['image'][index])
        return return_dicts
        # return self.train_set[index]

def make_partial_trainable(model):
    for name, param in model.named_parameters():
        if name.find('upfc') >= 0 or name.find('downfc') >= 0:
            param.requires_grad = True
            continue
        param.requires_grad = False

def check_param_device(model):
    for name, param in model.named_parameters():
        print(name,param.device)

def run(kwargs):
    print(kwargs['model_name'])
    set_random_seed(kwargs.get('random_state',42))
    # model_path = "deepseek-ai/deepseek-vl-1.3b-base"
    model_path = 'deepseek-community/deepseek-vl-1.3b-chat'
    # vl_chat_processor: VLChatProcessor = VLChatProcessor.from_pretrained(model_path)
    # tokenizer = vl_chat_processor.tokenizer
    test_set = DistillDataset(kwargs['test_set'],diff_path = 't2ir', indices=list(range(49,300,50)))
    
    # ds: MultiModalityCausalLM = AutoModelForCausalLM.from_pretrained(model_path, trust_remote_code=True)
    # ds_config = DeepseekVLConfig()
    dtype = kwargs.get('dtype',torch.float32)
    deepseekgen = DeepseekVLForConditionalGeneration.from_pretrained(
        pretrained_model_name_or_path = model_path,
        torch_dtype=torch.bfloat16,
        device_map=kwargs['device'],
        attn_implementation="sdpa"  
    )
    deepseek_processor = DeepseekVLProcessor.from_pretrained(
        pretrained_model_name_or_path = model_path,
        # do_rescale=False,
    )
    
    ts.add_safe_globals(
        [transformers.models.deepseek_vl.modeling_deepseek_vl.DeepseekVLForConditionalGeneration]
    )
    ts.add_safe_globals([TrainableDeepseekVLGen])
    
    image_processor,tokenizer = deepseek_processor.image_processor, deepseek_processor.tokenizer
    tokenizer.model_max_length = 2048
    gen_model = TrainableDeepseekVLGen(deepseekgen, dtype = dtype, is_diff = kwargs.get('is_diff',True), is_mean=kwargs['is_mean'])
    # make_partial_trainable(distill_ds)
    # gen_model = torch.load(kwargs['model_name'], map_location="cpu", weights_only=False)
    state = torch.load(kwargs['model_name'], map_location="cpu", weights_only = True)
    gen_model.load_state_dict(state)
    batch_size = kwargs.get('batch_size',1)
    # Load images from path and do average.
    # print(gen_model.device)
    # check_param_device(gen_model)
    test_loader = DataLoader(
        dataset = test_set,
        batch_size = batch_size,
        shuffle = False,
        collate_fn = ds_eval_collate(
            processor = deepseek_processor, 
            image_processor = image_processor, 
            tokenizer = tokenizer,
            device = deepseekgen.device,
            # device = gen_model.device,
            dtype = dtype,
        ),
        drop_last = True,
    )
    
    logger = Attender(
        index = 'clip_distill',
        filePath = f'logs/{make_stamp()}.log'
    )
    logger.info(kwargs)
    truth_caps = []
    pred_caps = []
    with torch.no_grad():
        for step ,(inputs, labels) in enumerate(test_loader):
            for key in inputs:
                print(inputs[key].device)
            generated_ids = gen_model.gen_model.generate(**inputs, max_new_tokens = 128)
            generated_ids_trimmed = [
                out_ids[len(in_ids) :] for in_ids, out_ids in zip(inputs['input_ids'], generated_ids)
            ]
            output_text = deepseek_processor.batch_decode(
                generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
            )
            truth_caps.extend(labels)
            pred_caps.extend(output_text)
            if step % 5 == 0:
                logger.info(f"Finish ${step}/${len(test_loader)}")
    
    evaluator = caption_eval.TextVQAGenerationEvaluator()
    eval_res = evaluator.eval_pred_list(pred_caps, truth_caps)
    logger.info(f'evaluation results:{eval_res}')

def run_evaluate():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name", type=str, default="base_1-3")
    parser.add_argument("--is_diff", type=int, default=1)
    parser.add_argument("--is_mean", type=int, default=1)
    parser.add_argument("--diff_path", type=str, default="")
    parser.add_argument("--device", type=str, default="cuda:0")

    args = parser.parse_args()

    HOME_PATH = os.environ['HOME']
    data_path = os.path.join(HOME_PATH,'data','food101')
    subset = load_from_disk(os.path.join(HOME_PATH, "data/imageCaptioning-500"))
    test_set = subset.select(range(300,500))
    input_dict = {
        'data_path': data_path,
        'random_state':42,
        'device':'cuda:1',
        'train_subrate': 0.5,
        'test_subrate': 0.5,
        'epoch':5,
        'test_set':test_set,
        'batch_size':10,
        'dtype':torch.bfloat16,
        'is_diff': args.is_diff,
        'is_mean': args.is_mean,
        'model_save_name':'pre4',
        'model_name':args.model_name,
        'diff_path' : args.diff_path,
        'device': args.device
    }
    run(input_dict)
