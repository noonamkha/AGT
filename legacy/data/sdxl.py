import os
from datasets import load_from_disk
from diffusers import DiffusionPipeline, AutoPipelineForText2Image
import torch
import pickle
# import 
from diffusers.utils import logging
from logab import log_init, log_wrap
from local_envs import data_path
# logging.disable_progress_bar()
# from tqdm import tqdm

# def progress_bar(self, iterable, **kwargs):
#      if self._is_progress_bar_enabled:
#          return tqdm(iterable, **kwargs)
#      else:
#          return iterable

@torch.no_grad
def gen_repr(pipe,train_set,dir,text_key = 'text'):
    text_images = {}
    data_len = len(train_set[text_key])
    for i,t in enumerate(train_set[text_key]):
        # text_images[i] 
        # latents = pipe(
        #     t,
        #     num_inference_steps = 20,
        #     guidance_scale = 7.5,
        #     output_type = 'latent',
        #     num_images_per_prompt = 10,
        #     # disable_progress_bar=True,
        #     show_progress_bar=False
        # ).images
        out = pipe(t, height=384, width=384, num_images_per_prompt=10, 
                #    output_type="pt"
                   )
        imgs = out.images              # torch.FloatTensor, shape: [B, 3, H, W], on CPU
        # imgs = imgs.to(device) 
        # save temp imgs
        for i, img in enumerate(imgs):
            img.save(f"temp/{i}.png")
        text_images[i] = imgs
        if i % 5 == 0:
            print(f"Finish {i}/{data_len}")
        if (i + 1) % 5 == 0:
            print(f'Finished {i} samples diffusion generation')
            file_name = os.path.join(dir,str(i) + '.pkl')
            with open(file_name,'wb') as f:
                pickle.dump(text_images,f)
            text_images = {}
    
    print('finsihed images generation')

def normal_caption_diff():
    subset = load_from_disk(os.path.join(data_path, "imageCaptioning-500"))
    
    train_set = subset.select(range(300))
    print("loading pipe...")
    pipe = DiffusionPipeline.from_pretrained(
        "stabilityai/stable-diffusion-xl-base-1.0",
        torch_dtype=torch.float16, use_safetensors=True, variant="fp16"
    ).to("cuda:0")
    # out = pipe(
    #     prompt='A dog is barking', height=384, width=384, num_images_per_prompt=1, output_type="pt"
    # ).images
    # print(out.shape,out[:,:,:,:20])
    # save_path = 't2ir.pkl'
    dir = 'sdxl-imagecap'
    if not os.path.exists(dir):
        os.makedirs(dir,exist_ok=True)
    print("begin gen...")
    gen_repr(pipe,train_set,dir)

def coco_caption_diff():
    subset = load_from_disk(os.path.join(data_path, "coco10k-2000"))

    train_set = subset.select(range(1500))
    
    print("loading pipe...")
    pipe = DiffusionPipeline.from_pretrained(
        "stabilityai/stable-diffusion-xl-base-1.0",
        torch_dtype=torch.float16, use_safetensors=True, variant="fp16"
    ).to("cuda:0")
    # out = pipe(
    #     prompt='A dog is barking', height=384, width=384, num_images_per_prompt=1, output_type="pt"
    # ).images
    # print(out.shape,out[:,:,:,:20])
    # save_path = 't2ir.pkl'
    dir = 'sdxl-coco'
    if not os.path.exists(dir):
        os.makedirs(dir,exist_ok=True)
    print("begin gen...")
    gen_repr(pipe,train_set,dir,text_key='caption')

if __name__ == '__main__':
    # base_path = os.environ['HOME']
    # with log_wrap():
    coco_caption_diff()