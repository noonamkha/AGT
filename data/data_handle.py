import os
from PIL import Image
from hyperparam import *
from torch.utils.data import DataLoader, Dataset, Subset
from datasets import load_dataset
import torch
import numpy as np
import time
from safetensors.torch import save_file, load_file
from torchvision import transforms

def collate_fn_namcap(batch, tokenizer, image_processor, num_img_tokens):
    start_time = time.perf_counter()
    image_ids = [item['image_id'] for item in batch]
    time_preprocess = [item['time_preprocess'] for item in batch]
    inputs = tokenizer(
        text=[f"{'<|image|>'*num_img_tokens}{item['caption'].strip()}{tokenizer.eos_token}" for item in batch], 
        # images=[item['image'] for item in batch], 
        padding=True, 
        add_special_tokens=True,
        padding_side="left",
        return_tensors='pt')
    inputs['labels'] = tokenizer(
        text=[f"{item['caption'].strip()}{tokenizer.eos_token}" for item in batch], 
        padding=True, 
        add_special_tokens=False,
        padding_side="left",
        return_tensors='pt')['input_ids']
    inputs["labels"][inputs["labels"] == tokenizer.pad_token_id] = -100
    inputs['pixel_values'] = image_processor(
            images=[item['image'] for item in batch], 
            return_tensors='pt')['pixel_values']
    if 'syn_images' in batch[0]:
        inputs['syn_values'] = image_processor(
            images=[item['syn_images'] for item in batch], 
            return_tensors='pt')['pixel_values']
    end_time = time.perf_counter()
    inputs['time_collate'] = end_time - start_time
    inputs['time_preprocess'] = sum(time_preprocess)
    inputs['time_preprocess_avg'] = sum(time_preprocess) / len(time_preprocess)
    return image_ids, inputs
def collate_fn_clip(batch, processor):
    image_list = [item['image'] for item in batch]
    caption_list = []
    for item in batch:
        temp_list = [x.split() for x in item['captions']]
        caption = " ".join(max(temp_list, key=len))
        caption_list.append(caption)
    # inputs = [item['input_ids'] for item in batch]
    result = processor(images=image_list,text=caption_list, padding='max_length', return_tensors="pt", truncation=True)
    result_all = processor(text=[x.strip() for x in item['captions']], padding='max_length', return_tensors="pt", truncation=True)
    # padded_inputs = base_collator(inputs)
    return result

def longest_caption(captions):
    caption_list = [x.split() for x in captions]
    return " ".join(max(caption_list, key=len))


TEXT_LAYOUT = {
    "32": {"num_img_tokens": 49, "max_length": 100},
    "14": {"num_img_tokens": 256, "max_length": 300},
}
LABEL_MAX_LENGTH = 50


def to_uint8_224(images, size=224):
    tf = transforms.Compose([
        transforms.Resize(size, interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.CenterCrop(size),
        transforms.PILToTensor(),
    ])
    return torch.stack([tf(img.convert("RGB")) for img in images])


def build_sample_tensors(item, tokenizer, image_processor, gen_paths=None):
    caption = longest_caption(item['captions']).strip()
    result = {}
    for variation, layout in TEXT_LAYOUT.items():
        enc = tokenizer(
            text=f"{'<|image|>' * layout['num_img_tokens']}{caption}{tokenizer.eos_token}",
            padding='max_length',
            padding_side="left",
            truncation=True,
            max_length=layout['max_length'],
            add_special_tokens=True,
            return_tensors='pt')
        result[f'input_ids_{variation}'] = enc['input_ids'][0]
        result[f'attention_mask_{variation}'] = enc['attention_mask'][0]
    labels = tokenizer(
        text=f"{caption}{tokenizer.eos_token}",
        padding='max_length',
        padding_side="left",
        truncation=True,
        max_length=LABEL_MAX_LENGTH,
        add_special_tokens=False,
        return_tensors='pt')['input_ids'][0]
    labels[labels == tokenizer.pad_token_id] = -100
    result['labels'] = labels
    result['pixel_values'] = image_processor(images=item['image'].convert("RGB"), return_tensors='pt')['pixel_values'][0]
    if gen_paths:
        result['syn_uint8'] = to_uint8_224([Image.open(p) for p in gen_paths])
    return {k: v.contiguous() for k, v in result.items()}


class ImageCaptioningDataset(Dataset):
    def __init__(self, dataset, split, load_diff=True, is_augmented=False, image_processor=None, max_samples=None):
        super().__init__()
        self.dataset = load_dataset(dataset, split=split)
        if max_samples:
            self.dataset = self.dataset.select(range(min(int(max_samples), len(self.dataset))))
        self.split = split
        self.dataset_name = dataset
        self.load_diff = load_diff
        self.is_augmented = is_augmented
        self.image_processor = image_processor
        self.tensors_dir = tensors_dir(dataset)
    def __len__(self):
        return len(self.dataset)

    def preprocess_new(self, item):
        image_id = item['image_id']
        tensors_path = os.path.join(self.tensors_dir, f"{image_id}.safetensors")
        result = load_file(tensors_path)
        if not self.load_diff:
            result.pop('syn_values', None)
            result.pop('syn_uint8', None)
        if self.is_augmented:
            # augment = transforms.Compose([
            #     transforms.RandomResizedCrop(224),
            #     transforms.RandomHorizontalFlip(),
            #     transforms.RandomRotation(20),
            #     transforms.ColorJitter(brightness=0.3, contrast=0.3),
            # ])
            augmentation_pipeline = transforms.Compose([
                transforms.RandomRotation(degrees=30),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
                transforms.RandomResizedCrop(size=item['image'].size, scale=(0.8, 1.0)) # Keeps original size, crops slightly
            ])
            num_aug = result['syn_uint8'].shape[0] if 'syn_uint8' in result else NUM_DIFF_IMAGES
            augmented_images = [augmentation_pipeline(item['image'].convert("RGB")) for _ in range(num_aug)]
            result.pop('syn_uint8', None)
            img = self.image_processor(
                    images=augmented_images,
                    return_tensors='pt')['pixel_values']
            result['syn_values'] = img


        return image_id, result

    def __getitem__(self, idx: int):
        return self.preprocess_new(self.dataset[idx])

class ClipDataset(Dataset):
    def __init__(self, dataset, split, load_diff=True, processor=None):
        super().__init__()
        self.dataset = load_dataset(dataset, split=split)
        self.split = split
        self.dataset_name = dataset
        self.load_diff = load_diff
        self.processor = processor
    def __len__(self):
        return len(self.dataset)
    
    def preprocess_new(self, item):
        image_id = item['image_id']
        dataset_name = self.dataset_name.split("/")[1]
        tensors_path = os.path.join(root_dir, "datasets", f"{dataset_name}-safetensors", f"{image_id}.safetensors")
        result = load_file(tensors_path)
        caption_list = [x.split() for x in item['captions']]
        caption_raw = " ".join(max(caption_list, key=len))
        inputs_all = self.processor(
            text=[cap.strip() for cap in sorted(item['captions'], key=lambda x: len(x.split()), reverse=True)[:5]], 
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )
        inputs_max = self.processor(
            text=caption_raw, 
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )
        result['caption_all'] = inputs_all['input_ids']
        result['caption_max'] = inputs_max['input_ids'].flatten(0,1)
        return image_id, result
    
    def preprocess_336(self, item):
        image_id = item['image_id']
        dataset_name = self.dataset_name.split("/")[1]
        tensors_path = os.path.join(root_dir, "datasets", f"{dataset_name}-safetensors", f"{image_id}.safetensors")
        caption_list = [x.split() for x in item['captions']]
        caption_raw = " ".join(max(caption_list, key=len))
        inputs_all = self.processor(
            text=[cap.strip() for cap in sorted(item['captions'], key=lambda x: len(x.split()), reverse=True)[:5]], 
            images=item['image'],
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )
        inputs_max = self.processor(
            text=caption_raw, 
            images=item['image'],
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )
        inputs = {
            'pixel_values': inputs_all['pixel_values'].flatten(0,1),
            'caption_all': inputs_all['input_ids'],
            'caption_max': inputs_max['input_ids'].flatten(0,1)
        }
        # inputs['caption_all'] = inputs_all['input_ids']
        # result['caption_max'] = inputs_max['input_ids'].flatten(0,1)
        return image_id, inputs

    def __getitem__(self, idx: int):
        return self.preprocess_336(self.dataset[idx])
   


    def preprocess_image_cap(self, item):
        start_time = time.perf_counter()
        image_id = item['image_id']
        caption_list = [x.split() for x in item['captions']]
        caption_raw = " ".join(max(caption_list, key=len))
        result_item = {
            'image_id': item['image_id'],
            'image': item['image'],
            'caption': caption_raw
        }
        if self.load_diff == True and self.split == "train" and ("coco" in self.dataset_name or "flickr" in self.dataset_name):
            dataset_diff = "coco-gen" if "coco" in self.dataset_name else "flickr30k-gen"
            image_paths = [
                os.path.join(FOLDER_DIFF, dataset_diff, f"{image_id}_{idx}.jpg") for idx in range(NUM_DIFF_IMAGES)
            ]
            images = [Image.open(p).convert("RGB") for p in image_paths]
            result_item['syn_images'] = images
        end_time = time.perf_counter()
        result_item['time_preprocess'] = end_time - start_time
        return result_item




class NamCapDataset(Dataset):
    def __init__(self, dataset, split, tokenizer, image_processor, num_img_tokens, load_diff=True):
        super().__init__()
        self.dataset = load_dataset(dataset, split=split)
        self.split = split
        self.dataset_name = dataset
        self.tokenizer = tokenizer
        self.image_processor = image_processor
        self.num_img_tokens = num_img_tokens
        self.load_diff = load_diff
    def __len__(self):
        return len(self.dataset)
    
    def preprocess_image_cap(self, item):
        
        image_id = item['image_id']
        dataset_name = self.dataset_name.split("/")[1]
        new_file_path = os.path.join(root_dir, f"datasets/{dataset_name}-safetensors-32", f"{image_id}.safetensors")
        if not os.path.exists(new_file_path):
            caption_list = [x.split() for x in item['captions']]
            caption_raw = " ".join(max(caption_list, key=len))
            result_item = {
                'image_id': item['image_id'],
                'image': item['image'],
                'caption': caption_raw
            }
            inputs = self.tokenizer(
                text=f"{'<|image|>'*self.num_img_tokens}{caption_raw.strip()}{self.tokenizer.eos_token}", 
                padding='max_length',
                padding_side="left",
                truncation=True,
                max_length=100, 
                add_special_tokens=True,
                return_tensors='pt'
            )
            inputs['labels'] = self.tokenizer(
                text=f"{caption_raw.strip()}{self.tokenizer.eos_token}", 
                padding='max_length',
                padding_side="left",
                truncation=True,
                max_length=50, 
                add_special_tokens=False,
                return_tensors='pt')['input_ids']
            inputs["labels"][inputs["labels"] == self.tokenizer.pad_token_id] = -100
            inputs['pixel_values'] = self.image_processor(
                    images=item['image'], 
                    return_tensors='pt')['pixel_values']
            inputs = {key: value.squeeze(0) for key, value in inputs.items()}
            if self.load_diff == True and self.split == "train" and ("coco" in self.dataset_name or "flickr" in self.dataset_name):
                dataset_diff = "coco-gen" if "coco" in self.dataset_name else "flickr30k-gen"
                image_paths = [
                    os.path.join(FOLDER_DIFF, dataset_diff, f"{image_id}_{idx}.jpg") for idx in range(NUM_DIFF_IMAGES)
                ]
                # image_paths = [
                #     os.path.join("/mnt/raid1/namkha/projects/datasets/flickr30k-gen", f"{image_id}_{idx}.jpg") for idx in range(NUM_DIFF_IMAGES)
                # ]
                images = [Image.open(p).convert("RGB") for p in image_paths]
                result_item['syn_images'] = images
                inputs['syn_values'] = self.image_processor(
                    images=images, 
                    return_tensors='pt')['pixel_values']
            
            # inputs['image_id'] = item['image_id']
            save_file(inputs, new_file_path)
        else:
            inputs = {
                'input_ids': torch.ones(100, dtype=torch.int64),
                'attention_mask': torch.ones(100, dtype=torch.int64),
                'labels': torch.ones(50, dtype=torch.int64),
                'pixel_values': torch.randn(3, 224, 224, dtype=torch.float32),
            }
            if self.split == "train" and ("coco" in self.dataset_name or "flickr" in self.dataset_name):
                inputs['syn_values'] = torch.randn(4, 3, 224, 224, dtype=torch.float32)
        return image_id, inputs

    
    def preprocess_image_cap_new(self, item):
        
        image_id = item['image_id']
        dataset_name = self.dataset_name.split("/")[1]
        new_file_path = os.path.join(root_dir, f"datasets/{dataset_name}-safetensors-14", f"{image_id}.safetensors")
        old_file_path = os.path.join(root_dir, f"datasets/{dataset_name}-safetensors-32", f"{image_id}.safetensors")
        if not os.path.exists(new_file_path):
            caption_list = [x.split() for x in item['captions']]
            caption_raw = " ".join(max(caption_list, key=len))
            result_item = {
                'image_id': item['image_id'],
                'image': item['image'],
                'caption': caption_raw
            }
            inputs = self.tokenizer(
                text=f"{'<|image|>'*self.num_img_tokens}{caption_raw.strip()}{self.tokenizer.eos_token}", 
                padding='max_length',
                padding_side="left",
                truncation=True,
                max_length=300, 
                add_special_tokens=True,
                return_tensors='pt'
            )
            inputs['labels'] = self.tokenizer(
                text=f"{caption_raw.strip()}{self.tokenizer.eos_token}", 
                padding='max_length',
                padding_side="left",
                truncation=True,
                max_length=50, 
                add_special_tokens=False,
                return_tensors='pt')['input_ids']
            inputs["labels"][inputs["labels"] == self.tokenizer.pad_token_id] = -100
            inputs = {key: value.squeeze(0) for key, value in inputs.items()}

            old_img = load_file(old_file_path)

            inputs['pixel_values'] = old_img['pixel_values']
            if self.load_diff == True and self.split == "train" and ("coco" in self.dataset_name or "flickr" in self.dataset_name):
                # dataset_diff = "coco-gen" if "coco" in self.dataset_name else "flickr30k-gen"
                # image_paths = [
                #     os.path.join(FOLDER_DIFF, dataset_diff, f"{image_id}_{idx}.jpg") for idx in range(NUM_DIFF_IMAGES)
                # ]
                # # image_paths = [
                # #     os.path.join("/mnt/raid1/namkha/projects/datasets/flickr30k-gen", f"{image_id}_{idx}.jpg") for idx in range(NUM_DIFF_IMAGES)
                # # ]
                # images = [Image.open(p).convert("RGB") for p in image_paths]
                # result_item['syn_images'] = images
                inputs['syn_values'] = old_img['syn_values']
            
            # inputs['image_id'] = item['image_id']
            save_file(inputs, new_file_path)
        else:
            inputs = {
                'input_ids': torch.ones(300, dtype=torch.int64),
                'attention_mask': torch.ones(300, dtype=torch.int64),
                'labels': torch.ones(50, dtype=torch.int64),
                'pixel_values': torch.randn(3, 224, 224, dtype=torch.float32),
            }
            if self.split == "train" and ("coco" in self.dataset_name or "flickr" in self.dataset_name):
                inputs['syn_values'] = torch.randn(4, 3, 224, 224, dtype=torch.float32)
        return image_id, inputs

    def preprocess_merge(self, item):
        
        image_id = item['image_id']
        dataset_name = self.dataset_name.split("/")[1]
        path_new = os.path.join(root_dir, f"datasets/{dataset_name}-safetensors", f"{image_id}.safetensors")
        path_32 = os.path.join(root_dir, f"datasets/{dataset_name}-safetensors-32", f"{image_id}.safetensors")
        path_14 = os.path.join(root_dir, f"datasets/{dataset_name}-safetensors-14", f"{image_id}.safetensors")
        if not os.path.exists(path_new):
            file_32 = load_file(path_32)
            file_14 = load_file(path_14)
            inputs = {
                'input_ids_32': file_32['input_ids'],
                'attention_mask_32': file_32['attention_mask'],
                'input_ids_14': file_14['input_ids'],
                'attention_mask_14': file_14['attention_mask'],
                'labels': file_14['labels'],
                'pixel_values': file_14['pixel_values'],
            }
            if self.load_diff == True and self.split == "train" and ("coco" in self.dataset_name or "flickr" in self.dataset_name):
                inputs['syn_values'] = file_14['syn_values']
            save_file(inputs, path_new)
            os.remove(path_32)
            os.remove(path_14)
        else:
            inputs = {
                'input_ids_32': torch.ones(100, dtype=torch.int64),
                'input_ids_14': torch.ones(300, dtype=torch.int64),
                'attention_mask_32': torch.ones(100, dtype=torch.int64),
                'attention_mask_14': torch.ones(300, dtype=torch.int64),
                'labels': torch.ones(50, dtype=torch.int64),
                'pixel_values': torch.randn(3, 224, 224, dtype=torch.float32),
            }
            if self.split == "train" and ("coco" in self.dataset_name or "flickr" in self.dataset_name):
                inputs['syn_values'] = torch.randn(4, 3, 224, 224, dtype=torch.float32)
        return image_id, inputs

    def __getitem__(self, idx: int):
        return self.preprocess_merge(self.dataset[idx])

