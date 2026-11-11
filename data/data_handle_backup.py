import os
from PIL import Image
from hyperparam import *
from torch.utils.data import DataLoader, Dataset, Subset
from datasets import load_dataset
import torch
import numpy as np

def create_conversation(caption=None, image=None):
    conversation = [
        {
            "role":"user",
            "content":[
                {
                    "type":"text",
                    "text": "Provide a short caption for this image."
                },
                {
                    "type":"image"
                }
            ]
        }
    ]
    if image:
        conversation[0]['content'][1]['image'] = image
    if caption:
        conversation.append(
            {
                "role": "assistant",
                "content":[
                    {
                        "type":"text",
                        "text": caption
                    }
                ]
            }
        )
    return conversation

def collate_fn_image_syn(batch, processor):
    pass
    id_list = []
    ori_list = []
    syn_list = []
    for item in batch:
        ori_list.append(item['ori_images'])
        syn_list.append(item['syn_images'])
        id_list.append(item['image_id'])
    ori_values = processor(ori_list, return_tensors='pt')['pixel_values']
    syn_values = processor(syn_list, return_tensors='pt')['pixel_values']
    return id_list, ori_values, syn_values

def collate_fn_image_cap(batch, processor):
    pass
    conversations = [create_conversation(caption=item['caption']) for item in batch]
    chat_text = processor.apply_chat_template(conversations)
    # ----------------------------
    image_ids = [item['image_id'] for item in batch]
    inputs = processor(
        text=[f"{chat.strip()}{processor.tokenizer.eos_token}" for chat in chat_text], 
        images=[item['image'] for item in batch], 
        padding=True, 
        add_special_tokens=True,
        return_tensors='pt')
    inputs['labels'] = processor(
        text=[f"{item['caption'].strip()}{processor.tokenizer.eos_token}" for item in batch], 
        padding=True, 
        add_special_tokens=False,
        return_tensors='pt')['input_ids']
    inputs["labels"][inputs["labels"] == processor.tokenizer.pad_token_id] = -100
    if 'syn_images' in batch[0]:
        third_values = processor.image_processor(
            images=[item['syn_images'] for item in batch], 
            return_tensors='pt')['pixel_values']
    else:
        question_list = [create_conversation() for x in range(len(batch))]
        chat_question = processor.apply_chat_template(question_list, add_generation_prompt=True)
        third_values = processor(text=chat_question, images=[item['image'] for item in batch], padding=True, return_tensors='pt')

    return image_ids, inputs, third_values

def collate_fn_clip(batch, processor):
    image_list = [item['image'] for item in batch]
    caption_list = []
    for item in batch:
        temp_list = [x.split() for x in item['captions']]
        caption = " ".join(max(temp_list, key=len))
        caption_list.append(caption)
    # inputs = [item['input_ids'] for item in batch]
    result = processor(images=image_list,text=caption_list, padding='max_length', return_tensors="pt", truncation=True)
    # padded_inputs = base_collator(inputs)
    return result

def collate_fn_namcap(batch, tokenizer, image_processor, num_img_tokens):
    image_ids = [item['image_id'] for item in batch]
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
    return image_ids, inputs

class ImageCaptioningDataset(Dataset):
    def __init__(self, dataset, split, load_diff=True):
        super().__init__()
        self.dataset = load_dataset(dataset, split=split)
        self.split = split
        self.dataset_name = dataset
        self.load_diff = load_diff
    def __len__(self):
        return len(self.dataset)
    
    def preprocess_image_cap(self, item):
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
        return result_item

    def __getitem__(self, idx: int):
        return self.preprocess_image_cap(self.dataset[idx])
   
class ImageSynDataset(Dataset):

    def __init__(self, dataset, split):
        super().__init__()
        self.dataset = load_dataset(dataset, split=split)
        self.split = split
        self.dataset_name = dataset
    def __len__(self) -> int:
        return len(self.dataset)
    
    def preprocess_enc(self, item):
        pass
        image = item['image']
        image_id = item['image_id']
        dataset_diff = "coco-gen" if "coco" in self.dataset_name else "flickr30k-gen"
        image_paths = [
            os.path.join(FOLDER_DIFF, dataset_diff, f"{image_id}_{idx}.jpg") for idx in range(NUM_DIFF_IMAGES)
        ]
        images = [Image.open(p).convert("RGB") for p in image_paths]
        return {
            'image_id': image_id,
            'ori_images': image,
            'syn_images': images
        }

    def __getitem__(self, idx: int):
        return self.preprocess_enc(self.dataset[idx])
    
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
            max_length=100, 
            add_special_tokens=True,
            padding_side="left",
            return_tensors='pt'
        )
        if inputs['input_ids'].shape[1] > 100:
            pass
        inputs['labels'] = self.tokenizer(
            text=f"{caption_raw.strip()}{self.tokenizer.eos_token}", 
            padding='max_length',
            max_length=50, 
            add_special_tokens=False,
            padding_side="left",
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
            images = [Image.open(p).convert("RGB") for p in image_paths]
            result_item['syn_images'] = images
            inputs['syn_values'] = self.image_processor(
                images=images, 
                return_tensors='pt')['pixel_values']
        
        # inputs['image_id'] = item['image_id']
        return image_id, inputs

    def __getitem__(self, idx: int):
        return self.preprocess_image_cap(self.dataset[idx])



# def preprocess(batch, split, processor, dataset_name):
#     image = batch['image']
#     image_id = batch['image_id']
#     caption_list = [x.split() for x in batch['captions']]
#     caption_raw = " ".join(max(caption_list, key=len))
#     caption = f"{caption_raw}{processor.tokenizer.eos_token}"
#     prompt = "Provide a short caption for this image."
#     question = [
#             {
#                 "role":"user",
#                 "content":[
#                     {
#                         "type":"text",
#                         "text": prompt
#                     },
#                     {
#                         "type":"image",
#                         "image": image
#                     }
#                 ]
#             }
#         ]
#     answer = [
#             {
#                 "role": "assistant",
#                 "content":[
#                     {
#                         "type":"text",
#                         "text": caption
#                     }
#                 ]
#             }
#     ]
#     inputs = processor.apply_chat_template(
#         conversation=question + answer,
#         add_generation_prompt=False,
#         add_special_tokens=True,
#         tokenize=True,
#         return_dict=True,
#         return_tensors="pt",
#         padding=False,
#         # max_length=701,
#         # truncation=True
#     )
#     labels = processor.tokenizer(
#         f"{processor.tokenizer.pad_token}{caption}",
#         # caption,
#         return_tensors="pt",
#         add_special_tokens=False,
#         padding=False,
#         # max_length=100,
#         # truncation=True
#     )

#     inputs["labels"] = labels['input_ids']
#     inputs = {k: v.squeeze(0) for k, v in inputs.items()}
#     inputs['input_ids'] = inputs['input_ids'][:-1]
#     inputs['attention_mask'] = inputs['attention_mask'][:-1]
#     inputs["labels"][inputs["labels"] == processor.tokenizer.pad_token_id] = -100

#     result_obj = {
#         "inputs": inputs, 
#         "image_id": image_id
#     }
#     if split == "train":
#         dataset_diff = "coco-gen" if "coco" in dataset_name else "flickr30k-gen"
#         image_paths = [
#             os.path.join(FOLDER_DIFF, dataset_diff, f"{image_id}_{idx}.jpg") for idx in range(NUM_DIFF_IMAGES)
#         ]
#         images = [Image.open(p).convert("RGB") for p in image_paths]
#         imgs_tensors = processor.image_processor(images=images, return_tensors="pt")
#         result_obj["diff_values"] = imgs_tensors['pixel_values']

#     elif split == "test":
#         input_test = processor.apply_chat_template(
#             question,
#             add_generation_prompt=True,
#             tokenize=True,
#             return_dict=True,
#             return_tensors="pt",
#             padding="max_length",
#             add_special_tokens=True,
#             max_length=700,
#             truncation=True
#         )
#         result_obj["input_test"] = {k: v.squeeze(0) for k, v in input_test.items()}
    
#     return result_obj

# def custom_collate_fn(batch, base_collator):
#     inputs = [item['inputs'] for item in batch]
#     padded_inputs = base_collator(inputs)
#     image_ids = [item['image_id'] for item in batch]
#     if 'input_test' in batch[0]:
#         last_return_values = base_collator([item['input_test'] for item in batch])
#     elif isinstance(batch[0]['diff_values'], list):
#         last_return_values = torch.tensor(np.array([item['diff_values'] for item in batch]))
#     else:
#         last_return_values = torch.stack([item['diff_values'] for item in batch], dim=0)
#     return padded_inputs, image_ids, last_return_values