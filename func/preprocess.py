import json
import csv
from datasets import load_dataset

import shutil
from numpy.f2py.crackfortran import lenkindpattern
from tqdm import tqdm
import os
from pathlib import Path


def create_anno(dataset_name = "coco-karpathy"):
    dataset = load_dataset(f"namkha1032/{dataset_name}", split="validation")
    anno = {
        "info": {
            "description": "COCO 2017 Dataset",
            "url": "http://cocodataset.org",
            "version": "1.0",
            "year": 2017,
            "contributor": "COCO Consortium",
            "date_created": "2017/09/01"
        },
        "licenses": [
        {
            "url": "http://creativecommons.org/licenses/by-nc-sa/2.0/",
            "id": 1,
            "name": "Attribution-NonCommercial-ShareAlike License"
        },
        {
            "url": "http://creativecommons.org/licenses/by-nc/2.0/",
            "id": 2,
            "name": "Attribution-NonCommercial License"
        },
        {
            "url": "http://creativecommons.org/licenses/by-nc-nd/2.0/",
            "id": 3,
            "name": "Attribution-NonCommercial-NoDerivs License"
        },
        {
            "url": "http://creativecommons.org/licenses/by/2.0/",
            "id": 4,
            "name": "Attribution License"
        },
        {
            "url": "http://creativecommons.org/licenses/by-sa/2.0/",
            "id": 5,
            "name": "Attribution-ShareAlike License"
        },
        {
            "url": "http://creativecommons.org/licenses/by-nd/2.0/",
            "id": 6,
            "name": "Attribution-NoDerivs License"
        },
        {
            "url": "http://flickr.com/commons/usage/",
            "id": 7,
            "name": "No known copyright restrictions"
        },
        {
            "url": "http://www.usa.gov/copyright.shtml",
            "id": 8,
            "name": "United States Government Work"
        }
    ],
        "images":[],
        "annotations":[]
    }
    for idx, rec in tqdm(enumerate(dataset)):
        anno['images'].append(
            {
                "license": 4,
                "file_name": f"{rec['image_id']}.jpg",
                "coco_url": "http://images.cocodataset.org/val2017/000000397133.jpg",
                "height": 427,
                "width": 640,
                "date_captured": "2013-11-14 17:02:52",
                "flickr_url": "http://farm7.staticflickr.com/6116/6255196340_da26cf2c9e_z.jpg",
                "id": int(rec['image_id'])
            }
        )
        for cap_idx, cap in enumerate(rec['captions']):
            anno['annotations'].append({
                'image_id': int(rec['image_id']),
                'id': f"{rec['image_id']}_{cap_idx}",
                'caption': cap
            })
    with open(f"{dataset_name}.json", "w") as json_file:
        json.dump(anno, json_file, indent=4) #



def create_anno_short(dataset_name = "coco-karpathy"):
    dataset = load_dataset(f"namkha1032/{dataset_name}", split="test")
    anno = {
        "info": {
            "description": "COCO 2017 Dataset",
            "url": "http://cocodataset.org",
            "version": "1.0",
            "year": 2017,
            "contributor": "COCO Consortium",
            "date_created": "2017/09/01"
        },
        "licenses": [
        {
            "url": "http://creativecommons.org/licenses/by-nc-sa/2.0/",
            "id": 1,
            "name": "Attribution-NonCommercial-ShareAlike License"
        },
        {
            "url": "http://creativecommons.org/licenses/by-nc/2.0/",
            "id": 2,
            "name": "Attribution-NonCommercial License"
        },
        {
            "url": "http://creativecommons.org/licenses/by-nc-nd/2.0/",
            "id": 3,
            "name": "Attribution-NonCommercial-NoDerivs License"
        },
        {
            "url": "http://creativecommons.org/licenses/by/2.0/",
            "id": 4,
            "name": "Attribution License"
        },
        {
            "url": "http://creativecommons.org/licenses/by-sa/2.0/",
            "id": 5,
            "name": "Attribution-ShareAlike License"
        },
        {
            "url": "http://creativecommons.org/licenses/by-nd/2.0/",
            "id": 6,
            "name": "Attribution-NoDerivs License"
        },
        {
            "url": "http://flickr.com/commons/usage/",
            "id": 7,
            "name": "No known copyright restrictions"
        },
        {
            "url": "http://www.usa.gov/copyright.shtml",
            "id": 8,
            "name": "United States Government Work"
        }
    ],
        "images":[],
        "annotations":[]
    }
    for idx, rec in tqdm(enumerate(dataset)):
        anno['images'].append(
            {
                "license": 4,
                "file_name": f"{rec['image_id']}.jpg",
                "coco_url": "http://images.cocodataset.org/val2017/000000397133.jpg",
                "height": 427,
                "width": 640,
                "date_captured": "2013-11-14 17:02:52",
                "flickr_url": "http://farm7.staticflickr.com/6116/6255196340_da26cf2c9e_z.jpg",
                "id": int(rec['image_id'])
            }
        )
        caption_list = [x.split() for x in rec['captions']]
        caption_raw = " ".join(max(caption_list, key=len))
        # for cap_idx, cap in enumerate(rec['captions']):
        anno['annotations'].append({
            'image_id': int(rec['image_id']),
            'id': f"{rec['image_id']}_0",
            'caption': caption_raw
        })
    with open(f"{dataset_name}-short.json", "w") as json_file:
        json.dump(anno, json_file, indent=4) #



def reformat():
    with open("/hpcfs/users/a1956473/projects/vlm-diff/annotations/captions_val2017.json", 'r', encoding='utf-8') as file:
        # Parsing the file into a Python dictionary or list
        data = json.load(file)
    with open("captions_val2017_reformat.json", "w") as json_file:
        json.dump(data, json_file, indent=4) #


def create_metadata(path='/hpcfs/users/a1956473/projects/vlm-diff/flickr30k/dataset.json'):
    with open(path, 'r', encoding='utf-8') as file:
        # Parsing the file into a Python dictionary or list
        data = json.load(file)

    # header = "image_id,file_name,captions\n"
    jsonlist = {
        "train": [],
        "val": [],
        "test": []
    }
    for rec in data['images']:
        newrec = {
            'image_id': str(rec["cocoid"]),
            # 'file_name': rec['filename'][-16:],
            'file_name': rec['filename'],
            'captions': [sen['raw'] for sen in rec['sentences']]
        }
        jsonlist[rec['split'] if rec['split'] != 'restval' else 'train'].append(newrec)
    
    # for key, value in csv_text.items():
    #     with open(f'metadata_{key}.csv', 'w', encoding='utf-8') as csvfile:
    #         csvfile.write(value)
    for split, rec_list in jsonlist.items():
        with open(f'metadata_{split}.jsonl', 'w') as outfile:
            for entry in tqdm(rec_list):
                json.dump(entry, outfile)
                outfile.write('\n')
    pass

def save_jpg():
    print('flag 1')
    with open('/mnt/raid1/namkha/projects/vlm-diff/coco/dataset.json', 'r', encoding='utf-8') as file:
        # Parsing the file into a Python dictionary or list
        data_kar = json.load(file)
    print('flag 2')
    count_not_exist = 0
    for rec in tqdm(data_kar['images']):
        file_name = rec['filename']
        split = rec['split'] if rec['split'] != 'restval' else 'train'
        source_path = f'/mnt/raid1/namkha/projects/vlm-diff/train2014/{file_name}'
        des_path = f'/mnt/raid1/namkha/datasets/coco-karpathy/{split}/{file_name}'
        if os.path.isfile(source_path):
            shutil.move(source_path, des_path)
        else:
            count_not_exist += 1
    print(f'not exist {count_not_exist}')

    pass

def rename():
    # 1. Load your dataset from the Hub
    dataset = load_dataset("namkha1032/coco-mini-15k")
    # 2. Rename the column
    # If your dataset has multiple splits (train, test), this applies to all of them
    dataset = dataset.rename_column("caption", "captions")
    # 3. Push the updated version back to the Hub
    dataset.push_to_hub("namkha1032/coco-mini-15k")

def push():
    print("loading dataset...")
    dataset = load_dataset("imagefolder", data_dir="/mnt/raid1/namkha/datasets/llava-pretrained")
    print("pushing dataset...")
    dataset.push_to_hub("namkha1032/llava-pretrain")
    print("done!")

def count_coco_unique():
    unique = set()
    dataset = load_dataset("namkha1032/coco-mini-15k", split="train")
    for rec in tqdm(dataset):
        unique.add(rec['image_id'])
    dataset = load_dataset("namkha1032/coco-karpathy", split="train")
    for rec in tqdm(dataset):
        unique.add(rec['image_id'])
    print(len(unique))
    
def count_pretrained_unique():
    outer_folder = f"/mnt/raid1/namkha/datasets/llava-pretrained"

    image_extensions = {".jpg", ".jpeg", ".png", ".gif", ".bmp", ".webp", ".tiff"}

    total_images = 0
    name_list = []
    name_set = set()
    for root, dirs, files in os.walk(outer_folder):
        for file in files:
            if os.path.splitext(file)[1].lower() in image_extensions:
                total_images += 1
                file_name = os.path.splitext(file)[0]
                name_list.append(file_name)
                name_set.add(file_name)
    pass

def move_pretrain_images():
    outer_folder = f"/mnt/raid1/namkha/datasets/llava-pretrained"

    image_extensions = (".jpg", ".jpeg", ".png", ".gif", ".bmp", ".webp", ".tiff")

    moved = 0

    for root, dirs, files in os.walk(outer_folder):
        for file in files:
            if file.lower().endswith(image_extensions):
                source_path = os.path.join(root, file)
                destination_path = os.path.join(outer_folder, file)

                # Skip if file is already in outer folder
                if root == outer_folder:
                    continue

                # Handle duplicate filenames
                name, ext = os.path.splitext(file)
                counter = 1
                while os.path.exists(destination_path):
                    destination_path = os.path.join(outer_folder, f"{name}_{counter}{ext}")
                    counter += 1

                shutil.move(source_path, destination_path)
                moved += 1

def remove_empty_folders():
    outer_folder = f"/mnt/raid1/namkha/datasets/llava-pretrained"


    # Walk bottom-up so inner folders get removed before parents
    for root, dirs, files in os.walk(outer_folder, topdown=False):
        for d in dirs:
            folder_path = os.path.join(root, d)
            if not os.listdir(folder_path):  # folder is empty
                os.rmdir(folder_path)
                print(f"Deleted empty folder: {folder_path}")

def create_pretrain_metadata():
    # dataset = load_dataset(f"liuhaotian/LLaVA-Pretrain", split="train")
    with open("/mnt/raid1/namkha/projects/vlm-diff/blip_laion_cc_sbu_558k_meta.json", 'r', encoding='utf-8') as file:
        # Parsing the file into a Python dictionary or list
        dataset = json.load(file)
    # header = "image_id,file_name,captions\n"
#     {
#     "id": "004539375",
#     "image": "00453/004539375.jpg",
#     "blip_caption": "select luxury furniture 3 - inch gel memory foam mattress topper",
#     "url": "http://ec1.ostkcdn.com/images/products/8111140/P15459545.jpg"
#   },
    train_list=[]

    # for rec in dataset:
    #     newrec = {
    #         'image_id': str(rec["cocoid"]),
    #         'file_name': rec['filename'],
    #         'captions': [sen['raw'] for sen in rec['sentences']]
    #     }


    for rec in dataset:
        # conv = rec['conversations']
        # idx = 1 if conv[1]['from'] == 'gpt' else 0
        newrec = {
            'image_id': str(rec['id']),
            'file_name': rec['image'].split('/')[1],
            'captions': [rec['blip_caption']]
        }
        train_list.append(newrec)
    
    # for key, value in csv_text.items():
    #     with open(f'metadata_{key}.csv', 'w', encoding='utf-8') as csvfile:
    #         csvfile.write(value)
    with open(f'metadata.jsonl', 'w') as outfile:
        for entry in tqdm(train_list):
            json.dump(entry, outfile)
            outfile.write('\n')
    pass




if __name__ == "__main__":
    # push()
    # create_metadata("/mnt/raid1/namkha/projects/vlm-diff/coco/dataset.json")
    create_anno()