from datasets import load_dataset, load_from_disk
import os




def download_imagecaption(base_path):
    
    ds = load_dataset("aryananand19/imageCaptioning", split = "train[:1000]")
    subset = ds.select(range(500))

    # subset = ds[:500]
    subset.save_to_disk(os.path.join(base_path, "imageCaptioning-500"))


def download_coco_caption(base_path):
    
    ds = load_dataset("lmms-lab/COCO-Caption")
    subset = ds['val'].select(range(2000))

    # subset = ds[:500]
    subset.save_to_disk(os.path.join(base_path, "coco-2000"))

def download_coco_caption1K(base_path):
    '''
    caption & image
    '''
    ds = load_dataset("astro21/coco-caption-train-split-10k")
    subset = ds['train'].select(range(2000))

    # subset = ds[:500]
    subset.save_to_disk(os.path.join(base_path, "coco10k-2000"))
    
if __name__ == '__main__':
    base_path = "/hpcfs/users/a1956473/data/"
    
    
    download_imagecaption(base_path)
    # download_coco_caption(base_path)
    # download_coco_caption1K(base_path)
    
    # subset = load_from_disk(os.path.join(base_path, "data/imageCaptioning-500"))
    # print(len(subset)) 

