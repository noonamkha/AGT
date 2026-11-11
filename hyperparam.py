import os

root_dir = os.environ.get("VLMDIFF_ROOT", "/hpcfs/users/a1956473")
PROJECT_DIR = os.environ.get("VLMDIFF_PROJECT_DIR", os.path.join(root_dir, "projects", "vlm-diff"))

HF_NAMESPACE = os.environ.get("VLMDIFF_HF_NAMESPACE", "noonamkha")

FOLDER_DIFF = os.environ.get("VLMDIFF_GEN_DIR", os.path.join(root_dir, "datasets"))
TENSORS_DIR = os.environ.get("VLMDIFF_TENSORS_DIR", os.path.join(root_dir, "datasets"))
CHECKPOINTS_FOLDER = os.environ.get("VLMDIFF_CHECKPOINTS", os.path.join(PROJECT_DIR, "checkpoints"))
RESULT_FOLDER = os.environ.get("VLMDIFF_RESULTS", os.path.join(PROJECT_DIR, "results"))
ANNOTATIONS_FOLDER = os.environ.get("VLMDIFF_ANNOTATIONS", os.path.join(PROJECT_DIR, "annotations"))
LLAVA_MODEL_CONFIG_FOLDER = os.path.join(PROJECT_DIR, "configs", "llava_model")

NUM_DIFF_IMAGES = int(os.environ.get("VLMDIFF_NUM_GEN", 8))

DATASET_COCO = "coco-karpathy"
DATASET_DIFF = "coco-gen"


def gen_dir_name(dataset):
    return "coco-gen" if "coco" in dataset else ("flickr30k-gen" if "flickr" in dataset else f"{dataset}-gen")


def tensors_dir(dataset):
    return os.path.join(TENSORS_DIR, f"{dataset.split('/')[-1]}-safetensors")
