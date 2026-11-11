from pycocotools.coco import COCO
from pycocoevalcap.eval import COCOEvalCap
import json
from fire import Fire
from hyperparam import *
import os

def run_benchmark(result_file="llava-ema-cls-sim-first-01-epoch_0", annotation_file="coco-mini"):
    print("------------------------------------------------------------------------")
    for name, value in locals().items():
        print(f"{name}: {value}")
    print("------------------------------------------------------------------------")
    anno_path = os.path.join(root_dir, f"projects/vlm-diff/annotations/{annotation_file}.json")
    results_file = os.path.join(root_dir, f"projects/vlm-diff/results/{result_file}.json")

    coco = COCO(anno_path)

    coco_result = coco.loadRes(results_file)

    coco_eval = COCOEvalCap(coco, coco_result)
    coco_eval.params['image_id'] = coco_result.getImgIds()

    coco_eval.evaluate()

    print("\nEvaluation Scores:")
    for metric, score in coco_eval.eval.items():
        print(f"{metric}: {score:.3f}")


if __name__ == "__main__":
    Fire(run_benchmark)