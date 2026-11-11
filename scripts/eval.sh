#!/bin/bash

#SBATCH --job-name namcapdiff-eval
#SBATCH --partition a100
#SBATCH --nodes 1
#SBATCH --ntasks 1
#SBATCH --gpus-per-node 1
#SBATCH --cpus-per-task 16
#SBATCH --mem 64G
#SBATCH --time 06:00:00

#SBATCH --output=/hpcfs/users/%u/projects/vlm-diff/logs/eval/%x-%j.log
#SBATCH --error=/hpcfs/users/%u/projects/vlm-diff/logs/eval/%x-%j.log

export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

source /hpcfs/users/a1956473/miniconda3/etc/profile.d/conda.sh
conda activate diff

cd /hpcfs/users/a1956473/projects/vlm-diff

MODEL=${1:-diff-flickr30k-karpathy}
TAG=${2:-cider}
DATASET=${3:-flickr30k-karpathy}
CROSS=${4:-coco-karpathy}

COMMON="--model_id=namcap --model_name=${MODEL} --epochs=${TAG} \
    --vis_model_id=openai/clip-vit-base-patch32 --txt_model_id=openai-community/gpt2 \
    --batch_size=128 --num_workers=16 --prefetch_factor=8 --precision=32 --devices=cuda:0"
GEN="--do_sample=False --num_beams=5 --top_p=0.9 --temperature=0.7 --repetition_penalty=1.5 --no_repeat_ngram_size=2"

python -m func.main ${COMMON} ${GEN} --dataset=${DATASET} test_namcap
python -m func.main ${COMMON} ${GEN} --dataset=${CROSS} test_namcap

python -m func.main ${COMMON} --dataset=coco-karpathy run_retrieval
python -m func.main ${COMMON} --dataset=flickr30k-karpathy run_retrieval

for CLS in imagenet caltech101 sun397; do
    python -m func.main ${COMMON} --cls_dataset=${CLS} image_classification
done

python -m func.main ${COMMON} --dataset=coco-karpathy run_gap
