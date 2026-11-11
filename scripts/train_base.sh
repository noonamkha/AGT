#!/bin/bash

#SBATCH --job-name train-llava-ft-enc

#SBATCH --partition a100
#SBATCH --nodes 1
#SBATCH --ntasks 1
#SBATCH --gpus-per-node 1
#SBATCH --mem 16G
#SBATCH --time 06:00:00

#SBATCH --output=/hpcfs/users/%u/projects/vlm-diff/logs/train/%x-%j.log
#SBATCH --error=/hpcfs/users/%u/projects/vlm-diff/logs/train/%x-%j.log

#SBATCH --mail-type=ALL
#SBATCH --mail-user=namkha.nguyen@adelaide.edu.au 

export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export HF_EVALUATE_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export DIFFUSERS_OFFLINE=1

source /hpcfs/users/a1956473/miniconda3/etc/profile.d/conda.sh
conda activate diff

cd /hpcfs/users/a1956473/projects/vlm-diff

lora_rank=64
lora_alpha=$((lora_rank * 2))
input_layer=-2
dataset="coco-karpathy"
finetune_mode="mylayer"

# model_name="llava-flickr30k-ft-rank-8-input--2"
# model_name="llava-flickr30k-ft-rank-16-input--2"
# model_name="llava-flickr30k-ft-rank-32-input--2"
# model_name="llava-flickr30k-ft-rank-8-input--1"
# model_name="llava-flickr30k-ft-rank-16-input--1"
# model_name="llava-flickr30k-ft-rank-32-input--1"
model_name="llava-my-ft"
python -m func.train \
    --is_diff=False \
    --batch_size=4 \
    --finetune_mode=${finetune_mode} \
    --lora_rank=${lora_rank} \
    --lora_alpha=${lora_alpha} \
    --input_layer=${input_layer} \
    --dataset=${dataset} \
    --model_name=${model_name}