#!/bin/bash

#SBATCH --job-name test-llava-zero-flickr

#SBATCH --partition a100
#SBATCH --nodes 1
#SBATCH --ntasks 1
#SBATCH --gpus-per-node 1
#SBATCH --mem 8G
#SBATCH --time 00:15:00

#SBATCH --output=/hpcfs/users/%u/projects/vlm-diff/logs/test/%x-%j.log
#SBATCH --error=/hpcfs/users/%u/projects/vlm-diff/logs/test/%x-%j.log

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

model_name="llava-zero-flickr"
dataset="flickr30k-karpathy"
# dataset="coco-mini-15k"
epoch="epoch_0"
python -m func.test \
    --devices=[0] \
    --model_name=${model_name} \
    --dataset=${dataset} \
    --model_path=""
