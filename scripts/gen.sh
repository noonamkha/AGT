#!/bin/bash

#SBATCH --partition a100
#SBATCH --nodes 1
#SBATCH --ntasks 1
#SBATCH --gpus-per-node 1
#SBATCH --mem 12G
#SBATCH --time 01:00:00

#SBATCH --output=/hpcfs/users/%u/projects/vlm-diff/logs/gen/%x-%j.log
#SBATCH --error=/hpcfs/users/%u/projects/vlm-diff/logs/gen/%x-%j.log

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

START_INDEX=$1
SPLIT=${2:-train}
DATASET=${3:-flickr30k-karpathy}
CHUNK=${4:-10000}
python -m func.gen gen_image \
    --dataset=${DATASET} \
    --split=${SPLIT} \
    --start_index=${START_INDEX} \
    --end_index=$((START_INDEX + CHUNK)) \
    --num_images=8 \
    --num_inference_steps=4 \
    --guidance_scale=10.0
