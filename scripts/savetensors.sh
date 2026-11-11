#!/bin/bash

#SBATCH --job-name save-tensor-llava

#SBATCH --partition a100
#SBATCH --nodes 1
#SBATCH --ntasks 1
#SBATCH --gpus-per-node 1
#SBATCH --mem 32G
#SBATCH --time 07:00:00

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

nohup python -m func.savetensors > logs/train/save_llava.log 2>&1 &
nohup python -m func.savetensors --dataset="coco-karpathy" > logs/preprocess/save_coco_val.log 2>&1 &
nohup python -m func.savetensors --dataset="llava-pretrain" > logs/preprocess/save_llava.log 2>&1 &