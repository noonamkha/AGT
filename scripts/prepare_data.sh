#!/bin/bash

#SBATCH --job-name namcapdiff-prepare-data
#SBATCH --partition a100
#SBATCH --nodes 1
#SBATCH --ntasks 1
#SBATCH --cpus-per-task 16
#SBATCH --mem 64G
#SBATCH --time 12:00:00

#SBATCH --output=/hpcfs/users/%u/projects/vlm-diff/logs/preprocess/%x-%j.log
#SBATCH --error=/hpcfs/users/%u/projects/vlm-diff/logs/preprocess/%x-%j.log

export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

source /hpcfs/users/a1956473/miniconda3/etc/profile.d/conda.sh
conda activate diff

cd /hpcfs/users/a1956473/projects/vlm-diff

DATASET=${1:-flickr30k-karpathy}

python -m func.savetensors build --dataset=${DATASET} --split=train --num_workers=16
python -m func.savetensors build --dataset=${DATASET} --split=test --num_workers=16
python -m func.savetensors annotations --dataset=${DATASET}
python -m func.savetensors val_subset --dataset=${DATASET} --split=validation --val_len=100
