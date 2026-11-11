#!/bin/bash

#SBATCH --partition a100
#SBATCH --nodes 1
#SBATCH --ntasks 1
#SBATCH --gpus-per-node=1
#SBATCH --mem=8G
#SBATCH --time=00:01:00

#SBATCH --output=slurm-%j.log
#SBATCH --error=slurm-%j.log

#SBATCH --mail-type=ALL
#SBATCH --mail-user=namkha.nguyen@adelaide.edu.au

source /hpcfs/users/a1956473/miniconda3/etc/profile.d/conda.sh
conda activate diff

export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export HF_EVALUATE_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export DIFFUSERS_OFFLINE=1

python /hpcfs/users/a1956473/projects/vlm-diff/z_test.py