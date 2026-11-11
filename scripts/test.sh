#!/bin/bash

#SBATCH --job-name test-llava-zero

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



python -m func.nam_pt \
    --model_id="namcap" \
    --model_name="namcap-large-0" \
    --vis_model_id="openai/clip-vit-base-patch32" \
    --txt_model_id="openai-community/gpt2" \
    --epochs="epoch_best" \
    --batch_size=64 \
    --num_workers=16 \
    --prefetch_factor=8 \
    --precision=16 \
    --devices='cuda:1' \
    --dataset="coco-karpathy" \
    --do_sample=False \
    --num_beams=5 \
    --top_p=0.9 \
    --temperature=0.5 \
    --repetition_penalty=1.5 \
    --no_repeat_ngram_size=2 \
    test_namcap