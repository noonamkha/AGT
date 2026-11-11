#!/bin/bash

#SBATCH --job-name namcap-vip-1

#SBATCH --partition a100
#SBATCH --nodes 1
#SBATCH --ntasks 1
#SBATCH --gpus-per-node 1
#SBATCH --mem 64G
#SBATCH --time 08:00:00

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

nohup python -m func.nam_pt \
    --model_name="namcap-vip-1" \
    --model_id="namcap" \
    --vis_model_id="openai/clip-vit-base-patch32" \
    --txt_model_id="openai-community/gpt2" \
    --dataset="coco-karpathy" \
    --target_layers="vision_tower,projector" \
    --pretrained_weight="" \
    \
    --is_diff=True \
    --finetune_type="lora" \
    --architecture_type="sym" \
    --distill_type="freeze" \
    --feature_type="cls" \
    --loss_fn="sim" \
    \
    --lr_projector=4e-4 \
    --lr_clip=4e-6 \
    --wd_projector=0.01 \
    --wd_clip=0.01 \
    --warmup_ratio=0.03 \
    --scheduler_factor=1 \
    --llm_scale=1 \
    --diff_scale=0.5 \
    \
    --epochs=10 \
    --batch_size=128 \
    --effective_batch_size=128 \
    --num_workers=8 \
    --prefetch_factor=8 \
    --is_shuffle=True \
    \
    --lora_rank=8 \
    --lora_alpha=16 \
    --lora_dropout=0.05 \
    \
    --precision=32 \
    --devices="cuda:1" \
    --is_val=True \
    --is_gen=True \
    --gen_freq=10 \
    --is_find_lr=False \
    image_classification > logs/train/namcap-vip-1.log 2>&1 &