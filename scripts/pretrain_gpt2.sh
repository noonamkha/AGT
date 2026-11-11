#!/bin/bash

#SBATCH --job-name namcap-pretrain-flickr30k

#SBATCH --partition a100
#SBATCH --nodes 1
#SBATCH --ntasks 1
#SBATCH --gpus-per-node 1
#SBATCH --mem 32G
#SBATCH --time 01:00:00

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

python -m func.main \
    --model_name="namcap-pretrain-flickr30k" \
    --model_id="namcap" \
    --vis_model_id="openai/clip-vit-base-patch32" \
    --txt_model_id="openai-community/gpt2" \
    --dataset="flickr30k-karpathy" \
    --target_layers="projector," \
    --pretrained_weight="" \
    \
    --is_diff=False \
    --finetune_type="full" \
    --architecture_type="sym" \
    --distill_type="freeze" \
    --feature_type="cls" \
    --loss_fn="sim" \
    --is_avg=True \
    \
    --lr_projector=1e-3 \
    --lr_clip=4e-6 \
    --wd_projector=0.01 \
    --wd_clip=0.01 \
    --warmup_ratio=0.1 \
    --scheduler_factor=1 \
    --llm_scale=1 \
    --diff_scale=0.5 \
    \
    --epochs=4 \
    --batch_size=64 \
    --effective_batch_size=64 \
    --num_workers=4 \
    --prefetch_factor=8 \
    --is_shuffle=True \
    \
    --lora_rank=4 \
    --lora_alpha=8 \
    --lora_dropout=0.05 \
    \
    --precision=32 \
    --devices="cuda:0" \
    --is_val=False \
    --is_gen=True \
    --gen_freq=10 \
    --is_find_lr=False \
    \
    --do_sample=False \
    --num_beams=5 \
    --top_p=0.9 \
    --temperature=0.7 \
    --repetition_penalty=1.5 \
    --no_repeat_ngram_size=2 \
    train_namcap