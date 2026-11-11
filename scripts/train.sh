#!/bin/bash

#SBATCH --job-name namcapdiff-train
#SBATCH --partition a100
#SBATCH --nodes 1
#SBATCH --ntasks 1
#SBATCH --gpus-per-node 1
#SBATCH --cpus-per-task 16
#SBATCH --mem 64G
#SBATCH --time 24:00:00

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

MODE=${1:-diff}
DATASET=${2:-flickr30k-karpathy}
PRETRAINED=${3:-""}
LAMBDA=${LAMBDA:-1}  

case ${MODE} in
    diff)         MODE_ARGS="--is_diff=True  --gen_as_data=False --is_augmented=False" ;;
    diff_aug)     MODE_ARGS="--is_diff=True  --gen_as_data=False --is_augmented=True" ;;
    baseline)     MODE_ARGS="--is_diff=False --gen_as_data=False --is_augmented=False" ;;
    baseline_gen) MODE_ARGS="--is_diff=False --gen_as_data=True  --is_augmented=False" ;;
    *) echo "unknown mode ${MODE}"; exit 1 ;;
esac

python -m func.main \
    --model_name="${MODE}-${DATASET}" \
    --model_id="namcap" \
    --vis_model_id="openai/clip-vit-base-patch32" \
    --txt_model_id="openai-community/gpt2" \
    --dataset="${DATASET}" \
    --target_layers="projector,vision_tower" \
    --pretrained_weight="${PRETRAINED}" \
    ${MODE_ARGS} \
    \
    --finetune_type="lora" \
    --architecture_type="sym" \
    --distill_type="ema" \
    --base_tau=0.996 \
    --feature_type="cls" \
    --loss_fn="sim" \
    --is_avg=True \
    \
    --lr_projector=1.5e-3 \
    --lr_clip=1e-4 \
    --wd_projector=1e-5 \
    --wd_clip=0.01 \
    --warmup_ratio=0.03 \
    --scheduler_factor=1 \
    --llm_scale=1 \
    --diff_scale=${LAMBDA} \
    \
    --epochs=10 \
    --batch_size=128 \
    --effective_batch_size=128 \
    --val_len=100 \
    --val_batch_size=100 \
    --num_workers=16 \
    --prefetch_factor=2 \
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
    --gen_freq=4 \
    --log_freq=10 \
    \
    --do_sample=False \
    --num_beams=5 \
    --top_p=0.9 \
    --temperature=0.7 \
    --repetition_penalty=1.5 \
    --no_repeat_ngram_size=2 \
    train_namcapdiff
