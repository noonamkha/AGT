#!/bin/bash

#SBATCH --job-name train-clip-lora-freeze-pooler

#SBATCH --partition a100
#SBATCH --nodes 1
#SBATCH --ntasks 1
#SBATCH --gpus-per-node 1
#SBATCH --mem 16G
#SBATCH --time 02:00:00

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

is_diff=True
architecture_type="sym"
distill_type="freeze"
feature_type="pooler"
loss_fn="sim"
llm_scale=1
diff_scale=1
encoder_range=(0,24)
enc_layer=-1
input_layer=-1
learning_rate=2e-4
weight_decay=0.01
batch_size=128
effective_batch_size=128
epochs=1
is_test=False
target_layers="vision_model,"
dataset="coco-karpathy"

model_id="openai/clip-vit-large-patch14-336"
# model_name="clip-test"
# model_name="clip-freeze-cls"
# model_name="clip-freeze-full"
# model_name="clip-freeze-pool"
model_name="clip-sym-freeze-pooler"
# model_name="clip-ema-cls"
# model_name="clip-ema-full"
# model_name="clip-ema-pool"


# model_name="clip-both-ema-cls"
# model_name="clip-both-ema-full"
# model_name="clip-both-ema-pool"

python -m func.nam \
    --is_diff=${is_diff} \
    --distill_type=${distill_type} \
    --feature_type=${feature_type} \
    --architecture_type=${architecture_type} \
    --loss_fn=${loss_fn} \
    --is_test=${is_test} \
    --target_layers=${target_layers} \
    --weight_decay=${weight_decay} \
    --learning_rate=${learning_rate} \
    --encoder_range=${encoder_range} \
    --norm=True \
    --is_avg=False \
    --diff_scale=${diff_scale} \
    --llm_scale=${llm_scale} \
    --dataset=${dataset} \
    --enc_layer=${enc_layer} \
    --input_layer=${input_layer} \
    --batch_size=${batch_size} \
    --epochs=${epochs} \
    --effective_batch_size=${effective_batch_size} \
    --devices=[0] \
    --model_name=${model_name} \
    --model_id=${model_id} \
    train_enc