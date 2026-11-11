#!/bin/bash

#SBATCH --job-name train-llava-flickr-one-enc-proj-03

#SBATCH --partition a100
#SBATCH --nodes 1
#SBATCH --ntasks 1
#SBATCH --gpus-per-node 1
#SBATCH --mem 16G
#SBATCH --time 04:00:00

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
distill_type="ema"
feature_type="cls"
loss_fn="sim"
llm_scale=1
diff_scale=1
encoder_range=(0,24)
enc_layer=-1
input_layer=-1
learning_rate=2e-4
weight_decay=0.01
batch_size=32
effective_batch_size=128
is_test=False
# target_layers="vision_tower,"
target_layers="vision_tower,multi_modal_projector"
dataset="coco-karpathy"
pretrained_enc=""



# model_name="llava-one-enc-proj-03"
# model_name="llava-one-enc-proj-05"
# model_name="llava-one-enc-proj-1"
# model_name="llava-one-enc-proj-2"
# model_name="llava-one-enc-03"
# model_name="llava-one-enc-05"
# model_name="llava-one-enc-1"
# model_name="llava-one-enc-2"

# -------------------------------------------

model_name="llava-flickr-one-enc-proj-03"
# model_name="llava-flickr-one-enc-proj-05"
# model_name="llava-flickr-one-enc-proj-1"
# model_name="llava-flickr-one-enc-proj-2"
# model_name="llava-flickr-one-enc-03"
# model_name="llava-flickr-one-enc-05"
# model_name="llava-flickr-one-enc-1"
# model_name="llava-flickr-one-enc-2"

# model_name="llava-test"

python -m func.nam \
    --is_diff=${is_diff} \
    --architecture_type=${architecture_type} \
    --distill_type=${distill_type} \
    --feature_type=${feature_type} \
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
    --pretrained_enc=${pretrained_enc} \
    --batch_size=${batch_size} \
    --effective_batch_size=${effective_batch_size} \
    --devices=[0] \
    --model_name=${model_name} \
    train_image_cap