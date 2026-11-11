#!/bin/bash

#SBATCH --job-name train-llava-llava-base-proj-llm

#SBATCH --partition a100
#SBATCH --nodes 1
#SBATCH --ntasks 1
#SBATCH --gpus-per-node 1
#SBATCH --mem 16G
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

is_diff=False
architecture_type="sym"
distill_type="ema"
feature_type="cls"
loss_fn="sim"
llm_scale=1
diff_scale=2
encoder_range=(0,24)
enc_layer=-1
input_layer=-1
learning_rate=2e-4
weight_decay=0.01
batch_size=2
is_test=False

target_layers="vision_tower,"
# target_layers="vision_tower,multi_modal_projector"
# target_layers="multi_modal_projector,"
# target_layers="multi_modal_projector,language_model"

dataset="coco-karpathy"

# pretrained_enc="clip-custom/epoch_0" # fail

# pretrained_enc="clip-ema-cls/epoch_0" # success
# pretrained_enc="clip-ema-full/epoch_0" # fail
# pretrained_enc="clip-ema-pool/epoch_0" # success
# pretrained_enc="clip-freeze-cls/epoch_0" # success
# pretrained_enc="clip-freeze-full/epoch_0" # fail
# pretrained_enc="clip-freeze-pool/epoch_0" # success

pretrained_enc="clip-both-ema-cls/epoch_0" # success (near fail)
# pretrained_enc="clip-both-ema-full/epoch_0" # fail
# pretrained_enc="clip-both-ema-pool/epoch_0" # fail


# model_name="llava-test"

# model_name="llava-two-enc"
# model_name="llava-two-enc-proj"
# model_name="llava-two-proj"
# model_name="llava-two-proj-llm"

# model_name="llava-base-enc"
# model_name="llava-base-enc-proj"
# model_name="llava-base-proj"
model_name="llava-base-proj-llm"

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
    --pretrained_enc=${pretrained_enc} \
    --batch_size=${batch_size} \
    --devices=[0] \
    --model_name=${model_name} \
    train_image_cap