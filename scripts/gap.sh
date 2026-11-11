dataset="flickr30k-karpathy"
batch_size=128
model_name="llava-lora-pooler-1"
epoch="epoch_0"
devices=(0,)
model_id="openai/clip-vit-large-patch14-336"
model_base=""

model_name="llava-lora-05"
# model_name="llava-one-enc-proj-05"
# namcap-vip-base-0/cider
python -m func.nam_pt \
    --model_id="namcap" \
    --model_name="namcap-vip-large-phx" \
    --vis_model_id="openai/clip-vit-large-patch14" \
    --txt_model_id="openai-community/gpt2" \
    --dataset="coco-karpathy" \
    --batch_size=128 \
    --num_workers=16 \
    --prefetch_factor=8 \
    --epochs="spice" \
    --devices="cuda:1" \
    run_gap

    
python -m func.nam_pt \
    --model_id="namcap" \
    --model_name="namcap-vip-base-0" \
    --vis_model_id="openai/clip-vit-base-patch32" \
    --txt_model_id="openai-community/gpt2" \
    --dataset="coco-karpathy" \
    --batch_size=128 \
    --num_workers=16 \
    --prefetch_factor=8 \
    --precision=32 \
    --epochs="cider" \
    --devices="cuda:1" \
    run_gap

    
python -m func.nam_pt \
    --model_id="namcap" \
    --model_name="namcap-vip-large-phx" \
    --vis_model_id="openai/clip-vit-large-patch14" \
    --txt_model_id="openai-community/gpt2" \
    --dataset="flickr30k-karpathy" \
    --batch_size=128 \
    --num_workers=16 \
    --prefetch_factor=8 \
    --precision=32 \
    --epochs="spice" \
    --devices="cuda:1" \
    run_gap

    
python -m func.nam_pt \
    --model_id="namcap" \
    --model_name="llava-lora-01" \
    --vis_model_id="openai/clip-vit-large-patch14-336" \
    --txt_model_id="openai-community/gpt2" \
    --dataset="coco-karpathy" \
    --batch_size=128 \
    --num_workers=16 \
    --prefetch_factor=8 \
    --precision=32 \
    --epochs="epoch_0" \
    --devices="cuda:1" \
    run_gap

    
python -m func.nam_pt \
    --model_id="namcap" \
    --model_name="llava-one-enc-proj-05" \
    --vis_model_id="openai/clip-vit-large-patch14-336" \
    --txt_model_id="openai-community/gpt2" \
    --dataset="coco-karpathy" \
    --batch_size=128 \
    --num_workers=16 \
    --prefetch_factor=8 \
    --precision=32 \
    --epochs="epoch_0" \
    --devices="cuda:1" \
    run_gap_old

    
python -m func.nam_pt \
    --model_id="namcap" \
    --model_name=namcap-vip-base-0"" \
    --vis_model_id="openai/clip-vit-base-patch32" \
    --txt_model_id="openai-community/gpt2" \
    --dataset="coco-karpathy" \
    --batch_size=128 \
    --num_workers=16 \
    --prefetch_factor=8 \
    --precision=32 \
    --epochs="cider" \
    --devices="cuda:1" \
    run_gap_old