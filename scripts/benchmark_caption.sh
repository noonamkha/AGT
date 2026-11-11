my_result="coco-karpathy-namcap-vip-2-phoenix-epoch_best"

nohup python -m func.nam_pt \
    --coco_result="coco-karpathy" \
    --my_result="coco-karpathy-namcap-vip-2-phoenix-epoch_best" \
    run_coco > logs/benchmark/${my_result}.log 2>&1 &