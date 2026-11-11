#!/bin/bash

DATASET=${1:-flickr30k-karpathy}
NUM_SHARDS=${2:-3}
CHUNK=10000
for ((i = 0; i < NUM_SHARDS; i++)); do
    start_index=$((i * CHUNK))
    sbatch \
      --job-name=gen-${DATASET}-${start_index} \
      /hpcfs/users/a1956473/projects/vlm-diff/scripts/gen.sh ${start_index} "train" ${DATASET} ${CHUNK}
done
