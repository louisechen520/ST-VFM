#!/usr/bin/env bash
# Run the short-horizon configuration from the supplied experiment script.
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
dataset=${DATASET:-BikeNYC}
python train_st_vfm.py \
  --dataset "$dataset" \
  --data-dir "${DATA_DIR:-datasets}" \
  --checkpoint "${DINO_CHECKPOINT:-checkpoints/dinov2_vits14_reg4_pretrain.pth}" \
  --device_id "${DEVICE_ID:-0}" \
  --task short --size middle --prompt_ST 1 \
  --his_len 6 --pred_len 6 \
  --num_memory_spatial 512 --num_memory_temporal 512 --prompt_content s_p_c \
  --lr 5e-4 --weight 0.1 --log_interval 1 "$@"
