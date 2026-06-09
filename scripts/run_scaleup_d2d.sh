#!/bin/bash
# Scale-up D2D baseline — GPUs 4,5, port 29502
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${PROJECT_DIR}"

export NCCL_IB_TIMEOUT=19
export NCCL_P2P_NET_CHUNKSIZE=2097152
export NCCL_TIMEOUT=3600

DEEPSPEED="${DEEPSPEED:-deepspeed}"
mkdir -p checkpoints/scaleup

nohup ${DEEPSPEED} --include localhost:4,5 --master_port 29502 \
  scripts/run_distillation.py \
  --teacher Qwen/Qwen3-32B \
  --student ./checkpoints/d2d_pruned/qwen32b_to_3b \
  --output-dir ./checkpoints/scaleup/d2d_baseline \
  --deepspeed configs/ds_zero2_config.json \
  --max-steps 3000 --warmup-steps 100 --scheduler-type wsd --decay-steps 300 \
  --save-steps 100 --save-total-limit 3 --eval-ppl-steps 100 --logging-steps 10 \
  --per-device-batch-size 3 --gradient-accumulation-steps 64 \
  --learning-rate 1e-4 --min-lr 1e-5 --temperature 1.0 \
  > checkpoints/scaleup/d2d_baseline.log 2>&1 &

echo "D2D launched: PID $!, log: checkpoints/scaleup/d2d_baseline.log"
