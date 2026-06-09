#!/bin/bash
# Scale-up distillation: 4 configs × 2 GPUs × 3000 steps
# Total: ~7 days wall time per run (all 4 run in parallel)
#
# Configs:
#   1. DO-AWP × RR K=8 (our best)     — GPUs 0,1
#   2. SF × WC U K=16 (prior-work)    — GPUs 2,3
#   3. D2D baseline (Qwen3-32B dense)  — GPUs 4,5
#   4. Random MLP (lower bound)         — GPUs 6,7
#
# Hyperparams (from Minitron/Ministral/Kanana consensus):
#   LR=1e-4, min_lr=1e-5, GBS=384, seq=4096, temp=1.0, forward KL
#   WSD schedule: 100 warmup / 2600 stable / 300 decay (10%)
#   Save every 100 steps (keep all), eval PPL every 100 steps
#
# Memory note: mbs=4 OOMs on 2 GPUs (133GB peak). Use mbs=3 (GA=64) or mbs=2 (GA=96).
# mbs=3: GBS = 3 × 64 × 2 = 384. mbs=2: GBS = 2 × 96 × 2 = 384.
# Try mbs=3 first; fall back to mbs=2 if OOM.
#
# Usage:
#   bash scripts/run_scaleup_pipeline.sh          # fresh start
#   bash scripts/run_scaleup_pipeline.sh resume    # resume from latest checkpoints

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${PROJECT_DIR}"

DEEPSPEED="${DEEPSPEED:-deepspeed}"
DS_CONFIG=configs/ds_zero2_config.json
SCRIPT=scripts/run_distillation.py

# Teacher (Qwen3-30B-A3B instruct for all MoE configs, Qwen3-32B for D2D)
TEACHER_MOE="Qwen/Qwen3-30B-A3B"
TEACHER_DENSE="Qwen/Qwen3-32B"

# Student checkpoints (pre-distillation merged models)
STUDENT_BEST="./checkpoints/full_grid/merged/do_awp_round_robin"
STUDENT_SF="./checkpoints/merged_grid_winners/sf_wc_u_k16"
STUDENT_D2D="./checkpoints/d2d_pruned/qwen32b_to_3b"
STUDENT_RANDOM="./checkpoints/base_vs_instruct/merged_random_mlp"

# Output dirs
OUT_BASE="./checkpoints/scaleup"
mkdir -p ${OUT_BASE}

# Resume mode: pass "resume" as first argument
RESUME_ARG=""
if [[ "${1:-}" == "resume" ]]; then
    RESUME_ARG="--resume-from-checkpoint true"
    echo "*** RESUME MODE: will resume from latest checkpoint in each output dir ***"
fi

# Common args
MAX_STEPS=3000
WARMUP=100
DECAY=300
SAVE_STEPS=100
EVAL_PPL_STEPS=100
# SAVE_TOTAL_LIMIT not set → save all checkpoints (no deletion)
MBS=3          # Try 3 first; change to 2 if OOM
GA=64          # 3 × 64 × 2 = 384 GBS; change to 96 if mbs=2
LOGGING=10

# NCCL stability for long runs
export NCCL_IB_TIMEOUT=19
export NCCL_P2P_NET_CHUNKSIZE=2097152
export NCCL_TIMEOUT=3600  # 1h timeout (default 30min too short for eval callback)

COMMON_ARGS="--deepspeed ${DS_CONFIG} \
    --max-steps ${MAX_STEPS} \
    --warmup-steps ${WARMUP} \
    --scheduler-type wsd \
    --decay-steps ${DECAY} \
    --save-steps ${SAVE_STEPS} \
    --eval-ppl-steps ${EVAL_PPL_STEPS} \
    --logging-steps ${LOGGING} \
    --per-device-batch-size ${MBS} \
    --gradient-accumulation-steps ${GA} \
    --learning-rate 1e-4 \
    --min-lr 1e-5 \
    --temperature 1.0 \
    --teacher-top-k 8"

echo "============================================================"
echo "Scale-Up Distillation Pipeline"
echo "============================================================"
echo "Max steps: ${MAX_STEPS}"
echo "Schedule: WSD ${WARMUP}w / $((MAX_STEPS - WARMUP - DECAY))s / ${DECAY}d"
echo "GBS: $((MBS * GA * 2)) (mbs=${MBS} × ga=${GA} × 2 GPUs)"
echo "Save: every ${SAVE_STEPS} steps (keep all)"
echo "Eval PPL: every ${EVAL_PPL_STEPS} steps"
echo "============================================================"

# Run 1: DO-AWP × RR K=8 (our best) — GPUs 0,1
echo "[Run 1/4] DO-AWP × RR K=8 on GPUs 0,1..."
nohup ${DEEPSPEED} --include localhost:0,1 --master_port 29500 ${SCRIPT} \
    --teacher ${TEACHER_MOE} \
    --student ${STUDENT_BEST} \
    --output-dir ${OUT_BASE}/do_awp_rr_k8 \
    ${COMMON_ARGS} ${RESUME_ARG} \
    > ${OUT_BASE}/do_awp_rr_k8.log 2>&1 &
PID1=$!
echo "  PID: ${PID1}"

# Run 2: SF × WC U K=16 (prior-work baseline) — GPUs 2,3
echo "[Run 2/4] SF × WC U K=16 on GPUs 2,3..."
nohup ${DEEPSPEED} --include localhost:2,3 --master_port 29501 ${SCRIPT} \
    --teacher ${TEACHER_MOE} \
    --student ${STUDENT_SF} \
    --output-dir ${OUT_BASE}/sf_wc_u_k16 \
    ${COMMON_ARGS} ${RESUME_ARG} \
    > ${OUT_BASE}/sf_wc_u_k16.log 2>&1 &
PID2=$!
echo "  PID: ${PID2}"

# Run 3: D2D baseline (dense teacher) — GPUs 4,5
# D2D uses Qwen3-32B as teacher (dense), no teacher-top-k override needed
echo "[Run 3/4] D2D baseline on GPUs 4,5..."
nohup ${DEEPSPEED} --include localhost:4,5 --master_port 29502 ${SCRIPT} \
    --teacher ${TEACHER_DENSE} \
    --student ${STUDENT_D2D} \
    --output-dir ${OUT_BASE}/d2d_baseline \
    --deepspeed ${DS_CONFIG} \
    --max-steps ${MAX_STEPS} \
    --warmup-steps ${WARMUP} \
    --scheduler-type wsd \
    --decay-steps ${DECAY} \
    --save-steps ${SAVE_STEPS} \
    --eval-ppl-steps ${EVAL_PPL_STEPS} \
    --logging-steps ${LOGGING} \
    --per-device-batch-size ${MBS} \
    --gradient-accumulation-steps ${GA} \
    --learning-rate 1e-4 \
    --min-lr 1e-5 \
    --temperature 1.0 \
    ${RESUME_ARG} \
    > ${OUT_BASE}/d2d_baseline.log 2>&1 &
PID3=$!
echo "  PID: ${PID3}"

# Run 4: Random MLP (lower bound) — GPUs 6,7
echo "[Run 4/4] Random MLP on GPUs 6,7..."
nohup ${DEEPSPEED} --include localhost:6,7 --master_port 29503 ${SCRIPT} \
    --teacher ${TEACHER_MOE} \
    --student ${STUDENT_RANDOM} \
    --output-dir ${OUT_BASE}/random_mlp \
    ${COMMON_ARGS} ${RESUME_ARG} \
    > ${OUT_BASE}/random_mlp.log 2>&1 &
PID4=$!
echo "  PID: ${PID4}"

echo ""
echo "All 4 runs launched!"
echo "  Run 1 (DO-AWP): PID ${PID1}, log: ${OUT_BASE}/do_awp_rr_k8.log"
echo "  Run 2 (SF):     PID ${PID2}, log: ${OUT_BASE}/sf_wc_u_k16.log"
echo "  Run 3 (D2D):    PID ${PID3}, log: ${OUT_BASE}/d2d_baseline.log"
echo "  Run 4 (Random): PID ${PID4}, log: ${OUT_BASE}/random_mlp.log"
echo ""
echo "Monitor: tail -f ${OUT_BASE}/*.log"
echo "GPU:     watch nvidia-smi"
echo "PIDs saved to ${OUT_BASE}/pids.txt"

echo "${PID1} do_awp_rr_k8" > ${OUT_BASE}/pids.txt
echo "${PID2} sf_wc_u_k16" >> ${OUT_BASE}/pids.txt
echo "${PID3} d2d_baseline" >> ${OUT_BASE}/pids.txt
echo "${PID4} random_mlp" >> ${OUT_BASE}/pids.txt

# Wait for all to complete
wait ${PID1} ${PID2} ${PID3} ${PID4}
echo "All runs complete!"
