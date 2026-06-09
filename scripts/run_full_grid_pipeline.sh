#!/bin/bash
# ============================================================
# Full Grid Pipeline: pre-distill PPL sweep → distillation
# ============================================================
# Phase 1: Run the 350-configuration pre-distill PPL grid sweep
#          (7 scoring × 5 grouping × 2 DP scaling × 5 K values).
# Phase 2: Distill the best (K, DP-scaling) per scoring×grouping pair
#          (35 configurations).
#
# Each phase resumes if its outputs already exist.
#
# Usage:
#   cd <repo-root>
#   nohup bash scripts/run_full_grid_pipeline.sh \
#       >> checkpoints/full_grid/pipeline.log 2>&1 &
# ============================================================
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${PROJECT_DIR}"

export NCCL_IB_TIMEOUT=19
export NCCL_P2P_NET_CHUNKSIZE=2097152

timestamp() { date '+%Y-%m-%d %H:%M:%S'; }
log() { echo "[$(timestamp)] $*"; }

GLOBAL_START=$(date +%s)

log "============================================================"
log "FULL GRID PIPELINE"
log "============================================================"

# ============================================================
# Phase 1: pre-distill PPL grid sweep
# ============================================================
log "PHASE 1: pre-distill PPL grid sweep"

uv run python scripts/run_full_grid_ppl.py 2>&1
PPL_EXIT=$?

if [ ${PPL_EXIT} -ne 0 ]; then
    log "[ERROR] PPL grid sweep failed (exit=${PPL_EXIT})."
    exit ${PPL_EXIT}
fi

QUEUE_SIZE=$(uv run python -c "import json; print(len(json.load(open('checkpoints/full_grid/distill_queue.json'))))" 2>/dev/null)
log "Distill queue: ${QUEUE_SIZE} total configs"

# Free GPU memory before launching distillation
log "Clearing GPU memory from PPL sweep..."
pkill -9 -f "run_full_grid_ppl" 2>/dev/null || true
sleep 15
GPU_MEM=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | sort -rn | head -1)
log "Max GPU memory after cleanup: ${GPU_MEM} MiB"
if [ "${GPU_MEM:-0}" -gt 5000 ]; then
    log "WARNING: GPUs still occupied. Killing all python..."
    pkill -9 -f python 2>/dev/null || true
    sleep 30
fi

# ============================================================
# Phase 2: distillation of the 35 best scoring×grouping configs
# ============================================================
log ""
log "PHASE 2: Distillation (2 parallel streams)"
log "============================================================"

bash scripts/run_full_grid_distill.sh 2>&1

# ============================================================
# Summary
# ============================================================
GLOBAL_ELAPSED=$(( ($(date +%s) - GLOBAL_START) / 3600 ))
log ""
log "PIPELINE COMPLETE — ${GLOBAL_ELAPSED}h total"
log "Results in checkpoints/full_grid/"
