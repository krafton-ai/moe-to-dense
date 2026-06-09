#!/bin/bash
# ============================================================
# EMO MoE-to-Dense Pipeline (DO-ACP, pure pruning at K=k_routed=7)
# ============================================================
# The single EMO configuration reported in the paper (Section "Compatibility
# with modularity-aware pretraining", Table 11). Stages:
#   Stage 0: Download the modularity-aware EMO teacher (trust_remote_code)
#   Stage 1: Calibrate + merge (DO-ACP, K=7) + pre-distill WikiText-2 PPL
#   Stage 2: Distill the merged student from the EMO teacher (2 GPUs, ZeRO-2)
#   Stage 3: Benchmark eval of the distilled student
# Post-distill WikiText-2 PPL: run scripts/run_emo_wt2_ppl.sh afterwards.
#
# Usage:
#   cd <repo-root>
#   nohup bash scripts/run_emo_pipeline.sh >> checkpoints/emo_distill/pipeline.log 2>&1 &
# ============================================================

set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${PROJECT_DIR}"

export ATTN_IMPLEMENTATION=flash_attention_2
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

TEACHER="./checkpoints/emo_1b14b_1T"
HF_REPO="allenai/Emo_1b14b_1T"
BASE_DIR="./checkpoints/emo_distill"
MERGED="${BASE_DIR}/merged"
DISTILLED="${BASE_DIR}/distilled"
DS_CONFIG="./configs/ds_zero2_cpu_offload.json"

timestamp() { date '+%Y-%m-%d %H:%M:%S'; }
log() { echo "[$(timestamp)] $*"; }

mkdir -p "${BASE_DIR}"

log "============================================================"
log "EMO MoE-to-Dense Pipeline (DO-ACP, K=7)"
log "============================================================"

# ============================================================
# STAGE 0: Download teacher (trust_remote_code needs local modeling files)
# ============================================================
if [ ! -f "${TEACHER}/config.json" ] || [ "$(ls "${TEACHER}"/model-*-of-*.safetensors 2>/dev/null | wc -l)" -eq 0 ]; then
    log "STAGE 0: downloading ${HF_REPO} -> ${TEACHER}"
    uv run python -c "from huggingface_hub import snapshot_download; snapshot_download('${HF_REPO}', local_dir='${TEACHER}')"
else
    log "STAGE 0: teacher present at ${TEACHER} — skipping"
fi

# ============================================================
# STAGE 1: Calibrate + merge (DO-ACP, K=7) + pre-distill PPL
# ============================================================
log ""
log "STAGE 1: Calibrate + merge + pre-distill PPL"
log "============================================================"
if [ -f "${MERGED}/config.json" ]; then
    log "Merged student already exists — skipping"
else
    CUDA_VISIBLE_DEVICES=0 uv run python scripts/emo_calibrate_and_merge.py \
        --teacher "${TEACHER}" \
        --output "${MERGED}" \
        --k-routed 7 \
        --calib-sequences 512 --calib-seq-len 2048 --calib-batch-size 2 \
        --gram-max-tokens 300000 \
        --eval-ppl --ppl-chunks 20
fi
[ -f "${MERGED}/config.json" ] || { log "ERROR: merged student missing"; exit 1; }

# ============================================================
# STAGE 2: Distill the merged student (2 GPUs, ZeRO-2 CPU offload)
# ============================================================
log ""
log "STAGE 2: Distill DO-ACP K=7"
log "============================================================"
if [ -d "${DISTILLED}/final" ]; then
    log "Distilled student already exists — skipping"
else
    uv run deepspeed --num_gpus=2 scripts/run_distillation.py \
        --teacher "${TEACHER}" \
        --student "${MERGED}" \
        --output-dir "${DISTILLED}" \
        --deepspeed "${DS_CONFIG}" \
        --max-steps 200 \
        --warmup-steps 10 --decay-steps 10 --scheduler-type wsd \
        --learning-rate 1e-4 --min-lr 1e-5 \
        --per-device-batch-size 2 --gradient-accumulation-steps 96 \
        --max-length 4096 --temperature 1.0 --kl-direction forward \
        --save-steps 201 --save-total-limit 1 \
        --gradient-checkpointing --logging-steps 10
fi

# ============================================================
# STAGE 3: Benchmark eval
# ============================================================
log ""
log "STAGE 3: Benchmark eval"
log "============================================================"
if [ -f "${DISTILLED}/final/config.json" ]; then
    mkdir -p "${DISTILLED}/final/eval_results"
    CUDA_VISIBLE_DEVICES=0 uv run python scripts/eval_emo_hf.py \
        --model "${DISTILLED}/final" \
        --output "${DISTILLED}/final/eval_results" --device cuda:0
fi

log ""
log "DONE — post-distill WikiText-2 PPL: bash scripts/run_emo_wt2_ppl.sh"
