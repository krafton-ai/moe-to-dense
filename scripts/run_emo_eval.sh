#!/bin/bash
# ============================================================
# EMO / StdMoE benchmark eval (HF backend)
# ============================================================
# Auto-discovers the distilled EMO and StdMoE students and evaluates the five
# downstream benchmarks (Winogrande, HellaSwag, ARC-E, ARC-C, MMLU) via the HF
# backend, distributing students round-robin over the visible GPUs.
#
# Usage:
#   cd <repo-root>
#   bash scripts/run_emo_eval.sh
# ============================================================

set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${PROJECT_DIR}"

export TOKENIZERS_PARALLELISM=false
export HF_HUB_DISABLE_PROGRESS_BARS=1

timestamp() { date '+%Y-%m-%d %H:%M:%S'; }
log() { echo "[$(timestamp)] $*"; }

mapfile -t MODELS < <(
  for d in checkpoints/emo_distill/distilled/final checkpoints/stdmoe_distill/distilled/final; do
    [ -f "$d/config.json" ] && echo "$d"
  done
)
if [ "${#MODELS[@]}" -eq 0 ]; then
  log "No distilled students found — run run_emo_pipeline.sh / run_stdmoe_pipeline.sh first"
  exit 0
fi

mapfile -t GPUS < <(nvidia-smi --query-gpu=index --format=csv,noheader | tr -d ' ')
NG=${#GPUS[@]}; [ "$NG" -eq 0 ] && NG=1
log "Evaluating ${#MODELS[@]} student(s) across ${NG} GPU(s)"

run_worker() {
  local gpu=$1; shift
  for model in "$@"; do
    local outdir="$model/eval_results"; mkdir -p "$outdir"
    log "GPU$gpu START $model"
    CUDA_VISIBLE_DEVICES=$gpu uv run python scripts/eval_emo_hf.py \
        --model "$model" --output "$outdir" --device cuda:0 >> "$outdir/eval.log" 2>&1
    log "GPU$gpu DONE  $model -> $(tail -1 "$outdir/eval.log")"
  done
}

PIDS=()
for g in "${!GPUS[@]}"; do
  SUBSET=()
  for ((i = g; i < ${#MODELS[@]}; i += NG)); do SUBSET+=("${MODELS[$i]}"); done
  [ "${#SUBSET[@]}" -eq 0 ] && continue
  run_worker "${GPUS[$g]}" "${SUBSET[@]}" &
  PIDS+=($!)
done
[ "${#PIDS[@]}" -gt 0 ] && wait "${PIDS[@]}"
log "ALL EVALS COMPLETE"
