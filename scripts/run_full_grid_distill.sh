#!/bin/bash
# ============================================================
# Full 30-combo distillation: 2 parallel streams
# ============================================================
# Reads distill_queue.json from PPL sweep, splits into 2 streams,
# runs on GPUs 0-3 and 4-7 in parallel. Skips already-distilled configs.
#
# Prerequisites: run_full_grid_ppl.py must have completed.
#
# Usage:
#   cd <repo-root>
#   nohup bash scripts/run_full_grid_distill.sh >> checkpoints/full_grid/distill.log 2>&1 &
# ============================================================

set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${PROJECT_DIR}"

export NCCL_IB_TIMEOUT=19
export NCCL_P2P_NET_CHUNKSIZE=2097152

TEACHER_MODEL="Qwen/Qwen3-30B-A3B"
DS_CONFIG="./configs/ds_zero2_config.json"
DISTILL_DIR="./checkpoints/full_grid/distilled"
QUEUE_FILE="./checkpoints/full_grid/distill_queue.json"
GRID_V1_DIR="./checkpoints/distilled/grid_v1"

MAX_STEPS=200
WARMUP_STEPS=20
SAVE_STEPS=50
LOGGING_STEPS=1
LEARNING_RATE="1e-4"
PER_DEVICE_BATCH_SIZE=4
GRADIENT_ACCUMULATION=24
MAX_LENGTH=4096
TEMPERATURE=1.0

timestamp() { date '+%Y-%m-%d %H:%M:%S'; }
log() { echo "[$(timestamp)] $*"; }

mkdir -p "${DISTILL_DIR}"

if [ ! -f "${QUEUE_FILE}" ]; then
    log "ERROR: ${QUEUE_FILE} not found. Run run_full_grid_ppl.py first."
    exit 1
fi

# Get the list of configs to distill, filtering out already-done ones
CONFIGS=$(uv run python -c "
import json
from pathlib import Path

with open('${QUEUE_FILE}') as f:
    queue = json.load(f)

grid_v1 = Path('${GRID_V1_DIR}')
distill_dir = Path('${DISTILL_DIR}')

# Build set of scoring_grouping combos already done in grid_v1
# Old naming: sf_rr_u_k8, cp_wc_prop_k16, etc.
done_combos = set()
scoring_map = {'sf': 'selection_freq', 'pp': 'preselect_prob', 'ps': 'postselect_prob', 'cp': 'conditional_prob'}
grouping_map = {'rr': 'round_robin', 'wc': 'weight_cluster', 'rc': 'router_cluster'}

if grid_v1.exists():
    for old_dir in grid_v1.iterdir():
        if not (old_dir / 'eval_results' / 'benchmark_results.json').exists():
            continue
        parts = old_dir.name.split('_')
        if len(parts) >= 4:
            s = scoring_map.get(parts[0], '')
            g = grouping_map.get(parts[1], '')
            if s and g:
                done_combos.add(f'{s}_{g}')

for item in queue:
    name = item['name']

    # Check if already done in full_grid
    if (distill_dir / name / 'eval_results' / 'benchmark_results.json').exists():
        continue

    # Check if already done in grid_v1
    if name in done_combos:
        continue

    print(f'{name}|{item[\"path\"]}')
")

if [ -z "${CONFIGS}" ]; then
    log "All configs already distilled!"
    exit 0
fi

# Count total
TOTAL=$(echo "${CONFIGS}" | wc -l)
log "Distilling ${TOTAL} configs in 2 parallel streams"

# Split into 2 streams (odd/even lines)
STREAM_A=$(echo "${CONFIGS}" | awk 'NR%2==1')
STREAM_B=$(echo "${CONFIGS}" | awk 'NR%2==0')

COUNT_A=$(echo "${STREAM_A}" | grep -c '|' || true)
COUNT_B=$(echo "${STREAM_B}" | grep -c '|' || true)
log "Stream A (GPUs 0-3): ${COUNT_A} configs"
log "Stream B (GPUs 4-7): ${COUNT_B} configs"

# Function to run a distillation stream
run_stream() {
    local GPUS="$1"
    local PORT="$2"
    local CONFIGS="$3"
    local STREAM_NAME="$4"

    echo "${CONFIGS}" | while IFS='|' read -r NAME STUDENT_PATH; do
        [ -z "${NAME}" ] && continue
        OUTPUT="${DISTILL_DIR}/${NAME}"

        if [ -d "${OUTPUT}/checkpoint-${MAX_STEPS}" ]; then
            log "[${STREAM_NAME}] [SKIP] ${NAME}"
            continue
        fi

        mkdir -p "${OUTPUT}"
        local START=$(date +%s)
        log "[${STREAM_NAME}] Distilling: ${NAME}"

        uv run deepspeed --include "localhost:${GPUS}" --master_port=${PORT} scripts/run_distillation.py \
            --teacher "${TEACHER_MODEL}" \
            --student "${STUDENT_PATH}" \
            --output-dir "${OUTPUT}" \
            --deepspeed "${DS_CONFIG}" \
            --max-steps "${MAX_STEPS}" \
            --warmup-steps "${WARMUP_STEPS}" \
            --save-steps "${SAVE_STEPS}" \
            --logging-steps "${LOGGING_STEPS}" \
            --learning-rate "${LEARNING_RATE}" \
            --per-device-batch-size "${PER_DEVICE_BATCH_SIZE}" \
            --gradient-accumulation-steps "${GRADIENT_ACCUMULATION}" \
            --max-length "${MAX_LENGTH}" \
            --temperature "${TEMPERATURE}" \
            > "${OUTPUT}/training_$(date +%Y%m%d_%H%M%S).log" 2>&1
        local EXIT=$?
        local ELAPSED=$(( ($(date +%s) - START) / 60 ))

        if [ -d "${OUTPUT}/checkpoint-${MAX_STEPS}" ]; then
            log "[${STREAM_NAME}] [DONE] ${NAME} — ${ELAPSED}min"

            # Evaluate
            log "[${STREAM_NAME}] Evaluating: ${NAME}"
            REAL_CKPT=$(readlink -f "${OUTPUT}/checkpoint-${MAX_STEPS}")
            # Eval uses CUDA_VISIBLE_DEVICES directly (not deepspeed), so env var works
            CUDA_VISIBLE_DEVICES="${GPUS}" bash scripts/evaluate_checkpoint.sh "${REAL_CKPT}" "${OUTPUT}/eval_results" \
                > "${OUTPUT}/eval_$(date +%Y%m%d_%H%M%S).log" 2>&1

            if [ -f "${OUTPUT}/eval_results/benchmark_results.json" ]; then
                log "[${STREAM_NAME}] [EVAL OK] ${NAME}"
            else
                log "[${STREAM_NAME}] [EVAL FAIL] ${NAME}"
            fi
        else
            log "[${STREAM_NAME}] [FAILED] ${NAME} — ${ELAPSED}min (exit=${EXIT})"
        fi

        sleep 10
    done
}

# Launch both streams in parallel
log "Launching Stream A (GPUs 0-3)..."
run_stream "0,1,2,3" "29500" "${STREAM_A}" "A" &
PID_A=$!

log "Launching Stream B (GPUs 4-7)..."
run_stream "4,5,6,7" "29501" "${STREAM_B}" "B" &
PID_B=$!

log "Both streams running (PIDs: A=${PID_A}, B=${PID_B})"
log "Waiting for completion..."

wait ${PID_A}
log "Stream A complete"
wait ${PID_B}
log "Stream B complete"

# Final summary
log "============================================================"
log "FULL GRID DISTILLATION COMPLETE"
log "============================================================"

uv run python -c "
import json
from pathlib import Path

distill_dir = Path('${DISTILL_DIR}')
grid_v1 = Path('${GRID_V1_DIR}')

results = []

# Collect from full_grid distillations
for d in sorted(distill_dir.iterdir()):
    if not d.is_dir(): continue
    bench = d / 'eval_results' / 'benchmark_results.json'
    if not bench.exists(): continue
    with open(bench) as f: data = json.load(f)
    accs = [m.get('acc_norm,none') or m.get('acc,none')
            for t, m in data.get('results', {}).items()
            if m.get('acc_norm,none') or m.get('acc,none')]
    if accs:
        results.append((d.name, sum(accs)/len(accs)*100, 'new'))

# Collect from grid_v1 (existing)
if grid_v1.exists():
    for d in sorted(grid_v1.iterdir()):
        if not d.is_dir(): continue
        bench = d / 'eval_results' / 'benchmark_results.json'
        if not bench.exists(): continue
        with open(bench) as f: data = json.load(f)
        accs = [m.get('acc_norm,none') or m.get('acc,none')
                for t, m in data.get('results', {}).items()
                if m.get('acc_norm,none') or m.get('acc,none')]
        if accs:
            results.append((d.name, sum(accs)/len(accs)*100, 'grid_v1'))

results.sort(key=lambda x: x[1], reverse=True)
print(f'{\"Config\":<40} {\"Avg\":>8} {\"Source\":<10}')
print('-' * 60)
for name, avg, src in results[:30]:
    print(f'{name:<40} {avg:>7.2f}% {src:<10}')
" 2>/dev/null

log "DONE"
