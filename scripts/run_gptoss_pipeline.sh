#!/bin/bash
# ============================================================
# GPT-OSS-20B Cross-Model Validation Pipeline
# ============================================================
# Expanded grid search:
#   K=4:  4 scorings x 2 scalings = 8 PPL configs (no grouping, 1 expert/group)
#   K=8:  4 scorings x 5 groupings x 2 scalings = 40 PPL configs
#   Total: 48 PPL evaluations
#
# After PPL sweep, selects top-1 config per scoring method (4 total)
# and distills only those 4 selected configs.
#
# GPT-OSS-20B specifics:
#   - 24 layers, 32 experts, top-4 active, intermediate=2880
#   - Batched expert params (gate_up_proj [E, h, 2*inter]), interleaved layout
#   - No shared experts (all 32 routed)
#   - MXFP4 quantized (auto-dequant with torch_dtype=bfloat16)
#   - Dense student: Qwen2ForCausalLM (standard gate_proj + up_proj + down_proj)
#
# Scorings: SF, CP, AWP, DO-AWP
# Groupings (K=8 only): RR, WC, RC, AB, OC
# Scalings: uniform_cp, proportional_cp
#
# Usage:
#   cd <repo-root>
#   nohup bash scripts/run_gptoss_pipeline.sh \
#       >> checkpoints/cross_model/gpt_oss_pipeline.log 2>&1 &
# ============================================================

set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${PROJECT_DIR}"

export NCCL_IB_TIMEOUT=19
export NCCL_P2P_NET_CHUNKSIZE=2097152
export TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC=1800
export TORCH_NCCL_BLOCKING_WAIT=0
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1
unset CUDA_VISIBLE_DEVICES

TEACHER="openai/gpt-oss-20b"
GPUS="0,1,2,3,4,5,6,7"
DS_CONFIG="./configs/ds_zero2_no_overlap.json"
BASE_DIR="./checkpoints/cross_model/gpt_oss"
DISTILL_DIR="${BASE_DIR}/distilled"

timestamp() { date '+%Y-%m-%d %H:%M:%S'; }
log() { echo "[$(timestamp)] $*"; }

mkdir -p "${DISTILL_DIR}"

log "============================================================"
log "GPT-OSS-20B Cross-Model Validation Pipeline"
log "GPUs: ${GPUS}"
log "Grid: 4 scorings x {K=4: 2 scaling, K=8: 5 grouping x 2 scaling} = 48 configs"
log "============================================================"

# ============================================================
# STAGE 1: Expanded PPL Sweep (48 configs, 1 GPU)
# ============================================================
log ""
log "STAGE 1: PPL sweep (4 scoring x 2 K x grouping x 2 scaling)"
log "============================================================"

CUDA_VISIBLE_DEVICES=0 uv run python scripts/run_gptoss_validation.py \
    --model "${TEACHER}" \
    --output-dir "${BASE_DIR}" \
    --calibration-samples 512 \
    --eval-samples 128 \
    --top-ks 4 8

log "PPL sweep complete. Results at ${BASE_DIR}/validation_results_v3.json"

# ============================================================
# STAGE 2: Select top-1 config per scoring method for distillation
# ============================================================
log ""
log "STAGE 2: Select top configs for distillation"
log "============================================================"

# Python snippet reads the results JSON and picks top-1 config per scoring
SELECTED_CONFIGS=$(uv run python3 -c "
import json, sys
from pathlib import Path

results_path = Path('${BASE_DIR}/validation_results_v3.json')
if not results_path.exists():
    print('ERROR: No results file found', file=sys.stderr)
    sys.exit(1)

with open(results_path) as f:
    results = json.load(f)

# Filter out failed configs
valid = [r for r in results if r['ppl'] < 1e8]

# Pick best (lowest PPL) config per scoring method
scoring_bests = {}
for r in valid:
    s = r['scoring']
    if s not in scoring_bests or r['ppl'] < scoring_bests[s]['ppl']:
        scoring_bests[s] = r

# Print selected configs (one per line, format: config_name)
selected = []
for s in ['SF', 'CP', 'AWP', 'DO-AWP']:
    if s in scoring_bests:
        cfg = scoring_bests[s]
        name = cfg['config']
        selected.append(name)
        print(f'  {s}: merged_{name} (PPL={cfg[\"ppl\"]:.0f}, K={cfg[\"K\"]}, '
              f'grouping={cfg.get(\"grouping\", \"-\")}, scaling={cfg[\"scaling\"]})',
              file=sys.stderr)

# Output just the config names (space-separated) for bash
print(' '.join(selected))
" 2>&1)

# Parse: stderr lines start with spaces (for logging), stdout is the config list
SELECTED_LIST=""
while IFS= read -r line; do
    if [[ "${line}" == "  "* ]]; then
        log "${line}"
    else
        SELECTED_LIST="${line}"
    fi
done <<< "${SELECTED_CONFIGS}"

if [ -z "${SELECTED_LIST}" ]; then
    log "ERROR: No configs selected for distillation. Check PPL results."
    exit 1
fi

log "Selected for distillation: ${SELECTED_LIST}"

# Save selection for reference
echo "${SELECTED_LIST}" > "${BASE_DIR}/selected_for_distillation.txt"

# ============================================================
# STAGE 2.5: Create random baselines (GptOssForCausalLM, 1 expert)
# ============================================================
log ""
log "STAGE 2.5: Create random baselines"
log "============================================================"

# Use the first scored config as template for architecture
FIRST_CONFIG=$(echo "${SELECTED_LIST}" | awk '{print $1}')
TEMPLATE="${BASE_DIR}/merged_${FIRST_CONFIG}"

# random_init: all weights random
RI_DIR="${BASE_DIR}/merged_random_init"
if [ -f "${RI_DIR}/config.json" ]; then
    log "  random_init: already exists"
else
    log "  Creating random_init..."
    uv run python3 -c "
import torch, copy
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

config = AutoConfig.from_pretrained('${TEMPLATE}', trust_remote_code=True)
model = AutoModelForCausalLM.from_config(config, torch_dtype=torch.bfloat16)
model.save_pretrained('${RI_DIR}')
tokenizer = AutoTokenizer.from_pretrained('${TEACHER}', trust_remote_code=True)
tokenizer.save_pretrained('${RI_DIR}')
print(f'Saved random_init to ${RI_DIR}')
"
fi

# random_mlp: teacher attention+embeddings, random MLP expert weights
RM_DIR="${BASE_DIR}/merged_random_mlp"
if [ -f "${RM_DIR}/config.json" ]; then
    log "  random_mlp: already exists"
else
    log "  Creating random_mlp..."
    uv run python3 -c "
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

# Load the template merged model (has correct architecture + teacher attention)
model = AutoModelForCausalLM.from_pretrained('${TEMPLATE}', torch_dtype=torch.bfloat16, trust_remote_code=True)
# Reinitialize only expert MLP weights
for name, param in model.named_parameters():
    if 'mlp.experts.' in name:
        torch.nn.init.normal_(param, std=0.02)
model.save_pretrained('${RM_DIR}')
tokenizer = AutoTokenizer.from_pretrained('${TEACHER}', trust_remote_code=True)
tokenizer.save_pretrained('${RM_DIR}')
print(f'Saved random_mlp to ${RM_DIR}')
"
fi

# ============================================================
# STAGE 3: Distill all configs (8 GPUs, serial)
# ============================================================
log ""
log "STAGE 3: Distill selected configs + random baselines"
log "============================================================"

# Combine scored configs + random baselines
# shellcheck disable=SC2086
read -ra SCORED_CONFIGS <<< "${SELECTED_LIST}"
ALL_CONFIGS=("${SCORED_CONFIGS[@]}" "random_init" "random_mlp")
TOTAL=${#ALL_CONFIGS[@]}
DONE=0

distill_one() {
    local CONFIG_NAME="$1"
    local IDX="$2"
    local STUDENT="${BASE_DIR}/merged_${CONFIG_NAME}"
    local OUTPUT="${DISTILL_DIR}/merged_${CONFIG_NAME}"

    if [ ! -f "${STUDENT}/config.json" ]; then
        log "[${IDX}/${TOTAL}] SKIP ${CONFIG_NAME} -- no merged checkpoint"
        return
    fi

    if [ -d "${OUTPUT}/final" ]; then
        log "[${IDX}/${TOTAL}] SKIP ${CONFIG_NAME} -- already distilled"
        return
    fi

    log "[${IDX}/${TOTAL}] Distilling: merged_${CONFIG_NAME}"
    mkdir -p "${OUTPUT}"

    # GptOssForCausalLM student (1 expert). 8 GPUs, GBS = 8 * 4 * 12 = 384.
    uv run deepspeed --include "localhost:${GPUS}" --master_port=29501 \
        scripts/run_distillation.py \
        --teacher "${TEACHER}" \
        --student "${STUDENT}" \
        --output-dir "${OUTPUT}" \
        --deepspeed "${DS_CONFIG}" \
        --max-steps 200 \
        --warmup-steps 20 \
        --save-steps 200 \
        --logging-steps 1 \
        --learning-rate 1e-4 \
        --per-device-batch-size 4 \
        --gradient-accumulation-steps 12 \
        --max-length 4096 \
        --temperature 1.0 \
        > "${OUTPUT}/training_$(date +%Y%m%d_%H%M%S).log" 2>&1

    if [ -d "${OUTPUT}/final" ]; then
        log "[${IDX}/${TOTAL}] DONE merged_${CONFIG_NAME}"
    else
        log "[${IDX}/${TOTAL}] FAILED merged_${CONFIG_NAME}"
    fi

    sleep 5
}

for CONFIG_NAME in "${ALL_CONFIGS[@]}"; do
    DONE=$((DONE + 1))
    distill_one "${CONFIG_NAME}" "${DONE}"
done

# ============================================================
# STAGE 4: Evaluate all distilled configs
# ============================================================
log ""
log "STAGE 4: Evaluate distilled configs"
log "============================================================"

CUDA_VISIBLE_DEVICES=${GPUS} uv run python scripts/evaluate_all_parallel.py \
    --checkpoint-dir "${DISTILL_DIR}" \
    --gpus "0,1,2,3,4,5,6,7"

# ============================================================
# SUMMARY
# ============================================================
log ""
log "============================================================"
log "RESULTS"
log "============================================================"

uv run python3 -c "
import json
from pathlib import Path

base_dir = Path('${BASE_DIR}')
distill_dir = Path('${DISTILL_DIR}')

# 1. PPL results
print('=== PPL Sweep Results (pre-distillation) ===')
ppl_path = base_dir / 'validation_results_v3.json'
if ppl_path.exists():
    with open(ppl_path) as f:
        ppl_results = json.load(f)
    ppl_results.sort(key=lambda x: x['ppl'])
    print(f'{\"Config\":<35} {\"Scoring\":<10} {\"K\":>3} {\"Grouping\":<16} {\"PPL\":>10}')
    print('-' * 80)
    for r in ppl_results[:20]:
        ppl_str = f'{r[\"ppl\"]:,.0f}' if r['ppl'] < 1e8 else 'FAILED'
        grouping = r.get('grouping') or '-'
        print(f'{r[\"config\"]:<35} {r[\"scoring\"]:<10} {r[\"K\"]:>3} {grouping:<16} {ppl_str:>10}')
    if len(ppl_results) > 20:
        print(f'  ... and {len(ppl_results) - 20} more')

# 2. Post-distillation benchmark results
print()
print('=== Post-Distillation Benchmark Results ===')
results = []
for d in sorted(distill_dir.iterdir()):
    if not d.is_dir(): continue
    bench = d / 'eval_results' / 'benchmark_results.json'
    if not bench.exists(): continue
    with open(bench) as f: data = json.load(f)
    accs = [m.get('acc_norm,none') or m.get('acc,none', 0)
            for t, m in data.get('results', {}).items()
            if m.get('acc_norm,none') or m.get('acc,none')]
    if accs:
        avg = sum(accs) / len(accs) * 100
        results.append((d.name, avg))

if results:
    results.sort(key=lambda x: x[1], reverse=True)
    print(f'{\"Config\":<35} {\"Avg\":>8}')
    print('-' * 45)
    for name, avg in results:
        print(f'{name:<35} {avg:>7.2f}%')
else:
    print('  No benchmark results found yet.')

# 3. Scoring hierarchy
print()
print('=== Scoring Hierarchy (avg PPL per scoring) ===')
if ppl_path.exists():
    scoring_ppls = {}
    for r in ppl_results:
        if r['ppl'] < 1e8:
            scoring_ppls.setdefault(r['scoring'], []).append(r['ppl'])
    for s, ppls in sorted(scoring_ppls.items(), key=lambda x: sum(x[1])/len(x[1])):
        print(f'  {s}: avg PPL = {sum(ppls)/len(ppls):.0f} ({len(ppls)} configs)')

# 4. K comparison
print()
print('=== K Comparison (avg PPL per K) ===')
if ppl_path.exists():
    k_ppls = {}
    for r in ppl_results:
        if r['ppl'] < 1e8:
            k_ppls.setdefault(r['K'], []).append(r['ppl'])
    for k, ppls in sorted(k_ppls.items()):
        print(f'  K={k}: avg PPL = {sum(ppls)/len(ppls):.0f} ({len(ppls)} configs)')
" 2>/dev/null

log "DONE"
