#!/bin/bash
# ============================================================
# Base Model A/B Test — Distillation Pipeline
# ============================================================
# Distills top-1 config per scoring (4) + 2 random baselines = 6 total
# using Qwen3-30B-A3B-Base as teacher.
#
# Prereq: PPL sweep already done (run_base_ppl_sweep.py --resume)
#   - checkpoints/base_vs_instruct/importance_scores_base.json
#   - checkpoints/base_vs_instruct/gram_matrices_base.pt
#   - checkpoints/base_vs_instruct/full_grid_ppl.json
#
# Selected configs (top-1 per scoring from base PPL sweep):
#   AWP:    awp_oc_u_k16      (PPL=2,424)
#   DO-AWP: do_awp_ab_prop_k16 (PPL=5,697)
#   CP:     cp_oc_prop_k16     (PPL=8,175)
#   SF:     sf_rc_u_k16        (PPL=13,370)
#   + random_init, random_mlp baselines
#
# Usage:
#   cd <repo-root>
#   nohup bash scripts/run_base_distill_pipeline.sh \
#       >> checkpoints/base_vs_instruct/pipeline.log 2>&1 &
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

TEACHER="Qwen/Qwen3-30B-A3B-Base"
GPUS="0,1,2,3,4,5,6,7"
DS_CONFIG="./configs/ds_zero2_config.json"
BASE_DIR="./checkpoints/base_vs_instruct"
DISTILL_DIR="${BASE_DIR}/distilled"

# Configs: top-1 per scoring from PPL sweep
SCORED_CONFIGS=("awp_oc_u_k16" "do_awp_ab_prop_k16" "cp_oc_prop_k16" "sf_rc_u_k16")
BASELINES=("random_init" "random_mlp")
ALL_CONFIGS=("${SCORED_CONFIGS[@]}" "${BASELINES[@]}")

timestamp() { date '+%Y-%m-%d %H:%M:%S'; }
log() { echo "[$(timestamp)] $*"; }

mkdir -p "${DISTILL_DIR}"

log "============================================================"
log "Base Model A/B Test — Distillation Pipeline"
log "Teacher: ${TEACHER}"
log "GPUs: ${GPUS}"
log "Configs: ${SCORED_CONFIGS[*]} + ${BASELINES[*]}"
log "============================================================"

# ============================================================
# STAGE 1: Create merged checkpoints from cached scores
# ============================================================
log ""
log "STAGE 1: Create merged checkpoints"
log "============================================================"

CUDA_VISIBLE_DEVICES=0 uv run python3 -c "
import sys, json, gc, torch
sys.path.insert(0, '.')
from pathlib import Path
from modules import ExpertImportanceCollector, ExpertMerger, MergingConfig
from modules.gram_logdet import GramCollector, compute_reap_scores, compute_gram_logdet_scores
from transformers import AutoModelForCausalLM, AutoTokenizer

BASE_DIR = Path('${BASE_DIR}')

# (scoring_internal, grouping, scaling, k, name)
configs = [
    ('reap',             'output_cluster',   'uniform',      16, 'awp_oc_u_k16'),
    ('gld_reap',         'dominant_expert',   'proportional', 16, 'do_awp_ab_prop_k16'),
    ('conditional_prob', 'output_cluster',    'proportional', 16, 'cp_oc_prop_k16'),
    ('selection_freq',   'router_cluster',    'uniform',      16, 'sf_rc_u_k16'),
]

# Check which already exist
to_merge = []
for scoring, grouping, scaling, k, name in configs:
    out_dir = BASE_DIR / f'merged_{name}'
    if (out_dir / 'config.json').exists():
        print(f'  SKIP {name} — already exists')
    else:
        to_merge.append((scoring, grouping, scaling, k, name))

if not to_merge:
    print('All merged checkpoints already exist.')
    sys.exit(0)

# Load base model
print('Loading base model...')
model = AutoModelForCausalLM.from_pretrained(
    '${TEACHER}', torch_dtype=torch.bfloat16,
    device_map='auto', trust_remote_code=True,
)
tokenizer = AutoTokenizer.from_pretrained('${TEACHER}', trust_remote_code=True)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token
print('Model loaded.')

# Load cached importance scores
print('Loading cached importance scores...')
collector = ExpertImportanceCollector(model)
collector.load(BASE_DIR / 'importance_scores_base.json')

sf_scores = collector.get_selection_freq_scores(normalize=True)
cp_scores = collector.get_conditional_prob_scores(normalize=True)
cp_raw    = collector.get_conditional_prob_scores(normalize=False)

# Load cached Gram matrices
print('Loading cached Gram matrices...')
gram_collector = GramCollector(model)
gram_collector.load(BASE_DIR / 'gram_matrices_base.pt')
grams = gram_collector.get_gram_matrices()

# Compute derived scores
reap_scores = compute_reap_scores(cp_raw, grams)

SCORING_TO_MERGER = {
    'selection_freq':   'selection_freq',
    'conditional_prob': 'conditional_prob',
    'reap':             'conditional_prob',
    'gld_reap':         'gram_logdet',
}

def get_scores(scoring, k):
    if scoring == 'selection_freq':   return sf_scores
    elif scoring == 'conditional_prob': return cp_scores
    elif scoring == 'reap':           return reap_scores
    elif scoring == 'gld_reap':
        return compute_gram_logdet_scores(
            {l: s * grams[l].diag().clamp(min=0).sqrt() if l in grams else s
             for l, s in cp_raw.items()},
            grams, top_k=k,
        )

for scoring, grouping, scaling, k, name in to_merge:
    print(f'\nMerging {name} (scoring={scoring}, grouping={grouping}, scaling={scaling}, k={k})...')
    out_dir = BASE_DIR / f'merged_{name}'

    scores = get_scores(scoring, k)
    merger_scoring = SCORING_TO_MERGER[scoring]
    merging_config = MergingConfig(
        scoring=merger_scoring, grouping=grouping, scaling=scaling, top_k=k,
    )
    merger = ExpertMerger(config=merging_config)
    gram_for_merge = grams if grouping == 'output_cluster' else None

    dense_model = merger.merge_experts(
        model, scores, output_dir=str(out_dir),
        tie_embeddings=False, gram_matrices=gram_for_merge,
    )
    tokenizer.save_pretrained(str(out_dir))
    print(f'  Saved to {out_dir}')

    del dense_model
    gc.collect(); torch.cuda.empty_cache()

print('\nAll merged checkpoints created.')
"

if [ $? -ne 0 ]; then
    log "ERROR: Merge stage failed"
    exit 1
fi

# ============================================================
# STAGE 2: Create random baselines
# ============================================================
log ""
log "STAGE 2: Create random baselines"
log "============================================================"

# Use the first scored config as template for architecture
TEMPLATE="${BASE_DIR}/merged_awp_oc_u_k16"

# random_init: all weights random (from config)
RI_DIR="${BASE_DIR}/merged_random_init"
if [ -f "${RI_DIR}/config.json" ]; then
    log "  random_init: already exists"
else
    log "  Creating random_init..."
    uv run python3 -c "
import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

config = AutoConfig.from_pretrained('${TEMPLATE}', trust_remote_code=True)
model = AutoModelForCausalLM.from_config(config, torch_dtype=torch.bfloat16)
model.save_pretrained('${RI_DIR}')
tokenizer = AutoTokenizer.from_pretrained('${TEMPLATE}', trust_remote_code=True)
tokenizer.save_pretrained('${RI_DIR}')
print(f'Saved random_init to ${RI_DIR}')
"
fi

# random_mlp: teacher attention+embeddings, random MLP weights
RM_DIR="${BASE_DIR}/merged_random_mlp"
if [ -f "${RM_DIR}/config.json" ]; then
    log "  random_mlp: already exists"
else
    log "  Creating random_mlp..."
    uv run python3 -c "
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

# Load merged model (has teacher attention + embeddings)
model = AutoModelForCausalLM.from_pretrained(
    '${TEMPLATE}', torch_dtype=torch.bfloat16, trust_remote_code=True,
)
# Reinitialize only MLP weights (gate_proj, up_proj, down_proj)
for name, param in model.named_parameters():
    if 'mlp.' in name and 'norm' not in name.lower():
        torch.nn.init.normal_(param, std=0.02)
model.save_pretrained('${RM_DIR}')
tokenizer = AutoTokenizer.from_pretrained('${TEMPLATE}', trust_remote_code=True)
tokenizer.save_pretrained('${RM_DIR}')
print(f'Saved random_mlp to ${RM_DIR}')
"
fi

# ============================================================
# STAGE 3: Distill all 6 configs (8 GPUs, serial)
# ============================================================
log ""
log "STAGE 3: Distill 6 configs (8 GPUs, 200 steps each)"
log "============================================================"

TOTAL=${#ALL_CONFIGS[@]}
DONE=0

distill_one() {
    local CONFIG_NAME="$1"
    local IDX="$2"
    local STUDENT="${BASE_DIR}/merged_${CONFIG_NAME}"
    local OUTPUT="${DISTILL_DIR}/merged_${CONFIG_NAME}"

    if [ ! -f "${STUDENT}/config.json" ]; then
        log "  [${IDX}/${TOTAL}] SKIP ${CONFIG_NAME} — no merged checkpoint"
        return
    fi

    # Check if already done (checkpoint-200 or final)
    if [ -d "${OUTPUT}/checkpoint-200" ] || [ -d "${OUTPUT}/final" ]; then
        log "  [${IDX}/${TOTAL}] SKIP ${CONFIG_NAME} — already distilled"
        return
    fi

    log "  [${IDX}/${TOTAL}] Distilling: ${CONFIG_NAME}"
    mkdir -p "${OUTPUT}"

    # 8 GPUs, GBS = 8 * 4 * 12 = 384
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

    if [ -d "${OUTPUT}/checkpoint-200" ] || [ -d "${OUTPUT}/final" ]; then
        log "  [${IDX}/${TOTAL}] DONE ${CONFIG_NAME}"
    else
        log "  [${IDX}/${TOTAL}] FAILED ${CONFIG_NAME} — check ${OUTPUT}/training_*.log"
    fi

    sleep 5
}

for CONFIG_NAME in "${ALL_CONFIGS[@]}"; do
    DONE=$((DONE + 1))
    distill_one "${CONFIG_NAME}" "${DONE}"
done

# ============================================================
# STAGE 4: Evaluate all distilled configs (parallel across GPUs)
# ============================================================
log ""
log "STAGE 4: Evaluate distilled configs"
log "============================================================"

CUDA_VISIBLE_DEVICES=${GPUS} uv run python scripts/evaluate_all_parallel.py \
    --checkpoint-dir "${DISTILL_DIR}" \
    --gpus "0,1,2,3,4,5,6,7"

# ============================================================
# STAGE 5: Summary — Base vs Instruct comparison
# ============================================================
log ""
log "============================================================"
log "BASE vs INSTRUCT COMPARISON"
log "============================================================"

uv run python3 -c "
import json
from pathlib import Path

base_dir = Path('${BASE_DIR}')
distill_dir = Path('${DISTILL_DIR}')

# Collect base model benchmark results
print('=== Base Model (post-distillation) ===')
base_results = {}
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
        base_results[d.name] = avg

if base_results:
    print(f'{\"Config\":<35} {\"Avg\":>8}')
    print('-' * 45)
    for name, avg in sorted(base_results.items(), key=lambda x: x[1], reverse=True):
        print(f'{name:<35} {avg:>7.2f}%')

# Compare with instruct results if available
print()
print('=== Instruct Model (for comparison) ===')
instruct_dir = Path('./checkpoints/distilled/grid_v1')
inst_results = {}
for d in sorted(instruct_dir.iterdir()) if instruct_dir.exists() else []:
    if not d.is_dir(): continue
    bench = d / 'eval_results' / 'benchmark_results.json'
    if not bench.exists():
        bench = d / 'checkpoint-200' / 'eval_results' / 'benchmark_results.json'
    if not bench.exists(): continue
    with open(bench) as f: data = json.load(f)
    accs = [m.get('acc_norm,none') or m.get('acc,none', 0)
            for t, m in data.get('results', {}).items()
            if m.get('acc_norm,none') or m.get('acc,none')]
    if accs:
        avg = sum(accs) / len(accs) * 100
        inst_results[d.name] = avg

if inst_results:
    print(f'{\"Config\":<35} {\"Avg\":>8}')
    print('-' * 45)
    for name, avg in sorted(inst_results.items(), key=lambda x: x[1], reverse=True)[:10]:
        print(f'{name:<35} {avg:>7.2f}%')

# Side-by-side scoring comparison
print()
print('=== Scoring Method Comparison (Base vs Instruct) ===')
scoring_map = {
    'awp': 'AWP', 'do_awp': 'DO-AWP', 'cp': 'CP', 'sf': 'SF',
    'random_init': 'Random Init', 'random_mlp': 'Random MLP',
}
print(f'{\"Scoring\":<15} {\"Base\":>10} {\"Instruct\":>10} {\"Delta\":>10}')
print('-' * 50)
for prefix, label in scoring_map.items():
    base_match = [v for k, v in base_results.items() if prefix in k.lower()]
    inst_match = [v for k, v in inst_results.items() if prefix in k.lower()]
    b = base_match[0] if base_match else None
    i = inst_match[0] if inst_match else None
    b_str = f'{b:.2f}%' if b else 'N/A'
    i_str = f'{i:.2f}%' if i else 'N/A'
    d_str = f'{b-i:+.2f}pp' if b and i else 'N/A'
    print(f'{label:<15} {b_str:>10} {i_str:>10} {d_str:>10}')
" 2>/dev/null

log ""
log "DONE"
