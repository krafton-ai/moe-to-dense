#!/bin/bash
# ============================================================
# Base Model K=8 (Pure Pruning) — Distillation Pipeline
# ============================================================
# Distills K=8 configs for 4 scoring methods using base teacher,
# to validate "pure pruning > merging after distillation" on base model.
#
# Prereq: Base PPL sweep + K=16 pipeline already done:
#   - checkpoints/base_vs_instruct/importance_scores_base.json
#   - checkpoints/base_vs_instruct/gram_matrices_base.pt
#   - checkpoints/base_vs_instruct/full_grid_ppl.json
#   - checkpoints/base_vs_instruct/distilled/ (K=16 results + random baselines)
#
# Configs (K=8, uniform scaling, round_robin grouping):
#   AWP:    reap_rr_u_k8        (base PPL=9,049)
#   DO-AWP: gld_reap_rr_u_k8    (base PPL=10,220)
#   CP:     cp_rr_u_k8           (base PPL=9,223)
#   SF:     sf_rr_u_k8           (base PPL=29,059)
#
# Estimated time: ~11h (4 × ~2.8h on 8 GPUs)
#
# Usage:
#   cd <repo-root>
#   nohup bash scripts/run_base_k8_pipeline.sh \
#       >> checkpoints/base_vs_instruct/k8_pipeline.log 2>&1 &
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

# K=8 configs: all use round_robin + uniform (grouping irrelevant at K=G)
K8_CONFIGS=("awp_rr_u_k8" "do_awp_rr_u_k8" "cp_rr_u_k8" "sf_rr_u_k8")

timestamp() { date '+%Y-%m-%d %H:%M:%S'; }
log() { echo "[$(timestamp)] $*"; }

mkdir -p "${DISTILL_DIR}"

log "============================================================"
log "Base Model K=8 (Pure Pruning) Pipeline"
log "Teacher: ${TEACHER}"
log "GPUs: ${GPUS}"
log "Configs: ${K8_CONFIGS[*]}"
log "============================================================"

# ============================================================
# STAGE 1: Create K=8 merged checkpoints from cached scores
# ============================================================
log ""
log "STAGE 1: Create K=8 merged checkpoints"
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
    ('reap',             'round_robin', 'uniform', 8, 'awp_rr_u_k8'),
    ('gld_reap',         'round_robin', 'uniform', 8, 'do_awp_rr_u_k8'),
    ('conditional_prob', 'round_robin', 'uniform', 8, 'cp_rr_u_k8'),
    ('selection_freq',   'round_robin', 'uniform', 8, 'sf_rr_u_k8'),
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
    print('All K=8 merged checkpoints already exist.')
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

    dense_model = merger.merge_experts(
        model, scores, output_dir=str(out_dir),
        tie_embeddings=False,
    )
    tokenizer.save_pretrained(str(out_dir))
    print(f'  Saved to {out_dir}')

    del dense_model
    gc.collect(); torch.cuda.empty_cache()

print('\nAll K=8 merged checkpoints created.')
"

if [ $? -ne 0 ]; then
    log "ERROR: Merge stage failed"
    exit 1
fi

# ============================================================
# STAGE 2: Distill K=8 configs (8 GPUs, serial)
# ============================================================
log ""
log "STAGE 2: Distill ${#K8_CONFIGS[@]} K=8 configs (8 GPUs, 200 steps each)"
log "============================================================"

TOTAL=${#K8_CONFIGS[@]}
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

    # Check if already done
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

for CONFIG_NAME in "${K8_CONFIGS[@]}"; do
    DONE=$((DONE + 1))
    distill_one "${CONFIG_NAME}" "${DONE}"
done

# ============================================================
# STAGE 3: Evaluate K=8 distilled configs (parallel across GPUs)
# ============================================================
log ""
log "STAGE 3: Evaluate K=8 distilled configs"
log "============================================================"

# Build list of K=8 checkpoint dirs for evaluation
K8_DIRS=""
for CONFIG_NAME in "${K8_CONFIGS[@]}"; do
    K8_DIR="${DISTILL_DIR}/merged_${CONFIG_NAME}"
    if [ -d "${K8_DIR}/checkpoint-200" ] || [ -d "${K8_DIR}/final" ]; then
        K8_DIRS="${K8_DIRS} ${K8_DIR}"
    fi
done

if [ -n "${K8_DIRS}" ]; then
    CUDA_VISIBLE_DEVICES=${GPUS} uv run python scripts/evaluate_all_parallel.py \
        --checkpoint-dir "${DISTILL_DIR}" \
        --filter "k8" \
        --gpus "0,1,2,3,4,5,6,7"
fi

# ============================================================
# STAGE 4: K=8 vs K=16 comparison
# ============================================================
log ""
log "============================================================"
log "K=8 (PURE PRUNING) vs K=16 (MERGING) — BASE TEACHER"
log "============================================================"

uv run python3 -c "
import json
from pathlib import Path

distill_dir = Path('${DISTILL_DIR}')

# Map config names to scoring + K
config_info = {
    'merged_awp_rr_u_k8':         ('AWP',    8),
    'merged_do_awp_rr_u_k8':      ('DO-AWP', 8),
    'merged_cp_rr_u_k8':          ('CP',     8),
    'merged_sf_rr_u_k8':          ('SF',     8),
    'merged_awp_oc_u_k16':        ('AWP',    16),
    'merged_do_awp_ab_prop_k16':  ('DO-AWP', 16),
    'merged_cp_oc_prop_k16':      ('CP',     16),
    'merged_sf_rc_u_k16':         ('SF',     16),
    'merged_random_init':         ('Random Init', 0),
    'merged_random_mlp':          ('Random MLP',  0),
}

results = {}
for d in sorted(distill_dir.iterdir()):
    if not d.is_dir():
        continue
    bench = d / 'eval_results' / 'benchmark_results.json'
    if not bench.exists():
        bench = d / 'checkpoint-200' / 'eval_results' / 'benchmark_results.json'
    if not bench.exists():
        continue
    with open(bench) as f:
        data = json.load(f)
    r = data.get('results', {})
    accs = []
    for t in ['winogrande', 'hellaswag', 'arc_challenge', 'arc_easy', 'mmlu']:
        if t in r:
            v = r[t].get('acc_norm,none', r[t].get('acc,none', 0))
            accs.append(v * 100)
    if accs:
        results[d.name] = sum(accs) / len(accs)

# Print K=8 vs K=16 comparison
print(f'{\"Scoring\":<12} {\"K=8\":>8} {\"K=16\":>8} {\"Delta\":>8}  Winner')
print('-' * 52)
for scoring in ['DO-AWP', 'AWP', 'CP', 'SF']:
    k8_key = [k for k, (s, kv) in config_info.items() if s == scoring and kv == 8]
    k16_key = [k for k, (s, kv) in config_info.items() if s == scoring and kv == 16]
    k8_val = results.get(k8_key[0]) if k8_key else None
    k16_val = results.get(k16_key[0]) if k16_key else None
    k8_str = f'{k8_val:.2f}%' if k8_val else 'N/A'
    k16_str = f'{k16_val:.2f}%' if k16_val else 'N/A'
    if k8_val and k16_val:
        delta = k8_val - k16_val
        d_str = f'{delta:+.2f}pp'
        winner = 'K=8' if delta > 0 else 'K=16'
    else:
        d_str = 'N/A'
        winner = ''
    print(f'{scoring:<12} {k8_str:>8} {k16_str:>8} {d_str:>8}  {winner}')

print()
# Baselines
for name in ['merged_random_init', 'merged_random_mlp']:
    if name in results:
        print(f'{config_info[name][0]:<12} {results[name]:>7.2f}%')

print()
print('Key question: Does K=8 beat K=16 on base teacher (like instruct)?')
k8_wins = sum(1 for s in ['DO-AWP', 'AWP', 'CP', 'SF']
              for k8k in [k for k, (sc, kv) in config_info.items() if sc == s and kv == 8]
              for k16k in [k for k, (sc, kv) in config_info.items() if sc == s and kv == 16]
              if results.get(k8k, 0) > results.get(k16k, 0))
print(f'K=8 wins: {k8_wins}/4 scoring methods')
" 2>/dev/null

log ""
log "DONE — K=8 base pipeline complete"
