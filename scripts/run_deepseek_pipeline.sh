#!/bin/bash
# ============================================================
# DeepSeek-V2-Lite Cross-Model Validation Pipeline
# ============================================================
# Runs on GPUs 4-7:
#   Stage 1: Score + merge at K=6 and K=12
#   Stage 2: Build 2 random baselines
#   Stage 3: Distill 8 scored students and 2 baselines (serial, 4 GPUs)
#   Stage 4: Evaluate all
#
# Usage:
#   cd <repo-root>
#   nohup bash scripts/run_deepseek_pipeline.sh >> checkpoints/cross_model/deepseek_pipeline.log 2>&1 &
# ============================================================

set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${PROJECT_DIR}"

export NCCL_IB_TIMEOUT=19
export NCCL_P2P_NET_CHUNKSIZE=2097152

# CRITICAL: Restrict to GPUs 4-7 only
# For single-GPU stages (scoring, baselines), we use CUDA_VISIBLE_DEVICES=4
# For multi-GPU stages (distillation), deepspeed --include handles GPU selection
# For evaluation, we pass --gpus explicitly
# Unset any inherited CUDA_VISIBLE_DEVICES to avoid conflicts with deepspeed
unset CUDA_VISIBLE_DEVICES

TEACHER="deepseek-ai/DeepSeek-V2-Lite"
GPUS="4,5,6,7"
DS_CONFIG="./configs/ds_zero2_config.json"
BASE_DIR="./checkpoints/cross_model/deepseek_v2_lite"
DISTILL_DIR="${BASE_DIR}/distilled"

timestamp() { date '+%Y-%m-%d %H:%M:%S'; }
log() { echo "[$(timestamp)] $*"; }

mkdir -p "${DISTILL_DIR}"

log "============================================================"
log "DeepSeek-V2-Lite Cross-Model Validation"
log "GPUs: ${GPUS}"
log "============================================================"

# ============================================================
# STAGE 1: Score + Merge (1 GPU)
# ============================================================
log ""
log "STAGE 1: Score experts and build merged checkpoints"
log "============================================================"

if [ -f "${BASE_DIR}/validation_results_v3.json" ]; then
    log "Scoring already done — skipping"
else
    CUDA_VISIBLE_DEVICES=4 uv run python scripts/run_cross_model_validation.py \
        --model "${TEACHER}" \
        --output-dir "${BASE_DIR}" \
        --calibration-samples 512 \
        --eval-samples 128
fi

# ============================================================
# STAGE 2: Create baselines (random init, random MLP)
# ============================================================
log ""
log "STAGE 2: Create baseline checkpoints"
log "============================================================"

CUDA_VISIBLE_DEVICES=4 uv run python3 << 'PYEOF'
import torch, json, sys
from pathlib import Path
from copy import deepcopy
sys.path.insert(0, str(Path(".").resolve()))
from transformers import AutoModelForCausalLM, AutoTokenizer, AutoConfig

teacher_name = "deepseek-ai/DeepSeek-V2-Lite"
base_dir = Path("checkpoints/cross_model/deepseek_v2_lite")

config = AutoConfig.from_pretrained(teacher_name, trust_remote_code=True)
tokenizer = AutoTokenizer.from_pretrained(teacher_name, trust_remote_code=True)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

# Dense config
dense_config = deepcopy(config)
dense_config.intermediate_size = 8 * 1408  # 11264
dense_config.n_routed_experts = None

# Get model class from a loaded model
model = AutoModelForCausalLM.from_pretrained(
    teacher_name, torch_dtype=torch.bfloat16,
    device_map="cuda:0", trust_remote_code=True,
)
model_class = type(model)

# 1. Random init baseline
random_dir = base_dir / "merged_random_init"
if not (random_dir / "config.json").exists():
    print("Creating random init baseline...")
    random_model = model_class(dense_config).to(dtype=torch.bfloat16)
    random_model.save_pretrained(random_dir)
    tokenizer.save_pretrained(random_dir)
    total = sum(p.numel() for p in random_model.parameters())
    print(f"  Saved: {random_dir} ({total:,} params)")
    del random_model
else:
    print(f"Random init already exists: {random_dir}")

# 2. Random MLP + teacher attention
random_mlp_dir = base_dir / "merged_random_mlp"
if not (random_mlp_dir / "config.json").exists():
    print("Creating random MLP + teacher attention baseline...")
    random_mlp_model = model_class(dense_config).to(dtype=torch.bfloat16)

    # Copy attention weights from teacher (dense layers have same attention)
    src_state = model.state_dict()
    dst_state = random_mlp_model.state_dict()

    copied = 0
    for key in dst_state:
        if "self_attn" in key or "layernorm" in key or "embed" in key or "lm_head" in key or "norm.weight" == key.split(".")[-1]:
            if key in src_state and src_state[key].shape == dst_state[key].shape:
                dst_state[key] = src_state[key].clone()
                copied += 1

    random_mlp_model.load_state_dict(dst_state)
    random_mlp_model.save_pretrained(random_mlp_dir)
    tokenizer.save_pretrained(random_mlp_dir)
    total = sum(p.numel() for p in random_mlp_model.parameters())
    print(f"  Saved: {random_mlp_dir} ({total:,} params, {copied} attn weights copied)")
    del random_mlp_model
else:
    print(f"Random MLP already exists: {random_mlp_dir}")

del model
torch.cuda.empty_cache()
print("Done creating baselines.")
PYEOF

# Copy custom modeling files to all merged checkpoints
# (DeepSeek uses trust_remote_code, student needs modeling_deepseek.py)
log "Copying DeepSeek custom modeling files to all checkpoints..."
HF_MODULES_DIR="${HF_HOME:-$HOME/.cache/huggingface}/modules/transformers_modules"
DS_MODELING_DIR=$(find "${HF_MODULES_DIR}" -path "*/DeepSeek*V2*Lite/*/modeling_deepseek.py" -printf "%h\n" 2>/dev/null | head -1)
if [ -n "${DS_MODELING_DIR}" ]; then
    for mdir in ${BASE_DIR}/merged_*/; do
        if [ -f "${mdir}/config.json" ]; then
            cp "${DS_MODELING_DIR}/modeling_deepseek.py" "${mdir}/" 2>/dev/null
            cp "${DS_MODELING_DIR}/configuration_deepseek.py" "${mdir}/" 2>/dev/null
        fi
    done
    log "  Done — copied to $(ls -d ${BASE_DIR}/merged_*/ 2>/dev/null | wc -l) checkpoints"
else
    log "  WARNING: Could not find DeepSeek modeling files in cache"
fi

# ============================================================
# STAGE 3: Distill all configs (4 GPUs each, serial)
# ============================================================
log ""
log "STAGE 3: Distill all configs"
log "============================================================"

# Selected DeepSeek checkpoints for each score at K=6 and K=12 (Table 26).
CONFIGS=(
    "merged_random_init"
    "merged_random_mlp"
    "merged_sf_k6_ucp"
    "merged_sf_k12_rc_pcp"
    "merged_cp_k6_ucp"
    "merged_cp_k12_rr_ucp"
    "merged_awp_k6_ucp"
    "merged_awp_k12_rr_ucp"
    "merged_do_awp_k6_ucp"
    "merged_do_awp_k12_rc_ucp"
)

TOTAL=${#CONFIGS[@]}
DONE=0

for CONFIG_NAME in "${CONFIGS[@]}"; do
    DONE=$((DONE + 1))
    STUDENT="${BASE_DIR}/${CONFIG_NAME}"
    OUTPUT="${DISTILL_DIR}/${CONFIG_NAME}"

    if [ ! -f "${STUDENT}/config.json" ]; then
        log "[${DONE}/${TOTAL}] SKIP ${CONFIG_NAME} — no merged checkpoint"
        continue
    fi

    if [ -d "${OUTPUT}/checkpoint-200" ]; then
        log "[${DONE}/${TOTAL}] SKIP ${CONFIG_NAME} — already distilled"
        continue
    fi

    log "[${DONE}/${TOTAL}] Distilling: ${CONFIG_NAME}"
    mkdir -p "${OUTPUT}"

    uv run deepspeed --include "localhost:${GPUS}" --master_port=29501 \
        scripts/run_distillation.py \
        --teacher "${TEACHER}" \
        --student "${STUDENT}" \
        --output-dir "${OUTPUT}" \
        --deepspeed "${DS_CONFIG}" \
        --max-steps 200 \
        --warmup-steps 20 \
        --save-steps 50 \
        --logging-steps 1 \
        --learning-rate 1e-4 \
        --per-device-batch-size 4 \
        --gradient-accumulation-steps 24 \
        --max-length 4096 \
        --temperature 1.0 \
        > "${OUTPUT}/training_$(date +%Y%m%d_%H%M%S).log" 2>&1

    if [ -d "${OUTPUT}/checkpoint-200" ]; then
        log "[${DONE}/${TOTAL}] DONE ${CONFIG_NAME}"
    else
        log "[${DONE}/${TOTAL}] FAILED ${CONFIG_NAME}"
    fi

    # Cleanup vLLM
    for pid in $(ps aux | grep "VLLM::EngineCore" | grep -v grep | awk '{print $2}'); do
        kill "$pid" 2>/dev/null || true
    done
    sleep 10
done

# ============================================================
# STAGE 4: Evaluate all
# ============================================================
log ""
log "STAGE 4: Evaluate all distilled configs"
log "============================================================"

CUDA_VISIBLE_DEVICES=${GPUS} uv run python scripts/evaluate_all_parallel.py \
    --checkpoint-dir "${DISTILL_DIR}" \
    --gpus "0,1,2,3"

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

distill_dir = Path('${DISTILL_DIR}')
results = []
for d in sorted(distill_dir.iterdir()):
    if not d.is_dir(): continue
    bench = d / 'eval_results' / 'benchmark_results.json'
    if not bench.exists(): continue
    with open(bench) as f: data = json.load(f)
    accs = [m.get('acc_norm,none') or m.get('acc,none',0)
            for t, m in data.get('results',{}).items()
            if m.get('acc_norm,none') or m.get('acc,none')]
    if accs:
        avg = sum(accs)/len(accs)*100
        results.append((d.name, avg))

results.sort(key=lambda x: x[1], reverse=True)
print(f'DeepSeek-V2-Lite Cross-Model Results:')
print(f'{\"Config\":<30} {\"Avg\":>8}')
print('-' * 40)
for name, avg in results:
    print(f'{name:<30} {avg:>7.2f}%')
" 2>/dev/null

log "DONE"
