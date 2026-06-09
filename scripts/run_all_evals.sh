#!/usr/bin/env bash
# ============================================================
# Parallel Benchmark Evaluation — All 8 GPUs
# ============================================================
# Evaluates all checkpoints that need benchmarks.
# - Qwen3 models: vLLM backend (fast, 1 GPU each)
# - DeepSeek/GPT-OSS models: HF backend (slower, 1 GPU each)
# Runs up to 8 evals in parallel (one per GPU).
#
# Usage:
#   cd <repo-root>
#   nohup bash scripts/run_all_evals.sh \
#       >> checkpoints/eval_all.log 2>&1 &
# ============================================================
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${PROJECT_DIR}"

timestamp() { date "+%Y-%m-%d %H:%M:%S"; }
log() { echo "[$(timestamp)] $*"; }

TASKS="winogrande,hellaswag,arc_challenge,arc_easy,mmlu"

# Minitron few-shot defaults
declare -A FEWSHOT=(
    [winogrande]=5
    [hellaswag]=10
    [arc_challenge]=25
    [arc_easy]=25
    [mmlu]=5
)

# Build the task string with num_fewshot for lm_eval CLI
build_task_args() {
    local result=""
    for task in winogrande hellaswag arc_challenge arc_easy mmlu; do
        if [ -n "$result" ]; then result="${result},"; fi
        result="${result}${task}"
    done
    echo "$result"
}

# Evaluate a single checkpoint on a single GPU using HF backend
eval_hf() {
    local gpu_id="$1"
    local model_path="$2"
    local output_dir="$3"
    local name="$4"

    if [ -f "${output_dir}/benchmark_results_vllm.json" ]; then
        log "  [GPU ${gpu_id}] SKIP ${name} (already done)"
        return 0
    fi

    mkdir -p "${output_dir}"
    log "  [GPU ${gpu_id}] START ${name} (HF backend)"

    CUDA_VISIBLE_DEVICES=${gpu_id} uv run python -c "
import json, os, torch
from pathlib import Path
import lm_eval

os.environ['TOKENIZERS_PARALLELISM'] = 'false'

model_args = 'pretrained=${model_path},dtype=bfloat16,trust_remote_code=True'
tasks = ['winogrande', 'hellaswag', 'arc_challenge', 'arc_easy', 'mmlu']
fewshots = {'winogrande': 5, 'hellaswag': 10, 'arc_challenge': 25, 'arc_easy': 25, 'mmlu': 5}

all_results = {}
for task in tasks:
    print(f'Evaluating {task} ({fewshots[task]}-shot)...')
    results = lm_eval.simple_evaluate(
        model='hf',
        model_args=model_args,
        tasks=[task],
        num_fewshot=fewshots[task],
        device='cuda:0',
    )
    task_results = results['results'].get(task, {})
    all_results[task] = task_results
    acc = task_results.get('acc_norm,none') or task_results.get('acc,none', 0)
    print(f'  {task}: {acc*100:.2f}%')

# Save
output_file = Path('${output_dir}/benchmark_results_vllm.json')
with open(output_file, 'w') as f:
    json.dump({'model': '${model_path}', 'results': all_results}, f, indent=2)
print(f'Saved to {output_file}')
" > "${output_dir}/eval.log" 2>&1

    if [ -f "${output_dir}/benchmark_results_vllm.json" ]; then
        local avg=$(python3 -c "
import json
d=json.load(open('${output_dir}/benchmark_results_vllm.json'))
r=d.get('results',d)
a=[v.get('acc_norm,none',v.get('acc,none',0)) for v in r.values() if isinstance(v,dict) and (v.get('acc_norm,none') or v.get('acc,none'))]
print(f'{sum(a)/len(a)*100:.2f}%') if a else print('N/A')
" 2>/dev/null)
        log "  [GPU ${gpu_id}] DONE ${name}: ${avg}"
    else
        log "  [GPU ${gpu_id}] FAILED ${name}"
    fi
}

# Evaluate using vLLM backend (faster, for Qwen3)
eval_vllm() {
    local gpu_id="$1"
    local model_path="$2"
    local output_dir="$3"
    local name="$4"

    if [ -f "${output_dir}/benchmark_results_vllm.json" ]; then
        log "  [GPU ${gpu_id}] SKIP ${name} (already done)"
        return 0
    fi

    mkdir -p "${output_dir}"
    log "  [GPU ${gpu_id}] START ${name} (vLLM backend)"

    CUDA_VISIBLE_DEVICES=${gpu_id} VLLM_WORKER_MULTIPROC_METHOD=spawn \
        uv run python scripts/evaluate_benchmark_vllm.py \
        --model "${model_path}" \
        --tasks "${TASKS}" \
        --gpus 0 \
        --output "${output_dir}" \
        > "${output_dir}/eval.log" 2>&1

    if [ -f "${output_dir}/benchmark_results_vllm.json" ]; then
        local avg=$(python3 -c "
import json
d=json.load(open('${output_dir}/benchmark_results_vllm.json'))
r=d.get('results',d)
a=[v.get('acc_norm,none',v.get('acc,none',0)) for v in r.values() if isinstance(v,dict) and (v.get('acc_norm,none') or v.get('acc,none'))]
print(f'{sum(a)/len(a)*100:.2f}%') if a else print('N/A')
" 2>/dev/null)
        log "  [GPU ${gpu_id}] DONE ${name}: ${avg}"
    else
        log "  [GPU ${gpu_id}] FAILED ${name}"
    fi
}

log "============================================================"
log "Parallel Benchmark Evaluation"
log "============================================================"

# Collect all jobs: (model_path, output_dir, name, backend)
declare -a JOBS=()

# Qwen3 distill search (vLLM)
for d in reverse_kl intermediate_loss; do
    dir="checkpoints/distill_search/${d}"
    if [ -d "${dir}/final" ] && [ ! -f "${dir}/eval_results/benchmark_results_vllm.json" ]; then
        JOBS+=("${dir}/final|${dir}/eval_results|${d}|vllm")
    fi
done

# DeepSeek K=6 (HF backend - vLLM can't load dense DeepSeek)
for d in checkpoints/cross_model/deepseek_v2_lite/distilled/merged_*k6*; do
    name=$(basename $d)
    if [ -d "$d/final" ] && [ ! -f "$d/eval_results/benchmark_results_vllm.json" ]; then
        # Copy modeling files to final/ if missing (needed for trust_remote_code)
        merged_name=$(echo "$name" | sed 's/^merged_//')
        merged_dir="checkpoints/cross_model/deepseek_v2_lite/merged_${merged_name}"
        for f in modeling_deepseek.py configuration_deepseek.py; do
            if [ -f "${merged_dir}/${f}" ] && [ ! -f "$d/final/${f}" ]; then
                cp "${merged_dir}/${f}" "$d/final/"
            fi
        done
        JOBS+=("$d/final|$d/eval_results|${name}|hf")
    fi
done

# GPT-OSS (HF backend - vLLM has sliding window issues)
for d in checkpoints/cross_model/gpt_oss/distilled/merged_*; do
    name=$(basename $d)
    if [ -d "$d/final" ] && [ ! -f "$d/eval_results/benchmark_results_vllm.json" ]; then
        JOBS+=("$d/final|$d/eval_results|${name}|hf")
    fi
done

log "Total jobs: ${#JOBS[@]}"
for j in "${JOBS[@]}"; do
    IFS='|' read -r model output name backend <<< "$j"
    log "  ${name} (${backend})"
done

# Run jobs in batches of 8 (one per GPU)
GPU_IDS=(0 1 2 3 4 5 6 7)
NUM_GPUS=${#GPU_IDS[@]}

batch_start=0
while [ $batch_start -lt ${#JOBS[@]} ]; do
    log ""
    log "--- Batch starting at job $batch_start ---"

    PIDS=()
    for i in $(seq 0 $((NUM_GPUS - 1))); do
        job_idx=$((batch_start + i))
        if [ $job_idx -ge ${#JOBS[@]} ]; then break; fi

        IFS='|' read -r model output name backend <<< "${JOBS[$job_idx]}"
        gpu=${GPU_IDS[$i]}

        if [ "$backend" = "vllm" ]; then
            eval_vllm "$gpu" "$model" "$output" "$name" &
        else
            eval_hf "$gpu" "$model" "$output" "$name" &
        fi
        PIDS+=($!)
    done

    # Wait for all in this batch
    for pid in "${PIDS[@]}"; do
        wait $pid
    done

    batch_start=$((batch_start + NUM_GPUS))
done

# ============================================================
# Summary
# ============================================================
log ""
log "============================================================"
log "EVALUATION SUMMARY"
log "============================================================"

log ""
log "Qwen3 distill search:"
for d in reverse_kl intermediate_loss; do
    dir="checkpoints/distill_search/${d}/eval_results"
    if [ -f "${dir}/benchmark_results_vllm.json" ]; then
        avg=$(python3 -c "
import json; d=json.load(open('${dir}/benchmark_results_vllm.json')); r=d.get('results',d)
a=[v.get('acc_norm,none',v.get('acc,none',0)) for v in r.values() if isinstance(v,dict) and (v.get('acc_norm,none') or v.get('acc,none'))]
print(f'{sum(a)/len(a)*100:.2f}%')
" 2>/dev/null)
        log "  ${d}: ${avg}"
    else
        log "  ${d}: NO RESULTS"
    fi
done

log ""
log "DeepSeek K=6:"
for d in checkpoints/cross_model/deepseek_v2_lite/distilled/merged_*k6*/eval_results; do
    name=$(basename $(dirname $d))
    if [ -f "$d/benchmark_results_vllm.json" ]; then
        avg=$(python3 -c "
import json; d=json.load(open('$d/benchmark_results_vllm.json')); r=d.get('results',d)
a=[v.get('acc_norm,none',v.get('acc,none',0)) for v in r.values() if isinstance(v,dict) and (v.get('acc_norm,none') or v.get('acc,none'))]
print(f'{sum(a)/len(a)*100:.2f}%')
" 2>/dev/null)
        log "  ${name}: ${avg}"
    fi
done

log ""
log "GPT-OSS:"
for d in checkpoints/cross_model/gpt_oss/distilled/merged_*/eval_results; do
    name=$(basename $(dirname $d))
    if [ -f "$d/benchmark_results_vllm.json" ]; then
        avg=$(python3 -c "
import json; d=json.load(open('$d/benchmark_results_vllm.json')); r=d.get('results',d)
a=[v.get('acc_norm,none',v.get('acc,none',0)) for v in r.values() if isinstance(v,dict) and (v.get('acc_norm,none') or v.get('acc,none'))]
print(f'{sum(a)/len(a)*100:.2f}%')
" 2>/dev/null)
        log "  ${name}: ${avg}"
    fi
done

log ""
log "DONE"
