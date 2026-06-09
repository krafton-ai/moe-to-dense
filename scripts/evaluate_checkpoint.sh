#!/bin/bash
# Evaluate a distilled checkpoint on perplexity and benchmarks
# Uses vLLM with data parallelism (different tasks on different GPUs)

set -e

# ============================================================
# Configuration
# ============================================================
CHECKPOINT_PATH="${1:-./checkpoints/distilled/mini_run/final}"
OUTPUT_DIR="${2:-${CHECKPOINT_PATH}/eval_results}"

# Use CUDA_VISIBLE_DEVICES if set, otherwise use arg or default
if [ -n "${CUDA_VISIBLE_DEVICES}" ]; then
    GPUS="${CUDA_VISIBLE_DEVICES}"
    echo "Using SLURM-allocated GPUs: ${GPUS}"
else
    GPUS="${3:-0,1,2,3}"
    echo "Using default GPUs: ${GPUS}"
fi

# Get first GPU for single-GPU perplexity
FIRST_GPU=$(echo $GPUS | cut -d',' -f1)
NUM_GPUS=$(echo $GPUS | tr ',' '\n' | wc -l)

# Evaluation settings
EVAL_PERPLEXITY=true
EVAL_BENCHMARKS=true

# Benchmark tasks (following Minitron methodology)
TASKS="winogrande,hellaswag,arc_challenge,arc_easy,mmlu"
LIMIT=""  # Empty = full evaluation, or set to number like 100 for quick test

echo "============================================================"
echo "Checkpoint Evaluation"
echo "============================================================"
echo "Checkpoint: ${CHECKPOINT_PATH}"
echo "Output: ${OUTPUT_DIR}"
echo "GPUs: ${GPUS} (${NUM_GPUS} GPUs)"
echo "Perplexity GPU: ${FIRST_GPU} (single GPU)"
echo "Benchmark GPUs: ${GPUS} (vLLM data parallel - different tasks per GPU)"
echo "Perplexity: ${EVAL_PERPLEXITY}"
echo "Benchmarks: ${EVAL_BENCHMARKS}"
echo "============================================================"

mkdir -p "${OUTPUT_DIR}"

# ============================================================
# Perplexity Evaluation (WikiText-2)
# Single GPU to avoid device mismatch issues
# ============================================================
if [ "$EVAL_PERPLEXITY" = true ]; then
    echo ""
    echo "Running perplexity evaluation on WikiText-2 (single GPU)..."
    echo "------------------------------------------------------------"

    CUDA_VISIBLE_DEVICES=${FIRST_GPU} uv run python -c "
import sys
sys.path.insert(0, '.')
from modules.evaluation import EvaluationSuite
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

model_path = '${CHECKPOINT_PATH}'

print('Loading model on single GPU...')
model = AutoModelForCausalLM.from_pretrained(
    model_path,
    torch_dtype=torch.bfloat16,
    device_map='cuda:0',  # Force single GPU
    trust_remote_code=True,
)
tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)

suite = EvaluationSuite(model=model, tokenizer=tokenizer, device='cuda:0')

print('Evaluating perplexity on WikiText-2...')
ppl_result = suite.evaluate_perplexity(
    dataset_name='wikitext',
    dataset_config='wikitext-2-raw-v1',
    split='test',
)

print(f'\nPerplexity: {ppl_result.value:.2f}')

# Save results
import json
from pathlib import Path
output_file = Path('${OUTPUT_DIR}/perplexity_wikitext2.json')
output_file.parent.mkdir(parents=True, exist_ok=True)
with open(output_file, 'w') as f:
    json.dump({
        'perplexity': ppl_result.value,
        'dataset': ppl_result.dataset,
        'num_samples': ppl_result.num_samples,
    }, f, indent=2)
print(f'Results saved to: {output_file}')
"
fi

# ============================================================
# Benchmark Evaluation (vLLM with data parallelism)
# Run different tasks on different GPUs in parallel for 4x speedup
# ============================================================
if [ "$EVAL_BENCHMARKS" = true ]; then
    echo ""
    echo "Running benchmark evaluation with vLLM (data parallel)..."
    echo "------------------------------------------------------------"
    echo "Tasks: ${TASKS}"
    echo "Using Minitron few-shot defaults"
    echo "Data parallel: Each GPU runs different tasks simultaneously"
    echo ""

    # Clean up any stray vLLM processes from previous runs
    echo "Cleaning up any stray vLLM processes..."
    pkill -f "evaluate_benchmark_vllm.py" 2>/dev/null || true
    sleep 2

    # Set vLLM to use spawn instead of fork (avoids CUDA fork issues)
    export VLLM_WORKER_MULTIPROC_METHOD=spawn

    # Check if vLLM and lm-eval are installed
    if ! uv run python -c "import vllm" 2>/dev/null; then
        echo "Installing vLLM..."
        uv pip install vllm
    fi
    if ! uv run python -c "import lm_eval" 2>/dev/null; then
        echo "Installing lm-evaluation-harness..."
        uv pip install lm-eval
    fi

    # Split tasks across GPUs for data parallelism
    GPU_ARRAY=(${GPUS//,/ })
    TASK_ARRAY=(${TASKS//,/ })

    # Create temp directory for per-GPU results
    TEMP_DIR="${OUTPUT_DIR}/temp_results"
    mkdir -p "${TEMP_DIR}"

    echo "Running ${#TASK_ARRAY[@]} tasks across ${#GPU_ARRAY[@]} GPUs with dynamic scheduling..."
    echo ""

    # Initialize GPU tracking
    declare -A GPU_PID        # GPU -> PID mapping
    declare -A GPU_TASK       # GPU -> task name mapping
    declare -A PID_GPU        # PID -> GPU mapping (for reverse lookup)
    declare -A PID_TASK       # PID -> task name mapping

    NEXT_TASK_IDX=0
    COMPLETED_TASKS=0
    TOTAL_TASKS=${#TASK_ARRAY[@]}

    # Helper function to launch a task on a GPU
    launch_task() {
        local gpu=$1
        local task_idx=$2
        local task="${TASK_ARRAY[$task_idx]}"

        echo "[$(date '+%H:%M:%S')] Starting task: ${task} on GPU ${gpu}"

        CUDA_VISIBLE_DEVICES=${gpu} uv run python "$(dirname "${BASH_SOURCE[0]}")/evaluate_benchmark_vllm.py" \
            --model "${CHECKPOINT_PATH}" \
            --tasks "${task}" \
            --gpus "0" \
            --output "${TEMP_DIR}/task${task_idx}_gpu${gpu}" \
            --use-minitron-fewshot \
            ${LIMIT:+--limit $LIMIT} \
            > "${TEMP_DIR}/task${task_idx}_gpu${gpu}_${task}.log" 2>&1 &

        local pid=$!
        GPU_PID[$gpu]=$pid
        GPU_TASK[$gpu]=$task
        PID_GPU[$pid]=$gpu
        PID_TASK[$pid]=$task
    }

    # Launch initial tasks (one per GPU)
    for gpu in "${GPU_ARRAY[@]}"; do
        if [ $NEXT_TASK_IDX -lt $TOTAL_TASKS ]; then
            launch_task $gpu $NEXT_TASK_IDX
            NEXT_TASK_IDX=$((NEXT_TASK_IDX + 1))
        fi
    done

    # Monitor and schedule remaining tasks
    while [ $COMPLETED_TASKS -lt $TOTAL_TASKS ]; do
        # Check each running PID
        for pid in "${!PID_GPU[@]}"; do
            if ! kill -0 $pid 2>/dev/null; then
                # Process completed
                gpu=${PID_GPU[$pid]}
                task=${PID_TASK[$pid]}

                echo "[$(date '+%H:%M:%S')] Completed: ${task} on GPU ${gpu}"

                # Clean up mappings
                unset GPU_PID[$gpu]
                unset GPU_TASK[$gpu]
                unset PID_GPU[$pid]
                unset PID_TASK[$pid]

                COMPLETED_TASKS=$((COMPLETED_TASKS + 1))

                # Launch next task on this GPU if available
                if [ $NEXT_TASK_IDX -lt $TOTAL_TASKS ]; then
                    launch_task $gpu $NEXT_TASK_IDX
                    NEXT_TASK_IDX=$((NEXT_TASK_IDX + 1))
                fi
            fi
        done

        # Sleep briefly before next check
        sleep 2
    done

    echo ""
    echo "All ${TOTAL_TASKS} tasks completed."

    # Merge results
    echo "Merging results..."
    uv run python -c "
import json
import glob
from pathlib import Path

temp_dir = Path('${TEMP_DIR}')
all_results = {}

for result_file in temp_dir.glob('*/benchmark_results_vllm.json'):
    with open(result_file) as f:
        data = json.load(f)
        all_results.update(data.get('results', {}))

# Save merged results
output = {
    'model': '${CHECKPOINT_PATH}',
    'results': all_results,
}
with open('${OUTPUT_DIR}/benchmark_results.json', 'w') as f:
    json.dump(output, f, indent=2)

print(f'Merged {len(all_results)} task results')
"

    # Cleanup temp files
    rm -rf "${TEMP_DIR}"

    echo ""
    echo "Benchmark results saved to: ${OUTPUT_DIR}/benchmark_results.json"
fi

# ============================================================
# Summary
# ============================================================
echo ""
echo "============================================================"
echo "Evaluation Complete!"
echo "============================================================"
echo "Results saved in: ${OUTPUT_DIR}"
echo ""

if [ "$EVAL_PERPLEXITY" = true ]; then
    echo "Perplexity:"
    python3 -c "
import json
try:
    with open('${OUTPUT_DIR}/perplexity_wikitext2.json') as f:
        data = json.load(f)
        ppl = data['perplexity']
        print(f'  WikiText-2: {ppl:.2f}')
except FileNotFoundError:
    print('  Results file not found')
except Exception as e:
    print(f'  Error reading results: {e}')
" 2>/dev/null
fi

if [ "$EVAL_BENCHMARKS" = true ]; then
    echo ""
    echo "Benchmark Accuracy:"
    python3 -c "
import json
try:
    with open('${OUTPUT_DIR}/benchmark_results.json') as f:
        data = json.load(f)
        results = data.get('results', {})
        for task, metrics in results.items():
            acc = metrics.get('acc_norm,none') or metrics.get('acc,none', 0)
            print(f'  {task}: {acc*100:.2f}%')
except FileNotFoundError:
    print('  Results file not found')
except Exception as e:
    print(f'  Error reading results: {e}')
" 2>/dev/null
fi

echo "============================================================"
