#!/usr/bin/env python3
"""
High-throughput benchmark evaluation using vLLM backend.

This script uses lm-evaluation-harness with vLLM for maximum GPU utilization
and throughput during benchmark evaluation.

Usage:
    python evaluate_benchmark_vllm.py \
        --model ./checkpoints/distilled/mini_run/final \
        --tasks winogrande,hellaswag,arc_challenge \
        --gpus 4,5,6,7 \
        --output ./eval_results

Requirements:
    pip install lm-eval vllm

Note:
    To avoid CUDA fork issues, set VLLM_WORKER_MULTIPROC_METHOD=spawn
    before running this script.
"""

import argparse
import json
import os
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description="Benchmark evaluation with vLLM")
    parser.add_argument("--model", type=str, required=True, help="Path to model checkpoint")
    parser.add_argument(
        "--tasks",
        type=str,
        default="winogrande,hellaswag,arc_challenge,arc_easy,mmlu",
        help="Comma-separated list of tasks",
    )
    parser.add_argument("--gpus", type=str, default="0", help="Comma-separated GPU IDs")
    parser.add_argument("--output", type=str, default=None, help="Output directory")
    parser.add_argument("--limit", type=int, default=None, help="Limit samples per task")
    parser.add_argument("--use-minitron-fewshot", action="store_true", default=True,
                        help="Use Minitron few-shot defaults")

    args = parser.parse_args()

    # Set GPU visibility (only if not already set by parent process)
    if "CUDA_VISIBLE_DEVICES" not in os.environ:
        os.environ["CUDA_VISIBLE_DEVICES"] = args.gpus
    num_gpus = len(args.gpus.split(","))

    # Output directory
    if args.output is None:
        args.output = Path(args.model) / "eval_results"
    output_path = Path(args.output)
    output_path.mkdir(parents=True, exist_ok=True)

    print("=" * 80)
    print("Benchmark Evaluation with vLLM")
    print("=" * 80)
    print(f"Model: {args.model}")
    print(f"Tasks: {args.tasks}")
    print(f"CUDA_VISIBLE_DEVICES: {os.environ.get('CUDA_VISIBLE_DEVICES', 'not set')}")
    print(f"Requested GPUs: {args.gpus} ({num_gpus} GPUs)")
    print(f"Batch size: auto (vLLM optimized)")
    print(f"Output: {output_path}")
    print("=" * 80)

    # Minitron few-shot defaults
    minitron_fewshot = {
        "winogrande": 5,
        "hellaswag": 10,
        "arc_challenge": 25,
        "arc_easy": 25,
        "mmlu": 5,
        "truthfulqa_mc2": 0,
        "gsm8k": 5,
    }

    # Import lm_eval
    try:
        import lm_eval
        from lm_eval.models.vllm_causallms import VLLM
    except ImportError:
        print("\nERROR: lm-evaluation-harness with vLLM support is required.")
        print("Install with: pip install lm-eval vllm")
        return 1

    # Initialize vLLM model
    print("\nInitializing vLLM model...")
    model = VLLM(
        pretrained=args.model,
        tensor_parallel_size=num_gpus,
        gpu_memory_utilization=0.9,
        dtype="bfloat16",
        trust_remote_code=True,
        max_model_len=4096,
    )

    # Parse tasks
    tasks = [t.strip() for t in args.tasks.split(",")]

    # Run evaluation for each task with proper few-shot settings
    all_results = {}

    for task in tasks:
        # Determine few-shot count
        if args.use_minitron_fewshot:
            num_fewshot = minitron_fewshot.get(task, 0)
        else:
            num_fewshot = 0

        print(f"\nEvaluating {task} ({num_fewshot}-shot)...")

        results = lm_eval.simple_evaluate(
            model=model,
            tasks=[task],
            num_fewshot=num_fewshot,
            limit=args.limit,
        )

        # Extract results
        task_results = results["results"].get(task, {})
        all_results[task] = task_results

        # Print main metric
        if "acc_norm,none" in task_results:
            acc = task_results["acc_norm,none"]
            print(f"  Accuracy (normalized): {acc*100:.2f}%")
        elif "acc,none" in task_results:
            acc = task_results["acc,none"]
            print(f"  Accuracy: {acc*100:.2f}%")

    # Save results
    output_file = output_path / "benchmark_results_vllm.json"
    with open(output_file, "w") as f:
        json.dump(
            {
                "model": args.model,
                "tasks": tasks,
                "num_gpus": num_gpus,
                "results": all_results,
            },
            f,
            indent=2,
        )

    print("\n" + "=" * 80)
    print("Evaluation Complete!")
    print("=" * 80)
    print(f"Results saved to: {output_file}")
    print("\nSummary:")
    for task, results in all_results.items():
        acc = results.get("acc_norm,none") or results.get("acc,none", 0)
        print(f"  {task}: {acc*100:.2f}%")
    print("=" * 80)

    return 0


if __name__ == "__main__":
    exit(main())
