#!/usr/bin/env python3
"""
Parallel evaluation of multiple checkpoints across GPUs.

Distributes checkpoints across available GPUs for maximum throughput.
Each GPU independently evaluates its assigned checkpoints sequentially:
  1. PPL via HF model (single GPU) → save perplexity_wikitext2.json
  2. All 5 benchmarks via vLLM (single model load) → save benchmark_results.json

With 24 checkpoints on 4 GPUs: 6 per GPU, ~4h total vs ~24h sequential.

Usage:
    # Evaluate all checkpoints in a directory
    python evaluate_all_parallel.py \\
        --checkpoint-dir ./checkpoints/distilled/grid_v1 \\
        --gpus 0,1,2,3

    # Evaluate specific configs only
    python evaluate_all_parallel.py \\
        --checkpoint-dir ./checkpoints/distilled/grid_v1 \\
        --gpus 0,1,2,3 \\
        --configs fp_rr_u_k16 rp_cl_pg_k16

    # Worker mode (called internally)
    python evaluate_all_parallel.py \\
        --worker --gpu-id 0 --assignments-file /tmp/gpu0_assignments.json
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SCRIPT_DIR.parent

TASKS = "winogrande,hellaswag,arc_challenge,arc_easy,mmlu"


# ============================================================
# Checkpoint Discovery
# ============================================================

def find_checkpoints(
    checkpoint_dir: Path,
    config_filter: set[str] | None = None,
) -> list[tuple[str, str, str]]:
    """Find all checkpoints needing evaluation.

    Returns:
        List of (config_name, checkpoint_path, eval_output_dir).
    """
    checkpoints = []

    for config_dir in sorted(checkpoint_dir.iterdir()):
        if not config_dir.is_dir():
            continue
        name = config_dir.name

        if config_filter and name not in config_filter:
            continue

        # Find checkpoint (prefer checkpoint-200, fallback to final)
        ckpt_path = None
        if (config_dir / "checkpoint-200").exists():
            ckpt_path = config_dir / "checkpoint-200"
        elif (config_dir / "final").exists():
            ckpt_path = config_dir / "final"
        else:
            continue

        # Resolve symlinks (vLLM needs real paths)
        ckpt_path = ckpt_path.resolve()
        eval_dir = config_dir / "eval_results"

        # Skip if already fully evaluated (PPL + non-empty benchmarks)
        has_ppl = (eval_dir / "perplexity_wikitext2.json").exists()
        has_bench = False
        bench_file = eval_dir / "benchmark_results.json"
        if bench_file.exists():
            with open(bench_file) as f:
                bench_data = json.load(f)
                has_bench = bool(bench_data.get("results", {}))
        if has_ppl and has_bench:
            print(f"  [SKIP] {name} — already evaluated")
            continue

        checkpoints.append((name, str(ckpt_path), str(eval_dir)))

    return checkpoints


# ============================================================
# Per-Checkpoint Evaluation (subprocess isolation)
# ============================================================

def _run_ppl(checkpoint_path: str, eval_dir: str, gpu_id: int) -> bool:
    """Run PPL evaluation in an isolated subprocess."""
    ppl_output = Path(eval_dir) / "perplexity_wikitext2.json"
    if ppl_output.exists():
        print(f"  [GPU {gpu_id}] PPL already exists, skipping", flush=True)
        return True

    print(f"  [GPU {gpu_id}] Running PPL (HF model)...", flush=True)

    # Inline script for subprocess isolation (clean GPU memory on exit)
    ppl_code = f"""
import sys, json, torch
from pathlib import Path

sys.path.insert(0, {str(PROJECT_DIR)!r})
from modules.evaluation import EvaluationSuite
from transformers import AutoModelForCausalLM, AutoTokenizer

checkpoint = {checkpoint_path!r}
output_dir = {eval_dir!r}

model = AutoModelForCausalLM.from_pretrained(
    checkpoint, torch_dtype=torch.bfloat16,
    device_map="cuda:0", trust_remote_code=True,
)
tokenizer = AutoTokenizer.from_pretrained(checkpoint, trust_remote_code=True)

suite = EvaluationSuite(model=model, tokenizer=tokenizer, device="cuda:0")
result = suite.evaluate_perplexity(
    dataset_name="wikitext", dataset_config="wikitext-2-raw-v1", split="test",
)

Path(output_dir).mkdir(parents=True, exist_ok=True)
with open(Path(output_dir) / "perplexity_wikitext2.json", "w") as f:
    json.dump({{
        "perplexity": result.value,
        "dataset": result.dataset,
        "num_samples": result.num_samples,
    }}, f, indent=2)
print(f"PPL={{result.value:.2f}}")
"""

    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)

    result = subprocess.run(
        [sys.executable, "-c", ppl_code],
        env=env,
        capture_output=True,
        text=True,
        timeout=3600,
    )

    if result.returncode != 0:
        print(f"  [GPU {gpu_id}] PPL FAILED:", flush=True)
        # Print last few lines of stderr
        for line in result.stderr.strip().split("\n")[-5:]:
            print(f"    {line}", flush=True)
        return False

    # Print the PPL result line
    for line in result.stdout.strip().split("\n"):
        if line.startswith("PPL="):
            print(f"    {line}", flush=True)

    return True


def _run_benchmarks(checkpoint_path: str, eval_dir: str, gpu_id: int) -> bool:
    """Run all benchmarks in a single subprocess (1 vLLM load for all tasks)."""
    bench_output = Path(eval_dir) / "benchmark_results.json"
    if bench_output.exists():
        with open(bench_output) as f:
            existing = json.load(f)
        if existing.get("results", {}):
            print(f"  [GPU {gpu_id}] Benchmarks already exist, skipping", flush=True)
            return True
        # Empty results from a previous failed run — re-run
        print(f"  [GPU {gpu_id}] Previous benchmark results empty, re-running...", flush=True)
        bench_output.unlink()

    print(
        f"  [GPU {gpu_id}] Running benchmarks (5 tasks, single vLLM load)...",
        flush=True,
    )

    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    env["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"

    result = subprocess.run(
        [
            sys.executable,
            str(SCRIPT_DIR / "evaluate_benchmark_vllm.py"),
            "--model", checkpoint_path,
            "--tasks", TASKS,
            "--gpus", "0",
            "--output", eval_dir,
            "--use-minitron-fewshot",
        ],
        env=env,
        capture_output=True,
        text=True,
        timeout=7200,
    )

    if result.returncode != 0:
        print(f"  [GPU {gpu_id}] Benchmarks FAILED:", flush=True)
        for line in result.stderr.strip().split("\n")[-5:]:
            print(f"    {line}", flush=True)
        return False

    # evaluate_benchmark_vllm.py saves to benchmark_results_vllm.json
    # Copy to benchmark_results.json for compatibility with grid pipeline
    vllm_file = Path(eval_dir) / "benchmark_results_vllm.json"
    if vllm_file.exists() and not bench_output.exists():
        shutil.copy2(vllm_file, bench_output)

    # Print accuracy summary from stdout
    for line in result.stdout.strip().split("\n"):
        if ":" in line and "%" in line:
            print(f"    {line.strip()}", flush=True)

    return True


# ============================================================
# GPU Worker
# ============================================================

def run_worker(gpu_id: int, assignments: list[tuple[str, str, str]]):
    """Evaluate assigned checkpoints sequentially on one GPU.

    Each checkpoint: PPL subprocess → benchmarks subprocess.
    Subprocess isolation ensures clean GPU memory between checkpoints.
    """
    print(
        f"\n[GPU {gpu_id}] Starting worker with {len(assignments)} checkpoints",
        flush=True,
    )

    for i, (name, ckpt_path, eval_dir) in enumerate(assignments):
        print(
            f"\n[GPU {gpu_id}] [{i + 1}/{len(assignments)}] Evaluating: {name}",
            flush=True,
        )
        print(f"  Checkpoint: {ckpt_path}", flush=True)
        start = time.time()

        Path(eval_dir).mkdir(parents=True, exist_ok=True)

        ppl_ok = _run_ppl(ckpt_path, eval_dir, gpu_id)
        bench_ok = _run_benchmarks(ckpt_path, eval_dir, gpu_id)

        elapsed = (time.time() - start) / 60
        status = "DONE" if (ppl_ok and bench_ok) else "PARTIAL"
        print(
            f"[GPU {gpu_id}] [{i + 1}/{len(assignments)}] {status}: {name} ({elapsed:.0f}min)",
            flush=True,
        )

    print(f"\n[GPU {gpu_id}] Worker finished.", flush=True)


# ============================================================
# Results Summary
# ============================================================

def print_summary(checkpoint_dir: Path, all_checkpoints: list[tuple[str, str, str]]):
    """Print a summary table of all evaluation results."""
    print(f"\n{'=' * 100}")
    print("Results Summary")
    print(f"{'=' * 100}")

    header = f"{'Config':<25} {'PPL':>8} {'Wino':>8} {'Hella':>8} {'ARC-E':>8} {'ARC-C':>8} {'MMLU':>8} {'Avg':>8}"
    print(header)
    print("-" * 100)

    rows: list[tuple[str, float | None, float | None]] = []

    # Collect results from ALL configs in directory (including previously evaluated)
    for config_dir in sorted(checkpoint_dir.iterdir()):
        if not config_dir.is_dir():
            continue
        name = config_dir.name
        eval_dir = config_dir / "eval_results"

        ppl = None
        avg_acc = None
        scores: dict[str, float] = {}

        # Read PPL
        ppl_file = eval_dir / "perplexity_wikitext2.json"
        if ppl_file.exists():
            with open(ppl_file) as f:
                ppl = json.load(f).get("perplexity")

        # Read benchmarks
        bench_file = eval_dir / "benchmark_results.json"
        if bench_file.exists():
            with open(bench_file) as f:
                data = json.load(f)
                for task, metrics in data.get("results", {}).items():
                    acc = metrics.get("acc_norm,none") or metrics.get("acc,none")
                    if acc is not None:
                        scores[task] = acc

        if ppl is None and not scores:
            continue

        wino = scores.get("winogrande")
        hella = scores.get("hellaswag")
        arc_e = scores.get("arc_easy")
        arc_c = scores.get("arc_challenge")
        mmlu = scores.get("mmlu")

        accs = [v for v in [wino, hella, arc_e, arc_c, mmlu] if v is not None]
        avg_acc = sum(accs) / len(accs) if accs else None

        def fmt_pct(v: float | None) -> str:
            return f"{v * 100:.2f}%" if v is not None else "N/A"

        def fmt_ppl(v: float | None) -> str:
            return f"{v:.1f}" if v is not None else "N/A"

        print(
            f"{name:<25} {fmt_ppl(ppl):>8} "
            f"{fmt_pct(wino):>8} {fmt_pct(hella):>8} {fmt_pct(arc_e):>8} "
            f"{fmt_pct(arc_c):>8} {fmt_pct(mmlu):>8} {fmt_pct(avg_acc):>8}"
        )
        rows.append((name, ppl, avg_acc))

    # Print sorted by avg accuracy
    if rows:
        print(f"\n{'=' * 100}")
        print("Ranked by Average Accuracy:")
        print(f"{'=' * 100}")
        ranked = sorted(
            [(n, p, a) for n, p, a in rows if a is not None],
            key=lambda x: x[2],  # type: ignore[arg-type]
            reverse=True,
        )
        for rank, (name, ppl, avg) in enumerate(ranked, 1):
            ppl_str = f"{ppl:.1f}" if ppl is not None else "N/A"
            print(f"  {rank:>2}. {name:<25} Avg={avg * 100:.2f}%  PPL={ppl_str}")  # type: ignore[operator]


# ============================================================
# Main
# ============================================================

def main():
    parser = argparse.ArgumentParser(
        description="Parallel evaluation of multiple checkpoints across GPUs",
    )
    parser.add_argument(
        "--checkpoint-dir",
        type=str,
        help="Directory containing config subdirectories with checkpoints",
    )
    parser.add_argument(
        "--gpus",
        type=str,
        default="0,1,2,3",
        help="Comma-separated GPU IDs (default: 0,1,2,3)",
    )
    parser.add_argument(
        "--configs",
        nargs="*",
        default=None,
        help="Specific config names to evaluate (default: all in directory)",
    )

    # Worker mode (called internally by coordinator)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--gpu-id", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--assignments-file", type=str, help=argparse.SUPPRESS)

    args = parser.parse_args()

    # ---- Worker mode ----
    if args.worker:
        with open(args.assignments_file) as f:
            assignments = json.load(f)
        run_worker(args.gpu_id, assignments)
        return

    # ---- Coordinator mode ----
    if not args.checkpoint_dir:
        parser.error("--checkpoint-dir is required")

    checkpoint_dir = Path(args.checkpoint_dir)
    gpu_list = [int(g) for g in args.gpus.split(",")]
    config_filter = set(args.configs) if args.configs else None

    print("=" * 60)
    print("Parallel Checkpoint Evaluation")
    print("=" * 60)
    print(f"Directory: {checkpoint_dir}")
    print(f"GPUs: {gpu_list}")
    print(f"Tasks: PPL (WikiText-2) + {TASKS}")
    print()

    # Discover checkpoints
    print("Discovering checkpoints...")
    checkpoints = find_checkpoints(checkpoint_dir, config_filter)

    if not checkpoints:
        print("\nNo checkpoints need evaluation. All done!")
        print_summary(checkpoint_dir, [])
        return

    print(f"\nCheckpoints to evaluate: {len(checkpoints)}")
    for name, ckpt, _ in checkpoints:
        print(f"  {name}: {ckpt}")

    # Round-robin distribute checkpoints across GPUs
    assignments: dict[int, list[tuple[str, str, str]]] = {g: [] for g in gpu_list}
    for i, ckpt in enumerate(checkpoints):
        gpu = gpu_list[i % len(gpu_list)]
        assignments[gpu].append(ckpt)

    print(f"\nDistribution ({len(checkpoints)} checkpoints across {len(gpu_list)} GPUs):")
    for gpu, ckpts in assignments.items():
        names = [n for n, _, _ in ckpts]
        print(f"  GPU {gpu} ({len(ckpts)}): {names}")

    # Launch one worker subprocess per GPU
    print(f"\n{'=' * 60}")
    print("Starting parallel evaluation...")
    print(f"{'=' * 60}\n")

    start_time = time.time()
    processes: dict[int, tuple[subprocess.Popen, str]] = {}

    for gpu, ckpts in assignments.items():
        if not ckpts:
            continue

        # Write assignments to temp file (avoids shell quoting issues)
        tmp = tempfile.NamedTemporaryFile(
            mode="w",
            suffix=".json",
            prefix=f"eval_gpu{gpu}_",
            delete=False,
        )
        json.dump(ckpts, tmp)
        tmp.close()

        p = subprocess.Popen(
            [
                sys.executable,
                str(Path(__file__).resolve()),
                "--worker",
                "--gpu-id", str(gpu),
                "--assignments-file", tmp.name,
            ],
            stdout=sys.stdout,
            stderr=sys.stderr,
        )
        processes[gpu] = (p, tmp.name)

    # Wait for all workers to finish
    failed_gpus = []
    for gpu, (p, tmp_path) in processes.items():
        p.wait()
        # Clean up temp file
        try:
            os.unlink(tmp_path)
        except OSError:
            pass
        if p.returncode != 0:
            failed_gpus.append(gpu)

    total_time = (time.time() - start_time) / 60

    print(f"\n{'=' * 60}")
    print(f"All workers finished. Total time: {total_time:.0f} minutes")
    if failed_gpus:
        print(f"WARNING: Workers on GPUs {failed_gpus} exited with errors")
    print(f"{'=' * 60}")

    # Print results summary
    print_summary(checkpoint_dir, checkpoints)


if __name__ == "__main__":
    main()
