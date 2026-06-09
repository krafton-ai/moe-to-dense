#!/usr/bin/env python3
"""HF-backend benchmark eval for a single EMO dense student.

Mirrors the eval_hf path in run_all_evals.sh (lm_eval, model='hf',
trust_remote_code) — used here because EMO is a custom EmoForCausalLM
architecture that vLLM's native registry doesn't support. Same task set and
Minitron few-shot defaults; writes benchmark_results_vllm.json (the repo's
expected filename) into the output dir, saving incrementally after each task
so a kill mid-run keeps completed tasks.
"""
import argparse
import json
import os
from pathlib import Path

TASKS = ["winogrande", "hellaswag", "arc_challenge", "arc_easy", "mmlu"]
FEWSHOT = {"winogrande": 5, "hellaswag": 10, "arc_challenge": 25, "arc_easy": 25, "mmlu": 5}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="path to .../final")
    ap.add_argument("--output", required=True, help="output dir for results json")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--limit", type=int, default=None, help="samples/task (debug)")
    args = ap.parse_args()

    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    import lm_eval

    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    out_file = out / "benchmark_results_vllm.json"
    model_args = f"pretrained={args.model},dtype=bfloat16,trust_remote_code=True"

    # Resume: keep any tasks already scored in a prior (possibly interrupted) run.
    all_results = {}
    if out_file.exists():
        try:
            all_results = {k: v for k, v in json.load(open(out_file)).get("results", {}).items()
                           if isinstance(v, dict) and v}
        except (json.JSONDecodeError, OSError):
            all_results = {}

    for task in TASKS:
        if all_results.get(task):
            acc = all_results[task].get("acc_norm,none") or all_results[task].get("acc,none", 0)
            print(f"  {task}: cached ({acc * 100:.2f}%), skip", flush=True)
            continue
        print(f"[{args.model}] {task} ({FEWSHOT[task]}-shot)...", flush=True)
        r = lm_eval.simple_evaluate(
            model="hf",
            model_args=model_args,
            tasks=[task],
            num_fewshot=FEWSHOT[task],
            device=args.device,
            limit=args.limit,
        )
        all_results[task] = r["results"].get(task, {})
        with open(out_file, "w") as f:
            json.dump({"model": args.model, "results": all_results}, f, indent=2)
        acc = all_results[task].get("acc_norm,none") or all_results[task].get("acc,none", 0)
        print(f"  {task}: {acc * 100:.2f}%", flush=True)

    accs = [v.get("acc_norm,none") or v.get("acc,none", 0)
            for v in all_results.values() if isinstance(v, dict)]
    avg = sum(accs) / len(accs) * 100 if accs else 0
    print(f"DONE avg={avg:.2f}% -> {out_file}", flush=True)


if __name__ == "__main__":
    main()
