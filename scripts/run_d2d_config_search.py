#!/usr/bin/env python3
"""
Dense-to-Dense Config Search (Minitron-style).

Tests multiple target architectures at matched ~3.44B params from Qwen3-32B.
Evaluates each with WikiText-2 PPL and picks the best for distillation.

Following Minitron practice paper (2408.11796):
- Width pruning (keep all layers, shrink h/ff/heads)
- Combined pruning (shrink layers + width)
- Importance-based element selection on each axis
- Winogrande-based layer importance for depth pruning

Usage:
    CUDA_VISIBLE_DEVICES=0 uv run python scripts/run_d2d_config_search.py
"""

import argparse
import gc
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import torch

project_dir = Path(__file__).resolve().parent.parent
if str(project_dir) not in sys.path:
    sys.path.insert(0, str(project_dir))

TARGET_PARAMS = 3.44e9  # Target total parameters
TOLERANCE = 0.05  # 5% tolerance


@dataclass
class CandidateConfig:
    """A candidate target architecture."""
    name: str
    target_hidden_size: int
    target_intermediate_size: int
    target_num_layers: int
    target_num_attention_heads: int
    target_num_kv_heads: int
    strategy: str  # "width_only", "depth_only", "combined"

    def estimated_params(self, vocab=151936, head_dim=128):
        h = self.target_hidden_size
        ff = self.target_intermediate_size
        L = self.target_num_layers
        nh = self.target_num_attention_heads
        nkv = self.target_num_kv_heads
        embed = vocab * h * 2  # embed + lm_head
        per_layer = (
            nh * head_dim * h + nkv * head_dim * h + nkv * head_dim * h +
            h * nh * head_dim + ff * h * 3 + h * 2 + head_dim * 2
        )
        return embed + h + L * per_layer


# Candidate architectures at ~3.44B params from Qwen3-32B (64 layers, h=5120, ff=25600)
CANDIDATES = [
    # Width-only: keep all 64 layers, prune width aggressively
    CandidateConfig(
        name="width_L64_h2048_ff6144",
        target_hidden_size=2048, target_intermediate_size=6144,
        target_num_layers=64, target_num_attention_heads=8, target_num_kv_heads=4,
        strategy="width_only",
    ),
    CandidateConfig(
        name="width_L64_h1792_ff7168",
        target_hidden_size=1792, target_intermediate_size=7168,
        target_num_layers=64, target_num_attention_heads=10, target_num_kv_heads=4,
        strategy="width_only",
    ),

    # Combined: moderate width + depth pruning
    CandidateConfig(
        name="combined_L48_h2048_ff6144",
        target_hidden_size=2048, target_intermediate_size=6144,
        target_num_layers=48, target_num_attention_heads=32, target_num_kv_heads=8,
        strategy="combined",
    ),
    CandidateConfig(
        name="combined_L56_h2048_ff6144",
        target_hidden_size=2048, target_intermediate_size=6144,
        target_num_layers=56, target_num_attention_heads=16, target_num_kv_heads=8,
        strategy="combined",
    ),
    CandidateConfig(
        name="combined_L44_h2560_ff6144",
        target_hidden_size=2560, target_intermediate_size=6144,
        target_num_layers=44, target_num_attention_heads=12, target_num_kv_heads=8,
        strategy="combined",
    ),
]


def main():
    parser = argparse.ArgumentParser(description="D2D config search")
    parser.add_argument("--source-model", default="Qwen/Qwen3-32B")
    parser.add_argument("--output-dir", default="./checkpoints/d2d_config_search")
    parser.add_argument("--calibration-samples", type=int, default=1024)
    parser.add_argument("--eval-samples", type=int, default=256)
    args = parser.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer
    from modules.dense_pruner import (
        D2DPruningConfig, DenseImportanceCollector, DenseImportanceScores, DensePruner
    )

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    scores_path = output_dir / "importance_scores.json"

    # Print candidate configs
    print("=" * 70)
    print("D2D Config Search — Minitron-style")
    print("=" * 70)
    print(f"Source: {args.source_model}")
    print(f"Target: ~{TARGET_PARAMS/1e9:.2f}B params")
    print(f"\nCandidates:")
    for c in CANDIDATES:
        est = c.estimated_params()
        print(f"  {c.name:<35} {est/1e9:.3f}B  ({c.strategy})")
        print(f"    L={c.target_num_layers} h={c.target_hidden_size} "
              f"ff={c.target_intermediate_size} nh={c.target_num_attention_heads} "
              f"nkv={c.target_num_kv_heads}")

    # Load model
    print(f"\n[1/4] Loading {args.source_model}...")
    t0 = time.time()
    tokenizer = AutoTokenizer.from_pretrained(args.source_model, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        args.source_model, torch_dtype=torch.bfloat16,
        device_map="auto", trust_remote_code=True,
    )
    model.eval()
    print(f"  Loaded in {time.time()-t0:.0f}s")

    # Collect importance scores (shared across all candidates)
    if scores_path.exists():
        print(f"\n[2/4] Loading cached importance scores from {scores_path}")
        scores = DenseImportanceScores.load(scores_path)
    else:
        print(f"\n[2/4] Collecting importance scores ({args.calibration_samples} samples)...")
        t0 = time.time()

        from datasets import load_dataset
        from torch.utils.data import DataLoader, TensorDataset

        calib_dataset = load_dataset("wikitext", "wikitext-103-raw-v1", split="train")
        calib_texts = [t for t in calib_dataset["text"]
                       if t and len(t.strip()) > 100][:args.calibration_samples]
        encodings = tokenizer(
            calib_texts, truncation=True, max_length=2048,
            padding="max_length", return_tensors="pt",
        )
        dataset = TensorDataset(encodings["input_ids"], encodings["attention_mask"])
        dataloader = DataLoader(dataset, batch_size=1, shuffle=False)

        class DictDL:
            def __init__(self, dl):
                self.dl = dl
            def __iter__(self):
                for ids, mask in self.dl:
                    yield {"input_ids": ids, "attention_mask": mask}
            def __len__(self):
                return len(self.dl)

        collector = DenseImportanceCollector(model)
        scores = collector.collect(DictDL(dataloader), max_samples=args.calibration_samples)
        scores.save(scores_path)
        print(f"  Collected in {time.time()-t0:.0f}s")

    # Prepare eval data
    from datasets import load_dataset
    eval_dataset = load_dataset("wikitext", "wikitext-2-raw-v1", split="test")
    eval_texts = [t for t in eval_dataset["text"]
                  if t and len(t.strip()) > 50][:args.eval_samples]

    def eval_ppl(pruned_model):
        pruned_model.eval()
        total_loss = total_tokens = 0
        with torch.no_grad():
            for text in eval_texts:
                enc = tokenizer(text, truncation=True, max_length=2048,
                                return_tensors="pt").to("cuda:0")
                if enc["input_ids"].shape[1] < 2:
                    continue
                out = pruned_model(**enc, labels=enc["input_ids"])
                seq_len = enc["input_ids"].shape[1] - 1
                total_loss += out.loss.item() * seq_len
                total_tokens += seq_len
        if total_tokens == 0:
            return float("inf")
        return torch.exp(torch.tensor(total_loss / total_tokens)).item()

    # Prune and evaluate each candidate
    print(f"\n[3/4] Pruning and evaluating {len(CANDIDATES)} candidates...")
    results = []
    pruner = DensePruner()

    for i, candidate in enumerate(CANDIDATES):
        print(f"\n--- [{i+1}/{len(CANDIDATES)}] {candidate.name} ---")
        t0 = time.time()

        config = D2DPruningConfig(
            source_model=args.source_model,
            target_hidden_size=candidate.target_hidden_size,
            target_intermediate_size=candidate.target_intermediate_size,
            target_num_layers=candidate.target_num_layers,
            target_num_attention_heads=candidate.target_num_attention_heads,
            target_num_kv_heads=candidate.target_num_kv_heads,
        )

        try:
            pruned = pruner.prune(model, scores, config)
            total_params = sum(p.numel() for p in pruned.parameters())

            # Evaluate PPL
            pruned = pruned.to("cuda:0")
            ppl = eval_ppl(pruned)

            elapsed = time.time() - t0
            print(f"  Params: {total_params:,} ({total_params/1e9:.3f}B)")
            print(f"  PPL: {ppl:,.0f}")
            print(f"  Time: {elapsed:.0f}s")

            results.append({
                "name": candidate.name,
                "strategy": candidate.strategy,
                "config": {
                    "hidden_size": candidate.target_hidden_size,
                    "intermediate_size": candidate.target_intermediate_size,
                    "num_layers": candidate.target_num_layers,
                    "num_attention_heads": candidate.target_num_attention_heads,
                    "num_kv_heads": candidate.target_num_kv_heads,
                },
                "total_params": total_params,
                "ppl": ppl,
            })

            del pruned
            gc.collect()
            torch.cuda.empty_cache()

        except Exception as e:
            print(f"  FAILED: {e}")
            results.append({
                "name": candidate.name,
                "strategy": candidate.strategy,
                "total_params": 0,
                "ppl": float("inf"),
                "error": str(e),
            })

    # Rank and pick best
    results.sort(key=lambda x: x["ppl"])

    print(f"\n{'='*70}")
    print("[4/4] Results (sorted by PPL)")
    print(f"{'='*70}")
    print(f"{'#':<3} {'Name':<40} {'Params':>10} {'PPL':>10} {'Strategy':<12}")
    print("-" * 80)
    for i, r in enumerate(results):
        ppl_str = f"{r['ppl']:,.0f}" if r["ppl"] < 1e8 else "FAILED"
        params_str = f"{r['total_params']/1e9:.3f}B" if r["total_params"] else "N/A"
        marker = " ← BEST" if i == 0 and r["ppl"] < 1e8 else ""
        print(f"{i+1:<3} {r['name']:<40} {params_str:>10} {ppl_str:>10} {r['strategy']:<12}{marker}")

    # Save results
    results_path = output_dir / "config_search_results.json"
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to {results_path}")

    # Save the best config's pruned checkpoint
    if results and results[0]["ppl"] < 1e8:
        best = results[0]
        print(f"\nBest: {best['name']} (PPL={best['ppl']:,.0f})")
        print(f"Pruning best config and saving checkpoint...")

        best_cfg = best["config"]
        config = D2DPruningConfig(
            source_model=args.source_model,
            target_hidden_size=best_cfg["hidden_size"],
            target_intermediate_size=best_cfg["intermediate_size"],
            target_num_layers=best_cfg["num_layers"],
            target_num_attention_heads=best_cfg["num_attention_heads"],
            target_num_kv_heads=best_cfg["num_kv_heads"],
        )

        best_dir = output_dir / "best"
        pruned = pruner.prune(model, scores, config, output_dir=str(best_dir))
        tokenizer.save_pretrained(best_dir)

        # Save metadata
        with open(best_dir / "pruning_info.json", "w") as f:
            json.dump({
                "source_model": args.source_model,
                "config_search": best,
                "all_candidates": [r["name"] for r in results],
            }, f, indent=2)

        print(f"\nBest checkpoint saved to {best_dir}")
        print(f"\nNext step: distill")
        print(f"  uv run deepspeed --num_gpus=4 scripts/run_distillation.py \\")
        print(f"    --teacher {args.source_model} \\")
        print(f"    --student {best_dir} \\")
        print(f"    --output-dir ./checkpoints/distilled/d2d_best \\")
        print(f"    --deepspeed configs/ds_zero2_config.json \\")
        print(f"    --max-steps 200")


if __name__ == "__main__":
    main()
