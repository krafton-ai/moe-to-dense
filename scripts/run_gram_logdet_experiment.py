#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
Gram Log-Det Expert Selection Experiment.

Compares Gram log-det (D-optimal) scoring against conditional_prob baseline
for expert selection in MoE-to-Dense merging.

Phases:
    1. Collect Gram matrices (expert output inner products), ~20-30 min
    2. PPL sweep: 12 configs (3 groupings × 2 scalings × 2 K values), ~20 min
    3. Merge + save top configs for distillation

Usage:
    # Full experiment (phases 1-2)
    CUDA_VISIBLE_DEVICES=4,5,6,7 uv run python scripts/run_gram_logdet_experiment.py

    # Skip Gram collection if already cached
    CUDA_VISIBLE_DEVICES=4,5,6,7 uv run python scripts/run_gram_logdet_experiment.py \
        --gram-path checkpoints/gram_logdet/gram_matrices.pt

    # Also merge+save top configs for distillation
    CUDA_VISIBLE_DEVICES=4,5,6,7 uv run python scripts/run_gram_logdet_experiment.py \
        --save-top 4
"""

import argparse
import gc
import json
import sys
import time
from pathlib import Path

def main():
    parser = argparse.ArgumentParser(description="Gram Log-Det expert selection experiment")
    parser.add_argument("--model", type=str, default="Qwen/Qwen3-30B-A3B")
    parser.add_argument("--importance-path", type=str,
                        default="./checkpoints/merging_grid_sweep/importance_scores.json")
    parser.add_argument("--gram-path", type=str, default=None,
                        help="Path to cached Gram matrices (.pt). Collected if not provided.")
    parser.add_argument("--output-dir", type=str, default="./checkpoints/gram_logdet")
    parser.add_argument("--calibration-samples", type=int, default=128)
    parser.add_argument("--subsample-tokens", type=int, default=128)
    parser.add_argument("--lambda-reg", type=float, default=None,
                        help="Regularization for log-det. None = auto.")
    parser.add_argument("--save-top", type=int, default=0,
                        help="Merge and save top N configs for distillation. 0 = PPL sweep only.")
    parser.add_argument("--eval-samples", type=int, default=128,
                        help="Number of WikiText-2 samples for PPL evaluation.")
    args = parser.parse_args()

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    project_dir = Path(__file__).resolve().parent.parent
    if str(project_dir) not in sys.path:
        sys.path.insert(0, str(project_dir))

    from modules.expert_importance import ExpertImportanceCollector
    from modules.expert_merger import ExpertMerger, MergingConfig
    from modules.gram_logdet import (
        GramCollector,
        compute_gram_logdet_scores,
    )

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    gram_path = Path(args.gram_path) if args.gram_path else output_dir / "gram_matrices.pt"

    print("=" * 65)
    print("Gram Log-Det Expert Selection Experiment")
    print("=" * 65)
    print(f"Model:       {args.model}")
    print(f"Importance:  {args.importance_path}")
    print(f"Gram cache:  {gram_path}")
    print(f"Output:      {output_dir}")
    print(f"Lambda_reg:  {args.lambda_reg or 'auto'}")
    print("=" * 65)

    # ==================================================================
    # Load model
    # ==================================================================
    print("\n[1] Loading model...")
    t0 = time.time()

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
    )
    model.eval()
    print(f"  Loaded in {time.time() - t0:.1f}s")

    # ==================================================================
    # Load importance scores
    # ==================================================================
    print(f"\n[2] Loading importance scores from {args.importance_path}...")
    collector = ExpertImportanceCollector(model)
    collector.load(args.importance_path)
    # Use conditional_prob (raw, unnormalized) as the base importance
    cp_scores = collector.get_conditional_prob_scores(normalize=False)
    print(f"  Loaded scores for {len(cp_scores)} layers")

    # Also get normalized CP scores for the baseline PPL comparison
    cp_scores_norm = collector.get_conditional_prob_scores(normalize=True)

    # ==================================================================
    # Phase 1: Collect Gram matrices
    # ==================================================================
    gram_collector = GramCollector(model)

    if gram_path.exists():
        print(f"\n[3] Loading cached Gram matrices from {gram_path}")
        gram_collector.load(gram_path)
        grams = gram_collector.get_gram_matrices()
        print(f"  Loaded Gram matrices for {len(grams)} layers")
    else:
        print(f"\n[3] Collecting Gram matrices ({args.calibration_samples} samples, "
              f"subsample={args.subsample_tokens} tokens)...")
        t0 = time.time()

        from datasets import load_dataset
        from torch.utils.data import DataLoader, TensorDataset

        calib_dataset = load_dataset("wikitext", "wikitext-103-raw-v1", split="train")
        calib_texts = [ex["text"] for ex in calib_dataset
                       if ex.get("text") and len(ex["text"].strip()) > 100]
        calib_texts = calib_texts[:args.calibration_samples]
        print(f"  Collected {len(calib_texts)} calibration texts")

        encodings = tokenizer(
            calib_texts, truncation=True, max_length=2048,
            padding="max_length", return_tensors="pt",
        )
        dataset = TensorDataset(encodings["input_ids"], encodings["attention_mask"])
        dataloader = DataLoader(dataset, batch_size=1, shuffle=False)

        class DictDataLoader:
            def __init__(self, dl):
                self.dl = dl
            def __iter__(self):
                for input_ids, attention_mask in self.dl:
                    yield {"input_ids": input_ids, "attention_mask": attention_mask}
            def __len__(self):
                return len(self.dl)

        grams = gram_collector.collect(
            DictDataLoader(dataloader),
            max_samples=args.calibration_samples,
            subsample_tokens=args.subsample_tokens,
        )

        gram_collector.save(gram_path)
        print(f"  Collected in {time.time() - t0:.1f}s, saved to {gram_path}")

        # Sanity check: print Gram matrix statistics
        for layer_idx in list(grams.keys())[:3]:
            G = grams[layer_idx]
            diag = G.diag()
            off_diag = G[~torch.eye(G.shape[0], dtype=bool)]
            print(f"  Layer {layer_idx}: diag=[{diag.min():.2f}, {diag.max():.2f}], "
                  f"off-diag=[{off_diag.min():.2f}, {off_diag.max():.2f}]")

    # ==================================================================
    # Phase 2: PPL sweep
    # ==================================================================
    print("\n[4] PPL sweep: Gram log-det vs CP baseline")
    print("=" * 65)

    # Define configs to test.
    # K=8 + uniform: grouping is irrelevant (8 experts → 8 groups of 1), so test once.
    # K=16+: grouping matters (experts get grouped), sweep all combos.
    CONFIGS = [
        # K=8: grouping doesn't matter, just test one per scaling
        (8, "round_robin", "uniform"),
        (8, "round_robin", "proportional"),
        # K=16: grouping matters, full sweep
        (16, "round_robin", "uniform"),
        (16, "round_robin", "proportional"),
        (16, "weight_cluster", "uniform"),
        (16, "weight_cluster", "proportional"),
        (16, "router_cluster", "uniform"),
        (16, "router_cluster", "proportional"),
        # K=32: test if log-det handles larger pools better
        (32, "round_robin", "uniform"),
        (32, "weight_cluster", "uniform"),
        (32, "router_cluster", "uniform"),
    ]

    # Prepare PPL evaluation data
    from datasets import load_dataset

    eval_dataset = load_dataset("wikitext", "wikitext-2-raw-v1", split="test")
    eval_texts = [t for t in eval_dataset["text"] if t and len(t.strip()) > 50]
    eval_texts = eval_texts[:args.eval_samples]

    def evaluate_ppl(eval_model, device=None):
        """Quick PPL evaluation on WikiText-2."""
        if device is None:
            device = next(eval_model.parameters()).device
        eval_model.eval()
        total_loss = 0.0
        total_tokens = 0
        with torch.no_grad():
            for text in eval_texts:
                enc = tokenizer(text, truncation=True, max_length=2048,
                                return_tensors="pt").to(device)
                if enc["input_ids"].shape[1] < 2:
                    continue
                out = eval_model(**enc, labels=enc["input_ids"])
                seq_len = enc["input_ids"].shape[1] - 1
                total_loss += out.loss.item() * seq_len
                total_tokens += seq_len
        if total_tokens == 0:
            return float("inf")
        avg_loss = total_loss / total_tokens
        return torch.exp(torch.tensor(avg_loss)).item()

    results = []

    # Pre-compute gram_logdet scores for each K value
    gld_scores_cache = {}
    for top_k in sorted({k for k, _, _ in CONFIGS}):
        gld_scores_cache[top_k] = compute_gram_logdet_scores(
            cp_scores, grams, top_k=top_k, lambda_reg=args.lambda_reg,
        )

    for top_k, grouping, scaling in CONFIGS:
        gld_scores = gld_scores_cache[top_k]

        config = MergingConfig(
            scoring="gram_logdet",
            grouping=grouping,
            scaling=scaling,
            top_k=top_k,
        )
        config_name = config.name

        print(f"\n  Merging: {config_name}...", end=" ", flush=True)
        t0 = time.time()

        dense = None
        try:
            merger = ExpertMerger(config=config)
            dense = merger.merge_experts(model, gld_scores)

            # Move to single GPU for eval
            eval_device = "cuda:0"
            dense = dense.to(eval_device)

            ppl = evaluate_ppl(dense, device=eval_device)
            elapsed = time.time() - t0
            params = sum(p.numel() for p in dense.parameters())

            results.append({
                "config_name": config_name,
                "scoring": "gram_logdet",
                "grouping": grouping,
                "scaling": scaling,
                "top_k": top_k,
                "perplexity": ppl,
                "params": params,
                "elapsed": elapsed,
            })
            ppl_str = f"{ppl:,.0f}" if ppl < 1e8 else "DEGRADED"
            print(f"PPL={ppl_str} ({elapsed:.1f}s)")

        except Exception as e:
            print(f"FAILED: {e}")
            results.append({
                "config_name": config_name,
                "scoring": "gram_logdet",
                "grouping": grouping,
                "scaling": scaling,
                "top_k": top_k,
                "perplexity": float("inf"),
                "error": str(e),
            })

        finally:
            del dense
            gc.collect()
            torch.cuda.empty_cache()

    # Save results
    results_path = output_dir / "gram_logdet_results.json"
    with open(results_path, "w") as f:
        json.dump({"results": results}, f, indent=2)

    # ==================================================================
    # Comparison table
    # ==================================================================
    print("\n" + "=" * 65)
    print("Results: Gram Log-Det vs CP Baseline (PPL)")
    print("=" * 65)

    # Load CP baselines from grid results
    grid_results_path = Path("./checkpoints/merging_grid_sweep/grid_results.json")
    cp_baselines = {}
    if grid_results_path.exists():
        with open(grid_results_path) as f:
            grid_data = json.load(f)
        # Map legacy names to new names for lookup
        grouping_map = {"clustering": "weight_cluster", "router_logits": "router_cluster"}
        scaling_map = {"per_group": "proportional"}
        for r in grid_data.get("results", []):
            if r["scoring"] != "router_prob":
                continue
            if "_res" in r["config_name"] or "_um" in r["config_name"]:
                continue
            g = grouping_map.get(r["grouping"], r["grouping"])
            s = scaling_map.get(r["scaling"], r["scaling"])
            key = (g, s, r["top_k"])
            cp_baselines[key] = r["perplexity"]

    print(f"{'Config':<30} {'K':>3} {'GLD PPL':>10} {'CP PPL':>10} {'Delta':>8}")
    print("-" * 65)

    results.sort(key=lambda r: r.get("perplexity", float("inf")))
    for r in results:
        gld_ppl = r["perplexity"]
        gld_str = f"{gld_ppl:,.0f}" if gld_ppl < 1e8 else "DEGRADED"

        key = (r["grouping"], r["scaling"], r["top_k"])
        cp_ppl = cp_baselines.get(key, None)
        cp_str = f"{cp_ppl:,.0f}" if cp_ppl and cp_ppl < 1e8 else "N/A"

        if cp_ppl and gld_ppl < 1e8 and cp_ppl < 1e8:
            delta = ((gld_ppl - cp_ppl) / cp_ppl) * 100
            delta_str = f"{delta:+.1f}%"
        else:
            delta_str = ""

        print(f"{r['config_name']:<30} {r['top_k']:>3} {gld_str:>10} {cp_str:>10} {delta_str:>8}")

    # ==================================================================
    # Phase 3: Save top configs for distillation (optional)
    # ==================================================================
    if args.save_top > 0:
        print(f"\n[5] Saving top {args.save_top} configs for distillation...")

        good_results = [r for r in results if r["perplexity"] < 1e8]
        good_results.sort(key=lambda r: r["perplexity"])
        top_configs = good_results[:args.save_top]

        merged_dir = output_dir / "merged"
        merged_dir.mkdir(parents=True, exist_ok=True)

        for r in top_configs:
            config = MergingConfig(
                scoring="gram_logdet",
                grouping=r["grouping"],
                scaling=r["scaling"],
                top_k=r["top_k"],
            )

            gld_scores = compute_gram_logdet_scores(
                cp_scores, grams, top_k=r["top_k"], lambda_reg=args.lambda_reg,
            )

            save_dir = merged_dir / r["config_name"]
            print(f"  Merging + saving: {r['config_name']} -> {save_dir}")

            merger = ExpertMerger(config=config)
            dense = merger.merge_experts(model, gld_scores, output_dir=str(save_dir))

            # Also save tokenizer
            tokenizer.save_pretrained(save_dir)

            params = sum(p.numel() for p in dense.parameters())
            print(f"    Saved: {params:,} params, PPL={r['perplexity']:,.0f}")

            del dense
            gc.collect()
            torch.cuda.empty_cache()

        # Save list for distillation script
        configs_list = [r["config_name"] for r in top_configs]
        with open(output_dir / "configs_to_distill.json", "w") as f:
            json.dump(configs_list, f, indent=2)
        print(f"\n  Config list saved to {output_dir / 'configs_to_distill.json'}")

    # ==================================================================
    # Summary
    # ==================================================================
    print(f"\n{'=' * 65}")
    print("Experiment Complete")
    print(f"{'=' * 65}")
    print(f"Results: {results_path}")
    if args.save_top > 0:
        print(f"Merged:  {output_dir / 'merged'}")
        print(f"\nNext step: distill top configs:")
        for r in good_results[:args.save_top]:
            print(f"  CUDA_VISIBLE_DEVICES=4,5,6,7 uv run deepspeed --num_gpus=4 "
                  f"scripts/run_distillation.py \\")
            print(f"    --teacher {args.model} \\")
            print(f"    --student {output_dir / 'merged' / r['config_name']} \\")
            print(f"    --output-dir {output_dir / 'distilled' / r['config_name']} \\")
            print(f"    --deepspeed configs/ds_zero2_config.json --max-steps 200")


if __name__ == "__main__":
    main()
