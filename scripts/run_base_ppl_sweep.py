#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
PPL sweep for Qwen3-30B-A3B-Base.

7 scoring × 5 grouping × 2 scaling × 3 K (8,16,32) = 210 configs.
Optimized: creates dense model once and re-merges MoE layers in-place
(avoids ~95s from_config overhead per config).

Usage:
    cd <repo-root>
    CUDA_VISIBLE_DEVICES=0 uv run python scripts/run_base_ppl_sweep.py

    # Resume from partial run (reads existing results from JSON):
    CUDA_VISIBLE_DEVICES=0 uv run python scripts/run_base_ppl_sweep.py --resume

    # Custom model:
    CUDA_VISIBLE_DEVICES=0 uv run python scripts/run_base_ppl_sweep.py \
        --model Qwen/Qwen3-30B-A3B
"""

import argparse
import copy
import gc
import json
import math
import sys
import time
from itertools import product
from pathlib import Path

import torch
import torch.nn.functional as F
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent.parent))

from modules import ExpertImportanceCollector, ExpertMerger, MergingConfig
from modules.gram_logdet import (
    GramCollector,
    compute_gram_logdet_scores,
    compute_reap_scores,
)

# ── Grid dimensions ──────────────────────────────────────────────────────
SCORINGS = [
    "selection_freq", "preselect_prob", "postselect_prob", "conditional_prob",
    "reap", "gram_logdet", "gld_reap",
]
GROUPINGS = [
    "round_robin", "weight_cluster", "router_cluster",
    "dominant_expert", "output_cluster",
]
SCALINGS = ["uniform", "proportional"]
TOP_KS = [8, 16, 32]

# ── Abbreviations (match instruct grid naming) ──────────────────────────
SCORE_ABBR = {
    "selection_freq": "sf", "preselect_prob": "pp", "postselect_prob": "ps",
    "conditional_prob": "cp", "reap": "awp", "gram_logdet": "do_cp",
    "gld_reap": "do_awp",
}
GROUP_ABBR = {
    "round_robin": "rr", "weight_cluster": "wc", "router_cluster": "rc",
    "dominant_expert": "dom", "output_cluster": "oc",
}
SCALE_ABBR = {"uniform": "u", "proportional": "prop"}

# Map each scoring to a valid MergingConfig scoring value
SCORING_TO_MERGER = {
    "selection_freq": "selection_freq",
    "preselect_prob": "preselect_prob",
    "postselect_prob": "postselect_prob",
    "conditional_prob": "conditional_prob",
    "reap": "conditional_prob",        # AWP: use CP merger, pass REAP scores
    "gram_logdet": "gram_logdet",      # DO-CP: native support
    "gld_reap": "gram_logdet",         # DO-AWP: use gram_logdet merger, pass DO-AWP scores
}


def config_name(scoring, grouping, scaling, k):
    return f"{SCORE_ABBR[scoring]}_{GROUP_ABBR[grouping]}_{SCALE_ABBR[scaling]}_k{k}"


def compute_ppl(model, tokenizer, texts, device, max_length=2048):
    """Compute PPL on pre-loaded texts."""
    model.eval()
    total_loss = 0.0
    total_tokens = 0

    for text in texts:
        inputs = tokenizer(
            text, return_tensors="pt", truncation=True, max_length=max_length
        ).to(device)
        with torch.no_grad():
            out = model(**inputs)
            logits = out.logits[..., :-1, :].contiguous()
            labels = inputs["input_ids"][..., 1:].contiguous()
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)), labels.view(-1)
            )
            total_loss += loss.item() * labels.numel()
            total_tokens += labels.numel()

    return math.exp(total_loss / total_tokens)


def main():
    parser = argparse.ArgumentParser(description="Full 350-config PPL sweep")
    parser.add_argument(
        "--model", type=str, default="Qwen/Qwen3-30B-A3B-Base",
        help="HuggingFace model name or path",
    )
    parser.add_argument(
        "--output-dir", type=str, default="checkpoints/base_vs_instruct",
        help="Output directory for results",
    )
    parser.add_argument("--resume", action="store_true", help="Resume from existing results")
    parser.add_argument("--ppl-samples", type=int, default=50, help="WikiText-2 samples for PPL")
    parser.add_argument(
        "--calibration-samples", type=int, default=512,
        help="Calibration samples for importance collection",
    )
    parser.add_argument(
        "--gram-samples", type=int, default=128,
        help="Calibration samples for Gram matrix collection",
    )
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    results_file = output_dir / "full_grid_ppl.json"

    # ── Load existing results for resume ─────────────────────────────────
    existing = {}
    if args.resume and results_file.exists():
        data = json.load(open(results_file))
        for r in data.get("all_results", []):
            key = (r["scoring"], r["grouping"], r["scaling"], r["top_k"])
            existing[key] = r
        print(f"Loaded {len(existing)} existing results for resume")

    # ── Generate full grid ───────────────────────────────────────────────
    all_configs = list(product(SCORINGS, GROUPINGS, SCALINGS, TOP_KS))
    total = len(all_configs)
    to_run = [(s, g, sc, k) for s, g, sc, k in all_configs if (s, g, sc, k) not in existing]
    print(f"Total configs: {total}, already done: {len(existing)}, to run: {len(to_run)}")

    if not to_run:
        print("All configs already done!")
        _save_and_summarize(existing, results_file, args.model)
        return

    # ── Load model ───────────────────────────────────────────────────────
    from transformers import AutoModelForCausalLM, AutoTokenizer

    print(f"\nLoading model: {args.model}")
    t0 = time.time()
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    print(f"Model loaded in {time.time() - t0:.1f}s")

    # ── Collect importance scores ────────────────────────────────────────
    importance_path = output_dir / "importance_scores_base.json"

    if importance_path.exists():
        print(f"\nLoading importance scores from {importance_path}")
        collector = ExpertImportanceCollector(model)
        collector.load(importance_path)
    else:
        print(f"\nCollecting importance scores ({args.calibration_samples} samples)...")
        from datasets import load_dataset
        from torch.utils.data import DataLoader

        dataset = load_dataset("wikitext", "wikitext-103-raw-v1", split="train")
        dataset = dataset.filter(lambda x: len(x["text"]) > 100)
        dataset = dataset.select(range(min(args.calibration_samples, len(dataset))))
        dataset = dataset.map(
            lambda ex: tokenizer(ex["text"], truncation=True, max_length=2048,
                                 padding="max_length", return_tensors="pt"),
            batched=True, remove_columns=["text"],
        )
        dataset.set_format("torch")
        dataloader = DataLoader(dataset, batch_size=1, shuffle=False)

        collector = ExpertImportanceCollector(model)
        collector.collect(dataloader, max_samples=args.calibration_samples, show_progress=True)
        collector.save(importance_path)
        print(f"Importance scores saved to {importance_path}")

    # Pre-compute routing-based scores
    sf_scores = collector.get_selection_freq_scores(normalize=True)
    pp_scores = collector.get_preselect_prob_scores(normalize=True)
    ps_scores = collector.get_postselect_prob_scores(normalize=True)
    cp_scores = collector.get_conditional_prob_scores(normalize=True)
    # Also need unnormalized CP for Gram computations
    cp_raw = collector.get_conditional_prob_scores(normalize=False)

    # ── Collect Gram matrices ────────────────────────────────────────────
    gram_path = output_dir / "gram_matrices_base.pt"

    if gram_path.exists():
        print(f"\nLoading Gram matrices from {gram_path}")
        gram_collector = GramCollector(model)
        gram_collector.load(gram_path)
        grams = gram_collector.get_gram_matrices()
    else:
        print(f"\nCollecting Gram matrices ({args.gram_samples} samples)...")
        from datasets import load_dataset
        from torch.utils.data import DataLoader

        dataset = load_dataset("wikitext", "wikitext-103-raw-v1", split="train")
        dataset = dataset.filter(lambda x: len(x["text"]) > 100)
        dataset = dataset.select(range(min(args.gram_samples, len(dataset))))
        dataset = dataset.map(
            lambda ex: tokenizer(ex["text"], truncation=True, max_length=2048,
                                 padding="max_length", return_tensors="pt"),
            batched=True, remove_columns=["text"],
        )
        dataset.set_format("torch")
        dataloader = DataLoader(dataset, batch_size=1, shuffle=False)

        gram_collector = GramCollector(model)
        grams = gram_collector.collect(
            dataloader, max_samples=args.gram_samples,
            subsample_tokens=128, show_progress=True,
        )
        gram_collector.save(gram_path)
        print(f"Gram matrices saved to {gram_path}")

    # Pre-compute AWP (REAP) scores — independent of K
    reap_scores = compute_reap_scores(cp_raw, grams)

    # Pre-compute DO-CP and DO-AWP scores — K-dependent
    print("\nPre-computing DO-CP and DO-AWP scores for each K...")
    do_cp_scores = {}
    do_awp_scores = {}
    for k in TOP_KS:
        do_cp_scores[k] = compute_gram_logdet_scores(cp_raw, grams, top_k=k)
        do_awp_scores[k] = compute_gram_logdet_scores(
            {l: s * grams[l].diag().clamp(min=0).sqrt() if l in grams else s
             for l, s in cp_raw.items()},
            grams, top_k=k,
        )
        print(f"  K={k}: done")

    # Build score lookup: (scoring, K) → scores dict
    def get_scores(scoring, k):
        if scoring == "selection_freq":
            return sf_scores
        elif scoring == "preselect_prob":
            return pp_scores
        elif scoring == "postselect_prob":
            return ps_scores
        elif scoring == "conditional_prob":
            return cp_scores
        elif scoring == "reap":
            return reap_scores
        elif scoring == "gram_logdet":
            return do_cp_scores[k]
        elif scoring == "gld_reap":
            return do_awp_scores[k]
        else:
            raise ValueError(f"Unknown scoring: {scoring}")

    # ── Load PPL evaluation texts ────────────────────────────────────────
    from datasets import load_dataset
    print(f"\nLoading WikiText-2 test set ({args.ppl_samples} samples)...")
    ds = load_dataset("wikitext", "wikitext-2-raw-v1", split="test")
    ppl_texts = [t for t in ds["text"] if len(t) > 100][:args.ppl_samples]
    print(f"  {len(ppl_texts)} texts loaded")

    # ── Run sweep (optimized: create dense model once, reuse for all configs) ──
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    print(f"\n{'='*70}")
    print(f"Running {len(to_run)} configs (PPL sweep, reusing dense model)")
    print(f"{'='*70}")

    done = len(existing)
    results = dict(existing)  # Accumulate all results
    t_sweep_start = time.time()
    last_save_time = time.time()

    # --- Optimization: create dense model ONCE, reuse for all configs ---
    # The dense model architecture is identical for all configs (same hidden_size,
    # intermediate_size, num_layers). Only the MoE→dense merged weights differ.
    # Creating via from_config() takes ~95s, so we do it once and re-merge in-place.
    print("\nCreating reusable dense model (one-time cost)...")
    t0 = time.time()
    first_scoring, first_grouping, first_scaling, first_k = to_run[0]
    first_merger_scoring = SCORING_TO_MERGER[first_scoring]
    first_config = MergingConfig(
        scoring=first_merger_scoring, grouping=first_grouping,
        scaling=first_scaling, top_k=first_k,
    )
    first_merger = ExpertMerger(config=first_config)
    first_merger._gram_matrices = grams if first_grouping == "output_cluster" else None
    dense_model = first_merger.merge_experts(
        model, get_scores(first_scoring, first_k),
        output_dir=None, tie_embeddings=False,
        gram_matrices=first_merger._gram_matrices,
    )
    dense_model = dense_model.to(device)
    print(f"Dense model created in {time.time() - t0:.1f}s (will be reused)")

    for i, (scoring, grouping, scaling, k) in enumerate(to_run):
        name = config_name(scoring, grouping, scaling, k)
        done += 1

        elapsed = time.time() - t_sweep_start
        rate = (i + 1) / max(elapsed, 1)
        remaining = (len(to_run) - i - 1) / max(rate, 1e-6)
        eta_str = f"{remaining/3600:.1f}h" if remaining > 3600 else f"{remaining/60:.0f}m"

        print(f"\n[{done}/{total}] {name}  (ETA: {eta_str})")

        # Get scores for this config
        scores = get_scores(scoring, k)

        # Create merger with this config (cheap — just sets attributes)
        merger_scoring = SCORING_TO_MERGER[scoring]
        merging_config = MergingConfig(
            scoring=merger_scoring,
            grouping=grouping,
            scaling=scaling,
            top_k=k,
        )
        merger = ExpertMerger(config=merging_config)
        merger._gram_matrices = grams if grouping == "output_cluster" else None

        try:
            t0 = time.time()
            # Re-merge MoE layers in-place (skip from_config + copy_non_moe)
            merger._merge_moe_layers(model, dense_model, scores)
            merge_time = time.time() - t0

            t0 = time.time()
            ppl = compute_ppl(dense_model, tokenizer, ppl_texts, device)
            eval_time = time.time() - t0

            print(f"  PPL={ppl:,.0f}  (merge: {merge_time:.1f}s, eval: {eval_time:.1f}s)")

        except Exception as e:
            print(f"  ERROR: {e}")
            import traceback
            traceback.print_exc()
            ppl = float("inf")

        # Record result
        results[(scoring, grouping, scaling, k)] = {
            "scoring": scoring,
            "grouping": grouping,
            "scaling": scaling,
            "top_k": k,
            "perplexity": ppl,
            "source": "base_sweep",
        }

        # Save incrementally every 5 minutes
        if time.time() - last_save_time > 300:
            _save_results(results, results_file, args.model)
            last_save_time = time.time()

    # ── Final save and summary ───────────────────────────────────────────
    _save_and_summarize(results, results_file, args.model)

    total_time = time.time() - t_sweep_start
    print(f"\nTotal sweep time: {total_time/3600:.1f}h ({total_time/60:.0f}m)")


def _save_results(results, results_file, model_name):
    """Save results to JSON."""
    all_results = sorted(results.values(), key=lambda r: r["perplexity"])
    # Best per scoring×grouping×scaling combo
    best_per_combo = {}
    for r in all_results:
        key = f"{r['scoring']}_{r['grouping']}_{r['scaling']}"
        if key not in best_per_combo or r["perplexity"] < best_per_combo[key]["perplexity"]:
            best_per_combo[key] = r

    with open(results_file, "w") as f:
        json.dump({
            "model": model_name,
            "total_configs": len(all_results),
            "all_results": all_results,
            "best_per_combo": best_per_combo,
        }, f, indent=2)
    print(f"  [saved {len(all_results)} results to {results_file}]")


def _save_and_summarize(results, results_file, model_name):
    """Save final results and print summary."""
    _save_results(results, results_file, model_name)
    all_results = sorted(results.values(), key=lambda r: r["perplexity"])

    print(f"\n{'='*70}")
    print("PPL Sweep Summary")
    print(f"{'='*70}")

    # Average PPL by scoring
    from collections import defaultdict
    scoring_ppls = defaultdict(list)
    for r in all_results:
        if r["perplexity"] < float("inf"):
            scoring_ppls[r["scoring"]].append(r["perplexity"])

    print("\nAverage PPL by scoring method:")
    for s, ppls in sorted(scoring_ppls.items(), key=lambda x: sum(x[1]) / len(x[1])):
        avg = sum(ppls) / len(ppls)
        best = min(ppls)
        print(f"  {SCORE_ABBR.get(s, s):<8} avg={avg:>10,.0f}  best={best:>10,.0f}  (n={len(ppls)})")

    # Top-10 overall
    print("\nTop-10 configs by PPL:")
    for i, r in enumerate(all_results[:10]):
        name = config_name(r["scoring"], r["grouping"], r["scaling"], r["top_k"])
        print(f"  {i+1:2d}. {name:<30} PPL={r['perplexity']:>10,.0f}")

    # Compare with instruct if available
    instruct_file = Path("checkpoints/full_grid/full_grid_ppl.json")
    if instruct_file.exists():
        print("\n--- Base vs Instruct PPL Ranking ---")
        inst_data = json.load(open(instruct_file))
        inst_results = inst_data.get("all_results", [])
        inst_map = {}
        for r in inst_results:
            key = (r["scoring"], r["grouping"], r["scaling"], r["top_k"])
            inst_map[key] = r["perplexity"]

        inst_scoring_ppls = defaultdict(list)
        for r in inst_results:
            if r["perplexity"] < float("inf"):
                inst_scoring_ppls[r["scoring"]].append(r["perplexity"])

        print(f"\n{'Scoring':<10} {'Base avg PPL':>14} {'Instruct avg PPL':>18} {'Rank match?':>12}")
        base_ranking = sorted(scoring_ppls.keys(), key=lambda s: sum(scoring_ppls[s]) / len(scoring_ppls[s]))
        inst_ranking = sorted(inst_scoring_ppls.keys(), key=lambda s: sum(inst_scoring_ppls[s]) / len(inst_scoring_ppls[s]))
        for s in base_ranking:
            b_avg = sum(scoring_ppls[s]) / len(scoring_ppls[s])
            i_avg = sum(inst_scoring_ppls.get(s, [float("inf")])) / max(len(inst_scoring_ppls.get(s, [1])), 1)
            print(f"  {SCORE_ABBR.get(s, s):<8} {b_avg:>14,.0f} {i_avg:>18,.0f}")
        print(f"\nBase ranking:     {[SCORE_ABBR.get(s, s) for s in base_ranking]}")
        print(f"Instruct ranking: {[SCORE_ABBR.get(s, s) for s in inst_ranking]}")


if __name__ == "__main__":
    main()
