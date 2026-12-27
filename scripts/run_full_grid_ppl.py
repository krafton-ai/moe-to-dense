#!/usr/bin/env python3
"""
Full 35-combo PPL sweep: 7 scoring × 5 grouping methods.

For each combo, sweeps K ∈ {8, 16, 32, 64, 128} × scaling ∈ {uniform, proportional},
picks the best (K, scaling) by PPL, and saves the merged checkpoint.

Reuses existing PPL results from grid_results.json where available.
Outputs: full_grid_ppl.json with all 35 best configs + distillation queue.

Usage:
    CUDA_VISIBLE_DEVICES=4,5,6,7 uv run python scripts/run_full_grid_ppl.py
"""

import gc
import json
import sys
import time
from pathlib import Path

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
    compute_reap_scores,
)


OUTPUT_DIR = Path("./checkpoints/full_grid")
MERGED_DIR = OUTPUT_DIR / "merged"
SWEEP_DIR = Path("./checkpoints/merging_grid_sweep")
GRAM_PATH = Path("./checkpoints/gram_logdet/gram_matrices.pt")
GRID_RESULTS_PATH = SWEEP_DIR / "grid_results.json"

K_VALUES = [8, 16, 32, 64, 128]
SCALINGS = ["uniform", "proportional"]

# Legacy name mappings (grid_results.json uses old names)
LEGACY_SCORING = {
    "importance": "postselect_prob", "frequency": "selection_freq",
    "router_prob_all": "preselect_prob", "router_prob": "conditional_prob",
}
LEGACY_GROUPING = {
    "clustering": "weight_cluster", "router_logits": "router_cluster",
    "round_robin": "round_robin",
}
LEGACY_SCALING = {"per_group": "proportional", "uniform": "uniform"}


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    MERGED_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("Full 35-Combo PPL Sweep: 7 scoring × 5 grouping")
    print("=" * 70)

    # Load model
    print("\n[1] Loading model...")
    t0 = time.time()
    model_name = "Qwen/Qwen3-30B-A3B"
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        model_name, torch_dtype=torch.bfloat16, device_map="auto", trust_remote_code=True,
    )
    model.eval()
    print(f"  Loaded in {time.time() - t0:.1f}s")

    # Load importance scores
    print("\n[2] Loading importance scores...")
    collector = ExpertImportanceCollector(model)
    collector.load(SWEEP_DIR / "importance_scores.json")

    scoring_scores = {
        "selection_freq": collector.get_selection_freq_scores(normalize=True),
        "preselect_prob": collector.get_preselect_prob_scores(normalize=True),
        "postselect_prob": collector.get_postselect_prob_scores(normalize=True),
        "conditional_prob": collector.get_conditional_prob_scores(normalize=True),
    }

    # Load Gram matrices
    print("\n[3] Loading Gram matrices...")
    gram_collector = GramCollector(model)
    if GRAM_PATH.exists():
        gram_collector.load(GRAM_PATH)
        grams = gram_collector.get_gram_matrices()
        print(f"  Loaded Gram matrices for {len(grams)} layers")
    else:
        print("  Gram matrices not found! Collecting...")
        from datasets import load_dataset
        from torch.utils.data import DataLoader, TensorDataset
        calib = load_dataset("wikitext", "wikitext-103-raw-v1", split="train")
        texts = [e["text"] for e in calib if e.get("text") and len(e["text"].strip()) > 100][:128]
        enc = tokenizer(texts, truncation=True, max_length=2048, padding="max_length", return_tensors="pt")
        dl = DataLoader(TensorDataset(enc["input_ids"], enc["attention_mask"]), batch_size=1)

        class DictDL:
            def __init__(self, dl):
                self.dl = dl
            def __iter__(self):
                for ids, mask in self.dl:
                    yield {"input_ids": ids, "attention_mask": mask}
            def __len__(self):
                return len(self.dl)

        grams = gram_collector.collect(DictDL(dl), max_samples=128, subsample_tokens=128)
        GRAM_PATH.parent.mkdir(parents=True, exist_ok=True)
        gram_collector.save(GRAM_PATH)

    # Compute derived scores
    print("\n[4] Computing derived scores (GLD, REAP)...")
    reap_scores = compute_reap_scores(scoring_scores["conditional_prob"], grams)
    scoring_scores["reap"] = reap_scores

    # GLD scores depend on K, compute per-K (with CP as base)
    gld_scores_by_k = {}
    for k in K_VALUES:
        gld_scores_by_k[k] = compute_gram_logdet_scores(
            scoring_scores["conditional_prob"], grams, top_k=k,
        )

    # GLD with REAP as base importance (REAP+GLD)
    gld_reap_scores_by_k = {}
    for k in K_VALUES:
        gld_reap_scores_by_k[k] = compute_gram_logdet_scores(
            reap_scores, grams, top_k=k,
        )

    # Load existing PPL results
    print("\n[5] Loading existing PPL results...")
    existing_ppl = {}  # (scoring, grouping, scaling, K) → PPL
    if GRID_RESULTS_PATH.exists():
        with open(GRID_RESULTS_PATH) as f:
            grid_data = json.load(f)
        for r in grid_data.get("results", []):
            scoring = LEGACY_SCORING.get(r["scoring"], r["scoring"])
            grouping = LEGACY_GROUPING.get(r["grouping"], r["grouping"])
            scaling = LEGACY_SCALING.get(r["scaling"], r["scaling"])
            k = r["top_k"]
            ppl = r.get("perplexity", float("inf"))
            existing_ppl[(scoring, grouping, scaling, k)] = ppl
    print(f"  Loaded {len(existing_ppl)} existing PPL results")

    # Load existing GLD PPL results
    gld_results_path = Path("./checkpoints/gram_logdet/gram_logdet_results.json")
    if gld_results_path.exists():
        with open(gld_results_path) as f:
            gld_data = json.load(f)
        for r in gld_data.get("results", []):
            existing_ppl[("gram_logdet", r["grouping"], r["scaling"], r["top_k"])] = r.get("perplexity", float("inf"))
        print(f"  + {len(gld_data.get('results', []))} GLD PPL results")

    # PPL evaluation setup
    from datasets import load_dataset
    eval_dataset = load_dataset("wikitext", "wikitext-2-raw-v1", split="test")
    eval_texts = [t for t in eval_dataset["text"] if t and len(t.strip()) > 50][:128]

    def evaluate_ppl(eval_model, device="cuda:0"):
        eval_model.eval()
        total_loss = total_tokens = 0
        with torch.no_grad():
            for text in eval_texts:
                enc = tokenizer(text, truncation=True, max_length=2048, return_tensors="pt").to(device)
                if enc["input_ids"].shape[1] < 2:
                    continue
                out = eval_model(**enc, labels=enc["input_ids"])
                seq_len = enc["input_ids"].shape[1] - 1
                total_loss += out.loss.item() * seq_len
                total_tokens += seq_len
        if total_tokens == 0:
            return float("inf")
        return torch.exp(torch.tensor(total_loss / total_tokens)).item()

    # Define all 35 combos
    SCORINGS = ["selection_freq", "preselect_prob", "postselect_prob", "conditional_prob", "gram_logdet", "reap", "gld_reap"]
    GROUPINGS = ["round_robin", "weight_cluster", "router_cluster", "dominant_expert", "output_cluster"]

    print(f"\n[6] PPL sweep: {len(SCORINGS)} scoring × {len(GROUPINGS)} grouping = {len(SCORINGS)*len(GROUPINGS)} combos")
    print("=" * 70)

    all_results = []  # All PPL results
    best_per_combo = {}  # (scoring, grouping) → best result

    for scoring in SCORINGS:
        for grouping in GROUPINGS:
            combo_key = (scoring, grouping)
            combo_results = []

            for k in K_VALUES:
                for scaling in SCALINGS:
                    key = (scoring, grouping, scaling, k)

                    # Check if we already have this PPL
                    if key in existing_ppl:
                        ppl = existing_ppl[key]
                        combo_results.append({
                            "scoring": scoring, "grouping": grouping,
                            "scaling": scaling, "top_k": k,
                            "perplexity": ppl, "source": "cached",
                        })
                        continue

                    # Need to compute PPL
                    try:
                        config = MergingConfig(
                            scoring="conditional_prob" if scoring in ("gram_logdet", "reap", "gld_reap") else scoring,
                            grouping=grouping, scaling=scaling,
                            top_k=None if k == 128 else k,
                        )

                        # Select appropriate scores
                        if scoring == "gram_logdet":
                            scores = gld_scores_by_k.get(k, scoring_scores["conditional_prob"])
                        elif scoring == "gld_reap":
                            scores = gld_reap_scores_by_k[k]
                        elif scoring == "reap":
                            scores = reap_scores
                        else:
                            scores = scoring_scores[scoring]

                        merger = ExpertMerger(config=config)
                        dense = merger.merge_experts(
                            model, scores,
                            gram_matrices=grams if grouping == "output_cluster" else None,
                        )
                        dense = dense.to("cuda:0")
                        ppl = evaluate_ppl(dense)
                        del dense
                        gc.collect()
                        torch.cuda.empty_cache()

                        combo_results.append({
                            "scoring": scoring, "grouping": grouping,
                            "scaling": scaling, "top_k": k,
                            "perplexity": ppl, "source": "computed",
                        })

                    except Exception as e:
                        combo_results.append({
                            "scoring": scoring, "grouping": grouping,
                            "scaling": scaling, "top_k": k,
                            "perplexity": float("inf"), "error": str(e),
                        })

            # Pick best (K, scaling) for this combo
            valid = [r for r in combo_results if r["perplexity"] < 1e10]
            if valid:
                best = min(valid, key=lambda r: r["perplexity"])
            else:
                best = combo_results[0] if combo_results else {"scoring": scoring, "grouping": grouping, "perplexity": float("inf")}

            best_per_combo[combo_key] = best
            all_results.extend(combo_results)

            ppl_str = f"{best['perplexity']:,.0f}" if best["perplexity"] < 1e8 else "DEGRADED"
            src = best.get("source", "?")
            print(f"  {scoring:>18} × {grouping:<16} → best: K={best.get('top_k','?')}, "
                  f"{best.get('scaling','?'):>12}, PPL={ppl_str} ({src})")

    # Save all results
    with open(OUTPUT_DIR / "full_grid_ppl.json", "w") as f:
        json.dump({"all_results": all_results, "best_per_combo": {
            f"{k[0]}_{k[1]}": v for k, v in best_per_combo.items()
        }}, f, indent=2)

    # Merge and save best configs for distillation
    print(f"\n[7] Saving merged checkpoints for 35 best configs...")
    distill_queue = []

    for (scoring, grouping), best in sorted(best_per_combo.items()):
        k = best.get("top_k")
        scaling = best.get("scaling", "uniform")
        ppl = best["perplexity"]

        if ppl > 1e8:
            print(f"  SKIP {scoring}_{grouping}: DEGRADED PPL")
            continue

        config = MergingConfig(
            scoring="conditional_prob" if scoring in ("gram_logdet", "reap", "gld_reap") else scoring,
            grouping=grouping, scaling=scaling,
            top_k=None if k == 128 else k,
        )
        # Use a standardized name
        name = f"{scoring}_{grouping}"
        save_dir = MERGED_DIR / name

        # Check if already merged
        if (save_dir / "config.json").exists():
            print(f"  [CACHED] {name} (K={k}, {scaling}, PPL={ppl:,.0f})")
            distill_queue.append({"name": name, "path": str(save_dir), "ppl": ppl, "k": k, "scaling": scaling})
            continue

        print(f"  Merging {name} (K={k}, {scaling}, PPL={ppl:,.0f})...", end=" ", flush=True)

        if scoring == "gram_logdet":
            scores = gld_scores_by_k.get(k, scoring_scores["conditional_prob"])
        elif scoring == "gld_reap":
            scores = gld_reap_scores_by_k[k]
        elif scoring == "reap":
            scores = reap_scores
        else:
            scores = scoring_scores[scoring]

        try:
            merger = ExpertMerger(config=config)
            dense = merger.merge_experts(
                model, scores,
                gram_matrices=grams if grouping == "output_cluster" else None,
                output_dir=str(save_dir),
            )
            tokenizer.save_pretrained(save_dir)
            del dense
            gc.collect()
            torch.cuda.empty_cache()
            print("OK")
            distill_queue.append({"name": name, "path": str(save_dir), "ppl": ppl, "k": k, "scaling": scaling})
        except Exception as e:
            print(f"FAILED: {e}")

    # Save distillation queue
    with open(OUTPUT_DIR / "distill_queue.json", "w") as f:
        json.dump(distill_queue, f, indent=2)

    # Check which already have distillation results
    existing_distilled = set()
    grid_v1 = Path("./checkpoints/distilled/grid_v1")
    if grid_v1.exists():
        for d in grid_v1.iterdir():
            if (d / "eval_results" / "benchmark_results.json").exists():
                existing_distilled.add(d.name)

    need_distill = []
    for item in distill_queue:
        # Check if this combo was already distilled under old naming
        name = item["name"]
        # Map to old grid names for matching
        scoring_short = {"selection_freq": "sf", "preselect_prob": "pp", "postselect_prob": "ps",
                         "conditional_prob": "cp"}.get(name.split("_")[0] + "_" + name.split("_")[1],
                         name.split("_")[0])
        # Simple check: look for matching eval results
        matched = False
        for old_name in existing_distilled:
            if old_name.startswith(scoring_short.replace("selection_freq", "sf").replace("preselect_prob", "pp").replace("postselect_prob", "ps").replace("conditional_prob", "cp")):
                # Check if grouping matches
                old_grouping = old_name.split("_")[1] if len(old_name.split("_")) > 1 else ""
                new_grouping_short = {"round_robin": "rr", "weight_cluster": "wc", "router_cluster": "rc"}.get(
                    item["name"].split("_", 2)[-1].rsplit("_", 0)[0] if "_" in item["name"] else "", "")
                # This matching is complex, just check directly
                pass
        need_distill.append(item)

    print(f"\n[8] Distillation queue: {len(distill_queue)} total, {len(need_distill)} need distillation")

    # Print summary
    print(f"\n{'=' * 70}")
    print("FULL GRID SUMMARY")
    print(f"{'=' * 70}")
    print(f"{'Scoring':<18} {'Grouping':<16} {'K':>3} {'Scaling':<12} {'PPL':>10}")
    print("-" * 65)
    for (scoring, grouping), best in sorted(best_per_combo.items(), key=lambda x: x[1].get("perplexity", 1e20)):
        ppl = best["perplexity"]
        ppl_str = f"{ppl:,.0f}" if ppl < 1e8 else "DEGRADED"
        print(f"{scoring:<18} {grouping:<16} {best.get('top_k', '?'):>3} {best.get('scaling', '?'):<12} {ppl_str:>10}")

    print(f"\nResults saved to: {OUTPUT_DIR / 'full_grid_ppl.json'}")
    print(f"Distill queue: {OUTPUT_DIR / 'distill_queue.json'}")
    print(f"Merged checkpoints: {MERGED_DIR}")


if __name__ == "__main__":
    main()
