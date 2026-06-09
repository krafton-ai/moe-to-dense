#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
MoE Merging Strategy Ablation Study

Two modes:
1. Legacy mode: Tests hardcoded MergeStrategy enum values
2. Grid sweep mode (--grid-sweep): Parameterized 2×2×2 grid over
   (scoring × grouping × scaling) × K values. Each combination merges experts
   and evaluates WikiText-2 PPL. Supports resume via incremental JSON saving.

Grid sweep dimensions:
- Scoring: selection_freq | preselect_prob | postselect_prob | conditional_prob
- Grouping: round_robin | weight_cluster | router_cluster
- Scaling: uniform (1/G) | proportional (by routing mass)
- Top-K: 8, 16, 32, 64, 128 (number of experts to use)

Usage:
    # Full grid sweep (40 configs)
    python run_merging_ablation.py --grid-sweep --model Qwen/Qwen3-30B-A3B

    # Specific subset
    python run_merging_ablation.py --grid-sweep --scoring router_prob --top-k 8 16 32

    # Legacy mode (all hardcoded strategies)
    python run_merging_ablation.py --model Qwen/Qwen3-30B-A3B
"""

import argparse
import gc
import json
import sys
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

import torch
from tqdm import tqdm

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from modules import (
    EvaluationSuite,
    ExpertImportanceCollector,
    ExpertMerger,
    MergeStrategy,
    MergingConfig,
)


@dataclass
class ExperimentResult:
    """Result from a single merging experiment."""

    strategy: str
    params: int
    perplexity: float
    winogrande_acc: float | None = None  # 5-shot accuracy (Minitron primary metric)
    hellaswag_acc: float | None = None  # 10-shot accuracy
    eval_samples: int = 0
    output_dir: str = ""
    timestamp: str = ""


@dataclass
class AblationResults:
    """Results from the full ablation study."""

    source_model: str
    calibration_samples: int
    calibration_dataset: str
    eval_dataset: str
    results: list[ExperimentResult]
    best_strategy: str
    best_perplexity: float
    best_winogrande_strategy: str | None = None
    best_winogrande_acc: float | None = None


def run_ablation(
    model_name: str,
    output_dir: str,
    calibration_samples: int = 512,
    strategies: list[str] | None = None,
    seq_length: int = 2048,
    eval_samples: int | None = None,
    dtype: str = "bfloat16",
    device_map: str = "auto",
    run_downstream: bool = False,
    downstream_limit: int | None = None,
):
    """
    Run the merging strategy ablation study.

    Args:
        model_name: HuggingFace model name or path.
        output_dir: Base output directory for all experiments.
        calibration_samples: Number of samples for importance collection.
        strategies: List of strategy names to test (default: all).
        seq_length: Sequence length for calibration/evaluation.
        eval_samples: Number of samples for perplexity evaluation.
        dtype: Model dtype.
        device_map: Device mapping.
        run_downstream: Run downstream benchmarks (Winogrande 5-shot, HellaSwag 10-shot).
        downstream_limit: Limit samples for downstream evaluation (None = full).
    """
    from datasets import load_dataset
    from torch.utils.data import DataLoader
    from transformers import AutoModelForCausalLM, AutoTokenizer

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Default: test all strategies
    if strategies is None:
        strategies = [s.value for s in MergeStrategy]

    # Determine dtype
    dtype_map = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}
    torch_dtype = dtype_map.get(dtype, torch.bfloat16)

    # Results collection
    results: list[ExperimentResult] = []

    print("=" * 60)
    print("MoE Merging Strategy Ablation Study (Grouped Concatenation)")
    print("=" * 60)
    print(f"Source model: {model_name}")
    print(f"Output directory: {output_dir}")
    print(f"Calibration samples: {calibration_samples}")
    print(f"Strategies to test: {strategies}")
    print("=" * 60)

    # =========================================================================
    # Step 1: Load MoE model and collect importance scores
    # =========================================================================
    print("\n[Step 1/3] Loading MoE model...")
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch_dtype,
        device_map=device_map,
        trust_remote_code=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Get model info
    moe_params = sum(p.numel() for p in model.parameters())
    print(f"MoE model loaded: {moe_params:,} parameters")

    # Check which score types we need
    strategies_enum = []
    for s in strategies:
        try:
            strategies_enum.append(MergeStrategy(s))
        except ValueError:
            pass
    needs_router_prob = any(
        ExpertMerger.get_required_score_type(s) == "conditional_prob"
        for s in strategies_enum
    )

    # Check if importance scores already exist
    importance_path = output_dir / "importance_scores.json"

    if importance_path.exists():
        print(f"\nLoading existing importance scores from {importance_path}")
        collector = ExpertImportanceCollector(model)
        collector.load(importance_path)
        importance_scores = collector.get_importance_scores(normalize=True)
    else:
        print("\n[Step 1/3] Collecting expert importance scores...")

        # Prepare calibration dataloader
        print("Loading calibration dataset (WikiText-103)...")
        dataset = load_dataset("wikitext", "wikitext-103-raw-v1", split="train")

        def tokenize(examples):
            return tokenizer(
                examples["text"],
                truncation=True,
                max_length=seq_length,
                padding="max_length",
                return_tensors="pt",
            )

        dataset = dataset.filter(lambda x: len(x["text"]) > 100)  # Filter empty/short texts
        dataset = dataset.select(range(min(calibration_samples, len(dataset))))
        dataset = dataset.map(tokenize, batched=True, remove_columns=["text"])
        dataset.set_format("torch")

        dataloader = DataLoader(dataset, batch_size=1, shuffle=False)

        # Collect importance
        collector = ExpertImportanceCollector(model)
        importance_scores = collector.collect(
            dataloader,
            max_samples=calibration_samples,
            show_progress=True,
        )

        # Save importance scores
        collector.save(importance_path)
        print(f"Importance scores saved to {importance_path}")

    # Compute router-probability scores if needed
    router_prob_scores = None
    if needs_router_prob:
        router_prob_scores = collector.get_routing_prob_scores(normalize=True)
        print("\nRouter-probability scores computed for A1/A3 strategies.")

    # Print importance summary
    print("\nExpert importance summary (top 5 per layer):")
    for layer_idx in list(importance_scores.keys())[:3]:  # Show first 3 layers
        scores = importance_scores[layer_idx]
        top_experts = torch.topk(scores, min(5, len(scores)))
        print(f"  Layer {layer_idx}: experts {top_experts.indices.tolist()} "
              f"(scores: {[f'{s:.3f}' for s in top_experts.values.tolist()]})")
    print("  ...")

    # =========================================================================
    # Step 2: Run each merging strategy
    # =========================================================================
    print("\n" + "=" * 60)
    print("[Step 2/3] Running merging strategies...")
    print("=" * 60)

    for strategy_name in strategies:
        print(f"\n--- Strategy: {strategy_name} ---")

        # Convert string to enum
        try:
            strategy = MergeStrategy(strategy_name)
        except ValueError:
            print(f"Unknown strategy: {strategy_name}, skipping...")
            continue

        exp_output_dir = output_dir / strategy_name

        # Check if already completed
        eval_results_path = exp_output_dir / "eval_results.json"
        if eval_results_path.exists():
            print(f"Experiment already completed, loading results...")
            with open(eval_results_path) as f:
                saved_result = json.load(f)
            results.append(ExperimentResult(**saved_result))
            continue

        # Create merger and merge
        print(f"Merging experts with strategy: {strategy.value}")

        # Select appropriate scores based on strategy
        score_type = ExpertMerger.get_required_score_type(strategy)
        if score_type == "conditional_prob" and router_prob_scores is not None:
            scores_to_use = router_prob_scores
            print(f"  Using conditional_prob scores (post-selection conditional avg)")
        else:
            scores_to_use = importance_scores
            print(f"  Using postselect_prob scores (post-selection avg)")

        merger = ExpertMerger(strategy=strategy)

        try:
            dense_model = merger.merge_experts(
                model,
                scores_to_use,
                output_dir=exp_output_dir,
                tie_embeddings=False,
            )
        except Exception as e:
            print(f"ERROR: Failed to merge - {e}")
            import traceback
            traceback.print_exc()
            continue

        dense_params = sum(p.numel() for p in dense_model.parameters())
        print(f"Dense model created: {dense_params:,} parameters "
              f"({dense_params/moe_params:.1%} of MoE)")

        # Move dense model to GPU for evaluation
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        dense_model = dense_model.to(device)

        # Evaluate perplexity
        print("Evaluating perplexity on WikiText-2...")
        evaluator = EvaluationSuite(model=dense_model, tokenizer=tokenizer, device=device)

        try:
            eval_result = evaluator.evaluate_perplexity(
                dataset_name="wikitext",
                dataset_config="wikitext-2-raw-v1",
                split="test",
                max_samples=eval_samples,
                seq_length=seq_length,
            )
            perplexity = eval_result.value
            eval_samples_used = eval_result.num_samples
        except Exception as e:
            print(f"ERROR: Evaluation failed - {e}")
            import traceback
            traceback.print_exc()
            perplexity = float("inf")
            eval_samples_used = 0

        print(f"Perplexity: {perplexity:.2f}")

        # Run downstream benchmarks if requested
        winogrande_acc = None
        hellaswag_acc = None

        if run_downstream:
            print("\nRunning downstream benchmarks (Minitron-style)...")
            try:
                # Winogrande 5-shot (primary metric per Minitron paper)
                print("  Winogrande (5-shot)...")
                wino_result = evaluator.evaluate_winogrande(
                    num_fewshot=5,
                    limit=downstream_limit,
                )
                winogrande_acc = wino_result.value
                print(f"  Winogrande accuracy: {winogrande_acc:.2%}")

                # HellaSwag 10-shot
                print("  HellaSwag (10-shot)...")
                hella_result = evaluator.evaluate_lm_eval(
                    tasks=["hellaswag"],
                    num_fewshot={"hellaswag": 10},
                    limit=downstream_limit,
                )
                if hella_result and "hellaswag" in hella_result:
                    hellaswag_acc = hella_result["hellaswag"].value
                    print(f"  HellaSwag accuracy: {hellaswag_acc:.2%}")

            except Exception as e:
                print(f"WARNING: Downstream evaluation failed - {e}")
                import traceback
                traceback.print_exc()

        # Save result
        result = ExperimentResult(
            strategy=strategy.value,
            params=dense_params,
            perplexity=perplexity,
            winogrande_acc=winogrande_acc,
            hellaswag_acc=hellaswag_acc,
            eval_samples=eval_samples_used,
            output_dir=str(exp_output_dir),
            timestamp=datetime.now().isoformat(),
        )
        results.append(result)

        # Save individual result
        exp_output_dir.mkdir(parents=True, exist_ok=True)
        with open(eval_results_path, "w") as f:
            json.dump(asdict(result), f, indent=2)

        # Clean up dense model to free memory
        del dense_model
        del evaluator
        gc.collect()
        torch.cuda.empty_cache()

    # =========================================================================
    # Step 3: Compare results
    # =========================================================================
    print("\n" + "=" * 60)
    print("[Step 3/3] Comparison Results")
    print("=" * 60)

    if not results:
        print("No results to compare!")
        return None

    # Sort by perplexity
    sorted_results = sorted(results, key=lambda x: x.perplexity)

    # Find best by perplexity
    best = sorted_results[0]
    best_strategy = best.strategy

    # Find best by Winogrande (if available)
    results_with_wino = [r for r in results if r.winogrande_acc is not None]
    best_winogrande_strategy = None
    best_winogrande_acc = None
    if results_with_wino:
        best_wino = max(results_with_wino, key=lambda x: x.winogrande_acc)
        best_winogrande_strategy = best_wino.strategy
        best_winogrande_acc = best_wino.winogrande_acc

    # Check if we have downstream results
    has_downstream = any(r.winogrande_acc is not None for r in results)

    # Print comparison table
    if has_downstream:
        print("\n" + "-" * 100)
        print(f"{'Strategy':<35} {'Params':>12} {'PPL':>10} {'Wino(5)':>10} {'Hella(10)':>10} {'Rank':>6}")
        print("-" * 100)

        for rank, result in enumerate(sorted_results, 1):
            marker = " *" if rank == 1 else ""
            wino_str = f"{result.winogrande_acc:.2%}" if result.winogrande_acc else "N/A"
            hella_str = f"{result.hellaswag_acc:.2%}" if result.hellaswag_acc else "N/A"
            print(f"{result.strategy:<35} {result.params:>12,} {result.perplexity:>10.1f} "
                  f"{wino_str:>10} {hella_str:>10} {rank:>6}{marker}")

        print("-" * 100)
    else:
        print("\n" + "-" * 70)
        print(f"{'Strategy':<35} {'Params':>14} {'Perplexity':>12} {'Rank':>6}")
        print("-" * 70)

        for rank, result in enumerate(sorted_results, 1):
            marker = " *" if rank == 1 else ""
            print(f"{result.strategy:<35} {result.params:>14,} {result.perplexity:>12.2f} {rank:>6}{marker}")

        print("-" * 70)

    print(f"\n* Best by perplexity: {best_strategy} (PPL: {best.perplexity:.2f})")
    if best_winogrande_strategy:
        print(f"* Best by Winogrande: {best_winogrande_strategy} (acc: {best_winogrande_acc:.2%})")

    # Calculate relative differences
    print("\nRelative to best (perplexity):")
    for result in sorted_results:
        if best.perplexity > 0 and best.perplexity != float("inf"):
            diff = ((result.perplexity - best.perplexity) / best.perplexity) * 100
            print(f"  {result.strategy}: +{diff:.1f}%")
        else:
            print(f"  {result.strategy}: N/A")

    # Save final comparison
    ablation_results = AblationResults(
        source_model=model_name,
        calibration_samples=calibration_samples,
        calibration_dataset="wikitext-103-raw-v1",
        eval_dataset="wikitext-2-raw-v1",
        results=results,
        best_strategy=best_strategy,
        best_perplexity=best.perplexity,
        best_winogrande_strategy=best_winogrande_strategy,
        best_winogrande_acc=best_winogrande_acc,
    )

    comparison_path = output_dir / "comparison_results.json"
    with open(comparison_path, "w") as f:
        json.dump(
            {
                "source_model": ablation_results.source_model,
                "calibration_samples": ablation_results.calibration_samples,
                "calibration_dataset": ablation_results.calibration_dataset,
                "eval_dataset": ablation_results.eval_dataset,
                "best_strategy": ablation_results.best_strategy,
                "best_perplexity": ablation_results.best_perplexity,
                "best_winogrande_strategy": ablation_results.best_winogrande_strategy,
                "best_winogrande_acc": ablation_results.best_winogrande_acc,
                "results": [asdict(r) for r in ablation_results.results],
            },
            f,
            indent=2,
        )

    print(f"\nResults saved to: {comparison_path}")
    print(f"All model checkpoints saved in: {output_dir}/")

    return ablation_results


def run_grid_sweep(
    model_name: str,
    output_dir: str,
    calibration_samples: int = 512,
    scoring_values: list[str] | None = None,
    grouping_values: list[str] | None = None,
    scaling_values: list[str] | None = None,
    top_k_values: list[int] | None = None,
    seq_length: int = 2048,
    eval_samples: int | None = None,
    dtype: str = "bfloat16",
    device_map: str = "auto",
    save_checkpoints: bool = True,
    include_residual: bool = False,
    unmerged_top: int = 0,
):
    """
    Run a full grid sweep over merging configurations.

    For each combination of (scoring, grouping, scaling, top_k), merge experts
    and evaluate PPL. Results saved to a single JSON with all combinations.

    Args:
        model_name: HuggingFace model name or path.
        output_dir: Base output directory.
        calibration_samples: Number of calibration samples.
        scoring_values: Scoring methods to sweep.
        grouping_values: Grouping methods to sweep.
        scaling_values: Scaling methods to sweep.
        top_k_values: Top-K values to sweep. Use 0 for all experts.
        seq_length: Sequence length.
        eval_samples: Number of eval samples.
        dtype: Model dtype.
        device_map: Device mapping.
        save_checkpoints: Whether to save merged model checkpoints.
    """
    from datasets import load_dataset
    from torch.utils.data import DataLoader
    from transformers import AutoModelForCausalLM, AutoTokenizer

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Parse top_k: 0 means all experts (None)
    parsed_top_k = []
    for k in (top_k_values or [8, 16, 32, 64, 128]):
        parsed_top_k.append(None if k == 0 else k)

    # Filter top_k: include_residual requires top_k to be set
    if include_residual:
        parsed_top_k = [k for k in parsed_top_k if k is not None]

    # Generate grid
    configs = MergingConfig.generate_grid(
        scoring_values=scoring_values,
        grouping_values=grouping_values,
        scaling_values=scaling_values,
        top_k_values=parsed_top_k,
    )

    # Apply merging innovations to all configs
    if include_residual or unmerged_top > 0:
        updated = []
        for c in configs:
            updated.append(MergingConfig(
                scoring=c.scoring, grouping=c.grouping, scaling=c.scaling,
                top_k=c.top_k, include_residual=include_residual,
                unmerged_top=unmerged_top,
            ))
        configs = updated

    # Determine dtype
    dtype_map = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}
    torch_dtype = dtype_map.get(dtype, torch.bfloat16)

    print("=" * 70)
    print("MoE Merging Grid Sweep")
    print("=" * 70)
    print(f"Source model: {model_name}")
    print(f"Output directory: {output_dir}")
    print(f"Total configurations: {len(configs)}")
    print(f"Scoring: {scoring_values or list(MergingConfig.VALID_SCORING)}")
    print(f"Grouping: {grouping_values or list(MergingConfig.VALID_GROUPING)}")
    print(f"Scaling: {scaling_values or list(MergingConfig.VALID_SCALING)}")
    print(f"Top-K: {top_k_values or [8, 16, 32, 64, 128]}")
    if include_residual:
        print(f"Include residual: {include_residual}")
    if unmerged_top > 0:
        print(f"Unmerged top: {unmerged_top}")
    print("=" * 70)

    # Load model
    print("\n[1/3] Loading MoE model...")
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch_dtype,
        device_map=device_map,
        trust_remote_code=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    moe_params = sum(p.numel() for p in model.parameters())
    print(f"MoE model loaded: {moe_params:,} parameters")

    # Collect or load importance scores
    importance_path = output_dir / "importance_scores.json"

    if importance_path.exists():
        print(f"\nLoading existing importance scores from {importance_path}")
        collector = ExpertImportanceCollector(model)
        collector.load(importance_path)
    else:
        print("\n[1/3] Collecting expert importance scores...")
        dataset = load_dataset("wikitext", "wikitext-103-raw-v1", split="train")

        def tokenize(examples):
            return tokenizer(
                examples["text"],
                truncation=True,
                max_length=seq_length,
                padding="max_length",
                return_tensors="pt",
            )

        dataset = dataset.filter(lambda x: len(x["text"]) > 100)
        dataset = dataset.select(range(min(calibration_samples, len(dataset))))
        dataset = dataset.map(tokenize, batched=True, remove_columns=["text"])
        dataset.set_format("torch")
        dataloader = DataLoader(dataset, batch_size=1, shuffle=False)

        collector = ExpertImportanceCollector(model)
        collector.collect(dataloader, max_samples=calibration_samples, show_progress=True)
        collector.save(importance_path)
        print(f"Importance scores saved to {importance_path}")

    # Get all score types
    importance_scores = collector.get_importance_scores(normalize=True)
    router_prob_scores = collector.get_routing_prob_scores(normalize=True)
    frequency_scores = collector.get_frequency_scores(normalize=True)
    router_prob_all_scores = collector.get_routing_prob_all_scores(normalize=True)

    # Run grid sweep
    print("\n" + "=" * 70)
    print("[2/3] Running grid sweep...")
    print("=" * 70)

    results = []
    results_path = output_dir / "grid_results.json"

    # Load existing results for resume support
    existing_results = {}
    other_results = []  # Results from previous runs not in current grid
    if results_path.exists():
        with open(results_path) as f:
            data = json.load(f)
            for r in data.get("results", []):
                existing_results[r["config_name"]] = r

    # Identify config names in the current grid
    current_config_names = {c.name for c in configs}

    # Preserve results from previous runs that are not in the current grid
    for name, r in existing_results.items():
        if name not in current_config_names:
            other_results.append(r)

    for i, config in enumerate(configs):
        config_name = config.name
        print(f"\n[{i+1}/{len(configs)}] {config_name}")

        # Check if already done
        if config_name in existing_results:
            print(f"  Already completed: PPL={existing_results[config_name]['perplexity']:.1f}")
            results.append(existing_results[config_name])
            continue

        exp_output_dir = output_dir / config_name

        # Select scores based on scoring method
        score_map = {
            "postselect_prob": importance_scores,
            "selection_freq": frequency_scores,
            "preselect_prob": router_prob_all_scores,
            "conditional_prob": router_prob_scores,
            # Legacy aliases
            "importance": importance_scores,
            "frequency": frequency_scores,
            "router_prob_all": router_prob_all_scores,
            "router_prob": router_prob_scores,
        }
        scores = score_map[config.scoring]

        # Merge
        merger = ExpertMerger(config=config)
        try:
            dense_model = merger.merge_experts(
                model,
                scores,
                output_dir=exp_output_dir if save_checkpoints else None,
                tie_embeddings=False,
            )
        except Exception as e:
            print(f"  ERROR: {e}")
            import traceback
            traceback.print_exc()
            continue

        dense_params = sum(p.numel() for p in dense_model.parameters())

        # Evaluate PPL
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        dense_model = dense_model.to(device)

        evaluator = EvaluationSuite(model=dense_model, tokenizer=tokenizer, device=device)
        try:
            eval_result = evaluator.evaluate_perplexity(
                dataset_name="wikitext",
                dataset_config="wikitext-2-raw-v1",
                split="test",
                max_samples=eval_samples,
                seq_length=seq_length,
            )
            perplexity = eval_result.value
            eval_samples_used = eval_result.num_samples
        except Exception as e:
            print(f"  ERROR in eval: {e}")
            perplexity = float("inf")
            eval_samples_used = 0

        print(f"  PPL={perplexity:.1f}  params={dense_params:,}")

        result = {
            "config_name": config_name,
            "scoring": config.scoring,
            "grouping": config.grouping,
            "scaling": config.scaling,
            "top_k": config.top_k,
            "params": dense_params,
            "perplexity": perplexity,
            "eval_samples": eval_samples_used,
            "output_dir": str(exp_output_dir) if save_checkpoints else "",
            "timestamp": datetime.now().isoformat(),
        }
        results.append(result)

        # Save incrementally (merge with results from other scoring methods)
        _save_grid_results(results + other_results, output_dir, model_name, calibration_samples, results_path)

        # Cleanup
        del dense_model, evaluator
        gc.collect()
        torch.cuda.empty_cache()

    # Final save and summary (merge with results from other scoring methods)
    _save_grid_results(results + other_results, output_dir, model_name, calibration_samples, results_path)

    # Print summary table
    print("\n" + "=" * 70)
    print("[3/3] Grid Sweep Results")
    print("=" * 70)
    _print_grid_summary(results)

    return results


def _save_grid_results(results, output_dir, model_name, calibration_samples, results_path):
    """Save grid results to JSON."""
    # Find best per config (scoring × grouping × scaling)
    best_per_config = {}
    for r in results:
        key = f"{r['scoring']}_{r['grouping']}_{r['scaling']}"
        if key not in best_per_config or r["perplexity"] < best_per_config[key]["perplexity"]:
            best_per_config[key] = r

    with open(results_path, "w") as f:
        json.dump({
            "source_model": model_name,
            "calibration_samples": calibration_samples,
            "calibration_dataset": "wikitext-103-raw-v1",
            "eval_dataset": "wikitext-2-raw-v1",
            "total_configs": len(results),
            "best_overall": min(results, key=lambda x: x["perplexity"])["config_name"] if results else None,
            "best_per_config": {k: {"config_name": v["config_name"], "perplexity": v["perplexity"], "top_k": v["top_k"]}
                                for k, v in best_per_config.items()},
            "results": results,
        }, f, indent=2)


def _print_grid_summary(results):
    """Print a summary table of grid sweep results."""
    if not results:
        print("No results.")
        return

    # Group by config (scoring × grouping × scaling)
    from collections import defaultdict
    config_results = defaultdict(dict)
    for r in results:
        key = f"{r['scoring']}_{r['grouping']}_{r['scaling']}"
        k_label = f"K={r['top_k']}" if r['top_k'] else "K=all"
        config_results[key][k_label] = r["perplexity"]

    # Print grid
    k_labels = ["K=8", "K=16", "K=32", "K=64", "K=128"]
    print(f"\n{'Config':<30} " + " ".join(f"{k:>10}" for k in k_labels) + f"  {'Best K':>8} {'Best PPL':>10}")
    print("-" * (30 + 10 * len(k_labels) + 22))

    for key in sorted(config_results.keys()):
        row_data = config_results[key]
        values = []
        best_ppl = float("inf")
        best_k = ""
        for k in k_labels:
            if k in row_data:
                ppl = row_data[k]
                values.append(f"{ppl:>10.0f}")
                if ppl < best_ppl:
                    best_ppl = ppl
                    best_k = k
            else:
                values.append(f"{'—':>10}")
        print(f"{key:<30} " + " ".join(values) + f"  {best_k:>8} {best_ppl:>10.0f}")

    # Overall best
    best = min(results, key=lambda x: x["perplexity"])
    print(f"\nBest overall: {best['config_name']} — PPL={best['perplexity']:.1f}")


def main():
    parser = argparse.ArgumentParser(
        description="MoE Merging Strategy Ablation Study",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Modes:
  Legacy mode (default):
    Run specific hardcoded strategies from the MergeStrategy enum.

  Grid sweep mode (--grid-sweep):
    Run a parameterized 2×2×2 grid over (scoring × grouping × scaling) × K values.
    Each combination merges experts and evaluates WikiText-2 PPL.

Examples:
    # Legacy: run all hardcoded strategies
    python run_merging_ablation.py --model Qwen/Qwen3-30B-A3B

    # Grid sweep: full 2×2×2 × 5K = 40 configs
    python run_merging_ablation.py --grid-sweep --model Qwen/Qwen3-30B-A3B

    # Grid sweep: specific scoring/grouping only
    python run_merging_ablation.py --grid-sweep \\
        --scoring router_prob --grouping clustering --top-k 8 16 32

    # Grid sweep: no checkpoint saving (PPL only)
    python run_merging_ablation.py --grid-sweep --no-save-checkpoints
        """,
    )

    # Common arguments
    parser.add_argument(
        "--model",
        type=str,
        default="Qwen/Qwen3-30B-A3B",
        help="HuggingFace model name or path",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="./checkpoints/merging_ablation",
        help="Output directory for experiments",
    )
    parser.add_argument(
        "--calibration-samples",
        type=int,
        default=512,
        help="Number of calibration samples for importance collection",
    )
    parser.add_argument(
        "--seq-length",
        type=int,
        default=2048,
        help="Sequence length for calibration and evaluation",
    )
    parser.add_argument(
        "--eval-samples",
        type=int,
        default=None,
        help="Number of samples for perplexity evaluation (default: all)",
    )
    parser.add_argument(
        "--dtype",
        type=str,
        default="bfloat16",
        choices=["bfloat16", "float16", "float32"],
        help="Model dtype",
    )
    parser.add_argument(
        "--device-map",
        type=str,
        default="auto",
        help="Device mapping for model loading",
    )

    # Grid sweep arguments
    parser.add_argument(
        "--grid-sweep",
        action="store_true",
        help="Run parameterized grid sweep instead of legacy strategies",
    )
    parser.add_argument(
        "--scoring",
        type=str,
        nargs="+",
        default=None,
        help="Scoring methods for grid sweep (default: importance router_prob)",
    )
    parser.add_argument(
        "--grouping",
        type=str,
        nargs="+",
        default=None,
        help="Grouping methods for grid sweep (default: round_robin clustering)",
    )
    parser.add_argument(
        "--scaling",
        type=str,
        nargs="+",
        default=None,
        help="Scaling methods for grid sweep (default: uniform proportional)",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        nargs="+",
        default=None,
        help="Top-K values for grid sweep (default: 8 16 32 64 128). Use 0 for all experts.",
    )
    parser.add_argument(
        "--no-save-checkpoints",
        action="store_true",
        help="Skip saving merged model checkpoints (PPL evaluation only)",
    )
    parser.add_argument(
        "--include-residual",
        action="store_true",
        help="Include unchosen experts as a residual group (merging innovation)",
    )
    parser.add_argument(
        "--unmerged-top",
        type=int,
        default=0,
        help="Number of top experts to keep unmerged in their own groups (default: 0)",
    )

    # Legacy mode arguments
    parser.add_argument(
        "--strategies",
        type=str,
        nargs="+",
        default=None,
        help="[Legacy] Strategies to test (default: all). Options: " +
             ", ".join(s.value for s in MergeStrategy),
    )
    parser.add_argument(
        "--run-downstream",
        action="store_true",
        help="[Legacy] Run downstream benchmarks (Winogrande 5-shot, HellaSwag 10-shot)",
    )
    parser.add_argument(
        "--downstream-limit",
        type=int,
        default=None,
        help="[Legacy] Limit samples for downstream evaluation (default: full dataset)",
    )

    args = parser.parse_args()

    if args.grid_sweep:
        run_grid_sweep(
            model_name=args.model,
            output_dir=args.output_dir,
            calibration_samples=args.calibration_samples,
            scoring_values=args.scoring,
            grouping_values=args.grouping,
            scaling_values=args.scaling,
            top_k_values=args.top_k,
            seq_length=args.seq_length,
            eval_samples=args.eval_samples,
            dtype=args.dtype,
            device_map=args.device_map,
            save_checkpoints=not args.no_save_checkpoints,
            include_residual=args.include_residual,
            unmerged_top=args.unmerged_top,
        )
    else:
        run_ablation(
            model_name=args.model,
            output_dir=args.output_dir,
            calibration_samples=args.calibration_samples,
            strategies=args.strategies,
            seq_length=args.seq_length,
            eval_samples=args.eval_samples,
            dtype=args.dtype,
            device_map=args.device_map,
            run_downstream=args.run_downstream,
            downstream_limit=args.downstream_limit,
        )


if __name__ == "__main__":
    main()
