#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
Dense-to-Dense (D2D) Pruning Baseline.

Prunes a large dense model (e.g. Qwen3-32B) to a small dense model matching the
MoE student architecture, following the Minitron methodology:
  1. Load source model
  2. Collect activation-based importance scores on calibration data
  3. One-shot structured pruning (width + depth)
  4. Save pruned model as HF checkpoint
  5. (Optional) Evaluate perplexity on WikiText-2

Usage:
    # Full pipeline
    uv run python scripts/run_d2d_baseline.py \
        --source-model Qwen/Qwen3-32B \
        --target-hidden-size 2048 \
        --target-intermediate-size 6144 \
        --target-num-heads 32 \
        --target-num-kv-heads 4 \
        --target-num-layers 48 \
        --output-dir ./checkpoints/d2d_pruned/student_match \
        --calibration-samples 1024 \
        --eval-ppl

    # Post-pruning distillation (reuses existing pipeline):
    deepspeed --num_gpus=4 scripts/run_distillation.py \
        --teacher Qwen/Qwen3-32B \
        --student ./checkpoints/d2d_pruned/student_match \
        --output-dir ./checkpoints/distilled/d2d_student_match \
        --deepspeed configs/ds_zero2_config.json \
        --max-steps 200
"""

import argparse
import sys
import time
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(
        description="Dense-to-Dense pruning baseline (Minitron methodology)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    # Source model
    parser.add_argument(
        "--source-model", type=str, default="Qwen/Qwen3-32B",
        help="Source model to prune (default: Qwen/Qwen3-32B)",
    )

    # Target architecture
    parser.add_argument("--target-hidden-size", type=int, default=2048)
    parser.add_argument("--target-intermediate-size", type=int, default=6144)
    parser.add_argument("--target-num-heads", type=int, default=32)
    parser.add_argument("--target-num-kv-heads", type=int, default=4)
    parser.add_argument("--target-num-layers", type=int, default=48)

    # Calibration
    parser.add_argument(
        "--calibration-samples", type=int, default=1024,
        help="Number of calibration samples for importance scoring",
    )
    parser.add_argument(
        "--calibration-seq-length", type=int, default=2048,
        help="Sequence length for calibration samples",
    )
    parser.add_argument(
        "--calibration-dataset", type=str, default="wikitext",
        help="Calibration dataset (default: wikitext)",
    )
    parser.add_argument(
        "--calibration-dataset-config", type=str, default="wikitext-103-raw-v1",
        help="Calibration dataset config (default: wikitext-103-raw-v1)",
    )

    # Depth pruning
    parser.add_argument(
        "--no-contiguous-block", action="store_true",
        help="Disable contiguous block removal for depth pruning",
    )

    # Importance scores
    parser.add_argument(
        "--scores-path", type=str, default=None,
        help="Path to pre-computed importance scores JSON. If exists, skip collection.",
    )

    # Output
    parser.add_argument(
        "--output-dir", type=str, default="./checkpoints/d2d_pruned/student_match",
        help="Output directory for pruned model",
    )

    # Evaluation
    parser.add_argument(
        "--eval-ppl", action="store_true",
        help="Evaluate perplexity on WikiText-2 after pruning",
    )
    parser.add_argument(
        "--eval-samples", type=int, default=256,
        help="Number of samples for PPL evaluation",
    )

    args = parser.parse_args()

    # Delayed imports for faster --help
    import torch
    from datasets import load_dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer

    # Add project root to path so we can import modules
    project_dir = Path(__file__).resolve().parent.parent
    if str(project_dir) not in sys.path:
        sys.path.insert(0, str(project_dir))

    from modules.dense_pruner import (
        D2DPruningConfig,
        DenseImportanceCollector,
        DenseImportanceScores,
        DensePruner,
    )

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Determine scores path
    scores_path = Path(args.scores_path) if args.scores_path else output_dir / "importance_scores.json"

    config = D2DPruningConfig(
        source_model=args.source_model,
        target_hidden_size=args.target_hidden_size,
        target_intermediate_size=args.target_intermediate_size,
        target_num_attention_heads=args.target_num_heads,
        target_num_kv_heads=args.target_num_kv_heads,
        target_num_layers=args.target_num_layers,
        calibration_samples=args.calibration_samples,
        calibration_seq_length=args.calibration_seq_length,
        contiguous_block_removal=not args.no_contiguous_block,
        output_dir=args.output_dir,
    )

    print("=" * 60)
    print("Dense-to-Dense (D2D) Pruning Baseline")
    print("=" * 60)
    print(f"Source: {args.source_model}")
    print(f"Target: h={config.target_hidden_size}, ff={config.target_intermediate_size}, "
          f"L={config.target_num_layers}, nh={config.target_num_attention_heads}, "
          f"nkv={config.target_num_kv_heads}")
    print(f"Output: {output_dir}")
    print(f"Scores: {scores_path}")
    print("=" * 60)

    # ================================================================
    # Stage 1: Load source model
    # ================================================================
    print("\n[Stage 1/5] Loading source model...")
    t0 = time.time()

    tokenizer = AutoTokenizer.from_pretrained(
        args.source_model, trust_remote_code=True,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        args.source_model,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
    )
    model.eval()

    src_params = sum(p.numel() for p in model.parameters())
    print(f"  Loaded in {time.time() - t0:.1f}s — {src_params:,} parameters")

    # ================================================================
    # Stage 2: Collect importance scores
    # ================================================================
    if scores_path.exists():
        print(f"\n[Stage 2/5] Loading cached importance scores from {scores_path}")
        scores = DenseImportanceScores.load(scores_path)
        print(f"  Loaded scores: heads={scores.head_scores.shape if scores.head_scores is not None else None}, "
              f"neurons={scores.neuron_scores.shape if scores.neuron_scores is not None else None}, "
              f"channels={scores.channel_scores.shape if scores.channel_scores is not None else None}, "
              f"layers={scores.layer_scores.shape if scores.layer_scores is not None else None}")
    else:
        print(f"\n[Stage 2/5] Collecting importance scores ({args.calibration_samples} samples)...")
        t0 = time.time()

        # Prepare calibration dataloader
        calib_dataset = load_dataset(
            args.calibration_dataset,
            args.calibration_dataset_config,
            split="train",
        )

        # Tokenize and create batches
        def tokenize_fn(examples):
            return tokenizer(
                examples["text"],
                truncation=True,
                max_length=args.calibration_seq_length,
                padding="max_length",
                return_tensors="pt",
            )

        # Filter out empty texts and tokenize
        calib_texts = []
        for example in calib_dataset:
            text = example.get("text", "")
            if text and len(text.strip()) > 100:
                calib_texts.append(text)
            if len(calib_texts) >= args.calibration_samples:
                break

        print(f"  Collected {len(calib_texts)} calibration texts")

        # Create simple batched dataloader
        from torch.utils.data import DataLoader, TensorDataset

        encodings = tokenizer(
            calib_texts,
            truncation=True,
            max_length=args.calibration_seq_length,
            padding="max_length",
            return_tensors="pt",
        )
        dataset = TensorDataset(encodings["input_ids"], encodings["attention_mask"])
        dataloader = DataLoader(dataset, batch_size=1, shuffle=False)

        # Wrap dataloader to yield dicts
        class DictDataLoader:
            def __init__(self, dl):
                self.dl = dl
            def __iter__(self):
                for input_ids, attention_mask in self.dl:
                    yield {"input_ids": input_ids, "attention_mask": attention_mask}
            def __len__(self):
                return len(self.dl)

        dict_dl = DictDataLoader(dataloader)

        # Collect
        collector = DenseImportanceCollector(model)
        scores = collector.collect(dict_dl, max_samples=args.calibration_samples)

        # Save scores for resume
        scores.save(scores_path)
        print(f"  Collected in {time.time() - t0:.1f}s, saved to {scores_path}")

        # Print score distributions for sanity check
        if scores.head_scores is not None:
            hs = scores.head_scores
            print(f"  Head scores: min={hs.min():.4f}, max={hs.max():.4f}, "
                  f"mean={hs.mean():.4f}, std={hs.std():.4f}")
        if scores.neuron_scores is not None:
            ns = scores.neuron_scores
            print(f"  Neuron scores: min={ns.min():.4f}, max={ns.max():.4f}, "
                  f"mean={ns.mean():.4f}, std={ns.std():.4f}")
        if scores.channel_scores is not None:
            cs = scores.channel_scores
            print(f"  Channel scores: min={cs.min():.4f}, max={cs.max():.4f}, "
                  f"mean={cs.mean():.4f}, std={cs.std():.4f}")
        if scores.layer_scores is not None:
            ls = scores.layer_scores
            print(f"  Layer scores: min={ls.min():.4f}, max={ls.max():.4f}, "
                  f"mean={ls.mean():.4f}, std={ls.std():.4f}")

    # ================================================================
    # Stage 3: Prune model
    # ================================================================
    print(f"\n[Stage 3/5] Pruning model...")
    t0 = time.time()

    pruner = DensePruner()
    pruned_model = pruner.prune(model, scores, config)
    print(f"  Pruned in {time.time() - t0:.1f}s")

    # Free source model memory
    del model
    torch.cuda.empty_cache()

    # ================================================================
    # Stage 4: Save pruned model
    # ================================================================
    print(f"\n[Stage 4/5] Saving pruned model to {output_dir}...")
    t0 = time.time()

    pruned_model.save_pretrained(output_dir)
    pruned_model.config.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)

    # Save pruning metadata
    import json
    metadata = {
        "source_model": args.source_model,
        "pruning_config": {
            "target_hidden_size": config.target_hidden_size,
            "target_intermediate_size": config.target_intermediate_size,
            "target_num_attention_heads": config.target_num_attention_heads,
            "target_num_kv_heads": config.target_num_kv_heads,
            "target_num_layers": config.target_num_layers,
            "calibration_samples": config.calibration_samples,
            "calibration_dataset": args.calibration_dataset,
            "contiguous_block_removal": config.contiguous_block_removal,
        },
        "total_params": sum(p.numel() for p in pruned_model.parameters()),
    }
    with open(output_dir / "pruning_info.json", "w") as f:
        json.dump(metadata, f, indent=2)

    print(f"  Saved in {time.time() - t0:.1f}s")

    # ================================================================
    # Stage 5: Evaluate PPL (optional)
    # ================================================================
    if args.eval_ppl:
        print(f"\n[Stage 5/5] Evaluating perplexity on WikiText-2...")
        t0 = time.time()

        # Move pruned model to single GPU for eval
        pruned_model = pruned_model.to("cuda:0")
        pruned_model.eval()

        # Load WikiText-2
        eval_dataset = load_dataset("wikitext", "wikitext-2-raw-v1", split="test")
        eval_texts = [t for t in eval_dataset["text"] if t and len(t.strip()) > 50]
        eval_texts = eval_texts[:args.eval_samples]

        total_loss = 0.0
        total_tokens = 0

        with torch.no_grad():
            for text in eval_texts:
                encodings = tokenizer(
                    text, truncation=True, max_length=2048, return_tensors="pt",
                ).to("cuda:0")

                if encodings["input_ids"].shape[1] < 2:
                    continue

                outputs = pruned_model(**encodings, labels=encodings["input_ids"])
                seq_len = encodings["input_ids"].shape[1] - 1

                total_loss += outputs.loss.item() * seq_len
                total_tokens += seq_len

        if total_tokens > 0:
            avg_loss = total_loss / total_tokens
            ppl = torch.exp(torch.tensor(avg_loss)).item()
            print(f"  WikiText-2 PPL: {ppl:.2f} (CE loss: {avg_loss:.4f})")
            print(f"  Evaluated {len(eval_texts)} samples, {total_tokens} tokens in {time.time() - t0:.1f}s")

            # Save PPL result
            ppl_result = {"wikitext2_ppl": ppl, "ce_loss": avg_loss, "num_tokens": total_tokens}
            with open(output_dir / "eval_ppl.json", "w") as f:
                json.dump(ppl_result, f, indent=2)
        else:
            print("  Warning: no tokens evaluated")
    else:
        print(f"\n[Stage 5/5] Skipping PPL evaluation (use --eval-ppl to enable)")

    # ================================================================
    # Summary
    # ================================================================
    total_params = sum(p.numel() for p in pruned_model.parameters())
    print(f"\n{'=' * 60}")
    print(f"D2D Pruning Complete")
    print(f"{'=' * 60}")
    print(f"Source: {args.source_model} ({src_params:,} params)")
    print(f"Pruned: {output_dir} ({total_params:,} params)")
    print(f"Compression: {100 * (1 - total_params / src_params):.1f}%")
    print(f"\nNext step: distill with Qwen3-32B teacher:")
    print(f"  deepspeed --num_gpus=4 scripts/run_distillation.py \\")
    print(f"    --teacher {args.source_model} \\")
    print(f"    --student {output_dir} \\")
    print(f"    --output-dir ./checkpoints/distilled/d2d_student_match \\")
    print(f"    --deepspeed configs/ds_zero2_config.json \\")
    print(f"    --max-steps 200")


if __name__ == "__main__":
    main()
