# SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
Evaluation Suite for Qwen3 compression pipeline.

Provides benchmarking utilities to evaluate model quality at each compression stage.
Supports perplexity evaluation and integration with lm-evaluation-harness.

Benchmark evaluation follows the Minitron papers methodology:
- Winogrande: 5-shot (commonsense reasoning)
- HellaSwag: 10-shot (commonsense)
- ARC-Challenge: 25-shot (reasoning)
- MMLU: 5-shot (knowledge)

References:
- "Compact Language Models via Pruning and Knowledge Distillation" (arXiv:2407.14679)
- "LLM Pruning and Distillation in Practice: The Minitron Approach" (arXiv:2408.11796)
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from tqdm import tqdm


# Default few-shot settings following Minitron papers
MINITRON_FEWSHOT_DEFAULTS = {
    "winogrande": 5,
    "hellaswag": 10,
    "arc_challenge": 25,
    "arc_easy": 25,
    "mmlu": 5,
    "truthfulqa_mc2": 0,
    "gsm8k": 5,
}


@dataclass
class EvalResult:
    """Results from a single evaluation."""

    metric_name: str
    value: float
    dataset: str = ""
    num_samples: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class EvalSuiteResult:
    """Results from a full evaluation suite."""

    model_name: str
    results: list[EvalResult] = field(default_factory=list)
    total_params: int = 0
    model_type: str = ""

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary."""
        return {
            "model_name": self.model_name,
            "total_params": self.total_params,
            "model_type": self.model_type,
            "results": {
                r.metric_name: {
                    "value": r.value,
                    "dataset": r.dataset,
                    "num_samples": r.num_samples,
                }
                for r in self.results
            },
        }

    def get(self, metric_name: str) -> float | None:
        """Get a specific metric value."""
        for r in self.results:
            if r.metric_name == metric_name:
                return r.value
        return None

    def summary(self) -> str:
        """Get a summary string."""
        lines = [
            f"Model: {self.model_name}",
            f"Params: {self.total_params:,}",
            f"Type: {self.model_type}",
            "Metrics:",
        ]
        for r in self.results:
            lines.append(f"  {r.metric_name}: {r.value:.4f}")
        return "\n".join(lines)


class EvaluationSuite:
    """
    Evaluation suite for model quality assessment.

    Provides:
    - Perplexity evaluation on standard datasets
    - Integration with lm-evaluation-harness for downstream tasks
    - Comparison utilities between compression stages
    """

    def __init__(
        self,
        model: nn.Module | None = None,
        tokenizer: Any | None = None,
        device: str | torch.device = "cuda",
    ):
        """
        Initialize the evaluation suite.

        Args:
            model: The model to evaluate.
            tokenizer: The tokenizer.
            device: Device for evaluation.
        """
        self.tokenizer = tokenizer
        self.device = device
        self.model = None
        if model is not None:
            self.set_model(model)

    def set_model(self, model: nn.Module, tokenizer: Any | None = None):
        """Set the model to evaluate and move it to the device."""
        # Move model to evaluation device if not already there
        try:
            model_device = next(model.parameters()).device
            if str(model_device) != str(self.device):
                model = model.to(self.device)
        except StopIteration:
            pass  # Model has no parameters
        self.model = model
        if tokenizer is not None:
            self.tokenizer = tokenizer

    @torch.no_grad()
    def evaluate_perplexity(
        self,
        dataset_name: str = "wikitext",
        dataset_config: str = "wikitext-2-raw-v1",
        split: str = "test",
        max_samples: int | None = None,
        seq_length: int = 2048,
        stride: int | None = None,
    ) -> EvalResult:
        """
        Evaluate perplexity on a dataset using sliding window with proper masking.

        This follows the HuggingFace recommended approach:
        https://huggingface.co/docs/transformers/perplexity

        For overlapping windows, we mask out already-seen tokens in the labels
        so that loss is only computed on new tokens, while the model still sees
        full context.

        Args:
            dataset_name: Dataset name.
            dataset_config: Dataset configuration.
            split: Dataset split.
            max_samples: Maximum samples to evaluate.
            seq_length: Maximum sequence length.
            stride: Stride for sliding window (default: seq_length // 2).

        Returns:
            EvalResult with perplexity.
        """
        from datasets import load_dataset

        if self.model is None or self.tokenizer is None:
            raise ValueError("Model and tokenizer must be set")

        if stride is None:
            stride = seq_length // 2

        # Load dataset
        dataset = load_dataset(dataset_name, dataset_config, split=split)

        # Concatenate all text, filtering out empty strings (common in WikiText)
        if "text" in dataset.column_names:
            texts = [t for t in dataset["text"] if t.strip()]
            text = "\n\n".join(texts)
        else:
            texts = [str(x) for x in dataset[dataset.column_names[0]] if str(x).strip()]
            text = "\n\n".join(texts)

        # Tokenize
        encodings = self.tokenizer(text, return_tensors="pt")
        input_ids = encodings.input_ids.to(self.device)

        # Calculate perplexity with sliding window
        self.model.eval()
        nlls = []
        num_tokens = 0

        seq_len = input_ids.size(1)
        max_length = int(min(seq_len, max_samples * seq_length if max_samples else float("inf")))

        prev_end_loc = 0
        for begin_loc in tqdm(
            range(0, max_length, stride),
            desc=f"Evaluating perplexity on {dataset_name}",
        ):
            end_loc = min(begin_loc + seq_length, max_length)
            trg_len = end_loc - prev_end_loc  # Number of new tokens to evaluate

            input_chunk = input_ids[:, begin_loc:end_loc].to(self.device)

            # Create labels with masking for already-seen tokens
            # This is the key fix: only compute loss on NEW tokens (last trg_len tokens)
            # while still providing full context to the model
            target_ids = input_chunk.clone()
            if begin_loc > 0:
                # Mask tokens we've already computed loss for (set to -100)
                # Keep only the last trg_len tokens for loss computation
                num_to_mask = input_chunk.size(1) - trg_len
                if num_to_mask > 0:
                    target_ids[:, :num_to_mask] = -100

            with torch.no_grad():
                outputs = self.model(input_chunk, labels=target_ids)
                # Loss is averaged over non-masked tokens only
                neg_log_likelihood = outputs.loss

            # Accumulate: loss * num_tokens_evaluated
            nlls.append(neg_log_likelihood * trg_len)
            num_tokens += trg_len

            prev_end_loc = end_loc
            if end_loc >= max_length:
                break

        ppl = torch.exp(torch.stack(nlls).sum() / num_tokens).item()

        return EvalResult(
            metric_name="perplexity",
            value=ppl,
            dataset=f"{dataset_name}/{dataset_config}",
            num_samples=num_tokens,
        )

    def evaluate_lm_eval(
        self,
        tasks: list[str] | None = None,
        num_fewshot: int | dict[str, int] | None = None,
        batch_size: int = 1,
        limit: int | None = None,
        use_minitron_defaults: bool = True,
    ) -> list[EvalResult]:
        """
        Evaluate using lm-evaluation-harness.

        Args:
            tasks: List of tasks to evaluate (default: common benchmarks).
            num_fewshot: Number of few-shot examples. Can be:
                - int: same for all tasks
                - dict: task-specific settings
                - None: use Minitron defaults if use_minitron_defaults=True
            batch_size: Batch size for evaluation.
            limit: Limit number of samples per task.
            use_minitron_defaults: Use Minitron paper few-shot defaults.

        Returns:
            List of EvalResults.
        """
        try:
            import lm_eval
            from lm_eval.models.huggingface import HFLM
        except ImportError:
            raise ImportError(
                "lm-evaluation-harness is required for this evaluation. "
                "Install with: pip install lm-eval"
            )

        if self.model is None or self.tokenizer is None:
            raise ValueError("Model and tokenizer must be set")

        # Default tasks
        if tasks is None:
            tasks = ["hellaswag", "winogrande", "arc_easy", "arc_challenge"]

        # Create lm-eval model wrapper
        lm = HFLM(
            pretrained=self.model,
            tokenizer=self.tokenizer,
            batch_size=batch_size,
        )

        # Build task configurations with proper few-shot counts
        eval_results = []

        for task in tasks:
            # Determine few-shot count for this task
            if isinstance(num_fewshot, dict):
                task_fewshot = num_fewshot.get(task, 0)
            elif num_fewshot is not None:
                task_fewshot = num_fewshot
            elif use_minitron_defaults:
                task_fewshot = MINITRON_FEWSHOT_DEFAULTS.get(task, 0)
            else:
                task_fewshot = 0

            print(f"Evaluating {task} with {task_fewshot}-shot...")

            # Run evaluation for this task
            results = lm_eval.simple_evaluate(
                model=lm,
                tasks=[task],
                num_fewshot=task_fewshot,
                limit=limit,
            )

            # Parse results for this task
            task_results = results["results"].get(task, {})

            # Get main metric (usually accuracy or acc_norm)
            if "acc_norm,none" in task_results:
                metric_value = task_results["acc_norm,none"]
                metric_name = f"{task}/acc_norm"
            elif "acc,none" in task_results:
                metric_value = task_results["acc,none"]
                metric_name = f"{task}/acc"
            elif "acc_norm" in task_results:
                metric_value = task_results["acc_norm"]
                metric_name = f"{task}/acc_norm"
            elif "acc" in task_results:
                metric_value = task_results["acc"]
                metric_name = f"{task}/acc"
            else:
                # Use first numeric metric
                metric_value = None
                metric_name = task
                for k, v in task_results.items():
                    if isinstance(v, (int, float)) and not k.endswith("_stderr"):
                        metric_value = v
                        metric_name = f"{task}/{k}"
                        break

            if metric_value is not None:
                eval_results.append(
                    EvalResult(
                        metric_name=metric_name,
                        value=metric_value,
                        dataset=task,
                        num_samples=limit or -1,
                        metadata={"num_fewshot": task_fewshot},
                    )
                )
                print(f"  {metric_name}: {metric_value:.4f}")

        return eval_results

    def evaluate_winogrande(
        self,
        num_fewshot: int = 5,
        batch_size: int = 1,
        limit: int | None = None,
    ) -> EvalResult:
        """
        Evaluate on Winogrande benchmark with Minitron-style 5-shot prompting.

        Winogrande is a commonsense reasoning benchmark that tests
        pronoun resolution in context. The Minitron papers use 5-shot
        evaluation as the primary metric for depth pruning decisions.

        Args:
            num_fewshot: Number of few-shot examples (default: 5 per Minitron).
            batch_size: Batch size for evaluation.
            limit: Limit number of samples.

        Returns:
            EvalResult with Winogrande accuracy.
        """
        results = self.evaluate_lm_eval(
            tasks=["winogrande"],
            num_fewshot={"winogrande": num_fewshot},
            batch_size=batch_size,
            limit=limit,
            use_minitron_defaults=False,
        )

        if results:
            return results[0]
        else:
            return EvalResult(
                metric_name="winogrande/acc",
                value=0.0,
                dataset="winogrande",
                num_samples=0,
                metadata={"error": "Evaluation failed"},
            )

    def run_quick_eval(
        self,
        perplexity: bool = True,
        downstream: bool = False,
        ppl_dataset: str = "wikitext",
        ppl_samples: int | None = 1000,
        downstream_limit: int | None = None,
        use_minitron_defaults: bool = True,
    ) -> EvalSuiteResult:
        """
        Run a quick evaluation suite.

        Args:
            perplexity: Whether to evaluate perplexity.
            downstream: Whether to run downstream task evaluation.
            ppl_dataset: Dataset for perplexity.
            ppl_samples: Number of samples for perplexity.
            downstream_limit: Limit samples for downstream tasks (None = full eval).
            use_minitron_defaults: Use Minitron paper few-shot defaults.

        Returns:
            EvalSuiteResult with all metrics.
        """
        if self.model is None:
            raise ValueError("Model must be set")

        results = []

        # Get model info
        total_params = sum(p.numel() for p in self.model.parameters())
        model_type = "moe" if self._is_moe() else "dense"
        model_name = getattr(self.model.config, "_name_or_path", "unknown")

        # Perplexity
        if perplexity:
            ppl_result = self.evaluate_perplexity(
                dataset_name=ppl_dataset,
                max_samples=ppl_samples,
            )
            results.append(ppl_result)

        # Downstream tasks with proper few-shot settings
        if downstream:
            downstream_results = self.evaluate_lm_eval(
                tasks=["winogrande", "hellaswag"],
                num_fewshot=None,  # Use defaults
                limit=downstream_limit,
                use_minitron_defaults=use_minitron_defaults,
            )
            results.extend(downstream_results)

        return EvalSuiteResult(
            model_name=model_name,
            results=results,
            total_params=total_params,
            model_type=model_type,
        )

    def run_full_eval(
        self,
        tasks: list[str] | None = None,
        include_perplexity: bool = True,
        ppl_dataset: str = "wikitext",
        batch_size: int = 1,
        limit: int | None = None,
    ) -> EvalSuiteResult:
        """
        Run full evaluation following Minitron methodology.

        Default tasks with Minitron few-shot settings:
        - Winogrande (5-shot): Commonsense reasoning
        - HellaSwag (10-shot): Commonsense completion
        - ARC-Challenge (25-shot): Science reasoning
        - Perplexity: WikiText-2

        Args:
            tasks: Tasks to evaluate (default: Minitron standard suite).
            include_perplexity: Whether to include perplexity evaluation.
            ppl_dataset: Dataset for perplexity.
            batch_size: Batch size for evaluation.
            limit: Limit samples per task (None = full eval).

        Returns:
            EvalSuiteResult with all metrics.
        """
        if self.model is None:
            raise ValueError("Model must be set")

        results = []

        # Get model info
        total_params = sum(p.numel() for p in self.model.parameters())
        model_type = "moe" if self._is_moe() else "dense"
        model_name = getattr(self.model.config, "_name_or_path", "unknown")

        # Perplexity on WikiText-2
        if include_perplexity:
            print("Evaluating perplexity...")
            ppl_result = self.evaluate_perplexity(
                dataset_name=ppl_dataset,
                dataset_config="wikitext-2-raw-v1",
                split="test",
            )
            results.append(ppl_result)

        # Downstream tasks with Minitron defaults
        if tasks is None:
            tasks = ["winogrande", "hellaswag", "arc_challenge"]

        downstream_results = self.evaluate_lm_eval(
            tasks=tasks,
            num_fewshot=None,  # Use Minitron defaults
            batch_size=batch_size,
            limit=limit,
            use_minitron_defaults=True,
        )
        results.extend(downstream_results)

        return EvalSuiteResult(
            model_name=model_name,
            results=results,
            total_params=total_params,
            model_type=model_type,
        )

    def _is_moe(self) -> bool:
        """Check if model is MoE."""
        if self.model is None:
            return False
        for name, _ in self.model.named_modules():
            if "expert" in name.lower() or "moe" in name.lower():
                return True
        return False


def compare_stages(
    results: list[EvalSuiteResult],
    baseline_idx: int = 0,
) -> str:
    """
    Compare evaluation results across compression stages.

    Args:
        results: List of EvalSuiteResult from different stages.
        baseline_idx: Index of baseline result for comparison.

    Returns:
        Formatted comparison string.
    """
    if not results:
        return "No results to compare."

    baseline = results[baseline_idx]
    lines = ["Stage Comparison", "=" * 50]

    # Header
    headers = ["Metric"] + [r.model_name for r in results]
    lines.append(" | ".join(f"{h:20}" for h in headers))
    lines.append("-" * (22 * len(headers)))

    # Parameters
    param_row = ["Parameters"] + [f"{r.total_params:,}" for r in results]
    lines.append(" | ".join(f"{v:20}" for v in param_row))

    # Compression ratio
    compression_row = ["Compression"] + [
        f"{r.total_params / baseline.total_params:.2%}" for r in results
    ]
    lines.append(" | ".join(f"{v:20}" for v in compression_row))

    # Metrics
    all_metrics = set()
    for r in results:
        for er in r.results:
            all_metrics.add(er.metric_name)

    for metric in sorted(all_metrics):
        values = []
        baseline_value = baseline.get(metric)

        for r in results:
            value = r.get(metric)
            if value is not None:
                if baseline_value and metric == "perplexity":
                    # For perplexity, lower is better
                    diff = ((value - baseline_value) / baseline_value) * 100
                    values.append(f"{value:.2f} ({diff:+.1f}%)")
                elif baseline_value:
                    # For accuracy, higher is better
                    diff = ((value - baseline_value) / baseline_value) * 100
                    values.append(f"{value:.4f} ({diff:+.1f}%)")
                else:
                    values.append(f"{value:.4f}")
            else:
                values.append("N/A")

        metric_row = [metric[:20]] + values
        lines.append(" | ".join(f"{v:20}" for v in metric_row))

    return "\n".join(lines)


def evaluate_model(
    model_path: str,
    output_path: str | None = None,
    perplexity: bool = True,
    downstream: bool = False,
    device: str = "cuda",
    dtype: torch.dtype = torch.bfloat16,
) -> EvalSuiteResult:
    """
    Convenience function to evaluate a model from path.

    Args:
        model_path: Path to model.
        output_path: Path to save results (optional).
        perplexity: Whether to evaluate perplexity.
        downstream: Whether to run downstream tasks.
        device: Device for evaluation.
        dtype: Model dtype.

    Returns:
        EvalSuiteResult.
    """
    from transformers import AutoModelForCausalLM, AutoTokenizer

    print(f"Loading model from {model_path}...")
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=dtype,
        device_map="auto",
        trust_remote_code=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)

    suite = EvaluationSuite(model=model, tokenizer=tokenizer, device=device)
    result = suite.run_quick_eval(perplexity=perplexity, downstream=downstream)

    if output_path:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w") as f:
            json.dump(result.to_dict(), f, indent=2)

    print(result.summary())
    return result
