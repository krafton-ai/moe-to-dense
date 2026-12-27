# SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
Expert Importance Collector for Qwen3 MoE models.

Collects routing statistics during forward passes to determine expert importance
for merging MoE layers into dense MLPs.
"""

from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import torch
import torch.nn as nn
from tqdm import tqdm


@dataclass
class ExpertStats:
    """Statistics for a single expert."""

    total_tokens: int = 0
    selected_count: int = 0  # Number of times this expert was in top-k
    routing_prob_sum: float = 0.0  # Sum of routing probabilities when selected
    total_routing_prob_sum: float = 0.0  # Sum of routing probabilities over ALL tokens

    @property
    def selection_frequency(self) -> float:
        """Selection frequency: selected_count / total_tokens.

        Fraction of tokens for which this expert was in the router's top-k.
        """
        if self.total_tokens == 0:
            return 0.0
        return self.selected_count / self.total_tokens

    @property
    def conditional_prob(self) -> float:
        """Post-selection conditional average probability.

        Σ softmax_prob(e,t) * selected(e,t) / selected_count.
        Average softmax routing probability only over tokens that selected
        this expert.  High values indicate specialist experts.
        """
        if self.selected_count == 0:
            return 0.0
        return self.routing_prob_sum / self.selected_count

    # Backward-compatible alias
    avg_routing_prob = conditional_prob

    @property
    def preselect_prob(self) -> float:
        """Pre-selection average probability.

        Σ softmax_prob(e,t) / total_tokens  (sum over ALL tokens).
        Average softmax routing probability regardless of whether the expert
        was selected.  Measures the router's overall preference.
        """
        if self.total_tokens == 0:
            return 0.0
        return self.total_routing_prob_sum / self.total_tokens

    # Backward-compatible alias
    avg_routing_prob_all = preselect_prob

    @property
    def postselect_prob(self) -> float:
        """Post-selection average probability.

        Σ softmax_prob(e,t) * selected(e,t) / total_tokens.
        Equals selection_freq × conditional_prob.  Favors generalist experts
        that are both frequently selected and confidently routed.
        """
        return self.selection_frequency * self.conditional_prob

    # Backward-compatible alias
    importance_score = postselect_prob


@dataclass
class LayerExpertStats:
    """Statistics for all experts in a single MoE layer."""

    layer_idx: int
    num_experts: int
    expert_stats: list[ExpertStats] = field(default_factory=list)

    def __post_init__(self):
        if not self.expert_stats:
            self.expert_stats = [ExpertStats() for _ in range(self.num_experts)]

    # --- Primary scoring methods (new names) ---

    def get_postselect_prob_scores(self) -> torch.Tensor:
        """Post-selection average probability for each expert."""
        return torch.tensor([e.postselect_prob for e in self.expert_stats])

    def get_normalized_postselect_prob(self) -> torch.Tensor:
        """Post-selection average probability, normalized to sum to 1."""
        scores = self.get_postselect_prob_scores()
        total = scores.sum()
        return scores / total if total > 0 else torch.ones(self.num_experts) / self.num_experts

    def get_selection_freq_scores(self) -> torch.Tensor:
        """Selection frequency for each expert."""
        return torch.tensor([e.selection_frequency for e in self.expert_stats])

    def get_normalized_selection_freq(self) -> torch.Tensor:
        """Selection frequency, normalized to sum to 1."""
        scores = self.get_selection_freq_scores()
        total = scores.sum()
        return scores / total if total > 0 else torch.ones(self.num_experts) / self.num_experts

    def get_preselect_prob_scores(self) -> torch.Tensor:
        """Pre-selection average probability for each expert."""
        return torch.tensor([e.preselect_prob for e in self.expert_stats])

    def get_normalized_preselect_prob(self) -> torch.Tensor:
        """Pre-selection average probability, normalized to sum to 1."""
        scores = self.get_preselect_prob_scores()
        total = scores.sum()
        return scores / total if total > 0 else torch.ones(self.num_experts) / self.num_experts

    def get_conditional_prob_scores(self) -> torch.Tensor:
        """Post-selection conditional average probability for each expert."""
        return torch.tensor([e.conditional_prob for e in self.expert_stats])

    def get_normalized_conditional_prob(self) -> torch.Tensor:
        """Post-selection conditional average probability, normalized to sum to 1."""
        scores = self.get_conditional_prob_scores()
        total = scores.sum()
        return scores / total if total > 0 else torch.ones(self.num_experts) / self.num_experts

    # --- Backward-compatible aliases ---

    get_importance_scores = get_postselect_prob_scores
    get_normalized_importance = get_normalized_postselect_prob
    get_frequency_scores = get_selection_freq_scores
    get_normalized_frequency = get_normalized_selection_freq
    get_routing_prob_all_scores = get_preselect_prob_scores
    get_normalized_routing_prob_all = get_normalized_preselect_prob
    get_routing_prob_scores = get_conditional_prob_scores
    get_normalized_routing_prob = get_normalized_conditional_prob

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary for serialization."""
        return {
            "layer_idx": self.layer_idx,
            "num_experts": self.num_experts,
            "experts": [
                {
                    "total_tokens": e.total_tokens,
                    "selected_count": e.selected_count,
                    "routing_prob_sum": e.routing_prob_sum,
                    "total_routing_prob_sum": e.total_routing_prob_sum,
                    "selection_frequency": e.selection_frequency,
                    "avg_routing_prob": e.avg_routing_prob,
                    "avg_routing_prob_all": e.avg_routing_prob_all,
                    "importance_score": e.importance_score,
                }
                for e in self.expert_stats
            ],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "LayerExpertStats":
        """Load from dictionary."""
        stats = cls(layer_idx=data["layer_idx"], num_experts=data["num_experts"])
        for i, e_data in enumerate(data["experts"]):
            stats.expert_stats[i].total_tokens = e_data["total_tokens"]
            stats.expert_stats[i].selected_count = e_data["selected_count"]
            stats.expert_stats[i].routing_prob_sum = e_data["routing_prob_sum"]
            stats.expert_stats[i].total_routing_prob_sum = e_data.get("total_routing_prob_sum", 0.0)
        return stats


class ExpertImportanceCollector:
    """
    Collects expert importance statistics from Qwen3 MoE models.

    Registers forward hooks on router (gate) modules to capture routing decisions
    and accumulate statistics for expert importance estimation.

    Usage:
        collector = ExpertImportanceCollector(model)
        collector.register_hooks()

        # Run calibration data through model
        for batch in calibration_loader:
            model(**batch)

        collector.remove_hooks()
        importance = collector.get_importance_scores()
    """

    def __init__(
        self,
        model: nn.Module,
        num_experts: int | None = None,
        top_k: int | None = None,
    ):
        """
        Initialize the collector.

        Args:
            model: The Qwen3 MoE model to analyze.
            num_experts: Number of experts per MoE layer (auto-detected if None).
            top_k: Number of experts selected per token (auto-detected if None).
        """
        self.model = model
        self._attention_mask: torch.Tensor | None = None
        self.num_experts = num_experts
        self.top_k = top_k
        self.hooks: list[torch.utils.hooks.RemovableHandle] = []
        self.layer_stats: dict[int, LayerExpertStats] = {}

        # Auto-detect MoE configuration from model config
        if hasattr(model, "config"):
            config = model.config
            if self.num_experts is None:
                self.num_experts = getattr(config, "num_experts", None) or \
                                   getattr(config, "num_local_experts", 128)
            if self.top_k is None:
                self.top_k = getattr(config, "num_experts_per_tok", None) or \
                             getattr(config, "num_selected_experts", 8)

        if self.num_experts is None:
            raise ValueError("Could not auto-detect num_experts. Please provide it explicitly.")
        if self.top_k is None:
            raise ValueError("Could not auto-detect top_k. Please provide it explicitly.")

    def _find_moe_layers(self) -> list[tuple[int, nn.Module, nn.Module]]:
        """
        Find all MoE layers in the model.

        Returns:
            List of (layer_idx, gate_module, moe_block) tuples.
        """
        moe_layers = []

        # Pattern for Qwen3 MoE: model.layers.{idx}.mlp.gate
        for name, module in self.model.named_modules():
            # Check if this is a gate/router module
            if name.endswith(".mlp.gate") and isinstance(module, nn.Linear):
                # Extract layer index from name
                parts = name.split(".")
                layer_idx = None
                for i, part in enumerate(parts):
                    if part == "layers" and i + 1 < len(parts):
                        try:
                            layer_idx = int(parts[i + 1])
                            break
                        except ValueError:
                            continue

                if layer_idx is not None:
                    # Get the parent MoE block
                    parent_name = ".".join(parts[:-1])  # Remove ".gate"
                    moe_block = dict(self.model.named_modules()).get(parent_name)
                    moe_layers.append((layer_idx, module, moe_block))

        return sorted(moe_layers, key=lambda x: x[0])

    def _create_hook(self, layer_idx: int) -> Callable:
        """Create a forward hook for a specific layer's router."""

        def hook(module: nn.Module, input: tuple, output: torch.Tensor):
            # Output shape: (batch_size * seq_len, num_experts) for Qwen3
            # (Qwen3 reshapes hidden_states to 2D before the gate linear)
            router_logits = output
            # Count only real tokens, including EOS when it doubles as the pad ID.
            if self._attention_mask is not None:
                mask = self._attention_mask.to(device=output.device, dtype=torch.bool)
                if mask.ndim != 2 or (output.ndim == 3 and mask.shape != output.shape[:2]):
                    raise ValueError("Expected a [batch, sequence] router attention mask")
                router_logits = output.reshape(-1, output.shape[-1])[mask.reshape(-1)]
                if not router_logits.shape[0]:
                    return

            # Compute routing probabilities
            router_probs = torch.softmax(router_logits, dim=-1)  # (T, E) where T=B*S

            # Get top-k experts and their probabilities
            top_probs, top_indices = torch.topk(router_probs, self.top_k, dim=-1)

            # Initialize layer stats if needed
            if layer_idx not in self.layer_stats:
                self.layer_stats[layer_idx] = LayerExpertStats(
                    layer_idx=layer_idx,
                    num_experts=self.num_experts,
                )

            stats = self.layer_stats[layer_idx]
            # Handle both 2D (T, E) and 3D (B, S, E) gate outputs
            if router_logits.ndim == 2:
                total_tokens = router_logits.shape[0]
            else:
                total_tokens = router_logits.shape[0] * router_logits.shape[1]

            # Update total token count and all-token routing probs (vectorized)
            # Sum over all token dimensions, keep expert dim
            all_probs_sum = router_probs.flatten(0, -2).sum(dim=0).cpu()  # (E,)
            for e_idx in range(self.num_experts):
                stats.expert_stats[e_idx].total_tokens += total_tokens
                stats.expert_stats[e_idx].total_routing_prob_sum += all_probs_sum[e_idx].item()

            # Count selections and accumulate selected-only probabilities
            top_indices_flat = top_indices.reshape(-1, self.top_k)  # (T, K)
            top_probs_flat = top_probs.reshape(-1, self.top_k)  # (T, K)

            for k in range(self.top_k):
                expert_indices = top_indices_flat[:, k].cpu()
                expert_probs = top_probs_flat[:, k].cpu()

                for token_idx in range(len(expert_indices)):
                    e_idx = expert_indices[token_idx].item()
                    prob = expert_probs[token_idx].item()
                    stats.expert_stats[e_idx].selected_count += 1
                    stats.expert_stats[e_idx].routing_prob_sum += prob

        return hook

    def register_hooks(self) -> int:
        """
        Register forward hooks on all MoE router modules.

        Returns:
            Number of hooks registered.
        """
        self.remove_hooks()  # Clean up any existing hooks

        moe_layers = self._find_moe_layers()

        for layer_idx, gate_module, _ in moe_layers:
            hook = self._create_hook(layer_idx)
            handle = gate_module.register_forward_hook(hook)
            self.hooks.append(handle)

        return len(self.hooks)

    def remove_hooks(self):
        """Remove all registered hooks."""
        for handle in self.hooks:
            handle.remove()
        self.hooks.clear()

    def reset_stats(self):
        """Reset all collected statistics."""
        self.layer_stats.clear()

    def get_postselect_prob_scores(self, normalize: bool = True) -> dict[int, torch.Tensor]:
        """Post-selection average probability scores for all layers.

        Σ softmax_prob × selected / N_total per expert.
        Equals selection_freq × conditional_prob.
        """
        result = {}
        for layer_idx, stats in sorted(self.layer_stats.items()):
            scores = stats.get_normalized_postselect_prob() if normalize else stats.get_postselect_prob_scores()
            result[layer_idx] = scores
        return result

    def get_selection_freq_scores(self, normalize: bool = True) -> dict[int, torch.Tensor]:
        """Selection frequency scores for all layers.

        selected_count / N_total per expert.
        """
        result = {}
        for layer_idx, stats in sorted(self.layer_stats.items()):
            scores = stats.get_normalized_selection_freq() if normalize else stats.get_selection_freq_scores()
            result[layer_idx] = scores
        return result

    def get_preselect_prob_scores(self, normalize: bool = True) -> dict[int, torch.Tensor]:
        """Pre-selection average probability scores for all layers.

        Σ softmax_prob / N_total per expert (over ALL tokens, not just selected).
        """
        result = {}
        for layer_idx, stats in sorted(self.layer_stats.items()):
            scores = stats.get_normalized_preselect_prob() if normalize else stats.get_preselect_prob_scores()
            result[layer_idx] = scores
        return result

    def get_conditional_prob_scores(self, normalize: bool = True) -> dict[int, torch.Tensor]:
        """Post-selection conditional average probability scores for all layers.

        Σ softmax_prob × selected / N_selected per expert.
        Favors specialist experts with high confidence when selected.
        """
        result = {}
        for layer_idx, stats in sorted(self.layer_stats.items()):
            scores = stats.get_normalized_conditional_prob() if normalize else stats.get_conditional_prob_scores()
            result[layer_idx] = scores
        return result

    # Backward-compatible aliases
    get_importance_scores = get_postselect_prob_scores
    get_routing_prob_scores = get_conditional_prob_scores
    get_frequency_scores = get_selection_freq_scores
    get_routing_prob_all_scores = get_preselect_prob_scores

    def get_top_experts(self, k: int) -> dict[int, list[int]]:
        """
        Get indices of top-k most important experts per layer.

        Args:
            k: Number of top experts to return.

        Returns:
            Dictionary mapping layer_idx to list of expert indices.
        """
        result = {}
        for layer_idx, stats in self.layer_stats.items():
            scores = stats.get_importance_scores()
            top_indices = torch.topk(scores, min(k, len(scores))).indices.tolist()
            result[layer_idx] = top_indices
        return result

    def save(self, path: str | Path):
        """Save collected statistics to a JSON file."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        data = {
            "num_experts": self.num_experts,
            "top_k": self.top_k,
            "layers": {
                str(idx): stats.to_dict()
                for idx, stats in sorted(self.layer_stats.items())
            },
        }

        with open(path, "w") as f:
            json.dump(data, f, indent=2)

    def load(self, path: str | Path):
        """Load statistics from a JSON file."""
        with open(path, "r") as f:
            data = json.load(f)

        self.num_experts = data["num_experts"]
        self.top_k = data["top_k"]
        self.layer_stats = {
            int(idx): LayerExpertStats.from_dict(stats_data)
            for idx, stats_data in data["layers"].items()
        }

    @torch.no_grad()
    def collect(
        self,
        dataloader: Any,
        max_samples: int | None = None,
        show_progress: bool = True,
    ) -> dict[int, torch.Tensor]:
        """
        Convenience method to collect importance statistics.

        Args:
            dataloader: DataLoader providing calibration samples.
            max_samples: Maximum number of samples to process.
            show_progress: Whether to show progress bar.

        Returns:
            Dictionary mapping layer_idx to normalized importance scores.
        """
        self.reset_stats()
        num_hooks = self.register_hooks()

        if num_hooks == 0:
            raise RuntimeError("No MoE layers found in model. Is this a MoE model?")

        self.model.eval()
        samples_processed = 0

        iterator = tqdm(dataloader, desc="Collecting expert importance") if show_progress else dataloader

        try:
            for batch in iterator:
                self._attention_mask = None
                # Move batch to model device
                if isinstance(batch, dict):
                    batch = {
                        k: v.to(next(self.model.parameters()).device) if isinstance(v, torch.Tensor) else v
                        for k, v in batch.items()
                    }
                    self._attention_mask = batch.get("attention_mask")
                    self.model(**batch)
                elif isinstance(batch, (list, tuple)):
                    batch = [
                        v.to(next(self.model.parameters()).device) if isinstance(v, torch.Tensor) else v
                        for v in batch
                    ]
                    if len(batch) > 1:
                        self._attention_mask = batch[1]
                    self.model(*batch)
                else:
                    batch = batch.to(next(self.model.parameters()).device)
                    self.model(batch)

                samples_processed += 1
                if max_samples and samples_processed >= max_samples:
                    break
        finally:
            self._attention_mask = None
            self.remove_hooks()

        return self.get_importance_scores(normalize=True)
