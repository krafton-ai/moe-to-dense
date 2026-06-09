# SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
Expert Merger for converting Qwen3 MoE models to dense models.

Provides multiple strategies for merging MoE experts into a single dense MLP layer
using grouped concatenation to preserve capacity.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from tqdm import tqdm


@dataclass
class MergingConfig:
    """Parameterized merging configuration.

    Three axes control how MoE experts are merged into a dense FFN layer.
    All four scoring methods use raw (un-renormalized) softmax routing
    probabilities from the teacher's gate.

    Axes:
        scoring: How experts are ranked for selection and weighted during merging.

            "postselect_prob" — Post-selection average probability.
                Σ softmax_prob(e,t) × selected(e,t) / N_total.
                Equals selection_freq × conditional_prob.  Favors generalist
                experts that are both frequently selected AND confidently routed.

            "selection_freq" — Selection frequency.
                selected_count / N_total.
                Fraction of tokens for which the expert appears in the router's
                top-k.  Ignores routing confidence; favors popular experts.

            "preselect_prob" — Pre-selection average probability.
                Σ softmax_prob(e,t) / N_total  (sum over ALL tokens).
                Average softmax routing probability regardless of whether the
                expert was selected.  Measures the router's overall preference.

            "conditional_prob" — Post-selection conditional average probability.
                Σ softmax_prob(e,t) × selected(e,t) / N_selected.
                Average softmax probability only over tokens that selected
                this expert.  Favors specialist experts — rarely selected but
                receiving high routing confidence when chosen.

        grouping: How top-K experts are assigned to G groups for concatenation.

            "round_robin" — Sort experts by score, deal into groups cyclically
                (1→G1, 2→G2, ..., G→GG, G+1→G1, ...).  Ensures each group
                gets a balanced mix of high- and low-ranked experts.

            "weight_cluster" — Agglomerative clustering by FFN weight cosine
                similarity.  Groups experts with similar learned representations.

            "router_cluster" — Agglomerative clustering by router gate weight
                cosine similarity.  Groups experts the router treats similarly
                (similar routing patterns across tokens).

        scaling: How each group's contribution is weighted after merging.

            "uniform" — Equal weight: each group scaled by 1/G.

            "proportional" — Each group scaled by its share of total routing
                mass (sum of member experts' scores / total score).  Groups
                containing higher-scoring experts contribute more.

        top_k: Number of experts to select per layer. None = all experts.

    Merging Innovations:
        include_residual: If True, unchosen experts (those not in top-K) are
            merged into one additional group instead of being discarded.
            Requires top_k to be set.  Uses one of the G groups for the
            residual, leaving G-1 for the selected experts.

        unmerged_top: Number of top-scoring experts that each get their own
            group without being averaged with other experts.  The remaining
            K - unmerged_top experts are merged into the remaining groups.
            0 (default) merges all selected experts.
    """

    scoring: str = "postselect_prob"
    grouping: str = "round_robin"
    scaling: str = "proportional"
    top_k: int | None = 16
    include_residual: bool = False
    unmerged_top: int = 0
    permutation_alignment: bool = False

    VALID_SCORING = ("postselect_prob", "selection_freq", "preselect_prob", "conditional_prob", "gram_logdet")
    VALID_GROUPING = ("round_robin", "weight_cluster", "router_cluster", "dominant_expert", "output_cluster")
    VALID_SCALING = ("uniform", "proportional")

    # Backward compatibility: old name → new name
    _LEGACY_SCORING = {
        "importance": "postselect_prob",
        "frequency": "selection_freq",
        "router_prob_all": "preselect_prob",
        "router_prob": "conditional_prob",
    }
    _LEGACY_GROUPING = {
        "clustering": "weight_cluster",
        "router_logits": "router_cluster",
        "gate_cluster": "router_cluster",
    }
    _LEGACY_SCALING = {
        "per_group": "proportional",
    }

    def __post_init__(self):
        # Map legacy names to new names transparently
        self.scoring = self._LEGACY_SCORING.get(self.scoring, self.scoring)
        self.grouping = self._LEGACY_GROUPING.get(self.grouping, self.grouping)
        self.scaling = self._LEGACY_SCALING.get(self.scaling, self.scaling)

        assert self.scoring in self.VALID_SCORING, f"Invalid scoring: {self.scoring}"
        assert self.grouping in self.VALID_GROUPING, f"Invalid grouping: {self.grouping}"
        assert self.scaling in self.VALID_SCALING, f"Invalid scaling: {self.scaling}"

        # Validate merging innovation parameters
        assert self.unmerged_top >= 0, f"unmerged_top must be >= 0, got {self.unmerged_top}"
        if self.include_residual:
            assert self.top_k is not None, (
                "include_residual requires top_k to be set (no unchosen experts when all are selected)"
            )
        if self.top_k is not None and self.unmerged_top > 0:
            assert self.unmerged_top < self.top_k, (
                f"unmerged_top={self.unmerged_top} must be < top_k={self.top_k}"
            )
        # Must leave at least 1 group for merged experts
        reserved = self.unmerged_top + (1 if self.include_residual else 0)
        assert reserved < 8, (  # 8 = ExpertMerger.NUM_GROUPS
            f"unmerged_top={self.unmerged_top} + residual={int(self.include_residual)} "
            f"= {reserved} reserved groups, must leave room for merged groups (< 8)"
        )

    @property
    def name(self) -> str:
        """Short name for this config, e.g. 'cp_wc_prop_k16'."""
        scoring_abbrev = {
            "postselect_prob": "ps", "selection_freq": "sf",
            "preselect_prob": "pp", "conditional_prob": "cp",
            "gram_logdet": "gld",
        }
        grouping_abbrev = {"round_robin": "rr", "weight_cluster": "wc", "router_cluster": "rc", "dominant_expert": "dom", "output_cluster": "oc"}
        scaling_abbrev = {"uniform": "u", "proportional": "prop"}
        s = scoring_abbrev[self.scoring]
        g = grouping_abbrev[self.grouping]
        sc = scaling_abbrev[self.scaling]
        k = f"k{self.top_k}" if self.top_k is not None else "kall"
        name = f"{s}_{g}_{sc}_{k}"
        if self.include_residual:
            name += "_res"
        if self.unmerged_top > 0:
            name += f"_um{self.unmerged_top}"
        if self.permutation_alignment:
            name += "_pa"
        return name

    @property
    def required_score_type(self) -> str:
        """Which score type this config needs from the collector."""
        if self.scoring == "gram_logdet":
            return "conditional_prob"
        return self.scoring

    @classmethod
    def from_legacy(cls, strategy: "MergeStrategy") -> "MergingConfig":
        """Convert a legacy MergeStrategy enum to MergingConfig."""
        legacy_map = {
            MergeStrategy.TOP_8_CONCAT: cls(scoring="postselect_prob", grouping="round_robin", scaling="uniform", top_k=8),
            MergeStrategy.TOP_16_GROUPED_UNIFORM: cls(scoring="postselect_prob", grouping="round_robin", scaling="uniform", top_k=16),
            MergeStrategy.TOP_16_GROUPED_WEIGHTED: cls(scoring="postselect_prob", grouping="round_robin", scaling="uniform", top_k=16),
            MergeStrategy.TOP_32_GROUPED_UNIFORM: cls(scoring="postselect_prob", grouping="round_robin", scaling="uniform", top_k=32),
            MergeStrategy.TOP_32_GROUPED_WEIGHTED: cls(scoring="postselect_prob", grouping="round_robin", scaling="uniform", top_k=32),
            MergeStrategy.TOP_64_GROUPED_UNIFORM: cls(scoring="postselect_prob", grouping="round_robin", scaling="uniform", top_k=64),
            MergeStrategy.TOP_64_GROUPED_WEIGHTED: cls(scoring="postselect_prob", grouping="round_robin", scaling="uniform", top_k=64),
            MergeStrategy.ALL_GROUPED_UNIFORM: cls(scoring="postselect_prob", grouping="round_robin", scaling="uniform", top_k=None),
            MergeStrategy.ALL_GROUPED_WEIGHTED: cls(scoring="postselect_prob", grouping="round_robin", scaling="uniform", top_k=None),
            MergeStrategy.TOP_16_ROUTER_PROB: cls(scoring="conditional_prob", grouping="round_robin", scaling="uniform", top_k=16),
            MergeStrategy.TOP_16_CLUSTERED: cls(scoring="postselect_prob", grouping="weight_cluster", scaling="uniform", top_k=16),
            MergeStrategy.TOP_16_CLUSTERED_ROUTER_PROB: cls(scoring="conditional_prob", grouping="weight_cluster", scaling="uniform", top_k=16),
        }
        config = legacy_map[strategy]
        return config

    @classmethod
    def generate_grid(
        cls,
        scoring_values: list[str] | None = None,
        grouping_values: list[str] | None = None,
        scaling_values: list[str] | None = None,
        top_k_values: list[int | None] | None = None,
    ) -> list["MergingConfig"]:
        """Generate all combinations for a grid sweep."""
        if scoring_values is None:
            scoring_values = list(cls.VALID_SCORING)
        if grouping_values is None:
            grouping_values = list(cls.VALID_GROUPING)
        if scaling_values is None:
            scaling_values = list(cls.VALID_SCALING)
        if top_k_values is None:
            top_k_values = [8, 16, 32, 64, None]

        configs = []
        for scoring in scoring_values:
            for grouping in grouping_values:
                for scaling in scaling_values:
                    for top_k in top_k_values:
                        configs.append(MergingConfig(
                            scoring=scoring,
                            grouping=grouping,
                            scaling=scaling,
                            top_k=top_k,
                        ))
        return configs


class MergeStrategy(Enum):
    """Legacy strategy enum. Use MergingConfig for new code."""

    TOP_8_CONCAT = "top_8_concat"
    TOP_16_GROUPED_UNIFORM = "top_16_grouped_uniform"
    TOP_16_GROUPED_WEIGHTED = "top_16_grouped_weighted"
    TOP_32_GROUPED_UNIFORM = "top_32_grouped_uniform"
    TOP_32_GROUPED_WEIGHTED = "top_32_grouped_weighted"
    TOP_64_GROUPED_UNIFORM = "top_64_grouped_uniform"
    TOP_64_GROUPED_WEIGHTED = "top_64_grouped_weighted"
    ALL_GROUPED_UNIFORM = "all_grouped_uniform"
    ALL_GROUPED_WEIGHTED = "all_grouped_weighted"
    TOP_16_ROUTER_PROB = "top_16_router_prob"
    TOP_16_CLUSTERED = "top_16_clustered"
    TOP_16_CLUSTERED_ROUTER_PROB = "top_16_clustered_router_prob"


class ExpertMerger:
    """
    Merges MoE experts into dense MLP layers using grouped concatenation.

    The approach:
    1. Select experts (top-k or all)
    2. Assign to groups (round-robin or similarity clustering)
    3. Average within each group (importance-weighted)
    4. Scale down_proj per group (uniform 1/G or proportional routing mass)
    5. Concatenate the G group results to form the dense MLP weights

    This preserves capacity (768 * 8 = 6144 intermediate size) while
    incorporating knowledge from multiple experts.
    """

    NUM_GROUPS = 8  # Always produce 8 groups to match num_experts_per_tok

    def __init__(
        self,
        strategy: MergeStrategy | str | None = None,
        config: MergingConfig | None = None,
    ):
        """
        Initialize the merger.

        Args:
            strategy: Legacy merging strategy (MergeStrategy enum or string).
            config: New-style MergingConfig. Takes precedence over strategy.
        """
        if config is not None:
            self.config = config
            self.strategy = None
        elif strategy is not None:
            if isinstance(strategy, str):
                strategy = MergeStrategy(strategy)
            self.strategy = strategy
            self.config = MergingConfig.from_legacy(strategy)
            # Legacy uniform strategies didn't use importance weighting
            if "uniform" in strategy.value:
                self.config._use_importance_weighting = False
            else:
                self.config._use_importance_weighting = True
        else:
            self.config = MergingConfig()
            self.strategy = None

    @staticmethod
    def get_required_score_type(strategy_or_config) -> str:
        """Return which score type is needed: 'importance' or 'router_prob'."""
        if isinstance(strategy_or_config, MergingConfig):
            return strategy_or_config.required_score_type
        # Legacy MergeStrategy
        router_prob_strategies = {
            MergeStrategy.TOP_16_ROUTER_PROB,
            MergeStrategy.TOP_16_CLUSTERED_ROUTER_PROB,
        }
        if strategy_or_config in router_prob_strategies:
            return "conditional_prob"
        return "postselect_prob"

    def _uses_clustering(self) -> bool:
        """Check if the current config uses any clustering-based grouping."""
        return self.config.grouping in ("weight_cluster", "router_cluster", "output_cluster")

    def merge_experts(
        self,
        model: nn.Module,
        importance_scores: dict[int, torch.Tensor],
        output_dir: str | Path | None = None,
        tie_embeddings: bool = False,
        gram_matrices: dict[int, torch.Tensor] | None = None,
    ) -> nn.Module:
        """
        Convert an MoE model to a dense model by merging experts.

        Args:
            model: The Qwen3 MoE model to convert.
            importance_scores: Dictionary mapping layer_idx to importance tensors.
            output_dir: Optional directory to save the converted model.
            tie_embeddings: Whether to tie input/output embeddings.
            gram_matrices: Optional pre-computed Gram matrices per layer.
                Required when grouping="output_cluster".

        Returns:
            The converted dense model.
        """
        self._gram_matrices = gram_matrices
        # Get model config
        config = copy.deepcopy(model.config)

        # Create new dense config
        dense_config = self._create_dense_config(config)

        # Create new model with dense config
        from transformers import AutoModelForCausalLM

        dense_model = AutoModelForCausalLM.from_config(
            dense_config,
            torch_dtype=next(model.parameters()).dtype,
        )

        # Copy non-MoE weights
        self._copy_non_moe_weights(model, dense_model)

        # Merge MoE layers using grouped concatenation
        self._merge_moe_layers(model, dense_model, importance_scores)

        # Handle tied embeddings
        if tie_embeddings:
            self._tie_embeddings(dense_model, dense_config)

        if output_dir:
            self._save_model(dense_model, dense_config, output_dir)

        return dense_model

    def _create_dense_config(self, moe_config: Any) -> Any:
        """Create a dense model config from MoE config."""
        from transformers import AutoConfig

        # Get the MoE intermediate size (per expert) and number of active experts
        moe_intermediate_size = getattr(moe_config, "moe_intermediate_size", None)
        num_experts_per_tok = getattr(moe_config, "num_experts_per_tok", 8)

        if moe_intermediate_size is None:
            # Fall back to intermediate_size if no MoE-specific size
            dense_intermediate_size = getattr(moe_config, "intermediate_size", 4096)
        else:
            # Scale by number of active experts to get effective FFN size
            # 768 * 8 = 6144
            dense_intermediate_size = moe_intermediate_size * num_experts_per_tok

        # For Qwen3 MoE, we need to create a Qwen3 dense config
        try:
            dense_config = AutoConfig.for_model("qwen3")
        except Exception:
            dense_config = copy.deepcopy(moe_config)

        # Copy common fields from MoE config
        common_fields = [
            "vocab_size",
            "hidden_size",
            "num_hidden_layers",
            "num_attention_heads",
            "num_key_value_heads",
            "head_dim",
            "max_position_embeddings",
            "rms_norm_eps",
            "rope_theta",
            "rope_scaling",
            "attention_bias",
            "attention_dropout",
            "tie_word_embeddings",
            "use_cache",
            "hidden_act",
            "initializer_range",
            "use_sliding_window",
            "sliding_window",
        ]

        for field in common_fields:
            if hasattr(moe_config, field):
                setattr(dense_config, field, getattr(moe_config, field))

        # Set intermediate_size for the merged MLP (768 * 8 = 6144)
        dense_config.intermediate_size = dense_intermediate_size

        # Set layer_types for Qwen3 (required for attention layer construction)
        num_layers = getattr(moe_config, "num_hidden_layers", 48)
        dense_config.layer_types = ["full_attention"] * num_layers

        # Remove MoE-specific fields if they exist
        moe_fields = [
            "num_experts",
            "num_local_experts",
            "num_experts_per_tok",
            "num_selected_experts",
            "expert_interval",
            "moe_intermediate_size",
            "shared_expert_intermediate_size",
            "norm_topk_prob",
            "output_router_logits",
            "router_aux_loss_coef",
            "decoder_sparse_step",
        ]

        for field in moe_fields:
            if hasattr(dense_config, field):
                delattr(dense_config, field)

        # Update architecture name
        dense_config.architectures = ["Qwen3ForCausalLM"]
        dense_config.model_type = "qwen3"

        return dense_config

    def _copy_non_moe_weights(self, src_model: nn.Module, dst_model: nn.Module):
        """Copy weights for non-MoE layers."""
        src_state = src_model.state_dict()
        dst_state = dst_model.state_dict()

        # Patterns for non-MoE weights
        non_moe_patterns = [
            "embed_tokens",
            "lm_head",
            "norm",
            "input_layernorm",
            "post_attention_layernorm",
            "self_attn",
        ]

        copied_keys = []
        for key in dst_state.keys():
            is_non_moe = any(pattern in key for pattern in non_moe_patterns)
            if is_non_moe and key in src_state:
                if src_state[key].shape == dst_state[key].shape:
                    dst_state[key] = src_state[key].clone()
                    copied_keys.append(key)

        dst_model.load_state_dict(dst_state, strict=False)
        return copied_keys

    def _get_strategy_config(self) -> tuple[int | None, bool]:
        """
        Get configuration for the current strategy.

        Returns:
            (top_k, use_importance_weighting)
            top_k: Number of experts to select (None = all)
            use_importance_weighting: Whether to use importance weights within groups
        """
        # Check for legacy uniform override
        use_weighting = not getattr(self.config, "_use_importance_weighting", True) is False
        return (self.config.top_k, use_weighting)

    def _cluster_experts_for_layer(
        self,
        src_state: dict[str, torch.Tensor],
        layer_idx: int,
        importance_scores: torch.Tensor,
        top_k: int | None = None,
        *,
        expert_indices: list[int] | None = None,
        n_clusters: int | None = None,
    ) -> list[list[int]]:
        """
        Cluster selected experts by similarity.

        Uses FFN weight cosine similarity (grouping="weight_cluster") or
        router gate weight cosine similarity (grouping="router_cluster").

        Args:
            src_state: Source model state dict.
            layer_idx: Layer index.
            importance_scores: Importance scores for expert selection.
            top_k: Number of top experts to select (ignored if expert_indices given).
            expert_indices: Explicit list of expert indices to cluster.
                If provided, top_k is ignored.
            n_clusters: Target number of clusters. Defaults to NUM_GROUPS.

        Returns:
            List of groups, each group is a list of expert indices.
        """
        if n_clusters is None:
            n_clusters = self.NUM_GROUPS

        if expert_indices is not None:
            selected_indices = list(expert_indices)
        else:
            num_experts = len(importance_scores)
            if top_k is None or top_k >= num_experts:
                selected_indices = list(range(num_experts))
            else:
                topk_result = torch.topk(importance_scores, top_k)
                selected_indices = topk_result.indices.tolist()

        if self.config.grouping == "output_cluster":
            # Use pre-computed Gram matrix for output-based similarity (HC-SMoE style)
            if self._gram_matrices is None or layer_idx not in self._gram_matrices:
                raise RuntimeError(
                    f"output_cluster grouping requires gram_matrices for layer {layer_idx}. "
                    "Pass gram_matrices to merge_experts()."
                )
            G = self._gram_matrices[layer_idx].float()
            # Extract submatrix for selected experts
            G_sub = G[selected_indices][:, selected_indices]
            # Convert to cosine similarity: cos(i,j) = G_ij / sqrt(G_ii * G_jj)
            diag = G_sub.diag().clamp(min=1e-8)
            similarity = G_sub / diag.sqrt().unsqueeze(0) / diag.sqrt().unsqueeze(1)
        elif self.config.grouping == "router_cluster":
            gate_key = f"model.layers.{layer_idx}.mlp.gate.weight"
            if gate_key not in src_state:
                raise RuntimeError(f"Gate weight not found: {gate_key}")
            gate_weight = src_state[gate_key].float()
            expert_vectors = gate_weight[selected_indices]
            vectors_norm = expert_vectors / expert_vectors.norm(dim=1, keepdim=True)
            similarity = vectors_norm @ vectors_norm.T
        else:
            expert_vectors = []
            for expert_idx in selected_indices:
                parts = []
                for proj in ["gate_proj", "up_proj", "down_proj"]:
                    key = f"model.layers.{layer_idx}.mlp.experts.{expert_idx}.{proj}.weight"
                    if key in src_state:
                        parts.append(src_state[key].float().flatten())
                expert_vectors.append(torch.cat(parts))
            expert_vectors = torch.stack(expert_vectors)
            vectors_norm = expert_vectors / expert_vectors.norm(dim=1, keepdim=True)
            similarity = vectors_norm @ vectors_norm.T

        local_groups = self._agglomerative_cluster(similarity, n_clusters)

        groups = []
        for local_indices in local_groups:
            groups.append([selected_indices[i] for i in local_indices])

        return groups

    @staticmethod
    def _agglomerative_cluster(
        similarity: torch.Tensor,
        n_clusters: int,
    ) -> list[list[int]]:
        """
        Agglomerative clustering with average linkage.

        Args:
            similarity: Pairwise cosine similarity matrix (n x n).
            n_clusters: Target number of clusters.

        Returns:
            List of clusters, each cluster is a list of item indices.
        """
        n = similarity.shape[0]
        if n <= n_clusters:
            return [[i] for i in range(n)]

        distance = 1 - similarity

        # Initialize: each item is its own cluster
        clusters: dict[int, list[int]] = {i: [i] for i in range(n)}

        while len(clusters) > n_clusters:
            # Find the two closest clusters (average linkage)
            min_dist = float("inf")
            merge_a, merge_b = -1, -1

            ids = list(clusters.keys())
            for i in range(len(ids)):
                for j in range(i + 1, len(ids)):
                    ci, cj = ids[i], ids[j]
                    # Average linkage: mean distance between all pairs
                    dists = [
                        distance[a, b].item()
                        for a in clusters[ci]
                        for b in clusters[cj]
                    ]
                    avg_dist = sum(dists) / len(dists)
                    if avg_dist < min_dist:
                        min_dist = avg_dist
                        merge_a, merge_b = ci, cj

            # Merge clusters
            clusters[merge_a] = clusters[merge_a] + clusters[merge_b]
            del clusters[merge_b]

        return list(clusters.values())

    def _compute_group_assignments(
        self,
        src_state: dict[str, torch.Tensor],
        layer_idx: int,
        importance_scores: torch.Tensor,
    ) -> list[list[int]]:
        """
        Compute group assignments for all experts in a layer.

        Handles all grouping methods (round_robin, weight_cluster, router_cluster)
        and merging innovations (include_residual, unmerged_top).

        The output always has exactly NUM_GROUPS groups:
          - unmerged_top groups: each containing a single top-scoring expert
          - merged groups: remaining selected experts grouped by the chosen method
          - (optional) 1 residual group: all unchosen experts merged together

        Args:
            src_state: Source model state dict.
            layer_idx: Layer index.
            importance_scores: Importance scores for all experts.

        Returns:
            List of NUM_GROUPS groups, each a list of expert indices.
        """
        top_k = self.config.top_k
        num_experts = len(importance_scores)

        # Select top-K experts
        if top_k is None or top_k >= num_experts:
            selected_indices = list(range(num_experts))
        else:
            topk_result = torch.topk(importance_scores, top_k)
            selected_indices = topk_result.indices.tolist()

        # Sort selected by score descending
        selected_sorted = sorted(
            selected_indices,
            key=lambda i: importance_scores[i].item(),
            reverse=True,
        )

        # Compute group budget
        n_unmerged = self.config.unmerged_top
        n_residual = 1 if self.config.include_residual else 0
        n_merged_groups = self.NUM_GROUPS - n_unmerged - n_residual

        # Split selected experts
        unmerged_experts = selected_sorted[:n_unmerged]
        to_merge_experts = selected_sorted[n_unmerged:]

        groups: list[list[int]] = []

        # 1. Unmerged experts: each gets its own group (no averaging)
        for expert_idx in unmerged_experts:
            groups.append([expert_idx])

        # 2. Merged groups using the chosen grouping method
        if n_merged_groups > 0 and to_merge_experts:
            if self.config.grouping == "round_robin":
                merged_groups: list[list[int]] = [[] for _ in range(n_merged_groups)]
                for rank, expert_idx in enumerate(to_merge_experts):
                    merged_groups[rank % n_merged_groups].append(expert_idx)
                groups.extend(merged_groups)
            elif self.config.grouping == "dominant_expert":
                # MC-SMoE-style: top-G experts are "dominant" (anchors),
                # each remaining expert joins its most similar dominant expert.
                # Variable group sizes emerge naturally.
                dominant = to_merge_experts[:n_merged_groups]
                followers = to_merge_experts[n_merged_groups:]
                merged_groups = [[d] for d in dominant]

                if followers:
                    # Compute similarity between each follower and each dominant
                    # Use router gate weight similarity (MC-SMoE's best metric)
                    gate_key = f"model.layers.{layer_idx}.mlp.gate.weight"
                    if gate_key in src_state:
                        gate_weight = src_state[gate_key].float()  # [E, d]
                        dom_vecs = gate_weight[dominant]  # [G, d]
                        fol_vecs = gate_weight[followers]  # [F, d]
                        # Cosine similarity
                        dom_norm = dom_vecs / dom_vecs.norm(dim=1, keepdim=True).clamp(min=1e-8)
                        fol_norm = fol_vecs / fol_vecs.norm(dim=1, keepdim=True).clamp(min=1e-8)
                        sim = fol_norm @ dom_norm.T  # [F, G]
                        # Assign each follower to most similar dominant
                        assignments = sim.argmax(dim=1)  # [F]
                        for f_idx, g_idx in enumerate(assignments.tolist()):
                            merged_groups[g_idx].append(followers[f_idx])
                    else:
                        # Fallback: round-robin assignment
                        for f_idx, expert_idx in enumerate(followers):
                            merged_groups[f_idx % n_merged_groups].append(expert_idx)

                groups.extend(merged_groups)
            else:
                # Clustering-based grouping (weight_cluster or router_cluster)
                clustered = self._cluster_experts_for_layer(
                    src_state, layer_idx, importance_scores,
                    expert_indices=to_merge_experts,
                    n_clusters=n_merged_groups,
                )
                groups.extend(clustered)
        elif n_merged_groups > 0:
            # Edge case: no experts to merge (shouldn't happen with valid configs)
            for _ in range(n_merged_groups):
                groups.append([selected_sorted[-1]])

        # 3. Residual group: all unchosen experts
        if self.config.include_residual:
            selected_set = set(selected_indices)
            residual_experts = [i for i in range(num_experts) if i not in selected_set]
            groups.append(residual_experts)

        assert len(groups) == self.NUM_GROUPS, (
            f"Expected {self.NUM_GROUPS} groups, got {len(groups)} "
            f"(unmerged={n_unmerged}, merged={n_merged_groups}, residual={n_residual})"
        )
        return groups

    @staticmethod
    def _compute_permutation(
        ref_gate: torch.Tensor,
        target_gate: torch.Tensor,
        ref_down: torch.Tensor | None = None,
        target_down: torch.Tensor | None = None,
        ref_up: torch.Tensor | None = None,
        target_up: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Find neuron permutation aligning target to reference (Hungarian algorithm).

        Uses dot-product similarity (maximized) across all SwiGLU projections,
        following MC-SMoE's weight matching approach.

        Args:
            ref_gate, target_gate: [intermediate, hidden] — gate_proj weights.
            ref_down, target_down: [hidden, intermediate] — down_proj weights.
            ref_up, target_up: [intermediate, hidden] — up_proj weights.

        Returns:
            Permutation index tensor of shape [intermediate].
        """
        from scipy.optimize import linear_sum_assignment

        # Dot-product cost: C[i,j] = ref_gate[i] . tgt_gate[j]
        cost = ref_gate.float() @ target_gate.float().T
        # Add down_proj contribution: ref_down[:,i] . tgt_down[:,j]
        if ref_down is not None and target_down is not None:
            cost = cost + ref_down.float().T @ target_down.float()
        # Add up_proj contribution: ref_up[i] . tgt_up[j]
        if ref_up is not None and target_up is not None:
            cost = cost + ref_up.float() @ target_up.float().T

        _, col_indices = linear_sum_assignment(cost.cpu().numpy(), maximize=True)
        return torch.tensor(col_indices, dtype=torch.long)

    @staticmethod
    def _apply_permutation(
        src_state: dict[str, torch.Tensor],
        layer_idx: int,
        expert_idx: int,
        perm: torch.Tensor,
    ):
        """Apply neuron permutation to an expert's projections in-place.

        gate_proj, up_proj: [intermediate, hidden] → permute rows
        down_proj: [hidden, intermediate] → permute columns
        """
        prefix = f"model.layers.{layer_idx}.mlp.experts.{expert_idx}"
        for proj in ["gate_proj", "up_proj"]:
            key = f"{prefix}.{proj}.weight"
            if key in src_state:
                src_state[key] = src_state[key][perm]
        down_key = f"{prefix}.down_proj.weight"
        if down_key in src_state:
            src_state[down_key] = src_state[down_key][:, perm]

    def _align_experts_in_groups(
        self,
        src_state: dict[str, torch.Tensor],
        layer_idx: int,
        groups: list[list[int]],
        importance_scores: torch.Tensor,
    ):
        """Apply neuron permutation alignment within each group.

        For each group, the highest-scoring expert is the reference.
        All other experts are permuted to align their neurons with the reference.
        Modifies src_state in-place.
        """
        for group in groups:
            if len(group) <= 1:
                continue  # No alignment needed for singleton groups

            # Reference = highest-scoring expert in the group
            ref_idx = max(group, key=lambda e: importance_scores[e].item())
            prefix_ref = f"model.layers.{layer_idx}.mlp.experts.{ref_idx}"
            ref_gate_key = f"{prefix_ref}.gate_proj.weight"

            if ref_gate_key not in src_state:
                continue

            ref_gate = src_state[ref_gate_key]
            ref_down = src_state.get(f"{prefix_ref}.down_proj.weight")
            ref_up = src_state.get(f"{prefix_ref}.up_proj.weight")

            for expert_idx in group:
                if expert_idx == ref_idx:
                    continue
                prefix_tgt = f"model.layers.{layer_idx}.mlp.experts.{expert_idx}"
                tgt_gate_key = f"{prefix_tgt}.gate_proj.weight"
                if tgt_gate_key not in src_state:
                    continue

                perm = self._compute_permutation(
                    ref_gate, src_state[tgt_gate_key],
                    ref_down=ref_down,
                    target_down=src_state.get(f"{prefix_tgt}.down_proj.weight"),
                    ref_up=ref_up,
                    target_up=src_state.get(f"{prefix_tgt}.up_proj.weight"),
                )
                self._apply_permutation(src_state, layer_idx, expert_idx, perm)

    def _merge_moe_layers(
        self,
        src_model: nn.Module,
        dst_model: nn.Module,
        importance_scores: dict[int, torch.Tensor],
    ):
        """Merge MoE expert weights into dense MLP layers using grouped concatenation."""
        src_state = src_model.state_dict()
        dst_state = dst_model.state_dict()

        moe_layer_indices = sorted(importance_scores.keys())
        _, use_importance_weighting = self._get_strategy_config()

        use_alignment = getattr(self.config, "permutation_alignment", False)

        for layer_idx in tqdm(moe_layer_indices, desc="Merging MoE layers"):
            scores = importance_scores[layer_idx]

            # Compute group assignments (handles all strategies + innovations)
            groups = self._compute_group_assignments(src_state, layer_idx, scores)

            # Optional: neuron permutation alignment (MC-SMoE-style)
            if use_alignment:
                self._align_experts_in_groups(src_state, layer_idx, groups, scores)

            # Merge each projection type
            for proj_name in ["gate_proj", "up_proj", "down_proj"]:
                merged_weight = self._merge_projection_grouped(
                    src_state, layer_idx, proj_name, scores, None,
                    use_importance_weighting, cluster_groups=groups,
                )

                dst_key = f"model.layers.{layer_idx}.mlp.{proj_name}.weight"
                if dst_key in dst_state:
                    dst_state[dst_key] = merged_weight

        dst_model.load_state_dict(dst_state, strict=False)

    def _merge_projection_grouped(
        self,
        src_state: dict[str, torch.Tensor],
        layer_idx: int,
        proj_name: str,
        importance_scores: torch.Tensor,
        top_k: int | None,
        use_importance_weighting: bool,
        cluster_groups: list[list[int]] | None = None,
    ) -> torch.Tensor:
        """
        Merge expert projections using grouped concatenation.

        1. Select top-k experts (or all)
        2. Sort by importance and assign to groups via interleaving (or use cluster_groups)
        3. Average within each group
        4. Concatenate groups
        """
        num_experts = len(importance_scores)

        if cluster_groups is not None:
            # Use pre-computed cluster groups (A2/A3 strategies)
            groups = cluster_groups
            group_scores = []
            for group in groups:
                scores_for_group = [importance_scores[idx].item() for idx in group]
                group_scores.append(scores_for_group)
        else:
            # Step 1: Select experts
            if top_k is None or top_k >= num_experts:
                selected_indices = torch.arange(num_experts)
                selected_scores = importance_scores
            else:
                topk_result = torch.topk(importance_scores, top_k)
                selected_indices = topk_result.indices
                selected_scores = topk_result.values

            # Sort selected experts by importance (descending)
            sorted_order = torch.argsort(selected_scores, descending=True)
            sorted_indices = selected_indices[sorted_order]
            sorted_scores = selected_scores[sorted_order]

            # Step 2: Assign to groups via interleaving (round-robin)
            # Expert with rank i goes to group (i % NUM_GROUPS)
            num_selected = len(sorted_indices)
            groups = [[] for _ in range(self.NUM_GROUPS)]
            group_scores = [[] for _ in range(self.NUM_GROUPS)]

            for rank, (expert_idx, score) in enumerate(zip(sorted_indices, sorted_scores)):
                group_idx = rank % self.NUM_GROUPS
                groups[group_idx].append(expert_idx.item())
                group_scores[group_idx].append(score.item())

        # Step 3: Load expert weights and compute group averages
        group_weights = []

        for group_idx in range(self.NUM_GROUPS):
            expert_indices = groups[group_idx]
            scores = torch.tensor(group_scores[group_idx])

            if not expert_indices:
                raise RuntimeError(f"Empty group {group_idx} for layer {layer_idx}")

            # Load expert weights for this group
            expert_tensors = []
            for expert_idx in expert_indices:
                key = f"model.layers.{layer_idx}.mlp.experts.{expert_idx}.{proj_name}.weight"
                if key in src_state:
                    expert_tensors.append(src_state[key])

            if not expert_tensors:
                raise RuntimeError(
                    f"No expert weights found for group {group_idx}, layer {layer_idx}"
                )

            # Stack expert weights: (num_experts_in_group, out_features, in_features)
            stacked = torch.stack(expert_tensors, dim=0)

            # Compute weights for averaging
            if use_importance_weighting and scores.sum() > 0:
                # Normalize scores within group
                weights = scores / scores.sum()
            else:
                # Uniform weights
                weights = torch.ones(len(expert_indices)) / len(expert_indices)

            # Apply weights and sum
            weights = weights.to(stacked.device).to(stacked.dtype)
            weights = weights.view(-1, 1, 1)
            group_avg = (stacked * weights).sum(dim=0)

            group_weights.append(group_avg)

        # Step 4: Concatenate groups
        # gate_proj, up_proj: (intermediate, hidden) -> concat along dim 0
        # down_proj: (hidden, intermediate) -> concat along dim 1
        #
        # For down_proj, scale each group's output:
        # - "proportional": scale by share of total routing mass
        # - "uniform": scale by 1/G (equal contribution per group)
        if proj_name in ["gate_proj", "up_proj"]:
            merged = torch.cat(group_weights, dim=0)
        else:  # down_proj
            if self.config.scaling == "proportional":
                # Per-group routing mass scaling
                total_score = sum(sum(gs) for gs in group_scores)
                if total_score > 0:
                    group_routing_weights = [sum(gs) / total_score for gs in group_scores]
                else:
                    group_routing_weights = [1.0 / self.NUM_GROUPS] * self.NUM_GROUPS
            else:
                # Uniform 1/G scaling
                group_routing_weights = [1.0 / self.NUM_GROUPS] * self.NUM_GROUPS

            scaled_group_weights = [
                w * alpha for w, alpha in zip(group_weights, group_routing_weights)
            ]
            merged = torch.cat(scaled_group_weights, dim=1)

        return merged

    def _tie_embeddings(self, model: nn.Module, config: Any):
        """Tie input and output embeddings."""
        if hasattr(config, "tie_word_embeddings"):
            config.tie_word_embeddings = True

        if hasattr(model, "model") and hasattr(model.model, "embed_tokens"):
            embed_tokens = model.model.embed_tokens
            if hasattr(model, "lm_head"):
                model.lm_head.weight = embed_tokens.weight

    def _save_model(self, model: nn.Module, config: Any, output_dir: str | Path):
        """Save the converted model."""
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        model.save_pretrained(output_dir)
        config.save_pretrained(output_dir)

        try:
            from transformers import AutoTokenizer

            tokenizer = AutoTokenizer.from_pretrained(config._name_or_path)
            tokenizer.save_pretrained(output_dir)
        except Exception:
            pass


def merge_moe_to_dense(
    model_name_or_path: str,
    importance_path: str | Path,
    output_dir: str | Path,
    strategy: MergeStrategy | str | None = None,
    config: MergingConfig | None = None,
    tie_embeddings: bool = False,
    dtype: torch.dtype = torch.bfloat16,
    device_map: str = "auto",
) -> nn.Module:
    """
    Convenience function to convert MoE model to dense.

    Args:
        model_name_or_path: HuggingFace model name or local path.
        importance_path: Path to saved importance scores JSON.
        output_dir: Directory to save converted model.
        strategy: Legacy merging strategy.
        config: New-style MergingConfig. Takes precedence over strategy.
        tie_embeddings: Whether to tie embeddings.
        dtype: Model dtype.
        device_map: Device mapping for model loading.

    Returns:
        Converted dense model.
    """
    from transformers import AutoModelForCausalLM

    from .expert_importance import ExpertImportanceCollector

    print(f"Loading MoE model from {model_name_or_path}...")
    model = AutoModelForCausalLM.from_pretrained(
        model_name_or_path,
        torch_dtype=dtype,
        device_map=device_map,
        trust_remote_code=True,
    )

    collector = ExpertImportanceCollector(model)
    collector.load(importance_path)

    merger = ExpertMerger(strategy=strategy, config=config)

    # Select appropriate scores based on scoring method
    score_getters = {
        "postselect_prob": collector.get_postselect_prob_scores,
        "selection_freq": collector.get_selection_freq_scores,
        "preselect_prob": collector.get_preselect_prob_scores,
        "conditional_prob": collector.get_conditional_prob_scores,
    }
    getter = score_getters.get(merger.config.scoring, collector.get_postselect_prob_scores)
    importance_scores = getter(normalize=True)

    dense_model = merger.merge_experts(
        model,
        importance_scores,
        output_dir=output_dir,
        tie_embeddings=tie_embeddings,
    )

    print(f"Dense model saved to {output_dir}")
    return dense_model
