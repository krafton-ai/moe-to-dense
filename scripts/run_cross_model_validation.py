#!/usr/bin/env python3
"""
Cross-Model Validation: Score-Group-Merge pipeline on DeepSeek-V2-Lite.

Tests 4 scoring methods (SF, CP, AWP, DO-AWP) across two K settings:
  - K=6 (=top_k, 1 expert per routed group, no merging): 2 scaling = 2 configs/scoring
  - K=12 (2 experts per routed group, needs grouping): 5 grouping x 2 scaling = 10 configs/scoring
  Total: 12 configs/scoring x 4 scorings = 48 PPL evaluations

DeepSeek-V2-Lite architecture:
- 27 layers: layer 0 is dense (FFN intermediate=10944), layers 1-26 are MoE
- MoE layers: 64 routed experts (intermediate=1408) + 1 shared MLP (intermediate=2816 = 2x1408)
- Routing: top-6 from 64 routed, shared always active
- Active per token: shared(2816) + 6*routed(1408) = 2816 + 8448 = 11264

Dense student design (K=6, G_routed=6):
- G=8 groups: 2 shared + 6 routed (1 expert each)
- Dense FFN = 8 x 1408 = 11264

Dense student design (K=12, G_routed=6):
- G=8 groups: 2 shared + 6 routed (2 experts each, merged by importance-weighted avg)
- Dense FFN = 8 x 1408 = 11264

Config naming:
- K=6:  merged_{scoring}_k6_{scaling}           e.g. merged_sf_k6_ucp
- K=12: merged_{scoring}_k12_{grouping}_{scaling} e.g. merged_sf_k12_rr_ucp

Usage:
    CUDA_VISIBLE_DEVICES=4 uv run python scripts/run_cross_model_validation.py \\
        --model deepseek-ai/DeepSeek-V2-Lite \\
        --output-dir ./checkpoints/cross_model/deepseek_v2_lite \\
        --top-ks 6 12
"""

import argparse
import gc
import json
import sys
import time
import traceback
from copy import deepcopy
from pathlib import Path

import torch
import torch.nn as nn

project_dir = Path(__file__).resolve().parent.parent
if str(project_dir) not in sys.path:
    sys.path.insert(0, str(project_dir))


# ============================================================
# Standalone grouping functions
# ============================================================
# These are extracted from ExpertMerger in modules/expert_merger.py
# as standalone functions usable with any MoE model's expert weights.
# ============================================================

def group_round_robin(
    expert_indices: list[int],
    importance_scores: torch.Tensor,
    n_groups: int,
    **kwargs,
) -> list[list[int]]:
    """Assign experts to groups via round-robin on descending importance.

    Sort experts by score (descending), then deal into groups cyclically:
    rank 0 -> group 0, rank 1 -> group 1, ..., rank G-1 -> group G-1,
    rank G -> group 0, etc.

    This ensures each group gets a balanced mix of high- and low-ranked experts.

    Args:
        expert_indices: List of selected expert indices.
        importance_scores: Tensor of importance scores (indexed by expert id).
        n_groups: Number of groups to create.
        **kwargs: Ignored (accepted for uniform dispatch interface).

    Returns:
        List of n_groups lists, each containing expert indices for that group.
    """
    sorted_experts = sorted(
        expert_indices,
        key=lambda e: importance_scores[e].item(),
        reverse=True,
    )
    groups: list[list[int]] = [[] for _ in range(n_groups)]
    for rank, expert_idx in enumerate(sorted_experts):
        groups[rank % n_groups].append(expert_idx)
    return groups


def _agglomerative_cluster(
    similarity: torch.Tensor,
    n_clusters: int,
) -> list[list[int]]:
    """Agglomerative clustering with average linkage.

    Args:
        similarity: Pairwise cosine similarity matrix [n, n].
        n_clusters: Target number of clusters.

    Returns:
        List of clusters, each cluster is a list of local (0-indexed) item indices.
    """
    n = similarity.shape[0]
    if n <= n_clusters:
        return [[i] for i in range(n)]

    distance = 1 - similarity

    # Initialize: each item is its own cluster
    clusters: dict[int, list[int]] = {i: [i] for i in range(n)}

    while len(clusters) > n_clusters:
        min_dist = float("inf")
        merge_a, merge_b = -1, -1

        ids = list(clusters.keys())
        for i in range(len(ids)):
            for j in range(i + 1, len(ids)):
                ci, cj = ids[i], ids[j]
                dists = [
                    distance[a, b].item()
                    for a in clusters[ci]
                    for b in clusters[cj]
                ]
                avg_dist = sum(dists) / len(dists)
                if avg_dist < min_dist:
                    min_dist = avg_dist
                    merge_a, merge_b = ci, cj

        clusters[merge_a] = clusters[merge_a] + clusters[merge_b]
        del clusters[merge_b]

    return list(clusters.values())


def group_weight_cluster(
    expert_indices: list[int],
    importance_scores: torch.Tensor,
    n_groups: int,
    *,
    expert_weights: dict[int, torch.Tensor],
    **kwargs,
) -> list[list[int]]:
    """Assign experts to groups by agglomerative clustering on FFN weight vectors.

    Concatenates gate_proj, up_proj, down_proj weights for each expert into a
    single vector, computes pairwise cosine similarity, then clusters.

    Args:
        expert_indices: List of selected expert indices.
        importance_scores: Tensor of importance scores (indexed by expert id).
        n_groups: Number of groups to create.
        expert_weights: {expert_idx: flattened_weight_vector} for each expert.
        **kwargs: Ignored.

    Returns:
        List of n_groups lists of expert indices.
    """
    # Build local index -> expert_idx mapping
    local_vectors = []
    for expert_idx in expert_indices:
        local_vectors.append(expert_weights[expert_idx])
    vectors = torch.stack(local_vectors).float()
    vectors_norm = vectors / vectors.norm(dim=1, keepdim=True).clamp(min=1e-8)
    similarity = vectors_norm @ vectors_norm.T

    local_groups = _agglomerative_cluster(similarity, n_groups)

    groups = []
    for local_indices in local_groups:
        groups.append([expert_indices[i] for i in local_indices])
    return groups


def group_router_cluster(
    expert_indices: list[int],
    importance_scores: torch.Tensor,
    n_groups: int,
    *,
    gate_weight: torch.Tensor,
    **kwargs,
) -> list[list[int]]:
    """Assign experts to groups by clustering on router gate weight columns.

    Each expert has a column in the gate weight matrix [E, hidden].
    Cluster by cosine similarity of these columns.

    Args:
        expert_indices: List of selected expert indices.
        importance_scores: Tensor of importance scores.
        n_groups: Number of groups.
        gate_weight: Gate weight matrix [num_experts, hidden_size].
        **kwargs: Ignored.

    Returns:
        List of n_groups lists of expert indices.
    """
    expert_vectors = gate_weight[expert_indices].float()
    vectors_norm = expert_vectors / expert_vectors.norm(dim=1, keepdim=True).clamp(min=1e-8)
    similarity = vectors_norm @ vectors_norm.T

    local_groups = _agglomerative_cluster(similarity, n_groups)

    groups = []
    for local_indices in local_groups:
        groups.append([expert_indices[i] for i in local_indices])
    return groups


def group_anchor_based(
    expert_indices: list[int],
    importance_scores: torch.Tensor,
    n_groups: int,
    *,
    gate_weight: torch.Tensor,
    **kwargs,
) -> list[list[int]]:
    """Anchor-based grouping (MC-SMoE style dominant expert assignment).

    Pick top-G experts by importance as anchors, then assign each remaining
    expert to the most similar anchor by gate-weight cosine similarity.

    Args:
        expert_indices: List of selected expert indices.
        importance_scores: Tensor of importance scores.
        n_groups: Number of groups.
        gate_weight: Gate weight matrix [num_experts, hidden_size].
        **kwargs: Ignored.

    Returns:
        List of n_groups lists of expert indices.
    """
    sorted_experts = sorted(
        expert_indices,
        key=lambda e: importance_scores[e].item(),
        reverse=True,
    )
    anchors = sorted_experts[:n_groups]
    followers = sorted_experts[n_groups:]

    groups: list[list[int]] = [[a] for a in anchors]

    if followers:
        anchor_vecs = gate_weight[anchors].float()
        follower_vecs = gate_weight[followers].float()
        anchor_norm = anchor_vecs / anchor_vecs.norm(dim=1, keepdim=True).clamp(min=1e-8)
        follower_norm = follower_vecs / follower_vecs.norm(dim=1, keepdim=True).clamp(min=1e-8)
        sim = follower_norm @ anchor_norm.T  # [F, G]
        assignments = sim.argmax(dim=1)  # [F]
        for f_idx, g_idx in enumerate(assignments.tolist()):
            groups[g_idx].append(followers[f_idx])

    return groups


def group_optimal_cluster(
    expert_indices: list[int],
    importance_scores: torch.Tensor,
    n_groups: int,
    *,
    expert_weights: dict[int, torch.Tensor],
    **kwargs,
) -> list[list[int]]:
    """Iterative optimization: start from weight_cluster, swap to minimize within-group distance.

    Start with agglomerative clustering (weight_cluster), then iteratively swap
    expert pairs between groups if the swap reduces total within-group distance.
    Converges to a local minimum.

    Args:
        expert_indices: List of selected expert indices.
        importance_scores: Tensor of importance scores.
        n_groups: Number of groups.
        expert_weights: {expert_idx: flattened_weight_vector}.
        **kwargs: Ignored.

    Returns:
        List of n_groups lists of expert indices.
    """
    # Start from weight_cluster
    groups = group_weight_cluster(
        expert_indices, importance_scores, n_groups,
        expert_weights=expert_weights,
    )

    # Build pairwise distance matrix for all selected experts
    local_vectors = []
    idx_to_local = {}
    for local_i, expert_idx in enumerate(expert_indices):
        local_vectors.append(expert_weights[expert_idx])
        idx_to_local[expert_idx] = local_i
    vectors = torch.stack(local_vectors).float()
    vectors_norm = vectors / vectors.norm(dim=1, keepdim=True).clamp(min=1e-8)
    # Distance = 1 - cosine_similarity
    distance = 1 - (vectors_norm @ vectors_norm.T)

    def _total_within_group_distance(grps: list[list[int]]) -> float:
        """Compute total within-group pairwise distance."""
        total = 0.0
        for grp in grps:
            for i in range(len(grp)):
                for j in range(i + 1, len(grp)):
                    li = idx_to_local[grp[i]]
                    lj = idx_to_local[grp[j]]
                    total += distance[li, lj].item()
        return total

    # Iterative swap optimization (max 50 iterations to bound runtime)
    max_iters = 50
    for _ in range(max_iters):
        improved = False
        for gi in range(len(groups)):
            for gj in range(gi + 1, len(groups)):
                for ei_pos in range(len(groups[gi])):
                    for ej_pos in range(len(groups[gj])):
                        # Try swapping groups[gi][ei_pos] <-> groups[gj][ej_pos]
                        current_cost = _total_within_group_distance(groups)

                        # Perform swap
                        groups[gi][ei_pos], groups[gj][ej_pos] = (
                            groups[gj][ej_pos], groups[gi][ei_pos]
                        )
                        new_cost = _total_within_group_distance(groups)

                        if new_cost < current_cost - 1e-8:
                            improved = True
                        else:
                            # Revert swap
                            groups[gi][ei_pos], groups[gj][ej_pos] = (
                                groups[gj][ej_pos], groups[gi][ei_pos]
                            )
        if not improved:
            break

    return groups


# Grouping method registry
GROUPING_METHODS = {
    "round_robin": group_round_robin,
    "weight_cluster": group_weight_cluster,
    "router_cluster": group_router_cluster,
    "anchor_based": group_anchor_based,
    "optimal_cluster": group_optimal_cluster,
}

# Short names for config naming
GROUPING_ABBREV = {
    "round_robin": "rr",
    "weight_cluster": "wc",
    "router_cluster": "rc",
    "anchor_based": "ab",
    "optimal_cluster": "oc",
}


def assign_groups(
    method: str,
    expert_indices: list[int],
    importance_scores: torch.Tensor,
    n_groups: int,
    *,
    expert_weights: dict[int, torch.Tensor] | None = None,
    gate_weight: torch.Tensor | None = None,
    gram_matrix: torch.Tensor | None = None,
) -> list[list[int]]:
    """Dispatch to the appropriate grouping function.

    Args:
        method: One of 'round_robin', 'weight_cluster', 'router_cluster',
            'anchor_based', 'optimal_cluster'.
        expert_indices: List of selected expert indices.
        importance_scores: [num_experts] importance scores.
        n_groups: Target number of groups.
        expert_weights: {expert_idx: flattened_weight_vector}. Required for
            weight_cluster and optimal_cluster.
        gate_weight: [num_experts, hidden] gate weight matrix. Required for
            router_cluster and anchor_based.
        gram_matrix: [num_experts, num_experts] Gram matrix. Not currently used
            by any grouping but accepted for future extensibility.

    Returns:
        List of n_groups lists of expert indices.

    Raises:
        ValueError: If method is unknown.
        RuntimeError: If required data is missing.
    """
    if method not in GROUPING_METHODS:
        raise ValueError(
            f"Unknown grouping method '{method}'. "
            f"Valid options: {list(GROUPING_METHODS.keys())}"
        )

    # Validate required data
    if method in ("weight_cluster", "optimal_cluster") and expert_weights is None:
        raise RuntimeError(
            f"Grouping method '{method}' requires expert_weights. "
            "Pass expert_weights={expert_idx: flattened_weight_vector}."
        )
    if method in ("router_cluster", "anchor_based") and gate_weight is None:
        raise RuntimeError(
            f"Grouping method '{method}' requires gate_weight. "
            "Pass gate_weight tensor [num_experts, hidden]."
        )

    fn = GROUPING_METHODS[method]
    return fn(
        expert_indices,
        importance_scores,
        n_groups,
        expert_weights=expert_weights,
        gate_weight=gate_weight,
        gram_matrix=gram_matrix,
    )


# ============================================================
# Helper: extract expert metadata from DeepSeek model
# ============================================================

def extract_expert_weights_for_layer(
    src_state: dict[str, torch.Tensor],
    layer_idx: int,
    expert_indices: list[int],
) -> dict[int, torch.Tensor]:
    """Extract flattened weight vectors for selected experts in a layer.

    Concatenates gate_proj, up_proj, down_proj weights into a single vector
    per expert. Used by weight_cluster and optimal_cluster grouping.

    Args:
        src_state: Model state dict.
        layer_idx: Layer index (1-26 for DeepSeek-V2-Lite MoE layers).
        expert_indices: List of expert indices to extract.

    Returns:
        {expert_idx: flattened_weight_tensor} for each requested expert.
    """
    result = {}
    for expert_idx in expert_indices:
        parts = []
        for proj in ["gate_proj", "up_proj", "down_proj"]:
            key = f"model.layers.{layer_idx}.mlp.experts.{expert_idx}.{proj}.weight"
            if key in src_state:
                parts.append(src_state[key].float().flatten())
        if parts:
            result[expert_idx] = torch.cat(parts)
    return result


def extract_gate_weight_for_layer(
    model: nn.Module,
    layer_idx: int,
) -> torch.Tensor | None:
    """Extract the gate weight matrix for a MoE layer.

    DeepSeek-V2-Lite uses MoEGate with a .weight attribute of shape [E, hidden].

    Args:
        model: The DeepSeek-V2-Lite model.
        layer_idx: Layer index.

    Returns:
        Gate weight tensor [num_experts, hidden_size], or None if not found.
    """
    for name, module in model.named_modules():
        if (name == f"model.layers.{layer_idx}.mlp.gate"
                and hasattr(module, "weight")):
            return module.weight.data.clone().cpu()
    return None


# ============================================================
# Dense student builder
# ============================================================

def build_deepseek_dense_student(
    model: nn.Module,
    selected_routed_indices: dict[int, list[int]],
    tokenizer,
    cp_scores: dict[int, torch.Tensor] | None = None,
    importance_scores: dict[int, torch.Tensor] | None = None,
    scaling: str = "proportional_cp",
    groups: dict[int, list[list[int]]] | None = None,
    output_dir: str | Path | None = None,
) -> nn.Module:
    """Build a dense student from DeepSeek-V2-Lite MoE model.

    Architecture:
    - Layer 0: copy dense FFN, zero-pad to target intermediate (11264)
    - Layers 1-26: merge shared expert (split into 2 groups) + G_routed groups
      from selected routed experts
    - G=8 groups total (2 shared + 6 routed), each intermediate=1408

    When groups is None (K = top_k = 6, one expert per routed group):
    - Each routed group = one selected expert, no merging needed.

    When groups is provided (K > top_k, multiple experts per routed group):
    - Each routed group = importance-weighted average of constituent experts.
    - gate_proj, up_proj: weighted average of expert projections
    - down_proj: weighted average with CP-based scaling per group

    Scaling modes for down_proj (shared groups always get 1.0):
    - "uniform_cp": all routed groups scaled by mean CP of ALL selected experts
    - "proportional_cp": each routed group scaled by mean CP of its constituent experts

    Args:
        model: Source DeepSeek-V2-Lite model.
        selected_routed_indices: {layer_idx: [K expert indices]} for MoE layers (1-26).
        tokenizer: Tokenizer to save with checkpoint.
        cp_scores: {layer_idx: tensor[num_experts]} raw conditional probabilities.
        importance_scores: {layer_idx: tensor[num_experts]} for weighting merges
            within multi-expert groups. Falls back to cp_scores if None.
        scaling: "uniform_cp" or "proportional_cp".
        groups: {layer_idx: [[expert_ids_group_0], ..., [expert_ids_group_G_routed-1]]}.
            Pre-computed grouping for multi-expert case. If None, each selected
            expert gets its own group (K = G_routed).
        output_dir: If provided, save checkpoint here.

    Returns:
        Dense HuggingFace model.
    """
    src_config = model.config
    src_state = model.state_dict()

    expert_ff = src_config.moe_intermediate_size  # 1408
    n_shared_groups = 2  # shared expert (2816) split into 2 groups of 1408
    G_routed = src_config.num_experts_per_tok  # 6 routed groups
    G = n_shared_groups + G_routed  # 8 total groups
    target_ff = G * expert_ff  # 11264
    hidden = src_config.hidden_size  # 2048
    num_layers = src_config.num_hidden_layers  # 27
    dense_layer0_ff = src_config.intermediate_size  # 10944
    pad_size = target_ff - dense_layer0_ff  # 320

    # Determine K from selected_routed_indices
    first_moe = min(selected_routed_indices.keys())
    K = len(selected_routed_indices[first_moe])
    has_groups = groups is not None

    print(f"Building dense student: {num_layers} layers, FFN={target_ff}, K={K}, scaling={scaling}")
    print(f"  Layer 0: dense FFN {dense_layer0_ff} -> zero-pad to {target_ff} (+{pad_size})")
    if has_groups:
        print(f"  Layers 1-26: shared(2x{expert_ff}) + {G_routed} routed groups "
              f"(K={K} experts merged into {G_routed} groups)")
    else:
        print(f"  Layers 1-26: shared(2x{expert_ff}) + {K}x routed({expert_ff})")

    # Use importance_scores for weighting if available, otherwise use cp_scores
    merge_weights = importance_scores if importance_scores is not None else cp_scores

    # Build dense config
    dense_config = deepcopy(src_config)
    dense_config.intermediate_size = target_ff
    dense_config.n_routed_experts = None

    # Build state dict
    dense_state = {}

    # Copy global weights (embeddings, final norm, lm_head)
    for key, param in src_state.items():
        if not key.startswith("model.layers."):
            dense_state[key] = param.clone()

    for layer_idx in range(num_layers):
        src_prefix = f"model.layers.{layer_idx}."
        dst_prefix = f"model.layers.{layer_idx}."

        # Copy attention + layernorm weights
        for key, param in src_state.items():
            if not key.startswith(src_prefix):
                continue
            suffix = key[len(src_prefix):]
            if suffix.startswith("self_attn.") or suffix.endswith("_layernorm.weight"):
                dense_state[dst_prefix + suffix] = param.clone()

        if layer_idx == 0:
            # Layer 0: dense MLP, zero-pad to target_ff
            for proj in ["gate_proj", "up_proj"]:
                key = f"{src_prefix}mlp.{proj}.weight"
                w = src_state[key]  # [10944, 2048]
                padded = torch.zeros(target_ff, hidden, dtype=w.dtype, device=w.device)
                padded[:dense_layer0_ff, :] = w
                dense_state[f"{dst_prefix}mlp.{proj}.weight"] = padded

            down_key = f"{src_prefix}mlp.down_proj.weight"
            w = src_state[down_key]  # [2048, 10944]
            padded = torch.zeros(hidden, target_ff, dtype=w.dtype, device=w.device)
            padded[:, :dense_layer0_ff] = w
            dense_state[f"{dst_prefix}mlp.down_proj.weight"] = padded

        else:
            # MoE layer: merge shared + selected routed into dense FFN
            selected = selected_routed_indices.get(layer_idx, list(range(K)))
            layer_groups = groups[layer_idx] if has_groups else None

            # Validate group consistency
            if layer_groups is not None:
                assert len(layer_groups) == G_routed, (
                    f"Layer {layer_idx}: expected {G_routed} routed groups, "
                    f"got {len(layer_groups)}"
                )
                group_experts = set()
                for grp in layer_groups:
                    group_experts.update(grp)
                assert group_experts == set(selected), (
                    f"Layer {layer_idx}: group experts {group_experts} != "
                    f"selected {set(selected)}"
                )

            for proj in ["gate_proj", "up_proj"]:
                parts = []

                # First 2 groups: from shared expert (split 2816 into 2x1408)
                shared_key = f"{src_prefix}mlp.shared_experts.{proj}.weight"
                shared_w = src_state[shared_key]  # [2816, 2048]
                parts.append(shared_w[:expert_ff, :])   # group 0
                parts.append(shared_w[expert_ff:, :])    # group 1

                # Routed groups
                if layer_groups is None:
                    # K = G_routed: one expert per group
                    for exp_idx in selected:
                        exp_key = f"{src_prefix}mlp.experts.{exp_idx}.{proj}.weight"
                        parts.append(src_state[exp_key])  # [1408, 2048]
                else:
                    # K > G_routed: merge multiple experts per group
                    for grp in layer_groups:
                        grp_tensors = []
                        grp_weights = []
                        for exp_idx in grp:
                            exp_key = f"{src_prefix}mlp.experts.{exp_idx}.{proj}.weight"
                            grp_tensors.append(src_state[exp_key])
                            if merge_weights is not None and layer_idx in merge_weights:
                                grp_weights.append(merge_weights[layer_idx][exp_idx].item())
                            else:
                                grp_weights.append(1.0)
                        # Importance-weighted average
                        w_sum = sum(grp_weights)
                        if w_sum > 0:
                            norm_weights = [w / w_sum for w in grp_weights]
                        else:
                            norm_weights = [1.0 / len(grp)] * len(grp)
                        merged = sum(
                            t * nw for t, nw in zip(grp_tensors, norm_weights)
                        )
                        parts.append(merged)

                dense_state[f"{dst_prefix}mlp.{proj}.weight"] = torch.cat(parts, dim=0)

            # down_proj: [2048, 11264] with per-group scaling
            down_parts = []

            shared_down_key = f"{src_prefix}mlp.shared_experts.down_proj.weight"
            shared_down = src_state[shared_down_key]  # [2048, 2816]
            down_parts.append(shared_down[:, :expert_ff])   # [2048, 1408]
            down_parts.append(shared_down[:, expert_ff:])    # [2048, 1408]

            if layer_groups is None:
                # K = G_routed: one expert per group
                for exp_idx in selected:
                    exp_key = f"{src_prefix}mlp.experts.{exp_idx}.down_proj.weight"
                    down_parts.append(src_state[exp_key])
            else:
                # K > G_routed: merge multiple experts per group
                for grp in layer_groups:
                    grp_tensors = []
                    grp_weights = []
                    for exp_idx in grp:
                        exp_key = f"{src_prefix}mlp.experts.{exp_idx}.down_proj.weight"
                        grp_tensors.append(src_state[exp_key])
                        if merge_weights is not None and layer_idx in merge_weights:
                            grp_weights.append(merge_weights[layer_idx][exp_idx].item())
                        else:
                            grp_weights.append(1.0)
                    w_sum = sum(grp_weights)
                    if w_sum > 0:
                        norm_weights = [w / w_sum for w in grp_weights]
                    else:
                        norm_weights = [1.0 / len(grp)] * len(grp)
                    merged = sum(
                        t * nw for t, nw in zip(grp_tensors, norm_weights)
                    )
                    down_parts.append(merged)

            # Compute per-group scaling for down_proj
            shared_scales = [1.0, 1.0]  # shared expert halves: always weight 1.0

            if cp_scores is not None and layer_idx in cp_scores:
                layer_cp = cp_scores[layer_idx]

                if layer_groups is None:
                    # K = G_routed: one expert per group, use per-expert CP
                    expert_cps = [layer_cp[idx].item() for idx in selected]
                else:
                    # K > G_routed: use mean CP of constituent experts per group
                    expert_cps = []
                    for grp in layer_groups:
                        grp_cp = [layer_cp[idx].item() for idx in grp]
                        expert_cps.append(sum(grp_cp) / len(grp_cp))

                all_selected_cps = [layer_cp[idx].item() for idx in selected]
                avg_cp_all = sum(all_selected_cps) / len(all_selected_cps)

                if scaling == "uniform_cp":
                    routed_scales = [avg_cp_all] * len(expert_cps)
                else:  # proportional_cp
                    routed_scales = expert_cps
            else:
                routed_scales = [1.0 / G] * G_routed

            group_scales = shared_scales + routed_scales

            scaled_down_parts = []
            for part, scale in zip(down_parts, group_scales):
                scaled_down_parts.append(part * scale)
            dense_state[f"{dst_prefix}mlp.down_proj.weight"] = torch.cat(
                scaled_down_parts, dim=1
            )

    # Create model from config
    model_class = type(model)
    dense_model = model_class(dense_config).to(dtype=next(model.parameters()).dtype)

    missing, unexpected = dense_model.load_state_dict(dense_state, strict=False)
    if missing:
        print(f"  WARNING: {len(missing)} missing keys: {missing[:5]}")
    if unexpected:
        print(f"  WARNING: {len(unexpected)} unexpected keys: {unexpected[:5]}")

    total_params = sum(p.numel() for p in dense_model.parameters())
    print(f"  Dense student: {total_params:,} params ({total_params/1e9:.2f}B)")

    if output_dir:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        dense_model.save_pretrained(output_dir)
        tokenizer.save_pretrained(output_dir)

        # Serialize groups for merge_info
        groups_serializable = None
        if has_groups:
            groups_serializable = {
                str(k): [list(grp) for grp in v]
                for k, v in groups.items()
            }

        with open(output_dir / "merge_info.json", "w") as f:
            json.dump({
                "source_model": "deepseek-ai/DeepSeek-V2-Lite",
                "G": G, "G_routed": G_routed,
                "K": K, "expert_ff": expert_ff,
                "target_ff": target_ff,
                "scaling": scaling,
                "selected_routed": {str(k): v for k, v in selected_routed_indices.items()},
                "groups": groups_serializable,
                "total_params": total_params,
            }, f, indent=2)
        print(f"  Saved to {output_dir}")

    return dense_model


# ============================================================
# Main: expanded grid search
# ============================================================

def main():
    parser = argparse.ArgumentParser(
        description="Cross-model validation (DeepSeek-V2-Lite) with expanded grid search"
    )
    parser.add_argument("--model", default="deepseek-ai/DeepSeek-V2-Lite")
    parser.add_argument("--output-dir", default="./checkpoints/cross_model/deepseek_v2_lite")
    parser.add_argument("--calibration-samples", type=int, default=512)
    parser.add_argument("--eval-samples", type=int, default=128)
    parser.add_argument("--scorings", nargs="+",
                        default=["selection_freq", "conditional_prob", "reap", "do_awp"],
                        help="Scoring methods to test")
    parser.add_argument("--scalings", nargs="+",
                        default=["uniform_cp", "proportional_cp"],
                        help="DP scaling modes: uniform_cp, proportional_cp")
    parser.add_argument("--top-ks", nargs="+", type=int, default=[6, 12],
                        help="K values to test (default: 6 12). "
                             "K=top_k (6) means 1 expert/group; K>top_k needs grouping.")
    parser.add_argument("--groupings", nargs="+",
                        default=["round_robin", "weight_cluster", "router_cluster",
                                 "anchor_based", "optimal_cluster"],
                        help="Grouping methods for K > top_k")
    args = parser.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer
    from modules.expert_importance import ExpertImportanceCollector

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Count total configs
    model_top_k = 6  # DeepSeek-V2-Lite top-k
    n_configs = 0
    for K in args.top_ks:
        if K == model_top_k:
            n_configs += len(args.scorings) * len(args.scalings)
        else:
            n_configs += len(args.scorings) * len(args.groupings) * len(args.scalings)

    print("=" * 70)
    print(f"Cross-Model Validation: {args.model}")
    print(f"Scorings: {args.scorings}")
    print(f"Top-Ks: {args.top_ks}")
    print(f"Groupings: {args.groupings}")
    print(f"Scalings: {args.scalings}")
    print(f"Total configs: {n_configs}")
    print("=" * 70)

    # ============================================================
    # [1/7] Load model
    # ============================================================
    print(f"\n[1/7] Loading {args.model}...")
    t0 = time.time()
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.bfloat16,
        device_map="auto", trust_remote_code=True,
    )
    model.eval()

    config = model.config
    num_layers = config.num_hidden_layers  # 27
    n_routed = config.n_routed_experts     # 64
    top_k = config.num_experts_per_tok     # 6
    n_shared = config.n_shared_experts     # 2 (but shared_expert_intermediate = 2*expert_ff)
    expert_ff = config.moe_intermediate_size  # 1408
    G_routed = top_k                       # 6 routed groups
    G = G_routed + 2                       # 8 total (2 shared + 6 routed)

    print(f"  Loaded in {time.time()-t0:.0f}s")
    print(f"  {num_layers} layers (layer 0 dense, 1-26 MoE)")
    print(f"  {n_routed} routed experts (top-{top_k}) + shared expert (2x{expert_ff})")
    print(f"  Dense student: G={G} groups ({G_routed} routed), FFN={G * expert_ff}")

    # ============================================================
    # [2/7] Collect routing statistics
    # ============================================================
    print(f"\n[2/7] Collecting routing statistics ({args.calibration_samples} samples)...")
    scores_path = output_dir / "importance_scores.json"

    collector = ExpertImportanceCollector.__new__(ExpertImportanceCollector)
    collector.model = model
    collector.num_experts = n_routed
    collector.top_k = top_k
    collector.layer_stats = {}
    collector.hooks = []

    if scores_path.exists():
        collector.load(scores_path)
        print(f"  Loaded cached scores from {scores_path}")
    else:
        from modules.expert_importance import LayerExpertStats

        hooks = []
        for name, module in model.named_modules():
            if name.endswith(".mlp.gate") and type(module).__name__ == "MoEGate":
                parts = name.split(".")
                layer_idx = None
                for i, p in enumerate(parts):
                    if p == "layers" and i + 1 < len(parts):
                        try:
                            layer_idx = int(parts[i + 1])
                            break
                        except ValueError:
                            continue
                if layer_idx is None:
                    continue

                def make_hook(lidx):
                    def hook(mod, args, output):
                        hidden = args[0]
                        h = hidden.view(-1, hidden.shape[-1])
                        logits = torch.nn.functional.linear(
                            h.float(), mod.weight.float()
                        )
                        probs = torch.softmax(logits, dim=-1)
                        top_probs, top_indices = torch.topk(probs, top_k, dim=-1)

                        if lidx not in collector.layer_stats:
                            collector.layer_stats[lidx] = LayerExpertStats(
                                layer_idx=lidx, num_experts=n_routed,
                            )
                        stats = collector.layer_stats[lidx]
                        T = probs.shape[0]
                        all_probs_sum = probs.sum(dim=0).cpu()

                        for e in range(n_routed):
                            stats.expert_stats[e].total_tokens += T
                            stats.expert_stats[e].total_routing_prob_sum += all_probs_sum[e].item()

                        top_indices_flat = top_indices.reshape(-1, top_k)
                        top_probs_flat = top_probs.reshape(-1, top_k)
                        for k_idx in range(top_k):
                            selected_experts = top_indices_flat[:, k_idx].cpu()
                            selected_probs = top_probs_flat[:, k_idx].cpu()
                            for e_idx in selected_experts.unique().tolist():
                                mask = selected_experts == e_idx
                                stats.expert_stats[e_idx].selected_count += mask.sum().item()
                                stats.expert_stats[e_idx].routing_prob_sum += selected_probs[mask].sum().item()
                    return hook

                handle = module.register_forward_hook(make_hook(layer_idx))
                hooks.append(handle)

        print(f"  Registered {len(hooks)} MoEGate hooks")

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

        t0 = time.time()
        model.eval()
        samples = 0
        with torch.no_grad():
            for input_ids, attention_mask in dataloader:
                model(input_ids=input_ids.to("cuda:0"),
                      attention_mask=attention_mask.to("cuda:0"),
                      use_cache=False)
                samples += 1
                if samples >= args.calibration_samples:
                    break
                if samples % 50 == 0:
                    print(f"    {samples}/{args.calibration_samples} samples...")

        for h in hooks:
            h.remove()

        collector.save(scores_path)
        print(f"  Collected in {time.time()-t0:.0f}s "
              f"({len(collector.layer_stats)} layers), saved to {scores_path}")

    # ============================================================
    # [3/7] Collect Gram matrices (if needed)
    # ============================================================
    gram_path = output_dir / "gram_matrices.pt"
    grams = None

    if any(s in args.scorings for s in ["reap", "do_awp"]):
        print(f"\n[3/7] Collecting Gram matrices...")
        if gram_path.exists():
            grams = torch.load(gram_path, map_location="cpu", weights_only=True)
            print(f"  Loaded {len(grams)} layer Grams from {gram_path}")
        else:
            from modules.gram_logdet import GramCollector
            from datasets import load_dataset
            from torch.utils.data import DataLoader, TensorDataset

            if not hasattr(model.config, "num_experts"):
                model.config.num_experts = n_routed

            gram_collector = GramCollector(model)

            calib_dataset = load_dataset("wikitext", "wikitext-103-raw-v1", split="train")
            calib_texts = [t for t in calib_dataset["text"]
                           if t and len(t.strip()) > 100][:256]
            encodings = tokenizer(
                calib_texts, truncation=True, max_length=2048,
                padding="max_length", return_tensors="pt",
            )
            dataset = TensorDataset(encodings["input_ids"], encodings["attention_mask"])
            dataloader = DataLoader(dataset, batch_size=1, shuffle=False)

            class DictDL2:
                def __init__(self, dl):
                    self.dl = dl
                def __iter__(self):
                    for ids, mask in self.dl:
                        yield {"input_ids": ids, "attention_mask": mask, "use_cache": False}
                def __len__(self):
                    return len(self.dl)

            t0 = time.time()
            grams = gram_collector.collect(DictDL2(dataloader), max_samples=256)
            torch.save(grams, gram_path)
            print(f"  Collected in {time.time()-t0:.0f}s, saved to {gram_path}")
    else:
        print(f"\n[3/7] Gram matrices not needed -- skipping")

    # ============================================================
    # [4/7] Build scoring functions
    # ============================================================
    print(f"\n[4/7] Computing scoring functions...")

    from modules.gram_logdet import compute_reap_scores, compute_gram_logdet_scores

    cp_scores_norm = collector.get_conditional_prob_scores(normalize=True)
    sf_scores_norm = collector.get_selection_freq_scores(normalize=True)
    cp_scores_raw = collector.get_conditional_prob_scores(normalize=False)

    # For DO-AWP at different K values, we need to recompute with each K
    # Build base scores that are K-independent first
    scoring_funcs = {}
    if "selection_freq" in args.scorings:
        scoring_funcs["SF"] = sf_scores_norm
    if "conditional_prob" in args.scorings:
        scoring_funcs["CP"] = cp_scores_norm
    if "reap" in args.scorings and grams:
        scoring_funcs["AWP"] = compute_reap_scores(cp_scores_norm, grams)

    # DO-AWP needs K-specific computation (greedy log-det selects exactly K)
    # We'll compute it per-K in the main loop below
    need_do_awp = "do_awp" in args.scorings and grams is not None

    scaling_abbrev = {"uniform_cp": "ucp", "proportional_cp": "pcp"}
    scoring_slug_map = {"SF": "sf", "CP": "cp", "AWP": "awp", "DO-AWP": "do_awp"}

    # ============================================================
    # [5/7] Prepare eval
    # ============================================================
    print(f"\n[5/7] Preparing evaluation ({args.eval_samples} samples)...")

    from datasets import load_dataset
    eval_dataset = load_dataset("wikitext", "wikitext-2-raw-v1", split="test")
    eval_texts = [t for t in eval_dataset["text"]
                  if t and len(t.strip()) > 50][:args.eval_samples]

    def eval_ppl(m):
        """Evaluate perplexity on wikitext-2 test set."""
        m.eval()
        total_loss = total_tokens = 0
        with torch.no_grad():
            for text in eval_texts:
                enc = tokenizer(text, truncation=True, max_length=2048,
                                return_tensors="pt").to("cuda:0")
                if enc["input_ids"].shape[1] < 2:
                    continue
                out = m(**enc, labels=enc["input_ids"], use_cache=False)
                seq_len = enc["input_ids"].shape[1] - 1
                total_loss += out.loss.item() * seq_len
                total_tokens += seq_len
        if total_tokens == 0:
            return float("inf")
        return torch.exp(torch.tensor(total_loss / total_tokens)).item()

    # ============================================================
    # [6/7] Main grid search loop
    # ============================================================
    print(f"\n[6/7] Running grid search ({n_configs} configs)...")

    src_state = model.state_dict()  # Cache for grouping weight extraction

    # Pre-extract gate weights for all MoE layers (used by RC, AB grouping)
    gate_weights_cache: dict[int, torch.Tensor] = {}
    for layer_idx in sorted(cp_scores_norm.keys()):
        gw = extract_gate_weight_for_layer(model, layer_idx)
        if gw is not None:
            gate_weights_cache[layer_idx] = gw

    results = []
    config_idx = 0

    for K in args.top_ks:
        # For K = top_k: no grouping needed (1 expert per routed group)
        # For K > top_k: iterate over grouping methods
        if K == top_k:
            grouping_methods = [None]  # sentinel: no grouping
        else:
            grouping_methods = args.groupings

        # Compute DO-AWP scores for this K if needed
        do_awp_scores_for_K = None
        if need_do_awp:
            awp_base = compute_reap_scores(cp_scores_norm, grams)
            do_awp_scores_for_K = compute_gram_logdet_scores(
                awp_base, grams, top_k=K
            )

        for scoring_name, scores in list(scoring_funcs.items()):
            # Select top-K routed experts per MoE layer
            selected_all_layers: dict[int, list[int]] = {}
            for layer_idx in sorted(scores.keys()):
                layer_scores = scores[layer_idx]
                _, top_indices = torch.topk(layer_scores, min(K, n_routed))
                selected_all_layers[layer_idx] = sorted(top_indices.tolist())

            for grouping_method in grouping_methods:
                for scaling_mode in args.scalings:
                    config_idx += 1
                    abbrev = scaling_abbrev[scaling_mode]
                    scoring_slug = scoring_slug_map[scoring_name]

                    if grouping_method is None:
                        config_name = f"{scoring_slug}_k{K}_{abbrev}"
                    else:
                        g_abbrev = GROUPING_ABBREV[grouping_method]
                        config_name = f"{scoring_slug}_k{K}_{g_abbrev}_{abbrev}"

                    print(f"\n  --- [{config_idx}/{n_configs}] {config_name} "
                          f"(K={K}, {scoring_name}"
                          f"{', ' + grouping_method if grouping_method else ''}"
                          f", {scaling_mode}) ---")

                    save_dir = output_dir / f"merged_{config_name}"
                    t0 = time.time()

                    if (save_dir / "config.json").exists():
                        print(f"  Already exists -- loading for PPL eval")
                        try:
                            from transformers import AutoModelForCausalLM as AML
                            merged = AML.from_pretrained(
                                save_dir, torch_dtype=torch.bfloat16,
                                device_map="cuda:0", trust_remote_code=True,
                            )
                            ppl = eval_ppl(merged)
                            del merged
                            gc.collect()
                            torch.cuda.empty_cache()
                        except Exception:
                            ppl = float("nan")
                    else:
                        try:
                            # Compute group assignments if K > top_k
                            layer_groups = None
                            if grouping_method is not None:
                                layer_groups = {}
                                for layer_idx in sorted(selected_all_layers.keys()):
                                    selected = selected_all_layers[layer_idx]
                                    layer_scores_tensor = scores[layer_idx]

                                    # Extract data needed for grouping
                                    ew = None
                                    gw = None
                                    if grouping_method in ("weight_cluster", "optimal_cluster"):
                                        ew = extract_expert_weights_for_layer(
                                            src_state, layer_idx, selected
                                        )
                                    if grouping_method in ("router_cluster", "anchor_based"):
                                        gw = gate_weights_cache.get(layer_idx)

                                    layer_groups[layer_idx] = assign_groups(
                                        method=grouping_method,
                                        expert_indices=selected,
                                        importance_scores=layer_scores_tensor,
                                        n_groups=G_routed,
                                        expert_weights=ew,
                                        gate_weight=gw,
                                    )

                            merged = build_deepseek_dense_student(
                                model, selected_all_layers, tokenizer,
                                cp_scores=cp_scores_raw,
                                importance_scores=scores,
                                scaling=scaling_mode,
                                groups=layer_groups,
                                output_dir=save_dir,
                            )
                            merged = merged.to("cuda:0")
                            ppl = eval_ppl(merged)

                            del merged
                            gc.collect()
                            torch.cuda.empty_cache()

                        except Exception as e:
                            print(f"  FAILED: {e}")
                            traceback.print_exc()
                            ppl = float("inf")

                    elapsed = time.time() - t0
                    ppl_str = f"{ppl:,.0f}" if ppl < 1e8 else "BAD"
                    print(f"  PPL: {ppl_str} ({elapsed:.0f}s)")

                    results.append({
                        "config": config_name,
                        "scoring": scoring_name,
                        "K": K,
                        "grouping": grouping_method,
                        "scaling": scaling_mode,
                        "G": G, "G_routed": G_routed,
                        "ppl": ppl,
                    })

        # Also run DO-AWP scoring for this K if needed
        if do_awp_scores_for_K is not None:
            scoring_name = "DO-AWP"
            scores = do_awp_scores_for_K

            selected_all_layers = {}
            for layer_idx in sorted(scores.keys()):
                layer_scores = scores[layer_idx]
                _, top_indices = torch.topk(layer_scores, min(K, n_routed))
                selected_all_layers[layer_idx] = sorted(top_indices.tolist())

            for grouping_method in grouping_methods:
                for scaling_mode in args.scalings:
                    config_idx += 1
                    abbrev = scaling_abbrev[scaling_mode]
                    scoring_slug = scoring_slug_map[scoring_name]

                    if grouping_method is None:
                        config_name = f"{scoring_slug}_k{K}_{abbrev}"
                    else:
                        g_abbrev = GROUPING_ABBREV[grouping_method]
                        config_name = f"{scoring_slug}_k{K}_{g_abbrev}_{abbrev}"

                    print(f"\n  --- [{config_idx}/{n_configs}] {config_name} "
                          f"(K={K}, {scoring_name}"
                          f"{', ' + grouping_method if grouping_method else ''}"
                          f", {scaling_mode}) ---")

                    save_dir = output_dir / f"merged_{config_name}"
                    t0 = time.time()

                    if (save_dir / "config.json").exists():
                        print(f"  Already exists -- loading for PPL eval")
                        try:
                            from transformers import AutoModelForCausalLM as AML
                            merged = AML.from_pretrained(
                                save_dir, torch_dtype=torch.bfloat16,
                                device_map="cuda:0", trust_remote_code=True,
                            )
                            ppl = eval_ppl(merged)
                            del merged
                            gc.collect()
                            torch.cuda.empty_cache()
                        except Exception:
                            ppl = float("nan")
                    else:
                        try:
                            layer_groups = None
                            if grouping_method is not None:
                                layer_groups = {}
                                for layer_idx in sorted(selected_all_layers.keys()):
                                    selected = selected_all_layers[layer_idx]
                                    layer_scores_tensor = scores[layer_idx]

                                    ew = None
                                    gw = None
                                    if grouping_method in ("weight_cluster", "optimal_cluster"):
                                        ew = extract_expert_weights_for_layer(
                                            src_state, layer_idx, selected
                                        )
                                    if grouping_method in ("router_cluster", "anchor_based"):
                                        gw = gate_weights_cache.get(layer_idx)

                                    layer_groups[layer_idx] = assign_groups(
                                        method=grouping_method,
                                        expert_indices=selected,
                                        importance_scores=layer_scores_tensor,
                                        n_groups=G_routed,
                                        expert_weights=ew,
                                        gate_weight=gw,
                                    )

                            merged = build_deepseek_dense_student(
                                model, selected_all_layers, tokenizer,
                                cp_scores=cp_scores_raw,
                                importance_scores=scores,
                                scaling=scaling_mode,
                                groups=layer_groups,
                                output_dir=save_dir,
                            )
                            merged = merged.to("cuda:0")
                            ppl = eval_ppl(merged)

                            del merged
                            gc.collect()
                            torch.cuda.empty_cache()

                        except Exception as e:
                            print(f"  FAILED: {e}")
                            traceback.print_exc()
                            ppl = float("inf")

                    elapsed = time.time() - t0
                    ppl_str = f"{ppl:,.0f}" if ppl < 1e8 else "BAD"
                    print(f"  PPL: {ppl_str} ({elapsed:.0f}s)")

                    results.append({
                        "config": config_name,
                        "scoring": scoring_name,
                        "K": K,
                        "grouping": grouping_method,
                        "scaling": scaling_mode,
                        "G": G, "G_routed": G_routed,
                        "ppl": ppl,
                    })

    # ============================================================
    # [7/7] Summary and analysis
    # ============================================================
    results.sort(key=lambda x: x["ppl"])

    print(f"\n{'='*80}")
    print(f"Pre-distillation PPL Results -- {args.model}")
    print(f"{'='*80}")
    header = (f"{'#':<3} {'Config':<35} {'Scoring':<10} {'K':>3} "
              f"{'Grouping':<16} {'Scaling':<16} {'PPL':>10}")
    print(header)
    print("-" * 95)
    for i, r in enumerate(results):
        ppl_str = f"{r['ppl']:,.0f}" if r["ppl"] < 1e8 else "FAILED"
        marker = " <- BEST" if i == 0 and r["ppl"] < 1e8 else ""
        grouping_str = r["grouping"] if r["grouping"] else "-"
        print(f"{i+1:<3} {r['config']:<35} {r['scoring']:<10} {r['K']:>3} "
              f"{grouping_str:<16} {r['scaling']:<16} {ppl_str:>10}{marker}")

    with open(output_dir / "validation_results_v3.json", "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved results to {output_dir / 'validation_results_v3.json'}")

    # Analysis: scoring hierarchy per K
    print(f"\nScoring hierarchy analysis:")
    for K in args.top_ks:
        k_results = [r for r in results if r["K"] == K and r["ppl"] < 1e8]
        # Average PPL per scoring method
        scoring_ppls: dict[str, list[float]] = {}
        for r in k_results:
            scoring_ppls.setdefault(r["scoring"], []).append(r["ppl"])
        if scoring_ppls:
            sorted_scoring = sorted(
                scoring_ppls.items(), key=lambda x: sum(x[1]) / len(x[1])
            )
            order = [f"{s}({sum(ppls)/len(ppls):.0f})" for s, ppls in sorted_scoring]
            print(f"  K={K}: {' > '.join(order)}")

    # Analysis: grouping hierarchy (K>top_k only)
    for K in args.top_ks:
        if K == top_k:
            continue
        k_results = [r for r in results if r["K"] == K and r["ppl"] < 1e8]
        grouping_ppls: dict[str, list[float]] = {}
        for r in k_results:
            if r["grouping"]:
                grouping_ppls.setdefault(r["grouping"], []).append(r["ppl"])
        if grouping_ppls:
            sorted_grouping = sorted(
                grouping_ppls.items(), key=lambda x: sum(x[1]) / len(x[1])
            )
            order = [f"{g}({sum(ppls)/len(ppls):.0f})" for g, ppls in sorted_grouping]
            print(f"  K={K} grouping: {' > '.join(order)}")

    # Best per scoring (for distillation selection)
    print(f"\nBest config per scoring method (for distillation):")
    scoring_bests: dict[str, dict] = {}
    for r in results:
        s = r["scoring"]
        if s not in scoring_bests or r["ppl"] < scoring_bests[s]["ppl"]:
            scoring_bests[s] = r
    for s, r in sorted(scoring_bests.items(), key=lambda x: x[1]["ppl"]):
        print(f"  {s}: {r['config']} (PPL={r['ppl']:.0f})")

    print(f"  Qwen3 expected: DO-AWP > AWP > CP > SF")


if __name__ == "__main__":
    main()
