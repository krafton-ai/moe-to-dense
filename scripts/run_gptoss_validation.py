#!/usr/bin/env python3
"""
Cross-Model Validation: Score-Group-Merge pipeline on GPT-OSS-20B.

Tests 4 scoring methods (SF, CP, AWP, DO-AWP) across two K settings:
  - K=4 (=top_k, 1 expert per group, no merging): 2 scaling = 2 configs/scoring
  - K=8 (2 experts per group, needs grouping): 5 grouping x 2 scaling = 10 configs/scoring
  Total: 12 configs/scoring x 4 scorings = 48 PPL evaluations

GPT-OSS-20B architecture:
- 24 layers, all MoE (no dense layers)
- 32 routed experts, top-4 active, intermediate_size=2880 per expert
- No shared experts
- Batched expert params: gate_up_proj [E, hidden, 2*intermediate], interleaved layout
- Custom activation: gate.clamp(max=7.0) * sigmoid(gate*1.702) * (up+1)
- MXFP4 quantized, router has bias, softmax AFTER top-k

Dense student design (K=4, G=4):
- gate_proj + up_proj: [G * 2880, 2880] = [11520, 2880]
- down_proj: [2880, 11520]
- Architecture: Qwen2ForCausalLM (standard SiLU MLP)

Config naming:
- K=4:  merged_{scoring}_k4_{scaling}           e.g. merged_sf_k4_ucp
- K=8:  merged_{scoring}_k8_{grouping}_{scaling} e.g. merged_sf_k8_rr_ucp

Usage:
    CUDA_VISIBLE_DEVICES=4 uv run python scripts/run_gptoss_validation.py \\
        --model openai/gpt-oss-20b \\
        --output-dir ./checkpoints/cross_model/gpt_oss \\
        --top-ks 4 8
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
# Standalone grouping functions (same as DeepSeek validation)
# ============================================================

def group_round_robin(
    expert_indices: list[int],
    importance_scores: torch.Tensor,
    n_groups: int,
    **kwargs,
) -> list[list[int]]:
    """Round-robin by descending importance."""
    sorted_indices = sorted(expert_indices,
                            key=lambda i: importance_scores[i].item(),
                            reverse=True)
    groups = [[] for _ in range(n_groups)]
    for rank, idx in enumerate(sorted_indices):
        groups[rank % n_groups].append(idx)
    return groups


def group_weight_cluster(
    expert_indices: list[int],
    importance_scores: torch.Tensor,
    n_groups: int,
    expert_weights: dict[int, torch.Tensor] | None = None,
    **kwargs,
) -> list[list[int]]:
    """Agglomerative clustering on weight cosine similarity."""
    if expert_weights is None or len(expert_weights) < 2:
        return group_round_robin(expert_indices, importance_scores, n_groups)

    vectors = []
    valid_indices = []
    for idx in expert_indices:
        if idx in expert_weights:
            vectors.append(expert_weights[idx])
            valid_indices.append(idx)
    if len(vectors) < n_groups:
        return group_round_robin(expert_indices, importance_scores, n_groups)

    vectors = torch.stack(vectors).float()
    norms = vectors.norm(dim=1, keepdim=True).clamp(min=1e-8)
    sim = (vectors / norms) @ (vectors / norms).T

    n = len(valid_indices)
    cluster_ids = list(range(n))
    cluster_map = {i: [i] for i in range(n)}

    while len(set(cluster_ids)) > n_groups:
        best_sim = -float("inf")
        best_i = best_j = -1
        unique_clusters = sorted(set(cluster_ids))
        for ci_idx, ci in enumerate(unique_clusters):
            for cj in unique_clusters[ci_idx + 1:]:
                members_i = [m for m, c in enumerate(cluster_ids) if c == ci]
                members_j = [m for m, c in enumerate(cluster_ids) if c == cj]
                avg_sim = sum(
                    sim[a, b].item() for a in members_i for b in members_j
                ) / (len(members_i) * len(members_j))
                if avg_sim > best_sim:
                    best_sim = avg_sim
                    best_i, best_j = ci, cj
        for m in range(n):
            if cluster_ids[m] == best_j:
                cluster_ids[m] = best_i

    groups_local = {}
    for m, cid in enumerate(cluster_ids):
        groups_local.setdefault(cid, []).append(m)

    return [[valid_indices[m] for m in members]
            for members in groups_local.values()]


def group_router_cluster(
    expert_indices: list[int],
    importance_scores: torch.Tensor,
    n_groups: int,
    gate_weight: torch.Tensor | None = None,
    **kwargs,
) -> list[list[int]]:
    """Cluster by router weight similarity."""
    if gate_weight is None:
        return group_round_robin(expert_indices, importance_scores, n_groups)

    vectors = gate_weight[expert_indices].float()
    norms = vectors.norm(dim=1, keepdim=True).clamp(min=1e-8)
    sim = (vectors / norms) @ (vectors / norms).T

    # Same agglomerative clustering
    n = len(expert_indices)
    cluster_ids = list(range(n))

    while len(set(cluster_ids)) > n_groups:
        best_sim = -float("inf")
        best_i = best_j = -1
        unique_clusters = sorted(set(cluster_ids))
        for ci_idx, ci in enumerate(unique_clusters):
            for cj in unique_clusters[ci_idx + 1:]:
                members_i = [m for m, c in enumerate(cluster_ids) if c == ci]
                members_j = [m for m, c in enumerate(cluster_ids) if c == cj]
                avg_sim = sum(
                    sim[a, b].item() for a in members_i for b in members_j
                ) / (len(members_i) * len(members_j))
                if avg_sim > best_sim:
                    best_sim = avg_sim
                    best_i, best_j = ci, cj
        for m in range(n):
            if cluster_ids[m] == best_j:
                cluster_ids[m] = best_i

    groups_local = {}
    for m, cid in enumerate(cluster_ids):
        groups_local.setdefault(cid, []).append(m)

    return [[expert_indices[m] for m in members]
            for members in groups_local.values()]


def group_anchor_based(
    expert_indices: list[int],
    importance_scores: torch.Tensor,
    n_groups: int,
    gate_weight: torch.Tensor | None = None,
    **kwargs,
) -> list[list[int]]:
    """Anchor-based: top-G experts anchor groups, rest assigned by similarity."""
    if gate_weight is None:
        return group_round_robin(expert_indices, importance_scores, n_groups)

    sorted_by_score = sorted(expert_indices,
                             key=lambda i: importance_scores[i].item(),
                             reverse=True)
    anchors = sorted_by_score[:n_groups]
    remaining = sorted_by_score[n_groups:]

    groups = [[a] for a in anchors]

    if remaining:
        anchor_vecs = gate_weight[anchors].float()
        anchor_norms = anchor_vecs.norm(dim=1, keepdim=True).clamp(min=1e-8)
        anchor_normed = anchor_vecs / anchor_norms

        for idx in remaining:
            vec = gate_weight[idx].float().unsqueeze(0)
            vec_norm = vec / vec.norm(dim=1, keepdim=True).clamp(min=1e-8)
            sims = (vec_norm @ anchor_normed.T).squeeze(0)
            best_group = sims.argmax().item()
            groups[best_group].append(idx)

    return groups


def group_optimal_cluster(
    expert_indices: list[int],
    importance_scores: torch.Tensor,
    n_groups: int,
    expert_weights: dict[int, torch.Tensor] | None = None,
    **kwargs,
) -> list[list[int]]:
    """Optimal cluster: importance-balanced weight clustering."""
    if expert_weights is None:
        return group_round_robin(expert_indices, importance_scores, n_groups)

    # Start with weight clusters, then balance by importance
    base_groups = group_weight_cluster(
        expert_indices, importance_scores, n_groups,
        expert_weights=expert_weights,
    )

    # Balance: move experts from heavy groups to light groups
    group_scores = []
    for grp in base_groups:
        total = sum(importance_scores[i].item() for i in grp)
        group_scores.append(total)

    avg_score = sum(group_scores) / n_groups
    for _ in range(10):  # max 10 rebalancing iterations
        heaviest = max(range(n_groups), key=lambda g: group_scores[g])
        lightest = min(range(n_groups), key=lambda g: group_scores[g])
        if group_scores[heaviest] - group_scores[lightest] < avg_score * 0.3:
            break
        if len(base_groups[heaviest]) <= 1:
            break
        # Move weakest from heaviest to lightest
        weakest_in_heavy = min(
            base_groups[heaviest],
            key=lambda i: importance_scores[i].item()
        )
        base_groups[heaviest].remove(weakest_in_heavy)
        base_groups[lightest].append(weakest_in_heavy)
        group_scores[heaviest] -= importance_scores[weakest_in_heavy].item()
        group_scores[lightest] += importance_scores[weakest_in_heavy].item()

    return base_groups


GROUPING_DISPATCH = {
    "round_robin": group_round_robin,
    "weight_cluster": group_weight_cluster,
    "router_cluster": group_router_cluster,
    "anchor_based": group_anchor_based,
    "optimal_cluster": group_optimal_cluster,
}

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
    expert_weights: dict[int, torch.Tensor] | None = None,
    gate_weight: torch.Tensor | None = None,
) -> list[list[int]]:
    """Dispatch to grouping method."""
    fn = GROUPING_DISPATCH[method]
    return fn(
        expert_indices=expert_indices,
        importance_scores=importance_scores,
        n_groups=n_groups,
        expert_weights=expert_weights,
        gate_weight=gate_weight,
    )


# ============================================================
# GPT-OSS-specific helpers
# ============================================================

def extract_expert_weights_for_layer(
    src_state: dict[str, torch.Tensor],
    layer_idx: int,
    expert_indices: list[int],
) -> dict[int, torch.Tensor]:
    """Extract flattened weight vectors for selected experts.

    GPT-OSS uses batched parameters:
    - gate_up_proj: [E, hidden, 2*intermediate]
    - down_proj: [E, intermediate, hidden]

    We unfuse gate_up into gate + up, then concatenate all projections
    into a single vector per expert for clustering.
    """
    result = {}
    gate_up_key = f"model.layers.{layer_idx}.mlp.experts.gate_up_proj"
    down_key = f"model.layers.{layer_idx}.mlp.experts.down_proj"

    gate_up_all = src_state.get(gate_up_key)  # [E, hidden, 2*intermediate]
    down_all = src_state.get(down_key)        # [E, intermediate, hidden]

    if gate_up_all is None or down_all is None:
        return result

    for expert_idx in expert_indices:
        parts = []
        # Unfuse: interleaved gate_up into gate and up
        fused = gate_up_all[expert_idx].float()  # [hidden, 2*intermediate]
        gate_w = fused[..., ::2].flatten()   # gate columns (even)
        up_w = fused[..., 1::2].flatten()    # up columns (odd)
        down_w = down_all[expert_idx].float().flatten()
        parts = [gate_w, up_w, down_w]
        result[expert_idx] = torch.cat(parts)

    return result


def extract_gate_weight_for_layer(
    model: nn.Module,
    layer_idx: int,
) -> torch.Tensor | None:
    """Extract router weight matrix for a MoE layer.

    GPT-OSS router: GptOssTopKRouter with .weight [E, hidden].
    """
    for name, module in model.named_modules():
        if name == f"model.layers.{layer_idx}.mlp.router":
            if hasattr(module, "weight"):
                return module.weight.data.clone().cpu()
    return None


def build_gptoss_dense_student(
    model: nn.Module,
    selected_indices: dict[int, list[int]],
    tokenizer,
    cp_scores: dict[int, torch.Tensor] | None = None,
    importance_scores: dict[int, torch.Tensor] | None = None,
    scaling: str = "proportional",
    groups: dict[int, list[list[int]]] | None = None,
    output_dir: str | Path | None = None,
) -> nn.Module:
    """Build a dense student from GPT-OSS-20B MoE model.

    Uses GptOssForCausalLM with num_local_experts=1 as the dense student,
    preserving the teacher's exact architecture (custom activation, biases,
    sliding window, YaRN RoPE). The single "expert" contains the merged
    weights from G groups of selected experts.

    Weight format (GPT-OSS batched, 1 expert):
    - gate_up_proj: [1, hidden, 2*G*intermediate] (interleaved: even=gate, odd=up)
    - gate_up_proj_bias: [1, 2*G*intermediate]
    - down_proj: [1, G*intermediate, hidden]
    - down_proj_bias: [1, hidden]
    - router.weight: [1, hidden] (trivial — always selects the single expert)
    - router.bias: [1]

    Args:
        model: Source GPT-OSS-20B model.
        selected_indices: {layer_idx: [K expert indices]} for all layers.
        tokenizer: Tokenizer to save with checkpoint.
        cp_scores: {layer_idx: tensor[E]} raw conditional probabilities.
        importance_scores: {layer_idx: tensor[E]} for weighting merges.
        scaling: "uniform", "proportional", "uniform_cp", or "proportional_cp".
        groups: {layer_idx: [[experts_in_group_0], ...]}.
        output_dir: If provided, save checkpoint here.
    """
    import copy
    from transformers import AutoModelForCausalLM

    src_config = model.config
    src_state = model.state_dict()

    E = src_config.num_local_experts  # 32
    top_k = src_config.num_experts_per_tok  # 4
    expert_ff = src_config.intermediate_size  # 2880
    hidden = src_config.hidden_size  # 2880
    num_layers = src_config.num_hidden_layers  # 24
    G = top_k  # number of groups = top_k = 4

    first_layer = min(selected_indices.keys())
    K = len(selected_indices[first_layer])
    has_groups = groups is not None

    target_ff = G * expert_ff  # 4 * 2880 = 11520

    print(f"Building dense student (GptOssForCausalLM, 1 expert): {num_layers} layers, hidden={hidden}, FFN={target_ff}")
    print(f"  K={K} experts selected, G={G} groups, scaling={scaling}")
    if has_groups:
        print(f"  Using pre-computed group assignments")

    merge_weights = importance_scores if importance_scores is not None else cp_scores

    # Create dense config: GPT-OSS with 1 expert (preserves activation, biases, etc.)
    dense_config = copy.deepcopy(src_config)
    dense_config.num_local_experts = 1
    dense_config.num_experts_per_tok = 1
    dense_config.intermediate_size = target_ff

    # Build state dict
    dense_state = {}

    # Copy global weights (embeddings, final norm, lm_head)
    for key, param in src_state.items():
        if not key.startswith("model.layers."):
            dense_state[key] = param.clone()

    for layer_idx in range(num_layers):
        src_prefix = f"model.layers.{layer_idx}."
        dst_prefix = f"model.layers.{layer_idx}."

        # Copy attention + layernorm weights (including biases — shapes match)
        for key, param in src_state.items():
            if not key.startswith(src_prefix):
                continue
            suffix = key[len(src_prefix):]
            if suffix.startswith("self_attn.") or suffix.endswith("_layernorm.weight"):
                dense_state[dst_prefix + suffix] = param.clone()

        # Merge MoE experts into single dense "expert"
        selected = selected_indices.get(layer_idx, list(range(K)))
        layer_groups = groups[layer_idx] if has_groups else None

        # Get batched expert weights and biases
        gate_up_all = src_state[f"{src_prefix}mlp.experts.gate_up_proj"]       # [E, hidden, 2*int]
        gate_up_bias_all = src_state[f"{src_prefix}mlp.experts.gate_up_proj_bias"]  # [E, 2*int]
        down_all = src_state[f"{src_prefix}mlp.experts.down_proj"]              # [E, int, hidden]
        down_bias_all = src_state[f"{src_prefix}mlp.experts.down_proj_bias"]    # [E, hidden]

        def get_merged_projections(group_experts):
            """Merge experts in a group: importance-weighted average.

            Returns gate_up [hidden, 2*int], gate_up_bias [2*int],
                    down [int, hidden], down_bias [hidden].
            Weights stay in GPT-OSS layout (no unfusing needed).
            """
            if len(group_experts) == 1:
                idx = group_experts[0]
                return (gate_up_all[idx].float(),
                        gate_up_bias_all[idx].float(),
                        down_all[idx].float(),
                        down_bias_all[idx].float())

            # Multiple experts: weighted average
            grp_weights = []
            for idx in group_experts:
                if merge_weights is not None and layer_idx in merge_weights:
                    grp_weights.append(merge_weights[layer_idx][idx].item())
                else:
                    grp_weights.append(1.0)
            w_sum = sum(grp_weights)
            if w_sum > 0:
                norm_w = [w / w_sum for w in grp_weights]
            else:
                norm_w = [1.0 / len(group_experts)] * len(group_experts)

            gu_parts, gu_bias_parts = [], []
            down_parts, down_bias_parts = [], []
            for idx, nw in zip(group_experts, norm_w):
                gu_parts.append(gate_up_all[idx].float() * nw)
                gu_bias_parts.append(gate_up_bias_all[idx].float() * nw)
                down_parts.append(down_all[idx].float() * nw)
                down_bias_parts.append(down_bias_all[idx].float() * nw)

            return (sum(gu_parts), sum(gu_bias_parts),
                    sum(down_parts), sum(down_bias_parts))

        # Build group projections
        if layer_groups is None:
            all_groups = [[idx] for idx in selected]
        else:
            all_groups = layer_groups

        gu_parts, gu_bias_parts = [], []
        down_parts, down_bias_parts = [], []
        for grp in all_groups:
            g_gu, g_gu_bias, g_down, g_down_bias = get_merged_projections(grp)
            gu_parts.append(g_gu)          # [hidden, 2*int]
            gu_bias_parts.append(g_gu_bias)  # [2*int]
            down_parts.append(g_down)        # [int, hidden]
            down_bias_parts.append(g_down_bias)  # [hidden]

        # Apply DP scaling to down_proj (and down_proj_bias)
        if scaling == "uniform":
            group_scales = [1.0 / G] * len(all_groups)
        elif scaling == "proportional":
            # Use the same importance scores used for selection/merging
            layer_scores = merge_weights[layer_idx] if merge_weights is not None else None
            if layer_scores is not None:
                if layer_groups is None:
                    grp_scores = [layer_scores[idx].item() for idx in selected]
                else:
                    grp_scores = []
                    for grp in all_groups:
                        grp_scores.append(sum(layer_scores[idx].item() for idx in grp) / len(grp))
                total = sum(grp_scores)
                group_scales = [s / total for s in grp_scores] if total > 0 else [1.0 / G] * len(all_groups)
            else:
                group_scales = [1.0 / G] * len(all_groups)
        elif scaling in ("uniform_cp", "proportional_cp"):
            # CP-based scaling (used for DeepSeek where norm_topk_prob=False)
            if cp_scores is not None and layer_idx in cp_scores:
                layer_cp = cp_scores[layer_idx]
                if layer_groups is None:
                    expert_cps = [layer_cp[idx].item() for idx in selected]
                else:
                    expert_cps = []
                    for grp in all_groups:
                        grp_cp = [layer_cp[idx].item() for idx in grp]
                        expert_cps.append(sum(grp_cp) / len(grp_cp))

                all_selected_cps = [layer_cp[idx].item() for idx in selected]
                avg_cp_all = sum(all_selected_cps) / len(all_selected_cps)

                if scaling == "uniform_cp":
                    group_scales = [avg_cp_all] * len(all_groups)
                else:  # proportional_cp
                    group_scales = expert_cps
            else:
                group_scales = [1.0 / G] * G
        else:
            raise ValueError(f"Unknown scaling mode: {scaling}")

        scaled_down = [part * scale for part, scale in zip(down_parts, group_scales)]
        scaled_down_bias = [bias * scale for bias, scale in zip(down_bias_parts, group_scales)]

        # Concatenate groups and package into GPT-OSS batched [1, ...] format
        # gate_up_proj: concat along dim=-1 (2*int axis) → [hidden, 2*G*int] → [1, hidden, 2*G*int]
        merged_gate_up = torch.cat(gu_parts, dim=-1).unsqueeze(0).to(gate_up_all.dtype)
        merged_gate_up_bias = torch.cat(gu_bias_parts, dim=-1).unsqueeze(0).to(gate_up_bias_all.dtype)

        # down_proj: concat along dim=0 (int axis) → [G*int, hidden] → [1, G*int, hidden]
        merged_down = torch.cat(scaled_down, dim=0).unsqueeze(0).to(down_all.dtype)
        merged_down_bias = sum(scaled_down_bias).unsqueeze(0).to(down_bias_all.dtype)

        dense_state[f"{dst_prefix}mlp.experts.gate_up_proj"] = merged_gate_up
        dense_state[f"{dst_prefix}mlp.experts.gate_up_proj_bias"] = merged_gate_up_bias
        dense_state[f"{dst_prefix}mlp.experts.down_proj"] = merged_down
        dense_state[f"{dst_prefix}mlp.experts.down_proj_bias"] = merged_down_bias

        # Router: trivial 1-expert router (always selects expert 0)
        dense_state[f"{dst_prefix}mlp.router.weight"] = torch.zeros(1, hidden, dtype=gate_up_all.dtype)
        dense_state[f"{dst_prefix}mlp.router.bias"] = torch.zeros(1, dtype=gate_up_all.dtype)

    # Create dense model
    dense_model = AutoModelForCausalLM.from_config(
        dense_config, torch_dtype=next(model.parameters()).dtype,
    )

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

        groups_serializable = None
        if has_groups:
            groups_serializable = {
                str(k): [list(grp) for grp in v]
                for k, v in groups.items()
            }

        with open(output_dir / "merge_info.json", "w") as f:
            json.dump({
                "source_model": "openai/gpt-oss-20b",
                "G": G, "K": K,
                "expert_ff": expert_ff, "target_ff": target_ff,
                "scaling": scaling,
                "selected": {str(k): v for k, v in selected_indices.items()},
                "groups": groups_serializable,
            }, f, indent=2)

        print(f"  Saved to {output_dir}")

    return dense_model


# ============================================================
# Main
# ============================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Cross-model validation (GPT-OSS-20B) with expanded grid search"
    )
    parser.add_argument("--model", default="openai/gpt-oss-20b")
    parser.add_argument("--output-dir", default="./checkpoints/cross_model/gpt_oss")
    parser.add_argument("--calibration-samples", type=int, default=256)
    parser.add_argument("--eval-samples", type=int, default=256)
    parser.add_argument("--scorings", nargs="+",
                        default=["selection_freq", "conditional_prob", "reap", "do_awp"],
                        help="Scoring methods to test")
    parser.add_argument("--scalings", nargs="+",
                        default=["uniform", "proportional"],
                        help="DP scaling modes: uniform (1/G), proportional (score-based)")
    parser.add_argument("--top-ks", nargs="+", type=int, default=[4, 8],
                        help="K values (default: 4 8). K=4 = top_k (no grouping).")
    parser.add_argument("--groupings", nargs="+",
                        default=["round_robin", "weight_cluster", "router_cluster",
                                 "anchor_based", "optimal_cluster"],
                        help="Grouping methods for K > top_k")
    args = parser.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer
    from modules.expert_importance import ExpertImportanceCollector

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Architecture constants
    MODEL_TOP_K = 4
    N_ROUTED = 32
    EXPERT_FF = 2880
    G = MODEL_TOP_K  # 4 groups

    # Count total configs
    n_configs = 0
    for K in args.top_ks:
        if K == MODEL_TOP_K:
            n_configs += len(args.scorings) * len(args.scalings)
        else:
            n_configs += len(args.scorings) * len(args.groupings) * len(args.scalings)

    print("=" * 70)
    print(f"Cross-Model Validation: {args.model}")
    print(f"Architecture: {N_ROUTED} experts, top-{MODEL_TOP_K}, FFN={EXPERT_FF}")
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
        attn_implementation="eager",  # flash_attention_2 incompatible with GPT-OSS sliding window
    )
    model.eval()

    config = model.config
    num_layers = config.num_hidden_layers  # 24

    print(f"  Loaded in {time.time()-t0:.0f}s")
    print(f"  {num_layers} layers (all MoE)")
    print(f"  {N_ROUTED} routed experts (top-{MODEL_TOP_K}), no shared experts")
    print(f"  Dense student: G={G} groups, FFN={G * EXPERT_FF}")

    # ============================================================
    # [2/7] Collect routing statistics
    # ============================================================
    print(f"\n[2/7] Collecting routing statistics ({args.calibration_samples} samples)...")
    scores_path = output_dir / "importance_scores.json"

    collector = ExpertImportanceCollector.__new__(ExpertImportanceCollector)
    collector.model = model
    collector.num_experts = N_ROUTED
    collector.top_k = MODEL_TOP_K
    collector.layer_stats = {}
    collector.hooks = []

    if scores_path.exists():
        collector.load(scores_path)
        print(f"  Loaded cached scores from {scores_path}")
    else:
        from modules.expert_importance import LayerExpertStats

        hooks = []
        for name, module in model.named_modules():
            # Hook on .mlp (not .mlp.router) because MXFP4 wrapper prevents
            # router hooks from firing. We call the router manually inside.
            if name.endswith(".mlp") and hasattr(module, "router"):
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

                def make_hook(lidx, mod_ref):
                    def hook(mod, args, output):
                        hidden = args[0]
                        h = hidden.view(-1, hidden.shape[-1])
                        # Manually call router to get routing probabilities
                        # GPT-OSS router: F.linear(h, weight, bias) → logits
                        router = mod_ref.router
                        logits = torch.nn.functional.linear(
                            h.float(), router.weight.float(), router.bias.float()
                        )
                        probs = torch.softmax(logits, dim=-1)
                        top_probs, top_indices = torch.topk(probs, MODEL_TOP_K, dim=-1)

                        if lidx not in collector.layer_stats:
                            collector.layer_stats[lidx] = LayerExpertStats(
                                layer_idx=lidx, num_experts=N_ROUTED,
                            )
                        stats = collector.layer_stats[lidx]
                        T = probs.shape[0]
                        all_probs_sum = probs.sum(dim=0).cpu()

                        for e in range(N_ROUTED):
                            stats.expert_stats[e].total_tokens += T
                            stats.expert_stats[e].total_routing_prob_sum += all_probs_sum[e].item()

                        top_indices_flat = top_indices.reshape(-1, MODEL_TOP_K)
                        top_probs_flat = top_probs.reshape(-1, MODEL_TOP_K)
                        for k_idx in range(MODEL_TOP_K):
                            selected_experts = top_indices_flat[:, k_idx].cpu()
                            selected_probs = top_probs_flat[:, k_idx].cpu()
                            for e_idx in selected_experts.unique().tolist():
                                mask = selected_experts == e_idx
                                stats.expert_stats[e_idx].selected_count += mask.sum().item()
                                stats.expert_stats[e_idx].routing_prob_sum += selected_probs[mask].sum().item()
                    return hook

                handle = module.register_forward_hook(make_hook(layer_idx, module))
                hooks.append(handle)

        print(f"  Registered {len(hooks)} MLP hooks (router called manually inside)")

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

            # Ensure config has num_experts for GramCollector
            if not hasattr(model.config, "num_experts"):
                model.config.num_experts = N_ROUTED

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

            class DictDL:
                def __init__(self, dl):
                    self.dl = dl
                def __iter__(self):
                    for ids, mask in self.dl:
                        yield {"input_ids": ids, "attention_mask": mask, "use_cache": False}
                def __len__(self):
                    return len(self.dl)

            t0 = time.time()
            grams = gram_collector.collect(DictDL(dataloader), max_samples=256)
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

    scoring_funcs = {}
    if "selection_freq" in args.scorings:
        scoring_funcs["SF"] = sf_scores_norm
    if "conditional_prob" in args.scorings:
        scoring_funcs["CP"] = cp_scores_norm
    if "reap" in args.scorings and grams:
        scoring_funcs["AWP"] = compute_reap_scores(cp_scores_norm, grams)

    need_do_awp = "do_awp" in args.scorings and grams is not None

    scaling_abbrev = {"uniform": "u", "proportional": "p", "uniform_cp": "ucp", "proportional_cp": "pcp"}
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

    src_state = model.state_dict()

    # Pre-extract gate weights for all layers (router_cluster, anchor_based)
    gate_weights_cache: dict[int, torch.Tensor] = {}
    for layer_idx in sorted(cp_scores_norm.keys()):
        gw = extract_gate_weight_for_layer(model, layer_idx)
        if gw is not None:
            gate_weights_cache[layer_idx] = gw

    results = []
    config_idx = 0

    for K in args.top_ks:
        if K == MODEL_TOP_K:
            grouping_methods = [None]
        else:
            grouping_methods = args.groupings

        # DO-AWP for this K
        do_awp_scores_for_K = None
        if need_do_awp:
            awp_base = compute_reap_scores(cp_scores_norm, grams)
            do_awp_scores_for_K = compute_gram_logdet_scores(
                awp_base, grams, top_k=K
            )

        for scoring_name, scores in list(scoring_funcs.items()):
            selected_all_layers: dict[int, list[int]] = {}
            for layer_idx in sorted(scores.keys()):
                layer_scores = scores[layer_idx]
                _, top_indices = torch.topk(layer_scores, min(K, N_ROUTED))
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
                                        n_groups=G,
                                        expert_weights=ew,
                                        gate_weight=gw,
                                    )

                            merged = build_gptoss_dense_student(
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
                        "G": G,
                        "ppl": ppl,
                    })

        # DO-AWP for this K
        if do_awp_scores_for_K is not None:
            scoring_name = "DO-AWP"
            scores = do_awp_scores_for_K

            selected_all_layers = {}
            for layer_idx in sorted(scores.keys()):
                layer_scores = scores[layer_idx]
                _, top_indices = torch.topk(layer_scores, min(K, N_ROUTED))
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
                                        n_groups=G,
                                        expert_weights=ew,
                                        gate_weight=gw,
                                    )

                            merged = build_gptoss_dense_student(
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
                        "G": G,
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

    # Scoring hierarchy analysis
    print(f"\nScoring hierarchy analysis:")
    for K in args.top_ks:
        k_results = [r for r in results if r["K"] == K and r["ppl"] < 1e8]
        scoring_ppls: dict[str, list[float]] = {}
        for r in k_results:
            scoring_ppls.setdefault(r["scoring"], []).append(r["ppl"])
        if scoring_ppls:
            sorted_scoring = sorted(
                scoring_ppls.items(), key=lambda x: sum(x[1]) / len(x[1])
            )
            order = [f"{s}({sum(ppls)/len(ppls):.0f})" for s, ppls in sorted_scoring]
            print(f"  K={K}: {' > '.join(order)}")

    # Grouping hierarchy (K>top_k only)
    for K in args.top_ks:
        if K == MODEL_TOP_K:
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

    # Best per scoring
    print(f"\nBest config per scoring method (for distillation):")
    scoring_bests: dict[str, dict] = {}
    for r in results:
        s = r["scoring"]
        if s not in scoring_bests or r["ppl"] < scoring_bests[s]["ppl"]:
            scoring_bests[s] = r
    for s in ["SF", "CP", "AWP", "DO-AWP"]:
        if s in scoring_bests:
            r = scoring_bests[s]
            print(f"  {s}: merged_{r['config']} (PPL={r['ppl']:.0f})")

    print("\nDone!")
