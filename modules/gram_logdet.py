# SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
Gram Log-Det (D-Optimal) Expert Selection for MoE-to-Dense Compression.

Implements the importance-weighted Gram log-det criterion from the MoE Theory
Notes (Section 7.3). This captures redundancy between experts that pure
importance-based selection misses.

The key object is the importance-weighted representation Gram matrix:

    K_{ij} = sqrt(I_i * I_j) * G_{ij}

where I_m is the per-expert importance (conditional probability) and
G_{ij} = E[<E_i(x), E_j(x)>] is the L^2 inner product of expert output functions.

Expert selection maximizes the log-determinant objective:

    f(S) = log det(K_S + lambda_reg * I)

which is monotone submodular (Proposition 7.5), so greedy maximization gives
a (1 - 1/e)-approximation (Lemma 7.21).

Usage:
    # 1. Collect importance scores (existing pipeline)
    collector = ExpertImportanceCollector(model)
    importance = collector.collect(dataloader)

    # 2. Collect Gram matrices (new step)
    gram_collector = GramCollector(model)
    grams = gram_collector.collect(dataloader, max_samples=128, subsample_tokens=128)
    gram_collector.save("gram_matrices.pt")

    # 3. Combine for selection
    cp_scores = collector.get_conditional_prob_scores(normalize=False)
    scores = compute_gram_logdet_scores(cp_scores, grams, top_k=8)

    # 4. Use scores with existing merging pipeline
    merger = ExpertMerger(config=MergingConfig(scoring="gram_logdet", ...))
    dense = merger.merge_experts(model, scores)
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from tqdm import tqdm


class GramCollector:
    """Collects expert output Gram matrices G_{ij} = E[<E_i(x), E_j(x)>].

    For each MoE layer, captures the hidden state input during a forward pass,
    computes all expert outputs (SwiGLU forwards), and accumulates the pairwise
    inner product matrix.

    This is the empirical Gram estimator from Definition 7.16:
        G_hat_{ij} = (1/n) sum_t <E_i(x_t), E_j(x_t)>

    Usage:
        collector = GramCollector(model)
        grams = collector.collect(dataloader, max_samples=128, subsample_tokens=128)
        collector.save("gram_matrices.pt")
    """

    def __init__(self, model: nn.Module):
        self.model = model
        self._attention_mask: torch.Tensor | None = None
        self.hooks: list[torch.utils.hooks.RemovableHandle] = []

        config = model.config
        self.num_experts = (
            getattr(config, "num_experts", None)
            or getattr(config, "num_local_experts", 128)
        )

        # Accumulators
        self._gram_accum: dict[int, torch.Tensor] = {}
        self._token_counts: dict[int, int] = {}

    def _find_moe_layers(self) -> list[tuple[int, nn.Module]]:
        """Find all MoE MLP modules with an .experts attribute."""
        moe_layers = []
        for name, module in self.model.named_modules():
            # Support both Qwen3 (.gate) and GPT-OSS (.router) naming
            has_routing = hasattr(module, "gate") or hasattr(module, "router")
            if not (hasattr(module, "experts") and has_routing):
                continue
            parts = name.split(".")
            for i, part in enumerate(parts):
                if part == "layers" and i + 1 < len(parts):
                    try:
                        layer_idx = int(parts[i + 1])
                        moe_layers.append((layer_idx, module))
                        break
                    except ValueError:
                        continue
        return sorted(moe_layers, key=lambda x: x[0])

    def _make_gram_hook(
        self,
        layer_idx: int,
        mlp_module: nn.Module,
        subsample_tokens: int | None,
    ):
        """Create a pre-forward hook that computes the Gram matrix batch."""

        def hook(module, args):
            h = args[0]
            if isinstance(h, tuple):
                h = h[0]

            B, S, D = h.shape
            h_flat = h.reshape(-1, D)
            # Sample from valid tokens only, so padding never consumes the token budget.
            if self._attention_mask is not None:
                mask = self._attention_mask.to(device=h.device, dtype=torch.bool)
                if mask.shape != (B, S):
                    raise ValueError("Expected a [batch, sequence] Gram attention mask")
                h_flat = h_flat[mask.reshape(-1)]
                if not h_flat.shape[0]:
                    return
            N = h_flat.shape[0]

            # Subsample tokens for efficiency
            if subsample_tokens and N > subsample_tokens:
                indices = torch.randperm(N, device=h.device)[:subsample_tokens]
                h_flat = h_flat[indices]
                N = subsample_tokens

            with torch.no_grad():
                # Compute all expert outputs: loop is fine for calibration
                expert_outputs = []
                experts_mod = mlp_module.experts

                # Check if experts use batched params (GPT-OSS) vs per-expert modules (Qwen3)
                # Check if experts use batched params (GPT-OSS) vs per-expert modules (Qwen3)
                _has_batched = (
                    hasattr(experts_mod, "gate_up_proj")
                    and hasattr(getattr(experts_mod, "gate_up_proj"), "shape")
                )
                if _has_batched:
                    gate_up_w = experts_mod.gate_up_proj
                    # Check if weights are MXFP4 (not standard torch.Tensor/nn.Parameter)
                    _is_mxfp4 = not isinstance(gate_up_w, (nn.Parameter, torch.Tensor))
                    if _is_mxfp4:
                        # MXFP4 quantized: per-expert matmul not possible without triton kernels.
                        # Skip Gram collection for this layer (DO scoring unavailable).
                        return
                    # Standard batched params (bf16 nn.Parameter)
                    down_w = experts_mod.down_proj
                    gate_up_b = getattr(experts_mod, "gate_up_proj_bias", None)
                    down_b = getattr(experts_mod, "down_proj_bias", None)
                    SWIGLU_ALPHA = getattr(experts_mod, "alpha", 1.702)
                    SWIGLU_LIMIT = getattr(experts_mod, "limit", 7.0)
                    for eidx in range(gate_up_w.shape[0]):
                        gu = h_flat @ gate_up_w[eidx]
                        if gate_up_b is not None:
                            gu = gu + gate_up_b[eidx]
                        gate = gu[..., ::2]
                        up = gu[..., 1::2]
                        gate = gate.clamp(max=SWIGLU_LIMIT)
                        up = up.clamp(min=-SWIGLU_LIMIT, max=SWIGLU_LIMIT)
                        glu = gate * torch.sigmoid(gate * SWIGLU_ALPHA)
                        out = (up + 1) * glu
                        out = out @ down_w[eidx]
                        if down_b is not None:
                            out = out + down_b[eidx]
                        expert_outputs.append(out)
                else:
                    # Per-expert modules (Qwen3, DeepSeek)
                    try:
                        for expert in experts_mod:
                            gate_out = expert.act_fn(expert.gate_proj(h_flat))
                            up_out = expert.up_proj(h_flat)
                            out = expert.down_proj(gate_out * up_out)
                            expert_outputs.append(out)
                    except TypeError:
                        # Not iterable (e.g. MXFP4 wrapper): skip Gram for this layer
                        return

                # Stack → [N, M, D]
                E = torch.stack(expert_outputs, dim=1)

                # Gram batch: G_{ij} = sum_t <E_i(x_t), E_j(x_t)>
                G_batch = torch.einsum("nmd,nkd->mk", E.float(), E.float())

            if layer_idx not in self._gram_accum:
                self._gram_accum[layer_idx] = torch.zeros(
                    self.num_experts, self.num_experts
                )
            self._gram_accum[layer_idx] += G_batch.cpu()

            if layer_idx not in self._token_counts:
                self._token_counts[layer_idx] = 0
            self._token_counts[layer_idx] += N

        return hook

    def remove_hooks(self):
        """Remove all registered hooks."""
        for h in self.hooks:
            h.remove()
        self.hooks.clear()

    def reset(self):
        """Reset all accumulators."""
        self._gram_accum.clear()
        self._token_counts.clear()

    def get_gram_matrices(self) -> dict[int, torch.Tensor]:
        """Return normalized per-layer Gram matrices G_{ij}."""
        result = {}
        for layer_idx, G in sorted(self._gram_accum.items()):
            N = max(self._token_counts.get(layer_idx, 1), 1)
            result[layer_idx] = G / N
        return result

    @torch.no_grad()
    def collect(
        self,
        dataloader: Any,
        max_samples: int | None = None,
        subsample_tokens: int = 128,
        show_progress: bool = True,
    ) -> dict[int, torch.Tensor]:
        """Collect Gram matrices by running calibration data through the model.

        Args:
            dataloader: DataLoader providing calibration samples.
            max_samples: Maximum number of batches to process.
            subsample_tokens: Subsample this many tokens per batch for
                efficiency. Set to None to use all tokens.
            show_progress: Whether to show progress bar.

        Returns:
            Dictionary mapping layer_idx to normalized [M, M] Gram matrices.
        """
        self.reset()

        moe_layers = self._find_moe_layers()
        for layer_idx, mlp_module in moe_layers:
            handle = mlp_module.register_forward_pre_hook(
                self._make_gram_hook(layer_idx, mlp_module, subsample_tokens)
            )
            self.hooks.append(handle)

        if not self.hooks:
            raise RuntimeError("No MoE layers found in model")

        self.model.eval()
        samples = 0

        iterator = (
            tqdm(dataloader, desc="Collecting Gram matrices")
            if show_progress
            else dataloader
        )

        try:
            for batch in iterator:
                self._attention_mask = None
                if isinstance(batch, dict):
                    batch = {
                        k: v.to(next(self.model.parameters()).device)
                        if isinstance(v, torch.Tensor)
                        else v
                        for k, v in batch.items()
                    }
                    self._attention_mask = batch.get("attention_mask")
                    self.model(**batch)
                else:
                    batch = batch.to(next(self.model.parameters()).device)
                    self.model(batch)

                samples += 1
                if max_samples and samples >= max_samples:
                    break
        finally:
            self._attention_mask = None
            self.remove_hooks()

        return self.get_gram_matrices()

    def save(self, path: str | Path):
        """Save Gram matrices to a .pt file."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        grams = self.get_gram_matrices()
        torch.save(
            {"gram_matrices": grams, "num_experts": self.num_experts},
            path,
        )

    def load(self, path: str | Path):
        """Load Gram matrices from a .pt file."""
        data = torch.load(path, map_location="cpu", weights_only=False)
        self.num_experts = data["num_experts"]
        grams = data["gram_matrices"]
        # Store as unnormalized (token_count=1 since already normalized)
        self._gram_accum = {k: v.clone() for k, v in grams.items()}
        self._token_counts = {k: 1 for k in grams}


def build_importance_weighted_gram(
    gram: torch.Tensor,
    importance: torch.Tensor,
) -> torch.Tensor:
    """Build K_{ij} = sqrt(I_i * I_j) * G_{ij}.

    Args:
        gram: [M, M] raw Gram matrix G (expert output inner products).
        importance: [M] per-expert importance scores I_m (e.g. conditional_prob).

    Returns:
        [M, M] importance-weighted Gram matrix K, guaranteed PSD.
    """
    sqrt_I = importance.clamp(min=0).sqrt()
    K = gram * sqrt_I.unsqueeze(0) * sqrt_I.unsqueeze(1)
    # Ensure symmetry (numerical stability)
    K = (K + K.T) / 2
    return K


def gram_logdet_greedy(
    K: torch.Tensor,
    k: int,
    lambda_reg: float | None = None,
) -> list[int]:
    """Greedy maximization of f(S) = log det(K_S + lambda_reg * I).

    Uses the Schur complement for efficient marginal gain computation.
    Each step picks the element with the largest conditional gain:

        gain(e | S) = log(K_ee + lambda_reg - K_{eS} (K_S + lambda_reg I)^{-1} K_{Se})

    Time complexity: O(k^2 * M) where M is the number of experts.

    Args:
        K: [M, M] importance-weighted PSD Gram matrix.
        k: Target subset size.
        lambda_reg: Regularization parameter. If None, set to
            mean(diag(K)) / k as a reasonable default.

    Returns:
        List of k expert indices in selection order (first = most valuable).
    """
    M = K.shape[0]
    assert k <= M, f"k={k} exceeds M={M}"

    K = K.double()  # Double precision for numerical stability

    if lambda_reg is None:
        lambda_reg = K.diag().mean().item() / k
    lambda_reg = max(lambda_reg, 1e-10)

    selected: list[int] = []
    remaining = set(range(M))

    for step in range(k):
        best_gain = -float("inf")
        best_e = -1

        if not selected:
            # First step: gain = log(K_ee + lambda_reg)
            for e in remaining:
                gain = torch.log(K[e, e] + lambda_reg).item()
                if gain > best_gain:
                    best_gain = gain
                    best_e = e
        else:
            # Compute inverse of current (K_S + lambda_reg I) once
            S = selected
            K_SS = K[S][:, S] + lambda_reg * torch.eye(len(S), dtype=K.dtype)
            K_SS_inv = torch.linalg.inv(K_SS)

            for e in remaining:
                # Schur complement: s_e = K_ee + lambda - K_{eS} K_SS^{-1} K_{Se}
                K_eS = K[e, S]
                schur = K[e, e] + lambda_reg - K_eS @ K_SS_inv @ K_eS
                gain = torch.log(schur.clamp(min=1e-30)).item()
                if gain > best_gain:
                    best_gain = gain
                    best_e = e

        selected.append(best_e)
        remaining.remove(best_e)

    return selected


def compute_reap_scores(
    importance_scores: dict[int, torch.Tensor],
    gram_matrices: dict[int, torch.Tensor],
) -> dict[int, torch.Tensor]:
    """Compute REAP-style scores: gate_value × activation_norm.

    Approximates the REAP metric (gate × ||expert_output||) using:
    - importance_scores (conditional_prob) as the gate value proxy
    - sqrt(Gram diagonal) as the activation norm proxy

    Args:
        importance_scores: Per-layer CP scores {layer_idx: [M] tensor}.
        gram_matrices: Per-layer Gram matrices {layer_idx: [M, M] tensor}.

    Returns:
        Per-layer REAP scores {layer_idx: [M] tensor}, normalized.
    """
    result = {}
    for layer_idx in sorted(importance_scores.keys()):
        I_m = importance_scores[layer_idx]
        if layer_idx in gram_matrices:
            G = gram_matrices[layer_idx]
            act_norm = G.diag().clamp(min=0).sqrt()  # sqrt(E[||E_m(x)||^2])
            reap = I_m * act_norm
        else:
            reap = I_m
        total = reap.sum()
        result[layer_idx] = reap / total.clamp(min=1e-10)
    return result


def compute_gram_logdet_scores(
    importance_scores: dict[int, torch.Tensor],
    gram_matrices: dict[int, torch.Tensor],
    top_k: int,
    lambda_reg: float | None = None,
) -> dict[int, torch.Tensor]:
    """Compute per-expert scores using Gram log-det greedy selection.

    For each MoE layer:
    1. Build importance-weighted Gram: K_{ij} = sqrt(I_i I_j) G_{ij}
    2. Run greedy log-det to select top_k experts
    3. Assign synthetic scores that respect the greedy ordering

    The resulting scores can be used directly with the existing ExpertMerger
    pipeline (top-K selection + grouping).

    Args:
        importance_scores: Per-layer importance scores {layer_idx: [M] tensor}.
            Typically conditional_prob (unnormalized).
        gram_matrices: Per-layer Gram matrices {layer_idx: [M, M] tensor}.
        top_k: Number of experts to select per layer.
        lambda_reg: Regularization for log-det. None = auto (mean(diag(K))/k).

    Returns:
        Per-layer scores {layer_idx: [M] tensor}.
        Selected experts get scores k, k-1, ..., 1 (in selection order).
        Non-selected experts get score 0.
        All scores normalized to sum to 1.
    """
    result = {}

    for layer_idx in sorted(importance_scores.keys()):
        I_m = importance_scores[layer_idx]
        M = len(I_m)

        if layer_idx not in gram_matrices:
            # Fall back to pure importance ranking
            result[layer_idx] = I_m / I_m.sum().clamp(min=1e-10)
            continue

        G = gram_matrices[layer_idx]

        # Build importance-weighted Gram
        K = build_importance_weighted_gram(G, I_m)

        # Greedy selection
        k = min(top_k, M)
        selected = gram_logdet_greedy(K, k, lambda_reg)

        # Convert to scores: earlier selected = higher score
        scores = torch.zeros(M)
        for rank, expert_idx in enumerate(selected):
            scores[expert_idx] = float(k - rank)

        # Normalize
        total = scores.sum()
        if total > 0:
            scores = scores / total

        result[layer_idx] = scores

    return result
