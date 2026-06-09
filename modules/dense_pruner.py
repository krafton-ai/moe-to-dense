# SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
Dense-to-Dense (D2D) Pruner for structured pruning of dense transformer models.

Implements the Minitron methodology (activation-based importance scoring, one-shot
width+depth pruning) directly on HuggingFace models. No Megatron-Core dependency.

Usage:
    from modules.dense_pruner import D2DPruningConfig, DenseImportanceCollector, DensePruner

    # Collect importance scores
    collector = DenseImportanceCollector(model)
    scores = collector.collect(dataloader)

    # Prune
    config = D2DPruningConfig(target_hidden_size=2048, target_num_layers=48, ...)
    pruner = DensePruner()
    pruned_model = pruner.prune(model, scores, config, output_dir="./pruned")
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm


@dataclass
class D2DPruningConfig:
    """Configuration for Dense-to-Dense structured pruning.

    Defines the target architecture after pruning. All dimensions that are
    reduced use activation-based importance scores to decide which elements
    to keep.
    """

    source_model: str = "Qwen/Qwen3-32B"

    # Target architecture
    target_hidden_size: int = 2048
    target_intermediate_size: int = 6144
    target_num_attention_heads: int = 32
    target_num_kv_heads: int = 4
    target_num_layers: int = 48

    # Calibration
    calibration_samples: int = 1024
    calibration_seq_length: int = 2048

    # Depth pruning
    contiguous_block_removal: bool = True

    # Output
    output_dir: str = "./checkpoints/d2d_pruned"

    @property
    def name(self) -> str:
        """Short name for this config."""
        return (
            f"d2d_h{self.target_hidden_size}_ff{self.target_intermediate_size}"
            f"_L{self.target_num_layers}_nh{self.target_num_attention_heads}"
            f"_nkv{self.target_num_kv_heads}"
        )


@dataclass
class DenseImportanceScores:
    """Aggregated importance scores for all pruning dimensions.

    Each score tensor is 1-D with one entry per element in that dimension.
    Higher score = more important = should be kept.
    """

    head_scores: torch.Tensor | None = None       # (num_q_heads,) — per Q-head importance
    kv_group_scores: torch.Tensor | None = None    # (num_kv_heads,) — per KV-group importance
    neuron_scores: torch.Tensor | None = None      # (intermediate_size,) — per MLP neuron
    channel_scores: torch.Tensor | None = None     # (hidden_size,) — per hidden channel
    layer_scores: torch.Tensor | None = None       # (num_layers,) — per layer importance

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary for serialization."""
        d = {}
        for name in ["head_scores", "kv_group_scores", "neuron_scores",
                      "channel_scores", "layer_scores"]:
            val = getattr(self, name)
            if val is not None:
                d[name] = val.tolist()
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> DenseImportanceScores:
        """Load from dictionary."""
        return cls(**{
            k: torch.tensor(v) if v is not None else None
            for k, v in data.items()
            if k in cls.__dataclass_fields__
        })

    def save(self, path: str | Path):
        """Save scores to JSON."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            json.dump(self.to_dict(), f, indent=2)

    @classmethod
    def load(cls, path: str | Path) -> DenseImportanceScores:
        """Load scores from JSON."""
        with open(path) as f:
            return cls.from_dict(json.load(f))


class DenseImportanceCollector:
    """Collects activation-based importance scores from a dense transformer model.

    Registers forward hooks on attention, MLP, layernorm, and layer modules to
    capture activations during calibration forward passes, then aggregates them
    into per-dimension importance scores following the Minitron methodology.

    Importance formulas:
        Q heads:   L2 norm over head_dim, mean over seq, sum over batch & layers
        Neurons:   abs activation, mean over seq, sum over batch & layers
        Channels:  abs activation after layernorm, mean over seq, sum over batch & layers
        Layers:    1 - cosine_sim(layer_input, layer_output), mean over batch & seq

    Usage:
        collector = DenseImportanceCollector(model)
        scores = collector.collect(dataloader)
        scores.save("importance_scores.json")
    """

    def __init__(self, model: nn.Module):
        self.model = model
        self.hooks: list[torch.utils.hooks.RemovableHandle] = []

        # Accumulators (populated during collection)
        self._head_scores: torch.Tensor | None = None       # (num_q_heads,)
        self._neuron_scores: torch.Tensor | None = None      # (intermediate_size,)
        self._channel_scores: torch.Tensor | None = None     # (hidden_size,)
        self._layer_input_cache: dict[int, torch.Tensor] = {}
        self._layer_importance: list[float] = []

        # Auto-detect architecture
        config = model.config
        self.num_q_heads = config.num_attention_heads
        self.num_kv_heads = config.num_key_value_heads
        self.head_dim = getattr(config, "head_dim", config.hidden_size // config.num_attention_heads)
        self.hidden_size = config.hidden_size
        self.intermediate_size = config.intermediate_size
        self.num_layers = config.num_hidden_layers
        self.q_per_kv = self.num_q_heads // self.num_kv_heads

    def _register_hooks(self):
        """Register forward hooks on all relevant modules."""
        self.remove_hooks()

        layers = self.model.model.layers

        for layer_idx in range(self.num_layers):
            layer = layers[layer_idx]

            # Hook 1: Q head importance — capture input to o_proj (= attention output before projection)
            # Input shape: [B, S, num_q_heads * head_dim]
            handle = layer.self_attn.o_proj.register_forward_pre_hook(
                self._make_head_hook(layer_idx)
            )
            self.hooks.append(handle)

            # Hook 2: Neuron importance — capture input to down_proj (= gate*up after SiLU)
            # Input shape: [B, S, intermediate_size]
            handle = layer.mlp.down_proj.register_forward_pre_hook(
                self._make_neuron_hook(layer_idx)
            )
            self.hooks.append(handle)

            # Hook 3: Channel importance — capture output of input_layernorm
            # Output shape: [B, S, hidden_size]
            handle = layer.input_layernorm.register_forward_hook(
                self._make_channel_hook(layer_idx)
            )
            self.hooks.append(handle)

            # Hook 4a: Layer importance (pre) — capture layer input
            handle = layer.register_forward_pre_hook(
                self._make_layer_pre_hook(layer_idx)
            )
            self.hooks.append(handle)

            # Hook 4b: Layer importance (post) — capture layer output, compute cosine similarity
            handle = layer.register_forward_hook(
                self._make_layer_post_hook(layer_idx)
            )
            self.hooks.append(handle)

    def _make_head_hook(self, layer_idx: int) -> Callable:
        """Hook for o_proj input to measure Q head importance."""
        def hook(module, args):
            x = args[0]  # [B, S, num_q_heads * head_dim]
            # Reshape to [B, S, num_q_heads, head_dim]
            B, S = x.shape[0], x.shape[1]
            x = x.view(B, S, self.num_q_heads, self.head_dim)
            # L2 norm over head_dim → [B, S, num_q_heads]
            head_l2 = x.float().norm(dim=-1)
            # Mean over S, sum over B → [num_q_heads]
            scores = head_l2.mean(dim=1).sum(dim=0)
            if self._head_scores is None:
                self._head_scores = scores.cpu()
            else:
                self._head_scores += scores.cpu()
        return hook

    def _make_neuron_hook(self, layer_idx: int) -> Callable:
        """Hook for down_proj input to measure neuron importance."""
        def hook(module, args):
            x = args[0]  # [B, S, intermediate_size]
            # abs, mean over S, sum over B → [intermediate_size]
            scores = x.float().abs().mean(dim=1).sum(dim=0)
            if self._neuron_scores is None:
                self._neuron_scores = scores.cpu()
            else:
                self._neuron_scores += scores.cpu()
        return hook

    def _make_channel_hook(self, layer_idx: int) -> Callable:
        """Hook for input_layernorm output to measure channel importance."""
        def hook(module, args, output):
            x = output  # [B, S, hidden_size]
            # abs, mean over S, sum over B → [hidden_size]
            scores = x.float().abs().mean(dim=1).sum(dim=0)
            if self._channel_scores is None:
                self._channel_scores = scores.cpu()
            else:
                self._channel_scores += scores.cpu()
        return hook

    def _make_layer_pre_hook(self, layer_idx: int) -> Callable:
        """Cache layer input for layer importance computation."""
        def hook(module, args):
            # args[0] is hidden_states: [B, S, hidden_size]
            x = args[0]
            if isinstance(x, tuple):
                x = x[0]
            self._layer_input_cache[layer_idx] = x.detach()
        return hook

    def _make_layer_post_hook(self, layer_idx: int) -> Callable:
        """Compute layer importance = 1 - cosine_sim(input, output)."""
        def hook(module, args, output):
            layer_input = self._layer_input_cache.pop(layer_idx, None)
            if layer_input is None:
                return

            # output is a tuple: (hidden_states, ...) for transformer layers
            layer_output = output[0] if isinstance(output, tuple) else output

            # Flatten to [B*S, hidden_size], ensure same device
            inp = layer_input.float().reshape(-1, self.hidden_size)
            out = layer_output.float().reshape(-1, self.hidden_size).to(inp.device)

            # Cosine similarity per token → mean
            cos_sim = F.cosine_similarity(inp, out, dim=-1)  # [B*S]
            importance = (1.0 - cos_sim).mean().item()

            # Accumulate (will be averaged later)
            if len(self._layer_importance) <= layer_idx:
                self._layer_importance.extend(
                    [0.0] * (layer_idx + 1 - len(self._layer_importance))
                )
            self._layer_importance[layer_idx] += importance
        return hook

    def remove_hooks(self):
        """Remove all registered hooks."""
        for handle in self.hooks:
            handle.remove()
        self.hooks.clear()

    def reset(self):
        """Reset all accumulators."""
        self._head_scores = None
        self._neuron_scores = None
        self._channel_scores = None
        self._layer_input_cache.clear()
        self._layer_importance = []

    def get_scores(self, num_samples: int = 1) -> DenseImportanceScores:
        """Aggregate collected scores into DenseImportanceScores.

        Args:
            num_samples: Number of calibration samples processed (for layer score averaging).

        Returns:
            DenseImportanceScores with all dimension scores.
        """
        # Aggregate Q head scores → KV group scores
        kv_group_scores = None
        if self._head_scores is not None:
            # Sum Q heads within each KV group
            head_scores = self._head_scores
            kv_group_scores = head_scores.view(self.num_kv_heads, self.q_per_kv).sum(dim=1)

        # Average layer importance over samples
        layer_scores = None
        if self._layer_importance:
            layer_scores = torch.tensor(self._layer_importance) / max(num_samples, 1)

        return DenseImportanceScores(
            head_scores=self._head_scores,
            kv_group_scores=kv_group_scores,
            neuron_scores=self._neuron_scores,
            channel_scores=self._channel_scores,
            layer_scores=layer_scores,
        )

    @torch.no_grad()
    def collect(
        self,
        dataloader: Any,
        max_samples: int | None = None,
        show_progress: bool = True,
    ) -> DenseImportanceScores:
        """Collect importance scores by running calibration data through the model.

        Args:
            dataloader: DataLoader providing calibration samples.
            max_samples: Maximum number of samples to process.
            show_progress: Whether to show progress bar.

        Returns:
            DenseImportanceScores with aggregated importance scores.
        """
        self.reset()
        self._register_hooks()
        self.model.eval()

        samples_processed = 0
        iterator = tqdm(dataloader, desc="Collecting dense importance") if show_progress else dataloader

        try:
            for batch in iterator:
                if isinstance(batch, dict):
                    batch = {
                        k: v.to(next(self.model.parameters()).device)
                        if isinstance(v, torch.Tensor) else v
                        for k, v in batch.items()
                    }
                    self.model(**batch)
                else:
                    batch = batch.to(next(self.model.parameters()).device)
                    self.model(batch)

                samples_processed += 1
                if max_samples and samples_processed >= max_samples:
                    break
        finally:
            self.remove_hooks()

        return self.get_scores(num_samples=samples_processed)


@dataclass
class PruningIndices:
    """Indices of elements to keep after pruning on each dimension."""
    kept_layers: list[int]          # Source layer indices to keep
    kept_q_heads: torch.Tensor      # (target_num_heads,) Q head indices to keep
    kept_kv_groups: torch.Tensor    # (target_num_kv_heads,) KV group indices to keep
    kept_neurons: torch.Tensor      # (target_intermediate_size,) neuron indices to keep
    kept_channels: torch.Tensor     # (target_hidden_size,) channel indices to keep


def find_lowest_importance_block(scores: torch.Tensor, block_size: int) -> int:
    """Find start index of the contiguous block with lowest total importance.

    Uses sliding window sum. O(n) single pass.

    Args:
        scores: 1-D importance scores per layer.
        block_size: Number of contiguous layers to remove.

    Returns:
        Start index of the lowest-importance block.
    """
    n = len(scores)
    if block_size >= n:
        return 0
    if block_size == 0:
        return 0

    # Compute initial window sum
    window_sum = scores[:block_size].sum().item()
    min_sum = window_sum
    min_start = 0

    # Slide
    for i in range(1, n - block_size + 1):
        window_sum += scores[i + block_size - 1].item() - scores[i - 1].item()
        if window_sum < min_sum:
            min_sum = window_sum
            min_start = i

    return min_start


class DensePruner:
    """Structured pruner for dense transformer models.

    Takes importance scores and a target architecture config, determines which
    elements to keep on each dimension, slices weight tensors, and assembles
    the pruned model as a valid HuggingFace checkpoint.

    Follows Minitron best practices:
    - Global importance ranking (same elements pruned in every layer)
    - Contiguous depth pruning (remove a block of least-important layers)
    - GQA-aware head pruning (prune KV groups, keep Q heads within groups)
    """

    def prune(
        self,
        model: nn.Module,
        scores: DenseImportanceScores,
        config: D2DPruningConfig,
        output_dir: str | Path | None = None,
    ) -> nn.Module:
        """Prune a dense model according to importance scores and target config.

        Args:
            model: Source HuggingFace model (e.g. Qwen3-32B).
            scores: Pre-computed importance scores.
            config: Target architecture specification.
            output_dir: If provided, save pruned model here.

        Returns:
            Pruned HuggingFace model.
        """
        src_config = model.config
        indices = self._determine_kept_indices(scores, config, src_config)

        print(f"Pruning plan:")
        print(f"  Layers: {src_config.num_hidden_layers} -> {len(indices.kept_layers)} "
              f"(removing {src_config.num_hidden_layers - len(indices.kept_layers)})")
        print(f"  Q heads: {src_config.num_attention_heads} -> {len(indices.kept_q_heads)}")
        print(f"  KV groups: {src_config.num_key_value_heads} -> {len(indices.kept_kv_groups)}")
        print(f"  Neurons: {src_config.intermediate_size} -> {len(indices.kept_neurons)}")
        print(f"  Channels: {src_config.hidden_size} -> {len(indices.kept_channels)}")

        # Create target config
        target_config = self._create_target_config(src_config, config)

        # Create empty target model
        from transformers import AutoModelForCausalLM
        pruned_model = AutoModelForCausalLM.from_config(
            target_config,
            torch_dtype=next(model.parameters()).dtype,
        )

        # Extract and assign pruned weights
        self._extract_pruned_weights(model.state_dict(), pruned_model, indices, config)

        # Verify parameter count
        total_params = sum(p.numel() for p in pruned_model.parameters())
        print(f"  Total parameters: {total_params:,}")

        if output_dir:
            self._save_model(pruned_model, target_config, output_dir, config)

        return pruned_model

    def _determine_kept_indices(
        self,
        scores: DenseImportanceScores,
        config: D2DPruningConfig,
        src_config: Any,
    ) -> PruningIndices:
        """Determine which elements survive on each dimension."""
        head_dim = getattr(src_config, "head_dim", src_config.hidden_size // src_config.num_attention_heads)
        src_num_kv_heads = src_config.num_key_value_heads
        src_num_q_heads = src_config.num_attention_heads
        q_per_kv = src_num_q_heads // src_num_kv_heads

        # --- Depth pruning ---
        num_to_remove = src_config.num_hidden_layers - config.target_num_layers
        if num_to_remove > 0 and scores.layer_scores is not None and config.contiguous_block_removal:
            block_start = find_lowest_importance_block(scores.layer_scores, num_to_remove)
            removed = set(range(block_start, block_start + num_to_remove))
            kept_layers = [i for i in range(src_config.num_hidden_layers) if i not in removed]
            print(f"  Depth pruning: removing layers {block_start}-{block_start + num_to_remove - 1}")
        elif num_to_remove > 0 and scores.layer_scores is not None:
            # Non-contiguous: remove least important layers
            _, kept_idx = torch.topk(scores.layer_scores, config.target_num_layers)
            kept_layers = sorted(kept_idx.tolist())
        else:
            kept_layers = list(range(config.target_num_layers))

        # --- KV group pruning (GQA-aware) ---
        if scores.kv_group_scores is not None:
            _, kept_kv_idx = torch.topk(scores.kv_group_scores, config.target_num_kv_heads)
            kept_kv_groups = kept_kv_idx.sort().values
        else:
            kept_kv_groups = torch.arange(config.target_num_kv_heads)

        # --- Q head pruning within kept KV groups ---
        # For each kept KV group, select top Q heads
        target_q_per_kv = config.target_num_attention_heads // config.target_num_kv_heads
        kept_q_heads = []
        if scores.head_scores is not None:
            for kv_idx in kept_kv_groups.tolist():
                # Q heads belonging to this KV group
                q_start = kv_idx * q_per_kv
                q_end = q_start + q_per_kv
                group_q_scores = scores.head_scores[q_start:q_end]
                _, top_q_local = torch.topk(group_q_scores, target_q_per_kv)
                # Convert to global Q head indices
                top_q_global = top_q_local + q_start
                kept_q_heads.append(top_q_global.sort().values)
            kept_q_heads = torch.cat(kept_q_heads)
        else:
            kept_q_heads = torch.arange(config.target_num_attention_heads)

        # --- Neuron pruning ---
        if scores.neuron_scores is not None:
            _, kept_neuron_idx = torch.topk(scores.neuron_scores, config.target_intermediate_size)
            kept_neurons = kept_neuron_idx.sort().values
        else:
            kept_neurons = torch.arange(config.target_intermediate_size)

        # --- Channel pruning ---
        if scores.channel_scores is not None:
            _, kept_channel_idx = torch.topk(scores.channel_scores, config.target_hidden_size)
            kept_channels = kept_channel_idx.sort().values
        else:
            kept_channels = torch.arange(config.target_hidden_size)

        return PruningIndices(
            kept_layers=kept_layers,
            kept_q_heads=kept_q_heads,
            kept_kv_groups=kept_kv_groups,
            kept_neurons=kept_neurons,
            kept_channels=kept_channels,
        )

    def _create_target_config(self, src_config: Any, config: D2DPruningConfig) -> Any:
        """Create a HuggingFace config for the pruned model."""
        import copy
        from transformers import AutoConfig

        try:
            target_config = AutoConfig.for_model("qwen3")
        except Exception:
            target_config = copy.deepcopy(src_config)

        # Copy common fields from source
        common_fields = [
            "vocab_size", "max_position_embeddings", "rms_norm_eps",
            "rope_theta", "rope_scaling", "attention_bias", "attention_dropout",
            "tie_word_embeddings", "use_cache", "hidden_act", "initializer_range",
            "use_sliding_window", "sliding_window",
        ]
        for f in common_fields:
            if hasattr(src_config, f):
                setattr(target_config, f, getattr(src_config, f))

        # Set target dimensions
        target_config.hidden_size = config.target_hidden_size
        target_config.intermediate_size = config.target_intermediate_size
        target_config.num_hidden_layers = config.target_num_layers
        target_config.num_attention_heads = config.target_num_attention_heads
        target_config.num_key_value_heads = config.target_num_kv_heads
        target_config.head_dim = getattr(
            src_config, "head_dim",
            src_config.hidden_size // src_config.num_attention_heads,
        )

        # Set layer_types for Qwen3
        target_config.layer_types = ["full_attention"] * config.target_num_layers

        # Remove MoE-specific fields if they exist
        for f in ["num_experts", "num_local_experts", "num_experts_per_tok",
                   "moe_intermediate_size", "shared_expert_intermediate_size",
                   "norm_topk_prob", "output_router_logits", "decoder_sparse_step"]:
            if hasattr(target_config, f):
                delattr(target_config, f)

        target_config.architectures = ["Qwen3ForCausalLM"]
        target_config.model_type = "qwen3"

        return target_config

    def _extract_pruned_weights(
        self,
        src_state: dict[str, torch.Tensor],
        pruned_model: nn.Module,
        indices: PruningIndices,
        config: D2DPruningConfig,
    ):
        """Slice source weights according to pruning indices and load into pruned model."""
        dst_state = pruned_model.state_dict()
        head_dim = getattr(
            pruned_model.config, "head_dim",
            config.target_hidden_size // config.target_num_attention_heads,
        )

        # Pre-compute row indices for Q and KV head selection
        # Q head rows: each head occupies [head_idx * head_dim : (head_idx+1) * head_dim]
        q_row_indices = torch.cat([
            torch.arange(h * head_dim, (h + 1) * head_dim)
            for h in indices.kept_q_heads.tolist()
        ])
        kv_row_indices = torch.cat([
            torch.arange(h * head_dim, (h + 1) * head_dim)
            for h in indices.kept_kv_groups.tolist()
        ])

        ch = indices.kept_channels  # channel indices
        nn_idx = indices.kept_neurons  # neuron indices

        # --- Global weights ---
        # embed_tokens.weight: [V, h] → select columns
        key = "model.embed_tokens.weight"
        if key in src_state and key in dst_state:
            dst_state[key] = src_state[key][:, ch]

        # lm_head.weight: [V, h] → select columns
        key = "lm_head.weight"
        if key in src_state and key in dst_state:
            dst_state[key] = src_state[key][:, ch]

        # model.norm.weight: [h] → select by channel
        key = "model.norm.weight"
        if key in src_state and key in dst_state:
            dst_state[key] = src_state[key][ch]

        # --- Per-layer weights ---
        for dst_idx, src_idx in enumerate(indices.kept_layers):
            src_prefix = f"model.layers.{src_idx}"
            dst_prefix = f"model.layers.{dst_idx}"

            # q_proj.weight: [nh*hd, h] → select rows by Q heads, cols by channels
            src_key = f"{src_prefix}.self_attn.q_proj.weight"
            dst_key = f"{dst_prefix}.self_attn.q_proj.weight"
            if src_key in src_state and dst_key in dst_state:
                dst_state[dst_key] = src_state[src_key][q_row_indices][:, ch]

            # q_proj.bias (if present)
            src_key = f"{src_prefix}.self_attn.q_proj.bias"
            dst_key = f"{dst_prefix}.self_attn.q_proj.bias"
            if src_key in src_state and dst_key in dst_state:
                dst_state[dst_key] = src_state[src_key][q_row_indices]

            # k_proj.weight: [nkv*hd, h] → select rows by KV heads, cols by channels
            src_key = f"{src_prefix}.self_attn.k_proj.weight"
            dst_key = f"{dst_prefix}.self_attn.k_proj.weight"
            if src_key in src_state and dst_key in dst_state:
                dst_state[dst_key] = src_state[src_key][kv_row_indices][:, ch]

            # k_proj.bias
            src_key = f"{src_prefix}.self_attn.k_proj.bias"
            dst_key = f"{dst_prefix}.self_attn.k_proj.bias"
            if src_key in src_state and dst_key in dst_state:
                dst_state[dst_key] = src_state[src_key][kv_row_indices]

            # v_proj.weight: [nkv*hd, h] → same as k_proj
            src_key = f"{src_prefix}.self_attn.v_proj.weight"
            dst_key = f"{dst_prefix}.self_attn.v_proj.weight"
            if src_key in src_state and dst_key in dst_state:
                dst_state[dst_key] = src_state[src_key][kv_row_indices][:, ch]

            # v_proj.bias
            src_key = f"{src_prefix}.self_attn.v_proj.bias"
            dst_key = f"{dst_prefix}.self_attn.v_proj.bias"
            if src_key in src_state and dst_key in dst_state:
                dst_state[dst_key] = src_state[src_key][kv_row_indices]

            # o_proj.weight: [h, nh*hd] → select rows by channels, cols by Q heads
            src_key = f"{src_prefix}.self_attn.o_proj.weight"
            dst_key = f"{dst_prefix}.self_attn.o_proj.weight"
            if src_key in src_state and dst_key in dst_state:
                dst_state[dst_key] = src_state[src_key][ch][:, q_row_indices]

            # gate_proj.weight: [im, h] → select rows by neurons, cols by channels
            src_key = f"{src_prefix}.mlp.gate_proj.weight"
            dst_key = f"{dst_prefix}.mlp.gate_proj.weight"
            if src_key in src_state and dst_key in dst_state:
                dst_state[dst_key] = src_state[src_key][nn_idx][:, ch]

            # up_proj.weight: [im, h] → same as gate_proj
            src_key = f"{src_prefix}.mlp.up_proj.weight"
            dst_key = f"{dst_prefix}.mlp.up_proj.weight"
            if src_key in src_state and dst_key in dst_state:
                dst_state[dst_key] = src_state[src_key][nn_idx][:, ch]

            # down_proj.weight: [h, im] → select rows by channels, cols by neurons
            src_key = f"{src_prefix}.mlp.down_proj.weight"
            dst_key = f"{dst_prefix}.mlp.down_proj.weight"
            if src_key in src_state and dst_key in dst_state:
                dst_state[dst_key] = src_state[src_key][ch][:, nn_idx]

            # input_layernorm.weight: [h] → select by channels
            src_key = f"{src_prefix}.input_layernorm.weight"
            dst_key = f"{dst_prefix}.input_layernorm.weight"
            if src_key in src_state and dst_key in dst_state:
                dst_state[dst_key] = src_state[src_key][ch]

            # post_attention_layernorm.weight: [h] → select by channels
            src_key = f"{src_prefix}.post_attention_layernorm.weight"
            dst_key = f"{dst_prefix}.post_attention_layernorm.weight"
            if src_key in src_state and dst_key in dst_state:
                dst_state[dst_key] = src_state[src_key][ch]

            # q_norm.weight: [hd] — per head_dim, unchanged by pruning
            src_key = f"{src_prefix}.self_attn.q_norm.weight"
            dst_key = f"{dst_prefix}.self_attn.q_norm.weight"
            if src_key in src_state and dst_key in dst_state:
                dst_state[dst_key] = src_state[src_key].clone()

            # k_norm.weight: [hd] — per head_dim, unchanged by pruning
            src_key = f"{src_prefix}.self_attn.k_norm.weight"
            dst_key = f"{dst_prefix}.self_attn.k_norm.weight"
            if src_key in src_state and dst_key in dst_state:
                dst_state[dst_key] = src_state[src_key].clone()

        # Load pruned state dict
        pruned_model.load_state_dict(dst_state, strict=True)

    def _save_model(
        self,
        model: nn.Module,
        config: Any,
        output_dir: str | Path,
        pruning_config: D2DPruningConfig,
    ):
        """Save pruned model as HF checkpoint."""
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        print(f"Saving pruned model to {output_dir}...")
        model.save_pretrained(output_dir)
        config.save_pretrained(output_dir)

        # Save tokenizer from source model
        try:
            from transformers import AutoTokenizer
            tokenizer = AutoTokenizer.from_pretrained(pruning_config.source_model)
            tokenizer.save_pretrained(output_dir)
        except Exception as e:
            print(f"Warning: could not save tokenizer: {e}")

        # Save pruning metadata
        metadata = {
            "source_model": pruning_config.source_model,
            "pruning_config": {
                "target_hidden_size": pruning_config.target_hidden_size,
                "target_intermediate_size": pruning_config.target_intermediate_size,
                "target_num_attention_heads": pruning_config.target_num_attention_heads,
                "target_num_kv_heads": pruning_config.target_num_kv_heads,
                "target_num_layers": pruning_config.target_num_layers,
                "calibration_samples": pruning_config.calibration_samples,
                "contiguous_block_removal": pruning_config.contiguous_block_removal,
            },
            "total_params": sum(p.numel() for p in model.parameters()),
        }
        with open(output_dir / "pruning_info.json", "w") as f:
            json.dump(metadata, f, indent=2)

        print(f"Saved pruned model ({metadata['total_params']:,} params)")
