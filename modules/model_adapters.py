# SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
Model adapters for cross-model MoE-to-Dense compression.

Each adapter encapsulates model-specific knowledge:
- Router detection pattern and hook registration
- Expert projection names and forward logic
- Shared expert handling (DeepSeek)
- Fused projection handling + MXFP4 dequantization (GPT-OSS)
- Dense config creation for the merged student

Usage:
    from modules.model_adapters import get_adapter

    adapter = get_adapter("Qwen/Qwen3-30B-A3B")  # auto-detects
    # or explicitly:
    adapter = get_adapter("deepseek-ai/DeepSeek-V2-Lite")

    # Use in importance collection, merging, Gram collection
    collector = ExpertImportanceCollector(model, adapter=adapter)
    merger = ExpertMerger(config=config, adapter=adapter)
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

import torch
import torch.nn as nn


@dataclass
class MoELayerInfo:
    """Information about a discovered MoE layer."""
    layer_idx: int
    gate_module: nn.Module          # Router/gate linear
    moe_block: nn.Module            # Parent MoE block (has .experts)
    num_routed_experts: int
    shared_expert_indices: list[int] = field(default_factory=list)


class MoEModelAdapter(ABC):
    """Base adapter for model-specific MoE operations.

    Subclass this to support new MoE architectures. The adapter is passed
    to ExpertImportanceCollector, ExpertMerger, and GramCollector so they
    can handle model-specific details without architecture-specific code.
    """

    @property
    @abstractmethod
    def name(self) -> str:
        """Short name for this adapter (e.g., 'qwen3', 'deepseek_v2')."""
        ...

    @property
    def router_suffix(self) -> str:
        """Module name suffix for the router/gate linear (e.g., '.mlp.gate')."""
        return ".mlp.gate"

    @property
    def expert_proj_names(self) -> list[str]:
        """Projection weight names within each expert (e.g., ['gate_proj', 'up_proj', 'down_proj'])."""
        return ["gate_proj", "up_proj", "down_proj"]

    @property
    def has_shared_experts(self) -> bool:
        """Whether this model has always-on shared experts."""
        return False

    def get_num_routed_experts(self, config: Any) -> int:
        """Get number of routed experts from model config."""
        return getattr(config, "num_experts", None) or \
               getattr(config, "num_local_experts", None) or 128

    def get_top_k(self, config: Any) -> int:
        """Get number of active experts per token."""
        return getattr(config, "num_experts_per_tok", None) or \
               getattr(config, "top_k", None) or 8

    def get_shared_expert_indices(self, config: Any) -> list[int]:
        """Return indices of shared (always-on) experts. Empty for most models."""
        return []

    def find_moe_layers(self, model: nn.Module) -> list[MoELayerInfo]:
        """Discover all MoE layers in the model.

        Default implementation looks for modules ending with self.router_suffix
        that are nn.Linear instances.
        """
        moe_layers = []
        all_modules = dict(model.named_modules())

        for name, module in model.named_modules():
            if not (name.endswith(self.router_suffix) and isinstance(module, nn.Linear)):
                continue

            # Extract layer index
            parts = name.split(".")
            layer_idx = None
            for i, part in enumerate(parts):
                if part == "layers" and i + 1 < len(parts):
                    try:
                        layer_idx = int(parts[i + 1])
                        break
                    except ValueError:
                        continue

            if layer_idx is None:
                continue

            # Get parent MoE block
            parent_name = name[:name.rfind(self.router_suffix.split(".")[-1]) - 1]
            moe_block = all_modules.get(parent_name)

            num_routed = self.get_num_routed_experts(model.config)
            shared = self.get_shared_expert_indices(model.config)

            moe_layers.append(MoELayerInfo(
                layer_idx=layer_idx,
                gate_module=module,
                moe_block=moe_block,
                num_routed_experts=num_routed,
                shared_expert_indices=shared,
            ))

        return sorted(moe_layers, key=lambda x: x.layer_idx)

    def expert_forward(
        self,
        expert_module: nn.Module,
        hidden_states: torch.Tensor,
    ) -> torch.Tensor:
        """Compute a single expert's forward pass.

        Default: gate_proj → act_fn → * up_proj → down_proj (Qwen3/DeepSeek style).
        Override for fused projections (GPT-OSS).
        """
        gate_out = expert_module.act_fn(expert_module.gate_proj(hidden_states))
        up_out = expert_module.up_proj(hidden_states)
        return expert_module.down_proj(gate_out * up_out)

    def get_expert_weight_key(
        self, layer_idx: int, expert_idx: int, proj_name: str,
    ) -> str:
        """Get the state_dict key for a specific expert projection weight.

        Default: model.layers.{layer}.mlp.experts.{expert}.{proj}.weight
        """
        return f"model.layers.{layer_idx}.mlp.experts.{expert_idx}.{proj_name}.weight"

    def get_gate_weight_key(self, layer_idx: int) -> str:
        """Get the state_dict key for the router gate weight."""
        suffix = self.router_suffix.lstrip(".")
        return f"model.layers.{layer_idx}.{suffix}.weight"

    def get_expert_intermediate_size(self, config: Any) -> int:
        """Get the intermediate size of each expert."""
        return getattr(config, "moe_intermediate_size", None) or \
               getattr(config, "intermediate_size", None) or 768

    def dequantize_weight(self, weight: torch.Tensor, weight_name: str = "") -> torch.Tensor:
        """Dequantize a weight tensor if needed. Default: no-op (return as-is)."""
        return weight

    def create_dense_config(self, moe_config: Any, num_groups: int) -> Any:
        """Create a HuggingFace config for the merged dense student model.

        Override for model-specific config fields.
        """
        from copy import deepcopy
        config = deepcopy(moe_config)

        intermediate = self.get_expert_intermediate_size(moe_config)
        config.intermediate_size = intermediate * num_groups

        # Strip MoE-specific fields
        for attr in ["num_experts", "num_local_experts", "num_experts_per_tok",
                      "moe_intermediate_size", "moe_layer_freq", "shared_expert_intermediate_size",
                      "n_shared_experts", "num_shared_experts"]:
            if hasattr(config, attr):
                delattr(config, attr)

        config.num_hidden_layers = moe_config.num_hidden_layers
        return config


class Qwen3Adapter(MoEModelAdapter):
    """Adapter for Qwen3 MoE models (Qwen3-30B-A3B, etc.)."""

    @property
    def name(self) -> str:
        return "qwen3"

    @property
    def router_suffix(self) -> str:
        return ".mlp.gate"

    def get_num_routed_experts(self, config: Any) -> int:
        return getattr(config, "num_experts", 128)

    def get_top_k(self, config: Any) -> int:
        return getattr(config, "num_experts_per_tok", 8)

    def get_expert_intermediate_size(self, config: Any) -> int:
        return getattr(config, "moe_intermediate_size", 768)

    def create_dense_config(self, moe_config: Any, num_groups: int) -> Any:
        config = super().create_dense_config(moe_config, num_groups)
        # Qwen3-specific: set layer_types to all full_attention (no MoE layers)
        if hasattr(config, "layer_types"):
            config.layer_types = ["full_attention"] * config.num_hidden_layers
        return config


class DeepSeekV2Adapter(MoEModelAdapter):
    """Adapter for DeepSeek-V2-Lite (2 shared + 64 routed experts).

    Key differences from Qwen3:
    - Has shared experts (always active, not routed)
    - Shared experts indexed separately: model.layers.{idx}.mlp.shared_experts
    - Routed experts: model.layers.{idx}.mlp.experts.{0..63}
    - Router: model.layers.{idx}.mlp.gate (same as Qwen3)
    - Not all layers are MoE (first layer may be dense)
    """

    @property
    def name(self) -> str:
        return "deepseek_v2"

    @property
    def router_suffix(self) -> str:
        return ".mlp.gate"

    @property
    def has_shared_experts(self) -> bool:
        return True

    def get_num_routed_experts(self, config: Any) -> int:
        return getattr(config, "n_routed_experts", 64)

    def get_top_k(self, config: Any) -> int:
        return getattr(config, "num_experts_per_tok", 6)

    def get_shared_expert_indices(self, config: Any) -> list[int]:
        """Shared experts are not indexed in the experts list.
        They are separate modules. Return empty — handled specially."""
        return []

    def get_num_shared_experts(self, config: Any) -> int:
        """Number of shared (always-on) experts."""
        return getattr(config, "n_shared_experts", 2)

    def get_expert_intermediate_size(self, config: Any) -> int:
        return getattr(config, "moe_intermediate_size", 1408)

    def get_shared_expert_intermediate_size(self, config: Any) -> int:
        return getattr(config, "shared_expert_intermediate_size", None) or \
               self.get_expert_intermediate_size(config)

    def find_moe_layers(self, model: nn.Module) -> list[MoELayerInfo]:
        """Find MoE layers, noting which have shared experts."""
        layers = super().find_moe_layers(model)

        # Check each layer for shared_experts module
        all_modules = dict(model.named_modules())
        for info in layers:
            shared_key = f"model.layers.{info.layer_idx}.mlp.shared_experts"
            if shared_key in all_modules:
                # DeepSeek shared experts are separate modules, not in the experts list
                # We track this in the adapter, not via indices
                pass
        return layers

    def get_shared_expert_module(self, model: nn.Module, layer_idx: int) -> nn.Module | None:
        """Get the shared expert module for a layer, if it exists."""
        all_modules = dict(model.named_modules())
        key = f"model.layers.{layer_idx}.mlp.shared_experts"
        return all_modules.get(key)

    def create_dense_config(self, moe_config: Any, num_groups: int) -> Any:
        """Dense student config.

        For DeepSeek with shared expert anchoring:
        num_groups includes shared expert slots.
        E.g., G=6 total = 2 shared + 4 routed.
        intermediate_size = G × expert_intermediate_size.
        """
        config = super().create_dense_config(moe_config, num_groups)
        # Remove DeepSeek-specific MoE fields
        for attr in ["n_routed_experts", "n_shared_experts",
                      "routed_scaling_factor", "topk_method",
                      "scoring_func", "norm_topk_prob"]:
            if hasattr(config, attr):
                delattr(config, attr)
        return config


class GPTOSSAdapter(MoEModelAdapter):
    """Adapter for GPT-OSS-20B (32 experts, fused gate_up_proj, MXFP4).

    Key differences from Qwen3/DeepSeek:
    - Router: .mlp.router (not .mlp.gate), has bias, softmax AFTER top-k
    - Batched expert params: gate_up_proj is nn.Parameter([E, hidden, 2*intermediate]),
      NOT per-expert nn.Module. Same for down_proj ([E, intermediate, hidden]).
    - Fused gate_up with INTERLEAVED layout: gate=output[..., ::2], up=output[..., 1::2]
      (NOT chunk(2, -1))
    - Custom activation: gate.clamp(max=7.0) * sigmoid(gate * 1.702) * (up + 1)
      (NOT standard SiLU)
    - All projections have biases (gate_up_proj_bias, down_proj_bias)
    - MXFP4 quantized: weights stored as _blocks + _scales, auto-dequant with bfloat16
    - No shared experts — all 32 are routed
    """

    # Activation constants from modeling_gpt_oss.py
    SWIGLU_ALPHA = 1.702
    SWIGLU_LIMIT = 7.0

    @property
    def name(self) -> str:
        return "gpt_oss"

    @property
    def router_suffix(self) -> str:
        return ".mlp.router"

    @property
    def expert_proj_names(self) -> list[str]:
        """Fused gate_up_proj + down_proj (batched, not per-expert)."""
        return ["gate_up_proj", "down_proj"]

    def get_num_routed_experts(self, config: Any) -> int:
        return getattr(config, "num_local_experts", None) or \
               getattr(config, "num_experts", 32)

    def get_top_k(self, config: Any) -> int:
        return getattr(config, "num_experts_per_tok", None) or \
               getattr(config, "experts_per_token", 4)

    def get_expert_intermediate_size(self, config: Any) -> int:
        return getattr(config, "intermediate_size", 2880)

    def find_moe_layers(self, model: nn.Module) -> list[MoELayerInfo]:
        """Find MoE layers via router module.

        GPT-OSS router is a standalone nn.Module (GptOssTopKRouter) with
        .weight and .bias parameters, NOT nn.Linear. We look for modules
        matching the router_suffix pattern.
        """
        moe_layers = []
        all_modules = dict(model.named_modules())

        for name, module in model.named_modules():
            if not name.endswith(self.router_suffix.lstrip(".")):
                continue
            # Router must have a .weight parameter
            if not hasattr(module, "weight"):
                continue

            parts = name.split(".")
            layer_idx = None
            for i, part in enumerate(parts):
                if part == "layers" and i + 1 < len(parts):
                    try:
                        layer_idx = int(parts[i + 1])
                        break
                    except ValueError:
                        continue

            if layer_idx is None:
                continue

            # Parent MoE block is model.layers.{idx}.mlp
            parent_name = ".".join(parts[:parts.index("mlp") + 1]) if "mlp" in parts else None
            moe_block = all_modules.get(parent_name) if parent_name else None

            moe_layers.append(MoELayerInfo(
                layer_idx=layer_idx,
                gate_module=module,
                moe_block=moe_block,
                num_routed_experts=self.get_num_routed_experts(model.config),
                shared_expert_indices=[],
            ))

        return sorted(moe_layers, key=lambda x: x.layer_idx)

    def expert_forward(
        self,
        expert_module: nn.Module,
        hidden_states: torch.Tensor,
        expert_idx: int = 0,
    ) -> torch.Tensor:
        """Forward for one expert using batched parameters.

        Expert params are batched tensors indexed by expert_idx:
        - gate_up_proj: [E, hidden, 2*intermediate]
        - gate_up_proj_bias: [E, 2*intermediate]
        - down_proj: [E, intermediate, hidden]
        - down_proj_bias: [E, hidden]

        Activation: gate.clamp(max=7.0) * sigmoid(gate * 1.702) * (up + 1)
        """
        # gate_up: [N, hidden] @ [hidden, 2*intermediate] + bias
        gate_up = hidden_states @ expert_module.gate_up_proj[expert_idx] + expert_module.gate_up_proj_bias[expert_idx]
        # Interleaved split
        gate = gate_up[..., ::2]
        up = gate_up[..., 1::2]
        # Custom gated activation
        gate = gate.clamp(min=None, max=self.SWIGLU_LIMIT)
        up = up.clamp(min=-self.SWIGLU_LIMIT, max=self.SWIGLU_LIMIT)
        glu = gate * torch.sigmoid(gate * self.SWIGLU_ALPHA)
        gated_output = (up + 1) * glu
        # down_proj
        out = gated_output @ expert_module.down_proj[expert_idx] + expert_module.down_proj_bias[expert_idx]
        return out

    def dequantize_weight(self, weight: torch.Tensor, weight_name: str = "") -> torch.Tensor:
        """Dequantize MXFP4 weight to BF16/FP32 for merging.

        MXFP4 stores weights as _blocks + _scales. HF transformers auto-
        dequantizes to BF16 when loading with torch_dtype=torch.bfloat16.
        If already float, return as-is.
        """
        if weight.is_floating_point():
            return weight
        try:
            return weight.to(torch.bfloat16)
        except Exception:
            raise RuntimeError(
                f"Cannot dequantize {weight_name} (dtype={weight.dtype}, shape={weight.shape}). "
                f"Load the model with torch_dtype=torch.bfloat16 to auto-dequantize."
            )

    def get_expert_weight(
        self, state_dict: dict[str, torch.Tensor],
        layer_idx: int, expert_idx: int, proj_name: str,
    ) -> torch.Tensor:
        """Extract a single expert's weight from the batched parameter tensor.

        GPT-OSS stores expert weights as batched tensors:
        - model.layers.{L}.mlp.experts.gate_up_proj: [E, hidden, 2*intermediate]
        - model.layers.{L}.mlp.experts.down_proj: [E, intermediate, hidden]

        Returns the weight for expert_idx, dequantized to float.
        """
        key = f"model.layers.{layer_idx}.mlp.experts.{proj_name}"
        weight = state_dict[key][expert_idx]
        return self.dequantize_weight(weight, key)

    def get_expert_bias(
        self, state_dict: dict[str, torch.Tensor],
        layer_idx: int, expert_idx: int, proj_name: str,
    ) -> torch.Tensor:
        """Extract a single expert's bias from the batched bias tensor."""
        key = f"model.layers.{layer_idx}.mlp.experts.{proj_name}_bias"
        return state_dict[key][expert_idx]

    def unfuse_gate_up(
        self, fused_weight: torch.Tensor, fused_bias: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        """Unfuse interleaved gate_up_proj into separate gate_proj and up_proj.

        Input:
            fused_weight: [hidden, 2*intermediate] (interleaved: gate=even cols, up=odd cols)
            fused_bias: [2*intermediate] or None
        Returns:
            (gate_weight, up_weight, gate_bias, up_bias)
            gate_weight: [hidden, intermediate] → transposed later to [intermediate, hidden]
            up_weight: [hidden, intermediate] → transposed later to [intermediate, hidden]
        """
        gate_weight = fused_weight[..., ::2]   # even columns
        up_weight = fused_weight[..., 1::2]    # odd columns
        gate_bias = fused_bias[::2] if fused_bias is not None else None
        up_bias = fused_bias[1::2] if fused_bias is not None else None
        return gate_weight, up_weight, gate_bias, up_bias

    def get_expert_weight_key(
        self, layer_idx: int, expert_idx: int, proj_name: str,
    ) -> str:
        """State dict key for batched expert weight (indexed by expert_idx externally)."""
        return f"model.layers.{layer_idx}.mlp.experts.{proj_name}"

    def get_gate_weight_key(self, layer_idx: int) -> str:
        return f"model.layers.{layer_idx}.mlp.router.weight"

    def create_dense_config(self, moe_config: Any, num_groups: int) -> Any:
        """Dense student from GPT-OSS: GptOssForCausalLM with 1 expert.

        Uses the same model class as the teacher but with num_local_experts=1.
        This preserves ALL architectural details: custom activation, biases,
        sliding window, YaRN RoPE, attention bias. The single "expert" is
        the merged result of G groups.
        """
        import copy
        dense_config = copy.deepcopy(moe_config)
        intermediate = self.get_expert_intermediate_size(moe_config)
        dense_config.num_local_experts = 1
        dense_config.num_experts_per_tok = 1
        dense_config.intermediate_size = intermediate * num_groups
        return dense_config


class EmoAdapter(MoEModelAdapter):
    """Adapter for allenai EMO (custom-code model, model_type="emo").

    Architectural facts read from modeling_emo.py:
    - Gate is a single nn.Linear(hidden, num_experts=128, bias=False) per layer
      at model.layers.{L}.mlp.gate. Logits cover ALL 128 experts (routed + shared).
    - Shared expert lives at index 127 (the last index) inside the same
      experts list: model.layers.{L}.mlp.experts[127]. NOT a separate module
      (unlike DeepSeek).
    - EmoSparseMoeBlock.forward runs SEPARATE softmaxes over routed (logits[:,:127])
      and shared (logits[:,127:]). Singleton shared softmax = 1.0, so the shared
      expert is effectively always-on with weight 1.0.
    - norm_topk_prob=False → routed top-7 weights are raw softmax over 127 and
      do NOT sum to 1 (same as DeepSeek-V2-Lite).
    - Document-pool routing (paper §3.2) is training-time only; inference is
      standard per-token top-k.

    For our pipeline:
    - K applies to the 127 routed experts only.
    - k_routed = num_experts_per_tok - num_shared_experts = 8 - 1 = 7.
    - Shared expert is always copied to the dense FFN as an extra group with
      scale = 1.0.
    - d_dense = (K_routed_groups + num_shared) × d_expert
              = (7 + 1) × 1024 = 8192 (at K=k_routed).
    """

    @property
    def name(self) -> str:
        return "emo"

    @property
    def router_suffix(self) -> str:
        return ".mlp.gate"

    @property
    def has_shared_experts(self) -> bool:
        return True

    def get_num_routed_experts(self, config: Any) -> int:
        # EMO config: num_experts = routed + shared (= 128 = 127 + 1).
        total = getattr(config, "num_experts", 128)
        shared = getattr(config, "num_shared_experts", 1)
        return total - shared

    def get_top_k(self, config: Any) -> int:
        """Routed top-k (excluding the always-on shared expert)."""
        total_k = getattr(config, "num_experts_per_tok", 8)
        shared = getattr(config, "num_shared_experts", 1)
        return total_k - shared

    def get_shared_expert_indices(self, config: Any) -> list[int]:
        """Shared experts are the LAST num_shared_experts indices in the
        experts list (matches modeling_emo.py:351 split logic).
        """
        total = getattr(config, "num_experts", 128)
        shared = getattr(config, "num_shared_experts", 1)
        return list(range(total - shared, total))

    def get_num_shared_experts(self, config: Any) -> int:
        return getattr(config, "num_shared_experts", 1)

    def get_expert_intermediate_size(self, config: Any) -> int:
        """For EMO, the expert FFN intermediate size IS config.intermediate_size."""
        return getattr(config, "intermediate_size", 1024)

    def get_shared_expert_module(self, model: nn.Module, layer_idx: int) -> nn.Module | None:
        """Return the shared expert MLP module.

        In EMO the shared expert is experts[127] (or last N) inside the
        EmoSparseMoeBlock, not a separate .shared_experts submodule.
        """
        all_modules = dict(model.named_modules())
        block_key = f"model.layers.{layer_idx}.mlp"
        block = all_modules.get(block_key)
        if block is None or not hasattr(block, "experts"):
            return None
        cfg = getattr(model, "config", None)
        if cfg is None:
            return None
        shared_idx = self.get_shared_expert_indices(cfg)
        if not shared_idx:
            return None
        # Return the FIRST shared expert (for EMO with num_shared_experts=1,
        # this is the only one — experts[127]).
        return block.experts[shared_idx[0]]

    def routed_logits_slice(self, gate_output: torch.Tensor, config: Any) -> torch.Tensor:
        """Slice raw gate logits to the routed-only subset.

        EMO's gate emits logits over ALL num_experts (= routed + shared).
        For SF/PP/PS/CP/ACP scoring we must softmax only over routed indices
        [:num_routed], matching what modeling_emo.py:323-338 actually does.
        """
        num_routed = self.get_num_routed_experts(config)
        return gate_output[..., :num_routed]

    def create_dense_config(self, moe_config: Any, num_groups: int) -> Any:
        """Build a dense EmoConfig using EMO's native num_experts_per_layer=[0]*L.

        We rely on EmoDecoderLayer's built-in `num_experts == 0` branch
        (modeling_emo.py:421) which instantiates a plain EmoMLP with
        intermediate_size = config.dense_intermediate_size.

        Args:
            moe_config: Teacher EmoConfig.
            num_groups: TOTAL groups in the dense FFN, INCLUDING shared.
                       For K_routed=7, shared=1: num_groups=8.
                       d_dense = num_groups × intermediate_size.

        Returns:
            A modified EmoConfig with dense layers. trust_remote_code is
            required when loading because EMO is not in upstream transformers.
        """
        from copy import deepcopy
        config = deepcopy(moe_config)
        d_expert = self.get_expert_intermediate_size(moe_config)
        L = moe_config.num_hidden_layers

        # Switch every layer to dense via EMO's native mechanism
        config.num_experts_per_layer = [0] * L
        config.num_shared_experts_per_layer = [0] * L
        config.always_active_experts_per_layer = None
        config.always_active_experts = None
        config.dense_intermediate_size = d_expert * num_groups

        # We keep num_experts/num_shared_experts/num_experts_per_tok on the
        # config so EMO's existing code paths still type-check; they're
        # effectively ignored since every layer is dense.

        # Preserve auto_map so the saved student loads with trust_remote_code
        # (modeling_emo.py + configuration_emo.py travel with the checkpoint).
        return config


# ============================================================
# Auto-detection
# ============================================================

def get_adapter(model_name_or_path: str) -> MoEModelAdapter:
    """Auto-detect the appropriate adapter for a model.

    Args:
        model_name_or_path: HuggingFace model name or local path.

    Returns:
        MoEModelAdapter instance for this model.
    """
    name_lower = model_name_or_path.lower()

    if "deepseek" in name_lower and ("v2" in name_lower or "v3" in name_lower):
        return DeepSeekV2Adapter()
    elif "gpt-oss" in name_lower or "gptoss" in name_lower:
        return GPTOSSAdapter()
    elif "emo" in name_lower and "1b" in name_lower:
        return EmoAdapter()
    else:
        # Default to Qwen3 (also works for generic Qwen-style MoE)
        return Qwen3Adapter()


def get_adapter_from_config(config: Any) -> MoEModelAdapter:
    """Auto-detect adapter from a loaded model config.

    Args:
        config: HuggingFace model config object.

    Returns:
        MoEModelAdapter instance.
    """
    model_type = getattr(config, "model_type", "").lower()

    if "deepseek" in model_type:
        return DeepSeekV2Adapter()
    elif "gpt_oss" in model_type or "gptoss" in model_type:
        return GPTOSSAdapter()
    elif model_type == "emo":
        return EmoAdapter()
    else:
        return Qwen3Adapter()
