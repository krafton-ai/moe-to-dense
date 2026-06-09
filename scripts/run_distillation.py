#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
Knowledge Distillation Script for MoE-to-Dense Compression.

Distills knowledge from the original MoE model (teacher) to the merged dense model (student)
following the Minitron approach: forward KL on logits only, temperature=1.0.

Usage:
    # Dry run (100 steps)
    python scripts/run_distillation.py \
        --teacher Qwen/Qwen3-30B-A3B \
        --student ./checkpoints/merging_ablation/top_16_grouped_weighted \
        --output-dir ./checkpoints/distilled \
        --max-steps 100

    # With DeepSpeed ZeRO-2 (4 GPUs)
    deepspeed --num_gpus=4 scripts/run_distillation.py \
        --teacher Qwen/Qwen3-30B-A3B \
        --student ./checkpoints/merging_ablation/top_16_grouped_weighted \
        --output-dir ./checkpoints/distilled \
        --deepspeed configs/ds_zero2_config.json \
        --max-steps 50000

    # With Accelerate
    accelerate launch --multi_gpu --num_processes=4 scripts/run_distillation.py \
        --teacher Qwen/Qwen3-30B-A3B \
        --student ./checkpoints/merging_ablation/top_16_grouped_weighted \
        --output-dir ./checkpoints/distilled \
        --max-steps 50000
"""

import argparse
import json
import os
import sys
from pathlib import Path

import torch


def main():
    # Increase NCCL timeout to 2 hours (default 10 min causes spurious crashes)
    os.environ.setdefault("NCCL_TIMEOUT", "7200000")  # 2h in ms
    os.environ.setdefault("TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC", "7200")

    parser = argparse.ArgumentParser(
        description="Knowledge distillation for MoE-to-Dense compression",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    # Model paths
    parser.add_argument(
        "--teacher",
        type=str,
        required=True,
        help="Path to teacher model (original MoE)",
    )
    parser.add_argument(
        "--student",
        type=str,
        required=True,
        help="Path to student model (merged dense)",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="./checkpoints/distilled",
        help="Output directory for checkpoints",
    )

    # Dataset
    parser.add_argument(
        "--dataset",
        type=str,
        default="HuggingFaceFW/fineweb-edu",
        help="Dataset name (default: FineWeb-Edu)",
    )
    parser.add_argument(
        "--dataset-config",
        type=str,
        default="sample-10BT",
        help="Dataset config/subset (default: sample-10BT for FineWeb-Edu)",
    )
    parser.add_argument(
        "--streaming",
        action="store_true",
        default=True,
        help="Use streaming mode (default: True)",
    )
    parser.add_argument(
        "--no-streaming",
        action="store_false",
        dest="streaming",
        help="Disable streaming mode",
    )
    parser.add_argument(
        "--text-field",
        type=str,
        default="text",
        help="Field name containing text (default: text)",
    )
    parser.add_argument(
        "--data-skip",
        type=int,
        default=0,
        help="Number of examples to skip in the streaming dataset (for resuming "
             "from a checkpoint without repeating data). Each training step "
             "consumes GBS examples, so set this to steps_completed * GBS.",
    )

    # Training hyperparameters
    parser.add_argument(
        "--max-steps",
        type=int,
        default=100,
        help="Maximum training steps (default: 100 for dry run)",
    )
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=1e-4,
        help="Peak learning rate (default: 1e-4)",
    )
    parser.add_argument(
        "--min-lr",
        type=float,
        default=1e-5,
        help="Minimum learning rate (default: 1e-5)",
    )
    parser.add_argument(
        "--warmup-steps",
        type=int,
        default=100,
        help="Warmup steps (default: 100)",
    )
    parser.add_argument(
        "--weight-decay",
        type=float,
        default=0.01,
        help="Weight decay (default: 0.01)",
    )

    # Distillation
    parser.add_argument(
        "--temperature",
        type=float,
        default=1.0,
        help="Distillation temperature (default: 1.0 per Minitron)",
    )
    parser.add_argument(
        "--teacher-top-k",
        type=int,
        default=None,
        help="Override teacher's num_experts_per_tok for all-expert distillation. "
             "Default: None (use model's default, typically 8). "
             "Set to higher values (16, 32, 64, 128) to expose the student to "
             "knowledge from non-activated experts during distillation.",
    )
    parser.add_argument(
        "--kl-direction",
        type=str,
        default="forward",
        choices=["forward", "reverse"],
        help="KL divergence direction: 'forward' = KL(teacher||student) (default, "
             "mode-covering), 'reverse' = KL(student||teacher) (mode-seeking).",
    )
    parser.add_argument(
        "--intermediate-loss",
        action="store_true",
        help="Add intermediate state MSE loss between teacher and student hidden "
             "states (Minitron-style). Uses dynamic alpha = L_logits / L_is.",
    )
    parser.add_argument(
        "--intermediate-loss-layers",
        type=str,
        default=None,
        help="Comma-separated layer indices for intermediate loss. "
             "Default: every 6th layer (0,6,12,18,24,30,36,42).",
    )

    # Reproducibility
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for data shuffling and initialization (default: 42)",
    )

    # Batch settings
    parser.add_argument(
        "--per-device-batch-size",
        type=int,
        default=4,
        help="Per-device batch size (default: 4)",
    )
    parser.add_argument(
        "--gradient-accumulation-steps",
        type=int,
        default=24,
        help="Gradient accumulation steps (default: 24)",
    )
    parser.add_argument(
        "--max-length",
        type=int,
        default=4096,
        help="Maximum sequence length (default: 4096)",
    )

    # Checkpointing
    parser.add_argument(
        "--save-steps",
        type=int,
        default=5000,
        help="Save checkpoint every N steps (default: 5000)",
    )
    parser.add_argument(
        "--eval-steps",
        type=int,
        default=2000,
        help="Evaluate every N steps (default: 2000)",
    )
    parser.add_argument(
        "--logging-steps",
        type=int,
        default=50,
        help="Log every N steps (default: 50)",
    )

    # Precision and optimization
    parser.add_argument(
        "--bf16",
        action="store_true",
        default=True,
        help="Use bfloat16 (default: True)",
    )
    parser.add_argument(
        "--gradient-checkpointing",
        action="store_true",
        default=True,
        help="Use gradient checkpointing (default: True)",
    )
    parser.add_argument(
        "--no-gradient-checkpointing",
        action="store_false",
        dest="gradient_checkpointing",
        help="Disable gradient checkpointing (needed for Qwen2 student + DeepSpeed "
             "due to gradient flow bug with large gradient accumulation steps).",
    )

    # DeepSpeed
    parser.add_argument(
        "--deepspeed",
        type=str,
        default=None,
        help="DeepSpeed config file path",
    )
    parser.add_argument(
        "--local_rank",
        type=int,
        default=-1,
        help="Local rank for distributed training (set by DeepSpeed)",
    )

    # Resume
    parser.add_argument(
        "--resume-from-checkpoint",
        type=str,
        default=None,
        help="Resume from checkpoint path",
    )

    # Parameter freezing
    parser.add_argument(
        "--train-mlp-only",
        action="store_true",
        help="Only train MLP layers (gate_proj, up_proj, down_proj) and post_attention_layernorm. "
             "Freeze all other parameters (attention, embeddings, input_layernorm).",
    )

    # Learning rate scheduler
    parser.add_argument(
        "--scheduler-type",
        type=str,
        default="cosine",
        choices=["cosine", "wsd"],
        help="LR scheduler type: 'cosine' (default) or 'wsd' (warmup-stable-decay)",
    )
    parser.add_argument(
        "--decay-steps",
        type=int,
        default=None,
        help="Number of steps for decay phase in WSD scheduler. "
             "If not set, defaults to (max_steps - warmup_steps) for cosine-like behavior.",
    )

    # Checkpoint management
    parser.add_argument(
        "--save-total-limit",
        type=int,
        default=None,
        help="Maximum number of checkpoints to keep. Older checkpoints are deleted. "
             "Default: None (keep all).",
    )

    # Validation PPL
    parser.add_argument(
        "--eval-ppl-steps",
        type=int,
        default=None,
        help="Evaluate validation PPL on WikiText-2 test set every N steps. "
             "Default: None (disabled). Recommended: same as --save-steps.",
    )

    args = parser.parse_args()

    # Import dependencies after parsing to show help faster
    import transformers
    from datasets import load_dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer

    import torch.nn.functional as F
    import math
    import modelopt.torch.distill as mtd
    import modelopt.torch.opt as mto
    from modelopt.torch.distill.plugins.huggingface import KDTrainer
    from transformers.modeling_outputs import CausalLMOutputWithPast
    from trl import SFTConfig, SFTTrainer
    from trl.trainer.utils import entropy_from_logits
    from torch.optim.lr_scheduler import LambdaLR
    from transformers import TrainerCallback
    import time as _time

    class ValidationPPLCallback(TrainerCallback):
        """Evaluate validation perplexity on WikiText-2 test set every N steps.

        Uses the raw student model directly (bypassing DeepSpeed engine and
        DistillationModel) to avoid synchronization issues and teacher overhead.
        With ZeRO-2, model params are fully materialized on each GPU.
        Only evaluates and logs on rank 0.
        """

        def __init__(self, eval_ppl_steps, tokenizer, max_length):
            self.eval_ppl_steps = eval_ppl_steps
            self.tokenizer = tokenizer
            self.max_length = max_length
            self._eval_data = None
            self.student_ref = None  # Set after model creation (raw student nn.Module)
            self.trainer = None  # Set after trainer creation

        def _prepare_eval_data(self, device):
            if self._eval_data is not None:
                return self._eval_data

            from datasets import load_dataset as _ld
            test_ds = _ld("wikitext", "wikitext-2-raw-v1", split="test")
            text = "\n\n".join([t for t in test_ds["text"] if t.strip()])
            encodings = self.tokenizer(text, return_tensors="pt", truncation=False)
            input_ids = encodings["input_ids"][0]

            # Non-overlapping chunks, cap at 50 for speed (~200K tokens)
            chunks = []
            for i in range(0, len(input_ids) - self.max_length, self.max_length):
                chunks.append(input_ids[i:i + self.max_length])

            self._eval_data = torch.stack(chunks[:50]).to(device)
            return self._eval_data

        def on_step_end(self, args, state, control, **kwargs):
            if (self.eval_ppl_steps is None
                    or state.global_step % self.eval_ppl_steps != 0
                    or state.global_step == 0
                    or self.student_ref is None):
                return

            # All ranks run eval (ZeRO-2 has full model on each GPU).
            # This prevents NCCL timeout from rank divergence.
            # Only rank 0 logs results.
            t0 = _time.time()
            student = self.student_ref
            device = next(student.parameters()).device
            eval_data = self._prepare_eval_data(device)

            was_training = student.training
            student.eval()
            total_loss = 0.0
            total_tokens = 0

            with torch.no_grad():
                for i in range(len(eval_data)):
                    input_ids = eval_data[i:i+1]
                    outputs = student(input_ids=input_ids,
                                      attention_mask=torch.ones_like(input_ids))
                    logits = outputs.logits
                    shift_logits = logits[..., :-1, :].contiguous()
                    shift_labels = input_ids[..., 1:].contiguous()
                    ce = F.cross_entropy(
                        shift_logits.view(-1, shift_logits.size(-1)),
                        shift_labels.view(-1),
                        reduction='sum',
                    )
                    total_loss += ce.item()
                    total_tokens += shift_labels.numel()

            if was_training:
                student.train()

            avg_loss = total_loss / total_tokens
            ppl = math.exp(min(avg_loss, 20))
            elapsed = _time.time() - t0

            if self.trainer is not None and state.is_world_process_zero:
                self.trainer.log({
                    "eval/val_loss": avg_loss,
                    "eval/val_ppl": ppl,
                })
            if state.is_world_process_zero:
                print(f"\n  [Step {state.global_step}] Val PPL: {ppl:.2f} "
                      f"(CE: {avg_loss:.4f}, {elapsed:.0f}s)")

            # Barrier to synchronize ranks before checkpoint save
            # (save_steps and eval_ppl_steps may coincide).
            if torch.distributed.is_initialized():
                torch.distributed.barrier()

    def get_wsd_scheduler(
        optimizer,
        num_warmup_steps: int,
        num_stable_steps: int,
        num_decay_steps: int,
        min_lr_ratio: float = 0.0,
        last_epoch: int = -1,
    ):
        """
        Create a Warmup-Stable-Decay (WSD) learning rate scheduler.

        Args:
            optimizer: The optimizer to schedule
            num_warmup_steps: Number of warmup steps (linear increase)
            num_stable_steps: Number of stable steps (constant LR)
            num_decay_steps: Number of decay steps (cosine decay)
            min_lr_ratio: Minimum LR as ratio of peak LR (default: 0.0)
            last_epoch: The index of the last epoch

        Schedule:
            - Warmup: steps [0, num_warmup_steps) - linear from 0 to 1
            - Stable: steps [num_warmup_steps, num_warmup_steps + num_stable_steps) - constant at 1
            - Decay: steps [num_warmup_steps + num_stable_steps, total) - cosine from 1 to min_lr_ratio
        """
        total_steps = num_warmup_steps + num_stable_steps + num_decay_steps

        def lr_lambda(current_step: int) -> float:
            if current_step < num_warmup_steps:
                # Warmup phase: linear increase from 0 to 1
                return float(current_step) / float(max(1, num_warmup_steps))
            elif current_step < num_warmup_steps + num_stable_steps:
                # Stable phase: constant at 1
                return 1.0
            else:
                # Decay phase: cosine decay from 1 to min_lr_ratio
                decay_step = current_step - num_warmup_steps - num_stable_steps
                progress = float(decay_step) / float(max(1, num_decay_steps))
                # Cosine decay
                return min_lr_ratio + (1.0 - min_lr_ratio) * 0.5 * (1.0 + math.cos(math.pi * progress))

        return LambdaLR(optimizer, lr_lambda, last_epoch=last_epoch)

    class MaskedLMLogitsLoss(mtd.LogitsDistillationLoss):
        """Logits loss for knowledge distillation with padding masking.

        Supports both forward KL (mode-covering) and reverse KL (mode-seeking).
        """

        def __init__(self, temperature: float = 1.0, kl_direction: str = "forward"):
            # Use reduction="none" so we can apply masking before reducing
            super().__init__(temperature=temperature, reduction="none")
            self.kl_direction = kl_direction

        def forward(
            self,
            out_student: CausalLMOutputWithPast,
            out_teacher: CausalLMOutputWithPast,
            labels: torch.Tensor = None,
        ) -> torch.Tensor:
            """Forward pass for logits distillation loss with masking.

            Args:
                out_student: Student model output with logits
                out_teacher: Teacher model output with logits
                labels: Labels tensor where -100 indicates positions to mask
            """
            logits_s = out_student.logits
            logits_t = out_teacher.logits

            # Flatten to (B*T, V)
            batch_size, seq_len, vocab_size = logits_s.shape

            if self.kl_direction == "forward":
                # Forward KL: KL(p_teacher || q_student)
                # Mode-covering — student tries to cover all teacher modes
                soft_log_probs = F.log_softmax(logits_s / self._temperature, dim=-1)
                soft_targets = F.softmax(logits_t / self._temperature, dim=-1)
                soft_log_probs = soft_log_probs.view(-1, vocab_size)
                soft_targets = soft_targets.view(-1, vocab_size)
                kl_per_element = F.kl_div(soft_log_probs, soft_targets.detach(), reduction="none")
                kl_per_position = kl_per_element.sum(dim=-1)  # (B*T,)
            else:
                # Reverse KL: KL(q_student || p_teacher)
                # Mode-seeking — student concentrates on highest-probability teacher tokens
                log_q_s = F.log_softmax(logits_s / self._temperature, dim=-1)
                log_p_t = F.log_softmax(logits_t / self._temperature, dim=-1).detach()
                log_q_s = log_q_s.view(-1, vocab_size)
                log_p_t = log_p_t.view(-1, vocab_size)
                # KL(q||p) = Σ q * (log q - log p)
                kl_per_position = (log_q_s.exp() * (log_q_s - log_p_t)).sum(dim=-1)  # (B*T,)

            # Apply masking if labels provided
            if labels is not None:
                # Flatten labels and create mask (1 for real tokens, 0 for padding)
                labels_flat = labels.view(-1)  # (B*T,)
                mask = (labels_flat != -100).float()  # (B*T,)

                # Masked mean: sum of masked KL / number of real tokens
                num_real_tokens = mask.sum()
                if num_real_tokens > 0:
                    kl_loss = (kl_per_position * mask).sum() / num_real_tokens
                else:
                    kl_loss = kl_per_position.mean()
            else:
                # No labels, use simple mean
                kl_loss = kl_per_position.mean()

            # Scale by temperature^2 (standard KD practice)
            kl_loss = kl_loss * (self._temperature ** 2)

            return kl_loss

    # Enable HuggingFace checkpointing integration
    mto.enable_huggingface_checkpointing()

    # Setup distributed training
    local_rank = args.local_rank
    if local_rank == -1:
        local_rank = int(os.environ.get("LOCAL_RANK", 0))

    is_main_process = local_rank in [-1, 0]

    if is_main_process:
        print("=" * 60)
        print("Knowledge Distillation: MoE to Dense")
        print("=" * 60)
        print(f"Teacher: {args.teacher}")
        print(f"Student: {args.student}")
        print(f"Output: {args.output_dir}")
        print(f"Dataset: {args.dataset} ({args.dataset_config})")
        print(f"Max steps: {args.max_steps}")
        print(f"Batch size: {args.per_device_batch_size} x {args.gradient_accumulation_steps} accum")
        print(f"Seq length: {args.max_length}")
        print(f"Temperature: {args.temperature}")
        print(f"DeepSpeed: {args.deepspeed or 'disabled'}")
        print(f"Train MLP only: {args.train_mlp_only}")
        print(f"Teacher top-k: {args.teacher_top_k or 'default (model config)'}")
        print(f"KL direction: {args.kl_direction}")
        print(f"Intermediate loss: {args.intermediate_loss}")
        if args.intermediate_loss:
            print(f"  Layers: {args.intermediate_loss_layers or 'every 6th (default)'}")
        print(f"Scheduler: {args.scheduler_type}")
        if args.scheduler_type == "wsd" and args.decay_steps:
            print(f"  Decay steps: {args.decay_steps}")
        print(f"Save total limit: {args.save_total_limit or 'unlimited'}")
        print(f"Eval PPL steps: {args.eval_ppl_steps or 'disabled'}")
        print("=" * 60)

    # Create output directory
    output_path = Path(args.output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    # Load tokenizer from teacher
    if is_main_process:
        print("\nLoading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(
        args.teacher,
        trust_remote_code=True,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    # Load teacher model
    if is_main_process:
        print("\nLoading teacher model (MoE)...")
    # Attention implementation: try flash_attention_2, fall back to eager
    # Override with ATTN_IMPLEMENTATION env var if set (e.g., "eager" for GPT-OSS)
    _force_attn = os.environ.get("ATTN_IMPLEMENTATION")
    _attn_candidates = [_force_attn] if _force_attn else ["flash_attention_2", "eager"]
    _teacher_attn = None
    for _attn in _attn_candidates:
        try:
            teacher_model = AutoModelForCausalLM.from_pretrained(
                args.teacher,
                torch_dtype=torch.bfloat16 if args.bf16 else torch.float32,
                device_map="auto" if not args.deepspeed else None,
                trust_remote_code=True,
                attn_implementation=_attn,
            )
            _teacher_attn = _attn
            break
        except (ValueError, ImportError) as e:
            if is_main_process:
                print(f"  {_attn} failed for teacher: {e}")
    if is_main_process:
        print(f"  Teacher attention: {_teacher_attn}")

    # Disable KV caching — not needed during training, and DeepSeek's custom
    # modeling code uses DynamicCache.get_usable_length() which doesn't exist
    # in newer transformers (renamed to get_seq_length).
    teacher_model.config.use_cache = False

    # Freeze teacher
    for param in teacher_model.parameters():
        param.requires_grad = False
    teacher_model.eval()

    # Override teacher's top-k routing for all-expert distillation
    if args.teacher_top_k is not None:
        patched_layers = 0
        original_k = None
        for layer in teacher_model.model.layers:
            moe_block = getattr(layer, "mlp", None)
            if moe_block is not None:
                # Handle different attribute names across transformers versions
                for attr in ("top_k", "num_experts_per_tok", "top_k_experts"):
                    if hasattr(moe_block, attr):
                        original_k = getattr(moe_block, attr)
                        setattr(moe_block, attr, args.teacher_top_k)
                        patched_layers += 1
                        break
        if is_main_process:
            if patched_layers > 0:
                print(f"\nAll-expert distillation: patched {patched_layers} MoE layers")
                print(f"  Teacher top-k: {original_k} -> {args.teacher_top_k}")
                if args.teacher_top_k > original_k:
                    print(f"  WARNING: Higher top-k increases teacher compute by ~{args.teacher_top_k / original_k:.1f}x per MoE layer")
            else:
                print(f"\nWARNING: No MoE layers found to patch for teacher top-k override")

    # Load student model
    if is_main_process:
        print("\nLoading student model (merged dense)...")
    # Attention: same fallback chain as teacher
    _student_attn = None
    for _attn in _attn_candidates:
        try:
            student_model = AutoModelForCausalLM.from_pretrained(
                args.student,
                torch_dtype=torch.bfloat16 if args.bf16 else torch.float32,
                device_map="auto" if not args.deepspeed else None,
                trust_remote_code=True,
                attn_implementation=_attn,
            )
            _student_attn = _attn
            break
        except (ValueError, ImportError) as e:
            if is_main_process:
                print(f"  {_attn} failed for student: {e}")
    if is_main_process:
        print(f"  Student attention: {_student_attn}")
    student_model.config.use_cache = False

    # Freeze non-MLP parameters if requested
    if args.train_mlp_only:
        if is_main_process:
            print("\nFreezing non-MLP parameters (--train-mlp-only)...")

        trainable_count = 0
        frozen_count = 0
        trainable_params = []

        for name, param in student_model.named_parameters():
            # Train: MLP layers (gate_proj, up_proj, down_proj)
            # Train: post_attention_layernorm (RMSNorm before MLP)
            if any(x in name for x in ['mlp.gate_proj', 'mlp.up_proj', 'mlp.down_proj',
                                        'post_attention_layernorm']):
                param.requires_grad = True
                trainable_count += param.numel()
                trainable_params.append(name.split('.')[-2] + '.' + name.split('.')[-1]
                                        if len(name.split('.')) > 1 else name)
            else:
                # Freeze: attention, embeddings, input_layernorm, final norm
                param.requires_grad = False
                frozen_count += param.numel()

        if is_main_process:
            unique_trainable = sorted(set(trainable_params))
            print(f"  Trainable parameters: {trainable_count:,} ({100*trainable_count/(trainable_count+frozen_count):.1f}%)")
            print(f"  Frozen parameters: {frozen_count:,} ({100*frozen_count/(trainable_count+frozen_count):.1f}%)")
            print(f"  Trainable types: {unique_trainable}")

    # Setup intermediate state loss hooks (before mtd.convert, hooks persist on layers)
    _teacher_hidden_cache = {}
    _is_layers = []
    if args.intermediate_loss:
        if args.intermediate_loss_layers:
            _is_layers = [int(x) for x in args.intermediate_loss_layers.split(",")]
        else:
            # Default: every 6th layer (8 layers for 48-layer model)
            num_layers = len(teacher_model.model.layers)
            _is_layers = list(range(0, num_layers, 6))

        if is_main_process:
            print(f"\nRegistering intermediate loss hooks on {len(_is_layers)} layers: {_is_layers}")

        # Enable hidden state output on student (for extracting states after forward)
        student_model.config.output_hidden_states = True

        # Register hooks on teacher layers to cache block outputs (detached)
        def _make_teacher_hook(layer_idx):
            def hook(module, input, output):
                # output is (hidden_states, ...) — take first element
                _teacher_hidden_cache[layer_idx] = output[0].detach()
            return hook

        for idx in _is_layers:
            teacher_model.model.layers[idx].register_forward_hook(_make_teacher_hook(idx))

    # Detect students that need bypass mode:
    #  - qwen2: DeepSpeed + ModelOpt DistillationModel backward hook bug.
    #  - emo:   EMO's custom-code modeling has unhashable / not-tensor lb_loss
    #           and large logit tensors (100K vocab) that OOM under the
    #           default full-softmax KL. Bypass routes through the chunked
    #           _kd_criterion below.
    _bypass_modelopt = (
        getattr(student_model.config, 'model_type', '') in ('qwen2', 'emo')
    )

    if _bypass_modelopt:
        # Bypass mode: don't wrap in DistillationModel. Keep teacher separate,
        # call teacher forward manually in compute_loss. DeepSpeed only wraps
        # the raw student, so its backward hooks work correctly.
        if is_main_process:
            print("\nBypass mode: skipping mtd.convert (Qwen2 student + DeepSpeed fix)")
            print("  Teacher forward will be called manually in compute_loss")
        model = student_model
        # Store teacher ref for compute_loss to use
        model._bypass_teacher = teacher_model
    else:
        # Standard ModelOpt distillation mode (works for Qwen3, etc.)
        # Check if checkpoint already has kd_loss applied (resume case)
        _already_converted = Path(args.student).joinpath("modelopt_state.pth").exists()
        if _already_converted:
            if is_main_process:
                print("\nResuming from distillation checkpoint, skipping mtd.convert (kd_loss already applied)")
            model = student_model
            # Re-attach teacher for the existing DistillationModel
            if hasattr(model, '_teacher_models'):
                model._teacher_models = [teacher_model]
            elif hasattr(model, 'teacher_model'):
                model.teacher_model = teacher_model
            else:
                # Fallback: attach teacher manually via bypass mode
                model._bypass_teacher = teacher_model
                _bypass_modelopt = True
                if is_main_process:
                    print("  Warning: could not find teacher slot, using bypass mode")
        else:
            if is_main_process:
                print("\nConverting to distillation mode...")
            kd_config = {
                "teacher_model": teacher_model,
                "criterion": MaskedLMLogitsLoss(
                    temperature=args.temperature,
                    kl_direction=args.kl_direction,
                ),
            }
            model = mtd.convert(student_model, mode=[("kd_loss", kd_config)])

    # Fix generation config warnings
    if hasattr(model, "generation_config"):
        model.generation_config.temperature = None
        model.generation_config.top_p = None

    # Load dataset
    if is_main_process:
        print(f"\nLoading dataset: {args.dataset}...")

    if args.streaming:
        dataset = load_dataset(
            args.dataset,
            args.dataset_config,
            split="train",
            streaming=True,
        )
        if args.data_skip > 0:
            if is_main_process:
                print(f"Skipping first {args.data_skip:,} examples in streaming dataset...")
            dataset = dataset.skip(args.data_skip)
    else:
        dataset = load_dataset(
            args.dataset,
            args.dataset_config,
            split="train",
        )

    # Create KDSFTTrainer class combining SFTTrainer and KDTrainer
    class KDSFTTrainer(SFTTrainer, KDTrainer):
        def __init__(self, *args, wsd_config=None, intermediate_loss_config=None, **kwargs):
            super().__init__(*args, **kwargs)
            self.ce_loss_accumulator = []
            self.perplexity_accumulator = []
            self.entropy_accumulator = []
            self.accuracy_accumulator = []
            self.intermediate_loss_accumulator = []
            self.alpha_accumulator = []
            self._total_train_tokens = 0
            self._current_labels = None  # Store labels for passing to compute_kd_loss
            self._wsd_config = wsd_config  # Store WSD scheduler config
            self._intermediate_loss_config = intermediate_loss_config  # {layers, cache}

        def _kd_criterion(self, outputs, teacher_logits, labels):
            """Compute KL divergence directly from model outputs (bypasses compute_kd_loss).

            Used in bypass mode (Qwen2 + EMO students). Computes KL in chunks
            along the seq_len dim to bound peak memory: at vocab=100K and
            seq=4096, materializing two full (1, 4096, 100352) softmax tensors
            in bf16 needs ~3.2 GB just for the KL step which OOMs on A100-40GB
            once teacher (27 GB) + student-side (~9 GB) + activations are
            already resident. Chunking keeps each KL pass to one small slice.
            """
            logits_s = outputs.logits
            logits_t = teacher_logits
            T = self._kd_temperature
            batch_size, seq_len, vocab_size = logits_s.shape

            # Heuristic chunk size: target ~50 MB per softmax tensor in bf16
            # so two of them + intermediates stay well under 1 GB.
            # 50e6 / (vocab * 2 bytes) ≈ 256 positions for vocab=100K.
            target_bytes = 60 * 1024 * 1024
            bytes_per_pos = 2 * vocab_size  # bf16
            chunk = max(64, min(seq_len, target_bytes // bytes_per_pos))

            kl_chunks = []
            for start in range(0, seq_len, chunk):
                end = min(seq_len, start + chunk)
                s_chunk = logits_s[:, start:end, :]
                t_chunk = logits_t[:, start:end, :]
                if self._kd_direction == "forward":
                    log_q = F.log_softmax(s_chunk / T, dim=-1)
                    p = F.softmax(t_chunk / T, dim=-1)
                    kl_el = F.kl_div(
                        log_q.reshape(-1, vocab_size),
                        p.reshape(-1, vocab_size),
                        reduction="none",
                    )
                    kl_pos = kl_el.sum(dim=-1)  # (B*chunk,)
                else:
                    log_q_s = F.log_softmax(s_chunk / T, dim=-1)
                    log_p_t = F.log_softmax(t_chunk / T, dim=-1)
                    kl_pos = (
                        log_q_s.exp() * (log_q_s - log_p_t)
                    ).sum(dim=-1).reshape(-1)
                kl_chunks.append(kl_pos)
            kl_per_position = torch.cat(kl_chunks, dim=0)

            if labels is not None:
                labels_flat = labels.view(-1)
                mask = (labels_flat != -100).float()
                num_real_tokens = mask.sum()
                if num_real_tokens > 0:
                    kl_loss = (kl_per_position * mask).sum() / num_real_tokens
                else:
                    kl_loss = kl_per_position.mean()
            else:
                kl_loss = kl_per_position.mean()

            return kl_loss * (T ** 2)

        def create_scheduler(self, num_training_steps, optimizer=None):
            """Override to use WSD scheduler if configured."""
            if self._wsd_config is not None:
                # Use WSD scheduler
                if optimizer is None:
                    optimizer = self.optimizer

                self.lr_scheduler = get_wsd_scheduler(
                    optimizer=optimizer,
                    num_warmup_steps=self._wsd_config["warmup_steps"],
                    num_stable_steps=self._wsd_config["stable_steps"],
                    num_decay_steps=self._wsd_config["decay_steps"],
                    min_lr_ratio=self._wsd_config["min_lr_ratio"],
                )
                return self.lr_scheduler
            else:
                # Use default scheduler
                return super().create_scheduler(num_training_steps, optimizer)

        def get_train_dataloader(self):
            # Fix for streaming datasets: disable dispatch_batches
            if hasattr(self.accelerator, 'dataloader_config'):
                self.accelerator.dataloader_config.dispatch_batches = False
            elif hasattr(self.accelerator, 'dispatch_batches'):
                self.accelerator.dispatch_batches = False
            return super().get_train_dataloader()

        def train(self, *args, **kwargs):
            """Train with masked KD loss."""
            # Override compute_loss_func to pass labels for masking
            def masked_kd_loss():
                return self.model.compute_kd_loss(labels=self._current_labels)
            self.compute_loss_func = masked_kd_loss

            return SFTTrainer.train(self, *args, **kwargs)

        def compute_loss(self, model, inputs, return_outputs=False, *args, **kwargs):
            """Compute masked KD loss (training) or CE loss (eval) for logging."""
            labels = inputs.get("labels")
            self._current_labels = labels

            unwrapped = self.accelerator.unwrap_model(model)

            # During eval, compute standard CE loss (comparable to WikiText-2 PPL)
            if not model.training:
                with torch.no_grad():
                    # Get student logits only (skip teacher entirely)
                    if hasattr(unwrapped, '_bypass_teacher'):
                        student = unwrapped
                    elif hasattr(unwrapped, 'student_model'):
                        student = unwrapped.student_model
                    else:
                        student = unwrapped
                    student_out = student(**inputs)
                    logits = student_out.logits
                    shift_logits = logits[..., :-1, :].contiguous()
                    shift_labels = labels[..., 1:].contiguous()
                    loss = F.cross_entropy(
                        shift_logits.view(-1, shift_logits.size(-1)),
                        shift_labels.view(-1),
                        ignore_index=-100,
                    )
                if return_outputs:
                    return loss, student_out
                return loss

            # Store labels for the masked KD loss
            if hasattr(unwrapped, '_bypass_teacher'):
                # Bypass mode (Qwen2 + EMO): teacher is separate, not wrapped
                # by DeepSpeed. Strip labels from forward inputs so neither the
                # teacher nor student wastes memory computing an internal CE
                # loss over the full (B*S, vocab) softmax — we only need the
                # logits, and KL is computed in chunks below.
                inputs_no_labels = {k: v for k, v in inputs.items() if k != "labels"}
                teacher = unwrapped._bypass_teacher
                with torch.no_grad():
                    teacher.eval()
                    teacher_out = teacher(**inputs_no_labels)
                    teacher_logits = teacher_out.logits.detach()

                # Student forward through DeepSpeed engine (backward hooks registered here)
                outputs = model(**inputs_no_labels)

                # Compute KL loss directly from student outputs (in computation graph)
                loss = self._kd_criterion(outputs, teacher_logits, labels)
            else:
                # Standard ModelOpt mode (Qwen3 etc.): DistillationModel handles both
                outputs = model(**inputs)

                if self.compute_loss_func is not None:
                    loss = self.compute_loss_func()
                else:
                    loss = model.compute_kd_loss(labels=labels)

            # Add intermediate state MSE loss (Minitron-style dynamic alpha)
            if self._intermediate_loss_config and hasattr(outputs, 'hidden_states') and outputs.hidden_states is not None:
                l_is = 0.0
                n = 0
                is_layers = self._intermediate_loss_config["layers"]
                cache = self._intermediate_loss_config["cache"]
                for idx in is_layers:
                    if idx in cache:
                        # hidden_states[0] = embedding output, hidden_states[i+1] = layer i output
                        h_s = outputs.hidden_states[idx + 1]
                        h_t = cache[idx]
                        l_is = l_is + F.mse_loss(h_s.float(), h_t.float())
                        n += 1
                if n > 0:
                    l_is = l_is / n
                    # Dynamic alpha: scale intermediate loss to match logit loss magnitude
                    alpha = loss.detach() / (l_is.detach() + 1e-8)
                    loss = loss + alpha * l_is
                    # Store for logging
                    self.intermediate_loss_accumulator.append(l_is.detach().item())
                    self.alpha_accumulator.append(alpha.item())

            # Compute metrics for logging (only on last micro-batch to avoid
            # NCCL collectives during gradient accumulation — causes deadlock with MoE)
            if model.training and labels is not None and hasattr(outputs, 'logits') and self.accelerator.sync_gradients:
                with torch.no_grad():
                    logits = outputs.logits.detach()
                    # Shift for causal LM: predict next token
                    shift_logits = logits[..., :-1, :].contiguous()
                    shift_labels = labels[..., 1:].contiguous()

                    # Compute CE loss (ignores padding via ignore_index=-100)
                    ce_loss = F.cross_entropy(
                        shift_logits.view(-1, shift_logits.size(-1)),
                        shift_labels.view(-1),
                        ignore_index=-100,
                        reduction='mean'
                    )

                    # Gather across GPUs and store
                    ce_loss_gathered = self.accelerator.gather_for_metrics(ce_loss).mean().item()
                    perplexity = min(torch.exp(torch.tensor(ce_loss_gathered)).item(), 1e6)

                    self.ce_loss_accumulator.append(ce_loss_gathered)
                    self.perplexity_accumulator.append(perplexity)
                    # NOTE: We average perplexities instead of computing exp(avg_ce_loss).
                    # Due to Jensen's inequality, mean(exp(x)) >= exp(mean(x)), so this
                    # slightly overestimates perplexity (~1-5%). Kept for consistency
                    # across experiments. For accurate perplexity, use checkpoint eval.

                    # Compute entropy chunked along the seq dim to avoid
                    # materializing a (B*S, V) softmax (≥1.5 GB at mbs=2 +
                    # seq=4096 + vocab=100K, which OOMs on A100-40GB).
                    B, S, V = logits.shape
                    chunk = max(64, min(S, (60 * 1024 * 1024) // (2 * V)))
                    parts = []
                    for start in range(0, S, chunk):
                        end = min(S, start + chunk)
                        lp = F.log_softmax(logits[:, start:end, :], dim=-1)
                        parts.append(-(lp.exp() * lp).sum(dim=-1))
                    per_token_entropy = torch.cat(parts, dim=1)  # (B, S)
                    if "attention_mask" in inputs:
                        attention_mask = inputs["attention_mask"]
                        entropy = torch.sum(per_token_entropy * attention_mask) / attention_mask.sum()
                    else:
                        entropy = torch.mean(per_token_entropy)
                    entropy_gathered = self.accelerator.gather_for_metrics(entropy).mean().item()
                    self.entropy_accumulator.append(entropy_gathered)

                    # Compute num_tokens (gather across all GPUs)
                    if "attention_mask" in inputs:
                        num_tokens_batch = self.accelerator.gather_for_metrics(inputs["attention_mask"].sum()).sum().item()
                    else:
                        # For packing (no attention_mask), count all tokens and gather across GPUs
                        local_num_tokens = torch.tensor(logits.shape[0] * logits.shape[1], device=logits.device)
                        num_tokens_batch = self.accelerator.gather_for_metrics(local_num_tokens).sum().item()
                    self._total_train_tokens += num_tokens_batch

                    # Compute mean_token_accuracy
                    predictions = shift_logits.argmax(dim=-1)
                    mask = shift_labels != -100
                    correct_predictions = (predictions == shift_labels) & mask
                    correct_tokens = self.accelerator.gather_for_metrics(correct_predictions.sum())
                    total_tokens = self.accelerator.gather_for_metrics(mask.sum())
                    total_sum = total_tokens.sum()
                    accuracy = (correct_tokens.sum() / total_sum).item() if total_sum > 0 else 0.0
                    self.accuracy_accumulator.append(accuracy)

            if return_outputs:
                return (loss, outputs)
            return loss

        def log(self, logs, start_time=None):
            """Override log to include CE loss, perplexity, entropy, accuracy, and per-token KD loss."""
            # Add CE loss and perplexity if available
            if len(self.ce_loss_accumulator) > 0:
                avg_ce_loss = sum(self.ce_loss_accumulator) / len(self.ce_loss_accumulator)
                avg_perplexity = sum(self.perplexity_accumulator) / len(self.perplexity_accumulator)

                logs["ce_loss"] = avg_ce_loss
                logs["perplexity"] = avg_perplexity

                # Clear accumulators
                self.ce_loss_accumulator = []
                self.perplexity_accumulator = []

            # Add entropy if available
            if len(self.entropy_accumulator) > 0:
                avg_entropy = sum(self.entropy_accumulator) / len(self.entropy_accumulator)
                logs["entropy"] = avg_entropy
                self.entropy_accumulator = []

            # Add mean_token_accuracy if available
            if len(self.accuracy_accumulator) > 0:
                avg_accuracy = sum(self.accuracy_accumulator) / len(self.accuracy_accumulator)
                logs["mean_token_accuracy"] = avg_accuracy
                self.accuracy_accumulator = []

            # Add intermediate loss and alpha if available
            if len(self.intermediate_loss_accumulator) > 0:
                avg_is_loss = sum(self.intermediate_loss_accumulator) / len(self.intermediate_loss_accumulator)
                avg_alpha = sum(self.alpha_accumulator) / len(self.alpha_accumulator)
                logs["intermediate_loss"] = avg_is_loss
                logs["alpha"] = avg_alpha
                self.intermediate_loss_accumulator = []
                self.alpha_accumulator = []

            # Add num_tokens (cumulative)
            if self._total_train_tokens > 0:
                logs["num_tokens"] = self._total_train_tokens

            # Compute per-token KD loss from the logged loss
            # The Trainer accumulates raw loss over grad_accum micro-batches, then
            # _nested_gather().mean() averages across GPUs (not sums).
            # So logged loss = grad_accum * per_token_loss
            # Therefore: per_token_loss = logs["loss"] / grad_accum
            if "loss" in logs and self.model.training:
                grad_accum = self.args.gradient_accumulation_steps
                per_token_loss = logs["loss"] / grad_accum
                logs["per_token_loss"] = per_token_loss

            # Call parent log method
            if start_time is not None:
                super().log(logs, start_time)
            else:
                super().log(logs)

        def save_model(self, output_dir=None, _internal_call=False, *args, **kwargs):
            """Override save_model to fix architecture name in config.json after saving.

            We don't use export_student=True because it modifies self.model in place,
            which breaks subsequent training steps. Instead, we save normally and fix
            the config.json afterwards.
            """
            # Save normally using parent class
            SFTTrainer.save_model(self, output_dir, _internal_call, *args, **kwargs)

            # Fix the config.json to use Qwen3ForCausalLM instead of DistillQwen3ForCausalLM
            if output_dir is None:
                output_dir = self.args.output_dir
            config_path = os.path.join(output_dir, "config.json")
            if os.path.exists(config_path) and os.path.getsize(config_path) > 0:
                try:
                    import json
                    with open(config_path, 'r') as f:
                        config = json.load(f)
                    # Fix distillation wrapper class names back to originals
                    archs = config.get("architectures", [])
                    if archs and archs[0].startswith("Distill"):
                        config["architectures"] = [archs[0].replace("Distill", "", 1)]
                        with open(config_path, 'w') as f:
                            json.dump(config, f, indent=2)
                except (json.JSONDecodeError, IOError) as e:
                    # Config file may be incomplete during distributed saving
                    pass

    # Configure training arguments
    # Use constant scheduler as placeholder when WSD is selected (we'll replace it after trainer creation)
    scheduler_type = "constant" if args.scheduler_type == "wsd" else "cosine"

    # Prepare eval dataset if eval_ppl_steps is set
    # Uses Trainer's built-in eval loop (properly synchronized across ranks).
    eval_dataset = None
    if args.eval_ppl_steps is not None:
        from datasets import load_dataset as _ld, Dataset as _Dataset
        if is_main_process:
            print("Preparing WikiText-2 eval dataset...")
        test_ds = _ld("wikitext", "wikitext-2-raw-v1", split="test")
        # Create text chunks that SFTTrainer can tokenize via its normal pipeline
        full_text = "\n\n".join([t for t in test_ds["text"] if t.strip()])
        enc = tokenizer(full_text, return_tensors="pt", truncation=False)
        input_ids = enc["input_ids"][0]
        # Decode back into text chunks of max_length tokens each
        text_chunks = []
        for i in range(0, len(input_ids) - args.max_length, args.max_length):
            chunk_text = tokenizer.decode(input_ids[i:i + args.max_length], skip_special_tokens=False)
            text_chunks.append(chunk_text)
            if len(text_chunks) >= 50:
                break
        eval_dataset = _Dataset.from_dict({args.text_field: text_chunks})
        if is_main_process:
            print(f"  WikiText-2 eval: {len(text_chunks)} chunks × {args.max_length} tokens")

    training_args = SFTConfig(
        output_dir=args.output_dir,
        seed=args.seed,
        learning_rate=args.learning_rate,
        lr_scheduler_type=scheduler_type,
        warmup_steps=args.warmup_steps if args.scheduler_type == "cosine" else 0,  # WSD handles warmup itself
        weight_decay=args.weight_decay,
        per_device_train_batch_size=args.per_device_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        max_steps=args.max_steps,
        bf16=args.bf16,
        tf32=True,
        # save_strategy="no" is REQUIRED to skip the periodic checkpoint. HF
        # Trainer force-saves at max_steps whenever save_strategy=="steps"
        # (see trainer_callback.py: on_step_end sets should_save=True at
        # global_step>=max_steps), so a high save_steps alone does NOT suppress
        # it — that's what kept writing the 99 GB checkpoint-200/ that OOMKilled
        # the pods. We never resume a 200-step run; the only save we want is the
        # final teacher-stripped export. Gated on save_steps>max_steps so normal
        # (resumable) callers are unaffected.
        save_strategy="no" if args.save_steps > args.max_steps else "steps",
        save_steps=args.save_steps,
        logging_steps=args.logging_steps,
        gradient_checkpointing=args.gradient_checkpointing,
        gradient_checkpointing_kwargs={"use_reentrant": False} if args.gradient_checkpointing else None,
        dataloader_drop_last=True,
        report_to="tensorboard",
        max_length=args.max_length,
        dataset_text_field=args.text_field,
        # Packing with Qwen2 student + DeepSpeed ZeRO-2 + gradient checkpointing causes
        # broken gradient flow (grad_norm=sqrt(2), loss=0 from step 2). Disable for Qwen2.
        packing=(getattr(student_model.config, 'model_type', '') != 'qwen2'),
        deepspeed=args.deepspeed,
        local_rank=local_rank,
        ddp_find_unused_parameters=False,
        save_total_limit=args.save_total_limit,
        # Built-in eval (properly synchronized across ranks, no NCCL issues)
        eval_strategy="steps" if args.eval_ppl_steps is not None else "no",
        eval_steps=args.eval_ppl_steps,
        per_device_eval_batch_size=args.per_device_batch_size,
        eval_on_start=False,
        label_names=["labels"],  # Required: SFTConfig defaults to None → Trainer skips loss in eval
        ddp_timeout=7200,  # 2h NCCL timeout (default 1800s too short for eval pauses)
    )

    # Prepare WSD scheduler config if selected
    wsd_config = None
    if args.scheduler_type == "wsd":
        num_warmup_steps = args.warmup_steps
        num_decay_steps = args.decay_steps if args.decay_steps is not None else (args.max_steps - args.warmup_steps)
        num_stable_steps = max(0, args.max_steps - num_warmup_steps - num_decay_steps)

        if is_main_process:
            print(f"\nWSD scheduler configuration:")
            print(f"  Warmup steps: {num_warmup_steps}")
            print(f"  Stable steps: {num_stable_steps}")
            print(f"  Decay steps: {num_decay_steps}")
            print(f"  Total steps: {args.max_steps}")

        wsd_config = {
            "warmup_steps": num_warmup_steps,
            "stable_steps": num_stable_steps,
            "decay_steps": num_decay_steps,
            "min_lr_ratio": args.min_lr / args.learning_rate,
        }

    # Prepare intermediate loss config
    intermediate_loss_config = None
    if args.intermediate_loss and _is_layers:
        intermediate_loss_config = {
            "layers": _is_layers,
            "cache": _teacher_hidden_cache,
        }

    # Create trainer
    if is_main_process:
        print("\nCreating trainer...")
    trainer = KDSFTTrainer(
        model=model,
        args=training_args,
        train_dataset=dataset,
        eval_dataset=eval_dataset,
        processing_class=tokenizer,
        wsd_config=wsd_config,
        intermediate_loss_config=intermediate_loss_config,
    )

    # Set KD parameters for direct KL computation (used in bypass mode)
    trainer._kd_temperature = args.temperature
    trainer._kd_direction = args.kl_direction

    if eval_dataset is not None and is_main_process:
        print(f"Built-in eval: every {args.eval_ppl_steps} steps (WikiText-2, {len(eval_dataset)} chunks)")

    # Run training
    if is_main_process:
        print("\n" + "=" * 60)
        print("Starting distillation training...")
        print("=" * 60)

    # Handle resume: "true" means auto-detect latest checkpoint in output_dir
    resume_ckpt = args.resume_from_checkpoint
    if resume_ckpt and resume_ckpt.lower() == "true":
        import glob as _glob
        ckpts = sorted(_glob.glob(os.path.join(args.output_dir, "checkpoint-*")),
                       key=lambda p: int(p.split("-")[-1]))
        if ckpts:
            resume_ckpt = ckpts[-1]
            if is_main_process:
                print(f"Auto-resuming from: {resume_ckpt}")
        else:
            resume_ckpt = None
            if is_main_process:
                print("No checkpoints found, starting from scratch.")

    train_result = trainer.train(resume_from_checkpoint=resume_ckpt)

    # Save final model
    if is_main_process:
        print("\nExporting and saving final model...")

    final_output_dir = output_path / "final"
    final_output_dir.mkdir(parents=True, exist_ok=True)

    # Export student from distillation wrapper
    final_model = mtd.export(model)

    # Save
    if is_main_process:
        # mtd.export() returns the student class but our custom bypass teacher
        # stays attached as the `_bypass_teacher.*` submodule, so a plain
        # save_pretrained would serialize the ~27 GB teacher too (and move it
        # all through host RAM). Filter those keys out: only student tensors
        # (~3 GB) are written and moved to CPU. state_dict() returns references
        # to the already-resident params, so dropping teacher keys avoids the
        # extra host-RAM copy rather than adding one.
        full_sd = final_model.state_dict()
        student_sd = {k: v for k, v in full_sd.items()
                      if not k.startswith("_bypass_teacher.")}
        n_drop = len(full_sd) - len(student_sd)
        del full_sd
        print(f"  stripping {n_drop} _bypass_teacher.* keys; "
              f"saving {len(student_sd)} student tensors")
        final_model.save_pretrained(final_output_dir, state_dict=student_sd)
        tokenizer.save_pretrained(final_output_dir)

        # Ensure config.json names the student class, not the Distill* wrapper.
        config_path = final_output_dir / "config.json"
        if config_path.exists():
            with open(config_path) as f:
                _cfg = json.load(f)
            _archs = _cfg.get("architectures", [])
            if _archs and any(a.startswith("Distill") for a in _archs):
                _cfg["architectures"] = [a.replace("Distill", "", 1) for a in _archs]
                with open(config_path, "w") as f:
                    json.dump(_cfg, f, indent=2)

        # Save training info
        training_info = {
            "teacher": args.teacher,
            "student": args.student,
            "dataset": args.dataset,
            "dataset_config": args.dataset_config,
            "max_steps": args.max_steps,
            "temperature": args.temperature,
            "teacher_top_k": args.teacher_top_k,
            "kl_direction": args.kl_direction,
            "intermediate_loss": args.intermediate_loss,
            "intermediate_loss_layers": _is_layers if args.intermediate_loss else None,
            "learning_rate": args.learning_rate,
            "per_device_batch_size": args.per_device_batch_size,
            "gradient_accumulation_steps": args.gradient_accumulation_steps,
            "max_length": args.max_length,
            "scheduler_type": args.scheduler_type,
            "decay_steps": args.decay_steps,
            "save_total_limit": args.save_total_limit,
            "eval_ppl_steps": args.eval_ppl_steps,
            "final_loss": train_result.training_loss,
            "global_step": train_result.global_step,
        }
        with open(final_output_dir / "training_info.json", "w") as f:
            json.dump(training_info, f, indent=2)

        print(f"\nTraining complete!")
        print(f"Final loss: {train_result.training_loss:.4f}")
        print(f"Steps trained: {train_result.global_step}")
        print(f"Model saved to: {final_output_dir}")


if __name__ == "__main__":
    main()
