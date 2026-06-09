#!/usr/bin/env python3
"""Run distillation with a randomly initialized student model.

This serves two purposes:
1. Understand what the logged training loss represents (by comparing with manual KL)
2. Provide a baseline for comparison with the merged model

The random student has the same architecture as the merged model but with random weights.
"""

import argparse
import json
import os
import sys
from datetime import datetime
from pathlib import Path

import torch
import torch.nn.functional as F
from datasets import load_dataset
from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    AutoTokenizer,
)
from transformers.modeling_outputs import CausalLMOutputWithPast

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent.parent.parent))

import modelopt.torch.distill as mtd
from modelopt.torch.distill import convert
from modelopt.torch.distill.plugins.huggingface import KDTrainer
from trl import SFTConfig, SFTTrainer
from trl.trainer.utils import entropy_from_logits


class MaskedLMLogitsLoss(mtd.LogitsDistillationLoss):
    """Logits loss for knowledge distillation with padding masking."""

    def __init__(self, temperature: float = 1.0):
        # Use reduction="none" so we can apply masking before reducing
        super().__init__(temperature=temperature, reduction="none")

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

        # Compute softmax with temperature
        soft_log_probs = F.log_softmax(logits_s / self._temperature, dim=-1)
        soft_targets = F.softmax(logits_t / self._temperature, dim=-1)

        # Flatten to (B*T, V)
        batch_size, seq_len, vocab_size = soft_log_probs.shape
        soft_log_probs = soft_log_probs.view(-1, vocab_size)
        soft_targets = soft_targets.view(-1, vocab_size)

        # Compute per-position KL divergence (reduction="none" gives per-element)
        kl_per_element = F.kl_div(soft_log_probs, soft_targets.detach(), reduction="none")
        # Sum over vocab dimension to get per-position KL
        kl_per_position = kl_per_element.sum(dim=-1)  # (B*T,)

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


# Dataset loading removed - will load directly in main() like original distillation


def main():
    parser = argparse.ArgumentParser(
        description="Distillation with randomly initialized student (baseline)",
    )

    # Model paths
    parser.add_argument(
        "--teacher",
        type=str,
        default="Qwen/Qwen3-30B-A3B",
        help="Teacher model path",
    )
    parser.add_argument(
        "--student-config",
        type=str,
        required=True,
        help="Path to merged model config (we'll use config but reinitialize weights)",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="./checkpoints/distilled/random_baseline",
        help="Output directory",
    )

    # Training settings (MATCH EXPERIMENT 2 EXACTLY)
    parser.add_argument("--max-steps", type=int, default=1000,
                       help="Max training steps (default: 1000, same as Experiment 2)")
    parser.add_argument("--learning-rate", type=float, default=1e-4,
                       help="Peak learning rate (default: 1e-4)")
    parser.add_argument("--min-lr", type=float, default=1e-5,
                       help="Minimum learning rate (default: 1e-5)")
    parser.add_argument("--warmup-steps", type=int, default=100)
    parser.add_argument("--temperature", type=float, default=1.0)

    # Batch settings
    parser.add_argument("--per-device-batch-size", type=int, default=4)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=24)
    parser.add_argument("--max-length", type=int, default=4096)

    # Other
    parser.add_argument("--save-steps", type=int, default=50)
    parser.add_argument("--logging-steps", type=int, default=10)
    parser.add_argument("--deepspeed", type=str, default=None)
    parser.add_argument("--local_rank", type=int, default=-1)
    parser.add_argument(
        "--resume",
        type=str,
        default=None,
        help="Resume from checkpoint path",
    )
    parser.add_argument(
        "--random-mlp-only",
        action="store_true",
        help="Load model from student-config but reinitialize only MLP weights randomly. "
             "Keeps attention, embeddings, and norms from the source model.",
    )

    args = parser.parse_args()

    print("=" * 80)
    print("Random Baseline Distillation")
    print("=" * 80)
    print("\nPurpose:")
    print("  1. Understand logged training loss by comparing with manual KL")
    print("  2. Provide baseline for merged model comparison")
    print("\nConfiguration:")
    print(f"  Teacher: {args.teacher}")
    print(f"  Student: Random initialization (config from {args.student_config})")
    print(f"  Output: {args.output_dir}")
    print(f"  Max steps: {args.max_steps}")
    print(f"  Temperature: {args.temperature}")
    print(f"  Batch: {args.per_device_batch_size} × {args.gradient_accumulation_steps} accum")
    print("=" * 80)

    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load teacher tokenizer
    print("\nLoading teacher tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(args.teacher, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Load teacher model
    print(f"Loading teacher model: {args.teacher}")
    teacher = AutoModelForCausalLM.from_pretrained(
        args.teacher,
        torch_dtype=torch.bfloat16,
        device_map="auto" if not args.deepspeed else None,
        trust_remote_code=True,
        attn_implementation="flash_attention_2",  # Required for packing with document masking
    )

    # Freeze teacher
    for param in teacher.parameters():
        param.requires_grad = False
    teacher.eval()

    # Load student model
    print(f"\nLoading student from: {args.student_config}")

    if args.random_mlp_only:
        # Load full model, then reinitialize only MLP weights
        print("Mode: Random MLP only (keeping attention/embeddings)")
        student = AutoModelForCausalLM.from_pretrained(
            args.student_config,
            torch_dtype=torch.bfloat16,
            device_map="auto" if not args.deepspeed else None,
            trust_remote_code=True,
            attn_implementation="flash_attention_2",
        )

        # Reinitialize only MLP weights
        print("Reinitializing MLP weights randomly...")
        mlp_param_count = 0
        for name, module in student.named_modules():
            if any(mlp_name in name for mlp_name in ["gate_proj", "up_proj", "down_proj"]):
                if hasattr(module, "weight"):
                    # Use same initialization as HuggingFace default (normal with std=0.02)
                    torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
                    mlp_param_count += module.weight.numel()
                if hasattr(module, "bias") and module.bias is not None:
                    torch.nn.init.zeros_(module.bias)
                    mlp_param_count += module.bias.numel()

        print(f"  Reinitialized {mlp_param_count:,} MLP parameters")
        print("\n⚠️  IMPORTANT: Only MLP weights are random")
        print("Attention, embeddings, and norms are from the source model")
        student_config = student.config
    else:
        # Full random initialization
        print("Mode: Full random initialization")
        student_config = AutoConfig.from_pretrained(args.student_config, trust_remote_code=True)

        print("Initializing student with RANDOM WEIGHTS...")
        student = AutoModelForCausalLM.from_config(
            student_config,
            torch_dtype=torch.bfloat16,
            trust_remote_code=True,
            attn_implementation="flash_attention_2",
        )

        print("\n⚠️  IMPORTANT: Student weights are RANDOMLY INITIALIZED")
        print("This is different from the merged model which preserves teacher knowledge")

    print(f"\nStudent model architecture:")
    print(f"  Hidden size: {student_config.hidden_size}")
    print(f"  Num layers: {student_config.num_hidden_layers}")
    print(f"  Num attention heads: {student_config.num_attention_heads}")
    print(f"  Intermediate size: {student_config.intermediate_size}")
    print(f"  Vocab size: {student_config.vocab_size}")
    print(f"  Parameters: ~{sum(p.numel() for p in student.parameters()) / 1e9:.2f}B")

    # Setup distillation
    print("\nSetting up distillation...")
    kd_config = {
        "teacher_model": teacher,
        "criterion": MaskedLMLogitsLoss(temperature=args.temperature)
    }

    student_distill = convert(
        student,
        mode=[("kd_loss", kd_config)]
    )

    # Load dataset (same as original distillation - NO pre-tokenization!)
    print("\nLoading dataset: HuggingFaceFW/fineweb-edu (sample-10BT)")
    train_dataset = load_dataset(
        "HuggingFaceFW/fineweb-edu",
        "sample-10BT",
        split="train",
        streaming=True,
    )

    # Create KDSFTTrainer class combining SFTTrainer and KDTrainer
    class KDSFTTrainer(SFTTrainer, KDTrainer):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.ce_loss_accumulator = []
            self.perplexity_accumulator = []
            self.entropy_accumulator = []
            self.accuracy_accumulator = []
            self._total_train_tokens = 0
            self._current_labels = None  # Store labels for passing to compute_kd_loss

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
            """Compute masked KD loss and CE loss for logging."""
            # Store labels for the masked KD loss
            labels = inputs.get("labels")
            self._current_labels = labels

            # Run model forward (this stores intermediate outputs for KD loss)
            outputs = model(**inputs)

            # Compute KD loss with masking via compute_loss_func
            if self.compute_loss_func is not None:
                loss = self.compute_loss_func()
            else:
                # Fallback to model's compute_kd_loss
                loss = model.compute_kd_loss(labels=labels)

            # Compute metrics for logging (only during training)
            if model.training and labels is not None and hasattr(outputs, 'logits'):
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

                    # Compute entropy using TRL's memory-efficient chunked function
                    per_token_entropy = entropy_from_logits(logits)  # (B, T)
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
                    if config.get("architectures", [None])[0] == "DistillQwen3ForCausalLM":
                        config["architectures"] = ["Qwen3ForCausalLM"]
                        with open(config_path, 'w') as f:
                            json.dump(config, f, indent=2)
                except (json.JSONDecodeError, IOError) as e:
                    # Config file may be incomplete during distributed saving
                    pass

    # Training arguments (MATCH EXPERIMENT 2 EXACTLY using SFTConfig)
    training_args = SFTConfig(
        output_dir=str(output_dir),

        # Learning rate (same as Experiment 2)
        learning_rate=args.learning_rate,
        lr_scheduler_type="cosine",
        warmup_steps=args.warmup_steps,
        weight_decay=0.01,

        # Batch size (same as Experiment 2)
        per_device_train_batch_size=args.per_device_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,

        # Training duration (same as Experiment 2)
        max_steps=args.max_steps,

        # Precision (same as Experiment 2)
        bf16=True,
        tf32=True,

        # Optimizer (same as Experiment 2: AdamW with β1=0.9, β2=0.95)
        optim="adamw_torch",
        adam_beta1=0.9,
        adam_beta2=0.95,
        max_grad_norm=1.0,

        # Memory optimization (CRITICAL - same as Experiment 2)
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},

        # Logging & saving (same as Experiment 2)
        logging_steps=args.logging_steps,
        save_steps=args.save_steps,
        save_total_limit=3,

        # DeepSpeed (same as Experiment 2)
        deepspeed=args.deepspeed,
        local_rank=args.local_rank,
        ddp_find_unused_parameters=False,

        # SFT specific settings (same as Experiment 2)
        max_length=args.max_length,
        dataset_text_field="text",
        packing=True,  # Minimize padding to avoid wasted gradients on pad tokens

        # Other (same as Experiment 2)
        dataloader_pin_memory=True,
        dataloader_drop_last=True,
        report_to="tensorboard",
    )

    # Create trainer (same as Experiment 2)
    trainer = KDSFTTrainer(
        model=student_distill,
        args=training_args,
        train_dataset=train_dataset,
        processing_class=tokenizer,
    )

    # Save configuration
    config_info = {
        "experiment": "random_baseline_distillation",
        "purpose": [
            "Understand logged training loss",
            "Provide baseline for merged model comparison",
        ],
        "teacher": args.teacher,
        "student": "random_initialization",
        "student_config_source": args.student_config,
        "max_steps": args.max_steps,
        "learning_rate": args.learning_rate,
        "warmup_steps": args.warmup_steps,
        "temperature": args.temperature,
        "per_device_batch_size": args.per_device_batch_size,
        "gradient_accumulation_steps": args.gradient_accumulation_steps,
        "max_length": args.max_length,
        "dataset": "HuggingFaceFW/fineweb-edu (sample-10BT)",
        "timestamp": datetime.now().isoformat(),
    }

    with open(output_dir / "training_config.json", "w") as f:
        json.dump(config_info, f, indent=2)

    print("\nStarting training...")
    print("=" * 80)

    # Train (with optional resume)
    trainer.train(resume_from_checkpoint=args.resume)

    # Save final model
    final_dir = output_dir / "final"
    trainer.save_model(str(final_dir))
    tokenizer.save_pretrained(str(final_dir))

    print("\n" + "=" * 80)
    print("Random Baseline Distillation Complete!")
    print("=" * 80)
    print(f"Output: {output_dir}")
    print("\nNext steps:")
    print("1. Compare initial logged loss with manual KL calculation")
    print("2. Compare with merged model baseline to see benefit of merging")
    print("=" * 80)


if __name__ == "__main__":
    main()
