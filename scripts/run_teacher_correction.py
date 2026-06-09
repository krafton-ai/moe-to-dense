#!/usr/bin/env python
"""Teacher Correction: Fine-tune teacher model on distillation data.

Based on Minitron v2 (arXiv:2408.11796v4) findings:
- Fine-tuning teacher on distillation data yields ~6% LM validation loss improvement
- Teacher correction can be done before or in parallel with distillation

Settings Sources:
================================================================================
FROM PAPER (Minitron v2):
- Learning rate: 1/5 of original peak LR
- Warmup steps: 120 steps
- Batch size: Same as original pretraining
- Min LR & decay schedule: Same as original pretraining
- Data: ~100B tokens (same data used for distillation)
- Method: Standard language modeling (next-token prediction)

MANUALLY DECIDED (adapted for our setup):
- Base peak LR estimate: 1e-4 (Qwen3 typical, not officially published)
- Corrected LR: 2e-5 (1/5 of 1e-4)
- Dataset: FineWeb-Edu (same as distillation)
- Sequence length: 4096 (same as distillation scripts)
- Effective batch size: 384 (4 GPUs × 4 per device × 24 accumulation)

PARALLELISM (for 30B model on 4x H200 140GB GPUs):
- DeepSpeed ZeRO-3 with CPU optimizer offloading
- Memory per GPU: ~122GB (model) + activations
- Alternative: Install Megatron-Core for TP=4 (faster but more complex)
================================================================================
"""

import argparse
import json
import os
import sys
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Optional

import torch
from datasets import load_dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    DataCollatorForLanguageModeling,
    Trainer,
    TrainingArguments,
)


@dataclass
class TeacherCorrectionConfig:
    """Configuration for teacher correction training.

    Attributes marked with source:
    - [PAPER]: From Minitron v2 paper
    - [MANUAL]: Manually decided for our setup
    """

    # Model settings [MANUAL: adapted for our teacher model]
    model_name: str = "Qwen/Qwen3-30B-A3B"

    # Learning rate settings
    # [PAPER]: "1/5 of peak learning rate"
    # [MANUAL]: Assuming Qwen3 peak LR ~1e-4, so correction LR = 2e-5
    learning_rate: float = 2e-5

    # [PAPER]: "same minimum learning rate"
    # [MANUAL]: Assuming min LR is 1/10 of peak = 2e-6
    min_learning_rate: float = 2e-6

    # [PAPER]: 120 warmup steps
    warmup_steps: int = 120

    # [PAPER]: "same decay schedule" - cosine decay assumed
    lr_scheduler_type: str = "cosine"

    # Batch size settings
    # [PAPER]: "same batch size as original pretraining"
    # [MANUAL]: Using our standard effective batch 384
    # Memory: ~6.1GB per sample (activations + logits), max ~16, use 12 for safety
    per_device_batch_size: int = 12
    gradient_accumulation_steps: int = 8
    # Effective batch = 4 GPUs × 12 × 8 = 384

    # Sequence length [MANUAL: same as distillation]
    max_length: int = 4096

    # Training duration
    # [PAPER]: ~100B tokens for full correction
    # [MANUAL]: Configurable, default to mini-run scale for testing
    max_steps: int = 1000  # ~1.6B tokens for testing

    # Checkpointing [MANUAL]
    save_steps: int = 250
    logging_steps: int = 10

    # Output [MANUAL]
    output_dir: str = "./checkpoints/teacher_corrected"

    # DeepSpeed [MANUAL]
    deepspeed_config: Optional[str] = "./configs/ds_zero2_teacher.json"

    # Data [MANUAL: same as distillation]
    dataset_name: str = "HuggingFaceFW/fineweb-edu"
    dataset_config: str = "sample-10BT"  # Same subset as distillation
    dataset_split: str = "train"
    streaming: bool = True

    # Other training settings [MANUAL]
    weight_decay: float = 0.01
    max_grad_norm: float = 1.0
    bf16: bool = True
    gradient_checkpointing: bool = True

    # Resume [MANUAL]
    resume_from_checkpoint: Optional[str] = None


def create_deepspeed_config(output_path: str) -> str:
    """Create DeepSpeed ZeRO-3 config optimized for 30B model training.

    ZeRO-3 shards model weights, gradients, and optimizer states across GPUs.
    For 30B model on 4x H200 (140GB each):
    - Model weights (bf16): 61GB → 15GB/GPU
    - Optimizer states (fp32): 366GB → 91GB/GPU
    - Total: ~106GB/GPU + activations (fits in 140GB)
    """
    config = {
        "bf16": {
            "enabled": True
        },
        "zero_optimization": {
            "stage": 3,
            "offload_optimizer": {
                "device": "cpu",
                "pin_memory": True
            },
            "offload_param": {
                "device": "none"  # Keep params on GPU for speed
            },
            "overlap_comm": True,
            "contiguous_gradients": True,
            "sub_group_size": 1e9,
            "reduce_bucket_size": "auto",
            "stage3_prefetch_bucket_size": "auto",
            "stage3_param_persistence_threshold": "auto",
            "stage3_max_live_parameters": 1e9,
            "stage3_max_reuse_distance": 1e9,
            "stage3_gather_16bit_weights_on_model_save": True
        },
        "gradient_accumulation_steps": "auto",
        "gradient_clipping": 1.0,
        "steps_per_print": 100,
        "train_batch_size": "auto",
        "train_micro_batch_size_per_gpu": "auto",
        "wall_clock_breakdown": False,
        "activation_checkpointing": {
            "partition_activations": True,
            "cpu_checkpointing": False,
            "contiguous_memory_optimization": True,
            "number_checkpoints": 48,  # Qwen3-30B has 48 layers
            "synchronize_checkpoint_boundary": False
        }
    }

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(config, f, indent=2)

    return output_path


def prepare_dataset(config: TeacherCorrectionConfig, tokenizer):
    """Prepare streaming dataset for language modeling."""
    print(f"Loading dataset: {config.dataset_name} ({config.dataset_config})")

    dataset = load_dataset(
        config.dataset_name,
        name=config.dataset_config,  # Use same subset as distillation
        split=config.dataset_split,
        streaming=config.streaming,
    )

    def tokenize_function(examples):
        """Tokenize and chunk text into fixed-length sequences."""
        texts = examples["text"]

        # Tokenize with padding to max_length for consistent batch sizes
        tokenized = tokenizer(
            texts,
            truncation=True,
            max_length=config.max_length,
            padding="max_length",  # Pad all to same length for distributed training
            return_attention_mask=True,
        )

        return tokenized

    # Process dataset
    tokenized_dataset = dataset.map(
        tokenize_function,
        batched=True,
        remove_columns=dataset.column_names if hasattr(dataset, 'column_names') else ["text", "id", "dump", "url", "date", "file_path", "language", "language_score", "token_count"],
    )

    return tokenized_dataset


def main():
    parser = argparse.ArgumentParser(description="Teacher Correction Training")

    # Model
    parser.add_argument("--model", type=str, default="Qwen/Qwen3-30B-A3B",
                       help="Teacher model to fine-tune")
    parser.add_argument("--output-dir", type=str,
                       default="./checkpoints/teacher_corrected",
                       help="Output directory for corrected teacher")

    # Training settings from paper
    parser.add_argument("--learning-rate", type=float, default=2e-5,
                       help="[PAPER: 1/5 of peak LR] Learning rate (default: 2e-5)")
    parser.add_argument("--warmup-steps", type=int, default=120,
                       help="[PAPER] Warmup steps (default: 120)")
    parser.add_argument("--max-steps", type=int, default=1000,
                       help="[MANUAL] Max training steps (default: 1000 for testing)")

    # Batch settings
    parser.add_argument("--per-device-batch-size", type=int, default=12,
                       help="[MANUAL] Per-device batch size (default: 12, ~6.1GB/sample)")
    parser.add_argument("--gradient-accumulation-steps", type=int, default=8,
                       help="[MANUAL] Gradient accumulation steps (default: 8)")

    # Other
    parser.add_argument("--max-length", type=int, default=4096,
                       help="[MANUAL] Max sequence length (default: 4096, same as distillation)")
    parser.add_argument("--save-steps", type=int, default=250,
                       help="Save checkpoint every N steps")
    parser.add_argument("--logging-steps", type=int, default=10,
                       help="Log every N steps")
    parser.add_argument("--deepspeed", type=str, default=None,
                       help="DeepSpeed config path (auto-generated if not provided)")
    parser.add_argument("--resume-from-checkpoint", type=str, default=None,
                       help="Resume from checkpoint")

    # DeepSpeed passes this argument
    parser.add_argument("--local_rank", type=int, default=-1,
                       help="Local rank for distributed training (set by DeepSpeed)")

    args = parser.parse_args()

    # Print settings with source
    print("=" * 70)
    print("Teacher Correction Training")
    print("=" * 70)
    print("\nSettings (source indicated):")
    print("-" * 70)
    print(f"  Model: {args.model} [MANUAL]")
    print(f"  Learning rate: {args.learning_rate} [PAPER: 1/5 of peak LR]")
    print(f"  Warmup steps: {args.warmup_steps} [PAPER]")
    print(f"  LR scheduler: cosine [PAPER: same decay schedule]")
    print(f"  Batch size: {args.per_device_batch_size} x {args.gradient_accumulation_steps} accum [PAPER: same as original]")
    print(f"  Max steps: {args.max_steps} [MANUAL: configurable]")
    print(f"  Max length: {args.max_length} [MANUAL]")
    print(f"  Dataset: FineWeb-Edu (sample-10BT) [MANUAL: same subset as distillation]")
    print("-" * 70)

    # Calculate tokens
    num_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 4
    effective_batch = num_gpus * args.per_device_batch_size * args.gradient_accumulation_steps
    total_tokens = args.max_steps * effective_batch * args.max_length
    print(f"\nTraining scale:")
    print(f"  GPUs: {num_gpus}")
    print(f"  Effective batch size: {effective_batch}")
    print(f"  Total tokens: ~{total_tokens / 1e9:.2f}B")
    print(f"  [PAPER recommends ~100B tokens for full correction]")
    print("=" * 70)

    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Create DeepSpeed config if not provided
    if args.deepspeed is None:
        ds_config_path = str(output_dir / "ds_config.json")
        args.deepspeed = create_deepspeed_config(ds_config_path)
        print(f"\nCreated DeepSpeed config: {ds_config_path}")

    # Load tokenizer
    print(f"\nLoading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(
        args.model,
        trust_remote_code=True,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Load model
    print(f"Loading model: {args.model}")
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=torch.bfloat16,
        trust_remote_code=True,
        attn_implementation="flash_attention_2",
    )

    # Enable gradient checkpointing
    model.gradient_checkpointing_enable()

    # Prepare dataset
    config = TeacherCorrectionConfig(
        model_name=args.model,
        max_length=args.max_length,
    )
    train_dataset = prepare_dataset(config, tokenizer)

    # Data collator
    data_collator = DataCollatorForLanguageModeling(
        tokenizer=tokenizer,
        mlm=False,  # Causal LM, not masked LM
    )

    # Training arguments
    training_args = TrainingArguments(
        output_dir=str(output_dir),

        # Learning rate [PAPER settings]
        learning_rate=args.learning_rate,
        lr_scheduler_type="cosine",
        warmup_steps=args.warmup_steps,

        # Batch size
        per_device_train_batch_size=args.per_device_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,

        # Training duration
        max_steps=args.max_steps,

        # Precision
        bf16=True,

        # Regularization
        weight_decay=0.01,
        max_grad_norm=1.0,

        # Logging & saving
        logging_steps=args.logging_steps,
        save_steps=args.save_steps,
        save_total_limit=3,

        # DeepSpeed
        deepspeed=args.deepspeed,

        # Other
        remove_unused_columns=False,
        dataloader_pin_memory=True,
        dataloader_drop_last=True,  # Drop incomplete batches for consistent sizes
        report_to=["tensorboard"],
    )

    # Create trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        data_collator=data_collator,
        tokenizer=tokenizer,
    )

    # Save config
    config_dict = {
        "teacher_correction": True,
        "base_model": args.model,
        "learning_rate": args.learning_rate,
        "learning_rate_source": "PAPER: 1/5 of peak LR",
        "warmup_steps": args.warmup_steps,
        "warmup_steps_source": "PAPER",
        "lr_scheduler": "cosine",
        "lr_scheduler_source": "PAPER: same decay schedule",
        "per_device_batch_size": args.per_device_batch_size,
        "gradient_accumulation_steps": args.gradient_accumulation_steps,
        "batch_size_source": "PAPER: same as original pretraining",
        "max_steps": args.max_steps,
        "max_steps_source": "MANUAL: configurable",
        "max_length": args.max_length,
        "max_length_source": "MANUAL",
        "dataset": "FineWeb-Edu",
        "dataset_source": "MANUAL: same as distillation data",
        "timestamp": datetime.now().isoformat(),
    }

    config_path = output_dir / "training_config.json"
    with open(config_path, "w") as f:
        json.dump(config_dict, f, indent=2)
    print(f"\nSaved training config to: {config_path}")

    # Train
    print("\nStarting training...")
    trainer.train(resume_from_checkpoint=args.resume_from_checkpoint)

    # Save final model
    final_dir = output_dir / "final"
    trainer.save_model(str(final_dir))
    tokenizer.save_pretrained(str(final_dir))
    print(f"\nFinal model saved to: {final_dir}")

    print("\n" + "=" * 70)
    print("Teacher Correction Complete!")
    print("=" * 70)
    print(f"Corrected teacher model: {final_dir}")
    print("\nNext steps:")
    print("1. Run distillation with corrected teacher:")
    print(f"   --teacher {final_dir}")
    print("=" * 70)


if __name__ == "__main__":
    main()
