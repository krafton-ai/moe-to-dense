# SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
Distillation Trainer for Qwen3 compression pipeline.

Wraps the Model-Optimizer distillation functionality with
configurable teacher-student setups for knowledge transfer.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn


@dataclass
class DistillationConfig:
    """Configuration for knowledge distillation."""

    # Model paths
    teacher_model_path: str | None = None
    student_model_path: str | None = None

    # Distillation hyperparameters (Minitron paper: temperature=1.0 works best)
    temperature: float = 1.0
    kd_loss_weight: float = 1.0  # Weight for KD loss vs task loss

    # Training hyperparameters
    learning_rate: float = 1e-4
    min_learning_rate: float = 1e-5
    lr_scheduler: str = "cosine"
    warmup_ratio: float = 0.01
    weight_decay: float = 0.01

    # Batch settings
    per_device_batch_size: int = 1
    gradient_accumulation_steps: int = 8
    total_batch_size: int = 64  # Effective batch size across all devices

    # Training duration
    max_steps: int = -1
    num_epochs: int = 1
    max_tokens: int | None = None  # Alternative: train for N tokens

    # Dataset
    dataset_name: str = "wikitext"
    dataset_config: str = "wikitext-103-raw-v1"
    max_length: int = 2048

    # Checkpointing
    save_steps: int = 1000
    eval_steps: int = 500
    logging_steps: int = 10

    # Precision
    bf16: bool = True
    tf32: bool = True

    # Output
    output_dir: str = "./distillation_output"

    # Advanced
    gradient_checkpointing: bool = True
    freeze_teacher: bool = True


@dataclass
class DistillationResult:
    """Result from a distillation run."""

    student_model: nn.Module
    final_loss: float
    eval_loss: float | None = None
    training_steps: int = 0
    tokens_trained: int = 0
    checkpoints: list[str] = field(default_factory=list)


class DistillationTrainer:
    """
    Knowledge distillation trainer for LLMs.

    Uses Model-Optimizer's distillation API with HuggingFace integration.
    Supports various teacher-student configurations for the compression pipeline.
    """

    def __init__(self, config: DistillationConfig):
        """
        Initialize the trainer.

        Args:
            config: Distillation configuration.
        """
        self.config = config
        self._validate_config()

    def _validate_config(self):
        """Validate configuration."""
        if self.config.teacher_model_path is None:
            raise ValueError("teacher_model_path must be specified")
        if self.config.student_model_path is None:
            raise ValueError("student_model_path must be specified")

    def setup_models(
        self,
        teacher_model: nn.Module | None = None,
        student_model: nn.Module | None = None,
        dtype: torch.dtype = torch.bfloat16,
        device_map: str = "auto",
    ) -> tuple[nn.Module, nn.Module]:
        """
        Load and setup teacher and student models.

        Args:
            teacher_model: Pre-loaded teacher model (optional).
            student_model: Pre-loaded student model (optional).
            dtype: Model dtype.
            device_map: Device mapping.

        Returns:
            Tuple of (teacher_model, student_model).
        """
        from transformers import AutoModelForCausalLM

        # Load teacher if not provided
        if teacher_model is None:
            print(f"Loading teacher model from {self.config.teacher_model_path}...")
            teacher_model = AutoModelForCausalLM.from_pretrained(
                self.config.teacher_model_path,
                torch_dtype=dtype,
                device_map=device_map,
                trust_remote_code=True,
            )

        # Load student if not provided
        if student_model is None:
            print(f"Loading student model from {self.config.student_model_path}...")
            student_model = AutoModelForCausalLM.from_pretrained(
                self.config.student_model_path,
                torch_dtype=dtype,
                device_map=device_map,
                trust_remote_code=True,
            )

        # Freeze teacher
        if self.config.freeze_teacher:
            for param in teacher_model.parameters():
                param.requires_grad = False
            teacher_model.eval()

        return teacher_model, student_model

    def convert_to_distillation(
        self,
        student_model: nn.Module,
        teacher_model: nn.Module,
    ) -> nn.Module:
        """
        Convert student model to distillation mode.

        Args:
            student_model: The student model.
            teacher_model: The teacher model.

        Returns:
            Student model wrapped for distillation.
        """
        import modelopt.torch.distill as mtd
        from modelopt.torch.distill.plugins.huggingface import LMLogitsLoss

        kd_config = {
            "teacher_model": teacher_model,
            "criterion": LMLogitsLoss(temperature=self.config.temperature),
        }

        converted_model = mtd.convert(student_model, mode=[("kd_loss", kd_config)])
        return converted_model

    def create_dataset(
        self,
        tokenizer: Any,
        split: str = "train",
        max_samples: int | None = None,
    ) -> Any:
        """
        Create a dataset for distillation.

        Args:
            tokenizer: The tokenizer.
            split: Dataset split.
            max_samples: Maximum samples.

        Returns:
            Processed dataset.
        """
        from datasets import load_dataset

        print(f"Loading dataset {self.config.dataset_name}...")
        dataset = load_dataset(
            self.config.dataset_name,
            self.config.dataset_config,
            split=split,
        )

        if max_samples:
            dataset = dataset.select(range(min(max_samples, len(dataset))))

        return dataset

    def create_trainer(
        self,
        model: nn.Module,
        tokenizer: Any,
        train_dataset: Any,
        eval_dataset: Any | None = None,
    ) -> Any:
        """
        Create the distillation trainer.

        Args:
            model: The distillation model.
            tokenizer: The tokenizer.
            train_dataset: Training dataset.
            eval_dataset: Evaluation dataset.

        Returns:
            Configured trainer.
        """
        import transformers
        from modelopt.torch.distill.plugins.huggingface import KDTrainer
        from trl import SFTTrainer

        # Create combined trainer class
        class KDSFTTrainer(SFTTrainer, KDTrainer):
            pass

        # Configure training arguments
        training_args = transformers.TrainingArguments(
            output_dir=self.config.output_dir,
            learning_rate=self.config.learning_rate,
            lr_scheduler_type=self.config.lr_scheduler,
            warmup_ratio=self.config.warmup_ratio,
            weight_decay=self.config.weight_decay,
            per_device_train_batch_size=self.config.per_device_batch_size,
            gradient_accumulation_steps=self.config.gradient_accumulation_steps,
            max_steps=self.config.max_steps,
            num_train_epochs=self.config.num_epochs,
            bf16=self.config.bf16,
            tf32=self.config.tf32,
            save_steps=self.config.save_steps,
            eval_steps=self.config.eval_steps if eval_dataset else None,
            evaluation_strategy="steps" if eval_dataset else "no",
            logging_steps=self.config.logging_steps,
            gradient_checkpointing=self.config.gradient_checkpointing,
            dataloader_drop_last=True,
            report_to="tensorboard",
        )

        # Create trainer
        trainer = KDSFTTrainer(
            model=model,
            args=training_args,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            processing_class=tokenizer,
        )

        return trainer

    def train(
        self,
        teacher_model: nn.Module | None = None,
        student_model: nn.Module | None = None,
        train_dataset: Any | None = None,
        eval_dataset: Any | None = None,
        resume_from_checkpoint: str | None = None,
    ) -> DistillationResult:
        """
        Run knowledge distillation training.

        Args:
            teacher_model: Pre-loaded teacher model.
            student_model: Pre-loaded student model.
            train_dataset: Pre-loaded training dataset.
            eval_dataset: Pre-loaded eval dataset.
            resume_from_checkpoint: Path to resume from.

        Returns:
            DistillationResult with the trained model.
        """
        import modelopt.torch.distill as mtd
        import modelopt.torch.opt as mto
        from transformers import AutoTokenizer

        # Enable HuggingFace checkpointing integration
        mto.enable_huggingface_checkpointing()

        # Setup models
        teacher, student = self.setup_models(
            teacher_model=teacher_model,
            student_model=student_model,
        )

        # Load tokenizer
        tokenizer = AutoTokenizer.from_pretrained(
            self.config.teacher_model_path,
            trust_remote_code=True,
        )
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        tokenizer.padding_side = "right"

        # Convert to distillation model
        model = self.convert_to_distillation(student, teacher)

        # Fix generation config warnings
        if hasattr(model, "generation_config"):
            model.generation_config.temperature = None
            model.generation_config.top_p = None

        # Create datasets if not provided
        if train_dataset is None:
            train_dataset = self.create_dataset(tokenizer, split="train")

        # Create trainer
        trainer = self.create_trainer(
            model=model,
            tokenizer=tokenizer,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
        )

        # Run training
        print("Starting distillation training...")
        train_result = trainer.train(resume_from_checkpoint=resume_from_checkpoint)

        # Evaluate if eval dataset exists
        eval_loss = None
        if eval_dataset is not None:
            print("Running evaluation...")
            eval_result = trainer.evaluate()
            eval_loss = eval_result.get("eval_loss")

        # Export student model
        print("Exporting student model...")
        final_model = mtd.export(model)

        # Save final model
        output_dir = Path(self.config.output_dir) / "final"
        output_dir.mkdir(parents=True, exist_ok=True)
        trainer.save_model(str(output_dir), export_student=True)
        tokenizer.save_pretrained(output_dir)

        return DistillationResult(
            student_model=final_model,
            final_loss=train_result.training_loss,
            eval_loss=eval_loss,
            training_steps=train_result.global_step,
            checkpoints=[str(output_dir)],
        )

    def export_student(self, model: nn.Module) -> nn.Module:
        """
        Export the student model from distillation wrapper.

        Args:
            model: The distillation-wrapped model.

        Returns:
            Exported student model.
        """
        import modelopt.torch.distill as mtd

        return mtd.export(model)


def quick_distill(
    teacher_path: str,
    student_path: str,
    output_dir: str,
    max_steps: int = 1000,
    learning_rate: float = 1e-4,
    temperature: float = 1.0,
    batch_size: int = 64,
) -> DistillationResult:
    """
    Convenience function for quick distillation setup.

    Args:
        teacher_path: Path to teacher model.
        student_path: Path to student model.
        output_dir: Output directory.
        max_steps: Maximum training steps.
        learning_rate: Learning rate.
        temperature: Distillation temperature.
        batch_size: Total batch size.

    Returns:
        DistillationResult.
    """
    config = DistillationConfig(
        teacher_model_path=teacher_path,
        student_model_path=student_path,
        output_dir=output_dir,
        max_steps=max_steps,
        learning_rate=learning_rate,
        temperature=temperature,
        total_batch_size=batch_size,
    )

    trainer = DistillationTrainer(config)
    return trainer.train()
