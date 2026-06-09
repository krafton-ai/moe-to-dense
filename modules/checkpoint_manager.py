# SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
Checkpoint Manager for Qwen3 MoE compression pipeline.

Handles saving and loading intermediate models with metadata tracking
for reproducibility and ablation studies.
"""

from __future__ import annotations

import json
import shutil
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn


@dataclass
class StageMetadata:
    """Metadata for a compression stage."""

    stage_name: str
    stage_number: int
    timestamp: str = ""
    model_type: str = ""  # "moe" or "dense"

    # Source information
    source_model: str = ""
    source_checkpoint: str = ""

    # Configuration used
    config: dict[str, Any] = field(default_factory=dict)

    # Compression metrics
    original_params: int = 0
    compressed_params: int = 0
    compression_ratio: float = 0.0

    # Evaluation results (optional)
    eval_results: dict[str, float] = field(default_factory=dict)

    # Additional notes
    notes: str = ""

    def __post_init__(self):
        if not self.timestamp:
            self.timestamp = datetime.now().isoformat()


@dataclass
class PipelineState:
    """State of the entire compression pipeline."""

    pipeline_name: str
    source_model: str
    target_params: int = 0
    stages: list[StageMetadata] = field(default_factory=list)
    current_stage: int = 0
    created_at: str = ""
    updated_at: str = ""

    def __post_init__(self):
        now = datetime.now().isoformat()
        if not self.created_at:
            self.created_at = now
        self.updated_at = now


class CheckpointManager:
    """
    Manages checkpoints for the compression pipeline.

    Features:
    - Save/load models with metadata
    - Track pipeline state across stages
    - Support incremental compression runs
    - Enable ablation studies by branching from checkpoints
    """

    def __init__(self, base_dir: str | Path):
        """
        Initialize the checkpoint manager.

        Args:
            base_dir: Base directory for all checkpoints.
        """
        self.base_dir = Path(base_dir)
        self.base_dir.mkdir(parents=True, exist_ok=True)

        self.state_file = self.base_dir / "pipeline_state.json"
        self.state: PipelineState | None = None

    def init_pipeline(
        self,
        name: str,
        source_model: str,
        target_params: int = 0,
    ) -> PipelineState:
        """
        Initialize a new compression pipeline.

        Args:
            name: Name of the pipeline.
            source_model: Source model name or path.
            target_params: Target parameter count.

        Returns:
            The pipeline state.
        """
        self.state = PipelineState(
            pipeline_name=name,
            source_model=source_model,
            target_params=target_params,
        )
        self._save_state()
        return self.state

    def load_pipeline(self) -> PipelineState | None:
        """Load existing pipeline state."""
        if self.state_file.exists():
            with open(self.state_file, "r") as f:
                data = json.load(f)
            self.state = PipelineState(**data)
            # Reconstruct stages
            self.state.stages = [StageMetadata(**s) for s in data.get("stages", [])]
        return self.state

    def _save_state(self):
        """Save pipeline state to disk."""
        if self.state:
            self.state.updated_at = datetime.now().isoformat()
            with open(self.state_file, "w") as f:
                json.dump(asdict(self.state), f, indent=2)

    def get_stage_dir(self, stage_name: str, stage_number: int | None = None) -> Path:
        """Get directory for a specific stage."""
        if stage_number is not None:
            stage_dir = self.base_dir / f"stage_{stage_number:02d}_{stage_name}"
        else:
            stage_dir = self.base_dir / stage_name
        return stage_dir

    def save_checkpoint(
        self,
        model: nn.Module,
        stage_name: str,
        stage_number: int,
        config: dict[str, Any] | None = None,
        source_checkpoint: str = "",
        eval_results: dict[str, float] | None = None,
        notes: str = "",
        save_tokenizer: bool = True,
    ) -> Path:
        """
        Save a model checkpoint with metadata.

        Args:
            model: The model to save.
            stage_name: Name of the compression stage.
            stage_number: Stage number (for ordering).
            config: Configuration used for this stage.
            source_checkpoint: Path to source checkpoint (previous stage).
            eval_results: Evaluation results for this checkpoint.
            notes: Additional notes.
            save_tokenizer: Whether to save tokenizer if available.

        Returns:
            Path to the checkpoint directory.
        """
        stage_dir = self.get_stage_dir(stage_name, stage_number)
        stage_dir.mkdir(parents=True, exist_ok=True)

        # Count parameters
        total_params = sum(p.numel() for p in model.parameters())

        # Determine model type
        model_type = "moe" if self._is_moe_model(model) else "dense"

        # Create metadata
        metadata = StageMetadata(
            stage_name=stage_name,
            stage_number=stage_number,
            model_type=model_type,
            source_model=self.state.source_model if self.state else "",
            source_checkpoint=source_checkpoint,
            config=config or {},
            compressed_params=total_params,
            eval_results=eval_results or {},
            notes=notes,
        )

        # Get original params from first stage or source
        if self.state and self.state.stages:
            metadata.original_params = self.state.stages[0].compressed_params
        else:
            metadata.original_params = total_params

        if metadata.original_params > 0:
            metadata.compression_ratio = metadata.compressed_params / metadata.original_params

        # Save model
        print(f"Saving checkpoint to {stage_dir}...")
        model.save_pretrained(stage_dir)

        # Save tokenizer if requested
        if save_tokenizer and hasattr(model, "config"):
            try:
                from transformers import AutoTokenizer

                source = source_checkpoint or (self.state.source_model if self.state else None)
                if source:
                    tokenizer = AutoTokenizer.from_pretrained(source)
                    tokenizer.save_pretrained(stage_dir)
            except Exception:
                pass  # Tokenizer not available

        # Save metadata
        metadata_path = stage_dir / "stage_metadata.json"
        with open(metadata_path, "w") as f:
            json.dump(asdict(metadata), f, indent=2)

        # Update pipeline state
        if self.state:
            self.state.stages.append(metadata)
            self.state.current_stage = stage_number
            self._save_state()

        print(f"Checkpoint saved: {total_params:,} params ({model_type})")
        return stage_dir

    def load_checkpoint(
        self,
        stage_name: str | None = None,
        stage_number: int | None = None,
        path: str | Path | None = None,
        dtype: torch.dtype = torch.bfloat16,
        device_map: str = "auto",
    ) -> tuple[nn.Module, StageMetadata | None]:
        """
        Load a model checkpoint.

        Args:
            stage_name: Name of stage to load.
            stage_number: Stage number to load.
            path: Direct path to checkpoint (overrides stage_name/stage_number).
            dtype: Model dtype.
            device_map: Device mapping.

        Returns:
            Tuple of (model, metadata).
        """
        from transformers import AutoModelForCausalLM

        # Determine checkpoint path
        if path:
            checkpoint_dir = Path(path)
        elif stage_number is not None and stage_name:
            checkpoint_dir = self.get_stage_dir(stage_name, stage_number)
        elif stage_number is not None and self.state:
            # Find stage by number
            for stage in self.state.stages:
                if stage.stage_number == stage_number:
                    checkpoint_dir = self.get_stage_dir(stage.stage_name, stage_number)
                    break
            else:
                raise ValueError(f"Stage {stage_number} not found")
        else:
            raise ValueError("Must provide path, or stage_name and stage_number")

        print(f"Loading checkpoint from {checkpoint_dir}...")

        # Load model
        model = AutoModelForCausalLM.from_pretrained(
            checkpoint_dir,
            torch_dtype=dtype,
            device_map=device_map,
            trust_remote_code=True,
        )

        # Load metadata
        metadata_path = checkpoint_dir / "stage_metadata.json"
        metadata = None
        if metadata_path.exists():
            with open(metadata_path, "r") as f:
                metadata = StageMetadata(**json.load(f))

        return model, metadata

    def get_latest_checkpoint(self) -> tuple[Path | None, StageMetadata | None]:
        """Get the latest checkpoint in the pipeline."""
        if not self.state or not self.state.stages:
            return None, None

        latest = self.state.stages[-1]
        path = self.get_stage_dir(latest.stage_name, latest.stage_number)
        return path, latest

    def list_checkpoints(self) -> list[tuple[Path, StageMetadata]]:
        """List all checkpoints in the pipeline."""
        if not self.state:
            self.load_pipeline()

        result = []
        if self.state:
            for stage in self.state.stages:
                path = self.get_stage_dir(stage.stage_name, stage.stage_number)
                if path.exists():
                    result.append((path, stage))
        return result

    def branch(self, new_name: str, from_stage: int | None = None) -> "CheckpointManager":
        """
        Create a branch from a specific stage for ablation studies.

        Args:
            new_name: Name for the new branch.
            from_stage: Stage number to branch from (default: latest).

        Returns:
            New CheckpointManager for the branch.
        """
        # Create branch directory
        branch_dir = self.base_dir.parent / f"{self.base_dir.name}_{new_name}"
        branch_manager = CheckpointManager(branch_dir)

        if not self.state:
            self.load_pipeline()

        if self.state:
            # Determine branch point
            if from_stage is None:
                stages_to_copy = self.state.stages
            else:
                stages_to_copy = [s for s in self.state.stages if s.stage_number <= from_stage]

            # Initialize branch pipeline
            branch_manager.init_pipeline(
                name=f"{self.state.pipeline_name}_{new_name}",
                source_model=self.state.source_model,
                target_params=self.state.target_params,
            )

            # Copy checkpoints up to branch point
            for stage in stages_to_copy:
                src_dir = self.get_stage_dir(stage.stage_name, stage.stage_number)
                dst_dir = branch_manager.get_stage_dir(stage.stage_name, stage.stage_number)
                if src_dir.exists():
                    shutil.copytree(src_dir, dst_dir, dirs_exist_ok=True)
                branch_manager.state.stages.append(stage)

            branch_manager._save_state()

        return branch_manager

    def update_eval_results(
        self,
        stage_number: int,
        eval_results: dict[str, float],
    ):
        """Update evaluation results for a stage."""
        if not self.state:
            self.load_pipeline()

        if self.state:
            for stage in self.state.stages:
                if stage.stage_number == stage_number:
                    stage.eval_results.update(eval_results)

                    # Also update the metadata file
                    stage_dir = self.get_stage_dir(stage.stage_name, stage_number)
                    metadata_path = stage_dir / "stage_metadata.json"
                    if metadata_path.exists():
                        with open(metadata_path, "w") as f:
                            json.dump(asdict(stage), f, indent=2)
                    break

            self._save_state()

    def get_summary(self) -> str:
        """Get a summary of the pipeline state."""
        if not self.state:
            self.load_pipeline()

        if not self.state:
            return "No pipeline state found."

        lines = [
            f"Pipeline: {self.state.pipeline_name}",
            f"Source: {self.state.source_model}",
            f"Target: {self.state.target_params:,} params",
            f"Created: {self.state.created_at}",
            f"Stages: {len(self.state.stages)}",
            "",
        ]

        for stage in self.state.stages:
            ratio = f"{stage.compression_ratio:.2%}" if stage.compression_ratio else "N/A"
            lines.append(
                f"  [{stage.stage_number}] {stage.stage_name}: "
                f"{stage.compressed_params:,} params ({ratio})"
            )
            if stage.eval_results:
                for metric, value in stage.eval_results.items():
                    lines.append(f"       {metric}: {value:.4f}")

        return "\n".join(lines)

    def _is_moe_model(self, model: nn.Module) -> bool:
        """Check if model is an MoE model."""
        for name, _ in model.named_modules():
            if "experts" in name.lower() or "moe" in name.lower():
                return True
        return False
