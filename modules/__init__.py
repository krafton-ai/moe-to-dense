# SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
Modular components for MoE-to-Dense compression.

Components:
- ExpertImportanceCollector: Collect routing statistics for expert importance
- ExpertMerger: Merge MoE experts into dense MLP with various strategies
- DistillationTrainer: Knowledge distillation with configurable teacher
- CheckpointManager: Save/load intermediate models with metadata
- EvaluationSuite: Benchmark models at each stage
- DensePruner: Dense-to-Dense structured pruning (D2D baseline)
- GramCollector: Gram log-det (D-optimal) expert selection
"""

from .checkpoint_manager import CheckpointManager, PipelineState, StageMetadata
from .dense_pruner import D2DPruningConfig, DenseImportanceCollector, DenseImportanceScores, DensePruner
from .distillation_trainer import DistillationConfig, DistillationResult, DistillationTrainer
from .evaluation import (
    MINITRON_FEWSHOT_DEFAULTS,
    EvalResult,
    EvalSuiteResult,
    EvaluationSuite,
    compare_stages,
)
from .expert_importance import ExpertImportanceCollector, ExpertStats, LayerExpertStats
from .gram_logdet import (
    GramCollector,
    build_importance_weighted_gram,
    compute_gram_logdet_scores,
    compute_reap_scores,
    gram_logdet_greedy,
)
from .expert_merger import ExpertMerger, MergeStrategy, MergingConfig
from .model_adapters import (
    MoEModelAdapter,
    Qwen3Adapter,
    DeepSeekV2Adapter,
    GPTOSSAdapter,
    get_adapter,
    get_adapter_from_config,
)

__all__ = [
    # Expert importance
    "ExpertImportanceCollector",
    "ExpertStats",
    "LayerExpertStats",
    # Expert merger
    "ExpertMerger",
    "MergeStrategy",
    "MergingConfig",
    # Distillation
    "DistillationTrainer",
    "DistillationConfig",
    "DistillationResult",
    # Checkpoint management
    "CheckpointManager",
    "PipelineState",
    "StageMetadata",
    # Evaluation
    "EvaluationSuite",
    "EvalResult",
    "EvalSuiteResult",
    "compare_stages",
    "MINITRON_FEWSHOT_DEFAULTS",
    # Dense pruner (D2D baseline)
    "DensePruner",
    "D2DPruningConfig",
    "DenseImportanceCollector",
    "DenseImportanceScores",
    # Gram log-det selection
    "GramCollector",
    "build_importance_weighted_gram",
    "compute_gram_logdet_scores",
    "gram_logdet_greedy",
    "compute_reap_scores",
    # Model adapters (cross-model support)
    "MoEModelAdapter",
    "Qwen3Adapter",
    "DeepSeekV2Adapter",
    "GPTOSSAdapter",
    "get_adapter",
    "get_adapter_from_config",
]
