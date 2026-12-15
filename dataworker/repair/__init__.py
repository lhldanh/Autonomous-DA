"""SQL repair loop: classify failures, re-prompt the model, escalate to replan."""

from dataworker.repair.adapter import to_node_errors
from dataworker.repair.classify import (
    Classification,
    Classifier,
    ClassifierConfig,
    FailureClass,
    FailureClassifier,
    TaskContext,
    ValueProbe,
    classify,
    classify_error,
)
from dataworker.repair.loop import (
    Attempt,
    AttemptOutcome,
    RepairBudget,
    RepairLoop,
    RepairOutcome,
    SqlExecutor,
    extract_sql,
    normalize_sql,
)
from dataworker.repair.prompts import (
    DefaultRepairPromptBuilder,
    RepairPromptBuilder,
    RepairPromptInput,
)

__all__ = [
    "Attempt",
    "AttemptOutcome",
    "Classification",
    "Classifier",
    "ClassifierConfig",
    "DefaultRepairPromptBuilder",
    "FailureClass",
    "FailureClassifier",
    "RepairBudget",
    "RepairLoop",
    "RepairOutcome",
    "RepairPromptBuilder",
    "RepairPromptInput",
    "SqlExecutor",
    "TaskContext",
    "ValueProbe",
    "classify",
    "classify_error",
    "extract_sql",
    "normalize_sql",
    "to_node_errors",
]
