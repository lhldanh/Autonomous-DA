"""Text-to-SQL context: schema linking, few-shot selection, semantic layer and Spark prompts."""

from dataworker.text2sql.fewshot import FewShotExample, FewShotStore
from dataworker.text2sql.linking import (
    CatalogDescriptions,
    LinkerConfig,
    SchemaIndex,
    SchemaLinker,
    SchemaSlice,
    merge_slices,
)
from dataworker.text2sql.prompts import (
    PROMPT_VERSION,
    SYSTEM_PROMPT,
    ErrorContext,
    build_messages,
    build_system_prompt,
    build_user_prompt,
    parse_response,
)
from dataworker.text2sql.semantic import (
    Ambiguity,
    MetricDef,
    SemanticLayer,
    ambiguity,
    resolve_metrics,
)

__all__ = [
    "PROMPT_VERSION",
    "SYSTEM_PROMPT",
    "Ambiguity",
    "CatalogDescriptions",
    "ErrorContext",
    "FewShotExample",
    "FewShotStore",
    "LinkerConfig",
    "MetricDef",
    "SchemaIndex",
    "SchemaLinker",
    "SchemaSlice",
    "SemanticLayer",
    "ambiguity",
    "build_messages",
    "build_system_prompt",
    "build_user_prompt",
    "merge_slices",
    "parse_response",
    "resolve_metrics",
]
