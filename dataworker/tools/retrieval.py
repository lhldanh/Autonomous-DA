"""Tool retrieval (ADA-274): show the model the few tools that fit the task, not all of them.

`ToolRetriever` ranks tool specs against a query with BM25 over each spec's name, description,
usage examples, toolbox and argument names. It is deterministic and offline (no embeddings, no
network). `narrow_tools` applies it on top of the gateway's allowlist: the result is always a
subset of the tools the caller passes in (which come from `PolicyGateway.visible_tools`), so
retrieval can only hide tools, never grant one. The gateway still checks every call.
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from collections.abc import Collection, Sequence
from dataclasses import dataclass
from typing import Any

from dataworker.tools.registry import ToolRegistry
from dataworker.tools.spec import ToolSpec

_WORD = re.compile(r"[a-z0-9]+")
_STOP = frozenset(
    [
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "for",
        "from",
        "how",
        "in",
        "is",
        "it",
        "of",
        "on",
        "or",
        "that",
        "the",
        "this",
        "to",
        "us",
        "was",
        "what",
        "when",
        "which",
        "with",
        "you",
        "your",
        "i",
        "me",
        "my",
        "we",
        "our",
        "can",
        "do",
        "does",
        "not",
        "no",
        "all",
        "any",
        "each",
        "use",
        "used",
        "using",
    ]
)
_NAME_WEIGHT = 3  # name tokens count this many times in a tool's document
_K1 = 1.5
_B = 0.75
# Tools an investigator cannot work without. They are always offered (when the gateway allows
# them) and never count against K: retrieval only ranks the optional tools (statistics, charts,
# joins, rollups, ...). Dropping `execute_sql` or `describe_schema` left real runs with no way
# to query data.
DEFAULT_CORE: frozenset[str] = frozenset(
    {
        "execute_sql",
        "describe_schema",
        "record_finding",
        "cite_evidence",
        "note",
        "preview_artifact",
    }
)
# Kept even if a caller passes a smaller `core`: without these no finding can be produced.
ALWAYS_CORE: frozenset[str] = frozenset({"execute_sql", "describe_schema", "record_finding"})


def tokenize(text: str) -> list[str]:
    """Lowercase word tokens (snake_case and camelCase split), minus stop words, with a crude
    plural/inflection stem so "tables" matches "table" and "joins" matches "join"."""
    spaced = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", text).replace("_", " ")
    out: list[str] = []
    for w in _WORD.findall(spaced.lower()):
        if w in _STOP:
            continue
        out.append(_stem(w))
    return out


def _stem(w: str) -> str:
    if len(w) > 4 and w.endswith("ies"):
        return w[:-3] + "y"
    if len(w) > 4 and w.endswith("es") and w[-3] in "sxz":
        return w[:-2]
    if len(w) > 3 and w.endswith("s") and not w.endswith("ss"):
        return w[:-1]
    return w


def _document(spec: ToolSpec) -> list[str]:
    props = spec.args_model.model_json_schema().get("properties", {})
    toks = tokenize(spec.name) * _NAME_WEIGHT
    toks += tokenize(spec.description)
    for ex in spec.examples:
        toks += tokenize(ex)
    toks += tokenize(spec.toolbox)
    for arg in props:
        toks += tokenize(arg)
    return toks


@dataclass(frozen=True, slots=True)
class ScoredTool:
    name: str
    score: float


class ToolRetriever:
    """BM25 index over a fixed list of specs. Build once per registry; `search` is cheap."""

    def __init__(self, specs: Sequence[ToolSpec]) -> None:
        self._names = [s.name for s in specs]
        self._docs = [Counter(_document(s)) for s in specs]
        self._len = [sum(d.values()) for d in self._docs]
        self._avg = (sum(self._len) / len(self._len)) if self._len else 0.0
        df: Counter[str] = Counter()
        for d in self._docs:
            df.update(d.keys())
        n = len(self._docs)
        self._idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    @classmethod
    def from_registry(cls, registry: ToolRegistry) -> ToolRetriever:
        return cls(registry.list())

    def __len__(self) -> int:
        return len(self._names)

    def search(
        self, query: str, k: int, *, only: Collection[str] | None = None
    ) -> list[ScoredTool]:
        """Up to `k` tools with a positive score, best first (ties by name, so the order is
        stable). `only` restricts the candidates; others are never returned."""
        q = tokenize(query)
        if k <= 0 or not q:
            return []
        scored: list[ScoredTool] = []
        for name, doc, length in zip(self._names, self._docs, self._len, strict=True):
            if only is not None and name not in only:
                continue
            norm = 1 - _B + _B * (length / self._avg) if self._avg else 1.0
            score = 0.0
            for t in set(q):
                tf = doc.get(t, 0)
                if tf:
                    score += self._idf[t] * tf * (_K1 + 1) / (tf + _K1 * norm)
            if score > 0:
                scored.append(ScoredTool(name, round(score, 6)))
        scored.sort(key=lambda s: (-s.score, s.name))
        return scored[:k]


def tool_spec_tokens(spec: ToolSpec) -> int:
    """Rough prompt cost of one tool definition (JSON schema as sent to the provider, chars/4,
    the same estimate as `investigator.compaction.estimate_tokens`)."""
    schema = ToolRegistry.function_schema(spec)
    return len(json.dumps(schema, separators=(",", ":"))) // 4


def spec_prompt_tokens(specs: Sequence[ToolSpec]) -> int:
    return sum(tool_spec_tokens(s) for s in specs)


@dataclass(frozen=True, slots=True)
class ToolNarrowing:
    """The outcome of `narrow_tools`; `event_payload` is what gets logged."""

    selected: tuple[ToolSpec, ...]
    allowed: tuple[str, ...]
    retrieved: tuple[str, ...]
    core: tuple[str, ...]
    k: int
    tokens_before: int
    tokens_after: int

    @property
    def names(self) -> list[str]:
        return [s.name for s in self.selected]

    @property
    def tokens_saved(self) -> int:
        return self.tokens_before - self.tokens_after

    def event_payload(self) -> dict[str, Any]:
        return {
            "kind": "tool_narrowing",
            "k": self.k,
            "allowed": len(self.allowed),
            "selected": self.names,
            "retrieved": list(self.retrieved),
            "core": list(self.core),
            "dropped": [n for n in self.allowed if n not in self.names],
            "spec_tokens_before": self.tokens_before,
            "spec_tokens_after": self.tokens_after,
        }


def narrow_tools(
    allowed: Sequence[ToolSpec],
    query: str,
    k: int,
    *,
    core: Collection[str] = DEFAULT_CORE,
    retriever: ToolRetriever | None = None,
) -> ToolNarrowing:
    """The allowed members of `core` (plus `ALWAYS_CORE`), plus the top-`k` OPTIONAL tools
    (allowed, not in core) for `query`; `k` never counts core tools.

    `allowed` is the already policy-filtered list; nothing outside it can appear in the result.
    With no query tokens (or no match) only the core set remains, which keeps the model
    functional and the choice deterministic. Order of `selected` follows `allowed`.
    """
    ranker = retriever or ToolRetriever(allowed)
    names = {s.name for s in allowed}
    core_all = set(core) | ALWAYS_CORE
    hits = ranker.search(query, k, only=names - core_all)
    retrieved = tuple(h.name for h in hits)
    core_in = tuple(s.name for s in allowed if s.name in core_all)
    keep = set(retrieved) | set(core_in)
    selected = tuple(s for s in allowed if s.name in keep)
    return ToolNarrowing(
        selected=selected,
        allowed=tuple(s.name for s in allowed),
        retrieved=retrieved,
        core=core_in,
        k=k,
        tokens_before=spec_prompt_tokens(allowed),
        tokens_after=spec_prompt_tokens(selected),
    )
