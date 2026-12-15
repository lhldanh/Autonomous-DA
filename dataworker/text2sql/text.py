"""Tokenisation and a small in-house BM25, shared by schema linking and few-shot selection.

No embeddings and no network: plain lexical retrieval keeps the Text-to-SQL context step
deterministic, fast and testable. An embedding retriever can be plugged in behind the
``Retriever`` protocol where needed.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Protocol

_CAMEL = re.compile(r"(?<=[a-z0-9])(?=[A-Z])")
_SPLIT = re.compile(r"[^A-Za-z0-9]+")

_STOP_TEXT = """
a an and are as at be by can for from has have how in is it its of on or per than that the
their them then there these this to was were what when where which who whom why with me my our
many much give show list return each every all any also do does did across over between
"""
STOPWORDS = frozenset(_STOP_TEXT.split())

# Spelling variants folded before stemming.
_NORMALISE = {"cancelled": "canceled", "cancelling": "canceling", "lenght": "length"}


def stem(token: str) -> str:
    """Very light suffix stripping (plurals, -ed/-ing); enough to match order/orders."""
    token = _NORMALISE.get(token, token)
    if len(token) > 4 and token.endswith("ies"):
        return token[:-3] + "y"
    if len(token) > 5 and token.endswith("ing"):
        return token[:-3]
    if len(token) > 4 and token.endswith("ed"):
        return token[:-2]
    if len(token) > 3 and token.endswith("es") and token[-3] in "sxz":
        return token[:-2]
    if len(token) > 3 and token.endswith("s") and not token.endswith(("ss", "us", "is")):
        return token[:-1]
    return token


def split_identifier(name: str) -> list[str]:
    """``order_purchaseTimestamp`` -> ``["order", "purchase", "timestamp"]`` (lower-cased)."""
    return [p.lower() for p in _SPLIT.split(_CAMEL.sub("_", name)) if p]


def tokenize(text: str, *, keep_stopwords: bool = False) -> list[str]:
    """Lower-case, split identifiers and punctuation, drop stopwords, stem."""
    out: list[str] = []
    for raw in split_identifier(text):
        if not keep_stopwords and raw in STOPWORDS:
            continue
        out.append(stem(raw))
    return out


class Retriever(Protocol):
    """Anything that scores documents for a query; BM25 is the default, offline implementation."""

    def score(self, query: Mapping[str, float]) -> list[float]: ...


@dataclass(frozen=True)
class Scored:
    index: int
    score: float
    matched: tuple[str, ...]


class BM25:
    """Okapi BM25 over pre-tokenised documents with weighted query terms."""

    def __init__(self, docs: Sequence[Sequence[str]], *, k1: float = 1.5, b: float = 0.75) -> None:
        self._k1 = k1
        self._b = b
        self._tf = [Counter(d) for d in docs]
        self._len = [len(d) for d in docs]
        self._avg = (sum(self._len) / len(docs)) if docs else 0.0
        df: Counter[str] = Counter()
        for tf in self._tf:
            df.update(tf.keys())
        n = len(docs)
        self._idf = {t: math.log(1.0 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def __len__(self) -> int:
        return len(self._tf)

    def score(self, query: Mapping[str, float]) -> list[float]:
        return [s.score for s in self.search(query)]

    def search(self, query: Mapping[str, float]) -> list[Scored]:
        """Score every document (in index order), also reporting which query terms matched."""
        out: list[Scored] = []
        for i, tf in enumerate(self._tf):
            total = 0.0
            matched: list[str] = []
            norm = 1.0 - self._b + self._b * (self._len[i] / self._avg if self._avg else 0.0)
            for term, weight in query.items():
                f = tf.get(term, 0)
                if not f:
                    continue
                idf = self._idf.get(term, 0.0)
                total += weight * idf * (f * (self._k1 + 1.0)) / (f + self._k1 * norm)
                matched.append(term)
            out.append(Scored(i, total, tuple(matched)))
        return out
