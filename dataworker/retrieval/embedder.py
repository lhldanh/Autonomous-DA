"""Embedders: text -> vector. OpenAI in production, a deterministic hashing fake in tests.

An embedder is stateless and batch-first: `embed` takes many texts and returns one vector per
text, in order. The OpenAI implementation never logs or echoes the API key.
"""

from __future__ import annotations

import hashlib
import math
import re
from collections.abc import Mapping, Sequence
from typing import Any, Protocol

from dataworker.config import Settings

DEFAULT_MODEL = "text-embedding-3-small"
DEFAULT_DIM = 1536  # text-embedding-3-small; the pgvector column is vector(1536)


def _tokens(text: str) -> list[str]:
    """Lower-case words with a plural -s stripped (no dependency on the text2sql package)."""
    out = []
    for w in re.findall(r"[a-z0-9]+", re.sub(r"(?<=[a-z0-9])(?=[A-Z])", " ", text).lower()):
        out.append(w[:-1] if len(w) > 3 and w.endswith("s") and not w.endswith("ss") else w)
    return out


class EmbeddingError(RuntimeError):
    pass


class Embedder(Protocol):
    model: str
    dim: int

    def embed(self, texts: Sequence[str]) -> list[list[float]]: ...


class FakeEmbedder:
    """Deterministic, offline: a signed hashed bag of stemmed tokens, L2-normalised.

    Texts sharing tokens get a high cosine similarity, texts sharing none get ~0. `aliases`
    maps a token to a canonical one before hashing (`{"revenue": "payment"}`), which lets a test
    model a semantic match that keyword search cannot see."""

    def __init__(
        self,
        dim: int = 64,
        *,
        aliases: Mapping[str, str] | None = None,
        model: str = "fake-embedding",
    ) -> None:
        if dim < 1:
            raise ValueError("dim must be positive")
        self.dim = dim
        self.model = model
        self._aliases = {_tokens(k)[0]: _tokens(v)[0] for k, v in (aliases or {}).items()}
        self.calls: list[int] = []  # batch sizes, for tests

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        self.calls.append(len(texts))
        return [self._one(t) for t in texts]

    def _one(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        for tok in _tokens(text):
            tok = self._aliases.get(tok, tok)
            h = hashlib.sha256(tok.encode()).digest()
            vec[int.from_bytes(h[:4], "big") % self.dim] += 1.0 if h[4] & 1 else -1.0
        norm = math.sqrt(sum(x * x for x in vec))
        return [x / norm for x in vec] if norm else vec


class OpenAIEmbedder:
    """OpenAI (or an OpenAI-compatible endpoint) embeddings, batched.

    `client` is injectable for tests; otherwise the `openai` package (it ships with the `llm`
    extra) is imported lazily."""

    def __init__(
        self,
        *,
        model: str = DEFAULT_MODEL,
        api_key: str | None = None,
        base_url: str | None = None,
        dim: int = DEFAULT_DIM,
        batch_size: int = 96,
        timeout_s: float = 30.0,
        client: Any | None = None,
    ) -> None:
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        self.model = model
        self.dim = dim
        self._batch = batch_size
        if client is None:
            if not api_key:
                raise EmbeddingError("OpenAI embeddings need EMBEDDING_API_KEY or LLM_API_KEY")
            try:
                from openai import OpenAI  # pyright: ignore[reportMissingImports]
            except ImportError as err:
                raise EmbeddingError(
                    "the openai package is not installed (uv sync --extra llm)"
                ) from err
            client = OpenAI(
                api_key=api_key, base_url=base_url or None, timeout=timeout_s, max_retries=3
            )
        self._client: Any = client

    def __repr__(self) -> str:  # the key lives only inside the client
        return f"OpenAIEmbedder(model={self.model!r}, dim={self.dim})"

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        out: list[list[float]] = []
        for i in range(0, len(texts), self._batch):
            chunk = [t if t.strip() else " " for t in texts[i : i + self._batch]]
            kwargs: dict[str, Any] = {"model": self.model, "input": chunk}
            if self.model.startswith("text-embedding-3"):
                kwargs["dimensions"] = self.dim
            resp = self._client.embeddings.create(**kwargs)
            rows = sorted(resp.data, key=lambda d: d.index)
            if len(rows) != len(chunk):
                raise EmbeddingError(f"expected {len(chunk)} embeddings, got {len(rows)}")
            out.extend([list(map(float, r.embedding)) for r in rows])
        return out


def embedder_from_settings(settings: Settings) -> Embedder:
    key = settings.embedding_api_key or settings.llm_api_key
    return OpenAIEmbedder(
        model=settings.embedding_model,
        api_key=key.get_secret_value() if key else None,
        base_url=settings.embedding_base_url or settings.llm_base_url,
        dim=settings.embedding_dim,
        batch_size=settings.embedding_batch_size,
    )


__all__ = [
    "DEFAULT_DIM",
    "DEFAULT_MODEL",
    "Embedder",
    "EmbeddingError",
    "FakeEmbedder",
    "OpenAIEmbedder",
    "embedder_from_settings",
]
