"""Tokenizer-agnostic token estimation.

The builder only needs a monotone ``count(text) -> int`` that never under-estimates, so any
tokenizer can be plugged in behind ``TokenCounter``. The default ``CharTokenCounter`` is a
conservative chars/3.5 estimate (ASCII) and one token per non-ASCII character; it needs no
dependency. ``tiktoken`` is not a direct dependency of this project, so it is not used here;
wrap it in a class with a ``count`` method if exact counts are needed.
"""

from __future__ import annotations

import math
from typing import Protocol, runtime_checkable


@runtime_checkable
class TokenCounter(Protocol):
    def count(self, text: str) -> int:
        """Number of tokens ``text`` is estimated to use (0 for the empty string)."""
        ...


class CharTokenCounter:
    """``ceil(ascii_chars / chars_per_token + non_ascii_chars)``.

    Non-ASCII characters (CJK, accents, emoji) are charged one token each, which over-estimates
    most tokenizers on purpose: an over-estimate wastes a little budget, an under-estimate
    breaks the provider's context limit.
    """

    def __init__(self, chars_per_token: float = 3.5) -> None:
        if chars_per_token <= 0:
            raise ValueError("chars_per_token must be positive")
        self.chars_per_token = chars_per_token

    def count(self, text: str) -> int:
        if not text:
            return 0
        non_ascii = sum(1 for ch in text if ord(ch) > 127)
        ascii_chars = len(text) - non_ascii
        return math.ceil(ascii_chars / self.chars_per_token + non_ascii)


DEFAULT_COUNTER: TokenCounter = CharTokenCounter()
