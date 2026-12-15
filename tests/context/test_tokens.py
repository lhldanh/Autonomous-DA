from __future__ import annotations

import pytest

from dataworker.context import DEFAULT_COUNTER, CharTokenCounter, TokenCounter


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("", 0),
        ("a", 1),
        ("abc", 1),  # 3/3.5 -> ceil 1
        ("abcd", 2),  # 4/3.5 -> ceil 2
        ("a" * 7, 2),
        ("a" * 8, 3),
        ("日本語", 3),  # one token per non-ASCII char
        ("ab日", 2),  # ceil(2/3.5 + 1)
        ("🙂🙂", 2),
    ],
)
def test_char_counter_table(text: str, expected: int) -> None:
    assert CharTokenCounter().count(text) == expected


def test_conservative_vs_four_chars_per_token() -> None:
    text = "SELECT count(*) FROM orders WHERE status = 'delivered'"
    assert DEFAULT_COUNTER.count(text) >= len(text) / 4


def test_monotone_in_prefix() -> None:
    text = "héllo wörld " * 50
    counts = [DEFAULT_COUNTER.count(text[:i]) for i in range(len(text) + 1)]
    assert counts == sorted(counts)


def test_protocol_and_validation() -> None:
    assert isinstance(DEFAULT_COUNTER, TokenCounter)
    with pytest.raises(ValueError):
        CharTokenCounter(0)
