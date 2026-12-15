"""PII-aware masking hook shared by tools that hand cell values to the model.

Masking is by column name (an email, phone or national-id column is never shown) and by value
pattern inside free text (e-mail addresses, CPF numbers, card-like digit groups). It is a
best-effort second line of defence: the data role and the connector remain the real access
boundary (see ``docs/sql-safety.md``). The hook is a plain object so a deployment can swap in
its own rules.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from typing import Any

PLACEHOLDER = "[masked]"

_SENSITIVE_COLUMN = re.compile(
    r"(^|_)("
    r"e_?mail|phone|mobile|cell(phone)?|cpf|cnpj|ssn|passport|password|passwd|secret|token|"
    r"api_?key|credit_?card|card_?number|iban|address|street|birth(date|day)?|dob|"
    r"(first|last|full|middle|customer|user|person|contact)_?name"
    r")(_|$)",
    re.IGNORECASE,
)
_VALUE_PATTERNS = (
    re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"),  # e-mail
    re.compile(r"\b\d{3}\.\d{3}\.\d{3}-\d{2}\b"),  # CPF
    re.compile(r"\b\d{4}[ -]\d{4}[ -]\d{4}[ -]\d{1,7}\b"),  # card-like groups
)


class Masker:
    """Decides what to hide. ``extra_columns`` are exact (case-insensitive) column names."""

    def __init__(self, extra_columns: Iterable[str] = (), *, placeholder: str = PLACEHOLDER):
        self._extra = {c.lower() for c in extra_columns}
        self.placeholder = placeholder

    def column_is_sensitive(self, name: str) -> bool:
        return name.lower() in self._extra or bool(_SENSITIVE_COLUMN.search(name))

    def mask_text(self, text: str) -> str:
        for pat in _VALUE_PATTERNS:
            text = pat.sub(self.placeholder, text)
        return text

    def mask_value(self, column: str, value: Any) -> Any:
        if value is None:
            return None
        if self.column_is_sensitive(column):
            return self.placeholder
        return self.mask_text(value) if isinstance(value, str) else value

    def mask_rows(self, columns: Sequence[str], rows: Iterable[Sequence[Any]]) -> list[list[Any]]:
        return [[self.mask_value(c, v) for c, v in zip(columns, row, strict=False)] for row in rows]

    def masked_columns(self, columns: Iterable[str]) -> list[str]:
        return [c for c in columns if self.column_is_sensitive(c)]


DEFAULT_MASKER = Masker()
