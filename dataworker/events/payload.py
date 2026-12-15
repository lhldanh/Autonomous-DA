"""Payload hygiene: JSON-safe, redacted, size-capped."""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from typing import Any

MAX_PAYLOAD_BYTES = 16_384
REDACTED = "[REDACTED]"

Redactor = Callable[[Any], Any]

_SECRET_KEY = re.compile(
    r"(api[_-]?key|passw(or)?d|passwd|secret|authorization|bearer|credential|private[_-]?key"
    r"|(access|auth|refresh|session)[_-]?token|^token$)",
    re.IGNORECASE,
)
_SECRET_VALUE = re.compile(
    r"(sk-[A-Za-z0-9_-]{16,}|Bearer\s+[A-Za-z0-9._~+/=-]{16,}"
    # provider tokens that carry their own prefix, JWTs and PEM private keys
    r"|AKIA[0-9A-Z]{16}|gh[pousr]_[A-Za-z0-9]{20,}|xox[abprs]-[A-Za-z0-9-]{10,}"
    r"|AIza[0-9A-Za-z_-]{30,}|eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{5,}"
    r"|-----BEGIN [A-Z ]*PRIVATE KEY-----)"
)
# Credentials written as text rather than as a dict key: JDBC / libpq connection strings
# (``...?user=a&password=x``, ``host=h password=x``), Python reprs (``password='x'``), and
# ``Authorization: Basic ...`` header lines. The key is kept, the value masked.
# Every repetition is bounded: an unbounded prefix/suffix class here is quadratic on long inputs.
_KV_SECRET = re.compile(
    r"(?i)((?:password|passwd|pwd|secret|api[_-]?key|access[_-]?key|private[_-]?key"
    r"|(?:access|auth|refresh|session)[_-]?token)[A-Za-z0-9_-]{0,30}[\"']?[ \t]{0,8}[=:][ \t]{0,8})"
    r"(?!\[REDACTED\])(?:\"[^\"]*\"|'[^']*'|[^\s&;,)}\"']+)"
)
_AUTH_HEADER = re.compile(r"(?i)(\bauthorization\s*[:=]\s*(?:basic|bearer|token|digest)\s+)\S+")
# The password may itself contain '@' (unencoded): mask up to the LAST '@' before the path.
_URL_PASSWORD = re.compile(r"(://[^:/@\s]+:)[^\s/]+(@)")


def default_redact(value: Any) -> Any:
    """Recursively mask secret-looking keys and values. Returns a new structure."""
    if isinstance(value, dict):
        return {
            k: REDACTED if isinstance(k, str) and _SECRET_KEY.search(k) else default_redact(v)
            for k, v in value.items()
        }
    if isinstance(value, list | tuple):
        return [default_redact(v) for v in value]
    if isinstance(value, str):
        text = _SECRET_VALUE.sub(REDACTED, value)
        text = _AUTH_HEADER.sub(rf"\1{REDACTED}", _KV_SECRET.sub(rf"\1{REDACTED}", text))
        return _URL_PASSWORD.sub(rf"\1{REDACTED}\2", text)
    return value


def prepare_payload(
    payload: Any, redactor: Redactor = default_redact, max_bytes: int = MAX_PAYLOAD_BYTES
) -> tuple[dict[str, Any], bool]:
    """Redact, coerce to JSON, cap the size. Returns (payload, truncated)."""
    data = json.loads(json.dumps(redactor(payload if payload is not None else {}), default=str))
    if not isinstance(data, dict):
        data = {"value": data}
    raw = json.dumps(data, sort_keys=True)
    size = len(raw.encode())
    if size <= max_bytes:
        return data, False
    preview = raw.encode()[: max(max_bytes // 2, 0)].decode(errors="ignore")
    return {"_truncated": True, "original_bytes": size, "preview": preview}, True
