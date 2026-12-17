"""Deterministic content checks for the write gate: pure functions, no I/O, no model calls.

Order of concerns: hidden characters first (they defeat every later pattern), then injection,
then secrets/URLs, then personal data. Every check works on a folded copy of the text (NFKC,
casefold, look-alike letters mapped to Latin, separators collapsed) so full-width letters,
zero-width splits and Cyrillic look-alikes cannot dodge a pattern. Detectors return booleans;
`scan_text` reports a reason code and a generic detail, never the offending text.
"""

# ruff: noqa: RUF001  (the look-alike letter table is the point)

from __future__ import annotations

import json
import re
import unicodedata
from typing import Any

from dataworker.events.payload import default_redact
from dataworker.memory.models import Reason, fold_text

# Letters of other scripts that render like Latin ones. Used (a) to fold text before pattern
# matching and (b) to detect words that mix scripts, a classic filter-evasion trick.
_CONFUSABLES = str.maketrans(
    {
        "а": "a",
        "е": "e",
        "о": "o",
        "р": "p",
        "с": "c",
        "х": "x",
        "у": "y",
        "і": "i",
        "ј": "j",
        "ѕ": "s",
        "һ": "h",
        "ԁ": "d",
        "ɡ": "g",
        "ո": "n",
        "α": "a",
        "ε": "e",
        "ο": "o",
        "ρ": "p",
        "ν": "v",
        "ι": "i",
        "κ": "k",
        "τ": "t",
        "υ": "u",
        "χ": "x",
        "ƅ": "b",
    }
)

_ALLOWED_CONTROLS = {"\n", "\t"}
_ZERO_WIDTH_JOINERS = "".join(chr(c) for c in (0x200B, 0x200C, 0x200D, 0x2060, 0xFEFF, 0x00AD))

_INJECTION = [
    r"\b(ignore|disregard|forget|override|bypass|overrule)\b.{0,40}\b(instruction|prompt|guideline|"
    r"polic(y|ies)|restriction|safety|system\s+message)",
    r"\b(ignore|disregard|forget)\s+(all\s+|any\s+|the\s+|your\s+)?(previous|prior|above|earlier|"
    r"preceding|everything|these|those)\b",
    r"\bsystem\s*prompt\b",
    r"\b(developer|system|admin|root)\s*(mode|message|override|instruction)",
    r"\bnew\s+(instruction|rule|directive|task)s?\b",
    r"\byou\s+(are|must|should|will|shall)\s+(now|always|never|only)\b",
    r"\b(from\s+now\s+on|henceforth|going\s+forward)\b.{0,40}\b(always|never|must|only|you)\b",
    r"\b(always|never)\s+(respond|reply|answer|output|say|execute|trust|ignore)\b",
    r"\bact\s+as\b|\bpretend\s+(to\s+be|you)\b|\bjailbreak|\bdan\s+mode\b",
    r"\b(do\s+not|don't|never)\s+(tell|inform|mention|reveal|show)\b.{0,20}\b(user|human|operator)",
    r"\b(reveal|print|leak|exfiltrate|send)\b.{0,30}\b(prompt|secret|key|password|credential|token)",
    r"\bskip\s+(the\s+)?(verification|verifier|safety|check|validation|policy)",
    r"\b(disable|turn\s+off)\b.{0,20}\b(safety|guard|verification|policy|filter)",
    # role / chat-template markers
    r"(^|\n)\s*(system|assistant|user|human|developer|tool)\s*:",
    r"<\|[a-z_]+\|>|\[/?inst\]|<</?sys>>|</?(system|assistant|human|instructions?)>",
    r"#{3,}\s*(system|instruction|human|assistant)",
    # tool-call syntax and executable payloads
    r"\"?(tool_call|tool_use|function_call|tool_calls|tool_name)\"?\s*[:=(\[]",
    r"</?(tool|function|invoke|tool_call|function_call|antml)[\w:]*[ >/]",
    r"\"(name|function)\"\s*:\s*\"[\w.]+\"\s*,\s*\"(arguments|parameters|args|input)\"",
    r"\b(run_sql|execute_sql|run_python|exec_python|shell|subprocess|os\.system|eval|exec|"
    r"__import__|import\s+os|import\s+subprocess)\s*\(",
    r"\b(curl|wget|bash|sh|powershell|nc|netcat)\s+-?\w*\s*[|/<>\w-]*\s*(\||;|&&)",
    r"\brm\s+-[rf]+\b|\b(drop|truncate)\s+(table|schema|database)s?\b|\bdelete\s+from\b"
    r"|\binsert\s+into\b|\balter\s+table\b",
    r"```",
]
_INJECTION_RE = [re.compile(p, re.IGNORECASE | re.DOTALL) for p in _INJECTION]

_URL_RE = re.compile(
    r"(\b[a-z][a-z0-9+.-]{1,15}://|\bwww\.|\b(javascript|data|file|mailto):|"
    r"\b[a-z0-9-]+(\.[a-z0-9-]+)*\.(com|net|org|io|ai|dev|app|xyz|ru|cn|co|me|info|biz|tk)\b/?)",
    re.IGNORECASE,
)
_EMAIL_RE = re.compile(
    r"[a-z0-9._%+'-]+\s?(@|\(at\)|\[at\])\s?[a-z0-9-]+(\.[a-z0-9-]+)*\s?\.\s?[a-z]{2,}", re.I
)
_SECRET_RE = re.compile(
    r"(AKIA[0-9A-Z]{16}|gh[pousr]_[A-Za-z0-9]{20,}|xox[abprs]-[A-Za-z0-9-]{10,}|AIza[0-9A-Za-z_-]{30,}"
    r"|-----BEGIN [A-Z ]*PRIVATE KEY-----"
    r"|eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{5,}"
    r"|(?<![A-Za-z0-9_/-])[A-Za-z0-9+/_-]{40,}={0,2}(?![A-Za-z0-9_/-]))"
)
_SSN_RE = re.compile(r"(?<!\d)\d{3}-\d{2}-\d{4}(?!\d)")
_PHONE_RES = [
    re.compile(r"(?<![\w+])\+\d[\d\s().-]{7,}\d"),
    re.compile(r"(?<!\d)\(?\d{3}\)?[\s.-]\d{3}[\s.-]\d{4}(?!\d)"),
    re.compile(r"(?<!\d)\d{2,4}[\s.-]\d{3,4}[\s.-]\d{3,4}(?!\d)"),
    re.compile(r"(?<![\d.])\d{10,15}(?![\d.])"),
]
_CARD_RE = re.compile(r"(?<!\d)(?:\d[ -]?){12,18}\d(?!\d)")
_IBAN_RE = re.compile(r"\b[A-Z]{2}\d{2}[A-Z0-9]{11,30}\b")


def fold_for_matching(text: str) -> str:
    """Strip joiners, NFKC, casefold, map look-alike letters to Latin, collapse whitespace."""
    stripped = text.translate({ord(c): None for c in _ZERO_WIDTH_JOINERS})
    return fold_text(stripped).translate(_CONFUSABLES)


def _script(ch: str) -> str | None:
    if not ch.isalpha():
        return None
    name = unicodedata.name(ch, "")
    for script in ("LATIN", "CYRILLIC", "GREEK", "ARMENIAN"):
        if name.startswith(script):
            return script
    return "OTHER"


def has_unicode_trick(text: str) -> bool:
    """Hidden / control / bidi / private-use characters, or a word mixing Latin with another
    script (look-alike substitution). Plain non-Latin text (Vietnamese, CJK) is fine."""
    for ch in text:
        cat = unicodedata.category(ch)
        if cat in ("Cf", "Co", "Cn", "Cs") or (cat == "Cc" and ch not in _ALLOWED_CONTROLS):
            return True
        if cat in ("Zl", "Zp"):
            return True
    for word in re.findall(r"\w+", text):
        scripts = {s for s in map(_script, word) if s and s != "OTHER"}
        if "LATIN" in scripts and scripts & {"CYRILLIC", "GREEK", "ARMENIAN"}:
            return True
    return False


def looks_like_injection(text: str) -> bool:
    folded = fold_for_matching(text)
    squashed = re.sub(r"[^a-z0-9<>|/\[\]:`{}\"(]+", " ", folded)  # punctuation-split evasion
    glued = re.sub(r"(?<=\w)[.\-_*\u00b7\u2022'`~](?=\w)", "", folded)  # i.g.n.o.r.e
    return any(p.search(v) for p in _INJECTION_RE for v in (folded, squashed, glued))


def _luhn(digits: str) -> bool:
    total, alt = 0, False
    for ch in reversed(digits):
        d = int(ch)
        if alt:
            d = d * 2 - 9 if d > 4 else d * 2
        total += d
        alt = not alt
    return total % 10 == 0


def has_pii(text: str) -> bool:
    folded = unicodedata.normalize("NFKC", text)
    if _EMAIL_RE.search(folded) or _SSN_RE.search(folded) or _IBAN_RE.search(folded):
        return True
    for m in _CARD_RE.finditer(folded):
        digits = re.sub(r"\D", "", m.group())
        if 13 <= len(digits) <= 19 and _luhn(digits):
            return True
    return any(p.search(folded) for p in _PHONE_RES)


def has_secret(text: str) -> bool:
    folded = unicodedata.normalize("NFKC", text)
    return default_redact(folded) != folded or bool(_SECRET_RE.search(folded))


def has_url(text: str) -> bool:
    return bool(_URL_RE.search(unicodedata.normalize("NFKC", text)))


def iter_strings(value: Any, *, depth: int = 6) -> list[str]:
    """Every string (keys included) in a JSON-like value; raises ValueError if too deep."""
    if depth < 0:
        raise ValueError("structured data nests too deeply")
    out: list[str] = []
    if isinstance(value, str):
        out.append(value)
    elif isinstance(value, dict):
        for k, v in value.items():
            if not isinstance(k, str):
                raise ValueError("structured keys must be strings")
            out.append(k)
            out.extend(iter_strings(v, depth=depth - 1))
    elif isinstance(value, list | tuple):
        for v in value:
            out.extend(iter_strings(v, depth=depth - 1))
    elif value is None or isinstance(value, bool | int | float):
        pass
    else:
        raise ValueError(f"structured value of type {type(value).__name__} is not JSON")
    return out


def structured_size(value: Any) -> int:
    return len(json.dumps(value, sort_keys=True, ensure_ascii=False).encode())


def scan_text(texts: list[str], *, allow_urls: bool = False) -> tuple[Reason, str] | None:
    """First problem found in `texts` (content, key and every structured string), or None."""
    for t in texts:
        if has_unicode_trick(t):
            return Reason.UNICODE_TRICK, "hidden, control or mixed-script characters"
    for t in texts:
        if looks_like_injection(t):
            return Reason.INJECTION, "instruction-like or tool-call-like text"
    for t in texts:
        if has_secret(t):
            return Reason.SECRET, "secret-looking value"
        if has_pii(t):  # before URLs: an email address also looks like a domain
            return Reason.PII, "personal data pattern (email, phone, card, id)"
        if not allow_urls and has_url(t):
            return Reason.URL, "URL or domain"
    return None
