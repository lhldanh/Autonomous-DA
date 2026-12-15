"""Result-file schema: versioning and loading of ``<name>.json`` summaries.

``schema_version`` 1 is any file without the key (``baseline_v0.json``). Version 2 adds, all
additively, ``statistics``, ``clarification``, ``judge`` and per-task ``outcomes`` / ``flaky``.
Nothing written under version 1 changes meaning, so v1 files load and compare unchanged.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

SCHEMA_VERSION = 2
LEGACY_SCHEMA_VERSION = 1
_REQUIRED = ("per_task", "execution_accuracy", "n_runs_total")


class ResultFileError(ValueError):
    pass


def load_summary(path: Path | str) -> dict[str, Any]:
    """Load a summary JSON and normalise it: ``schema_version`` is set (1 for legacy files)."""
    p = Path(path)
    try:
        data = json.loads(p.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        raise ResultFileError(f"cannot read result file {p}: {exc}") from exc
    if not isinstance(data, dict):
        raise ResultFileError(f"{p}: expected a JSON object")
    missing = [k for k in _REQUIRED if k not in data]
    if missing:
        raise ResultFileError(f"{p}: not an eval summary (missing {', '.join(missing)})")
    version = data.setdefault("schema_version", LEGACY_SCHEMA_VERSION)
    if not isinstance(version, int) or version < 1 or version > SCHEMA_VERSION:
        raise ResultFileError(
            f"{p}: schema_version {version!r} is not supported "
            f"(this code reads 1..{SCHEMA_VERSION})"
        )
    for t in data["per_task"]:
        t.setdefault("runs", 0)
        t.setdefault("passes", 0)
    return data
