"""`FixtureStore`: the curated, validated set of recorded runs a replay-only server may show.

A directory holds `catalog.json` and one `<id>.json` per catalog entry, each a
`dataworker.run_fixture` version 1 file (see `dataworker/cli/fixture.py`). Everything is loaded
and checked once, at construction, so a bad file stops the server from starting instead of
failing in front of a visitor. A file that is not in the catalog is never read.

Checks per fixture: file size cap, schema and version, event count cap, `seq` strictly increasing
from 1, `t_ms` non-decreasing, secrets re-scanned (a payload the redactor would still change is
rejected, not silently cleaned: a curated file must already be clean), and the optional replay
extension `branches` (see `Script`).
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from dataworker.cli.fixture import (
    FIXTURE_SCHEMA,
    FIXTURE_VERSION,
    FixtureError,
    parse_fixture,
)
from dataworker.db.models import EventType
from dataworker.events import EventRecord, default_redact

CATALOG_FILE = "catalog.json"
CATALOG_VERSION = 1
FIXTURE_ID = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")
EPOCH = datetime(2000, 1, 1, tzinfo=UTC)  # `parse_fixture` maps t_ms to EPOCH + t_ms

MAX_FIXTURE_BYTES = 2 * 1024 * 1024
MAX_EVENTS = 5000
MAX_FIXTURES = 100
MAX_TEXT = 4000  # title / objective / description / note length


@dataclass(frozen=True)
class Step:
    """One event and the time (ms from the run start) at which the recording had it."""

    t_ms: int
    event: EventRecord


@dataclass(frozen=True)
class Pause:
    """The recorded clarification: the stream stops after `after_seq` until the visitor answers."""

    after_seq: int
    t_ms: int
    question: str
    options: tuple[tuple[str, str], ...]  # (option id, label)


@dataclass(frozen=True)
class Script:
    """A fixture as a timeline: `head` always plays; with a `pause` the `tail` (or the chosen
    branch) plays only after the answer.

    Branches are an optional replay extension of fixture v1 (ignored by `load_fixture`):
    `"branches": [{"option_id": "a", "events": [...]}]`, each a full alternative continuation
    (events after the pause, with the same `seq`/`t_ms` rules as the main list). Without a
    matching branch the main events after the pause are the continuation.
    """

    head: tuple[Step, ...]
    tail: tuple[Step, ...]
    branches: Mapping[str, tuple[Step, ...]]
    pause: Pause | None
    outcome: str
    objective: str
    duration_ms: int

    def continuation(self, branch: str | None) -> tuple[Step, ...]:
        return (
            self.branches[branch] if branch is not None and branch in self.branches else self.tail
        )

    @property
    def all_events(self) -> tuple[Step, ...]:
        return self.head + self.tail


@dataclass(frozen=True)
class CatalogEntry:
    id: str
    title: str
    objective: str
    description: str
    tags: tuple[str, ...] = ()
    note: str = ""  # provenance, e.g. "scripted sample run, not real model output"

    def public(self, script: Script) -> dict[str, Any]:
        return {
            "id": self.id,
            "title": self.title,
            "objective": self.objective,
            "description": self.description,
            "tags": list(self.tags),
            "note": self.note,
            "outcome": script.outcome,
            "event_count": len(script.all_events),
            "duration_ms": script.duration_ms,
            "has_clarification": script.pause is not None,
        }


@dataclass(frozen=True)
class ReplayFixture:
    entry: CatalogEntry
    script: Script
    run: dict[str, Any]
    artifacts: Mapping[str, dict[str, Any]] = field(default_factory=dict)


def _t_ms(e: EventRecord) -> int:
    return int((e.ts - EPOCH).total_seconds() * 1000)


def _steps(events: list[EventRecord], *, first_seq: int, min_t: int, what: str) -> tuple[Step, ...]:
    out: list[Step] = []
    expect, last_t = first_seq, min_t
    for e in events:
        t = _t_ms(e)
        if e.seq != expect:
            raise FixtureError(
                f"{what}: seq must run {first_seq}, {first_seq + 1}, ... (got {e.seq})"
            )
        if t < last_t:
            raise FixtureError(f"{what}: t_ms goes backwards at seq {e.seq}")
        if default_redact(e.payload) != e.payload:
            raise FixtureError(f"{what}: seq {e.seq} contains a secret-looking value or key")
        out.append(Step(t, e))
        expect, last_t = expect + 1, t
    return tuple(out)


def _find_pause(steps: tuple[Step, ...]) -> tuple[Pause | None, int]:
    """(pause, index of the last head event). Without a recorded question: (None, len)."""
    asked = next(
        (
            i
            for i, s in enumerate(steps)
            if s.event.event_type is EventType.CHECKPOINT
            and s.event.payload.get("kind") == "clarification_asked"
        ),
        None,
    )
    if asked is None:
        return None, len(steps) - 1
    resolved = next(
        (
            i
            for i in range(asked + 1, len(steps))
            if steps[i].event.payload.get("kind")
            in ("clarification_resolved", "clarification_assumed")
        ),
        None,
    )
    if resolved is None:
        raise FixtureError("clarification_asked is never resolved in this fixture")
    last = resolved - 1
    while last > asked and steps[last].event.event_type is EventType.NODE_START:
        last -= 1  # the stream stops before the node that resumes after the answer
    payload = steps[asked].event.payload
    qs = [q for q in payload.get("questions") or [] if isinstance(q, dict)]
    options = tuple(
        (str(o["id"]), str(o.get("label", o["id"])))
        for q in qs
        for o in q.get("options") or []
        if isinstance(o, dict) and "id" in o
    )
    question = "\n".join(str(q.get("text", "")) for q in qs) or "Which do you mean?"
    return Pause(steps[last].event.seq, steps[last].t_ms, question, options), last


def build_script(data: Any, *, what: str = "fixture") -> tuple[Script, dict[str, Any]]:
    try:
        fx = parse_fixture(data)
    except KeyError as exc:
        raise FixtureError(f"{what}: missing key {exc}") from exc
    run = fx.run
    if not isinstance(run, dict):
        raise FixtureError(f"{what}: 'run' must be an object")
    steps = _steps(fx.events, first_seq=1, min_t=0, what=what)
    if not steps:
        raise FixtureError(f"{what}: no events")
    pause, last = _find_pause(steps)
    head, tail = steps[: last + 1], steps[last + 1 :]
    branches: dict[str, tuple[Step, ...]] = {}
    raw_branches = data.get("branches") or []
    if not isinstance(raw_branches, list):
        raise FixtureError(f"{what}: branches must be a list")
    if raw_branches and pause is None:
        raise FixtureError(f"{what}: branches need a recorded clarification")
    for b in raw_branches:
        if not isinstance(b, dict) or not isinstance(b.get("option_id"), str):
            raise FixtureError(f"{what}: each branch needs an option_id")
        oid = b["option_id"]
        known = {o for o, _ in (pause.options if pause else ())}
        if oid not in known or oid in branches:
            raise FixtureError(f"{what}: branch {oid!r} is unknown or repeated")
        assert pause is not None
        try:
            sub = parse_fixture({**data, "events": b.get("events") or []})
        except KeyError as exc:
            raise FixtureError(f"{what}: branch {oid!r} is malformed: missing {exc}") from exc
        branches[oid] = _steps(
            sub.events, first_seq=pause.after_seq + 1, min_t=pause.t_ms, what=f"{what} branch {oid}"
        )
    outcome = str(run.get("outcome") or "incomplete")
    objective = str(run.get("objective") or "")
    if default_redact(run) != run:
        raise FixtureError(f"{what}: run metadata contains a secret-looking value")
    script = Script(
        head=head,
        tail=tail,
        branches=branches,
        pause=pause,
        outcome=outcome,
        objective=objective,
        duration_ms=int(run.get("duration_ms") or steps[-1].t_ms),
    )
    return script, run


_TABLE = re.compile(r"\b(?:from|join)\s+([A-Za-z_][\w.]*)", re.IGNORECASE)


def artifact_details(script: Script) -> dict[str, dict[str, Any]]:
    """Artifact previews rebuilt from the recorded `tool_result` events (head rows, columns,
    row count) and the `tool_call` that produced them (the SQL). Nothing is read from disk.
    Each continuation is read on its own: `step_id`/`attempt` repeat across branches."""
    out: dict[str, dict[str, Any]] = {}
    paths = [script.head + script.tail] + [script.head + b for b in script.branches.values()]
    for steps in paths:
        sql_by_call: dict[tuple[Any, Any], str] = {}
        for s in steps:
            p = s.event.payload
            if s.event.event_type is EventType.TOOL_CALL and "sql" in p:
                sql_by_call[(p.get("step_id"), p.get("attempt"))] = str(p["sql"])
            aid = p.get("artifact_id")
            if (
                s.event.event_type is not EventType.TOOL_RESULT
                or p.get("status") != "ok"
                or not isinstance(aid, str)
            ):
                continue
            head = [list(r) for r in p.get("head") or [] if isinstance(r, list | tuple)]
            sql = sql_by_call.get((p.get("step_id"), p.get("attempt")), "")
            out.setdefault(
                aid,
                {
                    "columns": [str(c) for c in p.get("columns") or []],
                    "rows": head,
                    "row_count": int(p.get("rows") or len(head)),
                    "truncated": bool(p.get("truncated")),
                    "sql": sql,
                    "tables": list(dict.fromkeys(_TABLE.findall(sql))),
                    "elapsed_ms": int(s.event.duration_ms or 0),
                },
            )
    return out


def _text(raw: dict[str, Any], key: str, what: str, *, required: bool = True) -> str:
    v = raw.get(key, "")
    if not isinstance(v, str) or (required and not v.strip()) or len(v) > MAX_TEXT:
        raise FixtureError(f"{what}: {key!r} must be a string of 1..{MAX_TEXT} characters")
    if default_redact(v) != v:
        raise FixtureError(f"{what}: {key!r} contains a secret-looking value")
    return v


class FixtureStore:
    """Immutable after construction; safe to share between threads."""

    def __init__(self, directory: Path, *, max_bytes: int = MAX_FIXTURE_BYTES) -> None:
        self.directory = directory
        self.max_bytes = max_bytes
        self._items: dict[str, ReplayFixture] = {}
        self._load()

    def _read_json(self, path: Path) -> Any:
        try:
            size = path.stat().st_size
        except OSError as exc:
            raise FixtureError(f"cannot read {path.name}: {exc.strerror}") from exc
        if size > self.max_bytes:
            raise FixtureError(f"{path.name} is {size} bytes; the cap is {self.max_bytes}")
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise FixtureError(f"{path.name} is not valid JSON: {exc}") from exc

    def _load(self) -> None:
        catalog = self._read_json(self.directory / CATALOG_FILE)
        if not isinstance(catalog, dict) or catalog.get("version") != CATALOG_VERSION:
            raise FixtureError(f"{CATALOG_FILE}: expected version {CATALOG_VERSION}")
        entries = catalog.get("fixtures")
        if not isinstance(entries, list) or not 0 < len(entries) <= MAX_FIXTURES:
            raise FixtureError(f"{CATALOG_FILE}: 'fixtures' must list 1..{MAX_FIXTURES} entries")
        for raw in entries:
            if not isinstance(raw, dict):
                raise FixtureError(f"{CATALOG_FILE}: each entry must be an object")
            fid = raw.get("id")
            if not isinstance(fid, str) or not FIXTURE_ID.fullmatch(fid) or fid in self._items:
                raise FixtureError(f"{CATALOG_FILE}: bad or repeated fixture id {fid!r}")
            tags = raw.get("tags") or []
            if not isinstance(tags, list) or not all(isinstance(t, str) and t for t in tags):
                raise FixtureError(f"{fid}: tags must be a list of strings")
            entry = CatalogEntry(
                id=fid,
                title=_text(raw, "title", fid),
                objective=_text(raw, "objective", fid),
                description=_text(raw, "description", fid),
                tags=tuple(tags[:10]),
                note=_text(raw, "note", fid, required=False),
            )
            data = self._read_json(self.directory / f"{fid}.json")
            if not isinstance(data, dict):
                raise FixtureError(f"{fid}.json is not a {FIXTURE_SCHEMA} file")
            script, run = build_script(data, what=f"{fid}.json")
            if len(script.all_events) > MAX_EVENTS:
                raise FixtureError(f"{fid}.json has more than {MAX_EVENTS} events")
            self._items[fid] = ReplayFixture(entry, script, run, artifact_details(script))

    def ids(self) -> list[str]:
        return list(self._items)

    def get(self, fixture_id: str) -> ReplayFixture | None:
        return self._items.get(fixture_id)

    def catalog(self) -> list[dict[str, Any]]:
        return [f.entry.public(f.script) for f in self._items.values()]


__all__ = [
    "CATALOG_FILE",
    "FIXTURE_VERSION",
    "CatalogEntry",
    "FixtureError",
    "FixtureStore",
    "Pause",
    "ReplayFixture",
    "Script",
    "Step",
    "build_script",
]
