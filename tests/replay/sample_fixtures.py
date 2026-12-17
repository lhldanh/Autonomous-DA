"""Build the committed sample replay fixtures from the offline pipeline fakes.

    uv run python -m tests.replay.sample_fixtures            # rewrite demo/fixtures/
    uv run python -m tests.replay.sample_fixtures --check    # exit 1 if the files are stale

These are SCRIPTED samples: the model is `tests.pipeline.fakes.RoutedChatModel` replaying canned
replies and the data is the toy sqlite `orders` table. Timings are synthetic (the offline run
takes milliseconds), assigned by `_gap`, so that a replay looks like a real one. Nothing here is
real model output or real Olist data.
"""

from __future__ import annotations

import json
import re
import sys
import tempfile
from pathlib import Path
from typing import Any

from dataworker.clarify import AmbiguityDetector, ClarificationFlow
from dataworker.cli import build_fixture, drive
from dataworker.events import InMemoryEventSink
from dataworker.execution import LocalArtifactStore
from dataworker.pipeline import build_pipeline
from dataworker.replay import build_script
from dataworker.runs import memory_checkpointer
from tests.pipeline.fakes import SqliteConnector, new_model, plan_reply, sql_reply

OUT = Path(__file__).resolve().parents[2] / "demo" / "fixtures"
NOTE = (
    "Scripted sample run: replies come from a canned test model over a tiny toy orders table, "
    "with synthetic timings. Not real model output and not real data."
)

COUNT_SQL = "SELECT status, COUNT(*) AS n FROM orders GROUP BY status ORDER BY n DESC"
AMOUNT_SQL = "SELECT status, ROUND(SUM(amount), 2) AS total FROM orders GROUP BY status"
DELIVERED_SQL = (
    "SELECT status, ROUND(SUM(amount), 2) AS total FROM orders "
    "WHERE status = 'delivered' GROUP BY status"
)

STATUSES = "Which order statuses are most common and what do they bring in?"
REVENUE = "What was the total revenue in 2017?"


def _gap(e: dict[str, Any]) -> int:
    """Synthetic milliseconds between this event and the one before it."""
    t, node, p = e["type"], e["node"], e["payload"]
    if t == "llm_call":
        return 4200 if node == "plan" else 2600
    if t == "tool_call":
        return 300
    if t == "tool_result":
        return 1400 if node == "execute" and p.get("tool") == "run_sql" else 250
    if t == "node_start":
        return 200
    if t == "node_end":
        return 120
    return 200


def _retime(events: list[dict[str, Any]], start_ms: int) -> None:
    t, starts = start_ms, {}
    for i, e in enumerate(events):
        t += 0 if i == 0 and start_ms == 0 else _gap(e)
        e["t_ms"] = t
        if e["type"] == "node_start":
            starts[e["node"]] = t
        if e["duration_ms"] is not None:
            if e["type"] == "node_end" and e["node"] in starts:
                e["duration_ms"] = t - starts[e["node"]]
            else:
                e["duration_ms"] = _gap(e)


def _run(run_id: str, objective: str, model: Any, answer: str | None) -> dict[str, Any]:
    sink = InMemoryEventSink()
    flow = ClarificationFlow(sink, AmbiguityDetector(), interactive=True)
    with tempfile.TemporaryDirectory() as tmp:
        pipe = build_pipeline(
            run_id=run_id,
            connector=SqliteConnector(),
            chat_model_factory=lambda _caller: model,
            artifact_store=LocalArtifactStore(Path(tmp)),
            sink=sink,
            checkpointer=memory_checkpointer(),
            understand=flow.understand(),
            clarify=flow.clarify,
        )
        drive(pipe, objective, lambda _q: answer)
    return build_fixture(sink.list_events(run_id))


_MEASURED_MS = re.compile(r"(row\(s\),) \d+ ms,")


def _stabilise(fx: dict[str, Any], tag: str) -> dict[str, Any]:
    """Replace generated artifact ids (random per run) by stable ones, everywhere."""
    events = fx["events"] + [e for b in fx.get("branches", []) for e in b["events"]]
    ids = dict.fromkeys(
        e["payload"]["artifact_id"] for e in events if "artifact_id" in e["payload"]
    )
    text = json.dumps(fx)
    # The report states each query's wall-clock time ("5 ms"): real, so it varies with machine
    # load (0 ms on a quiet run, 5 ms under load). The samples promise synthetic timings only.
    text = _MEASURED_MS.sub(r"\1 0 ms,", text)
    for n, old in enumerate(ids, 1):
        text = text.replace(old, f"art-{tag}-{n}")
    return json.loads(text)


def statuses_fixture() -> dict[str, Any]:
    plan = plan_reply(
        ("s1", "Count orders per status", []),
        ("s2", "Total order amount per status", ["s1"]),
    )
    model = new_model(plan=[plan], generate=[sql_reply(COUNT_SQL), sql_reply(AMOUNT_SQL)])
    return _run("sample_orders_by_status", STATUSES, model, None)


def clarification_fixture() -> dict[str, Any]:
    variants = {
        "a": ("Count non-canceled orders per status", COUNT_SQL),
        "b": ("Total order amount per status", AMOUNT_SQL),
        "c": ("Total amount of delivered orders", DELIVERED_SQL),
    }

    def run(option: str) -> dict[str, Any]:
        desc, sql = variants[option]
        model = new_model(plan=[plan_reply(("s1", desc, []))], generate=[sql_reply(sql)])
        return _run("sample_revenue_2017", REVENUE, model, option)

    main = run("a")
    pause = build_script(main)[0].pause
    assert pause is not None
    _retime(main["events"], 0)
    pause_ms = next(e["t_ms"] for e in main["events"] if e["seq"] == pause.after_seq)
    branches = []
    for option in ("b", "c"):
        events = [e for e in run(option)["events"] if e["seq"] > pause.after_seq]
        _retime(events, pause_ms)
        branches.append({"option_id": option, "events": events})
    main["branches"] = branches
    main["run"]["duration_ms"] = main["events"][-1]["t_ms"]
    return main


def catalog() -> dict[str, Any]:
    return {
        "version": 1,
        "fixtures": [
            {
                "id": "orders-by-status",
                "title": "Order statuses: counts and amounts",
                "objective": STATUSES,
                "description": (
                    "A two-step plan: count orders per status, then total the amount per status. "
                    "Shows planning, SQL generation, verification and the final report."
                ),
                "tags": ["sample", "sql", "report"],
                "note": NOTE,
            },
            {
                "id": "revenue-2017",
                "title": "Revenue in 2017 (asks a clarifying question)",
                "objective": REVENUE,
                "description": (
                    "The analyst notices that 'revenue' is ambiguous and asks which definition "
                    "to use. Pick an option: each one replays a different recorded continuation."
                ),
                "tags": ["sample", "clarification", "branches"],
                "note": NOTE,
            },
        ],
    }


def build_all() -> dict[str, dict[str, Any]]:
    os_fx = statuses_fixture()
    _retime(os_fx["events"], 0)
    os_fx["run"]["duration_ms"] = os_fx["events"][-1]["t_ms"]
    os_fx["run"]["note"] = NOTE
    os_fx = _stabilise(os_fx, "os")
    rev = clarification_fixture()
    rev["run"]["note"] = NOTE
    rev = _stabilise(rev, "rev")
    return {
        "catalog.json": catalog(),
        "orders-by-status.json": os_fx,
        "revenue-2017.json": rev,
    }


def render(data: dict[str, Any]) -> str:
    return json.dumps(data, indent=2, ensure_ascii=False) + "\n"


def main(argv: list[str]) -> int:
    files = {name: render(data) for name, data in build_all().items()}
    if "--check" in argv:
        stale = [
            n for n, t in files.items() if not (OUT / n).exists() or (OUT / n).read_text() != t
        ]
        print("stale: " + ", ".join(stale) if stale else "up to date")
        return 1 if stale else 0
    OUT.mkdir(parents=True, exist_ok=True)
    for name, text in files.items():
        (OUT / name).write_text(text, encoding="utf-8")
        print(f"wrote {OUT / name} ({len(text)} bytes)")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
