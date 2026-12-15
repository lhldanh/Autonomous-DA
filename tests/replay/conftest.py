from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import pytest

from dataworker.replay import FixtureStore

DEMO_DIR = Path(__file__).resolve().parents[2] / "demo" / "fixtures"


class FakeClock:
    def __init__(self, t: float = 1000.0) -> None:
        self.t = t

    def __call__(self) -> float:
        return self.t

    def advance(self, seconds: float) -> None:
        self.t += seconds


def ev(seq: int, t_ms: int, type_: str = "node_start", node: str = "plan", **payload: Any):
    return {
        "seq": seq,
        "t_ms": t_ms,
        "type": type_,
        "node": node,
        "payload": payload,
        "payload_truncated": False,
        "input_tokens": None,
        "output_tokens": None,
        "duration_ms": None,
    }


def make_fixture(events: list[dict[str, Any]], **run: Any) -> dict[str, Any]:
    meta = {
        "id": "run_t",
        "objective": "Test objective",
        "outcome": "complete",
        "report_kind": "full",
        "report_markdown": None,
        "report_truncated": False,
        "duration_ms": events[-1]["t_ms"],
    }
    return {
        "schema": "dataworker.run_fixture",
        "version": 1,
        "run": {**meta, **run},
        "events": events,
    }


def plain_events() -> list[dict[str, Any]]:
    """Four events at 0, 1000, 3000 and 3500 ms ending in a final report."""
    return [
        ev(1, 0, "tool_result", "pipeline", kind="run_started", objective="Test objective"),
        ev(2, 1000, "node_start", "plan"),
        ev(3, 3000, "node_end", "plan"),
        ev(
            4,
            3500,
            "tool_result",
            "pipeline",
            kind="final_report",
            report_kind="full",
            markdown="# R",
        ),
    ]


def question_events() -> list[dict[str, Any]]:
    """Pause after seq 3 (t=2000); continuation seq 4..6; one branch 'a' (seq 4..5)."""
    return [
        ev(1, 0, "tool_result", "pipeline", kind="run_started", objective="Q"),
        ev(2, 1000, "node_start", "understand"),
        ev(
            3,
            2000,
            "checkpoint",
            "clarify",
            kind="clarification_asked",
            questions=[
                {
                    "id": "q1",
                    "text": "Which year?",
                    "options": [
                        {"id": "a", "label": "year_a: first"},
                        {"id": "b", "label": "year_b: second"},
                    ],
                }
            ],
        ),
        ev(4, 2100, "node_start", "understand"),
        ev(5, 2200, "checkpoint", "clarify", kind="clarification_resolved"),
        ev(
            6,
            5200,
            "tool_result",
            "pipeline",
            kind="final_report",
            report_kind="full",
            markdown="# main",
        ),
    ]


def question_fixture(branch: bool = True) -> dict[str, Any]:
    fx = make_fixture(question_events())
    if branch:
        fx["branches"] = [
            {
                "option_id": "a",
                "events": [
                    ev(4, 2100, "node_start", "understand"),
                    ev(5, 2200, "checkpoint", "clarify", kind="clarification_resolved"),
                    ev(
                        6,
                        9000,
                        "tool_result",
                        "pipeline",
                        kind="final_report",
                        report_kind="full",
                        markdown="# branch a",
                    ),
                ],
            }
        ]
    return fx


@pytest.fixture
def clock() -> FakeClock:
    return FakeClock()


@pytest.fixture(scope="session")
def demo_store() -> FixtureStore:
    return FixtureStore(DEMO_DIR)


def deep(data: Any) -> Any:
    return copy.deepcopy(data)
