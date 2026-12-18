"""Our state types are registered with the checkpoint serializer: with
``LANGGRAPH_STRICT_MSGPACK=true`` a run that pauses and resumes revives every type without a
warning (the flag is read at import time, so each case runs in a fresh interpreter)."""

from __future__ import annotations

import os
import subprocess
import sys
import textwrap

SCRIPT = textwrap.dedent(
    """
    import logging, sys
    from langgraph.checkpoint.memory import InMemorySaver
    from dataworker.orchestrator import (
        FindingRef, GraphState, NodeResult, OrchestratorNodes, build_graph,
        get_graph_state, resume_input,
    )
    from dataworker.runs import memory_checkpointer

    logging.basicConfig(stream=sys.stdout, level=logging.WARNING, format="%(name)s: %(message)s")

    def understand(s):
        asking = s.clarification_answer is None
        question = "which?" if asking else None
        return NodeResult(needs_clarification=asking, clarification_question=question)

    nodes = OrchestratorNodes(
        understand=understand,
        execute=lambda s: NodeResult(findings=[FindingRef(id="f1", claim="Q4 fell 8%")]),
    )
    saver = InMemorySaver() if sys.argv[1] == "default" else memory_checkpointer()
    graph = build_graph(nodes, None, saver)
    cfg = {"configurable": {"thread_id": "r"}}
    graph.invoke({"objective": "revenue?"}, cfg)  # pauses at the clarification
    graph.invoke(resume_input("net revenue"), cfg)  # revives the checkpoint, runs to the end
    st = get_graph_state(graph, "r")
    assert st.budget.steps > 0 and st.findings and st.report_kind == "full", st
    print("DONE")
    """
)


def _run(saver: str, *, strict: bool = True) -> subprocess.CompletedProcess[str]:
    env = {**os.environ, "LANGGRAPH_STRICT_MSGPACK": "true" if strict else "false"}
    return subprocess.run(
        [sys.executable, "-c", SCRIPT, saver],
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )


def test_strict_msgpack_run_with_our_serializer_has_no_warning() -> None:
    for strict in (True, False):
        out = _run("ours", strict=strict)
        text = out.stdout + out.stderr
        assert out.returncode == 0 and "DONE" in out.stdout, text
        assert "unregistered" not in text and "Blocked deserialization" not in text


def test_the_check_is_meaningful_default_serializer_warns() -> None:
    text = (lambda o: o.stdout + o.stderr)(_run("default", strict=False))
    assert "Deserializing unregistered type dataworker.orchestrator" in text
