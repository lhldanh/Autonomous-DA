"""Subprocess entry point: runs the demo graph and is killed (os._exit) inside node `b`.

Usage: python -m tests.runs.crash_worker <database_url> <run_id>
"""

from __future__ import annotations

import sys

from dataworker.db import make_engine, make_session_factory
from dataworker.events import PostgresEventSink
from dataworker.runs import RunManager, postgres_checkpointer
from tests.runs.demo_graph import Crash, build_graph


def main(url: str, run_id: str) -> None:
    sf = make_session_factory(make_engine(url))
    sink = PostgresEventSink(sf)
    mgr = RunManager(sf, sink)
    with postgres_checkpointer(url) as saver:
        graph = build_graph(sink, saver, crash=Crash("exit"), cancel_check=mgr.is_cancel_requested)
        mgr.run_graph(run_id, graph, {"log": []})


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
