"""Command line: run an objective, print the trace, export a demo fixture. See docs/pipeline.md."""

from dataworker.cli.app import Runtime, build_parser, drive, main
from dataworker.cli.fixture import (
    FIXTURE_SCHEMA,
    FIXTURE_VERSION,
    Fixture,
    FixtureError,
    build_fixture,
    load_fixture,
)
from dataworker.cli.trace import render_trace

__all__ = [
    "FIXTURE_SCHEMA",
    "FIXTURE_VERSION",
    "Fixture",
    "FixtureError",
    "Runtime",
    "build_fixture",
    "build_parser",
    "drive",
    "load_fixture",
    "main",
    "render_trace",
]
