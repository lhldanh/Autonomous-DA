"""docs/core-agent.md cannot rot: its generated tables must equal the code's, every
`PipelineConfig` field needs a description and a note, every event-kind constant is listed.

To fix a failure about a stale table, regenerate it:

    uv run python -m dataworker.pipeline.flag_docs --write
"""

from __future__ import annotations

import re

import pytest

from dataworker.cli.trace import _KIND_RENDERERS
from dataworker.pipeline import flag_docs as fd
from dataworker.pipeline.config import PipelineConfig

DOCS = fd.ROOT / "docs"
REGENERATE = f"run `{fd.COMMAND}`"


@pytest.fixture(scope="module")
def doc_text() -> str:
    return fd.DOC.read_text()


@pytest.mark.parametrize("block", sorted(fd.BLOCKS))
def test_generated_table_is_up_to_date(doc_text: str, block: str):
    assert fd.extract(doc_text, block) == fd.BLOCKS[block](), (
        f"the {block!r} table of docs/core-agent.md is out of date: {REGENERATE}"
    )


def test_every_config_field_has_a_description_and_a_note():
    fields = PipelineConfig.model_fields
    no_description = sorted(n for n, f in fields.items() if not (f.description or "").strip())
    assert not no_description, (
        f"PipelineConfig fields without Field(description=...): {no_description}"
    )
    no_note = sorted(set(fields) - set(fd.FLAG_NOTES))
    assert not no_note, f"add a FLAG_NOTES line in dataworker/pipeline/flag_docs.py for: {no_note}"
    stale = sorted(set(fd.FLAG_NOTES) - set(fields))
    assert not stale, f"FLAG_NOTES names fields that no longer exist: {stale}"


def test_notes_are_one_line_and_link_to_existing_docs():
    for name, note in fd.FLAG_NOTES.items():
        assert note and "\n" not in note, name
        for page in re.findall(r"\b[a-z0-9-]+\.md\b", note):
            assert (DOCS / page).exists(), f"{name}: docs/{page} does not exist"


def test_env_var_column_is_the_variable_the_config_reads(monkeypatch: pytest.MonkeyPatch):
    rows = {r[0]: r for r in fd.flag_rows()}
    assert rows["fanout"][1] == "PIPELINE_FANOUT"
    monkeypatch.setenv(rows["max_parallel_investigators"][1], "5")
    assert PipelineConfig().max_parallel_investigators == 5


def test_event_catalog_names_real_constants_and_covers_all_of_them():
    constants = fd.kind_constants()
    listed = {ref for doc in fd.EVENTS for ref in doc.refs}
    assert not sorted(listed - set(constants)), "EVENTS refs that are not module-level constants"
    assert not sorted(fd.NOT_RUN_EVENTS - set(constants)), "stale NOT_RUN_EVENTS entries"
    unlisted = sorted(set(constants) - listed - fd.NOT_RUN_EVENTS)
    assert not unlisted, (
        "event-kind constants missing from EVENTS (or NOT_RUN_EVENTS) in "
        f"dataworker/pipeline/flag_docs.py: {unlisted}"
    )
    kinds = [k for k, *_ in fd.event_rows()]
    assert len(kinds) == len(set(kinds)), "one row per kind"


def test_roles_table_matches_the_toolset():
    assert "`orchestrator`" in fd.render_roles()
    assert fd.role_tools("orchestrator") == [
        "spawn_investigation",
        "collect_findings",
        "cancel_investigation",
        "request_clarification",
    ]
    assert "execute_sql" not in fd.role_tools("orchestrator")


def test_every_trace_renderer_is_a_documented_kind():
    kinds = {k for k, *_ in fd.event_rows()}
    # scratchpad_note is rendered ahead of the investigator scratchpad landing
    assert set(_KIND_RENDERERS) - kinds <= {"scratchpad_note"}


def test_web_console_labels_every_trace_renderer_kind():
    ts = (fd.ROOT / "web" / "src" / "lib" / "events.ts").read_text()
    result_kinds = re.search(r"export const RESULT_KINDS = \[(.*?)\] as const;", ts, re.S)
    assert result_kinds is not None
    known = set(re.findall(r'"([a-z_]+)"', result_kinds.group(1)))
    assert not sorted(set(_KIND_RENDERERS) - known), (
        "kinds the CLI renders but web/src/lib/events.ts lacks"
    )


def test_page_has_both_diagrams_and_is_linked(doc_text: str):
    assert doc_text.count("```mermaid") == 2
    assert "stateDiagram-v2" in doc_text and "sequenceDiagram" in doc_text
    index = (DOCS / "index.md").read_text()
    assert "core-agent.md" in index
    assert "docs/core-agent.md" in (fd.ROOT / "README.md").read_text()
