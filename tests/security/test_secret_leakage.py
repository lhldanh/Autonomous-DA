"""ADA-248: secrets must not leave the process through events, errors, reports, fixtures or
tracebacks. The redactor (`events.payload.default_redact`) is applied by the event sinks, the API
views, fixture validation and the CLI; these tests feed it a corpus of credential shapes and then
check every sink that is supposed to apply it."""

from __future__ import annotations

import traceback
from pathlib import Path
from typing import Any

import pytest

from dataworker.connectors.jdbc import JdbcSource
from dataworker.connectors.spark_base import _redact as spark_redact  # pyright: ignore[reportPrivateUsage]
from dataworker.db.models import EventType
from dataworker.events import InMemoryEventSink, default_redact
from dataworker.events.payload import REDACTED, prepare_payload
from dataworker.replay.store import FixtureError, build_script
from tests.replay.conftest import deep, make_fixture, plain_events
from tests.security.conftest import ToolEnv

# (text, the secret that must not survive)
SECRETS: list[tuple[str, str]] = [
    ("openai key sk-ABCDEFGHIJKLMNOPQRSTUVWX1234", "ABCDEFGHIJKLMNOPQRSTUVWX1234"),
    (
        "Authorization: Bearer abcdefghijklmnopqrstuvwxyz0123456789",
        "abcdefghijklmnopqrstuvwxyz0123",
    ),
    ("Authorization: Basic dXNlcjpodW50ZXIyaHVudGVyMg==", "dXNlcjpodW50ZXIy"),
    (
        "jdbc:postgresql://db:5432/olist?user=analyst&password=hunter2hunter2&ssl=true",
        "hunter2hunter2",
    ),
    ("jdbc:postgresql://db/olist?password=p%40ss&user=a", "p%40ss"),
    ("postgresql://analyst:hunter2hunter2@db:5432/olist", "hunter2hunter2"),
    ("postgres://analyst:p@ss@db:5432/olist", "p@ss"),
    ("mysql://root:Sup3rS3cret@10.0.0.5/app", "Sup3rS3cret"),
    ("host=db dbname=olist user=analyst password=hunter2hunter2 sslmode=require", "hunter2hunter2"),
    ("connect(host='db', password='hunter2hunter2', user='a')", "hunter2hunter2"),
    ('{"password": "hunter2hunter2"}', "hunter2hunter2"),
    ("PGPASSWORD=hunter2hunter2 psql -h db", "hunter2hunter2"),
    ("aws_secret_access_key = wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY", "wJalrXUtnFEMI"),
    ("AKIAABCDEFGHIJKLMNOP", "AKIAABCDEFGHIJKLMNOP"),
    ("token ghp_abcdefghijklmnopqrstuvwxyz0123456789", "ghp_abcdefghijklmnopqrstuvwxyz"),
    ("xoxb-1234567890-abcdefghijkl", "xoxb-1234567890"),
    ("AIzaSyA-abcdefghijklmnopqrstuvwxyz012345", "AIzaSyA-abcdefghijklmnopqrstuvwxyz"),
    (
        "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0.abcdefghijklmnop",
        "eyJhbGciOiJIUzI1NiJ9.eyJzdWIi",
    ),
    ("-----BEGIN RSA PRIVATE KEY-----\nMIIEow", "BEGIN RSA PRIVATE KEY"),
    ("api_key=abcd1234efgh5678", "abcd1234efgh5678"),
    ("x-api-key: abcd1234efgh5678", "abcd1234efgh5678"),
    ("refresh_token: abcd1234efgh5678", "abcd1234efgh5678"),
]


@pytest.mark.parametrize(("text", "secret"), SECRETS, ids=[s[:30] for s, _ in SECRETS])
def test_redactor_masks_every_credential_shape(text: str, secret: str) -> None:
    out = default_redact(text)
    assert secret not in out
    assert default_redact(out) == out  # idempotent: the fixture validator relies on it
    for wrapped in (
        {"message": text},
        [text],
        {"a": {"b": [text, {"c": text}]}},
        (text,),
    ):
        assert secret not in repr(default_redact(wrapped))


@pytest.mark.parametrize(
    "key",
    [
        "api_key",
        "API-KEY",
        "password",
        "db_password",
        "passwd",
        "client_secret",
        "Authorization",
        "bearer",
        "private_key",
        "access_token",
        "refresh_token",
        "session_token",
        "token",
    ],
)
def test_secret_looking_keys_are_masked_whatever_the_value(key: str) -> None:
    assert default_redact({key: "plain"}) == {key: REDACTED}
    assert default_redact({"outer": [{key: {"deep": 1}}]}) == {"outer": [{key: REDACTED}]}


@pytest.mark.parametrize(
    "text",
    [
        "SELECT secret_santa FROM gifts",
        "the password was reset by an administrator",
        "token count: 1200",
        "WHERE token = 'abc'",
        "Basic statistics of revenue",
        "revenue by customer 2017",
    ],
)
def test_ordinary_text_is_left_alone(text: str) -> None:
    assert default_redact(text) == text


def test_secrets_in_tracebacks_are_masked() -> None:
    def connect() -> None:
        raise RuntimeError(
            "could not connect: jdbc:postgresql://db/olist?user=a&password=hunter2hunter2 "
            "(postgresql://analyst:hunter2hunter2@db:5432/olist)"
        )

    tb = ""
    try:
        connect()
    except RuntimeError:
        tb = traceback.format_exc()
    assert "hunter2hunter2" in tb  # the raw traceback does leak ...
    assert "hunter2hunter2" not in default_redact(tb)  # ... so everything must pass the redactor


def test_connector_error_messages_are_masked() -> None:
    msg = "Connection refused: password=hunter2hunter2; pwd: hunter2hunter2 token=abc123"
    assert "hunter2hunter2" not in spark_redact(msg) and "abc123" not in spark_redact(msg)


def test_credential_objects_do_not_print_their_secret() -> None:
    src = JdbcSource(url="jdbc:postgresql://db/olist", user="a", password="hunter2hunter2")  # type: ignore[arg-type]
    for text in (repr(src), str(src), src.model_dump_json(), str(src.model_dump())):
        assert "hunter2hunter2" not in text


# -- every sink ---------------------------------------------------------------------------------


@pytest.mark.parametrize(("text", "secret"), SECRETS[:12], ids=[s[:25] for s, _ in SECRETS[:12]])
def test_event_sink_stores_redacted_payloads(text: str, secret: str) -> None:
    sink = InMemoryEventSink()
    sink.emit("r1", EventType.ERROR, node="x", payload={"message": text, "nested": [{"m": text}]})
    [stored] = sink.list_events("r1")
    assert secret not in repr(stored.payload)


def test_oversized_payload_preview_is_cut_from_the_redacted_text() -> None:
    secret = "sk-ABCDEFGHIJKLMNOPQRSTUVWX1234"
    data, truncated = prepare_payload({"blob": f"{secret} " + "x" * 50_000}, max_bytes=1_000)
    assert truncated and secret not in repr(data)


def test_tool_errors_and_args_are_redacted_in_the_audit_log(tool_env: ToolEnv) -> None:
    secret = "sk-ABCDEFGHIJKLMNOPQRSTUVWX1234"
    # a valid call whose purpose text carries a credential, and a failing one
    tool_env.call("execute_sql", {"sql": "SELECT * FROM orders", "purpose": f"use {secret}"})
    tool_env.call(
        "execute_sql", {"sql": f"SELECT * FROM nope WHERE k = '{secret}'", "purpose": "x"}
    )
    tool_env.call("describe_schema", {"table": "orders", "api_key": secret})
    blob = repr([e.payload for e in tool_env.sink.list_events("run-a")])
    assert secret not in blob


def test_replay_fixtures_with_secrets_are_refused() -> None:
    for mutate in (
        lambda d: d["events"][1]["payload"].update(
            note="jdbc:postgresql://db/x?password=hunter2hunter2"
        ),
        lambda d: d["events"][1]["payload"].update(db="postgresql://u:hunter2hunter2@h/db"),
        lambda d: d["run"].update(report_markdown="key AKIAABCDEFGHIJKLMNOP"),
        lambda d: d["run"].update(objective="token ghp_abcdefghijklmnopqrstuvwxyz0123"),
    ):
        data: Any = deep(make_fixture(plain_events()))
        mutate(data)
        with pytest.raises(FixtureError):
            build_script(data)


def test_api_views_redact_events_runs_and_errors(tmp_path: Path) -> None:
    from tests.api.conftest import Env

    env = Env(tmp_path)
    client = env.client()
    run_id = client.post(
        "/runs",
        json={"objective": "Which order statuses are most common and what do they bring in?"},
    ).json()["run_id"]
    secret = "postgresql://analyst:hunter2hunter2@db:5432/olist"
    # a sink with a weaker redactor (or a row written before the rules tightened)
    env.sink.emit(run_id, EventType.ERROR, node="x", payload={"message": f"failed: {secret}"})
    env.sink._events[run_id][-1].payload["raw"] = f"password=hunter2hunter2 {secret}"  # type: ignore[attr-defined]
    page = client.get(f"/runs/{run_id}/events", params={"after": 0}).text
    assert "hunter2hunter2" not in page


@pytest.mark.parametrize(
    "text",
    [
        "x" * 100_000,
        "password" * 10_000,
        "secret" + "_" * 50_000,
        "api_key " * 10_000,
        "password=" + "a" * 200_000,
        "://" + "a:" * 50_000,
        "://u:" + "@" * 50_000,
        "Authorization: " + " " * 50_000,
        "-----BEGIN PRIVATE KEY" + "a" * 100_000,
    ],
    ids=lambda t: t[:14],
)
def test_redactor_is_linear_on_hostile_input(text: str) -> None:
    """A redactor runs on every event and error: a backtracking pattern would be a DoS."""
    import time

    start = time.perf_counter()
    default_redact(text)
    assert time.perf_counter() - start < 1.0
