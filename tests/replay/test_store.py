from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from dataworker.replay import FixtureError, FixtureStore, build_script
from tests.replay.conftest import (
    DEMO_DIR,
    deep,
    ev,
    make_fixture,
    plain_events,
    question_fixture,
)


def write_dir(tmp: Path, fixtures: dict[str, Any], **entry: Any) -> Path:
    entries = []
    for fid, data in fixtures.items():
        (tmp / f"{fid}.json").write_text(json.dumps(data))
        entries.append(
            {
                "id": fid,
                "title": "T",
                "objective": "O",
                "description": "D",
                "tags": ["x"],
                **entry,
            }
        )
    (tmp / "catalog.json").write_text(json.dumps({"version": 1, "fixtures": entries}))
    return tmp


def test_committed_fixtures_load_and_are_labelled_as_scripted(demo_store: FixtureStore):
    catalog = demo_store.catalog()
    assert [c["id"] for c in catalog] == ["orders-by-status", "revenue-2017"]
    for entry in catalog:
        assert "Scripted sample run" in entry["note"] and "Not real model output" in entry["note"]
        assert entry["title"] and entry["objective"] and entry["description"] and entry["tags"]
    rev = demo_store.get("revenue-2017")
    assert rev is not None and rev.script.pause is not None
    assert set(rev.script.branches) == {"b", "c"}
    assert rev.script.pause.options[0][0] == "a"
    assert demo_store.get("../catalog") is None


def test_committed_fixture_files_are_small():
    for p in DEMO_DIR.glob("*.json"):
        assert p.stat().st_size < 200_000, p.name


def test_artifact_previews_come_from_the_recording(demo_store: FixtureStore):
    fx = demo_store.get("orders-by-status")
    assert fx is not None
    a = fx.artifacts["art-os-1"]
    assert a["columns"] == ["status", "n"]
    assert a["rows"][0] == ["delivered", 3] and a["row_count"] == 3
    assert a["sql"].startswith("SELECT status, COUNT(*)") and a["tables"] == ["orders"]
    rev = demo_store.get("revenue-2017")
    assert rev is not None
    sqls = {v["sql"] for v in rev.artifacts.values()}
    assert len(sqls) == 3  # branches keep their own SQL


def test_plain_fixture_has_no_pause():
    script, _ = build_script(make_fixture(plain_events()))
    assert script.pause is None and script.tail == () and len(script.head) == 4


def test_pause_point_precedes_the_resuming_node():
    script, _ = build_script(question_fixture())
    assert script.pause is not None
    assert script.pause.after_seq == 3 and script.pause.t_ms == 2000
    assert script.pause.question == "Which year?"
    assert [s.event.seq for s in script.tail] == [4, 5, 6]
    assert [s.event.seq for s in script.branches["a"]] == [4, 5, 6]


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (lambda d: d.update(version=2), "unsupported fixture version"),
        (lambda d: d.update(schema="other"), "not a dataworker.run_fixture"),
        (lambda d: d["events"].pop(1), "seq must run"),
        (lambda d: d["events"][2].update(t_ms=10), "goes backwards"),
        (
            lambda d: d["events"][1]["payload"].update(api_key="sk-abcdefghijklmnop1234"),
            "secret-looking",
        ),
        (lambda d: d["events"][1]["payload"].update(note="key sk-abcdefghijklmnop1234"), "secret"),
        (lambda d: d["run"].update(objective="token=sk-abcdefghijklmnop1234"), "secret"),
        (lambda d: d["events"][0].update(type="nope"), "malformed"),
        (lambda d: d.update(branches=[{"option_id": "a", "events": []}]), "need a recorded"),
        (lambda d: d.pop("run"), "missing key"),
    ],
)
def test_bad_fixtures_are_rejected(mutate, message):
    data = deep(make_fixture(plain_events()))
    mutate(data)
    with pytest.raises(FixtureError, match=message):
        build_script(data)


def test_bad_branches_are_rejected():
    for branch, message in [
        ({"option_id": "z", "events": []}, "unknown or repeated"),
        ({"events": []}, "needs an option_id"),
        (
            {"option_id": "a", "events": [ev(9, 5000)]},
            "seq must run",
        ),
        (
            {"option_id": "a", "events": [ev(4, 100)]},
            "goes backwards",
        ),
    ]:
        data = question_fixture(branch=False)
        data["branches"] = [branch]
        with pytest.raises(FixtureError, match=message):
            build_script(data)
    data = question_fixture()
    data["branches"] = data["branches"] * 2
    with pytest.raises(FixtureError, match="unknown or repeated"):
        build_script(data)


def test_unresolved_question_is_rejected():
    data = question_fixture(branch=False)
    data["events"] = data["events"][:3]
    with pytest.raises(FixtureError, match="never resolved"):
        build_script(data)


def test_store_loads_a_directory(tmp_path: Path):
    write_dir(tmp_path, {"plain": make_fixture(plain_events())})
    store = FixtureStore(tmp_path)
    assert store.ids() == ["plain"]
    assert (
        store.catalog()[0]["event_count"] == 4 and store.catalog()[0]["has_clarification"] is False
    )


def test_files_outside_the_catalog_are_never_read(tmp_path: Path):
    write_dir(tmp_path, {"plain": make_fixture(plain_events())})
    (tmp_path / "stray.json").write_text("this is not json")
    assert FixtureStore(tmp_path).ids() == ["plain"]


def test_size_cap(tmp_path: Path):
    write_dir(tmp_path, {"plain": make_fixture(plain_events())})
    with pytest.raises(FixtureError, match="the cap is 100"):
        FixtureStore(tmp_path, max_bytes=100)


def test_event_cap(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    write_dir(tmp_path, {"plain": make_fixture(plain_events())})
    monkeypatch.setattr("dataworker.replay.store.MAX_EVENTS", 3)
    with pytest.raises(FixtureError, match="more than 3 events"):
        FixtureStore(tmp_path)


@pytest.mark.parametrize(
    "catalog",
    [
        {"version": 2, "fixtures": []},
        {"version": 1, "fixtures": []},
        {
            "version": 1,
            "fixtures": [{"id": "../x", "title": "t", "objective": "o", "description": "d"}],
        },
        {
            "version": 1,
            "fixtures": [{"id": "ok", "title": "", "objective": "o", "description": "d"}],
        },
        {
            "version": 1,
            "fixtures": [
                {"id": "ok", "title": "t", "objective": "o", "description": "d", "tags": "x"}
            ],
        },
        {
            "version": 1,
            "fixtures": [
                {
                    "id": "ok",
                    "title": "sk-abcdefghijklmnop1234",
                    "objective": "o",
                    "description": "d",
                }
            ],
        },
        [],
    ],
)
def test_bad_catalogs(tmp_path: Path, catalog: Any):
    (tmp_path / "ok.json").write_text(json.dumps(make_fixture(plain_events())))
    (tmp_path / "catalog.json").write_text(json.dumps(catalog))
    with pytest.raises(FixtureError):
        FixtureStore(tmp_path)


def test_missing_directory_and_invalid_json(tmp_path: Path):
    with pytest.raises(FixtureError, match="cannot read"):
        FixtureStore(tmp_path / "nope")
    write_dir(tmp_path, {"plain": make_fixture(plain_events())})
    (tmp_path / "plain.json").write_text("{")
    with pytest.raises(FixtureError, match="not valid JSON"):
        FixtureStore(tmp_path)


def test_duplicate_ids(tmp_path: Path):
    write_dir(tmp_path, {"plain": make_fixture(plain_events())})
    cat = json.loads((tmp_path / "catalog.json").read_text())
    cat["fixtures"].append(cat["fixtures"][0])
    (tmp_path / "catalog.json").write_text(json.dumps(cat))
    with pytest.raises(FixtureError, match="repeated"):
        FixtureStore(tmp_path)
