from __future__ import annotations

import io
import sqlite3
from pathlib import Path

from fastapi.testclient import TestClient

from dataworker.api import ApiDeps, create_app
from dataworker.datasources import DataSourceRegistry
from tests.api.conftest import OBJECTIVE, Env, make_settings

TOKEN = "t0ken"


def sqlite_bytes(tmp: Path) -> bytes:
    p = tmp / "x.db"
    conn = sqlite3.connect(p)
    conn.executescript(
        "CREATE TABLE t (id INTEGER PRIMARY KEY, v TEXT); INSERT INTO t VALUES (1,'a');"
    )
    conn.commit()
    conn.close()
    return p.read_bytes()


def client(env: Env, tmp: Path, **cfg: object) -> tuple[TestClient, DataSourceRegistry]:
    reg = DataSourceRegistry(tmp / "ds")
    deps = ApiDeps(
        pipeline_factory=env.factory,
        runs=env.runs,
        sink=env.sink,
        artifacts=env.artifacts,
        runner=env.runner,
        datasources=reg,
    )
    return TestClient(create_app(deps, make_settings(datasources_token=TOKEN, **cfg))), reg


H = {"X-Datasources-Token": TOKEN}


def test_upload_list_get_delete(env: Env, tmp_path: Path) -> None:
    c, _ = client(env, tmp_path)
    r = c.post("/datasources", headers=H, files={"file": ("shop.db", sqlite_bytes(tmp_path))})
    assert r.status_code == 201, r.text
    ds = r.json()
    assert ds["kind"] == "sqlite" and ds["tables"][0]["name"] == "t"
    assert [i["id"] for i in c.get("/datasources", headers=H).json()["items"]] == [ds["id"]]
    assert c.get(f"/datasources/{ds['id']}", headers=H).json()["name"] == "shop"
    assert c.delete(f"/datasources/{ds['id']}", headers=H).status_code == 204
    assert c.get(f"/datasources/{ds['id']}", headers=H).status_code == 404


def test_sql_script_is_refused(env: Env, tmp_path: Path) -> None:
    c, reg = client(env, tmp_path)
    r = c.post("/datasources", headers=H, files={"file": ("d.sql", io.BytesIO(b"DROP TABLE t;"))})
    assert r.status_code == 422 and r.json()["error"]["code"] == "sql_script_rejected"
    assert reg.list() == []


def test_token_required(env: Env, tmp_path: Path) -> None:
    c, _ = client(env, tmp_path)
    assert c.get("/datasources").status_code == 403
    assert c.get("/datasources", headers={"X-Datasources-Token": "nope"}).status_code == 403


def test_upload_cap(env: Env, tmp_path: Path) -> None:
    c, _ = client(env, tmp_path, datasources_max_upload_bytes=1024)
    big = io.BytesIO(b"a,b\n" + b"1,2\n" * 2000)
    r = c.post("/datasources", headers=H, files={"file": ("big.csv", big)})
    assert r.status_code == 413


def test_off_by_default_and_in_replay_mode(env: Env, tmp_path: Path) -> None:
    assert env.client().get("/datasources").status_code == 404  # no registry: no route
    c, _ = client(env, tmp_path, demo_replay_only=True)
    assert c.get("/datasources", headers=H).status_code == 404


def test_run_with_unknown_datasource_is_404(env: Env, tmp_path: Path) -> None:
    c, _ = client(env, tmp_path)
    r = c.post(
        "/runs", json={"objective": OBJECTIVE, "options": {"datasource_id": "ds_000000000000"}}
    )
    assert r.status_code == 404


def test_run_with_datasource_passes_the_id_to_the_factory(env: Env, tmp_path: Path) -> None:
    c, _ = client(env, tmp_path)
    ds = c.post("/datasources", headers=H, files={"file": ("a.db", sqlite_bytes(tmp_path))}).json()
    r = c.post("/runs", json={"objective": OBJECTIVE, "options": {"datasource_id": ds["id"]}})
    assert r.status_code == 202
    assert [o.datasource_id for o in env.options_seen] == [ds["id"]]
