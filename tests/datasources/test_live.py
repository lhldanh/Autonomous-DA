from __future__ import annotations

import os
from pathlib import Path

import psycopg
import pytest
from cryptography.fernet import Fernet
from fastapi.testclient import TestClient
from pydantic import ValidationError

from dataworker.api import ApiDeps, create_app
from dataworker.datasources import DataSourceRegistry
from dataworker.datasources.live import (
    LiveConnection,
    LiveError,
    SecretBox,
    check_host_allowed,
    connect_and_describe,
)
from dataworker.datasources.models import TableMeta
from dataworker.text2sql.linking import CatalogDescriptions, TableDesc
from tests.api.conftest import Env, make_settings

KEY = Fernet.generate_key().decode()


@pytest.fixture
def env(tmp_path: Path) -> Env:
    return Env(tmp_path)


def conn(**kw: object) -> LiveConnection:
    base = {"dialect": "postgresql", "host": "db.example", "database": "shop", "user": "ro",
            "password": "s3cret!"}  # fmt: skip
    return LiveConnection.model_validate({**base, **kw})


@pytest.mark.parametrize(
    "bad",
    [
        {"host": "db.example/evil?x=1"},
        {"host": "a@b"},
        {"database": "x;drop"},
        {"user": "a b"},
        {"port": 0},
        {"schema_name": "a'b"},
    ],
)
def test_connection_fields_are_validated(bad: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        conn(**bad)


def test_jdbc_source_defaults_per_dialect() -> None:
    pg = conn().jdbc_source()
    assert pg.url == "jdbc:postgresql://db.example:5432/shop" and pg.schema_name == "public"
    my = conn(dialect="mysql").jdbc_source()
    assert my.url == "jdbc:mysql://db.example:3306/shop" and my.schema_name == "shop"
    assert "s3cret" not in repr(pg) and "s3cret" not in conn().model_dump_json()


def test_secret_box_round_trip_and_wrong_key() -> None:
    secret = "correct-horse-battery-staple"  # long enough that a base64 collision is impossible
    token = SecretBox(KEY).seal(secret)
    assert secret not in token and SecretBox(KEY).open(token) == secret
    with pytest.raises(LiveError):
        SecretBox(Fernet.generate_key().decode()).open(token)
    with pytest.raises(LiveError):
        SecretBox("not-a-key")


def test_host_allow_list() -> None:
    check_host_allowed("any.host", [])
    check_host_allowed("DB.example", ["db.example"])
    with pytest.raises(LiveError) as e:
        check_host_allowed("other", ["db.example"])
    assert e.value.code == "host_not_allowed"


# --- API ----------------------------------------------------------------------------------


def client(env: Env, tmp: Path, **cfg: object) -> tuple[TestClient, DataSourceRegistry]:
    reg = DataSourceRegistry(tmp / "ds")
    deps = ApiDeps(
        pipeline_factory=env.factory, runs=env.runs, sink=env.sink, artifacts=env.artifacts,
        runner=env.runner, datasources=reg,
    )  # fmt: skip
    settings = make_settings(datasources_live_enabled=True, datasources_secret_key=KEY, **cfg)
    return TestClient(create_app(deps, settings)), reg


BODY = {
    "name": "Shop DB",
    "connection": {"dialect": "postgresql", "host": "db.example", "database": "shop",
                   "user": "ro", "password": "s3cret!"},
}  # fmt: skip


def fake_describe(monkeypatch: pytest.MonkeyPatch, error: LiveError | None = None) -> None:
    def fake(c: LiveConnection, **_: object):
        if error:
            raise error
        return (
            [TableMeta(name="orders", columns=["id"])],
            CatalogDescriptions(tables={"orders": TableDesc()}),
        )

    # patch the namespace create_app really uses (other tests may reload dataworker.api)
    routes = create_app.__globals__["install_datasource_routes"].__globals__
    monkeypatch.setitem(routes, "connect_and_describe", fake)


def test_live_off_by_default(env: Env, tmp_path: Path) -> None:
    reg = DataSourceRegistry(tmp_path / "ds")
    deps = ApiDeps(pipeline_factory=env.factory, runs=env.runs, sink=env.sink,
                   artifacts=env.artifacts, runner=env.runner, datasources=reg)  # fmt: skip
    r = TestClient(create_app(deps, make_settings())).post("/datasources/live", json=BODY)
    assert r.status_code == 403 and r.json()["error"]["code"] == "live_disabled"


def test_connect_stores_password_encrypted_and_never_returns_it(
    env: Env, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_describe(monkeypatch)
    c, reg = client(env, tmp_path)
    r = c.post("/datasources/live", json=BODY)
    assert r.status_code == 201, r.text
    assert "s3cret" not in r.text and r.json()["kind"] == "postgresql"
    assert "s3cret" not in c.get("/datasources").text
    for f in (tmp_path / "ds").rglob("*"):
        if f.is_file():
            assert "s3cret" not in f.read_text(encoding="utf-8", errors="ignore")
    back = reg.live_connection(r.json()["id"], SecretBox(KEY))
    assert back is not None and back.password.get_secret_value() == "s3cret!"
    with pytest.raises(LiveError):  # no key configured: the stored password cannot be opened
        reg.live_connection(r.json()["id"], None)


@pytest.mark.parametrize(
    ("code", "status"),
    [("role_not_read_only", 403), ("host_not_allowed", 403), ("connection_failed", 422)],
)
def test_errors_map_to_status(
    env: Env, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, code: str, status: int
) -> None:
    fake_describe(monkeypatch, LiveError(code, "nope"))
    c, reg = client(env, tmp_path)
    r = c.post("/datasources/live", json=BODY)
    assert r.status_code == status and r.json()["error"]["code"] == code
    assert reg.list() == []


def test_host_allow_list_is_enforced_before_connecting(
    env: Env, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_describe(monkeypatch)  # would succeed if reached
    c, _ = client(env, tmp_path, datasources_live_hosts="other.example")
    r = c.post("/datasources/live", json=BODY)
    assert r.status_code == 403 and r.json()["error"]["code"] == "host_not_allowed"


# --- real PostgreSQL (opt-in) ------------------------------------------------------------------

LIVE = os.environ.get("DW_TEST_LIVE_PG")  # "host:port:admin_user", trust auth


@pytest.mark.skipif(not LIVE, reason="set DW_TEST_LIVE_PG=host:port:admin_user")
def test_real_postgres_read_only_role_ok_and_writer_refused() -> None:
    pytest.importorskip("pyspark")
    assert LIVE
    host, port, admin = LIVE.split(":")
    with psycopg.connect(f"host={host} port={port} user={admin} dbname=postgres",
                         autocommit=True) as a:  # fmt: skip
        a.execute("DROP DATABASE IF EXISTS dw_live_test")
        for r in ("dw_ro", "dw_rw"):
            a.execute(f"DROP ROLE IF EXISTS {r}")
        a.execute("CREATE DATABASE dw_live_test")
        a.execute("CREATE ROLE dw_ro LOGIN PASSWORD 'ro_pw'")
        a.execute("CREATE ROLE dw_rw LOGIN PASSWORD 'rw_pw'")
    with psycopg.connect(f"host={host} port={port} user={admin} dbname=dw_live_test",
                         autocommit=True) as d:  # fmt: skip
        d.execute("CREATE TABLE cust (id int primary key, name text)")
        d.execute("CREATE TABLE ord (id int primary key, cust_id int, total numeric)")
        d.execute("INSERT INTO cust VALUES (1,'a'),(2,'b')")
        d.execute("INSERT INTO ord VALUES (1,1,5),(2,2,7)")
        d.execute("GRANT SELECT ON ALL TABLES IN SCHEMA public TO dw_ro")
        d.execute("GRANT SELECT, INSERT ON ALL TABLES IN SCHEMA public TO dw_rw")
        d.execute("GRANT USAGE ON SCHEMA public TO dw_ro, dw_rw")
    base = {"dialect": "postgresql", "host": host, "port": int(port), "database": "dw_live_test"}
    tables, desc = connect_and_describe(
        LiveConnection.model_validate({**base, "user": "dw_ro", "password": "ro_pw"})
    )
    assert {t.name for t in tables} == {"cust", "ord"}
    assert "cust_id" in desc.tables["ord"].columns
    with pytest.raises(LiveError) as e:
        connect_and_describe(
            LiveConnection.model_validate({**base, "user": "dw_rw", "password": "rw_pw"})
        )
    assert e.value.code == "role_not_read_only" and "INSERT" in str(e.value)
