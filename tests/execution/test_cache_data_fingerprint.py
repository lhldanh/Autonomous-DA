"""Result cache keyed on the source data fingerprint (ADA-172)."""

from __future__ import annotations

from dataworker.eval.offline import SimConnector
from dataworker.execution import SafeExecutor, SqlResultCache, connector_fingerprint
from dataworker.sql import SchemaCatalog
from dataworker.tools.memory_store import InMemoryArtifactStore

COUNT = "SELECT COUNT(*) AS n FROM orders"


class VersionedConnector(SimConnector):
    """A connector whose data can 'change': `data_fingerprint` follows `version`."""

    version = "v1"

    def data_fingerprint(self) -> str:
        return self.version


def _ex(conn: SimConnector) -> SafeExecutor:
    return SafeExecutor(
        conn,
        SchemaCatalog.from_connector(conn),
        InMemoryArtifactStore(),
        result_cache=SqlResultCache(run_id="r"),
    )


def test_fingerprint_includes_the_data_fingerprint() -> None:
    a, b = VersionedConnector(), VersionedConnector()
    assert connector_fingerprint(a) == connector_fingerprint(b)
    b.version = "v2"
    assert connector_fingerprint(a) != connector_fingerprint(b)
    assert connector_fingerprint(SimConnector()) != connector_fingerprint(a)  # none vs some


def test_unchanged_data_is_a_hit_changed_data_reruns() -> None:
    conn = VersionedConnector()
    ex = _ex(conn)
    first = ex.execute(COUNT)
    assert ex.execute(COUNT).artifact_id == first.artifact_id and len(conn.sqls) == 1
    assert ex.is_cached(COUNT)

    conn.version = "v2"  # the source files changed under the cache
    assert not ex.is_cached(COUNT)
    after = ex.execute(COUNT)
    assert after.artifact_id != first.artifact_id and len(conn.sqls) == 2
    assert ex.execute(COUNT).artifact_id == after.artifact_id and len(conn.sqls) == 2


def test_query_text_is_part_of_the_key_and_a_failing_fingerprint_does_not_break_caching() -> None:
    class Broken(VersionedConnector):
        def data_fingerprint(self) -> str:
            raise OSError("mount gone")

    conn = Broken()
    ex = _ex(conn)
    a = ex.execute(COUNT)
    b = ex.execute("SELECT status FROM orders")
    assert a.artifact_id != b.artifact_id
    assert ex.execute(COUNT).artifact_id == a.artifact_id and len(conn.sqls) == 2


def test_is_cached_is_false_without_a_cache_or_for_invalid_sql() -> None:
    conn = SimConnector()
    ex = SafeExecutor(conn, SchemaCatalog.from_connector(conn), InMemoryArtifactStore())
    assert not ex.is_cached(COUNT)
    assert not _ex(conn).is_cached("DROP TABLE orders")
