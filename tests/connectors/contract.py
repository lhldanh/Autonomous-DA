"""Contract every connector must pass (ADA-32).

Subclass ``ConnectorContract`` in a ``Test*`` class and provide the ``connector`` fixture for a
source holding a table ``orders`` with at least 3 rows and columns ``order_id`` and ``status``.
"""

from __future__ import annotations

import pytest

from dataworker.connectors import Connector, ConnectorError, ErrorKind

TABLE = "orders"


class ConnectorContract:
    @pytest.fixture
    def connector(self) -> Connector:  # pragma: no cover - overridden
        raise NotImplementedError

    def test_satisfies_protocol_and_is_read_only(self, connector: Connector) -> None:
        assert isinstance(connector, Connector)
        caps = connector.capabilities
        assert caps.read_only is True
        assert caps.dialect == "spark"
        assert caps.max_rows >= 1

    def test_list_tables(self, connector: Connector) -> None:
        assert TABLE in connector.list_tables()

    def test_describe_table(self, connector: Connector) -> None:
        info = connector.describe_table(TABLE)
        names = [c.name for c in info.columns]
        assert {"order_id", "status"} <= set(names)
        assert all(c.data_type for c in info.columns)

    def test_describe_unknown_table(self, connector: Connector) -> None:
        with pytest.raises(ConnectorError) as exc:
            connector.describe_table("does_not_exist")
        assert exc.value.kind == ErrorKind.NOT_FOUND

    def test_sample_is_bounded(self, connector: Connector) -> None:
        result = connector.sample_data(TABLE, limit=2)
        assert result.row_count == len(result.rows) == 2
        assert [c.name for c in result.columns]

    def test_rows_are_bounded_and_flagged(self, connector: Connector) -> None:
        result = connector.execute_query(f"SELECT * FROM {TABLE}", max_rows=1)
        assert len(result.rows) == 1
        assert result.truncated is True

    def test_not_truncated_when_under_cap(self, connector: Connector) -> None:
        result = connector.execute_query(f"SELECT * FROM {TABLE}", max_rows=100)
        assert result.truncated is False
        assert result.row_count == len(result.rows) >= 3

    def test_row_cap_never_exceeds_capability(self, connector: Connector) -> None:
        result = connector.execute_query(f"SELECT * FROM {TABLE}", max_rows=10**9)
        assert len(result.rows) <= connector.capabilities.max_rows

    @pytest.mark.parametrize(
        "sql",
        [
            f"DROP TABLE {TABLE}",
            f"INSERT INTO {TABLE} VALUES (1, 'x')",
            f"DELETE FROM {TABLE}",
            "INSERT OVERWRITE DIRECTORY '/tmp/dw_out' SELECT 1",
            "SET spark.sql.shuffle.partitions=1",
            f"SELECT 1; SELECT * FROM {TABLE}",
            "SELECT * FROM parquet.`/etc/hosts`",
        ],
    )
    def test_rejects_non_select(self, connector: Connector, sql: str) -> None:
        with pytest.raises(ConnectorError) as exc:
            connector.execute_query(sql)
        assert exc.value.kind == ErrorKind.READ_ONLY_VIOLATION
        # Still usable and unchanged afterwards.
        assert connector.execute_query(f"SELECT * FROM {TABLE}").row_count >= 3

    def test_error_shape_invalid_query(self, connector: Connector) -> None:
        with pytest.raises(ConnectorError) as exc:
            connector.execute_query("SELECT FROM WHERE")
        assert exc.value.kind in {ErrorKind.INVALID_QUERY}
        assert exc.value.info.message

    def test_error_shape_unknown_column(self, connector: Connector) -> None:
        with pytest.raises(ConnectorError) as exc:
            connector.execute_query(f"SELECT nope FROM {TABLE}")
        assert exc.value.kind == ErrorKind.INVALID_QUERY
        assert isinstance(exc.value.info.retryable, bool)

    def test_cancel_unknown_query_is_false(self, connector: Connector) -> None:
        assert connector.cancel_query("no-such-query") is False

    def test_profile(self, connector: Connector) -> None:
        profile = connector.profile_data(TABLE)
        assert profile.row_count >= 3
        assert {c.name for c in profile.columns} >= {"order_id", "status"}

    def test_explain_when_supported(self, connector: Connector) -> None:
        if not connector.capabilities.supports_dry_run:
            pytest.skip("dry run not supported")
        assert connector.explain_query(f"SELECT * FROM {TABLE}").plan
