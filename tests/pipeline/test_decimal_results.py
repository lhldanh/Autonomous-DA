"""DECIMAL results (string cells + `decimal(p,s)` types at the connector boundary) end to end."""

from __future__ import annotations

from typing import Any

import polars as pl
import pytest

from dataworker.connectors import QueryResult
from dataworker.connectors.base import ColumnInfo
from dataworker.execution import LocalArtifactStore
from dataworker.pipeline import build_pipeline
from tests.pipeline.conftest import RUN_ID
from tests.pipeline.fakes import SqliteConnector, new_model, plan_reply, sql_reply

OBJECTIVE = "How much does each order status bring in?"
SQL = (
    "SELECT status, ROUND(SUM(amount), 2) AS total FROM orders GROUP BY status ORDER BY total DESC"
)


class DecimalConnector(SqliteConnector):
    """Sqlite whose float columns come back like Spark DECIMAL: a string cell, `decimal(p,s)`."""

    decl = "decimal(38,2)"

    def execute_query(self, sql: str, **kw: Any) -> QueryResult:
        res = super().execute_query(sql, **kw)
        idx = [i for i, c in enumerate(res.columns) if c.data_type == "double"]
        cols = [
            ColumnInfo(name=c.name, data_type=self.decl if i in idx else c.data_type)
            for i, c in enumerate(res.columns)
        ]
        rows = [[f"{v:.2f}" if i in idx else v for i, v in enumerate(r)] for r in res.rows]
        return res.model_copy(update={"columns": cols, "rows": rows})


@pytest.mark.parametrize("decl", ["decimal(38,2)", "decimal(12,2)"])
def test_decimal_results_pass_verification_and_show_numbers(tmp_path, decl):
    connector = DecimalConnector()
    connector.decl = decl
    store = LocalArtifactStore(tmp_path / "artifacts")
    model = new_model(
        plan=[plan_reply(("s1", "Total order amount per status", []))],
        generate=[sql_reply(SQL)],
    )
    pipe = build_pipeline(
        run_id=RUN_ID,
        connector=connector,
        chat_model_factory=lambda _c: model,
        artifact_store=store,
    )

    result = pipe.run(OBJECTIVE)

    assert result.status == "succeeded" and result.report_kind == "full"
    report = result.report or ""
    assert "| status | total |" in report
    assert "delivered" in report and "400" in report  # 120 + 80 + 200

    # the artifact is typed (not a string column) and keeps the declared type in its summary
    tree = pipe.plan_repo.get_current(RUN_ID)
    assert tree is not None
    aid = next(a for s in tree.steps for a in s.artifact_ids)
    total = store.read_table(aid)["total"]
    assert total.dtype == (pl.Decimal(38, 2) if decl == "decimal(38,2)" else pl.Float64)
    assert sorted(total.cast(pl.Float64).to_list()) == pytest.approx([10.0, 45.5, 400.0])
