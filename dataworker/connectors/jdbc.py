"""PostgreSQL connector through Spark JDBC (ADA-31).

Security model (document, then enforce below the prompt):
- Connect with a dedicated read-only role: ``GRANT CONNECT``, ``USAGE`` on the schema and
  ``SELECT`` on the needed tables only; no ``INSERT/UPDATE/DELETE/CREATE`` and not a superuser.
- As defense in depth every JDBC session runs ``SET default_transaction_read_only = on``.
- The password is a ``SecretStr`` read from the environment and is only handed to Spark as a
  reader option; error messages are redacted. It never reaches results or agent context.
- Each table is registered as a Spark temp view; Spark pushes filters (and, where supported,
  aggregates and limits) down to Postgres, so only needed rows cross the wire.
- The JDBC driver comes from ``spark.jars.packages`` or ``spark.jars`` (see ``SparkSettings``).
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, Literal

from pydantic import BaseModel, Field, SecretStr

from dataworker.connectors.base import ConnectorCapabilities, ConnectorError
from dataworker.connectors.spark_base import SparkConnectorBase
from dataworker.connectors.spark_session import DEFAULT_POOL

if TYPE_CHECKING:
    from pyspark.sql import SparkSession  # pyright: ignore[reportMissingImports]

_IDENT = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


class JdbcSource(BaseModel):
    url: str  # e.g. jdbc:postgresql://localhost:5432/olist (no credentials in the URL)
    user: str
    password: SecretStr
    schema_name: str = "public"
    tables: list[str] | None = None  # None: discover via information_schema
    dialect: Literal["postgresql", "mysql"] = "postgresql"
    driver: str | None = None  # default by dialect
    fetch_size: int = 10_000
    query_timeout_s: int = 120  # driver-side statement timeout, on top of job-group timeout
    extra_options: dict[str, str] = Field(default_factory=dict)


_DRIVERS = {"postgresql": "org.postgresql.Driver", "mysql": "com.mysql.cj.jdbc.Driver"}
# every JDBC session is read-only below the prompt, whatever the role may be allowed to do
_READ_ONLY_INIT = {
    "postgresql": "SET default_transaction_read_only = on",
    "mysql": "SET SESSION TRANSACTION READ ONLY",
}


class SparkJdbcConnector(SparkConnectorBase):
    _capabilities = ConnectorCapabilities(
        kind="jdbc",
        supports_dry_run=True,  # EXPLAIN of the Spark plan; pushed-down SQL is visible in it
        supports_cancellation=True,
        max_rows=10_000,
        supports_partition_stats=False,
        read_only=True,
    )

    def __init__(
        self,
        source: JdbcSource,
        *,
        pool: str = DEFAULT_POOL,
        spark: SparkSession | None = None,
    ) -> None:
        super().__init__(pool=pool, spark=spark)
        if not _IDENT.match(source.schema_name):
            raise ValueError("invalid schema name")
        for t in source.tables or []:
            if not _IDENT.match(t):
                raise ValueError(f"invalid table name {t!r}")
        self._source = source
        self._registered = False

    def reader(self, dbtable: str):
        s = self._source
        reader = (
            self.spark.read.format("jdbc")
            .option("url", s.url)
            .option("dbtable", dbtable)
            .option("user", s.user)
            .option("password", s.password.get_secret_value())
            .option("driver", s.driver or _DRIVERS[s.dialect])
            .option("fetchsize", str(s.fetch_size))
            .option("queryTimeout", str(s.query_timeout_s))
            .option("pushDownPredicate", "true")
            .option("pushDownAggregate", "true")
            .option("pushDownLimit", "true")
            .option("sessionInitStatement", _READ_ONLY_INIT[s.dialect])
        )
        return reader.options(**s.extra_options)

    def _discover(self) -> list[str]:
        q = (
            "(SELECT table_name FROM information_schema.tables "
            f"WHERE table_schema = '{self._source.schema_name}' "
            "AND table_type IN ('BASE TABLE', 'VIEW')) AS t"
        )
        rows = self.reader(q).load().collect()
        return sorted(r[0] for r in rows if _IDENT.match(r[0]))

    def _ensure_ready(self) -> None:
        if self._registered:
            return
        try:
            tables = self._source.tables or self._discover()
            for t in tables:
                df = self.reader(f"{self._source.schema_name}.{t}").load()
                self._register(t, df)
        except ConnectorError:
            raise
        except Exception as exc:
            raise self._map_error(exc) from exc
        self._registered = True

    def list_tables(self) -> list[str]:
        self._ensure_ready()
        return sorted(self._tables)
