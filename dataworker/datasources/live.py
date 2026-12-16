"""Live, read-only connections to a PostgreSQL or MySQL database.

Safety rules, enforced here and below the prompt:

* The role must be read-only. A superuser or a role holding any write privilege is refused with
  an explanation, because "read-only" is otherwise only a promise of the application.
  Every JDBC session also runs in a read-only transaction (``SparkJdbcConnector``).
* The password is stored encrypted (Fernet, key from ``DATASOURCES_SECRET_KEY``) and is never
  returned by the API. Without a key, live connections are refused.
* Host, database and user are validated against a strict alphabet (no URL injection) and the
  host can be limited to an allow-list (SSRF guard).
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, Literal

from cryptography.fernet import Fernet, InvalidToken
from pydantic import BaseModel, Field, SecretStr, field_validator

from dataworker.connectors.base import ConnectorError
from dataworker.connectors.jdbc import JdbcSource, SparkJdbcConnector
from dataworker.datasources.models import TableMeta
from dataworker.text2sql.linking import CatalogDescriptions, ColumnDesc, TableDesc

if TYPE_CHECKING:
    from pyspark.sql import SparkSession  # pyright: ignore[reportMissingImports]

_HOST = re.compile(r"^[A-Za-z0-9]([A-Za-z0-9.-]{0,251}[A-Za-z0-9])?$")
_NAME = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9_.-]{0,62}$")
_USER = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9_.@-]{0,63}$")
WRITE_PRIVILEGES = frozenset(
    {"INSERT", "UPDATE", "DELETE", "TRUNCATE", "DROP", "ALTER", "CREATE", "INDEX", "REFERENCES",
     "TRIGGER", "ALL PRIVILEGES", "SUPER", "FILE", "GRANT OPTION", "CREATE USER"}
)  # fmt: skip
DEFAULT_PORTS = {"postgresql": 5432, "mysql": 3306}


class LiveError(Exception):
    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


class LiveConnection(BaseModel):
    dialect: Literal["postgresql", "mysql"]
    host: str
    port: int | None = Field(default=None, ge=1, le=65535)
    database: str
    user: str
    password: SecretStr
    schema_name: str | None = None  # PostgreSQL schema; default "public" (MySQL: the database)

    @field_validator("host")
    @classmethod
    def _host(cls, v: str) -> str:
        if not _HOST.fullmatch(v):
            raise ValueError("host may contain only letters, digits, dots and hyphens")
        return v

    @field_validator("database", "schema_name")
    @classmethod
    def _name(cls, v: str | None) -> str | None:
        if v is not None and not _NAME.fullmatch(v):
            raise ValueError("invalid name")
        return v

    @field_validator("user")
    @classmethod
    def _user(cls, v: str) -> str:
        if not _USER.fullmatch(v):
            raise ValueError("invalid user name")
        return v

    def jdbc_source(self) -> JdbcSource:
        port = self.port or DEFAULT_PORTS[self.dialect]
        schema = self.schema_name or (self.database if self.dialect == "mysql" else "public")
        return JdbcSource(
            url=f"jdbc:{self.dialect}://{self.host}:{port}/{self.database}",
            user=self.user,
            password=self.password,
            schema_name=schema,
            dialect=self.dialect,
        )


class SecretBox:
    """Encrypts the stored password. ``key`` is a urlsafe-base64 Fernet key."""

    def __init__(self, key: str) -> None:
        try:
            self._f = Fernet(key.encode())
        except (ValueError, TypeError) as exc:
            raise LiveError("bad_secret_key", "DATASOURCES_SECRET_KEY is not a Fernet key") from exc

    def seal(self, text: str) -> str:
        return self._f.encrypt(text.encode()).decode()

    def open(self, token: str) -> str:
        try:
            return self._f.decrypt(token.encode()).decode()
        except InvalidToken as exc:
            raise LiveError("bad_secret_key", "stored password cannot be decrypted") from exc


def check_host_allowed(host: str, allowed: list[str]) -> None:
    if allowed and host.lower() not in {h.lower() for h in allowed}:
        raise LiveError("host_not_allowed", "this host is not on the server's allow-list")


def write_privileges(connector: SparkJdbcConnector, src: JdbcSource) -> list[str]:
    """Write-capable privileges the connecting role holds (best effort, per dialect)."""
    reader = connector.reader  # the same read-only session options as every query
    if src.dialect == "postgresql":
        q = (
            "(SELECT CASE WHEN r.rolsuper THEN 'SUPERUSER' ELSE g.privilege_type END AS p "
            "FROM pg_roles r LEFT JOIN information_schema.role_table_grants g "
            "ON g.grantee = r.rolname AND g.table_schema = '" + src.schema_name + "' "
            "AND g.privilege_type IN ('INSERT','UPDATE','DELETE','TRUNCATE') "
            "WHERE r.rolname = current_user) AS t"
        )
    else:
        q = (
            "(SELECT privilege_type AS p FROM information_schema.user_privileges "
            "UNION ALL SELECT privilege_type FROM information_schema.schema_privileges "
            "WHERE table_schema = '" + src.schema_name + "') AS t"
        )
    rows = reader(q).load().collect()
    found = {str(r[0]).upper() for r in rows if r[0]}
    return sorted(found & (WRITE_PRIVILEGES | {"SUPERUSER"}))


def connect_and_describe(
    conn: LiveConnection, *, spark: SparkSession | None = None
) -> tuple[list[TableMeta], CatalogDescriptions]:
    """Open the connection, refuse a role that can write, and describe the schema."""
    src = conn.jdbc_source()
    try:
        connector = SparkJdbcConnector(src, spark=spark)
    except ValueError as exc:  # a schema or table name outside the safe alphabet
        raise LiveError("invalid_name", str(exc)) from exc
    try:
        try:
            writable = write_privileges(connector, src)
        except Exception as exc:
            raise LiveError("connection_failed", _safe(exc, conn)) from exc
        if writable:
            raise LiveError(
                "role_not_read_only",
                "this database role can write (" + ", ".join(writable) + "). "
                "Create a read-only role (SELECT only) and connect with that.",
            )
        try:
            names = connector.list_tables()
            tables: list[TableMeta] = []
            descs: dict[str, TableDesc] = {}
            for name in names:
                cols = connector.describe_table(name).columns
                tables.append(TableMeta(name=name, rows=None, columns=[c.name for c in cols]))
                descs[name] = TableDesc(
                    columns={c.name: ColumnDesc(type=c.data_type) for c in cols}
                )
        except ConnectorError as exc:
            raise LiveError("connection_failed", _safe(exc, conn)) from exc
        if not tables:
            raise LiveError("no_tables", "the database has no readable tables in that schema")
        return tables, CatalogDescriptions(dataset=f"{conn.dialect} database", tables=descs)
    finally:
        connector.close()


def _safe(exc: BaseException, conn: LiveConnection) -> str:
    text = str(exc).splitlines()[0][:300] if str(exc) else exc.__class__.__name__
    return text.replace(conn.password.get_secret_value(), "***")
