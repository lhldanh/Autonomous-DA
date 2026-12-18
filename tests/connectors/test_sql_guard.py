import pytest

from dataworker.connectors import ConnectorError, ErrorKind, validate_select_only

OK = [
    "SELECT 1",
    "select * from orders limit 5;",
    "-- comment\nSELECT a, count(*) FROM orders GROUP BY a",
    "WITH x AS (SELECT * FROM orders) SELECT * FROM x",
    "(SELECT a FROM orders) UNION ALL (SELECT a FROM customers)",
    "SELECT * FROM orders o JOIN customers c ON o.cid = c.id "
    "WHERE o.a IN (SELECT a FROM customers)",
    "SELECT * FROM range(10)",
    "SELECT * FROM orders LATERAL VIEW explode(tags) t AS tag",
    "SELECT /*+ BROADCAST(c) */ * FROM orders o JOIN customers c ON o.cid = c.id",
    "FROM orders SELECT a",
]

REJECTED = [
    "INSERT INTO orders VALUES (1)",
    "INSERT OVERWRITE DIRECTORY '/tmp/out' SELECT * FROM orders",
    "INSERT OVERWRITE TABLE orders SELECT * FROM customers",
    "CREATE TABLE t AS SELECT 1",
    "CREATE OR REPLACE TEMP VIEW v AS SELECT 1",
    "CREATE FUNCTION f AS 'com.example.F'",
    "DROP TABLE orders",
    "ALTER TABLE orders ADD COLUMNS (x int)",
    "TRUNCATE TABLE orders",
    "DELETE FROM orders",
    "UPDATE orders SET a = 1",
    "MERGE INTO orders USING customers ON 1=1 WHEN MATCHED THEN DELETE",
    "ADD JAR /tmp/evil.jar",
    "SET spark.sql.shuffle.partitions=1",
    "USE other_db",
    "CACHE TABLE orders",
    "REFRESH TABLE orders",
    "EXPLAIN SELECT 1",
    "SELECT 1; SELECT 2",
    "SELECT 1; DROP TABLE orders",
    "SELECT * INTO new_t FROM orders",
    "SELECT * FROM parquet.`/data/secret`",
    "SELECT * FROM csv.`/data/secret.csv`",
    "SELECT * FROM delta.`s3://bucket/x`",
    "SELECT * FROM `/etc/passwd`",
    "SELECT * FROM orders o JOIN parquet.`/x` p ON 1=1",
    "SELECT * FROM orders WHERE a IN (SELECT a FROM json.`/x`)",
    "SELECT * FROM read_files('/data')",
    "SELECT reflect('java.lang.System', 'exit', 1)",
    "SELECT java_method('java.lang.Runtime', 'getRuntime')",
]


@pytest.mark.parametrize("sql", OK)
def test_allows_select(sql: str) -> None:
    assert validate_select_only(sql, allowed_tables={"orders", "customers"})


@pytest.mark.parametrize("sql", REJECTED)
def test_rejects_non_select(sql: str) -> None:
    with pytest.raises(ConnectorError) as exc:
        validate_select_only(sql, allowed_tables={"orders", "customers"})
    assert exc.value.kind == ErrorKind.READ_ONLY_VIOLATION


def test_unknown_and_qualified_tables_rejected_when_allowlist_given() -> None:
    for sql in ("SELECT * FROM secrets", "SELECT * FROM other.orders", "SELECT * FROM a.b.orders"):
        with pytest.raises(ConnectorError) as exc:
            validate_select_only(sql, allowed_tables={"orders"})
        assert exc.value.kind == ErrorKind.READ_ONLY_VIOLATION
    assert validate_select_only("SELECT * FROM Orders", allowed_tables={"orders"})


def test_empty_is_invalid_query() -> None:
    for sql in ("", "   ", ";"):
        with pytest.raises(ConnectorError) as exc:
            validate_select_only(sql)
        assert exc.value.kind == ErrorKind.INVALID_QUERY


def test_without_allowlist_tables_are_not_checked() -> None:
    assert validate_select_only("SELECT * FROM anything")


def test_guard_errors_list_known_tables_and_point_to_describe_schema() -> None:
    allowed = {"orders", "customers"}
    for sql, needle in [
        ("SHOW TABLES", "describe_schema"),
        ("SELECT * FROM information_schema.tables", "describe_schema"),
        ("SELECT * FROM product_category_name_translation", "known tables: customers, orders"),
    ]:
        with pytest.raises(Exception, match=needle):
            validate_select_only(sql, allowed_tables=allowed)
