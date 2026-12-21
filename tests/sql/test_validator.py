import pytest

from dataworker.sql import IssueCode, SchemaCatalog, validate_sql

CATALOG = SchemaCatalog(
    {
        "orders": ["order_id", "customer_id", "status", "price", "Purchased_At", "tags"],
        "customers": ["customer_id", "city", "state"],
    }
)

GOOD = [
    "SELECT 1",
    "SELECT order_id, status FROM orders",
    "SELECT * FROM orders",
    "SELECT o.order_id, c.city FROM orders o JOIN customers c ON o.customer_id = c.customer_id",
    "SELECT ORDER_ID FROM ORDERS",  # case folding
    "SELECT `Order_Id` FROM `orders`",  # quoted identifiers
    "SELECT purchased_at FROM orders",  # declared as Purchased_At
    "SELECT status, count(*) AS n FROM orders GROUP BY status ORDER BY n DESC",
    "SELECT status, count(*) AS n FROM orders GROUP BY status HAVING n > 1",
    "SELECT price * 2 AS p2 FROM orders WHERE p2 > 3",  # Spark lateral alias
    "WITH x AS (SELECT order_id AS oid, status FROM orders) SELECT oid, status FROM x",
    "WITH x AS (SELECT * FROM orders) SELECT x.status FROM x",
    "WITH a AS (SELECT * FROM orders), b AS (SELECT oid FROM (SELECT order_id AS oid FROM a) z) "
    "SELECT oid FROM b",
    "SELECT t.status FROM (SELECT status FROM orders) t",
    "SELECT * FROM (SELECT status FROM orders) t WHERE t.status = 'x'",
    "SELECT order_id FROM orders WHERE customer_id IN (SELECT customer_id FROM customers)",
    "SELECT order_id FROM orders o WHERE EXISTS "
    "(SELECT 1 FROM customers c WHERE c.customer_id = o.customer_id)",  # correlated
    "SELECT order_id FROM orders UNION ALL SELECT customer_id FROM customers",
    "(SELECT order_id FROM orders) UNION (SELECT customer_id FROM customers) ORDER BY 1",
    "SELECT * FROM orders LATERAL VIEW explode(tags) t AS tag WHERE tag = 'a'",
    "SELECT id FROM range(5)",
    "SELECT transform(tags, x -> x) FROM orders",  # lambda parameter is not a column
    "SELECT /*+ BROADCAST(c) */ o.order_id FROM orders o JOIN customers c USING (customer_id)",
    "SELECT order_id FROM orders;",
    "-- a comment\nSELECT order_id FROM orders /* trailing */",
    "SELECT 'a;b' AS s, order_id FROM orders",  # ';' inside a string literal
    "SELECT order_id FROM orders WHERE status = 'x; DROP TABLE orders'",
    "SELECT url_decode('a%20b') FROM orders",
]


@pytest.mark.parametrize("sql", GOOD)
def test_accepts(sql: str) -> None:
    res = validate_sql(sql, CATALOG)
    assert res.ok, res.error_text()
    assert res.normalized_sql


BAD: list[tuple[str, IssueCode]] = [
    ("", IssueCode.EMPTY),
    ("   ;  ", IssueCode.EMPTY),
    ("SELEC order_id FROM", IssueCode.PARSE_ERROR),
    ("SELECT 1; SELECT 2", IssueCode.MULTIPLE_STATEMENTS),
    ("SELECT order_id FROM orders; DROP TABLE orders", IssueCode.MULTIPLE_STATEMENTS),
    ("SELECT 1 /* ; */; DELETE FROM orders", IssueCode.MULTIPLE_STATEMENTS),
    ("SELECT 1 -- x\n; UPDATE orders SET status='x'", IssueCode.MULTIPLE_STATEMENTS),
    ("INSERT INTO orders VALUES (1)", IssueCode.NOT_SELECT),
    ("UPDATE orders SET status = 'x'", IssueCode.NOT_SELECT),
    ("DELETE FROM orders", IssueCode.NOT_SELECT),
    ("DROP TABLE orders", IssueCode.NOT_SELECT),
    ("CREATE TABLE t AS SELECT 1", IssueCode.NOT_SELECT),
    ("ALTER TABLE orders ADD COLUMNS (x int)", IssueCode.NOT_SELECT),
    ("TRUNCATE TABLE orders", IssueCode.NOT_SELECT),
    ("MERGE INTO orders USING customers ON 1=1 WHEN MATCHED THEN DELETE", IssueCode.NOT_SELECT),
    ("COPY orders TO '/tmp/x'", IssueCode.NOT_SELECT),
    ("SET spark.sql.shuffle.partitions=1", IssueCode.NOT_SELECT),
    ("CALL system.rollback('orders')", IssueCode.NOT_SELECT),
    ("USE other", IssueCode.NOT_SELECT),
    ("EXPLAIN SELECT 1", IssueCode.NOT_SELECT),
    ("ADD JAR /tmp/x.jar", IssueCode.NOT_SELECT),
    ("WITH d AS (SELECT 1) INSERT INTO orders SELECT * FROM d", IssueCode.NOT_SELECT),
    ("INSERT OVERWRITE DIRECTORY '/tmp/o' SELECT * FROM orders", IssueCode.NOT_SELECT),
    ("SELECT * INTO new_t FROM orders", IssueCode.FORBIDDEN_CONSTRUCT),
    ("SELECT * FROM parquet.`/data/x`", IssueCode.PATH_READ),
    ("SELECT * FROM `/etc/passwd`", IssueCode.PATH_READ),
    ("SELECT * FROM orders o JOIN csv.`/x.csv` c ON 1=1", IssueCode.PATH_READ),
    ("SELECT * FROM read_files('/data')", IssueCode.DENIED_FUNCTION),
    ("SELECT * FROM unknown_tvf(1)", IssueCode.TABLE_FUNCTION),
    ("SELECT reflect('java.lang.System', 'exit', 1)", IssueCode.DENIED_FUNCTION),
    ("SELECT REFLECT('a','b') FROM orders", IssueCode.DENIED_FUNCTION),
    ("SELECT java_method('a', 'b')", IssueCode.DENIED_FUNCTION),
    ("SELECT input_file_name() FROM orders", IssueCode.DENIED_FUNCTION),
    ("SELECT pg_read_file('/etc/passwd')", IssueCode.DENIED_FUNCTION),
    ("SELECT lo_import('/etc/passwd')", IssueCode.DENIED_FUNCTION),
    ("SELECT * FROM dblink('host=x', 'select 1') AS t(a int)", IssueCode.DENIED_FUNCTION),
    ("SELECT pg_sleep(100)", IssueCode.DENIED_FUNCTION),
    ("SELECT nextval('s')", IssueCode.DENIED_FUNCTION),
    ("SELECT query_to_xml('select * from secret', true, true, '')", IssueCode.DENIED_FUNCTION),
    ("SELECT 1 WHERE x IN (SELECT pg_sleep(1))", IssueCode.DENIED_FUNCTION),
    ("SELECT order_id FROM orders FOR UPDATE", IssueCode.FORBIDDEN_CONSTRUCT),
    ("SELECT * FROM secrets", IssueCode.UNKNOWN_TABLE),
    ("SELECT * FROM public.orders", IssueCode.QUALIFIED_TABLE),
    ("WITH x AS (SELECT * FROM nope) SELECT * FROM x", IssueCode.UNKNOWN_TABLE),
    ("SELECT order_id FROM orders WHERE a IN (SELECT a FROM nope)", IssueCode.UNKNOWN_TABLE),
    ("SELECT statu FROM orders", IssueCode.UNKNOWN_COLUMN),
    ("SELECT o.statu FROM orders o", IssueCode.UNKNOWN_COLUMN),
    ("SELECT orders.statu FROM orders", IssueCode.UNKNOWN_COLUMN),
    ("SELECT order_id FROM orders WHERE nope = 1", IssueCode.UNKNOWN_COLUMN),
    ("SELECT x.city FROM (SELECT status FROM orders) x", IssueCode.UNKNOWN_COLUMN),
    ("WITH x AS (SELECT status FROM orders) SELECT order_id FROM x", IssueCode.UNKNOWN_COLUMN),
    (
        "SELECT city FROM orders o JOIN customers c USING (customer_id) GROUP BY nope",
        IssueCode.UNKNOWN_COLUMN,
    ),
    ("SELECT order_id FROM orders UNION SELECT nope FROM customers", IssueCode.UNKNOWN_COLUMN),
    (
        "SELECT order_id FROM orders o WHERE EXISTS "
        "(SELECT 1 FROM customers c WHERE c.customer_id = o.nope)",
        IssueCode.UNKNOWN_COLUMN,
    ),
]


@pytest.mark.parametrize(("sql", "code"), BAD)
def test_rejects_with_code(sql: str, code: IssueCode) -> None:
    res = validate_sql(sql, CATALOG)
    assert not res.ok
    assert res.normalized_sql is None
    assert code in {e.code for e in res.errors}, res.errors


def test_unknown_column_lists_close_matches() -> None:
    res = validate_sql("SELECT statu, ordr_id FROM orders", CATALOG)
    assert {e.code for e in res.errors} == {IssueCode.UNKNOWN_COLUMN}
    hints = " ".join(e.hint or "" for e in res.errors)
    assert "status" in hints and "order_id" in hints
    assert "Available columns" in hints


def test_unknown_table_lists_close_matches() -> None:
    res = validate_sql("SELECT * FROM order", CATALOG)
    (err,) = res.errors
    assert err.code == IssueCode.UNKNOWN_TABLE
    assert "orders" in (err.hint or "")


def test_collects_multiple_errors_at_once() -> None:
    res = validate_sql("SELECT nope FROM orders WHERE pg_sleep(1) IS NULL", CATALOG)
    assert {e.code for e in res.errors} == {IssueCode.UNKNOWN_COLUMN, IssueCode.DENIED_FUNCTION}


def test_cte_shadowing_does_not_hide_unknown_columns() -> None:
    res = validate_sql("WITH orders AS (SELECT 1 AS z) SELECT status FROM orders", CATALOG)
    assert not res.ok


def test_cte_write_attempt_is_rejected() -> None:
    res = validate_sql("WITH x AS (DELETE FROM orders RETURNING *) SELECT * FROM x", CATALOG)
    assert not res.ok


def test_references_reported() -> None:
    res = validate_sql(
        "WITH x AS (SELECT * FROM orders) "
        "SELECT x.status, c.city FROM x JOIN customers c ON x.customer_id = c.customer_id",
        CATALOG,
    )
    assert res.ok
    assert res.tables == ["customers", "orders"]
    assert "customers.city" in res.columns
    assert "customers.customer_id" in res.columns


def test_declared_spelling_in_reported_columns() -> None:
    res = validate_sql("SELECT purchased_at FROM orders", CATALOG)
    assert res.columns == ["orders.Purchased_At"]


def test_semicolon_in_string_is_not_a_second_statement() -> None:
    res = validate_sql("SELECT 'a; DROP TABLE orders' AS s", CATALOG)
    assert res.ok


# -- LIMIT -------------------------------------------------------------------------------
LIMIT_CASES = [
    ("SELECT order_id FROM orders", "SELECT order_id FROM orders LIMIT 100", True),
    ("SELECT order_id FROM orders LIMIT 5", "SELECT order_id FROM orders LIMIT 5", False),
    ("SELECT order_id FROM orders LIMIT 100", "SELECT order_id FROM orders LIMIT 100", False),
    ("SELECT order_id FROM orders LIMIT 5000", "SELECT order_id FROM orders LIMIT 100", True),
    ("SELECT count(*) AS n FROM orders", "SELECT COUNT(*) AS n FROM orders LIMIT 100", True),
    (
        "SELECT order_id FROM orders ORDER BY order_id",
        "SELECT order_id FROM orders ORDER BY order_id LIMIT 100",
        True,
    ),
    (
        "SELECT order_id FROM orders UNION ALL SELECT customer_id FROM customers",
        "SELECT order_id FROM orders UNION ALL SELECT customer_id FROM customers LIMIT 100",
        True,
    ),
    (
        "SELECT order_id FROM orders UNION ALL (SELECT customer_id FROM customers LIMIT 5)",
        "SELECT order_id FROM orders UNION ALL (SELECT customer_id FROM customers LIMIT 5) "
        "LIMIT 100",
        True,
    ),
]


@pytest.mark.parametrize(("sql", "expected", "changed"), LIMIT_CASES)
def test_enforce_limit(sql: str, expected: str, changed: bool) -> None:
    res = validate_sql(sql, CATALOG, enforce_limit=100)
    assert res.ok, res.error_text()
    assert res.normalized_sql == expected
    assert res.limit_added_or_lowered is changed
    assert res.limit == 100


def test_inner_limit_does_not_satisfy_outer_limit() -> None:
    res = validate_sql(
        "SELECT * FROM (SELECT order_id FROM orders LIMIT 5) t", CATALOG, enforce_limit=100
    )
    assert res.normalized_sql is not None
    assert res.normalized_sql.endswith("LIMIT 100")


def test_non_literal_limit_is_replaced() -> None:
    res = validate_sql("SELECT order_id FROM orders LIMIT 10 + 5000000", CATALOG, enforce_limit=100)
    assert res.ok
    assert res.normalized_sql is not None
    assert res.normalized_sql.endswith("LIMIT 100")


def test_parenthesised_root_is_wrapped() -> None:
    res = validate_sql("(SELECT order_id FROM orders) LIMIT 5000", CATALOG, enforce_limit=100)
    assert res.ok
    assert res.normalized_sql is not None
    assert res.normalized_sql.rstrip().endswith("LIMIT 100")


def test_no_limit_enforced_by_default() -> None:
    res = validate_sql("SELECT order_id FROM orders", CATALOG)
    assert res.normalized_sql == "SELECT order_id FROM orders"
    assert res.limit is None


def test_enforce_limit_must_be_positive() -> None:
    with pytest.raises(ValueError):
        validate_sql("SELECT 1", CATALOG, enforce_limit=0)


def test_normalized_sql_revalidates_and_is_idempotent() -> None:
    first = validate_sql("select order_id from orders", CATALOG, enforce_limit=10)
    assert first.normalized_sql
    second = validate_sql(first.normalized_sql, CATALOG, enforce_limit=10)
    assert second.normalized_sql == first.normalized_sql
    assert not second.limit_added_or_lowered


@pytest.mark.parametrize(
    ("sql", "code"),
    [
        ("SHOW TABLES", IssueCode.NOT_SELECT),
        ("DESCRIBE orders", IssueCode.NOT_SELECT),
        ("SELECT * FROM information_schema.tables", IssueCode.QUALIFIED_TABLE),
        ("SELECT * FROM product_category_name_translation", IssueCode.UNKNOWN_TABLE),
    ],
)
def test_rejections_name_the_tables_and_describe_schema(sql: str, code: IssueCode) -> None:
    res = validate_sql(sql, CATALOG)
    assert not res.ok and res.errors[0].code is code
    text = res.error_text()
    assert "customers" in text and "orders" in text, text
    assert "describe_schema" in text or code is IssueCode.UNKNOWN_TABLE, text
