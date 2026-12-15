-- Fixture for the JDBC connector contract tests (run as a superuser, after infra/sql/00_roles.sql).
-- Local:  psql -h localhost -p 5433 -U dataworker -d dataworker -f tests/connectors/jdbc_fixture.sql
-- Then:   DW_TEST_JDBC_URL=jdbc:postgresql://localhost:5433/dataworker DW_TEST_JDBC_USER=analyst_ro \
--         DW_TEST_JDBC_PASSWORD=analyst_ro DW_TEST_JDBC_SCHEMA=dwtest uv run pytest -m integration
CREATE SCHEMA IF NOT EXISTS dwtest;
DROP TABLE IF EXISTS dwtest.orders;
CREATE TABLE dwtest.orders (order_id int PRIMARY KEY, status text);
INSERT INTO dwtest.orders VALUES (1, 'delivered'), (2, 'shipped'), (3, 'delivered'), (4, 'x');
GRANT USAGE ON SCHEMA dwtest TO analyst_ro;
GRANT SELECT ON dwtest.orders TO analyst_ro;
