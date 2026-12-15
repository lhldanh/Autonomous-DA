-- Local-dev roles for the Compose database (runs once via /docker-entrypoint-initdb.d).
-- Passwords are throwaway local defaults, never reuse them outside Compose.
-- On an existing volume initdb does not re-run: apply by hand with
--   psql -U dataworker -d dataworker -f infra/sql/00_roles.sql
-- Minimal on purpose; ticket ADA-13 may extend it.

DO $$
BEGIN
    IF NOT EXISTS (SELECT FROM pg_roles WHERE rolname = 'app_rw') THEN
        CREATE ROLE app_rw LOGIN PASSWORD 'app_rw';
    END IF;
    IF NOT EXISTS (SELECT FROM pg_roles WHERE rolname = 'analyst_ro') THEN
        CREATE ROLE analyst_ro LOGIN PASSWORD 'analyst_ro';
    END IF;
END
$$;

-- Defence in depth: analyst_ro sessions are read-only even if a grant slips.
ALTER ROLE analyst_ro SET default_transaction_read_only = on;

-- app_rw: read/write application metadata in schema "app".
CREATE SCHEMA IF NOT EXISTS app AUTHORIZATION app_rw;

-- analyst_ro: SELECT only, and only on schema olist.
CREATE SCHEMA IF NOT EXISTS olist;
GRANT USAGE ON SCHEMA olist TO analyst_ro;
GRANT SELECT ON ALL TABLES IN SCHEMA olist TO analyst_ro;
ALTER DEFAULT PRIVILEGES IN SCHEMA olist GRANT SELECT ON TABLES TO analyst_ro;
