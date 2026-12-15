from __future__ import annotations

from sqlalchemy import Engine, create_engine
from sqlalchemy.orm import Session, sessionmaker

from dataworker.config import get_settings


def make_engine(url: str | None = None) -> Engine:
    """Sync engine for `Settings.database_url` (psycopg 3), or an explicit URL."""
    return create_engine(url or get_settings().database_url, pool_pre_ping=True)


def make_session_factory(engine: Engine | None = None) -> sessionmaker[Session]:
    return sessionmaker(engine or make_engine(), expire_on_commit=False)
