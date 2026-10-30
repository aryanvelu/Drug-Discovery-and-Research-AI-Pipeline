"""Postgres connection helper: one place that builds a psycopg connection with pgvector support."""
from __future__ import annotations

import logging

import psycopg
from pgvector.psycopg import register_vector
from psycopg.rows import dict_row

from bioagents.config import Settings, load_settings

logger = logging.getLogger(__name__)


def register_vector_types(conn: psycopg.Connection) -> bool:
    """Register pgvector adapters on `conn`; return False if the `vector` extension is not installed yet."""
    try:
        register_vector(conn)
    except psycopg.ProgrammingError:
        # Fresh database: the extension is created by migration 0001, which re-registers afterwards.
        logger.info("pgvector type not found in database; adapters not registered yet")
        conn.rollback()
        return False
    conn.commit()  # end the implicit transaction opened by the type lookup
    return True


def connect(settings: Settings | None = None, dsn: str | None = None) -> psycopg.Connection:
    """Open a connection (autocommit off, rows as dicts, pgvector adapters registered); `dsn` wins over settings."""
    if dsn is None:
        dsn = (settings or load_settings()).dsn()
    conn = psycopg.connect(dsn, autocommit=False, row_factory=dict_row)
    try:
        register_vector_types(conn)
    except Exception:
        conn.close()
        raise
    return conn
