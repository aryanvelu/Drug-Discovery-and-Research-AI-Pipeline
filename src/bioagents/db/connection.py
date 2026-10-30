"""Postgres connection helper: one place that builds a psycopg connection with pgvector support."""
from __future__ import annotations

import logging
from typing import Any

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


def connect(
    settings: Settings | None = None, dsn: str | None = None, statement_timeout_ms: int | None = 30000
) -> psycopg.Connection:
    """Open a connection (autocommit off, rows as dicts, pgvector adapters registered); `dsn` wins over settings.

    Gives up connecting after 10 s and cancels any statement running longer than `statement_timeout_ms`
    (None: no server-side limit).
    """
    if dsn is None:
        dsn = (settings or load_settings()).dsn()
    kwargs: dict[str, Any] = {"autocommit": False, "row_factory": dict_row, "connect_timeout": 10}
    if statement_timeout_ms is not None:
        kwargs["options"] = f"-c statement_timeout={int(statement_timeout_ms)}"
    conn = psycopg.connect(dsn, **kwargs)
    try:
        register_vector_types(conn)
    except Exception:
        conn.close()
        raise
    return conn
