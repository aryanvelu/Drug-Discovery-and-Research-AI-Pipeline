"""Minimal SQL migration runner: applies NNNN_description.sql files in name order, once each."""
from __future__ import annotations

import logging
from pathlib import Path

import psycopg

from bioagents.db.connection import register_vector_types

logger = logging.getLogger(__name__)

# Resolved from this file so it works from any working directory.
DEFAULT_MIGRATIONS_DIR = Path(__file__).resolve().parent / "migrations"

_CREATE_BOOKKEEPING = (
    "CREATE TABLE IF NOT EXISTS schema_migrations ("
    "version TEXT PRIMARY KEY, applied_at TIMESTAMPTZ NOT NULL DEFAULT now())"
)


def applied_versions(conn: psycopg.Connection) -> list[str]:
    """Return the versions recorded in schema_migrations in name order (empty if the table does not exist)."""
    exists = conn.execute("SELECT to_regclass('schema_migrations') AS t").fetchone()
    if exists is None or exists["t"] is None:
        return []
    rows = conn.execute("SELECT version FROM schema_migrations ORDER BY version").fetchall()
    return [row["version"] for row in rows]


def apply_migrations(conn: psycopg.Connection, directory: Path | None = None) -> list[str]:
    """Apply every not-yet-applied *.sql file in order, one transaction each; return the versions applied now."""
    migrations_dir = Path(directory) if directory is not None else DEFAULT_MIGRATIONS_DIR
    if not migrations_dir.is_dir():
        raise FileNotFoundError(f"migrations directory not found: {migrations_dir}")

    conn.execute(_CREATE_BOOKKEEPING)
    conn.commit()  # also commits anything the caller had pending on this connection
    already = set(applied_versions(conn))
    conn.commit()

    newly_applied: list[str] = []
    for path in sorted(migrations_dir.glob("*.sql")):
        version = path.stem  # e.g. "0001_init"
        if version in already:
            continue
        sql_text = path.read_text(encoding="utf-8")
        try:
            # No parameters, so psycopg sends the whole file as one multi-statement query.
            conn.execute(sql_text)  # type: ignore[call-overload]
            conn.execute("INSERT INTO schema_migrations (version) VALUES (%s)", (version,))
            conn.commit()
        except Exception:
            conn.rollback()
            logger.exception("migration %s failed and was rolled back", version)
            raise
        logger.info("applied migration %s", version)
        newly_applied.append(version)

    if newly_applied:
        # The vector extension may have just been created; make sure this connection can use it.
        register_vector_types(conn)
    return newly_applied
