"""Test helpers for bioagents.db: an in-memory fake connection and small SQL insert helpers."""
from __future__ import annotations

import copy
from typing import Any


class FakeCursor:
    def __init__(self, rows: list[dict[str, Any]]) -> None:
        self._rows = rows

    def fetchone(self) -> dict[str, Any] | None:
        return self._rows[0] if self._rows else None

    def fetchall(self) -> list[dict[str, Any]]:
        return list(self._rows)


class FakeConnection:
    """In-memory stand-in for the psycopg connection that `apply_migrations` uses.

    It understands only the statements the runner issues. Everything else is treated as "migration SQL".
    Transactions are modelled: changes are pending until `commit()` and dropped by `rollback()`.

    - Migration SQL containing the text BOOM raises RuntimeError (a migration that fails).
    - `fail_insert_for` makes the bookkeeping INSERT fail for that version (fails after the SQL ran).
    """

    def __init__(
        self,
        applied: list[str] | None = None,
        table_exists: bool | None = None,
        fail_insert_for: str | None = None,
    ) -> None:
        exists = bool(applied) if table_exists is None else table_exists
        self._committed: dict[str, Any] = {"table": exists, "versions": list(applied or []), "effects": []}
        self._pending: dict[str, Any] | None = None
        self.fail_insert_for = fail_insert_for
        self.statements: list[str] = []   # every SQL text executed, in order
        self.events: list[str] = []       # "commit" / "rollback", in order

    # -- transaction model -------------------------------------------------
    def _txn(self) -> dict[str, Any]:
        if self._pending is None:
            self._pending = copy.deepcopy(self._committed)
        return self._pending

    def commit(self) -> None:
        self.events.append("commit")
        if self._pending is not None:
            self._committed = self._pending
            self._pending = None

    def rollback(self) -> None:
        self.events.append("rollback")
        self._pending = None

    # -- what tests inspect ------------------------------------------------
    @property
    def committed_versions(self) -> list[str]:
        return list(self._committed["versions"])

    @property
    def committed_effects(self) -> list[str]:
        return list(self._committed["effects"])

    @property
    def has_open_transaction(self) -> bool:
        return self._pending is not None

    # -- the connection API used by the runner -----------------------------
    def execute(self, sql: Any, params: Any = None) -> FakeCursor:
        text = str(sql).strip()
        self.statements.append(text)
        st = self._txn()
        if text.startswith("CREATE TABLE IF NOT EXISTS schema_migrations"):
            st["table"] = True
            return FakeCursor([])
        if text.startswith("SELECT to_regclass"):
            return FakeCursor([{"t": "schema_migrations" if st["table"] else None}])
        if text.startswith("SELECT version FROM schema_migrations"):
            if not st["table"]:
                raise RuntimeError("relation schema_migrations does not exist")
            return FakeCursor([{"version": v} for v in sorted(st["versions"])])
        if text.startswith("INSERT INTO schema_migrations"):
            version = params[0]
            if not st["table"]:
                raise RuntimeError("relation schema_migrations does not exist")
            if version == self.fail_insert_for:
                raise RuntimeError(f"bookkeeping insert failed for {version}")
            if version in st["versions"]:
                raise RuntimeError(f"duplicate key: {version}")
            st["versions"].append(version)
            return FakeCursor([])
        # Anything else is migration SQL.
        if "BOOM" in text:
            raise RuntimeError("migration failed: BOOM")
        st["effects"].append(text)
        return FakeCursor([])


class FakePsycopgConnection:
    """Stand-in for the object returned by psycopg.connect, used for bioagents.db.connection tests."""

    def __init__(self) -> None:
        self.events: list[str] = []
        self.closed = False

    def commit(self) -> None:
        self.events.append("commit")

    def rollback(self) -> None:
        self.events.append("rollback")

    def close(self) -> None:
        self.closed = True


# --- SQL helpers for the Postgres tests -------------------------------------------------------

def insert_document(conn: Any, pmid: str | None = "1001", pmcid: str | None = None, pub_year: int = 2022,
                    source: str = "pubmed", title: str = "A title") -> int:
    row = conn.execute(
        "INSERT INTO documents (source, pmid, pmcid, title, pub_year) VALUES (%s, %s, %s, %s, %s) RETURNING id",
        (source, pmid, pmcid, title, pub_year),
    ).fetchone()
    return row["id"]


def insert_chunk(conn: Any, document_id: int, chunk_index: int = 0, evidence_tier: str = "literature",
                 text: str = "some chunk text", embedding: Any = None) -> int:
    row = conn.execute(
        "INSERT INTO chunks (document_id, chunk_index, section, text, evidence_tier, embedding) "
        "VALUES (%s, %s, 'abstract', %s, %s, %s) RETURNING id",
        (document_id, chunk_index, text, evidence_tier, embedding),
    ).fetchone()
    return row["id"]


def insert_run(conn: Any, status: str | None = None) -> str:
    if status is None:
        row = conn.execute("INSERT INTO runs (agent, model) VALUES ('a', 'm') RETURNING id").fetchone()
    else:
        row = conn.execute(
            "INSERT INTO runs (agent, model, status) VALUES ('a', 'm', %s) RETURNING id", (status,)
        ).fetchone()
    return str(row["id"])


def count(conn: Any, table: str, where: str = "TRUE", params: tuple[Any, ...] = ()) -> int:
    # `table` and `where` are test-controlled literals, never user input.
    return conn.execute(f"SELECT count(*) AS n FROM {table} WHERE {where}", params).fetchone()["n"]  # noqa: S608
