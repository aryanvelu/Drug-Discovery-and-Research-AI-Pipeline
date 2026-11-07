"""Test helpers for bioagents.retrieval: a recording fake Postgres connection and small builders.

Nothing here touches the network or a database. The fake connection understands only what the
retrieval code uses: `cursor()` as a context manager with `execute`, `fetchall`, `fetchone`, and `close`.
"""
from __future__ import annotations

from collections.abc import Callable
from typing import Any

from bioagents.retrieval.search import RetrievedChunk

Responder = Callable[[str, Any], list[dict[str, Any]]]


def make_row(chunk_id: int = 1, **overrides: Any) -> dict[str, Any]:
    """A database row shaped like the retrieval SELECT results (what psycopg's dict_row would give)."""
    row: dict[str, Any] = {
        "chunk_id": chunk_id,
        "document_id": 100 + chunk_id,
        "text": f"Text of chunk {chunk_id}.",
        "section": "abstract",
        "evidence_tier": "literature",
        # Above the default relevance floor (DEFAULT_RETRIEVAL_MIN_SCORE, 0.68 since contract 18.43 item 1), so a
        # test that does not care about the score is not silently emptied by the floor. Floor tests set it.
        "score": 0.8,
        "title": f"Paper {chunk_id}",
        "pmid": str(30000000 + chunk_id),
        "pmcid": None,
        "doi": f"10.1000/test.{chunk_id}",
        "pub_year": 2023,
        "journal": "Journal of Tests",
    }
    row.update(overrides)
    return row


def make_chunk(chunk_id: int = 1, **overrides: Any) -> RetrievedChunk:
    """A RetrievedChunk with sensible defaults."""
    return RetrievedChunk.model_validate(make_row(chunk_id, **overrides))


class FakeCursor:
    def __init__(self, conn: FakeConnection) -> None:
        self._conn = conn
        self._rows: list[dict[str, Any]] = []

    def __enter__(self) -> FakeCursor:
        return self

    def __exit__(self, *exc: object) -> None:
        return None

    def execute(self, sql: str, params: Any = None) -> None:
        self._conn.executed.append((sql, params))
        if self._conn.execute_error is not None:
            raise self._conn.execute_error
        self._rows = list(self._conn.responder(sql, params))

    def fetchall(self) -> list[dict[str, Any]]:
        return list(self._rows)

    def fetchone(self) -> dict[str, Any] | None:
        return self._rows[0] if self._rows else None


class FakeConnection:
    """Records every statement and parameter set; answers through `responder(sql, params) -> rows`."""

    def __init__(
        self,
        responder: Responder | None = None,
        execute_error: BaseException | None = None,
        close_error: BaseException | None = None,
    ) -> None:
        self.responder: Responder = responder or (lambda sql, params: [])
        self.execute_error = execute_error
        self.close_error = close_error
        self.executed: list[tuple[str, Any]] = []
        self.cursor_calls = 0
        self.close_calls = 0
        self.closed = False
        self.events: list[str] = []

    @property
    def statements(self) -> list[str]:
        return [sql for sql, _ in self.executed]

    def cursor(self) -> FakeCursor:
        self.cursor_calls += 1
        return FakeCursor(self)

    def commit(self) -> None:
        self.events.append("commit")

    def rollback(self) -> None:
        self.events.append("rollback")

    def close(self) -> None:
        self.close_calls += 1
        self.closed = True
        if self.close_error is not None:
            raise self.close_error


class FakeConnectionFactory:
    """A `conn_factory` that hands out a fresh FakeConnection per call and remembers all of them."""

    def __init__(
        self,
        responder: Responder | None = None,
        execute_error: BaseException | None = None,
        close_error: BaseException | None = None,
        factory_error: BaseException | None = None,
    ) -> None:
        self._responder = responder
        self._execute_error = execute_error
        self._close_error = close_error
        self._factory_error = factory_error
        self.connections: list[FakeConnection] = []
        self.calls = 0

    def __call__(self) -> FakeConnection:
        self.calls += 1
        if self._factory_error is not None:
            raise self._factory_error
        conn = FakeConnection(self._responder, self._execute_error, self._close_error)
        self.connections.append(conn)
        return conn


def search_responder(
    vector_rows: list[dict[str, Any]] | None = None,
    keyword_rows: list[dict[str, Any]] | None = None,
    single_rows: list[dict[str, Any]] | None = None,
) -> Responder:
    """Rows for the vector SELECT (contains `<=>`), the keyword SELECT (contains `ts_rank`) or any other SELECT."""

    def respond(sql: str, params: Any) -> list[dict[str, Any]]:
        if "set_config" in sql:
            return []
        if "ts_rank" in sql:
            return list(keyword_rows or [])
        if "<=>" in sql:
            return list(vector_rows or [])
        return list(single_rows or [])

    return respond
