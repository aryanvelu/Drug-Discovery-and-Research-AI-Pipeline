"""Places a step record can be written to: memory, a JSONL file, or Postgres (contract section 6)."""
from __future__ import annotations

import json
import logging
import threading
from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol

from psycopg.types.json import Jsonb

from .record import StepRecord
from .redact import encodable_text, encodable_tree

if TYPE_CHECKING:
    from psycopg import Connection

_log = logging.getLogger(__name__)


def _fallback(value: Any) -> str:
    # Keeps a sink from failing on a stray non-JSON value from a custom redactor; the text must stay encodable too.
    return encodable_text(str(value))


# Strings are already made encodable by encodable_tree; _fallback covers values json.dumps cannot handle itself.
_dumps = partial(json.dumps, default=_fallback)

_INSERT_STEP = (
    "INSERT INTO run_steps "
    "(run_id, step_index, kind, name, inputs, output, error, duration_ms, meta, started_at) "
    "VALUES (%s::uuid, %s, %s, %s, %s, %s, %s, %s, %s, %s)"
)


class StepSink(Protocol):
    """Anything that can persist a StepRecord."""

    def write(self, record: StepRecord) -> None: ...


class MemorySink:
    """Keeps records in a list; used by tests and short-lived runs."""

    def __init__(self) -> None:
        self.records: list[StepRecord] = []

    def write(self, record: StepRecord) -> None:
        """Append the record to the in-memory list."""
        self.records.append(record)


class JsonlSink:
    """Appends one JSON line per record to a file and flushes after each."""

    def __init__(self, path: Path) -> None:
        self._path = Path(path)
        self._lock = threading.Lock()

    def write(self, record: StepRecord) -> None:
        """Append the record as one JSON line, creating the file and parent folders if needed."""
        # Clean the strings before pydantic sees them (it raises on a lone surrogate, even in dict keys),
        # then once more after, because the str() fallback can produce new ones.
        clean = record.model_copy(update={
            "run_id": encodable_text(record.run_id),
            "name": encodable_text(record.name),
            "inputs": encodable_tree(record.inputs),
            "output": encodable_tree(record.output),
            "error": None if record.error is None else encodable_text(record.error),
            "meta": encodable_tree(record.meta),
        })
        data = encodable_tree(clean.model_dump(mode="json", fallback=str))
        line = json.dumps(data, ensure_ascii=False, default=_fallback)
        with self._lock:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            # errors="replace": a lone surrogate in a string must not lose the whole line.
            with self._path.open("a", encoding="utf-8", errors="replace") as handle:
                handle.write(line + "\n")
                handle.flush()


class PostgresSink:
    """Inserts each record into the run_steps table, committing after every insert.

    Expect one StepLogger per run: step_index restarts at 0 for each logger, so two loggers writing the same
    run_id would collide on (run_id, step_index). Call close() when the run is done.
    """

    def __init__(self, conn_factory: Callable[[], Connection]) -> None:
        self._factory = conn_factory
        self._conn: Connection | None = None
        self._lock = threading.Lock()

    def write(self, record: StepRecord) -> None:
        """Insert one row into run_steps; on failure roll back, drop a broken connection and re-raise."""
        params = (
            record.run_id,
            record.step_index,
            record.kind,
            encodable_text(record.name),
            Jsonb(encodable_tree(record.inputs), dumps=_dumps),
            # SQL NULL, not JSON null
            None if record.output is None else Jsonb(encodable_tree(record.output), dumps=_dumps),
            None if record.error is None else encodable_text(record.error),
            record.duration_ms,
            Jsonb(encodable_tree(record.meta), dumps=_dumps),
            record.started_at,
        )
        with self._lock:
            if self._conn is None or getattr(self._conn, "closed", False):
                self._conn = self._factory()
            conn = self._conn
            try:
                with conn.cursor() as cur:
                    cur.execute(_INSERT_STEP, params)
                conn.commit()
            except Exception:
                self._discard(conn)
                raise

    def _discard(self, conn: Any) -> None:
        # Roll back so the connection is usable again; if even that fails, reconnect on the next write.
        try:
            conn.rollback()
        except Exception:  # noqa: BLE001
            _log.warning("rollback failed in PostgresSink; connection will be recreated")
            self._conn = None
        if getattr(conn, "closed", False):
            self._conn = None

    def close(self) -> None:
        """Close and forget the connection; safe to call twice (a later write reconnects)."""
        with self._lock:
            conn, self._conn = self._conn, None
        if conn is not None:
            try:
                conn.close()
            except Exception:  # noqa: BLE001
                _log.warning("closing the PostgresSink connection failed")
