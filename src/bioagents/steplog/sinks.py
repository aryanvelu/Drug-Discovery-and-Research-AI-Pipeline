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

if TYPE_CHECKING:
    from psycopg import Connection

_log = logging.getLogger(__name__)

# default=str keeps a sink from failing on a stray non-JSON value from a custom redactor.
_dumps = partial(json.dumps, default=str)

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
        line = record.model_dump_json(fallback=str)
        with self._lock:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            # errors="replace": a lone surrogate in a string must not lose the whole line.
            with self._path.open("a", encoding="utf-8", errors="replace") as handle:
                handle.write(line + "\n")
                handle.flush()


class PostgresSink:
    """Inserts each record into the run_steps table, committing after every insert."""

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
            record.name,
            Jsonb(record.inputs, dumps=_dumps),
            None if record.output is None else Jsonb(record.output, dumps=_dumps),  # SQL NULL, not JSON null
            record.error,
            record.duration_ms,
            Jsonb(record.meta, dumps=_dumps),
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
