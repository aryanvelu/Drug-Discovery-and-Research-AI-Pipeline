"""Create and finish rows in the runs table (contract sections 6 and 8)."""
from __future__ import annotations

import uuid
from typing import TYPE_CHECKING, Any, Literal

from psycopg.types.json import Jsonb

from .redact import redact_default

if TYPE_CHECKING:
    from psycopg import Connection

RunStatus = Literal["ok", "error", "max_steps", "refused"]
_FINAL_STATUSES = frozenset({"ok", "error", "max_steps", "refused"})


def create_run(conn: Connection, agent: str, model: str, config: dict[str, Any], input: dict[str, Any]) -> str:  # noqa: A002
    """Insert a 'running' row (config and input redacted), commit, and return the new run id."""
    run_id = str(uuid.uuid4())
    try:
        with conn.cursor() as cur:
            cur.execute(
                "INSERT INTO runs (id, agent, model, config, input) VALUES (%s::uuid, %s, %s, %s, %s)",
                (run_id, agent, model, Jsonb(redact_default(config)), Jsonb(redact_default(input))),
            )
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    return run_id


def finish_run(conn: Connection, run_id: str, status: RunStatus, output: dict[str, Any] | None) -> None:
    """Set the run's final status and redacted output, stamp finished_at, and commit."""
    if status not in _FINAL_STATUSES:
        raise ValueError(f"invalid final run status: {status!r}")
    try:
        with conn.cursor() as cur:
            cur.execute(
                "UPDATE runs SET status = %s, output = %s, finished_at = now() WHERE id = %s::uuid",
                (status, None if output is None else Jsonb(redact_default(output)), run_id),
            )
        conn.commit()
    except Exception:
        conn.rollback()
        raise
