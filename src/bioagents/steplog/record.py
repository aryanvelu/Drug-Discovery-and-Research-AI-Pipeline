"""The step record written for every agent step (contract section 6)."""
from __future__ import annotations

from datetime import UTC, datetime
from typing import Any, Literal

from pydantic import BaseModel


def utcnow() -> datetime:
    """Return the current time as a timezone-aware UTC datetime."""
    return datetime.now(UTC)


class StepRecord(BaseModel):
    """One logged step: which tool or model call, its inputs, output, error and timing."""

    run_id: str
    step_index: int
    kind: Literal["llm", "tool", "guard"]
    name: str
    inputs: dict[str, Any]
    output: Any = None
    error: str | None = None
    duration_ms: int
    started_at: datetime
    meta: dict[str, Any] = {}  # model, token usage, stop_reason, ...
