"""StepLogger: builds redacted StepRecords and fans them out to sinks (contract section 6)."""
from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from datetime import UTC, datetime
from typing import Any, Literal

from .record import StepRecord, utcnow
from .redact import encodable_text, redact_default
from .sinks import StepSink

_log = logging.getLogger(__name__)

Kind = Literal["llm", "tool", "guard"]


class StepHandle:
    """Lets code inside StepLogger.timed() attach an output and extra metadata to the step."""

    def __init__(self) -> None:
        self.output: Any = None
        self.meta: dict[str, Any] = {}

    def set_output(self, output: Any) -> None:
        """Set the output that will be recorded for this step."""
        self.output = output

    def set_meta(self, **kw: Any) -> None:
        """Merge keyword values into the step's meta."""
        self.meta.update(kw)


class StepLogger:
    """Logs numbered steps for one run to every sink, redacting secrets first."""

    def __init__(
        self,
        run_id: str,
        sinks: Sequence[StepSink],
        redact: Callable[[Any], Any] = redact_default,
        clock: Callable[[], float] = time.monotonic,
        now: Callable[[], datetime] = utcnow,
    ) -> None:
        self.run_id = run_id
        self._sinks = list(sinks)
        self._redact = redact
        self._clock = clock
        self._now = now
        self._next_index = 0
        # Re-entrant, so a sink that logs a step of its own cannot deadlock the logger holding the lock
        # across its write. That trade is deliberate and has a cost: the nested step is numbered and
        # written entirely inside the outer one, so the later index reaches the sinks first and the
        # ordering below does not hold for it. No sink in this project logs a step, and one that did
        # would be choosing a hang or a reordering; re-entrancy is per thread, so a sink that hands its
        # write to another thread and waits for that thread would deadlock either way.
        self._lock = threading.RLock()

    def _scrub(self, value: Any) -> Any:
        # Fail closed: if the redactor itself breaks, the raw value must not reach a sink.
        try:
            return self._redact(value)
        except Exception:  # noqa: BLE001
            _log.exception("step redaction failed; value dropped")
            return "[REDACTION_FAILED]"

    def _scrub_dict(self, value: Any) -> dict[str, Any]:
        result = self._scrub(value if value is not None else {})
        return result if isinstance(result, dict) else {"value": result}

    def _started_at(self) -> datetime:
        started = self._now()
        return started if started.tzinfo is not None else started.replace(tzinfo=UTC)

    def _emit(
        self,
        kind: Kind,
        name: str,
        safe_inputs: dict[str, Any],
        output: Any,
        error: str | None,
        duration_ms: int,
        meta: dict[str, Any] | None,
        started_at: datetime,
    ) -> StepRecord:
        safe_error = self._scrub(error) if error is not None else None
        if safe_error is not None and not isinstance(safe_error, str):
            safe_error = str(safe_error)
        safe_output = self._scrub(output)
        safe_meta = self._scrub_dict(meta)
        # Numbering and writing are one step, not two. Releasing the lock after taking an index would
        # let two threads -- and agent 19 runs its specialists in parallel -- write their records in the
        # other order, so a reader that follows the log by "the highest index I have seen" can take 7
        # before 6 exists and never ask for 6 again. Redaction stays outside the lock: it is the slow
        # part and has nothing to do with the order.
        with self._lock:
            index = self._next_index
            self._next_index += 1
            record = StepRecord(
                run_id=self.run_id,
                step_index=index,
                kind=kind,
                name=encodable_text(name),  # not secret-masked, but must stay encodable for every sink
                inputs=safe_inputs,
                output=safe_output,
                error=safe_error,
                duration_ms=max(0, int(duration_ms)),
                started_at=started_at,
                meta=safe_meta,
            )
            for sink in self._sinks:
                try:
                    sink.write(record)
                except Exception:  # noqa: BLE001 - a broken sink must never crash the agent
                    _log.exception("step sink %s failed for step %d", type(sink).__name__, index)
        return record

    def log(
        self,
        kind: Kind,
        name: str,
        inputs: dict[str, Any],
        output: Any = None,
        error: str | None = None,
        duration_ms: int = 0,
        meta: dict[str, Any] | None = None,
    ) -> StepRecord:
        """Record one finished step (started_at is the time of this call) and return the redacted record."""
        return self._emit(
            kind, name, self._scrub_dict(inputs), output, error, duration_ms, meta, self._started_at()
        )

    @contextmanager
    def timed(self, kind: Kind, name: str, inputs: dict[str, Any]) -> Iterator[StepHandle]:
        """Time a block as one step; an exception is recorded as the step's error and re-raised."""
        handle = StepHandle()
        safe_inputs = self._scrub_dict(inputs)  # snapshot now: the caller may mutate inputs during the block
        started_at = self._started_at()
        t0 = self._clock()
        error: str | None = None
        try:
            yield handle
        except BaseException as exc:
            error = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            duration_ms = int((self._clock() - t0) * 1000)
            try:
                self._emit(kind, name, safe_inputs, handle.output, error, duration_ms, handle.meta, started_at)
            except Exception:  # noqa: BLE001 - logging must not replace the caller's exception
                _log.exception("could not record step %s", name)
