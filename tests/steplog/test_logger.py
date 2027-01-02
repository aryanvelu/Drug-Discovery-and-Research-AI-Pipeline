"""StepLogger: numbering, redaction before sinks, failing sinks, and the timed() context manager."""
from __future__ import annotations

import copy
import json
import logging
import threading
from datetime import UTC, datetime, timedelta, timezone

import pytest
from pydantic import ValidationError

from bioagents.steplog import MemorySink, StepLogger

RUN_ID = "00000000-0000-4000-8000-000000000001"
ANT_KEY = "sk-ant-api03-SuperSecretValue0123456789"


class RaisingSink:
    def __init__(self) -> None:
        self.calls = 0

    def write(self, record) -> None:
        self.calls += 1
        raise RuntimeError("sink exploded")


class SnapshotSink:
    """Stores a JSON snapshot of each record at the moment it is written."""

    def __init__(self) -> None:
        self.snapshots: list[str] = []

    def write(self, record) -> None:
        self.snapshots.append(record.model_dump_json())


@pytest.fixture
def mem() -> MemorySink:
    return MemorySink()


@pytest.fixture
def logger(mem, fake_clock, fixed_now) -> StepLogger:
    return StepLogger(RUN_ID, [mem], clock=fake_clock, now=fixed_now)


# ---------- log() ----------


def test_log_records_tool_inputs_output_and_duration(logger, mem):
    rec = logger.log("tool", "vector_search", {"query": "tau", "k": 5}, output=[{"chunk_id": 1}],
                     duration_ms=42, meta={"model": "m"})
    assert mem.records == [rec]
    assert rec.run_id == RUN_ID and rec.kind == "tool" and rec.name == "vector_search"
    assert rec.inputs == {"query": "tau", "k": 5}
    assert rec.output == [{"chunk_id": 1}]
    assert rec.duration_ms == 42
    assert rec.error is None
    assert rec.meta == {"model": "m"}


def test_log_defaults(logger):
    rec = logger.log("guard", "g", {})
    assert rec.output is None and rec.error is None and rec.duration_ms == 0 and rec.meta == {}


def test_step_index_starts_at_zero_and_increments(logger, mem):
    for _ in range(4):
        logger.log("tool", "t", {})
    assert [r.step_index for r in mem.records] == [0, 1, 2, 3]


def test_each_logger_numbers_its_own_steps(fixed_now):
    a_sink, b_sink = MemorySink(), MemorySink()
    a = StepLogger("run-a", [a_sink], now=fixed_now)
    b = StepLogger("run-b", [b_sink], now=fixed_now)
    a.log("tool", "t", {})
    a.log("tool", "t", {})
    b.log("tool", "t", {})
    assert [r.step_index for r in a_sink.records] == [0, 1]
    assert [r.step_index for r in b_sink.records] == [0]


def test_step_indexes_unique_under_threads(fixed_now):
    sink = MemorySink()
    lg = StepLogger(RUN_ID, [sink], now=fixed_now)

    def work() -> None:
        for _ in range(50):
            lg.log("tool", "t", {})

    threads = [threading.Thread(target=work) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert sorted(r.step_index for r in sink.records) == list(range(400))


def test_parallel_steps_reach_a_sink_in_index_order(fixed_now):
    """Numbering and writing are one step, so a reader following the log cannot be handed a gap.

    Agent 19 runs its specialists in parallel, and the progress stream follows `run_steps` by "the
    highest index I have seen". If two threads took indices 6 and 7 and then wrote them in the other
    order, a poll landing between the two writes would see 7, record 7 as seen, and never ask for 6
    again: the step is in the database and invisible for ever.
    """
    sink = MemorySink()
    lg = StepLogger(RUN_ID, [sink], now=fixed_now)

    def work() -> None:
        for _ in range(50):
            lg.log("tool", "t", {})

    threads = [threading.Thread(target=work) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    written = [r.step_index for r in sink.records]
    assert written == sorted(written), "a sink saw a later step before an earlier one"
    assert written == list(range(400))


def test_the_logger_holds_its_lock_while_a_sink_writes(fixed_now):
    """Stated directly, because the ordering above depends on scheduling to expose a regression."""
    held: list[bool] = []

    class ProbingSink:
        def write(self, record) -> None:
            # From another thread: a re-entrant lock is re-acquirable by its own holder, so only a
            # different thread can tell whether it is held at all.
            def probe() -> None:
                got = lg._lock.acquire(blocking=False)
                held.append(not got)
                if got:
                    lg._lock.release()

            other = threading.Thread(target=probe)
            other.start()
            other.join()

    lg = StepLogger(RUN_ID, [ProbingSink()], now=fixed_now)
    lg.log("tool", "t", {})
    assert held == [True], "the index was taken and released before the sink wrote it"


def test_ACCEPTED_TWIN_a_sink_that_logs_a_step_of_its_own_does_not_hang(fixed_now):
    """Holding the lock across the write must not turn a re-entrant sink into a hung agent.

    Only that. A nested emit is numbered and written inside the outer one, so its later index does
    reach the sinks first -- the lock cannot order what happens within a single `_emit` call. The
    trade is named in `logger.py`: no sink in this project logs a step, and one that did would be
    choosing between this and a deadlock.
    """
    mem = MemorySink()
    logged: list[int] = []

    class ReentrantSink:
        def write(self, record) -> None:
            if record.kind != "guard":
                logged.append(lg.log("guard", "sink-of-its-own", {}).step_index)

    lg = StepLogger(RUN_ID, [ReentrantSink(), mem], now=fixed_now)
    lg.log("tool", "t", {})   # returns at all: the point of the test
    assert logged == [1], "the nested step was numbered"
    assert sorted(r.step_index for r in mem.records) == [0, 1], "both steps reached the sink"


def test_every_sink_gets_the_same_record(fixed_now):
    s1, s2 = MemorySink(), MemorySink()
    rec = StepLogger(RUN_ID, [s1, s2], now=fixed_now).log("llm", "m", {"n": 1})
    assert s1.records == [rec] and s2.records == [rec]


def test_works_with_no_sinks(fixed_now):
    rec = StepLogger(RUN_ID, [], now=fixed_now).log("tool", "t", {})
    assert rec.step_index == 0


def test_started_at_comes_from_injected_now(logger):
    assert logger.log("tool", "t", {}).started_at == datetime(2026, 1, 2, 3, 4, 5, tzinfo=UTC)


def test_naive_now_is_treated_as_utc():
    lg = StepLogger(RUN_ID, [], now=lambda: datetime(2026, 1, 1, 12, 0, 0))
    started = lg.log("tool", "t", {}).started_at
    assert started.tzinfo is not None and started.utcoffset() == timedelta(0)


def test_aware_non_utc_now_is_kept_as_the_same_instant():
    tz = timezone(timedelta(hours=5))
    moment = datetime(2026, 1, 1, 12, 0, 0, tzinfo=tz)
    rec = StepLogger(RUN_ID, [], now=lambda: moment).log("tool", "t", {})
    assert rec.started_at == moment


def test_negative_duration_is_clamped_to_zero(logger):
    assert logger.log("tool", "t", {}, duration_ms=-5).duration_ms == 0


def test_invalid_kind_is_rejected_and_nothing_is_written(logger, mem):
    with pytest.raises(ValidationError):
        logger.log("retrieval", "t", {})  # type: ignore[arg-type]
    assert mem.records == []


def test_none_inputs_and_meta_become_empty_dicts(logger):
    rec = logger.log("tool", "t", None)  # type: ignore[arg-type]
    assert rec.inputs == {} and rec.meta == {}


def test_log_does_not_mutate_callers_data(logger):
    inputs = {"api_key": "hunter2", "q": {"password": "p"}}
    meta = {"token": "t"}
    snapshot = copy.deepcopy((inputs, meta))
    logger.log("tool", "t", inputs, output={"authorization": "x"}, meta=meta)
    assert (inputs, meta) == snapshot


# ---------- redaction happens before any sink ----------


def test_inputs_output_error_and_meta_are_all_redacted_before_sinks(fixed_now):
    snap = SnapshotSink()
    lg = StepLogger(RUN_ID, [snap], now=fixed_now)
    rec = lg.log(
        "tool", "t",
        inputs={"api_key": "hunter2", "q": f"use {ANT_KEY}"},
        output={"password": "hunter2", "text": f"Bearer abcdef123456"},
        error=f"401 from server with key {ANT_KEY}",
        meta={"authorization": "hunter2", "note": ANT_KEY},
    )
    for text in (snap.snapshots[0], rec.model_dump_json()):
        assert "hunter2" not in text
        assert "SuperSecretValue" not in text
        assert "abcdef123456" not in text
    assert rec.inputs["api_key"] == "[REDACTED]"
    assert rec.error == "401 from server with key [REDACTED]"
    assert rec.meta["authorization"] == "[REDACTED]"


def test_token_usage_in_meta_stays_readable(logger):
    usage = {"input_tokens": 10, "output_tokens": 20, "cache_read_tokens": 0, "cache_write_tokens": 0}
    rec = logger.log("llm", "m", {}, meta={"usage": usage, "stop_reason": "end_turn"})
    assert rec.meta["usage"] == usage


def test_long_output_is_truncated_before_sinks(logger):
    rec = logger.log("tool", "t", {}, output="x" * 50_000)
    assert len(rec.output) < 10_100


def test_custom_redactor_is_used_for_every_field(fixed_now):
    seen: list[object] = []

    def redactor(value):
        seen.append(copy.deepcopy(value))
        return json.loads(json.dumps(value).replace("hunter2", "***"))

    sink = MemorySink()
    rec = StepLogger(RUN_ID, [sink], redact=redactor, now=fixed_now).log(
        "tool", "t", {"a": "hunter2"}, output="hunter2", error="hunter2", meta={"m": "hunter2"})
    assert rec.inputs == {"a": "***"} and rec.output == "***" and rec.error == "***" and rec.meta == {"m": "***"}
    assert {"a": "hunter2"} in seen and {"m": "hunter2"} in seen and "hunter2" in seen


def test_raising_redactor_never_lets_raw_data_through(fixed_now, caplog):
    def broken(value):
        raise RuntimeError("redactor bug")

    snap = SnapshotSink()
    lg = StepLogger(RUN_ID, [snap], redact=broken, now=fixed_now)
    with caplog.at_level(logging.ERROR):
        rec = lg.log("tool", "t", {"api_key": "hunter2"}, output="hunter2-output", error="hunter2-error",
                     meta={"m": "hunter2-meta"})
    assert "hunter2" not in snap.snapshots[0]
    assert rec.output == "[REDACTION_FAILED]"
    assert rec.error == "[REDACTION_FAILED]"
    assert "[REDACTION_FAILED]" in json.dumps(rec.inputs)
    assert "[REDACTION_FAILED]" in json.dumps(rec.meta)
    assert any(r.levelno >= logging.ERROR for r in caplog.records)


def test_raising_redactor_inside_timed_still_fails_closed(fixed_now):
    def broken(value):
        raise RuntimeError("redactor bug")

    snap = SnapshotSink()
    lg = StepLogger(RUN_ID, [snap], redact=broken, now=fixed_now)
    with pytest.raises(KeyError):
        with lg.timed("tool", "t", {"api_key": "hunter2"}) as h:
            h.set_output("hunter2-output")
            raise KeyError("hunter2-error")
    assert len(snap.snapshots) == 1 and "hunter2" not in snap.snapshots[0]


# ---------- failing sinks ----------


def test_failing_sink_does_not_crash_and_others_still_get_the_record(fixed_now, caplog):
    bad, good = RaisingSink(), MemorySink()
    lg = StepLogger(RUN_ID, [bad, good], now=fixed_now)
    with caplog.at_level(logging.ERROR):
        rec = lg.log("tool", "t", {"a": 1})
    assert good.records == [rec]
    assert bad.calls == 1
    errors = [r for r in caplog.records if r.levelno == logging.ERROR]
    assert errors and errors[0].exc_info is not None  # logged with traceback


def test_failing_sink_in_last_position_and_logging_continues(fixed_now):
    good, bad = MemorySink(), RaisingSink()
    lg = StepLogger(RUN_ID, [good, bad], now=fixed_now)
    lg.log("tool", "t", {})
    lg.log("tool", "t", {})
    assert [r.step_index for r in good.records] == [0, 1]
    assert bad.calls == 2


def test_all_sinks_failing_still_returns_a_record(fixed_now):
    rec = StepLogger(RUN_ID, [RaisingSink(), RaisingSink()], now=fixed_now).log("tool", "t", {})
    assert rec.step_index == 0


# ---------- timed() ----------


def test_timed_records_duration_output_meta_and_inputs(logger, mem, fake_clock):
    with logger.timed("tool", "fetch", {"pmid": "123"}) as h:
        fake_clock.advance(1.5)
        h.set_output({"title": "T"})
        h.set_meta(retries=0)
        h.set_meta(source="pubmed")
    (rec,) = mem.records
    assert rec.kind == "tool" and rec.name == "fetch" and rec.inputs == {"pmid": "123"}
    assert rec.duration_ms == 1500
    assert rec.output == {"title": "T"}
    assert rec.meta == {"retries": 0, "source": "pubmed"}
    assert rec.error is None
    assert rec.started_at == datetime(2026, 1, 2, 3, 4, 5, tzinfo=UTC)


def test_timed_zero_duration_and_no_output(logger, mem):
    with logger.timed("guard", "g", {}):
        pass
    (rec,) = mem.records
    assert rec.duration_ms == 0 and rec.output is None and rec.error is None and rec.meta == {}


def test_timed_uses_real_monotonic_clock_by_default(mem, fixed_now):
    lg = StepLogger(RUN_ID, [mem], now=fixed_now)
    with lg.timed("tool", "t", {}):
        pass
    assert isinstance(mem.records[0].duration_ms, int) and mem.records[0].duration_ms >= 0


def test_timed_records_exception_and_reraises(logger, mem, fake_clock):
    with pytest.raises(ValueError, match="boom"):
        with logger.timed("tool", "t", {"a": 1}) as h:
            fake_clock.advance(0.25)
            h.set_output("partial")
            raise ValueError("boom")
    (rec,) = mem.records
    assert rec.error == "ValueError: boom"
    assert rec.duration_ms == 250
    assert rec.output == "partial"  # output set before the failure is kept


def test_timed_reraises_the_same_exception_object(logger):
    exc = RuntimeError("same")
    with pytest.raises(RuntimeError) as info:
        with logger.timed("tool", "t", {}):
            raise exc
    assert info.value is exc


def test_timed_records_keyboard_interrupt_and_reraises(logger, mem):
    with pytest.raises(KeyboardInterrupt):
        with logger.timed("tool", "t", {}):
            raise KeyboardInterrupt()
    assert mem.records[0].error.startswith("KeyboardInterrupt")


def test_timed_records_custom_base_exception_and_reraises(logger, mem):
    class Fatal(BaseException):
        pass

    with pytest.raises(Fatal):
        with logger.timed("tool", "t", {}):
            raise Fatal("stop now")
    assert mem.records[0].error == "Fatal: stop now"


def test_timed_redacts_inputs_output_meta_and_error(fixed_now):
    snap = SnapshotSink()
    lg = StepLogger(RUN_ID, [snap], now=fixed_now)
    with pytest.raises(RuntimeError):
        with lg.timed("tool", "t", {"api_key": "hunter2"}) as h:
            h.set_output({"password": "hunter2"})
            h.set_meta(token="hunter2")
            raise RuntimeError(f"failed: {ANT_KEY}")
    text = snap.snapshots[0]
    assert "hunter2" not in text and "SuperSecretValue" not in text
    assert "RuntimeError: failed: [REDACTED]" in text


def test_timed_snapshots_inputs_at_entry(logger, mem):
    inputs = {"q": "before"}
    with logger.timed("tool", "t", inputs):
        inputs["q"] = "after"
    assert mem.records[0].inputs == {"q": "before"}


def test_timed_failing_sink_does_not_break_a_successful_block(fixed_now):
    good = MemorySink()
    lg = StepLogger(RUN_ID, [RaisingSink(), good], now=fixed_now)
    with lg.timed("tool", "t", {}) as h:
        h.set_output(1)
    assert good.records[0].output == 1


def test_timed_failing_sink_does_not_replace_the_callers_exception(fixed_now):
    lg = StepLogger(RUN_ID, [RaisingSink()], now=fixed_now)
    with pytest.raises(ValueError, match="real error"):
        with lg.timed("tool", "t", {}):
            raise ValueError("real error")


def test_timed_and_log_share_one_step_counter(logger, mem):
    logger.log("tool", "a", {})
    with logger.timed("tool", "b", {}):
        pass
    logger.log("tool", "c", {})
    assert [(r.step_index, r.name) for r in mem.records] == [(0, "a"), (1, "b"), (2, "c")]


def test_nested_timed_steps_are_numbered_in_completion_order(logger, mem):
    with logger.timed("tool", "outer", {}):
        with logger.timed("tool", "inner", {}):
            pass
    assert [(r.step_index, r.name) for r in mem.records] == [(0, "inner"), (1, "outer")]


def test_timed_step_is_written_only_once_the_block_ends(logger, mem):
    with logger.timed("tool", "t", {}):
        assert mem.records == []
    assert len(mem.records) == 1
