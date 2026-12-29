"""The Profiler itself: what it records, how it times phases, and that concurrency loses nothing.

Every duration asserted here comes from a clock the test moves by hand, so none of these tests
depends on real elapsed time and none of them sleeps.
"""
from __future__ import annotations

import logging
import threading
from collections.abc import Callable

import pytest

from bioagents.bench import Profiler

from tests.bench.conftest import FIXED_START, ManualClock, StepClock

# -- recording -------------------------------------------------------------------------------------


def test_recording_a_model_call_stores_every_field_on_the_next_snapshot(
    make_profiler: Callable[..., Profiler],
) -> None:
    profiler = make_profiler("report", "cached-prefix")
    returned = profiler.record_llm(
        model="claude-sonnet-5-5",
        input_tokens=1_000,
        output_tokens=200,
        cache_read_tokens=5_000,
        cache_write_tokens=400,
        duration_ms=1_250.5,
        stop_reason="tool_use",
        cost_usd=0.006,
    )
    (stored,) = profiler.snapshot().llm_calls
    assert stored == returned
    assert stored.model == "claude-sonnet-5-5"
    assert stored.input_tokens == 1_000
    assert stored.output_tokens == 200
    assert stored.cache_read_tokens == 5_000
    assert stored.cache_write_tokens == 400
    assert stored.duration_ms == pytest.approx(1_250.5)
    assert stored.stop_reason == "tool_use"
    assert stored.cost_usd == pytest.approx(0.006)


def test_recording_an_http_request_stores_host_method_status_and_duration(
    make_profiler: Callable[..., Profiler],
) -> None:
    profiler = make_profiler()
    profiler.record_http(host="reactome.org", method="POST", status=503, duration_ms=42.5, cache_hit=False)
    (stored,) = profiler.snapshot().http
    assert (stored.host, stored.method, stored.status, stored.cache_hit) == ("reactome.org", "POST", 503, False)
    assert stored.duration_ms == pytest.approx(42.5)


def test_an_http_request_that_never_answered_is_recorded_with_no_status(
    make_profiler: Callable[..., Profiler],
) -> None:
    profiler = make_profiler()
    profiler.record_http(host="reactome.org", method="GET", status=None, duration_ms=30_000.0)
    (stored,) = profiler.snapshot().http
    assert stored.status is None


def test_recording_a_database_operation_stores_the_name_and_duration(
    make_profiler: Callable[..., Profiler],
) -> None:
    profiler = make_profiler()
    profiler.record_db(operation="vector_search", duration_ms=45.5)
    (stored,) = profiler.snapshot().db
    assert stored.operation == "vector_search"
    assert stored.duration_ms == pytest.approx(45.5)


@pytest.mark.parametrize(
    "field",
    ["input_tokens", "output_tokens", "cache_read_tokens", "cache_write_tokens", "duration_ms"],
)
def test_a_negative_number_is_clamped_to_zero_rather_than_rejected(
    make_profiler: Callable[..., Profiler], field: str
) -> None:
    # The profiler must never abort a run it is only watching, so it clamps instead of raising.
    profiler = make_profiler()
    record = profiler.record_llm(model="claude-haiku-5-5", **{field: -5})
    assert getattr(record, field) == 0


def test_a_negative_duration_is_clamped_for_http_and_database_records_too(
    make_profiler: Callable[..., Profiler],
) -> None:
    profiler = make_profiler()
    assert profiler.record_http(host="reactome.org", method="GET", duration_ms=-1.0).duration_ms == 0.0
    assert profiler.record_db(operation="vector_search", duration_ms=-1.0).duration_ms == 0.0


def test_an_unknown_cost_is_stored_as_none_not_as_zero(make_profiler: Callable[..., Profiler]) -> None:
    profiler = make_profiler()
    record = profiler.record_llm(model="claude-model-with-no-price", input_tokens=100)
    assert record.cost_usd is None
    assert profiler.snapshot().total_cost_usd is None


# -- phases ----------------------------------------------------------------------------------------


def test_phase_accumulates_wall_time_and_counts_each_entry(
    make_profiler: Callable[..., Profiler], manual_clock: ManualClock
) -> None:
    profiler = make_profiler()
    with profiler.phase("retrieval"):
        manual_clock.advance(0.25)
    with profiler.phase("retrieval"):
        manual_clock.advance(0.75)
    (phase,) = profiler.snapshot().phases
    assert phase.name == "retrieval"
    assert phase.count == 2
    assert phase.wall_ms == pytest.approx(1_000.0)


def test_phase_times_a_block_that_raises_and_lets_the_exception_through(
    make_profiler: Callable[..., Profiler], manual_clock: ManualClock
) -> None:
    profiler = make_profiler()
    boom = RuntimeError("the data layer gave up")
    with pytest.raises(RuntimeError) as caught:
        with profiler.phase("retrieval"):
            manual_clock.advance(2.0)
            raise boom
    assert caught.value is boom
    # Time spent trying still counts: a run that failed after two seconds spent those two seconds.
    (phase,) = profiler.snapshot().phases
    assert phase.count == 1
    assert phase.wall_ms == pytest.approx(2_000.0)


def test_nested_phases_count_the_inner_time_under_both_names(
    make_profiler: Callable[..., Profiler], manual_clock: ManualClock
) -> None:
    profiler = make_profiler()
    with profiler.phase("outer"):
        manual_clock.advance(0.1)
        with profiler.phase("inner"):
            manual_clock.advance(0.2)
        manual_clock.advance(0.3)
    phases = {phase.name: phase for phase in profiler.snapshot().phases}
    assert phases["inner"].wall_ms == pytest.approx(200.0)
    assert phases["outer"].wall_ms == pytest.approx(600.0)


def test_phases_come_back_sorted_by_name(
    make_profiler: Callable[..., Profiler], manual_clock: ManualClock
) -> None:
    profiler = make_profiler()
    for name in ("writing", "retrieval", "planning"):
        with profiler.phase(name):
            manual_clock.advance(0.01)
    assert [phase.name for phase in profiler.snapshot().phases] == ["planning", "retrieval", "writing"]


def test_a_phase_that_takes_no_measurable_time_is_still_counted(
    make_profiler: Callable[..., Profiler],
) -> None:
    profiler = make_profiler()
    with profiler.phase("retrieval"):
        pass
    (phase,) = profiler.snapshot().phases
    assert phase.count == 1
    assert phase.wall_ms == 0.0


# -- the clock ---------------------------------------------------------------------------------------


def test_elapsed_ms_measures_from_construction(manual_clock: ManualClock) -> None:
    profiler = Profiler("targets", clock=manual_clock, now=lambda: FIXED_START)
    assert profiler.elapsed_ms() == 0.0
    manual_clock.advance(2.5)
    assert profiler.elapsed_ms() == pytest.approx(2_500.0)


def test_started_at_comes_from_the_injected_wall_clock(make_profiler: Callable[..., Profiler]) -> None:
    profiler = make_profiler()
    assert profiler.started_at == FIXED_START
    assert profiler.snapshot().started_at == FIXED_START


def test_a_clock_that_runs_backwards_records_zero_rather_than_a_negative_total(
    caplog: pytest.LogCaptureFixture,
) -> None:
    # Only reachable with an injected clock, but a negative duration would silently turn a slow run
    # into a fast one, so it is clamped and logged rather than stored.
    backwards = StepClock(start=100.0, step=-10.0)
    profiler = Profiler("targets", clock=backwards, now=lambda: FIXED_START)
    with caplog.at_level(logging.WARNING, logger="bioagents.bench.profile"):
        with profiler.phase("retrieval"):
            pass
        snapshot = profiler.snapshot()
    assert snapshot.phases[0].wall_ms == 0.0
    assert snapshot.wall_ms == 0.0
    assert "clock went backwards" in caplog.text


def test_nothing_in_the_profiler_reads_the_real_clock(step_clock: type[StepClock]) -> None:
    # Every read must go through the injected clock; `reads` proves no code path fell back to
    # time.monotonic (which would make durations depend on how busy the machine is).
    clock = step_clock(0.0, 0.5)
    profiler = Profiler("targets", clock=clock, now=lambda: FIXED_START)
    reads_after_construction = clock.reads
    with profiler.phase("retrieval"):
        pass
    profiler.elapsed_ms()
    profiler.snapshot()
    assert reads_after_construction == 1
    assert clock.reads == 5  # construction, phase in/out, elapsed_ms, snapshot


# -- snapshots -----------------------------------------------------------------------------------


def test_a_snapshot_defaults_steps_to_the_number_of_model_calls(
    make_profiler: Callable[..., Profiler],
) -> None:
    profiler = make_profiler()
    for _ in range(3):
        profiler.record_llm(model="claude-haiku-5-5")
    assert profiler.snapshot().steps == 3


def test_a_snapshot_takes_an_explicit_step_count_and_label(
    make_profiler: Callable[..., Profiler],
) -> None:
    profiler = make_profiler("report", "baseline")
    profiler.record_llm(model="claude-haiku-5-5")
    snapshot = profiler.snapshot(steps=40, label="cached-prefix")
    assert snapshot.steps == 40
    assert snapshot.label == "cached-prefix"
    assert snapshot.agent == "report"
    # The profiler itself is unchanged, so the next snapshot still has its own label.
    assert profiler.snapshot().label == "baseline"


def test_an_explicit_negative_step_count_is_clamped_to_zero(
    make_profiler: Callable[..., Profiler],
) -> None:
    assert make_profiler().snapshot(steps=-5).steps == 0


def test_an_empty_label_can_be_asked_for_explicitly(make_profiler: Callable[..., Profiler]) -> None:
    # label="" must mean "no label", not "fall back to the profiler's label".
    assert make_profiler("report", "baseline").snapshot(label="").label == ""


def test_a_snapshot_is_a_copy_and_not_a_live_view(
    make_profiler: Callable[..., Profiler], manual_clock: ManualClock
) -> None:
    profiler = make_profiler()
    first = profiler.snapshot()
    manual_clock.advance(1.0)
    profiler.record_db(operation="vector_search", duration_ms=5.0)
    second = profiler.snapshot()
    assert first.db == []
    assert len(second.db) == 1
    assert second.wall_ms > first.wall_ms


def test_a_snapshot_of_a_profiler_that_recorded_nothing_is_valid(
    make_profiler: Callable[..., Profiler],
) -> None:
    snapshot = make_profiler("targets", "").snapshot()
    assert snapshot.agent == "targets"
    assert snapshot.llm_calls == []
    assert snapshot.http == []
    assert snapshot.db == []
    assert snapshot.phases == []
    assert snapshot.steps == 0


# -- concurrency -----------------------------------------------------------------------------------


def test_concurrent_recording_from_eight_threads_loses_no_updates() -> None:
    """Eight threads x fifty rounds must give exactly 400 of each record and 400 phase entries.

    The agent loop runs a turn's tools in threads, so every one of these methods can genuinely be
    called at the same moment; a lost append would quietly under-report the work a run did. The
    barrier makes the threads overlap instead of running one after another by accident.
    """
    threads_count, rounds = 8, 50
    profiler = Profiler("report", "parallel-tools", clock=lambda: 7.5, now=lambda: FIXED_START)
    barrier = threading.Barrier(threads_count)
    failures: list[BaseException] = []

    def worker(index: int) -> None:
        try:
            barrier.wait(timeout=10)
            for _ in range(rounds):
                profiler.record_llm(model="claude-haiku-5-5", input_tokens=1, duration_ms=1.0)
                profiler.record_http(host=f"host{index}.example.org", method="GET", status=200)
                profiler.record_db(operation="vector_search")
                with profiler.phase("tools"):
                    pass
                with profiler.phase(f"thread-{index}"):
                    pass
        except BaseException as error:  # pragma: no cover - only on a real failure
            failures.append(error)

    workers = [threading.Thread(target=worker, args=(index,)) for index in range(threads_count)]
    for thread in workers:
        thread.start()
    for thread in workers:
        thread.join(timeout=30)
        assert not thread.is_alive()
    assert failures == []

    snapshot = profiler.snapshot()
    expected = threads_count * rounds
    assert len(snapshot.llm_calls) == expected
    assert len(snapshot.http) == expected
    assert len(snapshot.db) == expected
    assert snapshot.total_input_tokens == expected
    assert snapshot.steps == expected

    phases = {phase.name: phase for phase in snapshot.phases}
    assert phases["tools"].count == expected
    for index in range(threads_count):
        assert phases[f"thread-{index}"].count == rounds
    assert len(snapshot.http_by_host) == threads_count
    assert all(count == rounds for count, _ in snapshot.http_by_host.values())


def test_a_snapshot_taken_while_other_threads_record_is_internally_consistent() -> None:
    """A snapshot must never see a half-written list; steps and llm_calls must always agree."""
    profiler = Profiler("report", "parallel-tools", clock=lambda: 1.0, now=lambda: FIXED_START)
    stop = threading.Event()
    snapshots = []

    def recorder() -> None:
        while not stop.is_set():
            profiler.record_llm(model="claude-haiku-5-5", input_tokens=1)

    writer = threading.Thread(target=recorder)
    writer.start()
    try:
        for _ in range(50):
            snapshot = profiler.snapshot()
            snapshots.append(snapshot)
            assert snapshot.steps == len(snapshot.llm_calls)
            assert snapshot.total_input_tokens == len(snapshot.llm_calls)
    finally:
        stop.set()
        writer.join(timeout=30)
        assert not writer.is_alive()
    assert len(snapshots) == 50
