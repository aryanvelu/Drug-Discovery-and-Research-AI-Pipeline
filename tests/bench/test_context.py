"""The current-profiler ContextVar: nesting, restoring, opting out, and its documented thread limit.

`use_profiler` exists so code deep in a call stack can find the profiler without a module global.
A ContextVar is restored on exit, so one test cannot leave a profiler behind for the next -- which is
asserted here rather than assumed.
"""
from __future__ import annotations

import contextvars
import threading
from collections.abc import Callable

import pytest

from bioagents.bench import Profiler, current_profiler, use_profiler


def test_current_profiler_is_none_outside_any_use_profiler_block() -> None:
    assert current_profiler() is None


def test_use_profiler_makes_one_the_current_profiler_for_the_block(
    make_profiler: Callable[..., Profiler],
) -> None:
    profiler = make_profiler()
    with use_profiler(profiler) as yielded:
        assert yielded is profiler
        assert current_profiler() is profiler
    assert current_profiler() is None


def test_use_profiler_nests_and_restores_the_outer_profiler(
    make_profiler: Callable[..., Profiler],
) -> None:
    outer = make_profiler("report", "outer")
    inner = make_profiler("targets", "inner")
    with use_profiler(outer):
        assert current_profiler() is outer
        with use_profiler(inner):
            assert current_profiler() is inner
        assert current_profiler() is outer
    assert current_profiler() is None


def test_use_profiler_none_disables_profiling_for_a_nested_block(
    make_profiler: Callable[..., Profiler],
) -> None:
    outer = make_profiler()
    with use_profiler(outer):
        with use_profiler(None) as yielded:
            assert yielded is None
            assert current_profiler() is None  # a nested run opts out
        assert current_profiler() is outer


def test_the_outer_profiler_is_restored_even_when_the_block_raises(
    make_profiler: Callable[..., Profiler],
) -> None:
    outer = make_profiler("report", "outer")
    with use_profiler(outer):
        with pytest.raises(RuntimeError):
            with use_profiler(make_profiler("targets", "inner")):
                raise RuntimeError("the agent gave up")
        assert current_profiler() is outer
    assert current_profiler() is None


def test_recording_through_the_current_profiler_lands_in_its_snapshot(
    make_profiler: Callable[..., Profiler],
) -> None:
    profiler = make_profiler()
    with use_profiler(profiler):
        found = current_profiler()
        assert found is not None
        found.record_db(operation="vector_search", duration_ms=5.0)
    assert [item.operation for item in profiler.snapshot().db] == ["vector_search"]


def test_a_plain_thread_does_not_see_the_outer_profiler(
    make_profiler: Callable[..., Profiler],
) -> None:
    """Documented limitation, pinned so that changing it is a deliberate decision.

    A `contextvars.ContextVar` is NOT inherited by a thread started with `threading.Thread` (nor by a
    plain `ThreadPoolExecutor` worker): the new thread begins with an empty context, so
    `current_profiler()` inside it reads the default, None.

    This matters here because the agent loop runs a turn's tools in threads. Tool code therefore
    cannot find the profiler through `current_profiler()`; whoever runs the tool must hand it the
    `Profiler` object explicitly (or copy the context, as the next test does).
    """
    profiler = make_profiler()
    seen: list[Profiler | None] = []

    with use_profiler(profiler):
        assert current_profiler() is profiler
        thread = threading.Thread(target=lambda: seen.append(current_profiler()))
        thread.start()
        thread.join(timeout=10)
        assert not thread.is_alive()

    assert seen == [None]


def test_a_thread_started_with_a_copied_context_does_see_the_profiler(
    make_profiler: Callable[..., Profiler],
) -> None:
    """The documented way round the limitation above: copy the context into the thread."""
    profiler = make_profiler()
    seen: list[Profiler | None] = []

    with use_profiler(profiler):
        context = contextvars.copy_context()
        thread = threading.Thread(target=lambda: context.run(lambda: seen.append(current_profiler())))
        thread.start()
        thread.join(timeout=10)
        assert not thread.is_alive()

    assert seen == [profiler]


def test_two_threads_each_keep_their_own_current_profiler(
    make_profiler: Callable[..., Profiler],
) -> None:
    """The ContextVar is per-context, so two parallel benchmark runs cannot read each other's."""
    first = make_profiler("report", "first")
    second = make_profiler("report", "second")
    barrier = threading.Barrier(2)
    seen: dict[str, Profiler | None] = {}

    def run(name: str, profiler: Profiler) -> None:
        with use_profiler(profiler):
            barrier.wait(timeout=10)
            seen[name] = current_profiler()

    threads = [
        threading.Thread(target=run, args=("first", first)),
        threading.Thread(target=run, args=("second", second)),
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=30)
        assert not thread.is_alive()

    assert seen == {"first": first, "second": second}
    assert current_profiler() is None
