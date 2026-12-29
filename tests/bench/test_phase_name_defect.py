"""A probe: what happens when `phase()` is given a name `PhaseTiming` refuses.

`Profiler.record_llm`, `record_http` and `record_db` all clamp bad numbers instead of raising,
because the profiler must never abort a run it is only watching. `phase()` does not follow that
rule: `PhaseTiming.name` is `Field(min_length=1)`, and `_add_phase` builds the model inside the
context manager's `finally`, so an empty name raises *at the end of the measured block*.

Both tests below are strict xfails describing the behaviour the harness should have. They are not
hypothetical inputs: `with profiler.phase(step.name)` over a step whose name happens to be blank is
exactly how this arrives, and the second case is the serious one -- an exception raised in `finally`
replaces the exception the measured block raised, so the profiler destroys the failure it was
supposed to be timing.
"""
from __future__ import annotations

from collections.abc import Callable

import pytest

from bioagents.bench import Profiler


@pytest.mark.xfail(
    strict=True,
    reason=(
        "DEFECT: profile.py:148-156 builds PhaseTiming(name=...) inside phase()'s finally, and "
        "record.py:43 requires min_length=1, so phase('') raises ValidationError out of a block "
        "that succeeded. Every other record_* method clamps rather than raising."
    ),
)
def test_a_phase_with_an_empty_name_does_not_break_the_run_it_is_measuring(
    make_profiler: Callable[..., Profiler],
) -> None:
    profiler = make_profiler()
    with profiler.phase(""):
        pass
    # Whatever it decides to do with the name, the measured block must come out cleanly.
    profiler.snapshot()


@pytest.mark.xfail(
    strict=True,
    reason=(
        "DEFECT: the ValidationError is raised from phase()'s finally, so it REPLACES the "
        "exception the measured block raised. The real failure is reported only as __context__."
    ),
)
def test_a_phase_with_an_empty_name_does_not_mask_the_blocks_own_exception(
    make_profiler: Callable[..., Profiler],
) -> None:
    profiler = make_profiler()
    real_failure = ValueError("the data layer gave up")
    with pytest.raises(ValueError) as caught:
        with profiler.phase(""):
            raise real_failure
    assert caught.value is real_failure


@pytest.mark.xfail(
    strict=True,
    reason=(
        "DEFECT (lesser): record.py:69 declares cost_usd with no `ge=0` and profile.py:92-101 does "
        "not clamp it, so a caller-supplied negative cost is stored and makes total_cost_usd "
        "negative -- a spend that reads as a refund. Every other number here is clamped or `ge=0`."
    ),
)
def test_a_negative_cost_cannot_be_recorded(make_profiler: Callable[..., Profiler]) -> None:
    profiler = make_profiler()
    profiler.record_llm(model="claude-haiku-5-5", input_tokens=10, cost_usd=-5.0)
    total = profiler.snapshot().total_cost_usd
    assert total is not None
    assert total >= 0.0
