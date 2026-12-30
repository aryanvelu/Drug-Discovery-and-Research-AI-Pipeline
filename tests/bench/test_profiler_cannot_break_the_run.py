"""The profiler must never break, or misreport, the run it is only watching.

`record_llm`, `record_http` and `record_db` all clamp bad input instead of raising, for that
reason. `phase()` is the one recorder that builds its model inside a `finally`, so a name
`PhaseTiming` refuses used to raise *at the end of the measured block* -- and, worse, replaced the
exception of a block that failed, leaving the real failure only as `__context__`.

These three tests arrived as strict xfails pinning those defects. The defects are fixed, so they
are now plain assertions of the fixed behaviour: `phase()` substitutes a placeholder name at entry
(before the `yield`, so the `finally` cannot raise), and a negative cost is clamped at the
recorder. Keep them as the regression guard -- the failure mode they describe is silent, and a
measurement harness that eats the exception it was timing is worse than no harness.
"""
from __future__ import annotations

from collections.abc import Callable

import pytest

from bioagents.bench import Profiler


def test_a_phase_with_an_empty_name_does_not_break_the_run_it_is_measuring(
    make_profiler: Callable[..., Profiler],
) -> None:
    profiler = make_profiler()
    with profiler.phase(""):
        pass
    # It is recorded under a placeholder rather than lost, and the block comes out cleanly.
    phases = {p.name: p for p in profiler.snapshot().phases}
    assert "" not in phases
    assert phases["unnamed"].count == 1


def test_a_phase_with_an_empty_name_does_not_mask_the_blocks_own_exception(
    make_profiler: Callable[..., Profiler],
) -> None:
    """The serious one: an exception raised in `finally` would replace the measured block's own."""
    profiler = make_profiler()
    real_failure = ValueError("the data layer gave up")
    with pytest.raises(ValueError) as caught:
        with profiler.phase(""):
            raise real_failure
    assert caught.value is real_failure
    # The failing block is still timed -- the phase total is "time spent trying".
    assert {p.name for p in profiler.snapshot().phases} == {"unnamed"}


@pytest.mark.parametrize("blank", ["", "   ", "\t", "\n"])
def test_a_whitespace_only_phase_name_is_treated_the_same_as_an_empty_one(
    make_profiler: Callable[..., Profiler], blank: str
) -> None:
    """min_length=1 would accept '   ', so a bare falsiness check would still raise on the strip."""
    profiler = make_profiler()
    with profiler.phase(blank):
        pass
    assert {p.name for p in profiler.snapshot().phases} == {"unnamed"}


def test_a_real_phase_name_is_untouched(make_profiler: Callable[..., Profiler]) -> None:
    """The accepted twin: the placeholder must not swallow names that are perfectly good."""
    profiler = make_profiler()
    for name in ("retrieval", " padded ", "unnamed"):
        with profiler.phase(name):
            pass
    assert {p.name for p in profiler.snapshot().phases} == {"retrieval", " padded ", "unnamed"}


def test_a_negative_cost_cannot_be_recorded(make_profiler: Callable[..., Profiler]) -> None:
    profiler = make_profiler()
    profiler.record_llm(model="claude-haiku-5-5", input_tokens=10, cost_usd=-5.0)
    total = profiler.snapshot().total_cost_usd
    assert total == pytest.approx(0.0)


def test_clamping_a_negative_cost_does_not_raise_out_of_the_recorder(
    make_profiler: Callable[..., Profiler],
) -> None:
    """cost_usd is ge=0 now, so letting that validation fire would be the same class of bug."""
    profiler = make_profiler()
    profiler.record_llm(model="claude-haiku-5-5", cost_usd=-1.0)
    profiler.record_llm(model="claude-haiku-5-5", cost_usd=2.0)
    assert profiler.snapshot().total_cost_usd == pytest.approx(2.0)


def test_an_unknown_cost_is_still_unknown_and_not_clamped_to_zero(
    make_profiler: Callable[..., Profiler],
) -> None:
    """The twin for the clamp: None must survive it. Unknown is not free."""
    profiler = make_profiler()
    profiler.record_llm(model="claude-haiku-5-5", cost_usd=None)
    profiler.record_llm(model="claude-haiku-5-5", cost_usd=3.0)
    assert profiler.snapshot().total_cost_usd is None
