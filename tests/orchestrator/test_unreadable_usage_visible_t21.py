"""An `llm` step whose usage cannot be read is visible to the caller, not silently dropped (T21 finding 1).

`step_usage` skipped two kinds of `llm` step without a word: one whose `meta` is not a mapping, and one
with no `meta["usage"]` mapping. Both are model calls the API really made; dropping them means the run's
reported cost and token counts **understate** what it spent, and nothing in the result said so. That is a
fail-open: a report can overrun its budget while reporting that it did not, which is the same class of
defect as the summed-tier bug T15 fixed in this very function.

The fix is additive -- `StepUsage.unreadable_steps` -- so the two existing callers
(`api.runner.usage_from_steps`, `orchestrator.adapters._with_usage`) read exactly the fields they always
read and need no change. These tests assert the count, the log line, and, in the other direction, that
nothing legitimate is now counted as unreadable:

* a well-formed `llm` step counts 0 (the guard does not fire on correct input);
* a non-`llm` step with no usage counts 0 -- a `tool` or `guard` step was never a model call;
* usage present but with junk *values* counts 0 -- that usage was readable, and `_step_tokens` already
  floors the unreadable values at 0, so the call is still a priced call;
* the existing callers still work on a record set holding both kinds.
"""
from __future__ import annotations

import logging
from types import SimpleNamespace
from typing import Any

from bioagents.api.runner import usage_from_steps
from bioagents.config import Settings
from bioagents.orchestrator.models import StepUsage, step_usage
from bioagents.steplog.record import StepRecord, utcnow

HAIKU = "claude-haiku-5-5"
PRICES = Settings().model_prices_usd_per_mtok
GOOD_USAGE = {"input_tokens": 1_000, "output_tokens": 200}


def step(kind: str, *, model: str | None = HAIKU, usage: dict[str, Any] | None = None,
         index: int = 0) -> StepRecord:
    """One step record as `agent/loop.py` logs it."""
    meta: dict[str, Any] = {}
    if model is not None:
        meta["model"] = model
    if usage is not None:
        meta["usage"] = dict(usage)
    return StepRecord(run_id="run", step_index=index, kind=kind, name=model or kind, inputs={},
                      output=None, error=None, duration_ms=1, started_at=utcnow(), meta=meta)


# ------------------------------------------------------------- the drop is now visible


def test_an_llm_step_with_no_usage_is_counted_as_unreadable() -> None:
    """A call that failed before the API answered is logged with a model and no usage. It is reported."""
    counted = step_usage([step("llm", usage=None)], PRICES)

    assert counted.unreadable_steps == 1
    assert counted.model_calls == 0  # its tokens are unknown and are not guessed at
    assert counted.by_model == {}
    assert counted.cost_usd is None


def test_an_llm_step_whose_meta_is_not_a_mapping_is_counted_as_unreadable() -> None:
    """The other skip: `meta` is there but is not a mapping at all."""
    record = SimpleNamespace(kind="llm", name=HAIKU, meta="not-a-mapping")

    counted = step_usage([record], PRICES)

    assert counted.unreadable_steps == 1
    assert counted.model_calls == 0


def test_an_llm_step_whose_usage_is_not_a_mapping_is_counted_as_unreadable() -> None:
    """`meta["usage"]` set to a list or a number is as unreadable as an absent one."""
    for junk in ([1, 2], 17, "lots"):
        record = SimpleNamespace(kind="llm", name=HAIKU, meta={"model": HAIKU, "usage": junk})

        counted = step_usage([record], PRICES)

        assert counted.unreadable_steps == 1, junk
        assert counted.model_calls == 0, junk


def test_a_dropped_step_does_not_hide_behind_the_calls_that_worked() -> None:
    """Two priced calls and one unreadable one: the caller sees both the total and the gap in it."""
    records = [
        step("llm", usage=GOOD_USAGE, index=0),
        step("llm", usage=None, index=1),
        step("llm", usage=GOOD_USAGE, index=2),
    ]

    counted = step_usage(records, PRICES)

    assert counted.model_calls == 2
    assert counted.unreadable_steps == 1
    assert counted.by_model[HAIKU]["input_tokens"] == 2_000
    assert counted.cost_usd is not None and counted.cost_usd > 0


def test_every_unreadable_step_is_counted_not_just_the_first() -> None:
    """Three dropped calls are three, so a caller can tell one lost call from a run full of them."""
    records = [step("llm", usage=None, index=i) for i in range(3)]

    assert step_usage(records, PRICES).unreadable_steps == 3


def test_the_drop_is_logged_at_warning_level(caplog: Any) -> None:
    """The existing logging path says it happened, for a run nobody is inspecting the return value of."""
    with caplog.at_level(logging.WARNING, logger="bioagents.orchestrator.models"):
        step_usage([step("llm", usage=None)], PRICES)

    assert [record.levelname for record in caplog.records] == ["WARNING"]
    assert "usage" in caplog.records[0].getMessage()


# --------------------------------------------------- accepted twins: correct input is not flagged


def test_a_well_formed_llm_step_counts_no_unreadable_steps() -> None:
    """The ordinary case, with the same shape as the flagged one, asserted to pass clean."""
    counted = step_usage([step("llm", usage=GOOD_USAGE)], PRICES)

    assert counted.unreadable_steps == 0
    assert counted.model_calls == 1
    assert counted.by_model[HAIKU]["input_tokens"] == 1_000
    assert counted.cost_usd is not None


def test_a_non_llm_step_without_usage_is_not_unreadable() -> None:
    """A `tool` or `guard` step carries no usage because it is not a model call. Not a defect.

    This is the over-wide direction: a run holds far more tool steps than llm steps, so counting them
    would report a dozen "missing" calls on every healthy run and make the real signal worthless.
    """
    records = [
        step("tool", model=None, usage=None, index=0),
        step("guard", model=None, usage=None, index=1),
        step("llm", usage=GOOD_USAGE, index=2),
    ]

    counted = step_usage(records, PRICES)

    assert counted.unreadable_steps == 0
    assert counted.model_calls == 1


def test_an_empty_record_list_reports_nothing_unreadable() -> None:
    """No steps is not a dropped step."""
    counted = step_usage([], PRICES)

    assert counted.unreadable_steps == 0
    assert counted.model_calls == 0
    assert counted.cost_usd is None


def test_unreadable_values_inside_a_readable_usage_mapping_are_not_a_drop() -> None:
    """`{"input_tokens": "lots"}` is a readable usage mapping holding a junk value.

    `_step_tokens` already floors such a value at 0 and the call is still counted and priced, so this is
    not a dropped step and must not be reported as one.
    """
    counted = step_usage([step("llm", usage={"input_tokens": "lots", "output_tokens": 200})], PRICES)

    assert counted.unreadable_steps == 0
    assert counted.model_calls == 1
    assert counted.by_model[HAIKU]["input_tokens"] == 0
    assert counted.by_model[HAIKU]["output_tokens"] == 200


def test_a_healthy_run_logs_no_warning(caplog: Any) -> None:
    """The accepted twin for the log line: a run with nothing wrong says nothing."""
    with caplog.at_level(logging.WARNING, logger="bioagents.orchestrator.models"):
        step_usage([step("llm", usage=GOOD_USAGE, index=0), step("tool", model=None, index=1)], PRICES)

    assert caplog.records == []


# ------------------------------------------------- the two existing callers are unchanged


def test_the_field_is_additive_so_existing_construction_still_works() -> None:
    """`StepUsage` built with its four original fields still constructs, and defaults the new one."""
    usage = StepUsage(by_model={}, model_calls=0, unpriced_call=False, cost_usd=None)

    assert usage.unreadable_steps == 0


def test_usage_from_steps_still_reports_the_calls_it_could_read() -> None:
    """The API's summary is unchanged in shape and in the numbers it already reported."""
    records = [step("llm", usage=GOOD_USAGE, index=0), step("llm", usage=None, index=1)]

    summary = usage_from_steps(records, PRICES)

    assert summary.model_calls == 1
    assert summary.input_tokens == 1_000
    assert summary.output_tokens == 200
    assert summary.estimated_usd is not None
