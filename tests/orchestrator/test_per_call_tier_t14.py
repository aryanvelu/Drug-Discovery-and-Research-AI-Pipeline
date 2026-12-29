"""A tiered price is paid per CALL, never on the sum of a model's calls (ticket T14, addition 1).

Claude Haiku 5.5 is $0.10 / $0.50 per MTok for a prompt of 100,000 tokens or fewer and $0.50 / $2.50
above it. Fifteen genuinely base-tier calls of 10,000 prompt tokens each are fifteen base-tier calls.
Summing them to a 150,000-token "prompt" and pricing *that* overstates the run exactly five times --
both rates are 5x -- while reporting that the $1 report cap was respected.

`tests/orchestrator/test_tiered_prices_20_2.py` already attacks `call_cost_usd`, which prices **one**
call and is correct. The gap it names in its own words at `:382-384`'s sibling test is the step ->
cost path above it: every existing pricing test picks token counts where the per-call and the summed
tiers agree, so nothing observes the difference. These tests pick counts where they disagree, and
assert through the two production callers rather than through the arithmetic helper:

* `bioagents.api.runner.usage_from_steps` -- what the HTTP API reports per request;
* `bioagents.orchestrator.adapters._with_usage` -- what each of agent 19's specialists reports.

**State of this branch.** The shared helper the fix lives in, `orchestrator.models.step_usage`, is
**not on this branch** (its tip is the T11 merge), so both callers still sum first and tier second.
The two tests for that are therefore `xfail(strict=True)` *conditionally*: the condition is whether
`step_usage` exists, so each becomes an ordinary passing test the moment T15 is merged, with no edit
here -- and a strict xfail means a merge that half-fixes it cannot pass quietly either way.

Everything else in this file passes on this branch and must keep passing: unknown is never free, a
genuinely long call really does pay the upper rate, and a model call that failed is reported as an
unknown cost rather than as $0.00.
"""
from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

from bioagents.api.runner import usage_from_steps
from bioagents.config import Settings
from bioagents.orchestrator import models as orchestrator_models
from bioagents.orchestrator.adapters import _with_usage
from bioagents.orchestrator.models import AgentResult, call_cost_usd
from bioagents.steplog.record import StepRecord, utcnow

HAIKU = "claude-haiku-5-5"
UNPRICED = "claude-model-with-no-price-on-file"
PRICES = Settings().model_prices_usd_per_mtok
THRESHOLD = 100_000

#: One base-tier call: a 10,000-token prompt, well under the threshold.
BASE_CALL = {"input_tokens": 10_000, "output_tokens": 500}
CALLS = 15  # fifteen of them sum to 150,000 prompt tokens, which is over it

#: Whether the shared per-call helper of T15 is on this branch. The two tests that depend on it are
#: expected failures without it and ordinary tests with it; nothing here has to be edited on merge.
HAS_STEP_USAGE = hasattr(orchestrator_models, "step_usage")
SUMMED_TIER = (
    "DEFECT (fixed by T15's orchestrator.models.step_usage, which is not on this branch): "
    "usage_from_steps / usage_by_model sum a model's calls and only then choose the price tier, so N "
    "base-tier calls whose SUM passes the 100,000-token threshold are billed at the upper rate -- "
    "exactly 5x. Correct behaviour: price each call's own prompt with call_cost_usd and add the "
    "results. This xfail disappears by itself once step_usage is merged."
)


# ------------------------------------------------------------------------------------- helpers


def llm_step(model: str | None, usage: dict[str, int] | None, *, index: int = 0,
             error: str | None = None) -> StepRecord:
    """One `llm` step as `agent/loop.py` logs it: the model in meta, the usage in meta when there is one.

    A call that errored is logged with its model and **no** usage, which is the edge case addition 1
    is about.
    """
    meta: dict[str, Any] = {}
    if model is not None:
        meta["model"] = model
    if usage is not None:
        meta["usage"] = dict(usage)
    return StepRecord(run_id="run", step_index=index, kind="llm", name=model or "llm", inputs={},
                      output=None, error=error, duration_ms=1, started_at=utcnow(), meta=meta)


def tool_step(name: str = "vector_search", index: int = 0) -> StepRecord:
    return StepRecord(run_id="run", step_index=index, kind="tool", name=name, inputs={}, output=None,
                      duration_ms=1, started_at=utcnow(), meta={})


def base_tier_calls(count: int = CALLS, model: str = HAIKU) -> list[StepRecord]:
    return [llm_step(model, BASE_CALL, index=index) for index in range(count)]


def _adapter_result(records: list[StepRecord], prices: dict[str, Any] | None = None) -> AgentResult:
    """What one specialist would report, through the adapter's own usage helper."""
    # `_with_usage` reads nothing from the env but the price table, so a stub env keeps this test free
    # of a database connection, an embedder and a model client.
    env = SimpleNamespace(deps=SimpleNamespace(
        settings=Settings(model_prices_usd_per_mtok=prices) if prices is not None else Settings()))
    result = AgentResult(agent="targets", status="ok", summary="s")
    return _with_usage(env, result, records)  # type: ignore[arg-type]


def adapter_cost(records: list[StepRecord], prices: dict[str, Any] | None = None) -> float | None:
    return _adapter_result(records, prices).cost_usd


def api_usage(records: list[StepRecord], prices: dict[str, Any] | None = None) -> Any:
    return usage_from_steps(records, prices if prices is not None else PRICES)


# ------------------------------------------------------- what the two tiers cost, for the record


def test_the_stake_fifteen_base_tier_calls_summed_land_in_the_upper_tier() -> None:
    """Not a behaviour test: it fixes the two figures the tests below compare, from `call_cost_usd`.

    The per-call figure is 15 x $0.00125 = $0.01875. Pricing the sum as one 150,000-token prompt gives
    $0.09375. Both rates are five times the base ones, so the overstatement is exactly 5.0x.
    """
    per_call = call_cost_usd(HAIKU, BASE_CALL, PRICES)
    assert per_call is not None
    assert 15 * 10_000 > THRESHOLD and 10_000 < THRESHOLD, "the sum crosses the tier and one call does not"
    summed = call_cost_usd(HAIKU, {"input_tokens": 15 * 10_000, "output_tokens": 15 * 500}, PRICES)
    assert summed is not None
    assert summed == pytest.approx(5.0 * CALLS * per_call)


# -------------------------------------------------------------- the per-call tier, both callers


@pytest.mark.xfail(not HAS_STEP_USAGE, strict=True, reason=SUMMED_TIER)
def test_the_api_prices_each_call_in_its_own_tier() -> None:
    per_call = call_cost_usd(HAIKU, BASE_CALL, PRICES)
    assert per_call is not None
    usage = api_usage(base_tier_calls())
    assert usage.model_calls == CALLS
    assert usage.estimated_usd == pytest.approx(CALLS * per_call)


@pytest.mark.xfail(not HAS_STEP_USAGE, strict=True, reason=SUMMED_TIER)
def test_a_specialist_prices_each_call_in_its_own_tier() -> None:
    per_call = call_cost_usd(HAIKU, BASE_CALL, PRICES)
    assert per_call is not None
    assert adapter_cost(base_tier_calls()) == pytest.approx(CALLS * per_call)


@pytest.mark.xfail(not HAS_STEP_USAGE, strict=True, reason=SUMMED_TIER)
def test_two_base_tier_calls_are_enough_to_see_it_when_each_is_most_of_the_tier() -> None:
    """The smallest case: two 60,000-token calls are two base-tier calls, not one 120,000-token one."""
    call = {"input_tokens": 60_000, "output_tokens": 100}
    per_call = call_cost_usd(HAIKU, call, PRICES)
    assert per_call is not None
    records = [llm_step(HAIKU, call, index=0), llm_step(HAIKU, call, index=1)]
    assert api_usage(records).estimated_usd == pytest.approx(2 * per_call)
    assert adapter_cost(records) == pytest.approx(2 * per_call)


def test_the_accepted_twin_one_genuinely_long_call_does_pay_the_upper_rate() -> None:
    """A "fix" that simply ignored tiers would pass the tests above and fail this one.

    One call with a 150,000-token prompt is a long-prompt call and is billed as one: $0.50 / $2.50.
    """
    long_call = {"input_tokens": 150_000, "output_tokens": 7_500}
    expected = call_cost_usd(HAIKU, long_call, PRICES)
    assert expected == pytest.approx((150_000 * 0.50 + 7_500 * 2.50) / 1_000_000)
    records = [llm_step(HAIKU, long_call)]
    assert api_usage(records).estimated_usd == pytest.approx(expected)
    assert adapter_cost(records) == pytest.approx(expected)


def test_the_accepted_twin_a_flat_priced_model_is_unaffected_by_how_its_calls_are_grouped() -> None:
    """Sonnet is a flat price, so summing is harmless there: the fix must not change this figure."""
    sonnet = Settings().report_model
    call = {"input_tokens": 80_000, "output_tokens": 1_000}
    per_call = call_cost_usd(sonnet, call, PRICES)
    assert per_call is not None
    records = [llm_step(sonnet, call, index=index) for index in range(3)]
    assert api_usage(records).estimated_usd == pytest.approx(3 * per_call)
    assert adapter_cost(records) == pytest.approx(3 * per_call)


# ------------------------------------------------------------------------------- fail closed


def test_no_model_call_means_an_unknown_cost_never_zero() -> None:
    """Nothing was spent only if nothing was spent; `0.0` here would read as a priced, free run."""
    for records in ([], [tool_step()], [tool_step(), tool_step("submit_report", 1)]):
        usage = api_usage(records)
        assert usage.estimated_usd is None
        assert usage.estimated_usd != 0.0
        assert usage.model_calls == 0
        assert adapter_cost(records) is None
        assert adapter_cost(records) != 0.0


def test_one_unpriced_model_makes_the_whole_cost_unknown() -> None:
    """Agent 19 treats an unknown cost as the budget exceeded, so unknown must never arrive as free."""
    records = [llm_step(HAIKU, BASE_CALL, index=0), llm_step(UNPRICED, BASE_CALL, index=1)]
    usage = api_usage(records)
    assert usage.estimated_usd is None
    assert usage.estimated_usd != 0.0
    assert set(usage.by_model) == {HAIKU, UNPRICED}, "the unpriced model is still reported, not dropped"
    assert adapter_cost(records) is None
    assert adapter_cost(records) != 0.0


def test_a_price_table_with_no_entry_at_all_gives_an_unknown_cost() -> None:
    records = base_tier_calls(2)
    assert api_usage(records, prices={}).estimated_usd is None
    assert adapter_cost(records, prices={}) is None


# ------------------------------------------------- the edge case T15 changed: a failed model call


def test_the_api_reports_a_failed_model_call_as_an_unknown_cost_rather_than_free() -> None:
    """`agent/loop.py` logs an `llm` step with its model and NO usage when the call errors.

    The fail-open alternative is to report that specialist's run as costing $0.00, which reads as "a
    free run" in the ledger and in the report's own cost line. Unknown is the honest answer.
    """
    records = [llm_step(HAIKU, None, error="APITimeoutError")]
    usage = api_usage(records)
    assert usage.estimated_usd is None
    assert usage.estimated_usd != 0.0
    assert usage.model_calls == 0, "a call with no usage recorded is not counted as a measured call"


@pytest.mark.xfail(
    not HAS_STEP_USAGE,
    strict=True,
    reason="DEFECT (fixed by T15's step_usage, not on this branch): adapters.usage_by_model inserts a "
           "zero-token entry for a model whose llm step carried no usage, so `_with_usage` finds a "
           "non-empty by_model and reports cost_usd 0.0 for a specialist whose only model call FAILED. "
           "Reporting a failed run as free is the fail-open direction. Correct behaviour: no usage "
           "recorded means the cost is unknown (None), as api/runner.py already reports it.",
)
def test_a_specialist_whose_only_model_call_failed_reports_an_unknown_cost_not_free() -> None:
    records = [llm_step(HAIKU, None, error="APITimeoutError")]
    cost = adapter_cost(records)
    assert cost is None
    assert cost != 0.0


def test_a_failed_call_beside_a_successful_one_still_prices_the_successful_one() -> None:
    """The accepted twin: one failed call must not make a whole specialist's spend unknown."""
    records = [llm_step(HAIKU, BASE_CALL, index=0), llm_step(HAIKU, None, index=1, error="APIError")]
    per_call = call_cost_usd(HAIKU, BASE_CALL, PRICES)
    assert per_call is not None
    assert api_usage(records).estimated_usd == pytest.approx(per_call)
    assert adapter_cost(records) == pytest.approx(per_call)


# ------------------------------------------------------------------ what each caller reports back


def test_both_callers_report_the_same_token_counts_per_model() -> None:
    """One helper now serves both, so their per-model token totals must agree call for call."""
    records = base_tier_calls(3) + [llm_step(Settings().report_model, {"input_tokens": 7, "output_tokens": 1}, index=3)]
    # One helper (orchestrator.models.step_usage) now serves both callers, so this compares the two
    # public paths rather than the adapter's old private usage_by_model, which T15 deleted with it.
    assert api_usage(records).by_model == _adapter_result(records).usage


def test_a_guard_or_tool_step_contributes_nothing_to_the_cost() -> None:
    records = [tool_step(index=0), llm_step(HAIKU, BASE_CALL, index=1), tool_step("submit", 2)]
    per_call = call_cost_usd(HAIKU, BASE_CALL, PRICES)
    assert api_usage(records).estimated_usd == pytest.approx(per_call)
    assert api_usage(records).model_calls == 1
