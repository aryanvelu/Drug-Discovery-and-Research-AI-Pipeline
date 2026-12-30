"""Tiered model prices (contract 20.2), adversarially: no network, no database, no key, no real model.

Since the owner's 2026-12-29 decision a price in `Settings.model_prices_usd_per_mtok` is either a flat
`(input, output)` pair or a tiered `(input, output, threshold_tokens, input_above, output_above)` tuple, and
`claude-haiku-5-5` is tiered: $0.10 / $0.50 per MTok up to a 100,000-token prompt, $0.50 / $2.50 above it.

Guarantees attacked here:
- the boundary itself: a prompt of exactly `threshold_tokens` pays the base rates and one token more pays the
  upper rates (an off-by-one here misprices every long call by five times);
- the tier is chosen by `input_tokens + cache_read_tokens + cache_write_tokens`, not `input_tokens` alone -- the
  API reports `input_tokens` as the uncached remainder, so a long cached prompt arrives as a small one;
- a flat two-item price still behaves exactly as it did (the accepted twin for the tiering change);
- an unpriced model, and a price tuple of an unexpected length, both give `None`, so agent 19's budget treats
  the cost as unknown and fails closed; unknown is never read as free;
- the superseded 5-5 ids still price, so pinning one through the environment does not fail a report closed.
"""
from __future__ import annotations

import pytest
from pydantic import ValidationError

from bioagents.agents.orchestrator import Budget, BudgetedLLM, BudgetExceeded
from bioagents.config import Settings, load_settings
from bioagents.llm.fake import FakeLLMClient, text_response
from bioagents.llm.types import LLMRequest, Message, Usage
from bioagents.orchestrator.models import call_cost_usd, estimate_cost

HAIKU, SONNET, OPUS, FABLE = "claude-haiku-5-5", "claude-sonnet-5-6", "claude-opus-5-6", "claude-fable-5-1"
OLD_SONNET, OLD_OPUS = "claude-sonnet-5-5", "claude-opus-5-5"
PRICES = Settings().model_prices_usd_per_mtok

THRESHOLD = 100_000       # tokens of prompt Haiku's base tier covers
BASE_IN, BASE_OUT = 0.10, 0.50
ABOVE_IN, ABOVE_OUT = 0.50, 2.50


def request(model: str = HAIKU, max_tokens: int = 16_000) -> LLMRequest:
    return LLMRequest(model=model, system="s", messages=[Message(role="user", content="q")], max_tokens=max_tokens)


def dollars(tokens: float, rate_per_mtok: float) -> float:
    return tokens * rate_per_mtok / 1_000_000


# ====================================================================== the shape of the table


def test_haiku_is_the_tiered_price_and_the_others_are_flat_pairs() -> None:
    assert PRICES[HAIKU] == pytest.approx((BASE_IN, BASE_OUT, THRESHOLD, ABOVE_IN, ABOVE_OUT))
    assert PRICES[HAIKU][2] == THRESHOLD  # the threshold is a token count, not a price
    for model in (SONNET, OPUS, FABLE, OLD_SONNET, OLD_OPUS):
        assert len(PRICES[model]) == 2, model


def test_the_first_two_items_are_the_base_rates_in_both_shapes() -> None:
    """Contract 20.2: code that indexes price[0] / price[1] (Budget.projected_cost does) keeps working, so the
    base rates must stay first in a tiered tuple rather than, say, the average or the upper pair."""
    for model, price in PRICES.items():
        base = call_cost_usd(model, {"input_tokens": 1_000, "output_tokens": 1_000}, PRICES)
        assert base == pytest.approx(dollars(1_000, price[0]) + dollars(1_000, price[1])), model


def test_a_tiered_price_of_an_unexpected_length_is_refused_by_the_settings_field() -> None:
    """The first line of defence: a three-item price is neither shape, so it never reaches the cost code."""
    with pytest.raises(ValidationError):
        Settings(model_prices_usd_per_mtok={HAIKU: (0.10, 0.50, 100_000)})
    with pytest.raises(ValidationError):
        Settings(model_prices_usd_per_mtok={HAIKU: (0.10,)})


# ====================================================================== the boundary


def test_a_prompt_of_exactly_the_threshold_pays_the_base_rate_and_one_more_token_pays_the_upper_rate() -> None:
    at = call_cost_usd(HAIKU, {"input_tokens": THRESHOLD}, PRICES)
    over = call_cost_usd(HAIKU, {"input_tokens": THRESHOLD + 1}, PRICES)
    assert at == pytest.approx(dollars(THRESHOLD, BASE_IN))            # 100,000 x $0.10/M = $0.01
    assert over == pytest.approx(dollars(THRESHOLD + 1, ABOVE_IN))     # 100,001 x $0.50/M
    # the one extra token multiplies the bill by about five: the tier, not the token, is what moved
    assert over > 4.9 * at
    # and the token below the boundary is still base-rated, so the step is exactly at threshold + 1
    assert call_cost_usd(HAIKU, {"input_tokens": THRESHOLD - 1}, PRICES) == pytest.approx(
        dollars(THRESHOLD - 1, BASE_IN))


def test_the_output_rate_switches_at_the_same_boundary() -> None:
    """Output tokens are not part of the prompt, but they are billed at the tier the prompt selected."""
    at = call_cost_usd(HAIKU, {"input_tokens": THRESHOLD, "output_tokens": 1_000}, PRICES)
    over = call_cost_usd(HAIKU, {"input_tokens": THRESHOLD + 1, "output_tokens": 1_000}, PRICES)
    assert at == pytest.approx(dollars(THRESHOLD, BASE_IN) + dollars(1_000, BASE_OUT))
    assert over == pytest.approx(dollars(THRESHOLD + 1, ABOVE_IN) + dollars(1_000, ABOVE_OUT))


def test_output_tokens_alone_never_push_a_prompt_into_the_upper_tier() -> None:
    """A million output tokens with an empty prompt stay at the base output rate: the tier reads the prompt."""
    assert call_cost_usd(HAIKU, {"output_tokens": 1_000_000}, PRICES) == pytest.approx(dollars(1_000_000, BASE_OUT))


# ====================================================================== the tier is chosen by the whole prompt


def test_the_tier_is_chosen_by_the_sum_of_input_and_both_cache_counts() -> None:
    """The subtle case: the API reports `input_tokens` as the uncached remainder only, so a 101,000-token prompt
    served almost entirely from cache arrives as 1,000 input tokens beside large cache counts. Pricing that as a
    short prompt would undercount a call Anthropic bills at the long-prompt rates."""
    usage = {"input_tokens": 1_000, "cache_read_tokens": 99_000, "cache_write_tokens": 1_000}
    billable = 1_000 + 0.1 * 99_000 + 1.25 * 1_000  # 12,150 input-equivalent tokens
    assert call_cost_usd(HAIKU, usage, PRICES) == pytest.approx(dollars(billable, ABOVE_IN))
    # the mutation this guards against: reading only input_tokens (1,000) would price it at a fifth
    assert call_cost_usd(HAIKU, usage, PRICES) != pytest.approx(dollars(billable, BASE_IN))


@pytest.mark.parametrize("usage", [
    {"input_tokens": 100_001},
    {"cache_read_tokens": 100_001},
    {"cache_write_tokens": 100_001},
    {"input_tokens": 50_000, "cache_read_tokens": 50_001},
    {"input_tokens": 1, "cache_read_tokens": 50_000, "cache_write_tokens": 50_000},
    {"cache_read_tokens": 100_000, "cache_write_tokens": 1},
])
def test_every_way_of_passing_the_threshold_selects_the_upper_tier(usage: dict[str, int]) -> None:
    prompt = usage.get("input_tokens", 0) + usage.get("cache_read_tokens", 0) + usage.get("cache_write_tokens", 0)
    assert prompt == 100_001, "each case is one token past the threshold"
    billable = (usage.get("input_tokens", 0) + 0.1 * usage.get("cache_read_tokens", 0)
                + 1.25 * usage.get("cache_write_tokens", 0))
    assert call_cost_usd(HAIKU, usage, PRICES) == pytest.approx(dollars(billable, ABOVE_IN))


@pytest.mark.parametrize("usage", [
    {"input_tokens": 100_000},
    {"input_tokens": 1_000, "cache_read_tokens": 98_000, "cache_write_tokens": 1_000},
    {"cache_read_tokens": 100_000},
])
def test_a_whole_prompt_at_or_under_the_threshold_stays_on_the_base_rate(usage: dict[str, int]) -> None:
    """The accepted twin for the test above: small cache counts must not be read as a long prompt."""
    billable = (usage.get("input_tokens", 0) + 0.1 * usage.get("cache_read_tokens", 0)
                + 1.25 * usage.get("cache_write_tokens", 0))
    assert call_cost_usd(HAIKU, usage, PRICES) == pytest.approx(dollars(billable, BASE_IN))


def test_estimate_cost_prices_each_model_in_its_own_tier() -> None:
    """A report mixing a long Haiku loop with Sonnet drafting: each model's total is priced on its own shape."""
    usage = {HAIKU: {"input_tokens": 200_000, "output_tokens": 2_000},
             SONNET: {"input_tokens": 200_000, "output_tokens": 2_000}}
    expected = (dollars(200_000, ABOVE_IN) + dollars(2_000, ABOVE_OUT)
                + dollars(200_000, 2.0) + dollars(2_000, 10.0))
    assert estimate_cost(usage, PRICES) == pytest.approx(expected)


# ====================================================================== flat prices are unchanged


@pytest.mark.parametrize("model, rate_in, rate_out", [(SONNET, 2.0, 10.0), (OPUS, 4.0, 20.0), (FABLE, 10.0, 50.0)])
@pytest.mark.parametrize("prompt", [0, 1, THRESHOLD, THRESHOLD + 1, 5_000_000])
def test_an_untiered_price_charges_one_rate_at_every_prompt_size(model: str, rate_in: float, rate_out: float,
                                                                 prompt: int) -> None:
    """The accepted twin for the tiering change: a two-item price has no threshold, so no prompt size changes it."""
    usage = {"input_tokens": prompt, "output_tokens": 1_000}
    assert call_cost_usd(model, usage, PRICES) == pytest.approx(
        dollars(prompt, rate_in) + dollars(1_000, rate_out))


def test_an_untiered_price_given_directly_behaves_as_it_did_before_tiering() -> None:
    flat = {"m": (3.0, 15.0)}
    for prompt in (0, THRESHOLD, THRESHOLD + 1, 10_000_000):
        assert call_cost_usd("m", {"input_tokens": prompt}, flat) == pytest.approx(dollars(prompt, 3.0))


def test_a_tier_threshold_can_sit_anywhere_not_only_at_one_hundred_thousand() -> None:
    """The threshold is read from the price, never assumed: a table with a different one is honoured."""
    priced = {"m": (1.0, 2.0, 10, 4.0, 8.0)}
    assert call_cost_usd("m", {"input_tokens": 10}, priced) == pytest.approx(dollars(10, 1.0))
    assert call_cost_usd("m", {"input_tokens": 11}, priced) == pytest.approx(dollars(11, 4.0))


# ====================================================================== unknown prices fail closed


@pytest.mark.parametrize("price", [
    (0.10, 0.50, 100_000),            # three items: a threshold with no rates after it
    (0.10, 0.50, 100_000, 0.50),      # four: the output rate above the threshold is missing
    (0.10, 0.50, 100_000, 0.50, 2.50, 9.0),  # six: an item nobody can read
    (0.10,),
    (),
])
def test_a_price_tuple_of_an_unexpected_length_gives_no_cost_rather_than_a_guess(price: tuple[float, ...]) -> None:
    assert call_cost_usd("m", {"input_tokens": 1_000}, {"m": price}) is None
    # and it poisons a total, so nothing downstream reads the rest of the report as the whole cost
    assert estimate_cost({"m": {"input_tokens": 1_000}, HAIKU: {"input_tokens": 10}}, {"m": price, **PRICES}) is None


@pytest.mark.parametrize("usage", [{}, {"input_tokens": 0}, {"input_tokens": 1_000_000}])
def test_an_unpriced_model_costs_none_not_zero(usage: dict[str, int]) -> None:
    """Unknown must never be read as free: `None`, not 0.0, at every usage including an empty one."""
    cost = call_cost_usd("claude-mystery-9", usage, PRICES)
    assert cost is None and cost != 0.0


def test_an_unpriced_model_is_refused_by_the_budget_before_the_request_is_sent() -> None:
    b = Budget.from_settings(Settings())
    fake = FakeLLMClient([text_response("ok")])
    with pytest.raises(BudgetExceeded):
        BudgetedLLM(fake, b).complete(request("claude-mystery-9"))
    assert fake.requests == [] and b.steps == 0
    assert "cost unknown" in (b.stop_reason or "")


def test_an_unreadable_price_stops_the_report_as_soon_as_it_is_measured() -> None:
    """A price agent 19 cannot read is not a free model: the cost is unknown, which the budget treats as
    exceeded, so NOT EVEN THE FIRST CALL is sent.

    This test used to record the opposite and say so: the first call went out, because the projection
    read `price[0]` / `price[1]`, which a malformed tuple may still carry. T20 made the projection ask
    `_rates_for_prompt` -- the one reader of a price shape, shared with `call_cost_usd` -- which returns
    None for a shape it cannot read, and `_spend_stop` now refuses on None rather than coercing it to
    $0.00. A model that IS in `prices` but priced unreadably was the one path where an unknown cost
    could still have been spent as if it were free.

    `Settings` validation already refuses a three-item price (line 62), so this shape is reachable only
    by mutating `b.prices` as below -- which is the point: the budget must not rely on that validation.
    """
    b = Budget.from_settings(Settings())
    b.prices["m"] = (0.10, 0.50, 100_000)  # type: ignore[assignment]
    fake = FakeLLMClient([text_response("ok", usage=Usage(input_tokens=1_000)), text_response("ok")])
    llm = BudgetedLLM(fake, b)
    with pytest.raises(BudgetExceeded):
        llm.complete(request("m"))
    assert fake.requests == [], "an unreadable price must stop the call, not bill it as free"
    assert "cost unknown" in (b.stop_reason or "")


# ====================================================================== the superseded ids still price


@pytest.mark.parametrize("old, new", [(OLD_SONNET, SONNET), (OLD_OPUS, OPUS)])
def test_a_superseded_id_prices_exactly_as_its_replacement_does(old: str, new: str) -> None:
    """Contract 20.2: the 5-6 generation is the same price, and the 5-5 rows stay so a pinned id still prices."""
    usage = {"input_tokens": 120_000, "cache_read_tokens": 30_000, "cache_write_tokens": 5_000,
             "output_tokens": 4_000}
    assert call_cost_usd(old, usage, PRICES) == pytest.approx(call_cost_usd(new, usage, PRICES))
    assert call_cost_usd(old, usage, PRICES) is not None


@pytest.mark.parametrize("env, field", [
    ("REPORT_MODEL", "report_model"),
    ("CRITIC_MODEL", "critic_model"),
    ("REASONING_MODEL", "reasoning_model"),
])
@pytest.mark.parametrize("pinned", [OLD_SONNET, OLD_OPUS])
def test_pinning_a_superseded_id_does_not_fail_the_budget_closed(tmp_path, env: str, field: str,
                                                                 pinned: str) -> None:
    settings = load_settings(env_file=tmp_path / "missing.env", environ={env: pinned})
    assert getattr(settings, field) == pinned
    b = Budget.from_settings(settings)
    fake = FakeLLMClient([text_response("ok", usage=Usage(input_tokens=1_000))])
    BudgetedLLM(fake, b).complete(request(pinned))  # sent, not refused for an unknown cost
    assert len(fake.requests) == 1 and b.stop_reason is None
    assert b.cost_usd() == pytest.approx(dollars(1_000, 2.0 if "sonnet" in pinned else 4.0))


# ====================================================================== what tiering does NOT yet fix


def test_the_projection_still_prices_a_long_haiku_call_at_the_base_tier() -> None:
    """Recorded, not endorsed: contract 20.2 lists this as still outstanding. `Budget.projected_cost` reads
    price[0] / price[1], so a call whose prompt is already far above 100K is projected at a fifth of what it
    will cost, and one very long Haiku call can still be admitted on an under-projection. Measured spend is
    correct; only the pre-call projection is not. When the projection is fixed, this test should fail and be
    replaced by its upper-tier expectation."""
    b = Budget.from_settings(Settings())
    first = request(HAIKU, max_tokens=4_000)
    b.after_call(HAIKU, Usage(input_tokens=500_000), first)  # the loop's previous call: a 500K-token prompt
    later = first.model_copy(update={"messages": [*first.messages, Message(role="assistant", content="a"),
                                                 Message(role="user", content="b")]})
    base_tier = (500_000 * 1.25 * BASE_IN + 4_000 * BASE_OUT) / 1_000_000
    upper_tier = (500_000 * 1.25 * ABOVE_IN + 4_000 * ABOVE_OUT) / 1_000_000
    # T20 fixed this: the projection now reads the tier from the same prompt size it already looks up,
    # so the pre-send guard and the measured cost agree. Before the fix it projected `base_tier` and
    # the $1 cap could be crossed by the very call the guard exists to stop -- admitted at $0.0208,
    # billed at $0.0850 -- with the overshoot visible only on the next call.
    assert b.projected_cost(later) == pytest.approx(upper_tier)
    assert upper_tier == pytest.approx(5 * base_tier)
    # the measured cost of that same call, by contrast, is already the upper tier
    assert b.cost_usd() == pytest.approx(dollars(500_000, ABOVE_IN))
