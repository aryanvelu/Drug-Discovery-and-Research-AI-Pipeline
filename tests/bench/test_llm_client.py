"""ProfilingLLMClient: it must measure a model call without changing it in any way.

The first two tests are the critical ones. A profiler that perturbs the thing it measures is worse
than no profiler, so the wrapped client's response object is asserted to come back by identity
(`is`) and the request is asserted to arrive at the inner client untouched.

The model is always the repo's own `FakeLLMClient`; no key, no network, no real provider.
"""
from __future__ import annotations

from collections.abc import Callable

import pytest

from bioagents.bench import Profiler, ProfilingLLMClient
from bioagents.llm import LLMClient, LLMRequest, LLMResponse, Message
from bioagents.llm.errors import LLMTimeoutError
from bioagents.llm.fake import FakeLLMClient

from tests.bench.conftest import PRICES, UNPRICED_MODEL, StepClock

# -- pass-through ----------------------------------------------------------------------------------


def test_the_wrapped_clients_response_object_is_returned_unchanged(
    make_profiler: Callable[..., Profiler],
    make_request: Callable[..., LLMRequest],
    make_response: Callable[..., LLMResponse],
    prices: dict[str, tuple[float, float]],
) -> None:
    scripted = make_response(text="APOE is upregulated [chunk:12]", input_tokens=10, output_tokens=5)
    inner = FakeLLMClient([scripted])
    client = ProfilingLLMClient(inner, make_profiler(), prices, clock=StepClock(0.0, 0.5))

    returned = client.complete(make_request())

    # Identity, not equality: the agent gets the very object its model client produced.
    assert returned is scripted


def test_the_request_reaches_the_wrapped_client_unmodified(
    make_profiler: Callable[..., Profiler],
    make_request: Callable[..., LLMRequest],
    make_response: Callable[..., LLMResponse],
    prices: dict[str, tuple[float, float]],
) -> None:
    request = make_request(system="Cite every claim.", max_tokens=4_096, timeout_s=30.0)
    before = request.model_dump(mode="json")
    inner = FakeLLMClient([make_response()])
    client = ProfilingLLMClient(inner, make_profiler(), prices, clock=StepClock(0.0, 0.5))

    client.complete(request)

    assert inner.requests == [request]
    assert inner.requests[0] is request
    assert request.model_dump(mode="json") == before


def test_a_request_with_no_messages_is_passed_through_as_it_is(
    make_profiler: Callable[..., Profiler],
    make_response: Callable[..., LLMResponse],
    prices: dict[str, tuple[float, float]],
) -> None:
    # The profiler is not a validator: an odd request is the agent's business, not the harness's.
    empty = LLMRequest(model="claude-haiku-5-5", system="", messages=[])
    inner = FakeLLMClient([make_response()])
    client = ProfilingLLMClient(inner, make_profiler(), prices, clock=StepClock(0.0, 0.5))
    client.complete(empty)
    assert inner.requests[0] is empty


def test_inner_hands_back_the_wrapped_client(
    make_profiler: Callable[..., Profiler], prices: dict[str, tuple[float, float]]
) -> None:
    inner = FakeLLMClient([])
    assert ProfilingLLMClient(inner, make_profiler(), prices).inner is inner


def test_several_calls_are_recorded_in_the_order_they_were_made(
    make_profiler: Callable[..., Profiler],
    make_request: Callable[..., LLMRequest],
    make_response: Callable[..., LLMResponse],
    prices: dict[str, tuple[float, float]],
) -> None:
    profiler = make_profiler()
    inner = FakeLLMClient(
        [
            make_response(text="first", stop_reason="tool_use", input_tokens=10),
            make_response(text="second", stop_reason="end_turn", input_tokens=20),
        ]
    )
    client = ProfilingLLMClient(inner, profiler, prices, clock=StepClock(0.0, 0.5))
    client.complete(make_request())
    client.complete(make_request())

    snapshot = profiler.snapshot()
    assert [call.stop_reason for call in snapshot.llm_calls] == ["tool_use", "end_turn"]
    assert [call.input_tokens for call in snapshot.llm_calls] == [10, 20]
    assert snapshot.steps == 2


def test_a_refusal_is_recorded_as_the_providers_own_stop_reason(
    make_profiler: Callable[..., Profiler],
    make_request: Callable[..., LLMRequest],
    make_response: Callable[..., LLMResponse],
    prices: dict[str, tuple[float, float]],
) -> None:
    # A refusal is a normal answer, not an error: it must not be mislabelled "error".
    profiler = make_profiler()
    inner = FakeLLMClient([make_response(stop_reason="refusal", input_tokens=10, output_tokens=1)])
    client = ProfilingLLMClient(inner, profiler, prices, clock=StepClock(0.0, 0.5))
    client.complete(make_request())
    (call,) = profiler.snapshot().llm_calls
    assert call.stop_reason == "refusal"
    assert call.cost_usd is not None


# -- failures --------------------------------------------------------------------------------------


def test_a_raising_call_is_recorded_as_an_error_and_re_raised_unchanged(
    make_profiler: Callable[..., Profiler],
    make_request: Callable[..., LLMRequest],
    prices: dict[str, tuple[float, float]],
) -> None:
    profiler = make_profiler()
    boom = LLMTimeoutError("the provider did not answer in 120s")
    inner = FakeLLMClient([boom])
    client = ProfilingLLMClient(inner, profiler, prices, clock=StepClock(0.0, 2.0))

    with pytest.raises(LLMTimeoutError) as caught:
        client.complete(make_request(model="claude-sonnet-5-5"))

    assert caught.value is boom
    assert type(caught.value) is LLMTimeoutError
    assert caught.value.args == boom.args

    (call,) = profiler.snapshot().llm_calls
    assert call.stop_reason == "error"
    assert call.model == "claude-sonnet-5-5"  # the requested model; the response never arrived
    assert (call.input_tokens, call.output_tokens) == (0, 0)
    assert (call.cache_read_tokens, call.cache_write_tokens) == (0, 0)
    # A failed call was billed something unknowable here, so cost is unknown -- never 0.
    assert call.cost_usd is None
    assert call.duration_ms == pytest.approx(2_000.0)  # the time it spent failing is still measured


def test_a_failed_call_makes_the_whole_profile_cost_unknown(
    make_profiler: Callable[..., Profiler],
    make_request: Callable[..., LLMRequest],
    make_response: Callable[..., LLMResponse],
    prices: dict[str, tuple[float, float]],
) -> None:
    profiler = make_profiler()
    inner = FakeLLMClient([make_response(input_tokens=1_000, output_tokens=100), RuntimeError("socket")])
    client = ProfilingLLMClient(inner, profiler, prices, clock=StepClock(0.0, 0.5))
    client.complete(make_request())
    with pytest.raises(RuntimeError):
        client.complete(make_request())

    snapshot = profiler.snapshot()
    first_cost = snapshot.llm_calls[0].cost_usd
    assert first_cost is not None and first_cost > 0
    assert snapshot.total_cost_usd is None


def test_an_interrupt_is_still_recorded_and_re_raised(
    make_profiler: Callable[..., Profiler],
    make_request: Callable[..., LLMRequest],
    prices: dict[str, tuple[float, float]],
) -> None:
    """Ctrl-C mid-benchmark must still leave the partial measurement behind (the except clause is
    on BaseException, not Exception)."""

    class Interrupting:
        def complete(self, request: LLMRequest) -> LLMResponse:
            raise KeyboardInterrupt("stopped by hand")

    profiler = make_profiler()
    client = ProfilingLLMClient(Interrupting(), profiler, prices, clock=StepClock(0.0, 1.0))
    with pytest.raises(KeyboardInterrupt):
        client.complete(make_request())
    (call,) = profiler.snapshot().llm_calls
    assert call.stop_reason == "error"
    assert call.duration_ms == pytest.approx(1_000.0)


# -- cost ------------------------------------------------------------------------------------------


def test_the_recorded_cost_matches_a_hand_computed_figure(
    make_profiler: Callable[..., Profiler],
    make_request: Callable[..., LLMRequest],
    make_response: Callable[..., LLMResponse],
    prices: dict[str, tuple[float, float]],
) -> None:
    input_tokens, output_tokens, cache_read, cache_write = 1_000, 200, 5_000, 400
    model = "claude-sonnet-5-5"
    profiler = make_profiler()
    inner = FakeLLMClient(
        [
            make_response(
                model=model,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                cache_read_tokens=cache_read,
                cache_write_tokens=cache_write,
            )
        ]
    )
    client = ProfilingLLMClient(inner, profiler, prices, clock=StepClock(0.0, 0.5))
    client.complete(make_request(model=model))

    # The documented weighting: a cache read bills at 0.1x the input rate, a 5-minute cache write at
    # 1.25x, and output at its own rate. Prices are USD per million tokens.
    input_price, output_price = PRICES[model]
    billed_input_tokens = input_tokens + 0.1 * cache_read + 1.25 * cache_write
    expected = (billed_input_tokens * input_price + output_tokens * output_price) / 1_000_000

    (call,) = profiler.snapshot().llm_calls
    assert call.cost_usd == pytest.approx(expected)
    assert expected == pytest.approx(0.006)  # 2000 billed input @ $2/M + 200 output @ $10/M
    assert profiler.snapshot().total_cost_usd == pytest.approx(expected)


def test_cache_reads_are_cheaper_than_the_same_tokens_sent_uncached(
    make_profiler: Callable[..., Profiler],
    make_request: Callable[..., LLMRequest],
    make_response: Callable[..., LLMResponse],
    prices: dict[str, tuple[float, float]],
) -> None:
    """The whole point of the harness: a cached prefix must show up as a smaller number."""

    def cost_for(**usage: int) -> float:
        profiler = make_profiler()
        inner = FakeLLMClient([make_response(model="claude-sonnet-5-5", **usage)])
        ProfilingLLMClient(inner, profiler, prices, clock=StepClock(0.0, 0.5)).complete(
            make_request(model="claude-sonnet-5-5")
        )
        total = profiler.snapshot().total_cost_usd
        assert total is not None
        return total

    uncached = cost_for(input_tokens=10_000)
    cached = cost_for(input_tokens=0, cache_read_tokens=10_000)
    assert cached == pytest.approx(uncached * 0.1)


def test_an_unpriced_model_reports_no_cost_rather_than_zero(
    make_profiler: Callable[..., Profiler],
    make_request: Callable[..., LLMRequest],
    make_response: Callable[..., LLMResponse],
    prices: dict[str, tuple[float, float]],
) -> None:
    profiler = make_profiler()
    inner = FakeLLMClient([make_response(model=UNPRICED_MODEL, input_tokens=100_000, output_tokens=50_000)])
    client = ProfilingLLMClient(inner, profiler, prices, clock=StepClock(0.0, 0.5))
    client.complete(make_request(model=UNPRICED_MODEL))

    snapshot = profiler.snapshot()
    (call,) = snapshot.llm_calls
    assert call.cost_usd is None
    assert call.cost_usd != 0  # unknown must never be read as free: agent 19's budget depends on it
    assert snapshot.total_cost_usd is None
    assert snapshot.metrics()["total_cost_usd"] is None
    # The tokens are still known, so the run is not unmeasurable, only its price is.
    assert snapshot.total_input_tokens == 100_000


def test_one_unpriced_call_makes_a_whole_profile_unknown_even_beside_priced_calls(
    make_profiler: Callable[..., Profiler],
    make_request: Callable[..., LLMRequest],
    make_response: Callable[..., LLMResponse],
    prices: dict[str, tuple[float, float]],
) -> None:
    profiler = make_profiler()
    inner = FakeLLMClient(
        [
            make_response(model="claude-haiku-5-5", input_tokens=1_000, output_tokens=500),
            make_response(model=UNPRICED_MODEL, input_tokens=10, output_tokens=5),
            make_response(model="claude-sonnet-5-5", input_tokens=1_000, output_tokens=500),
        ]
    )
    client = ProfilingLLMClient(inner, profiler, prices, clock=StepClock(0.0, 0.5))
    for _ in range(3):
        client.complete(make_request())

    snapshot = profiler.snapshot()
    costs = [call.cost_usd for call in snapshot.llm_calls]
    assert costs[0] is not None and costs[0] > 0
    assert costs[1] is None
    assert costs[2] is not None and costs[2] > 0
    assert snapshot.total_cost_usd is None


def test_an_empty_price_table_makes_every_cost_unknown(
    make_profiler: Callable[..., Profiler],
    make_request: Callable[..., LLMRequest],
    make_response: Callable[..., LLMResponse],
) -> None:
    profiler = make_profiler()
    inner = FakeLLMClient([make_response(input_tokens=1_000, output_tokens=500)])
    ProfilingLLMClient(inner, profiler, {}, clock=StepClock(0.0, 0.5)).complete(make_request())
    assert profiler.snapshot().llm_calls[0].cost_usd is None


# -- which model, and how long -----------------------------------------------------------------


def test_the_model_the_response_reports_is_recorded_over_the_requested_one(
    make_profiler: Callable[..., Profiler],
    make_request: Callable[..., LLMRequest],
    make_response: Callable[..., LLMResponse],
    prices: dict[str, tuple[float, float]],
) -> None:
    # An alias or a routed request can answer as a different model id; the profile records what
    # actually answered, so the cost is priced against the model that billed.
    profiler = make_profiler()
    inner = FakeLLMClient([make_response(model="claude-sonnet-5-5", input_tokens=1_000_000)])
    client = ProfilingLLMClient(inner, profiler, prices, clock=StepClock(0.0, 0.5))
    client.complete(make_request(model="claude-haiku-5-5"))

    (call,) = profiler.snapshot().llm_calls
    assert call.model == "claude-sonnet-5-5"
    assert call.cost_usd == pytest.approx(2.0)  # sonnet's $2/M, not haiku's $0.10/M


def test_the_call_duration_comes_from_the_injected_clock(
    make_profiler: Callable[..., Profiler],
    make_request: Callable[..., LLMRequest],
    make_response: Callable[..., LLMResponse],
    prices: dict[str, tuple[float, float]],
) -> None:
    profiler = make_profiler()
    inner = FakeLLMClient([make_response(), make_response()])
    client = ProfilingLLMClient(inner, profiler, prices, clock=StepClock(0.0, 1.5))
    client.complete(make_request())
    client.complete(make_request())
    assert [call.duration_ms for call in profiler.snapshot().llm_calls] == [
        pytest.approx(1_500.0),
        pytest.approx(1_500.0),
    ]
    assert profiler.snapshot().llm_wall_ms == pytest.approx(3_000.0)


def test_a_clock_that_goes_backwards_during_a_call_records_zero_not_a_negative_duration(
    make_profiler: Callable[..., Profiler],
    make_request: Callable[..., LLMRequest],
    make_response: Callable[..., LLMResponse],
    prices: dict[str, tuple[float, float]],
) -> None:
    profiler = make_profiler()
    inner = FakeLLMClient([make_response()])
    client = ProfilingLLMClient(inner, profiler, prices, clock=StepClock(100.0, -10.0))
    client.complete(make_request())
    assert profiler.snapshot().llm_calls[0].duration_ms == 0.0


def test_the_profiler_is_the_only_place_the_wrapper_writes_to(
    make_profiler: Callable[..., Profiler],
    make_request: Callable[..., LLMRequest],
    make_response: Callable[..., LLMResponse],
    prices: dict[str, tuple[float, float]],
) -> None:
    # Wrapping a client must not add HTTP, database or phase entries out of nowhere.
    profiler = make_profiler()
    inner = FakeLLMClient([make_response(input_tokens=5)])
    ProfilingLLMClient(inner, profiler, prices, clock=StepClock(0.0, 0.5)).complete(make_request())
    snapshot = profiler.snapshot()
    assert len(snapshot.llm_calls) == 1
    assert snapshot.http == []
    assert snapshot.db == []
    assert snapshot.phases == []


def test_the_wrapper_can_stand_in_wherever_an_llm_client_is_expected(
    make_profiler: Callable[..., Profiler],
    make_request: Callable[..., LLMRequest],
    make_response: Callable[..., LLMResponse],
    prices: dict[str, tuple[float, float]],
) -> None:
    """It is handed to an agent in place of its real client, so code typed to the `LLMClient`
    protocol must be able to call it with nothing but `complete`."""

    def ask(model_client: LLMClient, question: str) -> str:
        return model_client.complete(
            LLMRequest(
                model="claude-haiku-5-5",
                system="Answer from retrieved sources only.",
                messages=[Message(role="user", content=question)],
            )
        ).text

    scripted = make_response(text="Nothing relevant was retrieved.")
    client = ProfilingLLMClient(FakeLLMClient([scripted]), make_profiler(), prices, clock=StepClock())
    assert ask(client, "Is APOE a target?") == "Nothing relevant was retrieved."
