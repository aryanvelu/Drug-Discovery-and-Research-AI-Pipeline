"""Prompt caching (contract 19.10), adversarially, against the fake SDK: no network, no key, no real model.

Guarantees attacked:
- the Claude client sends exactly a top-level `cache_control={"type": "ephemeral"}` by default (5-minute TTL; no
  `ttl` key, since a 1-hour write bills at 2x) and no `cache_control` at all with `cache=False`;
- our code never puts `cache_control` inside system, messages or tools (they are sent byte-identical either way);
- usage maps the SDK's cache fields, None becoming 0;
- `call_cost_usd` prices reads at 0.1x and writes at 1.25x the input price, never double counts `input_tokens`,
  and stays None (fail closed) for an unknown model;
- `Budget.cost_usd` advances by the cheaper cached amount while `Budget.projected_cost` prices the last total
  input at the cache-write rate, 1.25x (an upper bound even on a full cache miss);
- the retry wrapper and the fake LLM pass `cache` through;
- no module under src/ turns caching off (enumerated from the source tree, not a hand-written list).
"""
from __future__ import annotations

import ast
import inspect
import json
from pathlib import Path
from typing import Any

import anthropic
import pytest
from pydantic import ValidationError

from bioagents.agents.orchestrator import FIRST_CALL_INPUT_TOKENS, Budget, BudgetedLLM
from bioagents.config import Settings
from bioagents.llm import AnthropicClient, LLMRequest, LLMServerError, Message, ToolSpec
from bioagents.llm.fake import FakeLLMClient, text_response
from bioagents.llm.retry import RetryingClient, RetryPolicy
from bioagents.llm.types import Usage
from bioagents.orchestrator.models import (
    CACHE_READ_INPUT_MULTIPLIER,
    CACHE_WRITE_INPUT_MULTIPLIER,
    call_cost_usd,
    estimate_cost,
)

HAIKU, OPUS = "claude-haiku-5-5", "claude-opus-5-5"
PRICES = Settings().model_prices_usd_per_mtok
SRC_ROOT = Path(__file__).resolve().parents[2] / "src" / "bioagents"

TOOL = ToolSpec(
    name="vector_search",
    description="Search the literature index.",
    input_schema={
        "type": "object",
        "properties": {"query": {"type": "string"}},
        "required": ["query"],
        "additionalProperties": False,
    },
)

# A realistic tool-loop conversation: thinking + tool_use from the assistant, a tool_result back.
LOOP_MESSAGES = [
    Message(role="user", content="What does TREM2 do in microglia?"),
    Message(role="assistant", content=[
        {"type": "thinking", "thinking": "search first", "signature": "sig-1"},
        {"type": "tool_use", "id": "toolu_1", "name": "vector_search", "input": {"query": "TREM2 microglia"}},
    ]),
    Message(role="user", content=[
        {"type": "tool_result", "tool_use_id": "toolu_1", "content": "[]", "is_error": False},
    ]),
]


def _contains_key(obj: Any, key: str) -> bool:
    """True if `key` appears as a dict key anywhere inside obj (dicts, lists, tuples)."""
    if isinstance(obj, dict):
        return key in obj or any(_contains_key(v, key) for v in obj.values())
    if isinstance(obj, (list, tuple)):
        return any(_contains_key(v, key) for v in obj)
    return False


# ====================================================================== the request the SDK receives


class TestCacheControlParameter:
    def test_default_request_caches(self, make_request):
        assert make_request().cache is True
        assert LLMRequest.model_fields["cache"].default is True

    def test_default_sends_exactly_ephemeral_with_no_ttl(self, fake_sdk, make_message, make_request):
        sdk = fake_sdk(make_message())
        AnthropicClient(client=sdk).complete(make_request())
        # Exact equality: a "ttl" key (a 1-hour TTL bills writes at 2x) or any other key would fail this.
        assert sdk.calls[0]["cache_control"] == {"type": "ephemeral"}
        assert "ttl" not in sdk.calls[0]["cache_control"]

    def test_no_beta_header_or_extra_parameters_for_caching(self, fake_sdk, make_message, make_request):
        sdk = fake_sdk(make_message())
        AnthropicClient(client=sdk).complete(make_request())
        assert {"extra_headers", "extra_body", "betas", "extra_query"}.isdisjoint(sdk.calls[0])

    def test_cache_false_sends_no_cache_control_key(self, fake_sdk, make_message, make_request):
        sdk = fake_sdk(make_message())
        AnthropicClient(client=sdk).complete(make_request(cache=False))
        assert "cache_control" not in sdk.calls[0]
        assert set(sdk.calls[0]) == {"model", "max_tokens", "system", "messages", "timeout"}

    def test_cache_false_sends_cache_control_nowhere(self, fake_sdk, make_message, make_request):
        sdk = fake_sdk(make_message())
        AnthropicClient(client=sdk).complete(make_request(cache=False, tools=[TOOL], messages=LOOP_MESSAGES))
        assert not _contains_key(sdk.calls[0], "cache_control")

    def test_cache_none_is_rejected_rather_than_read_as_off(self, make_request):
        # None is falsy: accepting it would silently disable caching.
        with pytest.raises(ValidationError):
            make_request(cache=None)

    @pytest.mark.parametrize("with_tools", [False, True])
    def test_cache_control_never_inside_system_messages_or_tools(self, with_tools, fake_sdk, make_message,
                                                                 make_request):
        sdk = fake_sdk(make_message())
        req = make_request(tools=[TOOL] if with_tools else [], messages=LOOP_MESSAGES)
        AnthropicClient(client=sdk).complete(req)
        call = sdk.calls[0]
        assert isinstance(call["system"], str)  # not turned into blocks carrying a breakpoint
        assert not _contains_key(call["messages"], "cache_control")
        assert not _contains_key(call.get("tools", []), "cache_control")

    def test_messages_tools_and_system_are_byte_identical_with_and_without_cache(self, fake_sdk, make_message,
                                                                                  make_request):
        sdk = fake_sdk(make_message(), make_message())
        client = AnthropicClient(client=sdk)
        client.complete(make_request(cache=True, tools=[TOOL], messages=LOOP_MESSAGES, effort="high"))
        client.complete(make_request(cache=False, tools=[TOOL], messages=LOOP_MESSAGES, effort="high"))
        cached, uncached = sdk.calls
        assert set(cached) - set(uncached) == {"cache_control"}
        assert set(uncached) - set(cached) == set()
        for key in uncached:
            assert json.dumps(cached[key], sort_keys=True) == json.dumps(uncached[key], sort_keys=True), key

    def test_messages_sent_equal_the_request_dump(self, fake_sdk, make_message, make_request):
        sdk = fake_sdk(make_message())
        AnthropicClient(client=sdk).complete(make_request(messages=LOOP_MESSAGES))
        assert sdk.calls[0]["messages"] == [m.model_dump(mode="json") for m in LOOP_MESSAGES]

    def test_caching_composes_with_effort_and_tools(self, fake_sdk, make_message, make_request):
        sdk = fake_sdk(make_message())
        AnthropicClient(client=sdk).complete(make_request(effort="high", tools=[TOOL]))
        call = sdk.calls[0]
        assert call["cache_control"] == {"type": "ephemeral"}
        assert call["output_config"] == {"effort": "high"}
        assert [t["name"] for t in call["tools"]] == ["vector_search"]
        assert "tool_choice" not in call  # caching does not bring forced tool use with it

    def test_every_call_of_a_loop_sends_cache_control(self, fake_sdk, make_message, make_request):
        sdk = fake_sdk(make_message(), make_message(), make_message())
        client = AnthropicClient(client=sdk)
        for n in range(1, 4):
            client.complete(make_request(messages=LOOP_MESSAGES[:n]))
        assert [c.get("cache_control") for c in sdk.calls] == [{"type": "ephemeral"}] * 3

    def test_pinned_sdk_accepts_top_level_cache_control(self):
        # The fake SDK accepts any keyword; the real one must take `cache_control`, or every live call is a TypeError.
        params = inspect.signature(anthropic.Anthropic(api_key="test-not-a-key").messages.create).parameters
        assert "cache_control" in params


# ====================================================================== usage mapping


class TestUsageMapping:
    def test_cache_fields_fill_usage(self, fake_sdk, make_message, make_request):
        usage = {"input_tokens": 120, "output_tokens": 40,
                 "cache_read_input_tokens": 9000, "cache_creation_input_tokens": 1500}
        sdk = fake_sdk(make_message(usage=usage))
        resp = AnthropicClient(client=sdk).complete(make_request())
        assert resp.usage == Usage(input_tokens=120, output_tokens=40, cache_read_tokens=9000, cache_write_tokens=1500)

    def test_none_cache_fields_become_zero(self, fake_sdk, make_message, make_request):
        usage = {"input_tokens": 7, "output_tokens": 3,
                 "cache_read_input_tokens": None, "cache_creation_input_tokens": None}
        sdk = fake_sdk(make_message(usage=usage))
        resp = AnthropicClient(client=sdk).complete(make_request())
        assert (resp.usage.cache_read_tokens, resp.usage.cache_write_tokens) == (0, 0)
        assert (resp.usage.input_tokens, resp.usage.output_tokens) == (7, 3)

    def test_absent_cache_fields_become_zero(self, fake_sdk, make_message, make_request):
        sdk = fake_sdk(make_message(usage={"input_tokens": 7, "output_tokens": 3}))
        resp = AnthropicClient(client=sdk).complete(make_request())
        assert (resp.usage.cache_read_tokens, resp.usage.cache_write_tokens) == (0, 0)

    def test_input_tokens_is_kept_as_the_uncached_remainder(self, fake_sdk, make_message, make_request):
        # The API's input_tokens excludes cache tokens; the client must not add them in.
        usage = {"input_tokens": 50, "output_tokens": 1, "cache_read_input_tokens": 1000,
                 "cache_creation_input_tokens": 0}
        sdk = fake_sdk(make_message(usage=usage))
        assert AnthropicClient(client=sdk).complete(make_request()).usage.input_tokens == 50


# ====================================================================== cost


class TestCallCost:
    def test_multipliers(self):
        assert (CACHE_READ_INPUT_MULTIPLIER, CACHE_WRITE_INPUT_MULTIPLIER) == (0.1, 1.25)

    # n is a prompt inside the base tier of every priced model (Haiku's threshold is 100,000 tokens since contract
    # 20.2, Opus has no tier at all): the multiplier property holds *within* a tier, so the usages compared here
    # must sit in the same one or the test would be measuring the tier instead of the multiplier.
    BASE_TIER_TOKENS = 100_000

    @pytest.mark.parametrize("model", [HAIKU, OPUS])
    def test_reads_only_cost_a_tenth_of_input(self, model):
        n = self.BASE_TIER_TOKENS
        assert call_cost_usd(model, {"cache_read_tokens": n}, PRICES) == pytest.approx(
            0.1 * call_cost_usd(model, {"input_tokens": n}, PRICES))
        assert call_cost_usd(model, {"cache_read_tokens": n}, PRICES) == pytest.approx(
            0.1 * PRICES[model][0] * n / 1_000_000)

    @pytest.mark.parametrize("model", [HAIKU, OPUS])
    def test_writes_only_cost_one_and_a_quarter_input(self, model):
        n = self.BASE_TIER_TOKENS
        assert call_cost_usd(model, {"cache_write_tokens": n}, PRICES) == pytest.approx(
            1.25 * PRICES[model][0] * n / 1_000_000)

    def test_mixed_case_by_hand(self):
        # Opus $4 in / $20 out per M: 2,000 uncached + 0.1 * 80,000 reads + 1.25 * 4,000 writes = 15,000 input-
        # equivalent tokens = $0.06; 1,500 output = $0.03.
        usage = {"input_tokens": 2_000, "cache_read_tokens": 80_000, "cache_write_tokens": 4_000,
                 "output_tokens": 1_500}
        assert call_cost_usd(OPUS, usage, PRICES) == pytest.approx(0.06 + 0.03)

    def test_input_tokens_not_double_counted(self):
        parts = [{"input_tokens": 300}, {"cache_read_tokens": 5_000}, {"cache_write_tokens": 700},
                 {"output_tokens": 90}]
        whole = {k: v for p in parts for k, v in p.items()}
        assert call_cost_usd(HAIKU, whole, PRICES) == pytest.approx(
            sum(call_cost_usd(HAIKU, p, PRICES) for p in parts))
        # Haiku $0.10 in: (300 + 500 + 875) input-equivalent tokens, $0.50 out: 90.
        assert call_cost_usd(HAIKU, whole, PRICES) == pytest.approx((1_675 * 0.10 + 90 * 0.50) / 1_000_000)

    def test_cached_is_strictly_cheaper_than_uncached_when_reads_dominate(self):
        cached = {"input_tokens": 1_000, "cache_read_tokens": 90_000, "cache_write_tokens": 2_000,
                  "output_tokens": 500}
        uncached = {"input_tokens": 93_000, "output_tokens": 500}
        assert call_cost_usd(OPUS, cached, PRICES) < call_cost_usd(OPUS, uncached, PRICES)

    def test_writes_alone_cost_more_than_uncached(self):
        # The "what could break" case in 19.10: a prefix that changes every call is all writes, at 1.25x.
        assert call_cost_usd(OPUS, {"cache_write_tokens": 10_000}, PRICES) > call_cost_usd(
            OPUS, {"input_tokens": 10_000}, PRICES)

    @pytest.mark.parametrize("usage", [{"cache_read_tokens": 1}, {"cache_write_tokens": 1}, {}])
    def test_unknown_model_fails_closed(self, usage):
        assert call_cost_usd("claude-mystery-9", usage, PRICES) is None
        assert estimate_cost({HAIKU: {"cache_read_tokens": 10}, "claude-mystery-9": usage}, PRICES) is None

    def test_estimate_cost_sums_cache_priced_models(self):
        # Haiku's 100,000 reads stay inside its base tier ($0.10/M, contract 20.2): 0.1 x 100,000 x $0.10/M =
        # $0.001. Opus is untiered: 1.25 x 1,000,000 x $4/M = $5.00.
        usage = {HAIKU: {"cache_read_tokens": self.BASE_TIER_TOKENS}, OPUS: {"cache_write_tokens": 1_000_000}}
        assert estimate_cost(usage, PRICES) == pytest.approx(0.001 + 5.0)


# ====================================================================== the report budget


def _budget() -> Budget:
    return Budget(max_usd=1.0, max_steps=40, max_specialist_calls=8, prices=dict(PRICES))


def _loop_request(n_messages: int, **kw: Any) -> LLMRequest:
    fields: dict[str, Any] = {"model": OPUS, "system": "You plan reports.", "messages": LOOP_MESSAGES[:n_messages],
                              "max_tokens": 4_000}
    fields.update(kw)
    return LLMRequest(**fields)


CACHED_USAGE = Usage(input_tokens=1_000, cache_read_tokens=90_000, cache_write_tokens=0, output_tokens=500)
UNCACHED_USAGE = Usage(input_tokens=91_000, output_tokens=500)  # the same total input, none of it cached


class TestBudget:
    def test_mostly_cache_reads_advance_cost_by_the_cheaper_amount(self):
        budget = _budget()
        llm = BudgetedLLM(FakeLLMClient([text_response("ok", usage=CACHED_USAGE)]), budget)
        assert budget.cost_usd() == 0
        llm.complete(_loop_request(1))
        # (1,000 + 0.1 * 90,000) * $4/M + 500 * $20/M = $0.04 + $0.01
        assert budget.cost_usd() == pytest.approx(0.05)
        assert budget.usage[OPUS]["cache_read_tokens"] == 90_000

    def test_cached_call_costs_less_than_the_same_call_uncached(self):
        cached, uncached = _budget(), _budget()
        BudgetedLLM(FakeLLMClient([text_response("ok", usage=CACHED_USAGE)]), cached).complete(_loop_request(1))
        BudgetedLLM(FakeLLMClient([text_response("ok", usage=UNCACHED_USAGE)]), uncached).complete(_loop_request(1))
        assert uncached.cost_usd() == pytest.approx(0.374)
        assert cached.cost_usd() < uncached.cost_usd()

    def test_projection_prices_the_last_total_input_at_the_write_rate(self):
        # Contract 19.10 (amended): projected input is priced at max(1.0, 1.25) = 1.25x the input price, the most
        # an input token can cost with caching on (e.g. a full miss after the 5-minute TTL expires).
        cached, uncached = _budget(), _budget()
        BudgetedLLM(FakeLLMClient([text_response("ok", usage=CACHED_USAGE)]), cached).complete(_loop_request(1))
        BudgetedLLM(FakeLLMClient([text_response("ok", usage=UNCACHED_USAGE)]), uncached).complete(_loop_request(1))
        nxt = _loop_request(3)  # the same loop's next call
        # The last total input (91,000, cache tokens included) at 1.25 * $4/M, plus 4,000 output at $20/M.
        expected = (91_000 * 1.25 * 4.0 + 4_000 * 20.0) / 1_000_000
        assert cached.projected_cost(nxt) == pytest.approx(expected)
        # How the previous call split its input between cache and uncached does not change the projection.
        assert uncached.projected_cost(nxt) == pytest.approx(expected)

    def test_projection_bounds_a_full_cache_miss_call_of_the_same_size(self):
        budget = _budget()
        BudgetedLLM(FakeLLMClient([text_response("ok", usage=CACHED_USAGE)]), budget).complete(_loop_request(1))
        nxt = _loop_request(3)
        # Worst case with caching on: the whole 91,000-token prefix written to cache at 1.25x, max_tokens output.
        full_miss = call_cost_usd(OPUS, {"cache_write_tokens": 91_000, "output_tokens": nxt.max_tokens}, PRICES)
        assert budget.projected_cost(nxt) >= full_miss
        assert budget.projected_cost(nxt) == pytest.approx(full_miss)  # exactly the bound, not looser

    def test_projection_bounds_a_cached_call_of_the_same_size(self):
        budget = _budget()
        BudgetedLLM(FakeLLMClient([text_response("ok", usage=CACHED_USAGE)]), budget).complete(_loop_request(1))
        nxt = _loop_request(3)
        hit = call_cost_usd(OPUS, {"input_tokens": 1_000, "cache_read_tokens": 90_000,
                                   "output_tokens": nxt.max_tokens}, PRICES)
        assert budget.projected_cost(nxt) > hit

    def test_first_call_projection_uses_the_write_rate(self):
        budget = _budget()
        req = _loop_request(1)
        assert budget.projected_cost(req) == pytest.approx(
            (FIRST_CALL_INPUT_TOKENS * 1.25 * 4.0 + req.max_tokens * 20.0) / 1_000_000)

    def test_projection_ignores_the_cache_flag(self):
        budget = _budget()
        assert budget.projected_cost(_loop_request(1, cache=True)) == budget.projected_cost(
            _loop_request(1, cache=False))


# ====================================================================== wrappers pass `cache` through


class TestWrappersPassCacheThrough:
    @pytest.mark.parametrize("cache", [True, False])
    def test_fake_llm_accepts_and_records_cache(self, cache, make_request):
        fake = FakeLLMClient([text_response("ok")])
        fake.complete(make_request(cache=cache))
        assert fake.requests[0].cache is cache

    @pytest.mark.parametrize("cache", [True, False])
    def test_retrying_client_passes_cache_through_on_every_attempt(self, cache, make_request, sleeps):
        fake = FakeLLMClient([LLMServerError("overloaded"), text_response("ok")])
        client = RetryingClient(fake, RetryPolicy(max_attempts=3), sleep=sleeps.append, rng=lambda: 0.5)
        client.complete(make_request(cache=cache))
        assert [r.cache for r in fake.requests] == [cache, cache]
        assert len(sleeps) == 1

    @pytest.mark.parametrize("cache, expected", [(True, {"type": "ephemeral"}), (False, None)])
    def test_retry_over_anthropic_client_sends_the_same_cache_control_on_retry(
            self, cache, expected, fake_sdk, make_message, make_request, status_error, sleeps):
        sdk = fake_sdk(status_error(529), make_message())
        client = RetryingClient(AnthropicClient(client=sdk), RetryPolicy(max_attempts=3), sleep=sleeps.append,
                                rng=lambda: 0.5)
        client.complete(make_request(cache=cache))
        assert [c.get("cache_control") for c in sdk.calls] == [expected, expected]

    def test_budgeted_llm_passes_cache_through(self, make_request):
        fake = FakeLLMClient([text_response("ok")])
        BudgetedLLM(fake, _budget()).complete(make_request(cache=False))
        assert fake.requests[0].cache is False

    def test_end_to_end_cache_usage_reaches_the_budget(self, fake_sdk, make_message, sleeps):
        usage = {"input_tokens": 1_000, "output_tokens": 500, "cache_read_input_tokens": 90_000,
                 "cache_creation_input_tokens": None}
        sdk = fake_sdk(make_message(usage=usage, model=OPUS))
        budget = _budget()
        llm = BudgetedLLM(RetryingClient(AnthropicClient(client=sdk), sleep=sleeps.append), budget)
        llm.complete(_loop_request(1))
        assert sdk.calls[0]["cache_control"] == {"type": "ephemeral"}
        assert budget.cost_usd() == pytest.approx(0.05)


# ====================================================================== nobody under src/ turns caching off

# Modules allowed to send a request with caching off. Empty today (contract 19.10: every agent's loop caches).
CACHE_OFF_ALLOWED: frozenset[str] = frozenset()


def _is_true(node: ast.AST) -> bool:
    return isinstance(node, ast.Constant) and node.value is True


def _call_name(node: ast.Call) -> str:
    func = node.func
    if isinstance(func, ast.Name):
        return func.id
    if isinstance(func, ast.Attribute):
        return func.attr
    return ""


def cache_off_sites(source: str) -> list[str]:
    """Places in one module's source that could turn caching off: `cache=` passed anything but literal True to
    LLMRequest, `**kwargs` into LLMRequest, or a `"cache"` key set to anything but True in a dict (model_copy
    updates, request dicts). `cache=` on other calls is not the request field (the HTTP clients take an HTTP
    cache under that name) and is not flagged."""
    tree = ast.parse(source)
    found: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            for kw in node.keywords:
                if kw.arg == "cache" and _call_name(node) == "LLMRequest" and not _is_true(kw.value):
                    found.append(f"line {node.lineno}: {_call_name(node)}(cache=...)")
                if kw.arg is None and _call_name(node) == "LLMRequest":
                    found.append(f"line {node.lineno}: LLMRequest(**...)")
        elif isinstance(node, ast.Dict):
            for key, value in zip(node.keys, node.values, strict=True):
                if isinstance(key, ast.Constant) and key.value == "cache" and not _is_true(value):
                    found.append(f"line {node.lineno}: {{'cache': ...}}")
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            for t in targets:
                if isinstance(t, ast.Attribute) and t.attr == "cache" and node.value is not None \
                        and not _is_true(node.value):
                    found.append(f"line {node.lineno}: .cache = ...")
    return found


def _source_files() -> list[Path]:
    return sorted(p for p in SRC_ROOT.rglob("*.py") if "__pycache__" not in p.parts)


class TestNoModuleDisablesCaching:
    def test_source_tree_is_found(self):
        files = _source_files()
        assert len(files) > 50, f"expected the whole bioagents package under {SRC_ROOT}"
        assert SRC_ROOT / "llm" / "types.py" in files

    def test_requests_are_actually_built_across_many_modules(self):
        # Non-vacuous: the scan sees the agents' LLMRequest constructions, not an empty tree.
        builders = [p for p in _source_files() if "LLMRequest(" in p.read_text(encoding="utf-8")]
        assert len(builders) >= 3, builders

    @pytest.mark.parametrize("snippet", [
        "LLMRequest(model='m', system='s', messages=[], cache=False)",
        "req.model_copy(update={'cache': False})",
        "LLMRequest(**fields)",
        "request.cache = flag",
        "LLMRequest(model='m', system='s', messages=[], cache=0)",
        "llm_types.LLMRequest(model='m', system='s', messages=[], cache=settings.cache_prompts)",
    ])
    def test_scanner_catches_each_way_of_turning_caching_off(self, snippet):
        assert cache_off_sites(snippet)

    @pytest.mark.parametrize("snippet", [
        "LLMRequest(model='m', system='s', messages=[])",
        "LLMRequest(model='m', system='s', messages=[], cache=True)",
        "x = {'cache_read_tokens': 0}",
        "cache = load_cache(path)",           # a local named cache, not the request field
        "run_specialist(task, cache=True)",
        "StructureHttp(cache=http_cache)",    # an HTTP response cache, not the prompt-caching field
        "compounds_http_client(cache=None)",
    ])
    def test_scanner_accepts_twins_that_leave_caching_on(self, snippet):
        assert cache_off_sites(snippet) == []

    def test_no_src_module_turns_caching_off(self):
        offenders: dict[str, list[str]] = {}
        for path in _source_files():
            rel = path.relative_to(SRC_ROOT).as_posix()
            if rel in CACHE_OFF_ALLOWED:
                continue
            sites = cache_off_sites(path.read_text(encoding="utf-8"))
            if sites:
                offenders[rel] = sites
        assert offenders == {}, f"modules that could send LLMRequest with caching off: {offenders}"
