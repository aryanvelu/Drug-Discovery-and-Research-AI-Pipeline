"""Tests for bioagents.agent.loop (contract 9.2; rules 3, 4, 6, 8). Fake LLM, real registry, in-memory logging."""
from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any

import pytest
from pydantic import ValidationError

from bioagents.agent import AgentResult, LoopConfig, run_agent
from bioagents.llm import (
    FakeLLMClient,
    LLMAuthError,
    LLMBadRequestError,
    LLMError,
    LLMResponse,
    LLMServerError,
    LLMTimeoutError,
    Message,
    text_response,
    tool_call_response,
)
from bioagents.steplog import MemorySink, StepLogger
from bioagents.tools import ToolContext, ToolRegistry
from tests.agent.conftest import Calls, SequenceClock
from tests.agent.helpers import call, with_usage

TASK = "What is 1 + 2?"


def run(llm: FakeLLMClient, registry: ToolRegistry, config: LoopConfig, ctx: ToolContext, **kw: Any) -> AgentResult:
    return run_agent(llm, registry, TASK, config, ctx, **kw)


def tool_results(result: AgentResult, message_index: int) -> list[dict[str, Any]]:
    content = result.messages[message_index].content
    assert isinstance(content, list)
    return content


# --------------------------------------------------------------------------------------- LoopConfig


class TestLoopConfig:
    def test_defaults(self) -> None:
        cfg = LoopConfig(model="m", system="s")
        assert (cfg.max_steps, cfg.max_tokens, cfg.effort, cfg.llm_timeout_s) == (12, 16000, None, 120.0)

    @pytest.mark.parametrize("field,value", [
        ("max_steps", 1), ("max_steps", 50), ("max_tokens", 1), ("max_tokens", 16000),
        ("llm_timeout_s", 0.001), ("llm_timeout_s", 3600), ("effort", "low"), ("effort", "max"),
    ])
    def test_accepts_boundary_values(self, field: str, value: Any) -> None:
        assert getattr(LoopConfig(model="m", system="s", **{field: value}), field) == value

    @pytest.mark.parametrize("field,value", [
        ("max_steps", 0), ("max_steps", -1), ("max_steps", 51), ("max_steps", 10_000),
        ("max_tokens", 0), ("max_tokens", -5), ("max_tokens", 16001),
        ("llm_timeout_s", 0), ("llm_timeout_s", -1.0),
        ("effort", "extreme"), ("effort", ""),
    ])
    def test_rejects_out_of_range_values(self, field: str, value: Any) -> None:
        with pytest.raises(ValidationError):
            LoopConfig(model="m", system="s", **{field: value})

    @pytest.mark.parametrize("missing", ["model", "system"])
    def test_model_and_system_are_required(self, missing: str) -> None:
        fields = {"model": "m", "system": "s"}
        del fields[missing]
        with pytest.raises(ValidationError):
            LoopConfig(**fields)


# --------------------------------------------------------------------------------- the request sent


class TestRequests:
    def test_request_carries_config_and_tool_specs(self, registry: ToolRegistry, ctx: ToolContext,
                                                   make_config: Callable[..., LoopConfig]) -> None:
        cfg = make_config(model="claude-haiku-5-5", system="SYS", max_tokens=777, effort="high", llm_timeout_s=9.5)
        llm = FakeLLMClient([text_response("done")])
        run(llm, registry, cfg, ctx)
        req = llm.requests[0]
        assert (req.model, req.system, req.max_tokens, req.effort, req.timeout_s) == (
            "claude-haiku-5-5", "SYS", 777, "high", 9.5,
        )
        assert [t.model_dump() for t in req.tools] == [t.model_dump() for t in registry.specs()]
        assert {t.name for t in req.tools} == {"add", "lookup", "boom", "secret", "slow", "big"}
        assert req.messages == [Message(role="user", content=TASK)]

    def test_specs_and_settings_sent_on_every_request(self, registry: ToolRegistry, ctx: ToolContext,
                                                      make_config: Callable[..., LoopConfig]) -> None:
        cfg = make_config(llm_timeout_s=3.0, max_tokens=500)
        llm = FakeLLMClient([
            tool_call_response(call("c1", "add", a=1, b=2)),
            text_response("3"),
        ])
        run(llm, registry, cfg, ctx)
        assert len(llm.requests) == 2
        expected = [t.model_dump() for t in registry.specs()]
        for req in llm.requests:
            assert [t.model_dump() for t in req.tools] == expected
            assert req.timeout_s == 3.0
            assert req.max_tokens == 500

    def test_registry_with_no_tools_sends_empty_tool_list(self, ctx: ToolContext, config: LoopConfig) -> None:
        llm = FakeLLMClient([text_response("hi")])
        result = run(llm, ToolRegistry(), config, ctx)
        assert result.status == "ok"
        assert llm.requests[0].tools == []

    def test_history_is_prepended_and_not_mutated(self, registry: ToolRegistry, ctx: ToolContext,
                                                  config: LoopConfig) -> None:
        history = [
            Message(role="user", content="earlier question"),
            Message(role="assistant", content=[{"type": "text", "text": "earlier answer"}]),
        ]
        snapshot = list(history)
        llm = FakeLLMClient([text_response("fresh")])
        result = run(llm, registry, config, ctx, history=history)
        assert result.messages[:2] == snapshot
        assert result.messages[2] == Message(role="user", content=TASK)
        assert [m.role for m in result.messages] == ["user", "assistant", "user", "assistant"]
        assert len(llm.requests[0].messages) == 3
        assert history == snapshot  # caller's list untouched

    def test_history_may_be_a_tuple(self, registry: ToolRegistry, ctx: ToolContext, config: LoopConfig) -> None:
        history = (Message(role="user", content="q"), Message(role="assistant", content="a"))
        result = run(FakeLLMClient([text_response("x")]), registry, config, ctx, history=history)
        assert result.status == "ok"
        assert len(result.messages) == 4

    def test_empty_task_still_runs(self, registry: ToolRegistry, ctx: ToolContext, config: LoopConfig) -> None:
        llm = FakeLLMClient([text_response("nothing to do")])
        result = run_agent(llm, registry, "", config, ctx)
        assert result.status == "ok"
        assert result.messages[0] == Message(role="user", content="")

    def test_huge_task_is_passed_through(self, registry: ToolRegistry, ctx: ToolContext, config: LoopConfig) -> None:
        task = "x" * 1_000_000
        llm = FakeLLMClient([text_response("ok")])
        result = run_agent(llm, registry, task, config, ctx)
        assert result.status == "ok"
        assert llm.requests[0].messages[0].content == task


# ------------------------------------------------------------------------------ stop reasons


class TestStopReasons:
    def test_end_turn_returns_ok_with_final_text(self, registry: ToolRegistry, ctx: ToolContext,
                                                 config: LoopConfig) -> None:
        llm = FakeLLMClient([text_response("The answer is 3.")])
        result = run(llm, registry, config, ctx)
        assert result.status == "ok"
        assert result.final_text == "The answer is 3."
        assert result.error is None
        assert result.steps == 1
        assert [m.role for m in result.messages] == ["user", "assistant"]
        assert result.messages[1].content == [{"type": "text", "text": "The answer is 3."}]

    def test_tool_use_then_end_turn(self, registry: ToolRegistry, ctx: ToolContext, config: LoopConfig,
                                    calls: Calls) -> None:
        llm = FakeLLMClient([
            tool_call_response(call("toolu_1", "add", a=1, b=2), text="adding"),
            text_response("It is 3."),
        ])
        result = run(llm, registry, config, ctx)
        assert result.status == "ok"
        assert result.final_text == "It is 3."
        assert result.steps == 2
        assert [m.role for m in result.messages] == ["user", "assistant", "user", "assistant"]
        blocks = tool_results(result, 2)
        assert len(blocks) == 1
        assert set(blocks[0]) == {"type", "tool_use_id", "content", "is_error"}
        assert blocks[0]["type"] == "tool_result"
        assert blocks[0]["tool_use_id"] == "toolu_1"
        assert blocks[0]["is_error"] is False
        assert json.loads(blocks[0]["content"]) == {"sum": 3}
        assert len(calls.add) == 1
        assert calls.ctxs[0] is ctx
        # the second request carries the whole transcript so far
        assert [m.role for m in llm.requests[1].messages] == ["user", "assistant", "user"]

    def test_all_tool_results_come_back_in_one_user_message_in_order(self, registry: ToolRegistry, ctx: ToolContext,
                                                                      config: LoopConfig, calls: Calls) -> None:
        llm = FakeLLMClient([
            tool_call_response(
                call("c1", "add", a=1, b=1),
                call("c2", "lookup", query="brca1"),
                call("c3", "add", a=40, b=2),
            ),
            text_response("done"),
        ])
        result = run(llm, registry, config, ctx)
        assert calls.order == ["add", "lookup", "add"]
        assert [m.role for m in result.messages] == ["user", "assistant", "user", "assistant"]
        blocks = tool_results(result, 2)
        assert [b["tool_use_id"] for b in blocks] == ["c1", "c2", "c3"]
        assert [json.loads(b["content"]) for b in blocks] == [
            {"sum": 2}, {"query": "brca1", "mode": "exact"}, {"sum": 42},
        ]
        assert all(b["is_error"] is False for b in blocks)

    def test_assistant_content_is_appended_verbatim_including_thinking(self, registry: ToolRegistry,
                                                                        ctx: ToolContext, config: LoopConfig) -> None:
        thinking = {"type": "thinking", "thinking": "let me add", "signature": "sig-abc"}
        first = tool_call_response(call("c1", "add", a=2, b=2), text="working")
        first = first.model_copy(update={"assistant_content": [thinking, *first.assistant_content]})
        final_blocks = [
            {"type": "thinking", "thinking": "done", "signature": "sig-def"},
            {"type": "text", "text": "4"},
        ]
        final = text_response("4", assistant_content=final_blocks)
        llm = FakeLLMClient([first, final])
        result = run(llm, registry, config, ctx)
        assert result.messages[1].content == first.assistant_content
        assert result.messages[1].content[0] == thinking
        assert result.messages[3].content == final_blocks
        # and the model sees the thinking block again on the next request
        assert llm.requests[1].messages[1].content[0] == thinking

    def test_pause_turn_continues_without_adding_a_user_message(self, registry: ToolRegistry, ctx: ToolContext,
                                                                config: LoopConfig) -> None:
        llm = FakeLLMClient([
            text_response("still working", stop_reason="pause_turn"),
            text_response("finished"),
        ])
        result = run(llm, registry, config, ctx)
        assert result.status == "ok"
        assert result.final_text == "finished"
        assert result.steps == 2
        assert [m.role for m in result.messages] == ["user", "assistant", "assistant"]
        assert [m.role for m in llm.requests[1].messages] == ["user", "assistant"]

    def test_refusal_with_stop_details(self, registry: ToolRegistry, ctx: ToolContext, config: LoopConfig) -> None:
        details = {"category": "bio", "explanation": "no"}
        llm = FakeLLMClient([text_response("I cannot help with that.", stop_reason="refusal", stop_details=details)])
        result = run(llm, registry, config, ctx)
        assert result.status == "refused"
        assert result.final_text == "I cannot help with that."
        assert result.error is not None
        assert result.error.startswith("refusal: ")
        assert json.loads(result.error.removeprefix("refusal: ")) == details
        assert result.steps == 1
        assert result.messages[-1].role == "assistant"

    def test_refusal_without_stop_details(self, registry: ToolRegistry, ctx: ToolContext, config: LoopConfig) -> None:
        llm = FakeLLMClient([text_response("no", stop_reason="refusal")])
        result = run(llm, registry, config, ctx)
        assert result.status == "refused"
        assert result.error == "refusal"

    @pytest.mark.parametrize("reason", ["max_tokens", "other"])
    def test_max_tokens_and_other_are_errors_naming_the_reason(self, registry: ToolRegistry, ctx: ToolContext,
                                                              config: LoopConfig, reason: str) -> None:
        llm = FakeLLMClient([text_response("partial ans", stop_reason=reason)])
        result = run(llm, registry, config, ctx)
        assert result.status == "error"
        assert result.final_text == "partial ans"
        assert result.error is not None and reason in result.error
        assert result.steps == 1
        assert len(llm.requests) == 1  # the loop does not retry or continue

    def test_tool_use_without_tool_calls_is_an_error(self, registry: ToolRegistry, ctx: ToolContext,
                                                     config: LoopConfig) -> None:
        llm = FakeLLMClient([text_response("hmm", stop_reason="tool_use")])
        result = run(llm, registry, config, ctx)
        assert result.status == "error"
        assert result.error
        assert result.final_text == "hmm"
        assert len(llm.requests) == 1

    def test_usage_is_summed_over_all_calls(self, registry: ToolRegistry, ctx: ToolContext, config: LoopConfig) -> None:
        llm = FakeLLMClient([
            with_usage(tool_call_response(call("c1", "add", a=1, b=2)), 10, 5, 1, 2),
            with_usage(text_response("pause", stop_reason="pause_turn"), 20, 6, 3, 4),
            with_usage(text_response("end"), 30, 7, 5, 6),
        ])
        result = run(llm, registry, config, ctx)
        assert result.usage.model_dump() == {
            "input_tokens": 60, "output_tokens": 18, "cache_read_tokens": 9, "cache_write_tokens": 12,
        }
        assert result.steps == 3


# ----------------------------------------------------------------------------- LLM failures


class TestLLMFailures:
    @pytest.mark.parametrize("exc", [
        LLMTimeoutError("took too long"),
        LLMServerError("503 upstream"),
        LLMBadRequestError("bad request"),
        LLMAuthError("no key"),
        LLMError("generic"),
        RuntimeError("client bug"),
        ValueError("odd"),
    ])
    def test_exception_from_llm_becomes_error_result(self, registry: ToolRegistry, ctx: ToolContext,
                                                     config: LoopConfig, exc: Exception) -> None:
        llm = FakeLLMClient([exc])
        result = run(llm, registry, config, ctx)
        assert result.status == "error"
        assert result.error == f"{type(exc).__name__}: {exc}"
        assert result.final_text == ""
        assert result.steps == 1
        assert result.messages == [Message(role="user", content=TASK)]
        assert result.usage.model_dump() == {
            "input_tokens": 0, "output_tokens": 0, "cache_read_tokens": 0, "cache_write_tokens": 0,
        }
        assert len(llm.requests) == 1  # no retry inside the loop

    def test_failure_on_a_later_step_keeps_earlier_work(self, registry: ToolRegistry, ctx: ToolContext,
                                                         config: LoopConfig) -> None:
        llm = FakeLLMClient([
            with_usage(tool_call_response(call("c1", "add", a=1, b=2), text="adding"), 11, 4),
            LLMTimeoutError("slow"),
        ])
        result = run(llm, registry, config, ctx)
        assert result.status == "error"
        assert result.error == "LLMTimeoutError: slow"
        assert result.final_text == ""
        assert result.steps == 2
        assert [m.role for m in result.messages] == ["user", "assistant", "user"]
        assert result.usage.input_tokens == 11 and result.usage.output_tokens == 4

    def test_exhausted_fake_script_is_reported_not_raised(self, registry: ToolRegistry, ctx: ToolContext,
                                                           config: LoopConfig) -> None:
        result = run(FakeLLMClient([]), registry, config, ctx)
        assert result.status == "error"
        assert result.error is not None and "AssertionError" in result.error


# ------------------------------------------------------------------------------- max steps


class TestMaxSteps:
    @pytest.mark.parametrize("max_steps", [1, 2, 5, 12])
    def test_endless_tool_loop_stops_at_exactly_max_steps(self, registry: ToolRegistry, ctx: ToolContext,
                                                          make_config: Callable[..., LoopConfig], calls: Calls,
                                                          max_steps: int) -> None:
        script: list[LLMResponse | Exception] = [
            tool_call_response(call(f"c{i}", "add", a=1, b=1), text=f"step {i}") for i in range(max_steps + 5)
        ]
        llm = FakeLLMClient(script)
        result = run(llm, registry, make_config(max_steps=max_steps), ctx)
        assert len(llm.requests) == max_steps
        assert result.status == "max_steps"
        assert result.steps == max_steps
        assert result.final_text == f"step {max_steps - 1}"
        assert result.error is not None and "max_steps" in result.error
        # the last step's tool calls still ran, and their results are in the transcript
        assert len(calls.add) == max_steps
        assert len(result.messages) == 1 + 2 * max_steps
        assert result.messages[-1].role == "user"

    def test_pause_turn_steps_count_toward_the_limit(self, registry: ToolRegistry, ctx: ToolContext,
                                                      make_config: Callable[..., LoopConfig]) -> None:
        llm = FakeLLMClient([text_response(f"p{i}", stop_reason="pause_turn") for i in range(10)])
        result = run(llm, registry, make_config(max_steps=3), ctx)
        assert result.status == "max_steps"
        assert len(llm.requests) == 3
        assert result.final_text == "p2"

    def test_end_turn_on_the_last_allowed_step_is_ok(self, registry: ToolRegistry, ctx: ToolContext,
                                                      make_config: Callable[..., LoopConfig]) -> None:
        llm = FakeLLMClient([
            tool_call_response(call("c1", "add", a=1, b=1)),
            tool_call_response(call("c2", "add", a=1, b=1)),
            text_response("final"),
        ])
        result = run(llm, registry, make_config(max_steps=3), ctx)
        assert result.status == "ok"
        assert result.final_text == "final"
        assert result.steps == 3

    def test_max_steps_one_with_immediate_answer(self, registry: ToolRegistry, ctx: ToolContext,
                                                  make_config: Callable[..., LoopConfig]) -> None:
        result = run(FakeLLMClient([text_response("quick")]), registry, make_config(max_steps=1), ctx)
        assert (result.status, result.steps) == ("ok", 1)

    def test_max_steps_with_last_response_without_text(self, registry: ToolRegistry, ctx: ToolContext,
                                                        make_config: Callable[..., LoopConfig]) -> None:
        llm = FakeLLMClient([tool_call_response(call(f"c{i}", "add", a=1, b=1)) for i in range(4)])
        result = run(llm, registry, make_config(max_steps=2), ctx)
        assert result.status == "max_steps"
        assert result.final_text == ""

    def test_a_looping_failing_tool_is_also_bounded(self, registry: ToolRegistry, ctx: ToolContext,
                                                    make_config: Callable[..., LoopConfig], calls: Calls) -> None:
        llm = FakeLLMClient([tool_call_response(call(f"c{i}", "boom")) for i in range(20)])
        result = run(llm, registry, make_config(max_steps=4), ctx)
        assert result.status == "max_steps"
        assert calls.boom == 4


# -------------------------------------------------------------- rule 4: validation before run


class TestToolArgumentValidation:
    @pytest.mark.parametrize("tool,args", [
        ("add", {"a": 101, "b": 1}),            # above range
        ("add", {"a": -1, "b": 1}),             # below range
        ("add", {"a": "abc", "b": 1}),          # wrong type
        ("add", {"a": 1.5, "b": 1}),            # not an integer
        ("add", {"a": None, "b": 1}),           # null
        ("add", {"a": [1], "b": 1}),            # wrong container
        ("add", {"a": 1}),                      # missing field
        ("add", {"a": 1, "b": 2, "c": 3}),      # extra field (extra=forbid)
        ("add", {}),                            # nothing
        ("lookup", {"query": "x", "mode": "regex"}),   # disallowed enum value
        ("lookup", {"query": ""}),              # too short
        ("lookup", {"query": "x" * 51}),        # too long
        ("lookup", {"query": 123}),             # wrong type
    ])
    def test_bad_arguments_give_error_result_and_tool_never_runs(self, registry: ToolRegistry, ctx: ToolContext,
                                                                  config: LoopConfig, calls: Calls,
                                                                  tool: str, args: dict[str, Any]) -> None:
        llm = FakeLLMClient([
            tool_call_response(call("bad1", tool, **args)),
            text_response("I will stop."),
        ])
        result = run(llm, registry, config, ctx)
        assert calls.total == 0, "tool function must not run on invalid arguments"
        blocks = tool_results(result, 2)
        assert blocks[0]["tool_use_id"] == "bad1"
        assert blocks[0]["is_error"] is True
        assert blocks[0]["content"].startswith(f"Invalid arguments for {tool}")
        assert "Traceback" not in blocks[0]["content"]
        # the run goes on: the model sees the error and answers
        assert result.status == "ok"
        assert result.final_text == "I will stop."

    def test_bad_call_does_not_stop_valid_calls_in_the_same_response(self, registry: ToolRegistry, ctx: ToolContext,
                                                                     config: LoopConfig, calls: Calls) -> None:
        llm = FakeLLMClient([
            tool_call_response(
                call("ok1", "add", a=2, b=3),
                call("bad", "add", a=1000, b=3),
                call("ok2", "lookup", query="tp53", mode="fuzzy"),
            ),
            text_response("done"),
        ])
        result = run(llm, registry, config, ctx)
        blocks = tool_results(result, 2)
        assert [b["tool_use_id"] for b in blocks] == ["ok1", "bad", "ok2"]
        assert [b["is_error"] for b in blocks] == [False, True, False]
        assert calls.order == ["add", "lookup"]
        assert [a.a for a in calls.add] == [2]

    def test_unknown_tool_is_an_error_result(self, registry: ToolRegistry, ctx: ToolContext, config: LoopConfig,
                                              calls: Calls) -> None:
        llm = FakeLLMClient([tool_call_response(call("u1", "does_not_exist", x=1)), text_response("ok")])
        result = run(llm, registry, config, ctx)
        block = tool_results(result, 2)[0]
        assert block["is_error"] is True
        assert "Unknown tool" in block["content"]
        assert calls.total == 0
        assert result.status == "ok"

    def test_tool_exception_is_an_error_result_and_loop_continues(self, registry: ToolRegistry, ctx: ToolContext,
                                                                   config: LoopConfig, calls: Calls) -> None:
        llm = FakeLLMClient([tool_call_response(call("e1", "boom")), text_response("recovered")])
        result = run(llm, registry, config, ctx)
        block = tool_results(result, 2)[0]
        assert block["is_error"] is True
        assert block["content"].startswith("ValueError: kaboom")
        assert calls.boom == 1
        assert result.status == "ok"
        assert result.final_text == "recovered"

    def test_tool_timeout_is_an_error_result_and_loop_continues(self, registry: ToolRegistry, ctx: ToolContext,
                                                                 config: LoopConfig, sink: MemorySink,
                                                                 logger: StepLogger) -> None:
        llm = FakeLLMClient([tool_call_response(call("t1", "slow")), text_response("moving on")])
        result = run(llm, registry, config, ctx, logger=logger)
        block = tool_results(result, 2)[0]
        assert block["is_error"] is True
        assert "timed out" in block["content"]
        assert result.status == "ok"
        tool_steps = [r for r in sink.records if r.kind == "tool"]
        assert tool_steps[0].error == "timeout"

    def test_huge_tool_output_is_truncated_before_it_reaches_the_model(self, registry: ToolRegistry, ctx: ToolContext,
                                                                       config: LoopConfig) -> None:
        llm = FakeLLMClient([tool_call_response(call("b1", "big", n=500_000)), text_response("seen")])
        result = run(llm, registry, config, ctx)
        content = tool_results(result, 2)[0]["content"]
        assert len(content) <= 20_000
        assert content.endswith("...[truncated]")
        assert tool_results(result, 2)[0]["is_error"] is False

    def test_registry_that_raises_is_contained(self, ctx: ToolContext, config: LoopConfig, calls: Calls,
                                                sink: MemorySink, logger: StepLogger) -> None:
        class BrokenRegistry(ToolRegistry):
            def execute(self, name: str, raw_input: Any, ctx: ToolContext) -> Any:
                raise RuntimeError("registry bug")

        llm = FakeLLMClient([tool_call_response(call("r1", "anything")), text_response("fine")])
        result = run(llm, BrokenRegistry(), config, ctx, logger=logger)
        block = tool_results(result, 2)[0]
        assert block["is_error"] is True
        assert "RuntimeError" in block["content"] and "registry bug" in block["content"]
        assert result.status == "ok"
        assert [r.kind for r in sink.records] == ["llm", "tool", "llm"]
        assert sink.records[1].error == "exception"

    def test_specs_failure_is_contained(self, ctx: ToolContext, config: LoopConfig) -> None:
        class BrokenSpecs(ToolRegistry):
            def specs(self) -> Any:
                raise RuntimeError("no specs today")

        llm = FakeLLMClient([text_response("never reached")])
        result = run(llm, BrokenSpecs(), config, ctx)
        assert result.status == "error"
        assert result.error is not None and "RuntimeError" in result.error
        assert llm.requests == []


# ------------------------------------------------------------------------------------ logging


class TestLogging:
    def test_one_llm_step_per_call_with_expected_fields(self, registry: ToolRegistry, ctx: ToolContext,
                                                         config: LoopConfig, sink: MemorySink,
                                                         logger: StepLogger) -> None:
        llm = FakeLLMClient([with_usage(text_response("hello there"), 7, 3, 1, 2)])
        run(llm, registry, config, ctx, logger=logger)
        assert len(sink.records) == 1
        rec = sink.records[0]
        assert rec.kind == "llm"
        assert rec.name == "fake-model"
        assert rec.inputs == {"model": "fake-model", "n_messages": 1}
        assert rec.output == {"text_length": len("hello there"), "stop_reason": "end_turn"}
        assert rec.error is None
        assert rec.meta["usage"] == {
            "input_tokens": 7, "output_tokens": 3, "cache_read_tokens": 1, "cache_write_tokens": 2,
        }
        assert rec.meta["model"] == "fake-model"

    def test_llm_and_tool_steps_in_order_with_sequential_indexes(self, registry: ToolRegistry, ctx: ToolContext,
                                                                  config: LoopConfig, sink: MemorySink,
                                                                  logger: StepLogger) -> None:
        llm = FakeLLMClient([
            tool_call_response(call("c1", "add", a=1, b=2), call("c2", "lookup", query="egfr")),
            text_response("done"),
        ])
        run(llm, registry, config, ctx, logger=logger)
        assert [(r.kind, r.name) for r in sink.records] == [
            ("llm", "fake-model"), ("tool", "add"), ("tool", "lookup"), ("llm", "fake-model"),
        ]
        assert [r.step_index for r in sink.records] == [0, 1, 2, 3]
        assert [r.inputs["n_messages"] for r in sink.records if r.kind == "llm"] == [1, 3]
        add_rec, lookup_rec = sink.records[1], sink.records[2]
        assert add_rec.inputs == {"a": 1, "b": 2}
        assert json.loads(add_rec.output) == {"sum": 3}
        assert add_rec.error is None
        assert lookup_rec.inputs == {"query": "egfr"}  # the raw input, not the validated model with defaults

    def test_failed_tool_step_records_the_raw_input_and_error_kind(self, registry: ToolRegistry, ctx: ToolContext,
                                                                    config: LoopConfig, sink: MemorySink,
                                                                    logger: StepLogger) -> None:
        llm = FakeLLMClient([tool_call_response(call("c1", "add", a=101, b=1)), text_response("x")])
        run(llm, registry, config, ctx, logger=logger)
        rec = sink.records[1]
        assert rec.kind == "tool"
        assert rec.inputs == {"a": 101, "b": 1}
        assert rec.error == "invalid_arguments"
        assert str(rec.output).startswith("Invalid arguments for add")

    def test_llm_failure_is_logged_with_error_and_no_output(self, registry: ToolRegistry, ctx: ToolContext,
                                                             config: LoopConfig, sink: MemorySink,
                                                             logger: StepLogger) -> None:
        run(FakeLLMClient([LLMServerError("503")]), registry, config, ctx, logger=logger)
        assert len(sink.records) == 1
        rec = sink.records[0]
        assert rec.kind == "llm"
        assert rec.error == "LLMServerError: 503"
        assert rec.output is None

    def test_llm_step_duration_comes_from_the_injected_clock(self, registry: ToolRegistry, ctx: ToolContext,
                                                              config: LoopConfig, sink: MemorySink,
                                                              logger: StepLogger) -> None:
        clock = SequenceClock(0.0, 10.0, 10.25)  # run start, LLM call start, LLM call end
        run(FakeLLMClient([text_response("x")]), registry, config, ctx, logger=logger, clock=clock)
        assert sink.records[0].duration_ms == 250

    def test_tool_step_duration_is_recorded(self, make_registry: Callable[..., ToolRegistry], ctx: ToolContext,
                                             config: LoopConfig, sink: MemorySink, logger: StepLogger) -> None:
        registry = make_registry(SequenceClock(0.0, 1.5))
        llm = FakeLLMClient([tool_call_response(call("c1", "add", a=1, b=1)), text_response("x")])
        run(llm, registry, config, ctx, logger=logger)
        tool_rec = next(r for r in sink.records if r.kind == "tool")
        assert tool_rec.duration_ms == 1500

    def test_runs_without_a_logger(self, registry: ToolRegistry, ctx: ToolContext, config: LoopConfig) -> None:
        llm = FakeLLMClient([tool_call_response(call("c1", "add", a=1, b=1)), text_response("2")])
        assert run(llm, registry, config, ctx).status == "ok"

    def test_step_count_logged_matches_calls_at_max_steps(self, registry: ToolRegistry, ctx: ToolContext,
                                                           make_config: Callable[..., LoopConfig], sink: MemorySink,
                                                           logger: StepLogger) -> None:
        llm = FakeLLMClient([tool_call_response(call(f"c{i}", "add", a=1, b=1)) for i in range(10)])
        run(llm, registry, make_config(max_steps=3), ctx, logger=logger)
        assert sum(r.kind == "llm" for r in sink.records) == 3
        assert sum(r.kind == "tool" for r in sink.records) == 3

    def test_failing_logger_never_changes_the_result(self, registry: ToolRegistry, ctx: ToolContext,
                                                      config: LoopConfig) -> None:
        class BrokenLogger:
            def log(self, **kwargs: Any) -> None:
                raise RuntimeError("log backend down")

        def script() -> list[LLMResponse | Exception]:
            return [tool_call_response(call("c1", "add", a=1, b=2)), text_response("3")]

        baseline = run(FakeLLMClient(script()), registry, config, ctx)
        broken = run(FakeLLMClient(script()), registry, config, ctx, logger=BrokenLogger())  # type: ignore[arg-type]
        assert broken.model_dump() == baseline.model_dump()
        assert broken.status == "ok"

    def test_failing_logger_does_not_hide_llm_errors(self, registry: ToolRegistry, ctx: ToolContext,
                                                      config: LoopConfig) -> None:
        class BrokenLogger:
            def log(self, **kwargs: Any) -> None:
                raise RuntimeError("log backend down")

        result = run(FakeLLMClient([LLMTimeoutError("t")]), registry, config, ctx,
                     logger=BrokenLogger())  # type: ignore[arg-type]
        assert result.status == "error"
        assert result.error == "LLMTimeoutError: t"

    def test_failing_sink_never_changes_the_result(self, registry: ToolRegistry, ctx: ToolContext,
                                                    config: LoopConfig) -> None:
        class BrokenSink:
            def write(self, record: Any) -> None:
                raise OSError("disk full")

        good = MemorySink()
        logger = StepLogger("r", [BrokenSink(), good])
        llm = FakeLLMClient([tool_call_response(call("c1", "add", a=1, b=2)), text_response("3")])
        result = run(llm, registry, config, ctx, logger=logger)
        assert result.status == "ok"
        assert len(good.records) == 3  # the healthy sink still got everything


# ------------------------------------------------------------------------ rule 8: redaction


class TestSecretsAreRedactedBeforeSinks:
    API_KEY = "sk-ant-api03-SECRETVALUE123"
    BEARER = "Bearer abcdef1234567890"
    LONG_SK = "sk-" + "Z" * 30

    def dump(self, sink: MemorySink) -> str:
        return "\n".join(r.model_dump_json() for r in sink.records)

    def test_secrets_in_tool_input_and_output_never_reach_a_sink(self, registry: ToolRegistry, ctx: ToolContext,
                                                                  config: LoopConfig, calls: Calls,
                                                                  sink: MemorySink, logger: StepLogger) -> None:
        note = f"auth {self.BEARER} and {self.LONG_SK}"
        llm = FakeLLMClient([
            tool_call_response(call("s1", "secret", api_key=self.API_KEY, note=note)),
            text_response("done"),
        ])
        result = run(llm, registry, config, ctx, logger=logger)
        assert result.status == "ok"
        # the tool itself got the real values: redaction only applies to what is logged
        assert calls.secret[0].api_key == self.API_KEY
        text = self.dump(sink)
        for secret in ("SECRETVALUE123", "abcdef1234567890", "Z" * 30):
            assert secret not in text
        tool_rec = next(r for r in sink.records if r.kind == "tool")
        assert tool_rec.inputs["api_key"] == "[REDACTED]"
        assert "[REDACTED]" in tool_rec.inputs["note"]
        assert "[REDACTED]" in tool_rec.output

    def test_secret_key_names_are_redacted_even_when_arguments_are_invalid(self, registry: ToolRegistry,
                                                                            ctx: ToolContext, config: LoopConfig,
                                                                            calls: Calls, sink: MemorySink,
                                                                            logger: StepLogger) -> None:
        llm = FakeLLMClient([
            tool_call_response(call("s1", "add", a=1, b=2, password="hunter2hunter2", token="tok-12345")),
            text_response("done"),
        ])
        run(llm, registry, config, ctx, logger=logger)
        assert calls.total == 0
        tool_rec = next(r for r in sink.records if r.kind == "tool")
        assert tool_rec.error == "invalid_arguments"
        assert tool_rec.inputs["password"] == "[REDACTED]"
        assert tool_rec.inputs["token"] == "[REDACTED]"
        text = self.dump(sink)
        assert "hunter2hunter2" not in text and "tok-12345" not in text

    def test_secret_in_llm_error_message_is_redacted_in_the_log(self, registry: ToolRegistry, ctx: ToolContext,
                                                                 config: LoopConfig, sink: MemorySink,
                                                                 logger: StepLogger) -> None:
        exc = LLMAuthError(f"invalid key {self.API_KEY}")
        run(FakeLLMClient([exc]), registry, config, ctx, logger=logger)
        assert "SECRETVALUE123" not in self.dump(sink)
        assert sink.records[0].error is not None and sink.records[0].error.startswith("LLMAuthError")

    def test_token_usage_counters_are_not_mistaken_for_secrets(self, registry: ToolRegistry, ctx: ToolContext,
                                                                config: LoopConfig, sink: MemorySink,
                                                                logger: StepLogger) -> None:
        run(FakeLLMClient([with_usage(text_response("x"), 123, 45)]), registry, config, ctx, logger=logger)
        usage = sink.records[0].meta["usage"]
        assert usage["input_tokens"] == 123 and usage["output_tokens"] == 45
