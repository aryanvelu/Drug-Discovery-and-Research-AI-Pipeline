"""Tests for the max_wall_s guard in bioagents.agent.loop (project rule 3: bounded runs).

SequenceClock raises when it runs out of values, so each test also pins down exactly when run_agent reads the clock:
once at the start, once before each LLM call (the same reading starts that call's timer), once after each LLM call,
once before each tool call, and once more to report elapsed time when the guard trips mid-step.
"""
from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pytest
from pydantic import ValidationError

from bioagents.agent import AgentResult, LoopConfig, run_agent
from bioagents.llm import FakeLLMClient, LLMResponse, Message, text_response, tool_call_response
from bioagents.steplog import MemorySink, StepLogger
from bioagents.tools import ToolContext, ToolRegistry
from tests.agent.conftest import Calls, SequenceClock
from tests.agent.helpers import call

TASK = "What is 1 + 2?"
LIMIT = 900.0
WALL_ERROR = "max_wall_s exceeded"


def run(llm: FakeLLMClient, registry: ToolRegistry, config: LoopConfig, ctx: ToolContext, **kw: Any) -> AgentResult:
    return run_agent(llm, registry, TASK, config, ctx, **kw)


def assert_valid_transcript(result: AgentResult) -> None:
    """Every assistant tool_use is answered by the very next user message with one tool_result per tool_use id."""
    messages = result.messages
    for i, msg in enumerate(messages):
        if msg.role != "assistant" or not isinstance(msg.content, list):
            continue
        use_ids = [b["id"] for b in msg.content if b.get("type") == "tool_use"]
        if not use_ids:
            continue
        assert i + 1 < len(messages), "tool_use at the end of the transcript has no tool_result"
        following = messages[i + 1]
        assert following.role == "user" and isinstance(following.content, list)
        assert [b["tool_use_id"] for b in following.content if b.get("type") == "tool_result"] == use_ids


# ------------------------------------------------------------------------------------------ config


class TestConfig:
    def test_default_is_900_seconds(self) -> None:
        assert LoopConfig(model="m", system="s").max_wall_s == 900.0

    def test_accepts_small_positive_value(self) -> None:
        assert LoopConfig(model="m", system="s", max_wall_s=0.001).max_wall_s == 0.001

    @pytest.mark.parametrize("value", [0, 0.0, -1, -0.5])
    def test_rejects_zero_and_negative(self, value: float) -> None:
        with pytest.raises(ValidationError):
            LoopConfig(model="m", system="s", max_wall_s=value)


# ---------------------------------------------------------------------------------- deadline exceeded


class TestDeadlineExceeded:
    def test_before_the_first_call(self, registry: ToolRegistry, ctx: ToolContext, config: LoopConfig) -> None:
        llm = FakeLLMClient([text_response("never asked")])
        result = run(llm, registry, config, ctx, clock=SequenceClock(0.0, 901.0))
        assert result.status == "error"
        assert result.error == WALL_ERROR
        assert result.final_text == ""
        assert result.steps == 0
        assert llm.requests == []
        assert [m.role for m in result.messages] == ["user"]
        assert result.messages[0].content == TASK

    def test_before_the_first_call_keeps_history(self, registry: ToolRegistry, ctx: ToolContext,
                                                 config: LoopConfig) -> None:
        history = [Message(role="user", content="earlier"), Message(role="assistant", content="reply")]
        result = run(FakeLLMClient([]), registry, config, ctx, history=history, clock=SequenceClock(0.0, 901.0))
        assert result.status == "error"
        assert [m.content for m in result.messages] == ["earlier", "reply", TASK]

    def test_between_steps(self, registry: ToolRegistry, ctx: ToolContext, config: LoopConfig,
                           calls: Calls) -> None:
        llm = FakeLLMClient([
            tool_call_response(call("c1", "add", a=1, b=2), text="working on it"),
            text_response("never asked"),
        ])
        # start, step-1 call start, step-1 call end, tool check, step-2 check (over the limit)
        result = run(llm, registry, config, ctx, clock=SequenceClock(0.0, 1.0, 2.0, 3.0, 901.0))
        assert result.status == "error"
        assert result.error == WALL_ERROR
        assert result.final_text == "working on it"
        assert result.steps == 1
        assert len(llm.requests) == 1
        assert calls.order == ["add"]
        assert [m.role for m in result.messages] == ["user", "assistant", "user"]
        assert result.messages[2].content[0]["is_error"] is False  # type: ignore[index]
        assert_valid_transcript(result)

    def test_in_the_middle_of_a_multi_tool_step(self, registry: ToolRegistry, ctx: ToolContext,
                                                config: LoopConfig, calls: Calls) -> None:
        llm = FakeLLMClient([
            tool_call_response(
                call("c1", "add", a=1, b=2), call("c2", "lookup", query="x"), call("c3", "add", a=3, b=4),
                text="three calls",
            ),
            text_response("never asked"),
        ])
        # start, call start, call end, check c1 (ok), check c2 (over), elapsed for the report
        result = run(llm, registry, config, ctx, clock=SequenceClock(0.0, 1.0, 2.0, 3.0, 901.0, 901.0))
        assert result.status == "error"
        assert result.error == WALL_ERROR
        assert result.final_text == "three calls"
        assert result.steps == 1
        assert len(llm.requests) == 1
        assert calls.order == ["add"]  # c2 and c3 never ran
        assert [m.role for m in result.messages] == ["user", "assistant", "user"]
        blocks = result.messages[2].content
        assert isinstance(blocks, list)
        assert [b["tool_use_id"] for b in blocks] == ["c1", "c2", "c3"]
        assert [b["is_error"] for b in blocks] == [False, True, True]
        assert [b["content"] for b in blocks[1:]] == ["skipped: time limit", "skipped: time limit"]
        assert_valid_transcript(result)

    def test_slow_llm_call_skips_every_tool_of_its_step(self, registry: ToolRegistry, ctx: ToolContext,
                                                         config: LoopConfig, calls: Calls) -> None:
        llm = FakeLLMClient([tool_call_response(call("c1", "add", a=1, b=2), call("c2", "add", a=2, b=2))])
        # start, call start, call end (already over the limit), check c1 (over), elapsed for the report
        result = run(llm, registry, config, ctx, clock=SequenceClock(0.0, 1.0, 901.0, 901.0, 901.0))
        assert result.status == "error"
        assert result.error == WALL_ERROR
        assert calls.total == 0
        blocks = result.messages[2].content
        assert isinstance(blocks, list)
        assert [(b["tool_use_id"], b["is_error"]) for b in blocks] == [("c1", True), ("c2", True)]
        assert_valid_transcript(result)

    def test_usage_of_completed_calls_is_kept(self, registry: ToolRegistry, ctx: ToolContext,
                                              config: LoopConfig) -> None:
        response = tool_call_response(call("c1", "add", a=1, b=2)).model_copy(
            update={"usage": text_response("x").usage.model_copy(update={"input_tokens": 7, "output_tokens": 3})}
        )
        llm = FakeLLMClient([response, text_response("never asked")])
        result = run(llm, registry, config, ctx, clock=SequenceClock(0.0, 1.0, 2.0, 3.0, 901.0))
        assert (result.usage.input_tokens, result.usage.output_tokens) == (7, 3)

    def test_uses_the_configured_limit(self, registry: ToolRegistry, ctx: ToolContext,
                                       make_config: Callable[..., LoopConfig]) -> None:
        llm = FakeLLMClient([text_response("never asked")])
        result = run(llm, registry, make_config(max_wall_s=5.0), ctx, clock=SequenceClock(0.0, 5.5))
        assert result.status == "error" and result.error == WALL_ERROR


# --------------------------------------------------------------------------------- not exceeded


class TestNotExceeded:
    def test_exactly_at_the_limit_is_not_exceeded(self, registry: ToolRegistry, ctx: ToolContext,
                                                  config: LoopConfig) -> None:
        llm = FakeLLMClient([text_response("done")])
        # start, call start (elapsed == limit), call end
        result = run(llm, registry, config, ctx, clock=SequenceClock(0.0, LIMIT, LIMIT))
        assert result.status == "ok"
        assert result.final_text == "done"
        assert result.error is None

    def test_exactly_at_the_limit_before_a_tool_call_is_not_exceeded(self, registry: ToolRegistry,
                                                                     ctx: ToolContext, config: LoopConfig,
                                                                     calls: Calls) -> None:
        llm = FakeLLMClient([tool_call_response(call("c1", "add", a=1, b=2)), text_response("3")])
        # start, call start, call end, tool check, step-2 call start, step-2 call end: all exactly at the limit
        result = run(llm, registry, config, ctx, clock=SequenceClock(0.0, LIMIT, LIMIT, LIMIT, LIMIT, LIMIT))
        assert result.status == "ok"
        assert calls.order == ["add"]
        assert_valid_transcript(result)

    def test_just_over_the_limit_is_exceeded(self, registry: ToolRegistry, ctx: ToolContext,
                                             config: LoopConfig) -> None:
        result = run(FakeLLMClient([text_response("x")]), registry, config, ctx,
                     clock=SequenceClock(0.0, LIMIT + 0.001))
        assert result.status == "error" and result.error == WALL_ERROR

    def test_start_time_is_the_first_clock_reading(self, registry: ToolRegistry, ctx: ToolContext,
                                                   config: LoopConfig) -> None:
        # A monotonic clock has an arbitrary origin: only differences from the first reading matter.
        llm = FakeLLMClient([text_response("done")])
        result = run(llm, registry, config, ctx, clock=SequenceClock(50_000.0, 50_100.0, 50_100.0))
        assert result.status == "ok"


# -------------------------------------------------------------------------------------- logging


class TestLogging:
    def test_guard_step_is_logged_before_the_first_call(self, registry: ToolRegistry, ctx: ToolContext,
                                                         config: LoopConfig, sink: MemorySink,
                                                         logger: StepLogger) -> None:
        run(FakeLLMClient([]), registry, config, ctx, logger=logger, clock=SequenceClock(0.0, 901.0))
        assert [(r.kind, r.name) for r in sink.records] == [("guard", "max_wall_s")]
        assert sink.records[0].error == WALL_ERROR

    def test_guard_step_follows_the_steps_that_did_run(self, registry: ToolRegistry, ctx: ToolContext,
                                                        config: LoopConfig, sink: MemorySink,
                                                        logger: StepLogger) -> None:
        llm = FakeLLMClient([
            tool_call_response(call("c1", "add", a=1, b=2), call("c2", "add", a=2, b=2)),
            text_response("never asked"),
        ])
        run(llm, registry, config, ctx, logger=logger, clock=SequenceClock(0.0, 1.0, 2.0, 3.0, 901.0, 901.0))
        assert [r.kind for r in sink.records] == ["llm", "tool", "guard"]
        assert sink.records[-1].name == "max_wall_s"

    def test_no_guard_step_when_the_limit_is_respected(self, registry: ToolRegistry, ctx: ToolContext,
                                                        config: LoopConfig, sink: MemorySink,
                                                        logger: StepLogger) -> None:
        run(FakeLLMClient([text_response("x")]), registry, config, ctx, logger=logger,
            clock=SequenceClock(0.0, 1.0, 2.0))
        assert [r.kind for r in sink.records] == ["llm"]

    def test_failing_logger_does_not_change_the_result(self, registry: ToolRegistry, ctx: ToolContext,
                                                        config: LoopConfig) -> None:
        class BrokenLogger:
            def log(self, **kwargs: Any) -> None:
                raise RuntimeError("log backend down")

        def script() -> list[LLMResponse | Exception]:
            return [tool_call_response(call("c1", "add", a=1, b=2), call("c2", "add", a=2, b=2)),
                    text_response("never asked")]

        def clock() -> SequenceClock:
            return SequenceClock(0.0, 1.0, 2.0, 3.0, 901.0, 901.0)

        baseline = run(FakeLLMClient(script()), registry, config, ctx, clock=clock())
        broken = run(FakeLLMClient(script()), registry, config, ctx, logger=BrokenLogger(),  # type: ignore[arg-type]
                     clock=clock())
        assert baseline.error == WALL_ERROR
        assert broken.model_dump() == baseline.model_dump()

    def test_failing_logger_does_not_change_a_pre_call_timeout(self, registry: ToolRegistry, ctx: ToolContext,
                                                                config: LoopConfig) -> None:
        class BrokenLogger:
            def log(self, **kwargs: Any) -> None:
                raise RuntimeError("log backend down")

        result = run(FakeLLMClient([]), registry, config, ctx, logger=BrokenLogger(),  # type: ignore[arg-type]
                     clock=SequenceClock(0.0, 901.0))
        assert result.status == "error" and result.error == WALL_ERROR
