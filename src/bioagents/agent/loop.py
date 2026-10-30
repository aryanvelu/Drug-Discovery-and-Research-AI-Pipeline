"""Bounded agent loop: LLM call, tool execution, step logging (contract section 9.2, rules 3, 4, 6)."""
from __future__ import annotations

import json
import logging
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, Literal

from pydantic import BaseModel, Field

from bioagents.llm.types import LLMClient, LLMRequest, LLMResponse, Message, ToolCall, Usage
from bioagents.steplog import StepLogger
from bioagents.tools import ToolContext, ToolRegistry, ToolResult

_log = logging.getLogger(__name__)


class LoopConfig(BaseModel):
    """Settings for one agent run: model, system prompt and hard limits."""

    model: str
    system: str
    max_steps: int = Field(default=12, ge=1, le=50)
    max_tokens: int = Field(default=16000, ge=1, le=16000)
    effort: Literal["low", "medium", "high", "xhigh", "max"] | None = None
    llm_timeout_s: float = Field(default=120.0, gt=0)
    max_wall_s: float = Field(default=900.0, gt=0)


class AgentResult(BaseModel):
    """Outcome of run_agent; the transcript holds assistant blocks exactly as the model sent them."""

    status: Literal["ok", "max_steps", "refused", "error"]
    final_text: str
    steps: int
    error: str | None = None
    messages: list[Message]
    usage: Usage


def _add_usage(total: Usage, extra: Usage) -> None:
    total.input_tokens += extra.input_tokens
    total.output_tokens += extra.output_tokens
    total.cache_read_tokens += extra.cache_read_tokens
    total.cache_write_tokens += extra.cache_write_tokens


def _safe_log(logger: StepLogger | None, **kwargs: Any) -> None:
    """Write one step to the logger; a logging failure is recorded in diagnostics and otherwise ignored."""
    if logger is None:
        return
    try:
        logger.log(**kwargs)
    except Exception:  # noqa: BLE001 - logging must never change the result of a run
        _log.exception("step logging failed")


def _log_llm_step(
    logger: StepLogger | None,
    config: LoopConfig,
    n_messages: int,
    response: LLMResponse | None,
    error: str | None,
    duration_ms: int,
) -> None:
    output: Any = None
    meta: dict[str, Any] = {"model": config.model}
    if response is not None:
        output = {"text_length": len(response.text), "stop_reason": response.stop_reason}
        meta.update(
            usage=response.usage.model_dump(),
            stop_reason=response.stop_reason,
            tool_calls=len(response.tool_calls),
        )
    _safe_log(
        logger,
        kind="llm",
        name=config.model,
        inputs={"model": config.model, "n_messages": n_messages},
        output=output,
        error=error,
        duration_ms=duration_ms,
        meta=meta,
    )


def _execute_tool(registry: ToolRegistry, call: ToolCall, ctx: ToolContext) -> ToolResult:
    """Run one tool call; registry.execute should never raise, but a bug there must not escape either."""
    try:
        return registry.execute(call.name, call.input, ctx)
    except Exception as exc:  # noqa: BLE001
        _log.exception("tool registry raised for %s", call.name)
        return ToolResult(
            tool_name=call.name,
            ok=False,
            content=f"{type(exc).__name__}: {str(exc)[:500]}",
            error_kind="exception",
        )


def _run_tools(
    registry: ToolRegistry,
    calls: list[ToolCall],
    ctx: ToolContext,
    logger: StepLogger | None,
    clock: Callable[[], float],
    start: float,
    max_wall_s: float,
) -> tuple[Message, bool]:
    """Execute calls in order and return ONE user message holding a tool_result per call, plus a timed-out flag.

    Elapsed time (clock() - start) is checked against max_wall_s before each call. Once it has passed, this and every remaining
    call are answered with an is_error "skipped: time limit" result so the transcript stays valid for the API.
    """
    blocks: list[dict[str, Any]] = []
    timed_out = False
    for call in calls:
        if not timed_out and clock() - start > max_wall_s:
            timed_out = True
        if timed_out:
            blocks.append(
                {"type": "tool_result", "tool_use_id": call.id, "content": "skipped: time limit", "is_error": True}
            )
            continue
        result = _execute_tool(registry, call, ctx)
        _safe_log(
            logger,
            kind="tool",
            name=call.name,
            inputs=call.input,
            output=result.content,
            error=result.error_kind,
            duration_ms=result.duration_ms,
        )
        blocks.append(
            {
                "type": "tool_result",
                "tool_use_id": call.id,
                "content": result.content,
                "is_error": not result.ok,
            }
        )
    return Message(role="user", content=blocks), timed_out


def _refusal_detail(response: LLMResponse) -> str:
    if response.stop_details is None:
        return "refusal"
    return "refusal: " + json.dumps(response.stop_details, default=str)


_WALL_ERROR = "max_wall_s exceeded"


@dataclass
class _StepOutcome:
    """What one step produced: the final result (None means keep looping) and the text of its response."""

    result: AgentResult | None
    text: str


def _finish(
    status: Literal["ok", "max_steps", "refused", "error"],
    final_text: str,
    error: str | None,
    messages: list[Message],
    usage: Usage,
    steps: int,
) -> AgentResult:
    return AgentResult(
        status=status, final_text=final_text, steps=steps, error=error, messages=messages, usage=usage
    )


def _wall_clock_exceeded(
    logger: StepLogger | None,
    config: LoopConfig,
    elapsed_s: float,
    final_text: str,
    messages: list[Message],
    usage: Usage,
    steps: int,
) -> AgentResult:
    _safe_log(
        logger,
        kind="guard",
        name="max_wall_s",
        inputs={"max_wall_s": config.max_wall_s},
        output=None,
        error=_WALL_ERROR,
        duration_ms=0,
        meta={"elapsed_s": elapsed_s},
    )
    return _finish("error", final_text, _WALL_ERROR, messages, usage, steps)


def _step(
    llm: LLMClient,
    registry: ToolRegistry,
    config: LoopConfig,
    ctx: ToolContext,
    logger: StepLogger | None,
    messages: list[Message],
    clock: Callable[[], float],
    usage: Usage,
    steps: int,
    t0: float,
    start: float,
) -> _StepOutcome:
    """Do one LLM call (started at clock reading t0) plus its tool calls; steps counts this call."""
    request = LLMRequest(
        model=config.model,
        system=config.system,
        messages=list(messages),
        tools=registry.specs(),
        max_tokens=config.max_tokens,
        effort=config.effort,
        timeout_s=config.llm_timeout_s,
    )
    try:
        response = llm.complete(request)
    except Exception as exc:  # noqa: BLE001 - an LLMError, but also any client bug: the loop never raises
        detail = f"{type(exc).__name__}: {exc}"
        _log_llm_step(logger, config, len(messages), None, detail, int((clock() - t0) * 1000))
        return _StepOutcome(_finish("error", "", detail, messages, usage, steps), "")
    _log_llm_step(logger, config, len(messages), response, None, int((clock() - t0) * 1000))
    _add_usage(usage, response.usage)
    messages.append(Message(role="assistant", content=response.assistant_content))  # verbatim, thinking included

    reason = response.stop_reason
    text = response.text
    if reason == "end_turn":
        return _StepOutcome(_finish("ok", text, None, messages, usage, steps), text)
    if reason == "refusal":
        return _StepOutcome(_finish("refused", text, _refusal_detail(response), messages, usage, steps), text)
    if reason in ("max_tokens", "other"):
        error = f"model stopped with stop_reason '{reason}'"
        return _StepOutcome(_finish("error", text, error, messages, usage, steps), text)
    if reason == "tool_use":
        if not response.tool_calls:
            error = "stop_reason 'tool_use' but the response has no tool calls"
            return _StepOutcome(_finish("error", text, error, messages, usage, steps), text)
        tool_message, timed_out = _run_tools(
            registry, response.tool_calls, ctx, logger, clock, start, config.max_wall_s
        )
        messages.append(tool_message)
        if timed_out:
            result = _wall_clock_exceeded(logger, config, clock() - start, text, messages, usage, steps)
            return _StepOutcome(result, text)
    # tool_use (after tools ran) and pause_turn both continue; pause_turn adds no user message.
    return _StepOutcome(None, text)


def run_agent(
    llm: LLMClient,
    registry: ToolRegistry,
    task: str,
    config: LoopConfig,
    ctx: ToolContext,
    logger: StepLogger | None = None,
    history: Sequence[Message] = (),
    clock: Callable[[], float] = time.monotonic,
) -> AgentResult:
    """Run the bounded LLM and tool loop for one task; never raises, failures come back in the result."""
    start = clock()
    messages: list[Message] = [*history, Message(role="user", content=task)]
    usage = Usage()
    steps = 0
    last_text = ""
    try:
        while steps < config.max_steps:
            now = clock()  # doubles as the start time of the LLM call below
            if now - start > config.max_wall_s:
                return _wall_clock_exceeded(logger, config, now - start, last_text, messages, usage, steps)
            steps += 1
            outcome = _step(llm, registry, config, ctx, logger, messages, clock, usage, steps, now, start)
            last_text = outcome.text
            if outcome.result is not None:
                return outcome.result
        return AgentResult(
            status="max_steps",
            final_text=last_text,
            steps=steps,
            error=f"reached max_steps={config.max_steps} without a final answer",
            messages=messages,
            usage=usage,
        )
    except Exception as exc:  # noqa: BLE001 - last-resort net: nothing may escape run_agent
        _log.exception("agent loop failed unexpectedly")
        return AgentResult(
            status="error",
            final_text=last_text,
            steps=steps,
            error=f"{type(exc).__name__}: {exc}",
            messages=messages,
            usage=usage,
        )
