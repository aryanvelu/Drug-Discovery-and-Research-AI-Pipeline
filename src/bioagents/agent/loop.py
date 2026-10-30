"""Bounded agent loop: LLM call, tool execution, step logging (contract section 9.2, rules 3, 4, 6)."""
from __future__ import annotations

import json
import logging
import time
from collections.abc import Callable, Sequence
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
    registry: ToolRegistry, calls: list[ToolCall], ctx: ToolContext, logger: StepLogger | None
) -> Message:
    """Execute every call in order and return ONE user message holding all tool_result blocks."""
    blocks: list[dict[str, Any]] = []
    for call in calls:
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
    return Message(role="user", content=blocks)


def _refusal_detail(response: LLMResponse) -> str:
    if response.stop_details is None:
        return "refusal"
    return "refusal: " + json.dumps(response.stop_details, default=str)


def _finish(
    status: Literal["ok", "max_steps", "refused", "error"],
    final_text: str,
    error: str | None,
    messages: list[Message],
    usage: Usage,
) -> AgentResult:
    # steps is filled in by run_agent, which owns the counter.
    return AgentResult(status=status, final_text=final_text, steps=0, error=error, messages=messages, usage=usage)


def _step(
    llm: LLMClient,
    registry: ToolRegistry,
    config: LoopConfig,
    ctx: ToolContext,
    logger: StepLogger | None,
    messages: list[Message],
    clock: Callable[[], float],
    usage: Usage,
) -> tuple[AgentResult | None, str]:
    """Do one LLM call plus its tool calls. Returns (final result or None to continue, text of the response)."""
    request = LLMRequest(
        model=config.model,
        system=config.system,
        messages=list(messages),
        tools=registry.specs(),
        max_tokens=config.max_tokens,
        effort=config.effort,
        timeout_s=config.llm_timeout_s,
    )
    t0 = clock()
    try:
        response = llm.complete(request)
    except Exception as exc:  # noqa: BLE001 - an LLMError, but also any client bug: the loop never raises
        detail = f"{type(exc).__name__}: {exc}"
        _log_llm_step(logger, config, len(messages), None, detail, int((clock() - t0) * 1000))
        return _finish("error", "", detail, messages, usage), ""
    _log_llm_step(logger, config, len(messages), response, None, int((clock() - t0) * 1000))
    _add_usage(usage, response.usage)
    messages.append(Message(role="assistant", content=response.assistant_content))  # verbatim, thinking included

    reason = response.stop_reason
    text = response.text
    if reason == "end_turn":
        return _finish("ok", text, None, messages, usage), text
    if reason == "refusal":
        return _finish("refused", text, _refusal_detail(response), messages, usage), text
    if reason in ("max_tokens", "other"):
        return _finish("error", text, f"model stopped with stop_reason '{reason}'", messages, usage), text
    if reason == "tool_use":
        if not response.tool_calls:
            error = "stop_reason 'tool_use' but the response has no tool calls"
            return _finish("error", text, error, messages, usage), text
        messages.append(_run_tools(registry, response.tool_calls, ctx, logger))
    # tool_use (after tools ran) and pause_turn both continue; pause_turn adds no user message.
    return None, text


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
    messages: list[Message] = [*history, Message(role="user", content=task)]
    usage = Usage()
    steps = 0
    last_text = ""
    try:
        while steps < config.max_steps:
            steps += 1
            final, last_text = _step(llm, registry, config, ctx, logger, messages, clock, usage)
            if final is not None:
                return final.model_copy(update={"steps": steps})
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
