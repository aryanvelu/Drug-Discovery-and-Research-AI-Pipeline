"""Bounded agent loop: LLM call, tool execution, step logging (contract section 9.2, rules 3, 4, 6)."""
from __future__ import annotations

import json
import logging
import threading
import time
from collections.abc import Callable, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any, Literal

from pydantic import BaseModel, Field

from bioagents.llm.errors import LLMBadRequestError
from bioagents.llm.types import LLMClient, LLMRequest, LLMResponse, Message, ToolCall, Usage
from bioagents.steplog import StepLogger
from bioagents.tools import ToolContext, ToolRegistry, ToolResult
from bioagents.tools.registry import StrictDowngrade

_log = logging.getLogger(__name__)

# The API refuses a request whose strict tool schemas compile to too large a grammar (contract 18.24):
# HTTP 400 invalid_request_error, "The compiled grammar is too large, which would cause performance issues.
# Simplify your tool schemas or reduce the number of strict tools." The limit is unpublished and is not a
# byte count, so no check on the schemas can predict it; we react instead (contract 18.25).
# Matched on this wording alone: the full message carries a request id, and every other bad request -- a
# malformed body, a bad model name -- must fail at once rather than be retried three times and reported as
# a grammar problem.
GRAMMAR_TOO_LARGE_TEXT = "compiled grammar is too large"

# Drop-and-retry attempts allowed per LLM call: each drops one more non-critical tool from strict mode, so a
# call makes at most MAX_GRAMMAR_DOWNGRADES + 1 requests. This budget is separate from the backoff retries of
# rule 3 (RetryingClient) and does not consume them: a grammar refusal is not transient, and retrying the same
# specs would only be refused again. What is learned is remembered for the rest of the run.
MAX_GRAMMAR_DOWNGRADES = 3


class LoopConfig(BaseModel):
    """Settings for one agent run: model, system prompt and hard limits."""

    model: str
    system: str
    max_steps: int = Field(default=12, ge=1, le=50)
    max_tokens: int = Field(default=16000, ge=1, le=16000)
    effort: Literal["low", "medium", "high", "xhigh", "max"] | None = None
    llm_timeout_s: float = Field(default=120.0, gt=0)
    max_wall_s: float = Field(default=900.0, gt=0)
    # How many tool calls of ONE turn may run at the same time. 1 (the default) is the strictly sequential
    # path this loop has always taken, and stays the default because some agents define guards on call order
    # WITHIN a turn, which concurrency necessarily breaks: agent 17 reads `after_search` when a call starts,
    # so a calculation the model listed after a search in the same turn only counts as "after" while calls run
    # one at a time (contract 19.4), and it hands out result ids ("r1", "r2", ...) at call start, so the id a
    # given result carries would depend on which worker started first. Raising this is therefore a per-agent
    # decision, not a global one. Keep it small even then: most tools wait on rate-limited public APIs, so
    # extra workers would only queue up against the per-host throttle.
    max_parallel_tools: int = Field(default=1, ge=1)


class AgentResult(BaseModel):
    """Outcome of run_agent; the transcript holds assistant blocks exactly as the model sent them."""

    status: Literal["ok", "max_steps", "refused", "error"]
    final_text: str
    steps: int
    error: str | None = None
    messages: list[Message]
    usage: Usage
    # Tools this run had to stop sending strict after a compiled-grammar refusal, in the order they were
    # dropped: the request that ran was not the one the registry first built (contract 18.25).
    forced_non_strict: list[str] = Field(default_factory=list)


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


SKIPPED_CONTENT = "skipped: time limit"


def _skipped_block(call: ToolCall) -> dict[str, Any]:
    """The tool_result that answers a call the wall clock left no time for."""
    return {"type": "tool_result", "tool_use_id": call.id, "content": SKIPPED_CONTENT, "is_error": True}


def _result_block(call: ToolCall, result: ToolResult) -> dict[str, Any]:
    """The tool_result for one finished call, keyed by the id the model sent."""
    return {
        "type": "tool_result",
        "tool_use_id": call.id,
        "content": result.content,
        "is_error": not result.ok,
    }


def _log_tool_step(logger: StepLogger | None, call: ToolCall, result: ToolResult) -> None:
    """Record one finished tool call (rule 6); a skipped call is not logged, as it never ran."""
    _safe_log(
        logger,
        kind="tool",
        name=call.name,
        inputs=call.input,
        output=result.content,
        error=result.error_kind,
        duration_ms=result.duration_ms,
    )


def _run_tools(
    registry: ToolRegistry,
    calls: list[ToolCall],
    ctx: ToolContext,
    logger: StepLogger | None,
    clock: Callable[[], float],
    start: float,
    max_wall_s: float,
    max_parallel: int = 1,
) -> tuple[Message, bool]:
    """Execute calls and return ONE user message holding a tool_result per call, plus a timed-out flag.

    There is exactly one tool_result per call, in the order of `calls` -- never the order they finished in --
    with the id, content and is_error the call produced, whether they ran one at a time or together.

    Elapsed time (clock() - start) is checked against max_wall_s before a call starts. Once it has passed, that
    call and every call that has not started yet are answered with an is_error "skipped: time limit" result so
    the transcript stays valid for the API. With max_parallel > 1 the calls already running are allowed to
    finish or hit their own timeout; only calls still waiting for a worker are skipped.
    """
    if max_parallel <= 1 or len(calls) <= 1:
        return _run_tools_serially(registry, calls, ctx, logger, clock, start, max_wall_s)
    return _run_tools_in_parallel(registry, calls, ctx, logger, clock, start, max_wall_s, max_parallel)


def _run_tools_serially(
    registry: ToolRegistry,
    calls: list[ToolCall],
    ctx: ToolContext,
    logger: StepLogger | None,
    clock: Callable[[], float],
    start: float,
    max_wall_s: float,
) -> tuple[Message, bool]:
    """One call after another: the original path, kept as the default (see LoopConfig.max_parallel_tools)."""
    blocks: list[dict[str, Any]] = []
    timed_out = False
    for call in calls:
        if not timed_out and clock() - start > max_wall_s:
            timed_out = True
        if timed_out:
            blocks.append(_skipped_block(call))
            continue
        result = _execute_tool(registry, call, ctx)
        _log_tool_step(logger, call, result)
        blocks.append(_result_block(call, result))
    return Message(role="user", content=blocks), timed_out


def _run_tools_in_parallel(
    registry: ToolRegistry,
    calls: list[ToolCall],
    ctx: ToolContext,
    logger: StepLogger | None,
    clock: Callable[[], float],
    start: float,
    max_wall_s: float,
    max_parallel: int,
) -> tuple[Message, bool]:
    """Run the turn's calls on a bounded thread pool, then answer them in the order the model sent them.

    The pool only fans the calls out: each worker still goes through `registry.execute`, which runs the tool
    body on its own daemon thread and joins it for `tool.timeout_s`. Nesting that is deliberate -- the
    watchdog is what enforces the per-tool timeout, and a tool that outlives it is abandoned there, outside
    this pool, so a stuck tool cannot hold a worker (or the pool's shutdown join) past its own timeout.

    Nothing the model sees depends on which worker finished first: results are collected by index, logged in
    call order once they are all in, and turned into blocks in call order.
    """
    clock_lock = threading.Lock()  # an injected clock need not be thread-safe; reads here are serialized

    def past_deadline() -> bool:
        with clock_lock:
            return clock() - start > max_wall_s

    def work(call: ToolCall) -> ToolResult | None:
        # Checked inside the worker, not at submit time: a call still queued when the wall clock runs out has
        # not started, so it is skipped, while calls already running are left to finish.
        if past_deadline():
            return None
        return _execute_tool(registry, call, ctx)

    with ThreadPoolExecutor(max_workers=min(max_parallel, len(calls)), thread_name_prefix="tools") as pool:
        futures: list[Future[ToolResult | None]] = [pool.submit(work, call) for call in calls]
        results = [future.result() for future in futures]  # in call order; waits for every worker

    timed_out = any(result is None for result in results)
    blocks: list[dict[str, Any]] = []
    for call, result in zip(calls, results, strict=True):
        if result is None:
            blocks.append(_skipped_block(call))
            continue
        _log_tool_step(logger, call, result)  # from this thread only, in call order: step indices stay stable
        blocks.append(_result_block(call, result))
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


def is_grammar_too_large(exc: BaseException) -> bool:
    """True only for the API's compiled-grammar-size refusal, matched on the grammar wording (not the request id)."""
    return isinstance(exc, LLMBadRequestError) and GRAMMAR_TOO_LARGE_TEXT in str(exc).lower()


def _log_downgrade(
    logger: StepLogger | None,
    drop: StrictDowngrade,
    attempt: int,
    detail: str,
    forced: list[str],
) -> None:
    """Record one grammar-size downgrade as a guard step: which tool, how big it was, which attempt (rule 6)."""
    _log.warning(
        "compiled grammar too large; sending %s non-strict (%d schema bytes), attempt %d/%d",
        drop.name, drop.grammar_cost, attempt, MAX_GRAMMAR_DOWNGRADES,
    )
    _safe_log(
        logger,
        kind="guard",
        name="strict_downgrade",
        inputs={"tool": drop.name, "grammar_cost": drop.grammar_cost, "attempt": attempt},
        output={"forced_non_strict": list(forced)},
        error=detail[:500],
        duration_ms=0,
        meta={"reason": "compiled_grammar_too_large", "max_attempts": MAX_GRAMMAR_DOWNGRADES},
    )


def _complete_with_specs(
    llm: LLMClient,
    registry: ToolRegistry,
    config: LoopConfig,
    messages: list[Message],
    logger: StepLogger | None,
    forced: list[str],
) -> LLMResponse:
    """Call the LLM, recovering from a compiled-grammar refusal by dropping non-critical strict tools.

    On that refusal only (see `is_grammar_too_large`), the largest non-critical strict tool by `grammar_cost`
    stops being strict and the same request is sent again, up to MAX_GRAMMAR_DOWNGRADES times; `forced` keeps
    the names so later calls in the run start from what was learned. Any other error, and a refusal with only
    critical tools left strict, is raised unchanged -- `submit_report`'s schema enforcement is never traded away.
    """
    attempt = 0
    while True:
        # Called with no argument until something has been dropped, so the common path is exactly the call
        # (and the behaviour) it was before this piece, including for a registry that overrides specs().
        specs = registry.specs(forced) if forced else registry.specs()
        request = LLMRequest(
            model=config.model,
            system=config.system,
            messages=list(messages),
            tools=specs,
            max_tokens=config.max_tokens,
            effort=config.effort,
            timeout_s=config.llm_timeout_s,
        )
        try:
            return llm.complete(request)
        except LLMBadRequestError as exc:
            if not is_grammar_too_large(exc) or attempt >= MAX_GRAMMAR_DOWNGRADES:
                raise
            drop = registry.next_downgrade(forced)
            if drop is None:  # only critical tools are strict: fail loudly instead of weakening them
                _log.error("compiled grammar still too large with only critical tools strict; giving up")
                raise
            attempt += 1
            forced.append(drop.name)
            _log_downgrade(logger, drop, attempt, f"{type(exc).__name__}: {exc}", forced)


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
    forced: list[str],
) -> _StepOutcome:
    """Do one LLM call (started at clock reading t0) plus its tool calls; steps counts this call."""
    try:
        response = _complete_with_specs(llm, registry, config, messages, logger, forced)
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
            registry, response.tool_calls, ctx, logger, clock, start, config.max_wall_s,
            config.max_parallel_tools,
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
    forced: list[str] = []  # tools a compiled-grammar refusal forced non-strict; remembered for the whole run
    result = _run_loop(llm, registry, task, config, ctx, logger, history, clock, forced)
    result.forced_non_strict = list(forced)
    return result


def _run_loop(
    llm: LLMClient,
    registry: ToolRegistry,
    task: str,
    config: LoopConfig,
    ctx: ToolContext,
    logger: StepLogger | None,
    history: Sequence[Message],
    clock: Callable[[], float],
    forced: list[str],
) -> AgentResult:
    """The loop itself; `forced` is read and extended by every step (see _complete_with_specs)."""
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
            outcome = _step(llm, registry, config, ctx, logger, messages, clock, usage, steps, now, start, forced)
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
