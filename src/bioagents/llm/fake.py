"""Scripted fake LLM client for tests (contract section 4)."""
from __future__ import annotations

from collections import deque
from typing import Any

from bioagents.llm.types import LLMRequest, LLMResponse, ToolCall


class FakeLLMClient:
    """Replays a script of responses (or exceptions to raise) and records every request it receives."""

    def __init__(self, script: list[LLMResponse | Exception]) -> None:
        self._script: deque[LLMResponse | Exception] = deque(script)
        self.requests: list[LLMRequest] = []

    def complete(self, request: LLMRequest) -> LLMResponse:
        """Record the request, then return or raise the next scripted item."""
        self.requests.append(request)
        if not self._script:
            raise AssertionError("fake LLM script exhausted")
        item = self._script.popleft()
        if isinstance(item, Exception):
            raise item
        return item


def text_response(text: str, **kw: Any) -> LLMResponse:
    """Build an end_turn response with only text; keyword arguments override any LLMResponse field."""
    fields: dict[str, Any] = {
        "text": text,
        "stop_reason": "end_turn",
        "model": "fake-model",
        "assistant_content": [{"type": "text", "text": text}],
    }
    fields.update(kw)
    return LLMResponse(**fields)


def tool_call_response(*calls: ToolCall, text: str = "") -> LLMResponse:
    """Build a tool_use response that asks for the given tool calls (optionally preceded by text)."""
    blocks: list[dict[str, Any]] = []
    if text:
        blocks.append({"type": "text", "text": text})
    blocks.extend({"type": "tool_use", "id": c.id, "name": c.name, "input": c.input} for c in calls)
    return LLMResponse(
        text=text,
        tool_calls=list(calls),
        stop_reason="tool_use",
        model="fake-model",
        assistant_content=blocks,
    )
