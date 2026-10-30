"""Small builders shared by the agent loop tests."""
from __future__ import annotations

from typing import Any

from bioagents.llm import LLMResponse, ToolCall, Usage


def call(call_id: str, name: str, **tool_input: Any) -> ToolCall:
    """Build a ToolCall with keyword arguments as the tool input."""
    return ToolCall(id=call_id, name=name, input=tool_input)


def with_usage(response: LLMResponse, input_tokens: int = 0, output_tokens: int = 0,
               cache_read_tokens: int = 0, cache_write_tokens: int = 0) -> LLMResponse:
    """Return a copy of the response carrying the given token usage."""
    usage = Usage(
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        cache_read_tokens=cache_read_tokens,
        cache_write_tokens=cache_write_tokens,
    )
    return response.model_copy(update={"usage": usage})
