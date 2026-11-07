"""Provider-neutral request/response types for LLM calls (contract section 4)."""
from __future__ import annotations

from typing import Any, Literal, Protocol

from pydantic import BaseModel, Field


class ToolSpec(BaseModel):
    """A tool as advertised to the model."""

    name: str
    description: str
    input_schema: dict[str, Any]
    strict: bool = True


class Message(BaseModel):
    """One conversation message; content blocks are plain dicts exactly as the provider sent/expects."""

    role: Literal["user", "assistant"]
    content: str | list[dict[str, Any]]


class Usage(BaseModel):
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0


class ToolCall(BaseModel):
    id: str
    name: str
    input: dict[str, Any]


class LLMRequest(BaseModel):
    model: str
    system: str
    messages: list[Message]
    tools: list[ToolSpec] = Field(default_factory=list)
    max_tokens: int = Field(default=16000, ge=1, le=16000)  # non-streaming only in v1
    effort: Literal["low", "medium", "high", "xhigh", "max"] | None = None
    timeout_s: float = Field(default=120.0, gt=0)
    # Automatic prompt caching (contract 19.10, owner 2026-11-07): the Claude client sends a top-level
    # `cache_control` (5-minute TTL), so a tool loop's later calls read the earlier prefix at the cache-read rate.
    cache: bool = True


class LLMResponse(BaseModel):
    text: str
    tool_calls: list[ToolCall] = Field(default_factory=list)
    stop_reason: Literal["end_turn", "tool_use", "max_tokens", "refusal", "pause_turn", "other"]
    usage: Usage = Field(default_factory=Usage)
    model: str
    # Raw content blocks (thinking included). Append VERBATIM as the next assistant message.
    assistant_content: list[dict[str, Any]] = Field(default_factory=list)
    stop_details: dict[str, Any] | None = None


class LLMClient(Protocol):
    """Anything that can answer an LLMRequest: the Claude client, the retry wrapper, the fake."""

    def complete(self, request: LLMRequest) -> LLMResponse: ...
