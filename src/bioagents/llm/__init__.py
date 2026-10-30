"""LLM client package: provider-neutral types, errors, retry wrapper, Claude client and a fake for tests."""
from __future__ import annotations

from bioagents.llm.anthropic_client import AnthropicClient
from bioagents.llm.errors import (
    LLMAuthError,
    LLMBadRequestError,
    LLMConnectionError,
    LLMError,
    LLMRateLimitError,
    LLMServerError,
    LLMTimeoutError,
    RetryableLLMError,
)
from bioagents.llm.fake import FakeLLMClient, text_response, tool_call_response
from bioagents.llm.retry import RetryingClient, RetryPolicy
from bioagents.llm.types import (
    LLMClient,
    LLMRequest,
    LLMResponse,
    Message,
    ToolCall,
    ToolSpec,
    Usage,
)

__all__ = [
    "AnthropicClient",
    "FakeLLMClient",
    "LLMAuthError",
    "LLMBadRequestError",
    "LLMClient",
    "LLMConnectionError",
    "LLMError",
    "LLMRateLimitError",
    "LLMRequest",
    "LLMResponse",
    "LLMServerError",
    "LLMTimeoutError",
    "Message",
    "RetryPolicy",
    "RetryableLLMError",
    "RetryingClient",
    "ToolCall",
    "ToolSpec",
    "Usage",
    "text_response",
    "tool_call_response",
]
