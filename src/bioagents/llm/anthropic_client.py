"""Claude API implementation of LLMClient (contract sections 4 and 7)."""
from __future__ import annotations

import logging
from typing import Any

import anthropic

from bioagents.config import load_settings
from bioagents.llm.errors import (
    LLMAuthError,
    LLMBadRequestError,
    LLMConnectionError,
    LLMError,
    LLMRateLimitError,
    LLMServerError,
    LLMTimeoutError,
)
from bioagents.llm.types import LLMRequest, LLMResponse, ToolCall, Usage

logger = logging.getLogger(__name__)

_KNOWN_STOP_REASONS = {"end_turn", "tool_use", "max_tokens", "refusal", "pause_turn"}


def _retry_after(exc: anthropic.APIStatusError) -> float | None:
    """Read a numeric retry-after header (seconds); ignore missing or non-numeric values."""
    try:
        value = exc.response.headers.get("retry-after")
        return float(value) if value is not None else None
    except (AttributeError, TypeError, ValueError):
        return None


def _translate_error(exc: Exception) -> LLMError | None:
    """Map an SDK exception to our error types (most specific first); None if it is not an SDK error."""
    msg = str(exc)
    # This SDK version builds a keyless client without complaint and only raises a TypeError when a request is
    # made ("Could not resolve authentication method"). Report it as the auth failure it is; the SDK text is not echoed.
    if isinstance(exc, TypeError) and "authentication method" in msg:
        return LLMAuthError("no Anthropic API key configured")
    # APITimeoutError subclasses APIConnectionError, so it must be checked first.
    if isinstance(exc, anthropic.APITimeoutError):
        return LLMTimeoutError(msg)
    if isinstance(exc, anthropic.APIConnectionError):
        return LLMConnectionError(msg)
    if isinstance(exc, anthropic.RateLimitError):
        return LLMRateLimitError(msg, retry_after_s=_retry_after(exc))
    if isinstance(exc, (anthropic.AuthenticationError, anthropic.PermissionDeniedError)):
        return LLMAuthError(msg)
    if isinstance(exc, anthropic.APIStatusError):
        if exc.status_code == 408:  # request timeout; the SDK retries it too
            return LLMTimeoutError(msg, retry_after_s=_retry_after(exc))
        if exc.status_code == 409 or exc.status_code >= 500:  # 409 conflict is transient; the SDK retries it too
            return LLMServerError(msg, retry_after_s=_retry_after(exc))
        # 400, 404, 422 and any other 4xx: the request itself is the problem.
        return LLMBadRequestError(msg)
    if isinstance(exc, anthropic.APIError):
        return LLMError(msg)
    return None


class AnthropicClient:
    """Calls the Claude Messages API once per request; retries and timeouts are owned by us, not the SDK."""

    def __init__(self, api_key: str | None = None, client: Any | None = None) -> None:
        # max_retries=0: RetryingClient owns retries so waits do not multiply.
        if client is None:
            if api_key is None:
                secret = load_settings().anthropic_api_key
                api_key = secret.get_secret_value() if secret is not None else None
            try:
                client = anthropic.Anthropic(api_key=api_key, max_retries=0)
            except anthropic.AnthropicError as exc:  # no key anywhere; never echo key text
                raise LLMAuthError("no Anthropic API key configured") from exc
        self._client = client

    def complete(self, request: LLMRequest) -> LLMResponse:
        """Send one non-streaming request and return a normalised response; SDK errors become LLMError subclasses."""
        params: dict[str, Any] = {
            "model": request.model,
            "max_tokens": request.max_tokens,
            "system": request.system,
            "messages": [m.model_dump(mode="json") for m in request.messages],
            "timeout": request.timeout_s,
        }
        if request.tools:
            # tool_choice is omitted (auto): forced tool use is a 400 on Claude 5.5 models.
            params["tools"] = [
                {"name": t.name, "description": t.description, "input_schema": t.input_schema, "strict": t.strict}
                for t in request.tools
            ]
        if request.effort is not None:
            params["output_config"] = {"effort": request.effort}
        if request.cache:
            # Automatic caching (contract 19.10): the API puts the breakpoint on the last cacheable block and moves
            # it forward as a loop's conversation grows. A prefix under the model's minimum is simply not cached.
            params["cache_control"] = {"type": "ephemeral"}

        try:
            message = self._client.messages.create(**params)
        except Exception as exc:
            translated = _translate_error(exc)
            if translated is None:
                raise
            logger.warning("Claude API call failed: %s", type(translated).__name__)
            raise translated from exc
        return self._to_response(message, request.model)

    @staticmethod
    def _to_response(message: Any, requested_model: str) -> LLMResponse:
        """Convert an SDK Message into an LLMResponse, keeping the raw content blocks unmodified."""
        # Same dump options the SDK uses when it serialises content blocks for a request.
        blocks: list[dict[str, Any]] = [
            b.model_dump(mode="json", exclude_unset=True, by_alias=True) for b in message.content
        ]
        text = "".join(b.get("text", "") for b in blocks if b.get("type") == "text")
        tool_calls = [
            ToolCall(id=b["id"], name=b["name"], input=dict(b.get("input") or {}))
            for b in blocks
            if b.get("type") == "tool_use"
        ]
        stop_reason = message.stop_reason if message.stop_reason in _KNOWN_STOP_REASONS else "other"
        stop_details = None
        if stop_reason == "refusal" and getattr(message, "stop_details", None) is not None:
            stop_details = message.stop_details.model_dump(mode="json")
        u = message.usage
        usage = Usage(
            input_tokens=u.input_tokens or 0,
            output_tokens=u.output_tokens or 0,
            cache_read_tokens=getattr(u, "cache_read_input_tokens", 0) or 0,
            cache_write_tokens=getattr(u, "cache_creation_input_tokens", 0) or 0,
        )
        return LLMResponse(
            text=text,
            tool_calls=tool_calls,
            stop_reason=stop_reason,
            usage=usage,
            model=message.model or requested_model,
            assistant_content=blocks,
            stop_details=stop_details,
        )
