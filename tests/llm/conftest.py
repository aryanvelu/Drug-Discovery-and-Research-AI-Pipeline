"""Fixtures for the bioagents.llm tests: no network, no API key, no real Claude calls.

The Anthropic SDK is replaced by `FakeSDK`, which has the one method the client uses
(`messages.create`). SDK messages and SDK exceptions are REAL SDK objects built offline, so the
exception mapping is tested against the genuine class hierarchy.
"""
from __future__ import annotations

from collections.abc import Callable
from typing import Any

import anthropic
import httpx2
import pytest

from bioagents.llm import LLMRequest, Message

_REQUEST = httpx2.Request("POST", "https://api.anthropic.com/v1/messages")


class _Messages:
    def __init__(self, owner: FakeSDK) -> None:
        self._owner = owner

    def create(self, **kwargs: Any) -> Any:
        self._owner.calls.append(kwargs)
        if not self._owner.script:
            raise AssertionError("fake SDK script exhausted")
        item = self._owner.script.pop(0)
        if isinstance(item, BaseException):
            raise item
        return item


class FakeSDK:
    """Stands in for `anthropic.Anthropic`: records the kwargs of every messages.create call."""

    def __init__(self, script: list[Any] | None = None) -> None:
        self.script: list[Any] = list(script or [])
        self.calls: list[dict[str, Any]] = []
        self.messages = _Messages(self)


@pytest.fixture
def fake_sdk() -> Callable[..., FakeSDK]:
    """Factory: fake_sdk(item, item, ...) -> FakeSDK that returns/raises the items in order."""

    def _make(*script: Any) -> FakeSDK:
        return FakeSDK(list(script))

    return _make


@pytest.fixture
def make_request() -> Callable[..., LLMRequest]:
    def _make(**overrides: Any) -> LLMRequest:
        fields: dict[str, Any] = {
            "model": "claude-haiku-5-5",
            "system": "You are a careful research assistant.",
            "messages": [Message(role="user", content="hello")],
        }
        fields.update(overrides)
        return LLMRequest(**fields)

    return _make


@pytest.fixture
def make_message() -> Callable[..., anthropic.types.Message]:
    """Build a real anthropic Message from plain dicts (content blocks, usage, stop details)."""

    def _make(
        content: list[dict[str, Any]] | None = None,
        *,
        stop_reason: str | None = "end_turn",
        usage: dict[str, Any] | None = None,
        model: str = "claude-haiku-5-5",
        stop_details: dict[str, Any] | None = None,
    ) -> anthropic.types.Message:
        data: dict[str, Any] = {
            "id": "msg_test",
            "type": "message",
            "role": "assistant",
            "model": model,
            "content": content if content is not None else [{"type": "text", "text": "ok"}],
            "stop_reason": stop_reason,
            "stop_sequence": None,
            "usage": usage if usage is not None else {"input_tokens": 10, "output_tokens": 5},
        }
        if stop_details is not None:
            data["stop_details"] = stop_details
        return anthropic.types.Message.model_validate(data)

    return _make


@pytest.fixture
def status_error() -> Callable[..., anthropic.APIStatusError]:
    """Build a real SDK status error for an HTTP status (the SDK class matching the status)."""

    classes: dict[int, type[anthropic.APIStatusError]] = {
        400: anthropic.BadRequestError,
        401: anthropic.AuthenticationError,
        403: anthropic.PermissionDeniedError,
        404: anthropic.NotFoundError,
        409: anthropic.ConflictError,
        413: anthropic.RequestTooLargeError,
        422: anthropic.UnprocessableEntityError,
        429: anthropic.RateLimitError,
        500: anthropic.InternalServerError,
        503: anthropic.ServiceUnavailableError,
        504: anthropic.DeadlineExceededError,
        529: anthropic.OverloadedError,
    }

    def _make(
        status: int, headers: dict[str, str] | None = None, message: str = "provider said no"
    ) -> anthropic.APIStatusError:
        body = {"type": "error", "error": {"type": "api_error", "message": message}}
        response = httpx2.Response(status, headers=headers or {}, json=body, request=_REQUEST)
        cls = classes.get(status, anthropic.APIStatusError)
        return cls(message, response=response, body=body)

    return _make


@pytest.fixture
def timeout_error() -> anthropic.APITimeoutError:
    return anthropic.APITimeoutError(request=_REQUEST)


@pytest.fixture
def connection_error() -> anthropic.APIConnectionError:
    return anthropic.APIConnectionError(message="Connection error.", request=_REQUEST)


@pytest.fixture
def sleeps() -> list[float]:
    """Collects the delays a RetryingClient asked to sleep; pass `sleeps.append` as `sleep`."""
    return []
