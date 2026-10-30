"""Protocol conformance, retry + Claude client together, and the real SDK over a mock HTTP transport."""
from __future__ import annotations

import inspect
import json

import anthropic
import httpx2
import pytest

from bioagents.llm import (
    AnthropicClient,
    FakeLLMClient,
    LLMAuthError,
    LLMClient,
    LLMRateLimitError,
    LLMResponse,
    LLMServerError,
    LLMTimeoutError,
    RetryingClient,
    RetryPolicy,
    text_response,
)

HALF = lambda: 0.5  # noqa: E731


def _use(client: LLMClient, request) -> LLMResponse:
    """A function typed against the Protocol: anything passed here must behave like an LLMClient."""
    return client.complete(request)


class TestProtocol:
    def _clients(self, fake_sdk, make_message):
        fake = FakeLLMClient([text_response("a")])
        retrying = RetryingClient(FakeLLMClient([text_response("b")]), sleep=lambda s: None, rng=HALF)
        claude = AnthropicClient(client=fake_sdk(make_message([{"type": "text", "text": "c"}])))
        return {"fake": fake, "retrying": retrying, "anthropic": claude}

    @pytest.mark.parametrize("name", ["fake", "retrying", "anthropic"])
    def test_signature_matches_the_protocol(self, name, fake_sdk, make_message):
        client = self._clients(fake_sdk, make_message)[name]
        proto = inspect.signature(LLMClient.complete)
        impl = inspect.signature(client.complete)
        assert list(impl.parameters) == [p for p in proto.parameters if p != "self"]

    @pytest.mark.parametrize("name, text", [("fake", "a"), ("retrying", "b"), ("anthropic", "c")])
    def test_each_client_answers_an_llm_request_with_an_llm_response(self, name, text, fake_sdk, make_message, make_request):
        client = self._clients(fake_sdk, make_message)[name]
        response = _use(client, make_request())
        assert isinstance(response, LLMResponse)
        assert response.text == text

    def test_retrying_client_can_wrap_a_retrying_client(self, make_request):
        inner = RetryingClient(FakeLLMClient([text_response("deep")]), sleep=lambda s: None, rng=HALF)
        outer = RetryingClient(inner, sleep=lambda s: None, rng=HALF)
        assert outer.complete(make_request()).text == "deep"


class TestRetryingClientOverAnthropicClient:
    def test_timeouts_are_retried_with_exponential_waits_then_succeed(
        self, fake_sdk, make_message, timeout_error, make_request, sleeps
    ):
        sdk = fake_sdk(timeout_error, timeout_error, make_message([{"type": "text", "text": "done"}]))
        client = RetryingClient(AnthropicClient(client=sdk), sleep=sleeps.append, rng=HALF)
        assert client.complete(make_request()).text == "done"
        assert sleeps == [1.0, 2.0]
        assert len(sdk.calls) == 3

    def test_persistent_server_errors_stop_after_max_attempts(self, fake_sdk, status_error, make_request, sleeps):
        sdk = fake_sdk(*[status_error(529) for _ in range(6)])
        client = RetryingClient(AnthropicClient(client=sdk), sleep=sleeps.append, rng=HALF)
        with pytest.raises(LLMServerError):
            client.complete(make_request())
        assert len(sdk.calls) == 4
        assert sleeps == [1.0, 2.0, 4.0]

    def test_rate_limit_retry_after_header_sets_the_wait(self, fake_sdk, status_error, make_message, make_request, sleeps):
        sdk = fake_sdk(status_error(429, headers={"retry-after": "9"}), make_message())
        client = RetryingClient(AnthropicClient(client=sdk), sleep=sleeps.append, rng=HALF)
        client.complete(make_request())
        assert sleeps == [9.0]

    @pytest.mark.parametrize("status", [400, 401, 403, 404, 422])
    def test_client_errors_are_not_retried(self, status, fake_sdk, status_error, make_request, sleeps):
        sdk = fake_sdk(status_error(status), status_error(status))
        client = RetryingClient(AnthropicClient(client=sdk), sleep=sleeps.append, rng=HALF)
        with pytest.raises(Exception) as info:
            client.complete(make_request())
        assert type(info.value).__name__ in {"LLMBadRequestError", "LLMAuthError"}
        assert len(sdk.calls) == 1
        assert sleeps == []

    def test_exhausted_rate_limit_raises_the_last_error(self, fake_sdk, status_error, make_request, sleeps):
        sdk = fake_sdk(status_error(429), status_error(429))
        policy = RetryPolicy(max_attempts=2)
        client = RetryingClient(AnthropicClient(client=sdk), policy, sleep=sleeps.append, rng=HALF)
        with pytest.raises(LLMRateLimitError):
            client.complete(make_request())
        assert len(sdk.calls) == 2


def _ok_body(text: str = "hi") -> dict:
    return {
        "id": "msg_1",
        "type": "message",
        "role": "assistant",
        "model": "claude-haiku-5-5",
        "content": [{"type": "text", "text": text}],
        "stop_reason": "end_turn",
        "stop_sequence": None,
        "usage": {"input_tokens": 3, "output_tokens": 1},
    }


@pytest.fixture
def mock_http(monkeypatch):
    """Route the REAL anthropic SDK through httpx2.MockTransport (no network). Returns (seen_requests, set_handler)."""
    seen: list[httpx2.Request] = []
    state = {"handler": lambda request: httpx2.Response(200, json=_ok_body())}
    real = anthropic.Anthropic

    def handler(request: httpx2.Request) -> httpx2.Response:
        seen.append(request)
        return state["handler"](request)

    def factory(**kwargs):
        http_client = httpx2.Client(transport=httpx2.MockTransport(handler))
        return real(http_client=http_client, **kwargs)

    monkeypatch.setattr(anthropic, "Anthropic", factory)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    return seen, lambda h: state.update(handler=h)


class TestRealSdkOverMockTransport:
    def test_wire_body_has_no_forbidden_parameters_and_carries_effort_and_tools(self, mock_http, make_request):
        from bioagents.llm import ToolSpec

        seen, _ = mock_http
        tool = ToolSpec(name="t", description="d", input_schema={"type": "object", "properties": {}})
        client = AnthropicClient(api_key="sk-ant-fake-for-tests")
        r = client.complete(make_request(tools=[tool], effort="high", max_tokens=500))
        assert r.text == "hi"
        body = json.loads(seen[0].content)
        for key in ("temperature", "top_p", "top_k", "thinking", "tool_choice"):
            assert key not in body
        assert body["model"] == "claude-haiku-5-5"
        assert body["max_tokens"] == 500
        assert body["output_config"] == {"effort": "high"}
        assert body["tools"][0]["strict"] is True
        assert body["messages"][-1]["role"] == "user"

    def test_api_key_is_sent_only_in_the_auth_header(self, mock_http, make_request):
        seen, _ = mock_http
        key = "sk-ant-fake-for-tests"
        AnthropicClient(api_key=key).complete(make_request())
        assert seen[0].headers["x-api-key"] == key
        assert key not in seen[0].content.decode()

    def test_the_sdk_does_not_retry_on_its_own(self, mock_http, make_request):
        seen, set_handler = mock_http
        set_handler(lambda request: httpx2.Response(529, json={"type": "error", "error": {"type": "overloaded_error", "message": "busy"}}))
        client = AnthropicClient(api_key="sk-ant-fake-for-tests")
        with pytest.raises(LLMServerError):
            client.complete(make_request())
        assert len(seen) == 1

    def test_429_with_retry_after_header_over_http(self, mock_http, make_request):
        _, set_handler = mock_http
        set_handler(
            lambda request: httpx2.Response(
                429,
                headers={"retry-after": "4"},
                json={"type": "error", "error": {"type": "rate_limit_error", "message": "slow down"}},
            )
        )
        with pytest.raises(LLMRateLimitError) as info:
            AnthropicClient(api_key="sk-ant-fake-for-tests").complete(make_request())
        assert info.value.retry_after_s == 4.0

    def test_401_over_http_is_an_auth_error_that_does_not_echo_the_key(self, mock_http, make_request):
        _, set_handler = mock_http
        set_handler(
            lambda request: httpx2.Response(
                401, json={"type": "error", "error": {"type": "authentication_error", "message": "invalid x-api-key"}}
            )
        )
        key = "sk-ant-fake-for-tests"
        with pytest.raises(LLMAuthError) as info:
            AnthropicClient(api_key=key).complete(make_request())
        assert key not in str(info.value)

    def test_transport_timeout_over_http_becomes_llm_timeout_error(self, mock_http, make_request):
        _, set_handler = mock_http

        def boom(request):
            raise httpx2.ReadTimeout("slow", request=request)

        set_handler(boom)
        with pytest.raises(LLMTimeoutError):
            AnthropicClient(api_key="sk-ant-fake-for-tests").complete(make_request(timeout_s=1))

    def test_real_message_with_thinking_roundtrips_verbatim(self, mock_http, make_request):
        _, set_handler = mock_http
        blocks = [
            {"type": "thinking", "thinking": "plan", "signature": "sig-1"},
            {"type": "tool_use", "id": "toolu_1", "name": "t", "input": {"a": 1}},
        ]
        body = _ok_body()
        body["content"] = blocks
        body["stop_reason"] = "tool_use"
        set_handler(lambda request: httpx2.Response(200, json=body))
        r = AnthropicClient(api_key="sk-ant-fake-for-tests").complete(make_request())
        assert r.assistant_content == blocks
        assert r.tool_calls[0].input == {"a": 1}
        assert r.stop_reason == "tool_use"
