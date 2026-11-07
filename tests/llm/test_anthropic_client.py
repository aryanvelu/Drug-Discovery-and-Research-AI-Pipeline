"""AnthropicClient against a fake SDK (no network). Contract sections 4 and 7."""
from __future__ import annotations

import logging

import anthropic
import httpx2
import pytest

from bioagents.config import Settings
from bioagents.llm import anthropic_client as client_mod
from bioagents.llm import (
    AnthropicClient,
    LLMAuthError,
    LLMBadRequestError,
    LLMConnectionError,
    LLMError,
    LLMRateLimitError,
    LLMServerError,
    LLMTimeoutError,
    Message,
    RetryableLLMError,
    ToolSpec,
)

FORBIDDEN_PARAMS = {"temperature", "top_p", "top_k", "thinking", "prefill", "tool_choice", "budget_tokens"}

TOOL = ToolSpec(
    name="vector_search",
    description="Search the literature index.",
    input_schema={
        "type": "object",
        "properties": {"query": {"type": "string"}},
        "required": ["query"],
        "additionalProperties": False,
    },
)


class TestRequestParameters:
    def test_minimal_request_sends_exactly_the_contract_parameters(self, fake_sdk, make_message, make_request):
        sdk = fake_sdk(make_message())
        AnthropicClient(client=sdk).complete(make_request())
        assert len(sdk.calls) == 1
        # cache_control: automatic prompt caching is on by default (contract 19.10)
        assert set(sdk.calls[0]) == {"model", "max_tokens", "system", "messages", "timeout", "cache_control"}

    def test_values_are_passed_through(self, fake_sdk, make_message, make_request):
        sdk = fake_sdk(make_message())
        req = make_request(model="claude-opus-5-5", system="SYS", max_tokens=777, timeout_s=33.5)
        AnthropicClient(client=sdk).complete(req)
        call = sdk.calls[0]
        assert call["model"] == "claude-opus-5-5"
        assert call["system"] == "SYS"
        assert call["max_tokens"] == 777
        assert call["timeout"] == 33.5

    def test_every_call_gets_its_own_timeout(self, fake_sdk, make_message, make_request):
        sdk = fake_sdk(make_message(), make_message())
        client = AnthropicClient(client=sdk)
        client.complete(make_request(timeout_s=5))
        client.complete(make_request(timeout_s=60))
        assert [c["timeout"] for c in sdk.calls] == [5, 60]

    def test_tools_omitted_when_none_given(self, fake_sdk, make_message, make_request):
        sdk = fake_sdk(make_message())
        AnthropicClient(client=sdk).complete(make_request(tools=[]))
        assert "tools" not in sdk.calls[0]

    def test_tools_are_sent_with_strict_and_schema(self, fake_sdk, make_message, make_request):
        sdk = fake_sdk(make_message())
        AnthropicClient(client=sdk).complete(make_request(tools=[TOOL]))
        assert sdk.calls[0]["tools"] == [
            {
                "name": "vector_search",
                "description": "Search the literature index.",
                "input_schema": TOOL.input_schema,
                "strict": True,
            }
        ]

    def test_each_tool_keeps_its_own_strict_flag(self, fake_sdk, make_message, make_request):
        loose = ToolSpec(name="loose", description="d", input_schema={"type": "object"}, strict=False)
        sdk = fake_sdk(make_message())
        AnthropicClient(client=sdk).complete(make_request(tools=[TOOL, loose]))
        assert [t["strict"] for t in sdk.calls[0]["tools"]] == [True, False]

    @pytest.mark.parametrize("effort", ["low", "medium", "high", "xhigh", "max"])
    def test_effort_goes_into_output_config(self, effort, fake_sdk, make_message, make_request):
        sdk = fake_sdk(make_message())
        AnthropicClient(client=sdk).complete(make_request(effort=effort))
        assert sdk.calls[0]["output_config"] == {"effort": effort}

    def test_no_output_config_without_effort(self, fake_sdk, make_message, make_request):
        sdk = fake_sdk(make_message())
        AnthropicClient(client=sdk).complete(make_request(effort=None))
        assert "output_config" not in sdk.calls[0]

    @pytest.mark.parametrize("effort", [None, "high"])
    @pytest.mark.parametrize("with_tools", [False, True])
    def test_forbidden_parameters_are_never_sent(self, effort, with_tools, fake_sdk, make_message, make_request):
        sdk = fake_sdk(make_message())
        req = make_request(effort=effort, tools=[TOOL] if with_tools else [])
        AnthropicClient(client=sdk).complete(req)
        assert FORBIDDEN_PARAMS.isdisjoint(sdk.calls[0])
        assert all(k not in str(sdk.calls[0].get("output_config", {})) for k in ("temperature", "thinking"))

    def test_messages_are_plain_dicts_with_blocks_unchanged(self, fake_sdk, make_message, make_request):
        thinking = {"type": "thinking", "thinking": "hmm", "signature": "sig-abc"}
        tool_use = {"type": "tool_use", "id": "toolu_1", "name": "vector_search", "input": {"query": "tau"}}
        tool_result = {"type": "tool_result", "tool_use_id": "toolu_1", "content": "[]", "is_error": False}
        msgs = [
            Message(role="user", content="question"),
            Message(role="assistant", content=[thinking, tool_use]),
            Message(role="user", content=[tool_result]),
        ]
        sdk = fake_sdk(make_message())
        AnthropicClient(client=sdk).complete(make_request(messages=msgs))
        sent = sdk.calls[0]["messages"]
        assert sent == [
            {"role": "user", "content": "question"},
            {"role": "assistant", "content": [thinking, tool_use]},
            {"role": "user", "content": [tool_result]},
        ]
        assert all(type(m) is dict for m in sent)

    def test_last_message_is_never_an_added_assistant_prefill(self, fake_sdk, make_message, make_request):
        sdk = fake_sdk(make_message())
        AnthropicClient(client=sdk).complete(make_request())
        assert sdk.calls[0]["messages"][-1]["role"] == "user"

    def test_huge_prompt_is_passed_through_unchanged(self, fake_sdk, make_message, make_request):
        big = "word " * 400_000
        sdk = fake_sdk(make_message())
        AnthropicClient(client=sdk).complete(make_request(system=big, messages=[Message(role="user", content=big)]))
        assert sdk.calls[0]["system"] == big
        assert sdk.calls[0]["messages"][0]["content"] == big


class TestConstruction:
    def test_builds_sdk_client_with_retries_disabled(self, monkeypatch):
        seen: dict = {}

        class Spy:
            def __init__(self, **kwargs):
                seen.update(kwargs)

        monkeypatch.setattr(anthropic, "Anthropic", Spy)
        AnthropicClient(api_key="sk-ant-whatever")
        assert seen["max_retries"] == 0
        assert seen["api_key"] == "sk-ant-whatever"

    def test_api_key_defaults_to_none_so_the_sdk_reads_the_environment(self, monkeypatch):
        # With no key in the settings either, None is passed on and the SDK looks in the environment itself.
        monkeypatch.setattr(client_mod, "load_settings", lambda: Settings())
        seen: dict = {}

        class Spy:
            def __init__(self, **kwargs):
                seen.update(kwargs)

        monkeypatch.setattr(anthropic, "Anthropic", Spy)
        AnthropicClient()
        assert seen["api_key"] is None
        assert seen["max_retries"] == 0

    def test_injected_client_is_used_and_no_sdk_client_is_built(self, monkeypatch, fake_sdk, make_message, make_request):
        def boom(**kwargs):
            raise AssertionError("must not build a real SDK client")

        monkeypatch.setattr(anthropic, "Anthropic", boom)
        sdk = fake_sdk(make_message())
        AnthropicClient(client=sdk).complete(make_request())
        assert len(sdk.calls) == 1

    def test_real_sdk_client_has_retries_disabled(self):
        client = AnthropicClient(api_key="sk-ant-test-not-real")
        assert client._client.max_retries == 0


class TestExceptionMapping:
    @pytest.mark.parametrize("status", [400, 404, 413, 422])
    def test_other_client_errors_are_bad_requests(self, status, fake_sdk, status_error, make_request):
        sdk = fake_sdk(status_error(status))
        with pytest.raises(LLMBadRequestError) as info:
            AnthropicClient(client=sdk).complete(make_request())
        assert not isinstance(info.value, RetryableLLMError)

    @pytest.mark.parametrize("status", [401, 403])
    def test_auth_failures(self, status, fake_sdk, status_error, make_request):
        sdk = fake_sdk(status_error(status))
        with pytest.raises(LLMAuthError) as info:
            AnthropicClient(client=sdk).complete(make_request())
        assert not isinstance(info.value, RetryableLLMError)

    @pytest.mark.parametrize("status", [500, 502, 503, 504, 529, 599])
    def test_server_errors_including_overloaded_are_retryable(self, status, fake_sdk, status_error, make_request):
        sdk = fake_sdk(status_error(status))
        with pytest.raises(LLMServerError) as info:
            AnthropicClient(client=sdk).complete(make_request())
        assert isinstance(info.value, RetryableLLMError)

    def test_rate_limit_without_header(self, fake_sdk, status_error, make_request):
        sdk = fake_sdk(status_error(429))
        with pytest.raises(LLMRateLimitError) as info:
            AnthropicClient(client=sdk).complete(make_request())
        assert info.value.retry_after_s is None

    @pytest.mark.parametrize("header, expected", [("7", 7.0), ("2.5", 2.5), ("0", 0.0), ("120", 120.0)])
    def test_rate_limit_numeric_retry_after(self, header, expected, fake_sdk, status_error, make_request):
        sdk = fake_sdk(status_error(429, headers={"retry-after": header}))
        with pytest.raises(LLMRateLimitError) as info:
            AnthropicClient(client=sdk).complete(make_request())
        assert info.value.retry_after_s == expected

    @pytest.mark.parametrize("header", ["Wed, 21 Oct 2026 07:28:00 GMT", "soon", ""])
    def test_rate_limit_non_numeric_retry_after_is_ignored(self, header, fake_sdk, status_error, make_request):
        sdk = fake_sdk(status_error(429, headers={"retry-after": header}))
        with pytest.raises(LLMRateLimitError) as info:
            AnthropicClient(client=sdk).complete(make_request())
        assert info.value.retry_after_s is None

    def test_timeout_maps_to_timeout_error_not_connection_error(self, fake_sdk, timeout_error, make_request):
        sdk = fake_sdk(timeout_error)
        with pytest.raises(LLMTimeoutError) as info:
            AnthropicClient(client=sdk).complete(make_request())
        assert type(info.value) is LLMTimeoutError
        assert isinstance(info.value, RetryableLLMError)

    def test_connection_error(self, fake_sdk, connection_error, make_request):
        sdk = fake_sdk(connection_error)
        with pytest.raises(LLMConnectionError) as info:
            AnthropicClient(client=sdk).complete(make_request())
        assert type(info.value) is LLMConnectionError
        assert isinstance(info.value, RetryableLLMError)

    def test_other_sdk_api_error_becomes_plain_llm_error(self, fake_sdk, make_request):
        req = httpx2.Request("POST", "https://api.anthropic.com/v1/messages")
        sdk = fake_sdk(anthropic.APIError("weird sdk failure", req, body=None))
        with pytest.raises(LLMError) as info:
            AnthropicClient(client=sdk).complete(make_request())
        assert type(info.value) is LLMError

    @pytest.mark.parametrize("exc", [ValueError("bug"), RuntimeError("bug"), KeyError("k"), TypeError("t")])
    def test_non_sdk_exceptions_are_reraised_unchanged(self, exc, fake_sdk, make_request):
        sdk = fake_sdk(exc)
        with pytest.raises(type(exc)) as info:
            AnthropicClient(client=sdk).complete(make_request())
        assert info.value is exc

    def test_original_sdk_exception_is_chained(self, fake_sdk, status_error, make_request):
        original = status_error(429)
        sdk = fake_sdk(original)
        with pytest.raises(LLMRateLimitError) as info:
            AnthropicClient(client=sdk).complete(make_request())
        assert info.value.__cause__ is original

    def test_the_sdk_is_called_once_per_complete_even_on_failure(self, fake_sdk, status_error, make_request):
        sdk = fake_sdk(status_error(503), status_error(503))
        with pytest.raises(LLMServerError):
            AnthropicClient(client=sdk).complete(make_request())
        assert len(sdk.calls) == 1


class TestResponseConversion:
    def test_plain_text_response(self, fake_sdk, make_message, make_request):
        sdk = fake_sdk(make_message([{"type": "text", "text": "Hello there"}], model="claude-haiku-5-5"))
        r = AnthropicClient(client=sdk).complete(make_request())
        assert r.text == "Hello there"
        assert r.stop_reason == "end_turn"
        assert r.tool_calls == []
        assert r.model == "claude-haiku-5-5"
        assert r.stop_details is None

    def test_multiple_text_blocks_are_joined_in_order(self, fake_sdk, make_message, make_request):
        blocks = [
            {"type": "text", "text": "First part. "},
            {"type": "thinking", "thinking": "private", "signature": "s"},
            {"type": "text", "text": "Second part."},
        ]
        r = AnthropicClient(client=fake_sdk(make_message(blocks))).complete(make_request())
        assert "First part." in r.text and "Second part." in r.text
        assert r.text.index("First part.") < r.text.index("Second part.")
        assert "private" not in r.text

    def test_thinking_and_all_blocks_are_kept_verbatim_in_assistant_content(self, fake_sdk, make_message, make_request):
        blocks = [
            {"type": "thinking", "thinking": "I should search.", "signature": "sig-xyz"},
            {"type": "text", "text": "Searching."},
            {"type": "tool_use", "id": "toolu_9", "name": "vector_search", "input": {"query": "APOE", "k": 3}},
        ]
        r = AnthropicClient(client=fake_sdk(make_message(blocks, stop_reason="tool_use"))).complete(make_request())
        assert r.assistant_content == blocks
        assert all(type(b) is dict for b in r.assistant_content)

    def test_assistant_content_can_be_sent_back_and_reaches_the_sdk_unchanged(self, fake_sdk, make_message, make_request):
        blocks = [
            {"type": "thinking", "thinking": "plan", "signature": "sig-1"},
            {"type": "tool_use", "id": "toolu_1", "name": "get_chunk", "input": {"chunk_id": 4}},
        ]
        sdk = fake_sdk(make_message(blocks, stop_reason="tool_use"), make_message())
        client = AnthropicClient(client=sdk)
        first = client.complete(make_request())
        follow_up = make_request(
            messages=[
                Message(role="user", content="q"),
                Message(role="assistant", content=first.assistant_content),
                Message(role="user", content=[{"type": "tool_result", "tool_use_id": "toolu_1", "content": "x"}]),
            ]
        )
        client.complete(follow_up)
        assert sdk.calls[1]["messages"][1]["content"] == blocks

    def test_tool_calls_are_parsed_as_data(self, fake_sdk, make_message, make_request):
        blocks = [
            {"type": "tool_use", "id": "toolu_a", "name": "vector_search", "input": {"query": "tau", "k": 5}},
            {"type": "tool_use", "id": "toolu_b", "name": "get_chunk", "input": {"chunk_id": 12}},
        ]
        r = AnthropicClient(client=fake_sdk(make_message(blocks, stop_reason="tool_use"))).complete(make_request())
        assert r.stop_reason == "tool_use"
        assert [(c.id, c.name, c.input) for c in r.tool_calls] == [
            ("toolu_a", "vector_search", {"query": "tau", "k": 5}),
            ("toolu_b", "get_chunk", {"chunk_id": 12}),
        ]

    def test_tool_call_with_empty_input(self, fake_sdk, make_message, make_request):
        blocks = [{"type": "tool_use", "id": "toolu_a", "name": "ping", "input": {}}]
        r = AnthropicClient(client=fake_sdk(make_message(blocks, stop_reason="tool_use"))).complete(make_request())
        assert r.tool_calls[0].input == {}

    def test_empty_content_gives_empty_text(self, fake_sdk, make_message, make_request):
        r = AnthropicClient(client=fake_sdk(make_message([]))).complete(make_request())
        assert r.text == ""
        assert r.assistant_content == []

    @pytest.mark.parametrize("reason", ["end_turn", "tool_use", "max_tokens", "refusal", "pause_turn"])
    def test_known_stop_reasons_pass_through(self, reason, fake_sdk, make_message, make_request):
        r = AnthropicClient(client=fake_sdk(make_message(stop_reason=reason))).complete(make_request())
        assert r.stop_reason == reason

    @pytest.mark.parametrize("reason", ["stop_sequence", "model_context_window_exceeded", None])
    def test_unknown_or_missing_stop_reason_becomes_other(self, reason, fake_sdk, make_message, make_request):
        r = AnthropicClient(client=fake_sdk(make_message(stop_reason=reason))).complete(make_request())
        assert r.stop_reason == "other"

    def test_refusal_is_a_normal_response_with_stop_details(self, fake_sdk, make_message, make_request):
        details = {"type": "refusal", "category": "bio", "explanation": "Declined for safety."}
        msg = make_message([{"type": "text", "text": "I can't help."}], stop_reason="refusal", stop_details=details)
        r = AnthropicClient(client=fake_sdk(msg)).complete(make_request())
        assert r.stop_reason == "refusal"
        assert r.text == "I can't help."
        assert r.stop_details is not None
        assert r.stop_details["category"] == "bio"
        assert r.stop_details["explanation"] == "Declined for safety."

    def test_refusal_without_details_has_none(self, fake_sdk, make_message, make_request):
        r = AnthropicClient(client=fake_sdk(make_message(stop_reason="refusal"))).complete(make_request())
        assert r.stop_reason == "refusal"
        assert r.stop_details is None

    def test_usage_is_mapped(self, fake_sdk, make_message, make_request):
        usage = {
            "input_tokens": 100,
            "output_tokens": 40,
            "cache_read_input_tokens": 70,
            "cache_creation_input_tokens": 20,
        }
        r = AnthropicClient(client=fake_sdk(make_message(usage=usage))).complete(make_request())
        assert (r.usage.input_tokens, r.usage.output_tokens) == (100, 40)
        assert (r.usage.cache_read_tokens, r.usage.cache_write_tokens) == (70, 20)

    def test_none_cache_counts_are_treated_as_zero(self, fake_sdk, make_message, make_request):
        usage = {
            "input_tokens": 8,
            "output_tokens": 2,
            "cache_read_input_tokens": None,
            "cache_creation_input_tokens": None,
        }
        r = AnthropicClient(client=fake_sdk(make_message(usage=usage))).complete(make_request())
        assert (r.usage.cache_read_tokens, r.usage.cache_write_tokens) == (0, 0)

    def test_missing_cache_counts_are_treated_as_zero(self, fake_sdk, make_message, make_request):
        r = AnthropicClient(client=fake_sdk(make_message(usage={"input_tokens": 1, "output_tokens": 1}))).complete(
            make_request()
        )
        assert r.usage.cache_read_tokens == 0 and r.usage.cache_write_tokens == 0

    def test_model_comes_from_the_response(self, fake_sdk, make_message, make_request):
        sdk = fake_sdk(make_message(model="claude-opus-5-5"))
        r = AnthropicClient(client=sdk).complete(make_request(model="claude-haiku-5-5"))
        assert r.model == "claude-opus-5-5"

    def test_huge_text_response(self, fake_sdk, make_message, make_request):
        text = "a" * 1_000_000
        r = AnthropicClient(client=fake_sdk(make_message([{"type": "text", "text": text}]))).complete(make_request())
        assert len(r.text) == 1_000_000


class TestApiKeyIsNeverExposed:
    SECRET = "sk-ant-api03-TOPSECRETVALUE0123456789"

    def test_not_in_repr_or_str_of_the_client(self):
        client = AnthropicClient(api_key=self.SECRET)
        for text in (repr(client), str(client), f"{client}", f"{client!r}"):
            assert self.SECRET not in text

    def test_not_in_repr_or_str_of_a_client_wrapping_an_injected_sdk(self, fake_sdk):
        client = AnthropicClient(api_key=self.SECRET, client=fake_sdk())
        assert self.SECRET not in repr(client)
        assert self.SECRET not in str(client)

    @pytest.mark.parametrize("status", [400, 401, 403, 404, 429, 500, 529])
    def test_not_in_raised_errors_or_logs(self, status, fake_sdk, status_error, make_request, caplog):
        sdk = fake_sdk(status_error(status))
        client = AnthropicClient(api_key=self.SECRET, client=sdk)
        with caplog.at_level(logging.DEBUG):
            with pytest.raises(LLMError) as info:
                client.complete(make_request())
        assert self.SECRET not in str(info.value)
        assert self.SECRET not in repr(info.value)
        assert self.SECRET not in caplog.text

    def test_not_in_timeout_or_connection_errors(self, fake_sdk, timeout_error, connection_error, make_request, caplog):
        client = AnthropicClient(api_key=self.SECRET, client=fake_sdk(timeout_error, connection_error))
        with caplog.at_level(logging.DEBUG):
            for _ in range(2):
                with pytest.raises(LLMError) as info:
                    client.complete(make_request())
                assert self.SECRET not in str(info.value)
        assert self.SECRET not in caplog.text

    def test_not_logged_on_success(self, fake_sdk, make_message, make_request, caplog):
        client = AnthropicClient(api_key=self.SECRET, client=fake_sdk(make_message()))
        with caplog.at_level(logging.DEBUG):
            client.complete(make_request())
        assert self.SECRET not in caplog.text

    def test_not_sent_as_a_request_parameter(self, fake_sdk, make_message, make_request):
        sdk = fake_sdk(make_message())
        AnthropicClient(api_key=self.SECRET, client=sdk).complete(make_request())
        assert self.SECRET not in repr(sdk.calls)


class TestKeyFromSettings:
    def test_key_only_in_settings_is_used(self, monkeypatch):
        seen: dict = {}

        class Spy:
            def __init__(self, **kwargs):
                seen.update(kwargs)

        monkeypatch.setattr(anthropic, "Anthropic", Spy)
        monkeypatch.setattr(client_mod, "load_settings", lambda: Settings(anthropic_api_key="sk-ant-from-settings"))
        AnthropicClient()
        assert seen["api_key"] == "sk-ant-from-settings"
        assert seen["max_retries"] == 0

    def test_explicit_key_beats_settings(self, monkeypatch):
        seen: dict = {}

        class Spy:
            def __init__(self, **kwargs):
                seen.update(kwargs)

        monkeypatch.setattr(anthropic, "Anthropic", Spy)
        monkeypatch.setattr(client_mod, "load_settings", lambda: Settings(anthropic_api_key="sk-ant-from-settings"))
        AnthropicClient(api_key="sk-ant-explicit")
        assert seen["api_key"] == "sk-ant-explicit"

    def test_no_key_anywhere_raises_llm_auth_error_without_key_text(self, monkeypatch, make_request):
        monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
        monkeypatch.delenv("ANTHROPIC_AUTH_TOKEN", raising=False)
        monkeypatch.setattr(client_mod, "load_settings", lambda: Settings())
        # The installed SDK builds a keyless client and fails at request time (a TypeError before any network
        # access), older/newer SDKs may fail at construction; either way the caller sees LLMAuthError.
        with pytest.raises(LLMAuthError) as info:
            AnthropicClient().complete(make_request())
        assert str(info.value) == "no Anthropic API key configured"
        assert "sk-" not in str(info.value)
        assert not isinstance(info.value, RetryableLLMError)

    def test_sdk_error_is_translated_and_message_has_no_key(self, monkeypatch):
        def boom(**kwargs):
            raise anthropic.AnthropicError("bad key sk-ant-SECRETVALUE")

        monkeypatch.setattr(anthropic, "Anthropic", boom)
        monkeypatch.setattr(client_mod, "load_settings", lambda: Settings(anthropic_api_key="sk-ant-SECRETVALUE"))
        with pytest.raises(LLMAuthError) as info:
            AnthropicClient()
        assert "SECRETVALUE" not in str(info.value)


class TestRetryableStatusCodes:
    def test_408_is_a_retryable_timeout(self, fake_sdk, status_error, make_request):
        sdk = fake_sdk(status_error(408))
        with pytest.raises(LLMTimeoutError) as info:
            AnthropicClient(client=sdk).complete(make_request())
        assert isinstance(info.value, RetryableLLMError)

    def test_409_is_a_retryable_server_error(self, fake_sdk, status_error, make_request):
        sdk = fake_sdk(status_error(409))
        with pytest.raises(LLMServerError) as info:
            AnthropicClient(client=sdk).complete(make_request())
        assert isinstance(info.value, RetryableLLMError)

    def test_408_keeps_retry_after(self, fake_sdk, status_error, make_request):
        sdk = fake_sdk(status_error(408, headers={"retry-after": "7"}))
        with pytest.raises(LLMTimeoutError) as info:
            AnthropicClient(client=sdk).complete(make_request())
        assert info.value.retry_after_s == 7.0
