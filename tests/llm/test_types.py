"""Validation of the provider-neutral types (contract section 4)."""
from __future__ import annotations

import math

import pytest
from pydantic import ValidationError

from bioagents.llm import (
    LLMRequest,
    LLMResponse,
    Message,
    ToolCall,
    ToolSpec,
    Usage,
)


def _req(**kw):
    fields = {"model": "claude-haiku-5-5", "system": "s", "messages": [Message(role="user", content="hi")]}
    fields.update(kw)
    return LLMRequest(**fields)


class TestLLMRequest:
    def test_defaults(self):
        r = _req()
        assert r.max_tokens == 16000
        assert r.timeout_s == 120.0
        assert r.effort is None
        assert r.tools == []

    @pytest.mark.parametrize("value", [1, 2, 4096, 15999, 16000])
    def test_max_tokens_in_range_is_accepted(self, value):
        assert _req(max_tokens=value).max_tokens == value

    @pytest.mark.parametrize("value", [0, -1, -16000, 16001, 100_000, 10**9])
    def test_max_tokens_out_of_range_is_rejected(self, value):
        with pytest.raises(ValidationError):
            _req(max_tokens=value)

    @pytest.mark.parametrize("value", ["lots", None, 1.5])
    def test_max_tokens_wrong_type_is_rejected(self, value):
        with pytest.raises(ValidationError):
            _req(max_tokens=value)

    @pytest.mark.parametrize("value", [0.001, 1, 30.5, 120, 3600])
    def test_positive_timeout_is_accepted(self, value):
        assert _req(timeout_s=value).timeout_s == value

    @pytest.mark.parametrize("value", [0, 0.0, -0.001, -1, -120.0, math.nan])
    def test_non_positive_timeout_is_rejected(self, value):
        with pytest.raises(ValidationError):
            _req(timeout_s=value)

    @pytest.mark.parametrize("effort", ["low", "medium", "high", "xhigh", "max", None])
    def test_valid_effort_values(self, effort):
        assert _req(effort=effort).effort == effort

    @pytest.mark.parametrize("effort", ["ultra", "HIGH", "", 3])
    def test_invalid_effort_is_rejected(self, effort):
        with pytest.raises(ValidationError):
            _req(effort=effort)

    def test_model_and_system_are_required(self):
        with pytest.raises(ValidationError):
            LLMRequest(system="s", messages=[])  # type: ignore[call-arg]
        with pytest.raises(ValidationError):
            LLMRequest(model="m", messages=[])  # type: ignore[call-arg]

    def test_tools_default_list_is_not_shared_between_instances(self):
        a, b = _req(), _req()
        a.tools.append(ToolSpec(name="t", description="d", input_schema={"type": "object"}))
        assert b.tools == []

    def test_huge_system_prompt_is_accepted(self):
        big = "x" * 2_000_000
        assert len(_req(system=big).system) == 2_000_000


class TestMessage:
    def test_string_content(self):
        assert Message(role="user", content="hi").content == "hi"

    def test_block_list_content_is_kept_as_given(self):
        blocks = [{"type": "thinking", "thinking": "hm", "signature": "sig"}, {"type": "text", "text": "a"}]
        assert Message(role="assistant", content=blocks).content == blocks

    @pytest.mark.parametrize("role", ["system", "tool", "", "User"])
    def test_invalid_role_is_rejected(self, role):
        with pytest.raises(ValidationError):
            Message(role=role, content="x")


class TestToolSpec:
    def test_strict_defaults_to_true(self):
        assert ToolSpec(name="t", description="d", input_schema={}).strict is True

    def test_missing_fields_are_rejected(self):
        with pytest.raises(ValidationError):
            ToolSpec(name="t", description="d")  # type: ignore[call-arg]


class TestUsageAndResponse:
    def test_usage_defaults_to_zero(self):
        assert Usage().model_dump() == {
            "input_tokens": 0,
            "output_tokens": 0,
            "cache_read_tokens": 0,
            "cache_write_tokens": 0,
        }

    @pytest.mark.parametrize("reason", ["end_turn", "tool_use", "max_tokens", "refusal", "pause_turn", "other"])
    def test_valid_stop_reasons(self, reason):
        assert LLMResponse(text="", stop_reason=reason, model="m").stop_reason == reason

    @pytest.mark.parametrize("reason", ["stop_sequence", "model_context_window_exceeded", "", None])
    def test_invalid_stop_reason_is_rejected(self, reason):
        with pytest.raises(ValidationError):
            LLMResponse(text="", stop_reason=reason, model="m")

    def test_response_defaults(self):
        r = LLMResponse(text="t", stop_reason="end_turn", model="m")
        assert r.tool_calls == []
        assert r.assistant_content == []
        assert r.stop_details is None
        assert r.usage == Usage()

    def test_tool_call_requires_dict_input(self):
        with pytest.raises(ValidationError):
            ToolCall(id="1", name="t", input="not a dict")  # type: ignore[arg-type]
