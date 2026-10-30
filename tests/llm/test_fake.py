"""FakeLLMClient and its response helpers (contract section 4)."""
from __future__ import annotations

import pytest

from bioagents.llm import (
    FakeLLMClient,
    LLMBadRequestError,
    LLMTimeoutError,
    ToolCall,
    Usage,
    text_response,
    tool_call_response,
)


class TestTextResponse:
    def test_shape(self):
        r = text_response("hello")
        assert r.text == "hello"
        assert r.stop_reason == "end_turn"
        assert r.tool_calls == []
        assert r.assistant_content == [{"type": "text", "text": "hello"}]

    def test_keyword_overrides(self):
        r = text_response("x", stop_reason="refusal", usage=Usage(input_tokens=3), model="other-model")
        assert r.stop_reason == "refusal"
        assert r.usage.input_tokens == 3
        assert r.model == "other-model"

    def test_empty_text(self):
        assert text_response("").text == ""


class TestToolCallResponse:
    def test_single_call(self):
        call = ToolCall(id="t1", name="vector_search", input={"query": "tau"})
        r = tool_call_response(call)
        assert r.stop_reason == "tool_use"
        assert r.tool_calls == [call]
        assert r.text == ""
        assert r.assistant_content == [{"type": "tool_use", "id": "t1", "name": "vector_search", "input": {"query": "tau"}}]

    def test_several_calls_keep_order(self):
        calls = [ToolCall(id=f"t{i}", name="get_chunk", input={"chunk_id": i}) for i in range(3)]
        r = tool_call_response(*calls)
        assert [c.id for c in r.tool_calls] == ["t0", "t1", "t2"]
        assert [b["id"] for b in r.assistant_content] == ["t0", "t1", "t2"]

    def test_text_comes_before_tool_blocks(self):
        call = ToolCall(id="t1", name="n", input={})
        r = tool_call_response(call, text="Let me look.")
        assert r.text == "Let me look."
        assert r.assistant_content[0] == {"type": "text", "text": "Let me look."}
        assert r.assistant_content[1]["type"] == "tool_use"

    def test_no_calls_still_builds(self):
        r = tool_call_response()
        assert r.tool_calls == []
        assert r.assistant_content == []


class TestFakeLLMClient:
    def test_returns_script_in_order(self, make_request):
        a, b = text_response("a"), text_response("b")
        fake = FakeLLMClient([a, b])
        assert fake.complete(make_request()) is a
        assert fake.complete(make_request()) is b

    def test_records_every_request_in_order(self, make_request):
        fake = FakeLLMClient([text_response("a"), text_response("b")])
        r1, r2 = make_request(system="one"), make_request(system="two")
        fake.complete(r1)
        fake.complete(r2)
        assert fake.requests == [r1, r2]
        assert fake.requests[0] is r1

    def test_raises_scripted_exception_and_continues(self, make_request):
        err = LLMTimeoutError("slow")
        ok = text_response("fine")
        fake = FakeLLMClient([err, ok])
        with pytest.raises(LLMTimeoutError) as info:
            fake.complete(make_request())
        assert info.value is err
        assert fake.complete(make_request()) is ok
        assert len(fake.requests) == 2

    def test_raises_non_llm_exceptions_too(self, make_request):
        fake = FakeLLMClient([ValueError("boom")])
        with pytest.raises(ValueError, match="boom"):
            fake.complete(make_request())

    def test_exhausted_script_raises_assertion_error(self, make_request):
        fake = FakeLLMClient([text_response("only")])
        fake.complete(make_request())
        with pytest.raises(AssertionError, match="fake LLM script exhausted"):
            fake.complete(make_request())

    def test_empty_script_raises_immediately(self, make_request):
        with pytest.raises(AssertionError, match="fake LLM script exhausted"):
            FakeLLMClient([]).complete(make_request())

    def test_request_that_hits_exhausted_script_is_still_recorded(self, make_request):
        fake = FakeLLMClient([])
        req = make_request(system="the one that failed")
        with pytest.raises(AssertionError):
            fake.complete(req)
        assert fake.requests == [req]

    def test_request_that_hits_a_scripted_error_is_recorded(self, make_request):
        fake = FakeLLMClient([LLMBadRequestError("bad")])
        req = make_request()
        with pytest.raises(LLMBadRequestError):
            fake.complete(req)
        assert fake.requests == [req]

    def test_caller_list_is_not_consumed(self, make_request):
        script = [text_response("a")]
        fake = FakeLLMClient(script)
        fake.complete(make_request())
        assert len(script) == 1
