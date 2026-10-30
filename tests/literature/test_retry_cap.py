"""NCBIClient gives up at once when the server asks to wait longer than policy.max_delay_s (retry_wait returns None)."""
from __future__ import annotations

import logging

import httpx
import pytest

from bioagents.llm.errors import LLMRateLimitError, LLMServerError
from bioagents.llm.retry import RetryPolicy

from .conftest import Recorder, xml_response

OK = "<ok/>"


def http(status: int, headers: dict[str, str] | None = None) -> httpx.Response:
    return httpx.Response(status, content=b"", headers=headers or {})


def test_retry_after_above_the_cap_raises_at_once_without_sleeping(make_client, fake_time):
    client, rec = make_client([http(429, {"Retry-After": "31"}), xml_response(OK)])  # default cap is 30 s
    with pytest.raises(LLMRateLimitError) as info:
        client.get("esearch.fcgi", {})
    assert info.value.retry_after_s == 31.0
    assert len(rec.requests) == 1 and fake_time.sleeps == []


def test_a_server_error_with_a_huge_retry_after_is_not_waited_for_either(make_client, fake_time):
    client, rec = make_client([http(503, {"Retry-After": "3600"}), xml_response(OK)])
    with pytest.raises(LLMServerError):
        client.get("esearch.fcgi", {})
    assert len(rec.requests) == 1 and fake_time.sleeps == []


def test_retry_after_exactly_at_the_cap_is_still_honoured(make_client, fake_time):
    client, rec = make_client([http(429, {"Retry-After": "30"}), xml_response(OK)])
    assert client.get("esearch.fcgi", {}).content == OK.encode()
    assert len(rec.requests) == 2 and fake_time.sleeps == pytest.approx([30.0])


def test_the_cap_is_the_policy_max_delay(make_client, fake_time):
    policy = RetryPolicy(max_attempts=4, base_delay_s=0.5, max_delay_s=5.0, jitter=0.0)
    client, rec = make_client([http(429, {"Retry-After": "5"}), http(429, {"Retry-After": "6"}), xml_response(OK)], retry=policy)
    with pytest.raises(LLMRateLimitError):
        client.get("esearch.fcgi", {})
    assert len(rec.requests) == 2
    assert fake_time.sleeps == pytest.approx([5.0])  # the 5 s request was honoured, the 6 s one ended the retrying


def test_a_big_retry_after_on_a_later_attempt_stops_there(make_client, fake_time):
    client, rec = make_client([http(503), http(429, {"Retry-After": "100"}), xml_response(OK)])
    with pytest.raises(LLMRateLimitError):
        client.get("esearch.fcgi", {})
    assert len(rec.requests) == 2 and fake_time.sleeps == pytest.approx([1.0])


@pytest.mark.parametrize("value", ["inf", "nan", "-5", "-0.5", "soon", ""])
def test_non_finite_or_negative_retry_after_is_ignored_and_the_normal_backoff_applies(make_client, fake_time, value):
    client, rec = make_client([http(429, {"Retry-After": value}), xml_response(OK)])
    assert client.get("esearch.fcgi", {}).content == OK.encode()
    assert len(rec.requests) == 2 and fake_time.sleeps == pytest.approx([1.0])


def test_giving_up_is_logged_without_the_query_string(make_client, caplog):
    client, _ = make_client([http(429, {"Retry-After": "99"})], api_key="KEY-SECRET-123")
    with caplog.at_level(logging.WARNING, logger="bioagents.literature.ncbi"):
        with pytest.raises(LLMRateLimitError):
            client.get("esearch.fcgi", {"term": "private query"})
    assert "not retrying" in caplog.text
    assert "KEY-SECRET-123" not in caplog.text and "private query" not in caplog.text


def test_the_error_is_the_original_one_not_a_wrapper(make_client):
    client, _ = make_client(Recorder(default=http(429, {"Retry-After": "45"})))
    with pytest.raises(LLMRateLimitError) as info:
        client.get("esearch.fcgi", {})
    assert info.value.retry_after_s == 45.0 and info.value.__cause__ is None
