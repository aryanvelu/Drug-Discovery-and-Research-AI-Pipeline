"""NCBIClient: identification params, rate limiting, retries/backoff, error mapping, secret hygiene."""
from __future__ import annotations

import logging
import traceback

import httpx
import pytest

from bioagents.llm.errors import (
    LLMAuthError,
    LLMBadRequestError,
    LLMConnectionError,
    LLMRateLimitError,
    LLMServerError,
    LLMTimeoutError,
)
from bioagents.llm.retry import RetryPolicy
from bioagents.literature.ncbi import NCBIClient

from .conftest import EMAIL, FAKE_API_KEY, Recorder, xml_response

OK = "<ok/>"


def http(status: int, headers: dict[str, str] | None = None, body: str = "") -> httpx.Response:
    return httpx.Response(status, content=body.encode(), headers=headers or {})


# ------------------------------------------------------------------ construction

@pytest.mark.parametrize("email", ["", "   ", "no-at-sign", "a b@example.org", "a@b\n.org", None])
def test_bad_email_is_rejected(email):
    with pytest.raises(ValueError):
        NCBIClient(email)  # type: ignore[arg-type]


def test_email_is_stripped_and_sent():
    rec = Recorder([xml_response(OK)])
    with NCBIClient(f"  {EMAIL}\n", transport=httpx.MockTransport(rec), min_interval_s=0) as client:
        client.get("esearch.fcgi", {"db": "pubmed"})
    assert rec.params[0]["email"] == EMAIL


@pytest.mark.parametrize("timeout", [0, -1, -0.5])
def test_non_positive_timeout_rejected(timeout):
    with pytest.raises(ValueError):
        NCBIClient(EMAIL, timeout_s=timeout)


def test_negative_min_interval_rejected():
    with pytest.raises(ValueError):
        NCBIClient(EMAIL, min_interval_s=-0.01)


def test_default_min_interval_depends_on_api_key():
    with NCBIClient(EMAIL) as no_key, NCBIClient(EMAIL, api_key=FAKE_API_KEY) as with_key:
        assert no_key.min_interval_s == pytest.approx(0.34)   # just under 3 requests per second
        assert with_key.min_interval_s == pytest.approx(0.11)  # just under 10 requests per second


def test_empty_api_key_counts_as_no_key():
    with NCBIClient(EMAIL, api_key="") as c:
        assert c.min_interval_s == pytest.approx(0.34)


def test_explicit_min_interval_wins():
    with NCBIClient(EMAIL, api_key=FAKE_API_KEY, min_interval_s=2.5) as c:
        assert c.min_interval_s == 2.5


# ------------------------------------------------------------------ request shape

def test_request_goes_to_eutils_over_https_with_identification(make_client):
    client, rec = make_client([xml_response(OK)])
    client.get("esearch.fcgi", {"db": "pubmed", "term": "lrrk2"})
    req = rec.requests[0]
    assert req.method == "GET"
    assert req.url.scheme == "https"
    assert req.url.host == "eutils.ncbi.nlm.nih.gov"
    assert req.url.path == "/entrez/eutils/esearch.fcgi"
    assert rec.params[0] == {"db": "pubmed", "term": "lrrk2", "tool": "bioagents-literature", "email": EMAIL}
    assert "api_key" not in rec.params[0]


def test_api_key_is_sent_as_a_query_param_only_when_set(make_client):
    client, rec = make_client([xml_response(OK)], api_key=FAKE_API_KEY)
    client.get("efetch.fcgi", {"db": "pubmed"})
    assert rec.params[0]["api_key"] == FAKE_API_KEY
    assert FAKE_API_KEY not in str(dict(rec.requests[0].headers))


def test_callers_cannot_override_tool_email_or_key(make_client):
    client, rec = make_client([xml_response(OK)], api_key=FAKE_API_KEY)
    client.get("esearch.fcgi", {"tool": "evil", "email": "evil@evil.org", "api_key": "stolen", "db": "pubmed"})
    sent = rec.params[0]
    assert sent["tool"] == "bioagents-literature"
    assert sent["email"] == EMAIL
    assert sent["api_key"] == FAKE_API_KEY


def test_callers_params_dict_is_not_mutated(make_client):
    client, _ = make_client([xml_response(OK)], api_key=FAKE_API_KEY)
    params = {"db": "pubmed"}
    client.get("esearch.fcgi", params)
    assert params == {"db": "pubmed"}


def test_param_values_are_encoded_not_interpreted(make_client):
    client, rec = make_client([xml_response(OK)])
    nasty = "a b&retmax=9999#frag=1\n&db=nuccore"
    client.get("esearch.fcgi", {"term": nasty})
    assert rec.params[0]["term"] == nasty
    assert "retmax" not in rec.params[0]
    assert rec.params[0].get("db") is None


@pytest.mark.parametrize("path", [
    "", "esearch", "esearch.fcgi?x=1", "ESEARCH.fcgi", "../esearch.fcgi", "esearch.fcgi/../x.fcgi",
    "http://evil.example/x.fcgi", "//evil.example/x.fcgi", "/esearch.fcgi", "esearch.fcgi\n", "e search.fcgi",
    "esearch.php",
])
def test_invalid_script_name_is_rejected_before_any_request(make_client, path):
    client, rec = make_client([xml_response(OK)])
    with pytest.raises(ValueError):
        client.get(path, {})
    assert rec.requests == []


def test_per_call_timeout_is_set_on_the_http_client(make_client):
    client, rec = make_client([xml_response(OK)], timeout_s=7)
    client.get("esearch.fcgi", {})
    assert rec.requests[0].extensions["timeout"] == {"connect": 7, "read": 7, "write": 7, "pool": 7}


def test_default_timeout_is_30_seconds(make_client):
    client, rec = make_client([xml_response(OK)])
    client.get("esearch.fcgi", {})
    assert rec.requests[0].extensions["timeout"]["read"] == 30


def test_redirects_are_not_followed(make_client):
    client, rec = make_client([http(302, {"location": "https://evil.example/steal"})])
    client.get("esearch.fcgi", {})
    assert len(rec.requests) == 1


def test_context_manager_closes_the_client(make_client):
    with NCBIClient(EMAIL, transport=httpx.MockTransport(Recorder(default=xml_response(OK)))) as c:
        c.get("esearch.fcgi", {})
    with pytest.raises(RuntimeError):
        c.get("esearch.fcgi", {})


# ------------------------------------------------------------------ rate limiter

def test_first_request_is_not_delayed_and_later_ones_are_spaced(make_client, fake_time):
    stamps: list[float] = []
    rec = Recorder(default=xml_response(OK), on_request=lambda r: stamps.append(fake_time.now))
    client, _ = make_client(rec, min_interval_s=None)
    for _ in range(4):
        client.get("esearch.fcgi", {})
    assert fake_time.sleeps == pytest.approx([0.34, 0.34, 0.34])
    assert stamps == pytest.approx([1000.0, 1000.34, 1000.68, 1001.02])


def test_time_spent_between_requests_counts_towards_the_interval(make_client, fake_time):
    rec = Recorder(default=xml_response(OK))
    client, _ = make_client(rec, min_interval_s=None)
    client.get("esearch.fcgi", {})
    fake_time.advance(0.10)
    client.get("esearch.fcgi", {})
    assert fake_time.sleeps == pytest.approx([0.24])
    fake_time.advance(5.0)  # plenty of time passes: no sleep needed
    client.get("esearch.fcgi", {})
    assert fake_time.sleeps == pytest.approx([0.24])


def test_never_more_than_three_requests_in_any_second_without_a_key(make_client, fake_time):
    stamps: list[float] = []
    rec = Recorder(default=xml_response(OK), on_request=lambda r: stamps.append(fake_time.now))
    client, _ = make_client(rec, min_interval_s=None)
    for _ in range(15):
        client.get("esearch.fcgi", {})
    # the 4th request after any given one must be at least one full second later
    assert all(stamps[i + 3] - stamps[i] >= 1.0 for i in range(len(stamps) - 3))


def test_never_more_than_ten_requests_in_any_second_with_a_key(make_client, fake_time):
    stamps: list[float] = []
    rec = Recorder(default=xml_response(OK), on_request=lambda r: stamps.append(fake_time.now))
    client, _ = make_client(rec, min_interval_s=None, api_key=FAKE_API_KEY)
    for _ in range(30):
        client.get("esearch.fcgi", {})
    assert all(stamps[i + 10] - stamps[i] >= 1.0 for i in range(len(stamps) - 10))


def test_zero_interval_never_sleeps(make_client, fake_time):
    client, _ = make_client(Recorder(default=xml_response(OK)), min_interval_s=0.0)
    for _ in range(5):
        client.get("esearch.fcgi", {})
    assert fake_time.sleeps == []


# ------------------------------------------------------------------ retries and backoff

def test_server_errors_are_retried_with_exponential_backoff(make_client, fake_time):
    client, rec = make_client([http(503), http(502), http(500), xml_response(OK)])
    response = client.get("esearch.fcgi", {})
    assert response.content == OK.encode()
    assert len(rec.requests) == 4
    assert fake_time.sleeps == pytest.approx([1.0, 2.0, 4.0])


def test_gives_up_after_max_attempts_and_raises_the_last_error(make_client, fake_time):
    client, rec = make_client(Recorder(default=http(503)))
    with pytest.raises(LLMServerError):
        client.get("esearch.fcgi", {})
    assert len(rec.requests) == 4  # default RetryPolicy: 4 attempts in total
    assert fake_time.sleeps == pytest.approx([1.0, 2.0, 4.0])


def test_backoff_is_capped_at_max_delay(make_client, fake_time):
    policy = RetryPolicy(max_attempts=6, base_delay_s=0.5, max_delay_s=3.0, jitter=0.0)
    client, rec = make_client(Recorder(default=http(500)), retry=policy)
    with pytest.raises(LLMServerError):
        client.get("esearch.fcgi", {})
    assert len(rec.requests) == 6
    assert fake_time.sleeps == pytest.approx([0.5, 1.0, 2.0, 3.0, 3.0])


def test_jitter_stays_inside_its_band(make_client, fake_time):
    low, _ = make_client(Recorder(default=http(500)), rng=lambda: 0.0)
    with pytest.raises(LLMServerError):
        low.get("esearch.fcgi", {})
    assert fake_time.sleeps == pytest.approx([0.8, 1.6, 3.2])
    fake_time.sleeps.clear()
    high, _ = make_client(Recorder(default=http(500)), rng=lambda: 1.0)
    with pytest.raises(LLMServerError):
        high.get("esearch.fcgi", {})
    assert fake_time.sleeps == pytest.approx([1.2, 2.4, 4.8])


def test_single_attempt_policy_does_not_retry(make_client, fake_time):
    client, rec = make_client([http(503)], retry=RetryPolicy(max_attempts=1))
    with pytest.raises(LLMServerError):
        client.get("esearch.fcgi", {})
    assert len(rec.requests) == 1
    assert fake_time.sleeps == []


def test_retry_after_is_honoured_when_longer_than_the_backoff(make_client, fake_time):
    client, rec = make_client([http(429, {"Retry-After": "7"}), xml_response(OK)])
    client.get("esearch.fcgi", {})
    assert fake_time.sleeps == pytest.approx([7.0])
    assert len(rec.requests) == 2


def test_shorter_retry_after_does_not_shorten_the_backoff(make_client, fake_time):
    client, _ = make_client([http(429, {"Retry-After": "0.2"}), xml_response(OK)])
    client.get("esearch.fcgi", {})
    assert fake_time.sleeps == pytest.approx([1.0])


def test_retry_after_also_applies_to_server_errors(make_client, fake_time):
    client, _ = make_client([http(503, {"Retry-After": "9"}), xml_response(OK)])
    client.get("esearch.fcgi", {})
    assert fake_time.sleeps == pytest.approx([9.0])


@pytest.mark.parametrize("value", ["soon", "Wed, 21 Oct 2026 07:28:00 GMT", "-5", ""])
def test_unusable_retry_after_is_ignored(make_client, fake_time, value):
    client, _ = make_client([http(429, {"Retry-After": value}), xml_response(OK)])
    client.get("esearch.fcgi", {})
    assert fake_time.sleeps == pytest.approx([1.0])


def test_final_rate_limit_error_carries_retry_after(make_client):
    client, _ = make_client(Recorder(default=http(429, {"Retry-After": "3"})))
    with pytest.raises(LLMRateLimitError) as info:
        client.get("esearch.fcgi", {})
    assert info.value.retry_after_s == 3.0


def test_retry_waits_are_not_followed_by_an_extra_rate_limit_sleep(make_client, fake_time):
    """With the real default spacing the backoff already exceeds it, so only the backoff is slept."""
    client, _ = make_client([http(503), http(503), xml_response(OK)], min_interval_s=None)
    client.get("esearch.fcgi", {})
    assert fake_time.sleeps == pytest.approx([1.0, 2.0])


@pytest.mark.parametrize("exc_type", [
    httpx.ReadTimeout, httpx.ConnectTimeout, httpx.WriteTimeout, httpx.PoolTimeout,
])
def test_timeouts_are_retried_then_raised_as_llm_timeout(make_client, fake_time, exc_type):
    def boom(request: httpx.Request) -> httpx.Response:
        raise exc_type("timed out", request=request)

    client, rec = make_client(Recorder(default=boom))
    with pytest.raises(LLMTimeoutError):
        client.get("esearch.fcgi", {})
    assert len(rec.requests) == 4
    assert fake_time.sleeps == pytest.approx([1.0, 2.0, 4.0])


@pytest.mark.parametrize("exc_type", [httpx.ConnectError, httpx.ReadError, httpx.RemoteProtocolError])
def test_connection_failures_are_retried_then_raised_as_llm_connection_error(make_client, fake_time, exc_type):
    def boom(request: httpx.Request) -> httpx.Response:
        raise exc_type("connection reset", request=request)

    client, rec = make_client(Recorder(default=boom))
    with pytest.raises(LLMConnectionError):
        client.get("esearch.fcgi", {})
    assert len(rec.requests) == 4


def test_transient_timeout_then_success(make_client, fake_time):
    def boom(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("slow", request=request)

    client, rec = make_client([boom, xml_response(OK)])
    assert client.get("esearch.fcgi", {}).content == OK.encode()
    assert fake_time.sleeps == pytest.approx([1.0])


def test_rate_limit_error_body_with_status_200_is_retried(make_client, fake_time):
    limited = xml_response('{"error":"API rate limit exceeded","count":"11"}')
    client, rec = make_client([limited, limited, xml_response(OK)])
    assert client.get("esearch.fcgi", {}).content == OK.encode()
    assert len(rec.requests) == 3
    assert fake_time.sleeps == pytest.approx([1.0, 2.0])


def test_rate_limit_body_is_detected_case_insensitively(make_client):
    client, _ = make_client(Recorder(default=xml_response('{"error":"Api Rate LIMIT Exceeded"}')))
    with pytest.raises(LLMRateLimitError):
        client.get("esearch.fcgi", {})


# ------------------------------------------------------------------ non-retryable failures

@pytest.mark.parametrize("status", [401, 403])
def test_auth_failures_raise_immediately(make_client, fake_time, status):
    client, rec = make_client([http(status)])
    with pytest.raises(LLMAuthError):
        client.get("esearch.fcgi", {})
    assert len(rec.requests) == 1
    assert fake_time.sleeps == []


@pytest.mark.parametrize("status", [400, 404, 405, 414, 422])
def test_other_client_errors_are_not_retried(make_client, fake_time, status):
    client, rec = make_client([http(status)])
    with pytest.raises(LLMBadRequestError):
        client.get("esearch.fcgi", {})
    assert len(rec.requests) == 1
    assert fake_time.sleeps == []


# ------------------------------------------------------------------ never leak the key or the URL

def _failures():
    def timeout(request):
        raise httpx.ReadTimeout(f"timed out for {request.url}", request=request)

    def conn(request):
        raise httpx.ConnectError(f"cannot connect to {request.url}", request=request)

    return {
        "timeout": (timeout, LLMTimeoutError),
        "connection": (conn, LLMConnectionError),
        "500": (http(500, body="oops"), LLMServerError),
        "429": (http(429, {"Retry-After": "1"}), LLMRateLimitError),
        "401": (http(401), LLMAuthError),
        "404": (http(404), LLMBadRequestError),
        "rate-limit-body": (xml_response('{"error":"API rate limit exceeded"}'), LLMRateLimitError),
    }


@pytest.mark.parametrize("name", list(_failures()))
def test_errors_never_contain_the_api_key_or_the_url(make_client, name):
    item, expected = _failures()[name]
    client, _ = make_client(Recorder(default=item), api_key=FAKE_API_KEY)
    with pytest.raises(expected) as info:
        client.get("esearch.fcgi", {"term": "secret-query-text"})
    exc = info.value
    message = str(exc) + repr(exc)
    # the traceback text quotes source lines (including this test's own), so only check key and host there
    full = message + "".join(traceback.format_exception(exc))
    assert FAKE_API_KEY not in full
    assert "api_key=" not in full
    assert "eutils.ncbi.nlm.nih.gov" not in full
    assert "secret-query-text" not in message
    assert EMAIL not in message


def test_wrapped_transport_errors_hide_the_original_exception(make_client):
    def boom(request):
        raise httpx.ConnectError(f"cannot connect to {request.url}", request=request)

    client, _ = make_client(Recorder(default=boom), api_key=FAKE_API_KEY, retry=RetryPolicy(max_attempts=1))
    with pytest.raises(LLMConnectionError) as info:
        client.get("esearch.fcgi", {})
    assert info.value.__cause__ is None
    assert info.value.__suppress_context__ is True


def test_logs_never_contain_the_api_key(make_client, caplog):
    caplog.set_level(logging.DEBUG)
    client, rec = make_client([http(503), http(429, {"Retry-After": "1"}), xml_response(OK), http(404)],
                              api_key=FAKE_API_KEY)
    client.get("esearch.fcgi", {"term": "x"})
    with pytest.raises(LLMBadRequestError):
        client.get("esearch.fcgi", {"term": "x"})
    assert FAKE_API_KEY in str(rec.requests[0].url)  # sanity: the key really was on the wire
    assert caplog.records, "expected log records"
    for record in caplog.records:
        assert FAKE_API_KEY not in record.getMessage()
        assert FAKE_API_KEY not in str(record.args)
    assert FAKE_API_KEY not in caplog.text


def test_httpx_request_log_line_is_masked_not_dropped(make_client, caplog):
    caplog.set_level(logging.INFO, logger="httpx")
    client, _ = make_client([xml_response(OK)], api_key=FAKE_API_KEY)
    client.get("esearch.fcgi", {"db": "pubmed"})
    httpx_lines = [r.getMessage() for r in caplog.records if r.name == "httpx"]
    assert httpx_lines, "httpx should have logged the request"
    assert all("api_key=***" in line and FAKE_API_KEY not in line for line in httpx_lines)


def test_our_retry_warning_names_the_script_and_error_type_only(make_client, caplog):
    caplog.set_level(logging.WARNING, logger="bioagents.literature.ncbi")
    client, _ = make_client([http(503), xml_response(OK)], api_key=FAKE_API_KEY)
    client.get("esearch.fcgi", {"term": "private query"})
    warnings = [r.getMessage() for r in caplog.records if r.name == "bioagents.literature.ncbi"]
    assert len(warnings) == 1
    assert "esearch.fcgi" in warnings[0] and "LLMServerError" in warnings[0]
    assert "private query" not in warnings[0]
    assert "eutils.ncbi.nlm.nih.gov" not in warnings[0]
    assert FAKE_API_KEY not in warnings[0]


def test_log_filter_is_installed_once_however_many_clients_are_made():
    for _ in range(3):
        NCBIClient(EMAIL, api_key=FAKE_API_KEY).close()
    names = [type(f).__name__ for f in logging.getLogger("httpx").filters]
    assert names.count("_ApiKeyRedactor") == 1


def test_client_repr_does_not_expose_the_key():
    with NCBIClient(EMAIL, api_key=FAKE_API_KEY) as c:
        assert FAKE_API_KEY not in repr(c) and FAKE_API_KEY not in str(c)
