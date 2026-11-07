"""The genomics HTTP client: host allow-list, retries and backoff, rate limiting, and a cache with no secrets.

Contract 13.1 ("every response is cached on disk, keyed by URL hash; the cache never holds secrets") and the
retry rules of 9.3 (exponential backoff on timeouts/429/5xx, never on 400/401/403/422, and a finite
Retry-After above `policy.max_delay_s` is re-raised at once instead of waited for). Rule 8: no key or
contact address is ever written to disk or logged.
"""
from __future__ import annotations

import logging
import time

import httpx
import pytest

from bioagents.genomics.cache import (
    ALLOWED_HOSTS,
    DEFAULT_MIN_INTERVAL_S,
    MAX_BODY_BYTES,
    MIN_INTERVAL_WITH_NCBI_KEY_S,
    TOOL_NAME,
    HttpCache,
    _stringify,
    cache_key,
    protect_credentials_in_logs,
    sha256_hex,
)
from bioagents.llm.errors import (
    LLMAuthError,
    LLMBadRequestError,
    LLMConnectionError,
    LLMRateLimitError,
    LLMServerError,
    LLMTimeoutError,
)
from bioagents.llm.retry import RetryPolicy
from tests.genomics.conftest import FAKE_NCBI_KEY, CONTACT_EMAIL
from tests.genomics.helpers import Router, json_response, text_response

HGNC_URL = "https://rest.genenames.org/fetch/symbol/APOE"
GTEX_URL = "https://gtexportal.org/api/v2/reference/gene"
ESEARCH_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi"


# ------------------------------------------------------------------------------------- URL guard


@pytest.mark.parametrize(
    "url",
    [
        "http://rest.genenames.org/fetch/symbol/APOE",  # plain http
        "ftp://ftp.ncbi.nlm.nih.gov/geo/",
        "//rest.genenames.org/fetch",
    ],
)
def test_only_https_urls_are_fetched(make_http, url):
    http, router = make_http({"rest.genenames.org": json_response({})})
    with pytest.raises(ValueError, match="only https URLs are allowed"):
        http.get_bytes(url)
    assert router.requests == []


@pytest.mark.parametrize(
    "url",
    [
        "https://evil.example.com/fetch",
        "https://rest.genenames.org.evil.example.com/fetch",
        "https://gtexportal.org.attacker.net/api/v2",
        "https://127.0.0.1/fetch",
        "https:/rest.genenames.org/fetch",  # no authority at all: host ""
    ],
)
def test_an_unknown_host_is_refused(make_http, url):
    http, router = make_http({"rest.genenames.org": json_response({})})
    with pytest.raises(ValueError, match="host not allowed"):
        http.get_bytes(url)
    assert router.requests == []


def test_the_allow_list_is_exactly_the_documented_sources():
    assert ALLOWED_HOSTS == frozenset(
        {
            "rest.genenames.org",
            "mygene.info",
            "eutils.ncbi.nlm.nih.gov",
            "www.ncbi.nlm.nih.gov",
            "ftp.ncbi.nlm.nih.gov",
            "gtexportal.org",
            "api.gdc.cancer.gov",
        }
    )


def test_a_caller_can_narrow_the_allow_list(make_http):
    http, _ = make_http({"rest.genenames.org": json_response({})}, allowed_hosts=frozenset({"mygene.info"}))
    with pytest.raises(ValueError, match="host not allowed"):
        http.get_bytes(HGNC_URL)


# --------------------------------------------------------------------------------- the cache key


def test_the_cache_key_excludes_anything_credential_shaped():
    plain = cache_key(ESEARCH_URL, {"db": "gds", "term": "APOE"})
    with_credentials = cache_key(
        ESEARCH_URL,
        {
            "db": "gds",
            "term": "APOE",
            "api_key": FAKE_NCBI_KEY,
            "email": CONTACT_EMAIL,
            "tool": TOOL_NAME,
            "token": "t",
            "access_token": "t",
            "secret": "s",
            "password": "p",
            "key": "k",
            "apikey": "k",
        },
    )
    assert plain == with_credentials


def test_the_cache_key_ignores_parameter_order_but_not_values():
    first = cache_key(GTEX_URL, {"geneId": "ENSG1", "gencodeVersion": "v39"})
    assert first == cache_key(GTEX_URL, {"gencodeVersion": "v39", "geneId": "ENSG1"})
    assert first != cache_key(GTEX_URL, {"geneId": "ENSG2", "gencodeVersion": "v39"})
    assert first != cache_key(GTEX_URL, {"geneId": "ENSG1"})


def test_the_cache_key_drops_none_parameters_and_is_a_sha256():
    key = cache_key(GTEX_URL, {"geneId": "ENSG1", "itemsPerPage": None})
    assert key == cache_key(GTEX_URL, {"geneId": "ENSG1"})
    assert len(key) == 64 and all(char in "0123456789abcdef" for char in key)


# ------------------------------------------------------------------- repeated query parameters
# GTEx validates `tissueSiteDetailId` one value at a time and answers HTTP 422 to the comma-joined
# form (verified live 2026-11-06), so a sequence value must reach the wire as the parameter repeated.


def test_a_sequence_parameter_is_sent_repeated_not_comma_joined(make_http):
    http, router = make_http({"gtexportal.org": json_response({"data": []})})
    http.get_json(GTEX_URL, {"tissueSiteDetailId": ["Brain_Cortex", "Liver"], "datasetId": "gtex_v10"})
    sent = router.requests[0].url
    assert sent.params.get_list("tissueSiteDetailId") == ["Brain_Cortex", "Liver"]
    assert "%2C" not in sent.query.decode()  # a comma in a value is always percent-encoded
    assert sent.params["datasetId"] == "gtex_v10"


def test_an_empty_sequence_parameter_is_not_sent_at_all(make_http):
    http, router = make_http({"gtexportal.org": json_response({"data": []})})
    http.get_json(GTEX_URL, {"tissueSiteDetailId": [], "datasetId": "gtex_v10"})
    assert router.requests[0].url.query.decode() == "datasetId=gtex_v10"
    assert cache_key(GTEX_URL, {"tissueSiteDetailId": [], "datasetId": "gtex_v10"}) == cache_key(
        GTEX_URL, {"datasetId": "gtex_v10"}
    )


def test_the_cache_key_of_a_sequence_parameter_is_the_request_that_was_sent():
    both = cache_key(GTEX_URL, {"t": ["Brain_Cortex", "Liver"]})
    # A list and a tuple of the same values are the same request, so one key.
    assert both == cache_key(GTEX_URL, {"t": ("Brain_Cortex", "Liver")})
    # Repeated once is exactly the same request as the plain scalar: one key, no duplicate entry.
    assert cache_key(GTEX_URL, {"t": ["Liver"]}) == cache_key(GTEX_URL, {"t": "Liver"})
    # Overlapping and subset filters are different requests: they must never share a cached body.
    assert both != cache_key(GTEX_URL, {"t": ["Brain_Cortex"]})
    assert both != cache_key(GTEX_URL, {"t": ["Liver"]})
    assert both != cache_key(GTEX_URL, {"t": ["Brain_Cortex", "Liver", "Lung"]})
    assert both != cache_key(GTEX_URL, {"t": []})
    # The comma-joined string is a different (and rejected) request, so it cannot share the key either.
    assert both != cache_key(GTEX_URL, {"t": "Brain_Cortex,Liver"})
    # A different value order is a different query string, so a different key: a cache miss at worst,
    # never two unlike requests on one entry. Callers whose parameter is a set normalise the order.
    assert both != cache_key(GTEX_URL, {"t": ["Liver", "Brain_Cortex"]})
    assert all(len(key) == 64 for key in (both, cache_key(GTEX_URL, {"t": ["Liver", "Brain_Cortex"]})))


def test_a_sequence_parameter_still_keeps_credentials_out_of_the_cache_key():
    assert cache_key(ESEARCH_URL, {"id": ["1", "2"]}) == cache_key(
        ESEARCH_URL, {"id": ["1", "2"], "api_key": FAKE_NCBI_KEY, "email": CONTACT_EMAIL}
    )


def test_a_cached_body_is_reused_for_the_same_sequence_parameter(make_http, cache_dir):
    http, router = make_http({"gtexportal.org": json_response({"data": [1]})}, cache_dir=cache_dir)
    params = {"t": ("Brain_Cortex", "Liver"), "datasetId": "gtex_v10"}
    assert http.get_json(GTEX_URL, params) == http.get_json(GTEX_URL, dict(params))
    assert len(router.requests) == 1


def test_no_api_key_or_contact_address_is_written_beside_a_cached_body(make_http, cache_dir):
    http, router = make_http(
        {"eutils.ncbi.nlm.nih.gov": json_response({"esearchresult": {"idlist": ["1"]}})},
        cache_dir=cache_dir,
        ncbi_api_key=FAKE_NCBI_KEY,
        contact_email=CONTACT_EMAIL,
    )
    http.get_json(ESEARCH_URL, {"db": "gds", "term": "APOE"})

    sent = router.params[0]
    assert sent["api_key"] == FAKE_NCBI_KEY and sent["email"] == CONTACT_EMAIL  # really sent on the wire
    files = sorted(cache_dir.iterdir())
    assert [path.name for path in files] == [f"{cache_key(ESEARCH_URL, {'db': 'gds', 'term': 'APOE'})}.body"]
    for path in files:
        blob = path.read_bytes()
        assert FAKE_NCBI_KEY.encode() not in blob
        assert CONTACT_EMAIL.encode() not in blob
        assert b"api_key" not in blob and b"email" not in blob
        assert FAKE_NCBI_KEY not in path.name and CONTACT_EMAIL not in path.name


def test_a_cached_body_is_served_without_a_second_request(make_http, cache_dir):
    http, router = make_http({"rest.genenames.org": json_response({"response": {"docs": []}})}, cache_dir=cache_dir)
    first = http.get_bytes(HGNC_URL, {"x": "1"})
    second = http.get_bytes(HGNC_URL, {"x": "1"})
    assert first == second
    assert len(router.requests) == 1


def test_use_cache_false_always_goes_to_the_network(make_http, cache_dir):
    http, router = make_http({"rest.genenames.org": json_response({"a": 1})}, cache_dir=cache_dir)
    http.get_json(HGNC_URL, use_cache=False)
    http.get_json(HGNC_URL, use_cache=False)
    assert len(router.requests) == 2
    assert list(cache_dir.iterdir()) == []


def test_the_cache_honours_its_ttl(tmp_path):
    # The TTL is measured against the file's mtime, so the injected clock starts at the real write time.
    clock = {"now": time.time()}
    cache = HttpCache(tmp_path / "bodies", ttl_s=10.0, now=lambda: clock["now"])
    key = sha256_hex(b"x")
    cache.write(key, b"body")
    assert cache.read(key) == b"body"
    clock["now"] += 11.0
    assert cache.read(key) is None


def test_the_cache_rejects_a_key_that_is_not_a_digest(tmp_path):
    cache = HttpCache(tmp_path)
    with pytest.raises(ValueError, match="sha256 hex digest"):
        cache.path_for("../../etc/passwd")


def test_a_missing_or_unwritable_cache_is_not_an_error(tmp_path):
    cache = HttpCache(tmp_path / "missing")
    assert cache.read(sha256_hex(b"x")) is None
    cache.write(sha256_hex(b"x"), b"body")  # creates the directory
    assert cache.read(sha256_hex(b"x")) == b"body"


def test_the_cache_ttl_must_be_positive(tmp_path):
    with pytest.raises(ValueError, match="ttl_s"):
        HttpCache(tmp_path, ttl_s=0)


# ------------------------------------------------------------------- retries and backoff (9.3)


def test_server_errors_are_retried_with_exponential_backoff(make_http, fake_time):
    router = Router(
        {
            "gtexportal.org": [
                httpx.Response(500),
                httpx.Response(502),
                httpx.Response(503),
                json_response({"data": []}),
            ]
        }
    )
    http, _ = make_http(router)
    assert http.get_json(GTEX_URL) == {"data": []}
    assert fake_time.sleeps == [1.0, 2.0, 4.0]  # base 1s, doubling, jitter factor exactly 1 (rng 0.5)
    assert len(router.requests) == 4


def test_retries_stop_after_max_attempts_and_re_raise(make_http, fake_time):
    router = Router({"gtexportal.org": httpx.Response(500)})
    http, _ = make_http(router)
    with pytest.raises(LLMServerError, match="server error"):
        http.get_json(GTEX_URL)
    assert len(router.requests) == 4  # RetryPolicy.max_attempts
    assert fake_time.sleeps == [1.0, 2.0, 4.0]


def test_the_backoff_delay_is_capped_by_max_delay(make_http, fake_time):
    router = Router({"gtexportal.org": httpx.Response(500)})
    http, _ = make_http(router, retry=RetryPolicy(max_attempts=6, base_delay_s=4.0, max_delay_s=10.0))
    with pytest.raises(LLMServerError):
        http.get_json(GTEX_URL)
    assert fake_time.sleeps == [4.0, 8.0, 10.0, 10.0, 10.0]


def test_a_rate_limit_waits_at_least_the_retry_after(make_http, fake_time):
    router = Router(
        {"gtexportal.org": [httpx.Response(429, headers={"Retry-After": "5"}), json_response({"data": []})]}
    )
    http, _ = make_http(router)
    http.get_json(GTEX_URL)
    assert fake_time.sleeps == [5.0]


def test_a_retry_after_above_the_policy_maximum_is_re_raised_without_waiting(make_http, fake_time):
    """9.3: a finite Retry-After longer than max_delay_s means give up now, not sleep for a minute."""
    router = Router({"gtexportal.org": httpx.Response(429, headers={"Retry-After": "60"})})
    http, _ = make_http(router, retry=RetryPolicy(max_attempts=4, max_delay_s=30.0))
    with pytest.raises(LLMRateLimitError, match="rate limit"):
        http.get_json(GTEX_URL)
    assert fake_time.sleeps == []
    assert len(router.requests) == 1


@pytest.mark.parametrize("header", ["not-a-number", "Wed, 21 Oct 2026 07:28:00 GMT", "-5", ""])
def test_an_unusable_retry_after_falls_back_to_the_normal_backoff(make_http, fake_time, header):
    router = Router(
        {"gtexportal.org": [httpx.Response(429, headers={"Retry-After": header}), json_response({"data": []})]}
    )
    http, _ = make_http(router)
    http.get_json(GTEX_URL)
    assert fake_time.sleeps == [1.0]


@pytest.mark.parametrize(
    "status, error",
    [(400, LLMBadRequestError), (401, LLMAuthError), (403, LLMAuthError), (422, LLMBadRequestError),
     (404, LLMBadRequestError)],
)
def test_client_errors_are_never_retried(make_http, fake_time, status, error):
    router = Router({"gtexportal.org": httpx.Response(status)})
    http, _ = make_http(router)
    with pytest.raises(error):
        http.get_json(GTEX_URL)
    assert len(router.requests) == 1
    assert fake_time.sleeps == []


def test_a_timeout_is_retried_then_reported_as_a_timeout(make_http, fake_time):
    router = Router({"gtexportal.org": httpx.ReadTimeout("too slow")})
    http, _ = make_http(router, retry=RetryPolicy(max_attempts=2))
    with pytest.raises(LLMTimeoutError, match="timed out"):
        http.get_json(GTEX_URL)
    assert len(router.requests) == 2
    assert fake_time.sleeps == [1.0]


def test_a_connection_failure_is_retried_then_reported(make_http, fake_time):
    router = Router({"gtexportal.org": httpx.ConnectError("no route")})
    http, _ = make_http(router, retry=RetryPolicy(max_attempts=2))
    with pytest.raises(LLMConnectionError, match="connection failed"):
        http.get_json(GTEX_URL)
    assert fake_time.sleeps == [1.0]


def test_an_ncbi_rate_limit_error_body_at_http_200_is_treated_as_a_rate_limit(make_http):
    router = Router(
        {"eutils.ncbi.nlm.nih.gov": text_response('{"error":"API rate limit exceeded for 1.2.3.4"}')}
    )
    http, _ = make_http(router, retry=RetryPolicy(max_attempts=1))
    with pytest.raises(LLMRateLimitError, match="error body"):
        http.get_json(ESEARCH_URL)


def test_an_oversized_body_is_refused(make_http):
    router = Router({"gtexportal.org": httpx.Response(200, content=b"x" * (MAX_BODY_BYTES + 1))})
    http, _ = make_http(router)
    with pytest.raises(LLMBadRequestError, match="more than this client accepts"):
        http.get_bytes(GTEX_URL)


def test_a_body_that_is_not_json_is_a_value_error_naming_the_host(make_http):
    router = Router({"gtexportal.org": text_response("<html>down for maintenance</html>")})
    http, _ = make_http(router)
    with pytest.raises(ValueError, match="gtexportal.org returned a body that is not valid JSON"):
        http.get_json(GTEX_URL)


def test_undecodable_bytes_are_replaced_not_raised(make_http):
    router = Router({"gtexportal.org": httpx.Response(200, content=b"caf\xff")})
    http, _ = make_http(router)
    assert http.get_text(GTEX_URL) == "caf�"


def test_the_client_rejects_a_non_positive_timeout_or_negative_interval(make_http):
    with pytest.raises(ValueError, match="timeout_s"):
        make_http(None, timeout_s=0)
    with pytest.raises(ValueError, match="min_interval_s"):
        make_http(None, min_interval_s=-1)


# ------------------------------------------------------------------------ identification and spacing


def test_ncbi_requests_carry_tool_and_email_and_a_caller_cannot_override_them(make_http):
    http, router = make_http(
        {"eutils.ncbi.nlm.nih.gov": json_response({})},
        contact_email=CONTACT_EMAIL,
        ncbi_api_key=FAKE_NCBI_KEY,
    )
    http.get_json(ESEARCH_URL, {"db": "gds", "tool": "evil", "email": "attacker@example.com"})
    sent = router.params[0]
    assert sent["tool"] == TOOL_NAME
    assert sent["email"] == CONTACT_EMAIL
    assert sent["api_key"] == FAKE_NCBI_KEY


def test_non_ncbi_hosts_get_no_key_and_no_contact_address(make_http):
    http, router = make_http(
        {"gtexportal.org": json_response({})}, contact_email=CONTACT_EMAIL, ncbi_api_key=FAKE_NCBI_KEY
    )
    http.get_json(GTEX_URL, {"geneId": "ENSG1"})
    assert router.params[0] == {"geneId": "ENSG1"}


def test_requests_to_one_host_are_spaced_by_the_minimum_interval(make_http, fake_time):
    http, _ = make_http({"gtexportal.org": json_response({})}, min_interval_s=0.5)
    http.get_json(GTEX_URL, {"a": "1"})
    assert fake_time.sleeps == []
    http.get_json(GTEX_URL, {"a": "2"})
    assert fake_time.sleeps == [pytest.approx(0.5)]


def test_spacing_is_per_host(make_http, fake_time):
    http, _ = make_http(
        {"gtexportal.org": json_response({}), "rest.genenames.org": json_response({})}, min_interval_s=0.5
    )
    http.get_json(GTEX_URL)
    http.get_json(HGNC_URL)
    assert fake_time.sleeps == []


def test_ncbi_spacing_respects_the_unauthenticated_limit(make_http, fake_time):
    http, _ = make_http({"eutils.ncbi.nlm.nih.gov": json_response({})})
    assert http.ncbi_min_interval_s == DEFAULT_MIN_INTERVAL_S
    http.get_json(ESEARCH_URL, {"a": "1"})
    http.get_json(ESEARCH_URL, {"a": "2"})
    assert fake_time.sleeps == [pytest.approx(DEFAULT_MIN_INTERVAL_S)]
    assert DEFAULT_MIN_INTERVAL_S > 1 / 3  # NCBI allows 3 requests/s without a key


def test_an_ncbi_key_allows_the_higher_documented_rate(make_http, fake_time):
    http, _ = make_http({"eutils.ncbi.nlm.nih.gov": json_response({})}, ncbi_api_key=FAKE_NCBI_KEY)
    assert http.ncbi_min_interval_s == MIN_INTERVAL_WITH_NCBI_KEY_S
    http.get_json(ESEARCH_URL, {"a": "1"})
    http.get_json(ESEARCH_URL, {"a": "2"})
    assert fake_time.sleeps == [pytest.approx(MIN_INTERVAL_WITH_NCBI_KEY_S)]
    assert MIN_INTERVAL_WITH_NCBI_KEY_S > 1 / 10  # 10 requests/s with a key


# ---------------------------------------------------------------------------------- exists() (HEAD)


def test_exists_is_true_for_a_published_counts_file(make_http):
    http, router = make_http({"www.ncbi.nlm.nih.gov": httpx.Response(200)})
    assert http.exists("https://www.ncbi.nlm.nih.gov/geo/download/", {"acc": "GSE1"}) is True
    assert router.methods == ["HEAD"]


@pytest.mark.parametrize("status", [403, 404])
def test_exists_is_false_without_pretending_it_failed(make_http, status):
    http, _ = make_http({"www.ncbi.nlm.nih.gov": httpx.Response(status)})
    assert http.exists("https://www.ncbi.nlm.nih.gov/geo/download/") is False


def test_exists_retries_a_rate_limit_and_then_raises(make_http, fake_time):
    router = Router({"www.ncbi.nlm.nih.gov": httpx.Response(429)})
    http, _ = make_http(router, retry=RetryPolicy(max_attempts=2))
    with pytest.raises(LLMRateLimitError):
        http.exists("https://www.ncbi.nlm.nih.gov/geo/download/")
    assert len(router.requests) == 2


def test_exists_does_not_write_to_the_cache(make_http, cache_dir):
    http, _ = make_http({"www.ncbi.nlm.nih.gov": httpx.Response(200)}, cache_dir=cache_dir)
    http.exists("https://www.ncbi.nlm.nih.gov/geo/download/")
    assert list(cache_dir.iterdir()) == []


# ------------------------------------------------------------------------------------- log redaction


def test_an_api_key_in_a_logged_url_is_masked(caplog):
    protect_credentials_in_logs()
    with caplog.at_level(logging.INFO, logger="httpx"):
        logging.getLogger("httpx").info(
            "HTTP Request: GET https://eutils.ncbi.nlm.nih.gov/esearch.fcgi?db=gds&api_key=%s", FAKE_NCBI_KEY
        )
    [record] = caplog.records
    assert FAKE_NCBI_KEY not in record.getMessage()
    assert "api_key=***" in record.getMessage()


def test_a_bearer_style_token_in_a_logged_url_is_masked(caplog):
    protect_credentials_in_logs()
    with caplog.at_level(logging.INFO, logger="httpcore"):
        logging.getLogger("httpcore").info("connect https://api.gdc.cancer.gov/files?token=abc123def")
    assert "token=***" in caplog.records[0].getMessage()
    assert "abc123def" not in caplog.records[0].getMessage()


def test_protecting_the_logs_twice_adds_one_filter_only():
    protect_credentials_in_logs()
    before = len(logging.getLogger("httpx").filters)
    protect_credentials_in_logs()
    assert len(logging.getLogger("httpx").filters) == before


@pytest.mark.parametrize(
    "value",
    [
        pytest.param({"Brain_Cortex", "Liver"}, id="set"),
        pytest.param(frozenset({"Brain_Cortex"}), id="frozenset"),
        pytest.param(iter(["Brain_Cortex"]), id="iterator"),
        pytest.param((t for t in ["Brain_Cortex"]), id="generator"),
    ],
)
def test_an_unordered_or_one_shot_collection_is_refused_not_stringified(value):
    """A set or an iterator must raise, because the silent version of this is the bug we just fixed.

    `str({"A", "B"})` puts `"{'A', 'B'}"` on the wire -- a malformed query -- and set repr order
    varies with hash randomisation, so the same logical query gets a different cache key on every
    run and the cache never hits. Both failures are invisible: a 422 that reads as "no data", and a
    cache that looks cold forever. The docstring now advertises collection values, so the next
    caller will reach for the nearest collection they have.
    """
    with pytest.raises(TypeError, match="pass a list or tuple"):
        _stringify({"tissueSiteDetailId": value})


def test_a_list_or_tuple_is_still_accepted():
    """The accepted twin: the refusal above must not swallow the form the fix exists to support."""
    assert _stringify({"t": ["A", "B"]}) == {"t": ("A", "B")}
    assert _stringify({"t": ("A",)}) == {"t": ("A",)}
    assert _stringify({"t": "A,B"}) == {"t": "A,B"}  # a plain string is never split
