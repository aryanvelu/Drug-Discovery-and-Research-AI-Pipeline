"""ProfilingTransport: it times HTTP without copying credentials and without touching the response.

Every request here goes through `httpx.MockTransport`, so nothing leaves the process; the autouse
socket guard in conftest makes a real connection fail loudly if that ever stops being true.

The credential test asserts on the whole serialised profile rather than on `HTTPRecord.host`,
because that is what catches a leak arriving by an unexpected route.
"""
from __future__ import annotations

from collections.abc import Callable

import httpx
import pytest

from bioagents.bench import Profiler, ProfilingTransport, RunProfile, profiling_transport

from tests.bench.conftest import SECRET_HOST, SECRET_SUBSTRINGS, SECRET_URL, StepClock


class RecordingTransport(httpx.BaseTransport):
    """An inner transport that hands back one prepared response and notes that it was closed."""

    def __init__(self, response: httpx.Response) -> None:
        self.response = response
        self.requests: list[httpx.Request] = []
        self.closed = False

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        return self.response

    def close(self) -> None:
        self.closed = True


class FailingTransport(httpx.BaseTransport):
    """An inner transport that always raises, to exercise the no-response path."""

    def __init__(self, error: BaseException) -> None:
        self.error = error

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        raise self.error


# -- the happy path --------------------------------------------------------------------------------


def test_a_successful_request_is_recorded_with_its_host_method_and_status(
    make_profiler: Callable[..., Profiler],
) -> None:
    profiler = make_profiler()
    transport = profiling_transport(
        profiler,
        httpx.MockTransport(lambda request: httpx.Response(200, json={"ok": True})),
        clock=StepClock(0.0, 0.25),
    )
    with httpx.Client(transport=transport) as client:
        client.post("https://reactome.org/AnalysisService/identifiers/", json=["APOE"])

    (record,) = profiler.snapshot().http
    assert record.host == "reactome.org"
    assert record.method == "POST"
    assert record.status == 200
    assert record.cache_hit is False
    assert record.duration_ms == pytest.approx(250.0)


@pytest.mark.parametrize("status", [200, 204, 304, 404, 429, 500, 503])
def test_whatever_status_came_back_is_recorded_as_it_is(
    make_profiler: Callable[..., Profiler], status: int
) -> None:
    profiler = make_profiler()
    transport = profiling_transport(
        profiler,
        httpx.MockTransport(lambda request: httpx.Response(status)),
        clock=StepClock(0.0, 0.1),
    )
    transport.handle_request(httpx.Request("GET", "https://rest.ensembl.org/lookup/id/ENSG00000130203"))
    assert profiler.snapshot().http[0].status == status


def test_the_transports_response_object_is_returned_unchanged(
    make_profiler: Callable[..., Profiler],
) -> None:
    prepared = httpx.Response(200, json={"ok": True})
    inner = RecordingTransport(prepared)
    transport = profiling_transport(make_profiler(), inner, clock=StepClock(0.0, 0.1))
    returned = transport.handle_request(httpx.Request("GET", "https://rest.ensembl.org/x"))
    assert returned is prepared


def test_the_request_reaches_the_wrapped_transport_unmodified(
    make_profiler: Callable[..., Profiler],
) -> None:
    inner = RecordingTransport(httpx.Response(200))
    transport = profiling_transport(make_profiler(), inner, clock=StepClock(0.0, 0.1))
    request = httpx.Request("GET", "https://rest.ensembl.org/x", headers={"Accept": "application/json"})
    transport.handle_request(request)
    assert inner.requests == [request]
    assert inner.requests[0] is request
    assert inner.requests[0].headers["Accept"] == "application/json"


def test_profiling_transport_uses_the_transport_it_is_given(
    make_profiler: Callable[..., Profiler],
) -> None:
    inner = RecordingTransport(httpx.Response(200))
    transport = profiling_transport(make_profiler(), inner)
    assert isinstance(transport, ProfilingTransport)
    transport.handle_request(httpx.Request("GET", "https://rest.ensembl.org/x"))
    assert len(inner.requests) == 1


def test_close_closes_the_wrapped_transport(make_profiler: Callable[..., Profiler]) -> None:
    inner = RecordingTransport(httpx.Response(200))
    profiling_transport(make_profiler(), inner).close()
    assert inner.closed is True


def test_requests_to_several_hosts_are_counted_per_host(
    make_profiler: Callable[..., Profiler],
) -> None:
    profiler = make_profiler()
    transport = profiling_transport(
        profiler,
        httpx.MockTransport(lambda request: httpx.Response(200)),
        clock=StepClock(0.0, 0.5),
    )
    for url in (
        "https://rest.ensembl.org/a",
        "https://rest.ensembl.org/b",
        "https://reactome.org/c",
    ):
        transport.handle_request(httpx.Request("GET", url))

    by_host = profiler.snapshot().http_by_host
    assert by_host["rest.ensembl.org"][0] == 2
    assert by_host["reactome.org"][0] == 1
    assert by_host["rest.ensembl.org"][1] == pytest.approx(1_000.0)


# -- caches ------------------------------------------------------------------------------------


def test_a_response_a_cache_answered_is_recorded_as_a_hit(
    make_profiler: Callable[..., Profiler],
) -> None:
    profiler = make_profiler()
    transport = profiling_transport(
        profiler,
        httpx.MockTransport(
            lambda request: httpx.Response(200, json={}, extensions={"from_cache": True})
        ),
        clock=StepClock(0.0, 0.001),
    )
    transport.handle_request(httpx.Request("GET", "https://rest.ensembl.org/x"))
    snapshot = profiler.snapshot()
    assert snapshot.http[0].cache_hit is True
    assert snapshot.http_cache_hit_ratio == 1.0


def test_a_response_from_a_real_transport_counts_as_a_cache_miss(
    make_profiler: Callable[..., Profiler],
) -> None:
    profiler = make_profiler()
    transport = profiling_transport(
        profiler,
        httpx.MockTransport(lambda request: httpx.Response(200)),
        clock=StepClock(0.0, 0.5),
    )
    transport.handle_request(httpx.Request("GET", "https://rest.ensembl.org/x"))
    assert profiler.snapshot().http_cache_hit_ratio == 0.0


# -- failures ------------------------------------------------------------------------------------


def test_a_transport_failure_is_recorded_with_no_status_and_re_raised_unchanged(
    make_profiler: Callable[..., Profiler],
) -> None:
    profiler = make_profiler()
    boom = httpx.ConnectTimeout("timed out after 30s")
    transport = profiling_transport(profiler, FailingTransport(boom), clock=StepClock(0.0, 30.0))

    with pytest.raises(httpx.ConnectTimeout) as caught:
        transport.handle_request(httpx.Request("GET", SECRET_URL))

    assert caught.value is boom
    (record,) = profiler.snapshot().http
    assert record.status is None
    assert record.cache_hit is False
    assert record.host == SECRET_HOST
    # 30 seconds of waiting is still 30 seconds the run spent.
    assert record.duration_ms == pytest.approx(30_000.0)


def test_an_interrupt_during_a_request_is_recorded_and_re_raised(
    make_profiler: Callable[..., Profiler],
) -> None:
    profiler = make_profiler()
    transport = profiling_transport(
        profiler, FailingTransport(KeyboardInterrupt("stopped")), clock=StepClock(0.0, 1.0)
    )
    with pytest.raises(KeyboardInterrupt):
        transport.handle_request(httpx.Request("GET", "https://rest.ensembl.org/x"))
    assert profiler.snapshot().http[0].status is None


def test_a_clock_that_goes_backwards_records_zero_not_a_negative_duration(
    make_profiler: Callable[..., Profiler],
) -> None:
    profiler = make_profiler()
    transport = profiling_transport(
        profiler,
        httpx.MockTransport(lambda request: httpx.Response(200)),
        clock=StepClock(100.0, -10.0),
    )
    transport.handle_request(httpx.Request("GET", "https://rest.ensembl.org/x"))
    assert profiler.snapshot().http[0].duration_ms == 0.0


# -- credentials -----------------------------------------------------------------------------------


def test_no_credential_from_a_url_reaches_the_serialised_profile(secret_url_profile: RunProfile) -> None:
    text = secret_url_profile.to_json()
    # The request really was recorded, so the assertions below cannot pass by recording nothing.
    assert SECRET_HOST in text
    assert '"status": 200' in text
    for secret in SECRET_SUBSTRINGS:
        assert secret not in text, f"{secret!r} leaked into the serialised profile"


def test_the_path_and_query_of_a_url_are_not_stored_either(secret_url_profile: RunProfile) -> None:
    (record,) = secret_url_profile.http
    assert record.host == SECRET_HOST
    assert set(record.model_dump()) == {"host", "method", "status", "duration_ms", "cache_hit"}
    assert "?" not in record.host
    assert "/" not in record.host


def test_request_headers_and_body_are_not_stored(make_profiler: Callable[..., Profiler]) -> None:
    profiler = make_profiler()
    transport = profiling_transport(
        profiler,
        httpx.MockTransport(lambda request: httpx.Response(200, json={"token": "RESPONSE-SECRET"})),
        clock=StepClock(0.0, 0.5),
    )
    with httpx.Client(transport=transport) as client:
        client.post(
            "https://reactome.org/AnalysisService/identifiers/",
            headers={"Authorization": "Bearer HEADER-SECRET", "X-Api-Key": "KEY-SECRET"},
            json={"password": "BODY-SECRET"},
        )

    text = profiler.snapshot().to_json()
    assert "reactome.org" in text
    for secret in ("HEADER-SECRET", "KEY-SECRET", "BODY-SECRET", "RESPONSE-SECRET", "Authorization", "Bearer"):
        assert secret not in text, f"{secret!r} leaked into the serialised profile"


def test_userinfo_embedded_in_a_url_does_not_reach_the_profile(
    make_profiler: Callable[..., Profiler],
) -> None:
    # httpx keeps basic-auth userinfo on the URL object; only `url.host` may ever be recorded.
    profiler = make_profiler()
    transport = profiling_transport(
        profiler,
        httpx.MockTransport(lambda request: httpx.Response(200)),
        clock=StepClock(0.0, 0.5),
    )
    transport.handle_request(
        httpx.Request("GET", "https://someone:PASSWORD123@eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi")
    )
    text = profiler.snapshot().to_json()
    assert SECRET_HOST in text
    for secret in ("PASSWORD123", "someone", "efetch.fcgi"):
        assert secret not in text, f"{secret!r} leaked into the serialised profile"
