"""Submitting a run without waiting for it: `POST /v1/agents/{agent}/run?wait=false`.

The point of the parameter is that a run outliving one HTTP request stops being a failure mode and
becomes the normal case. These tests check the three things that makes true: the request comes back
with a run id, the run carries on holding its slot behind it, and a submission that cannot offer an
id says so instead of handing back an empty 202.

The accepted twin runs throughout: every assertion about `wait=false` is paired with the default
path answering exactly as it always has.
"""
from __future__ import annotations

import threading

from fastapi.testclient import TestClient

from bioagents.api.app import NO_RUN_ID_DETAIL, NO_RUN_THREAD_DETAIL, NOT_RECORDED_DETAIL
from bioagents.api.runner import RunNotRecorded, RunOutcome
from bioagents.api.ratelimit import RateLimits
from bioagents.api.schemas import UsageSummary
from tests.api.helpers import (
    AUTH,
    CALLER,
    OTHER_AUTH,
    RUN_AGENT,
    RUN_ID,
    RUN_PATH,
    FakeRunner,
    RecordingLimiter,
    build_app,
    payload_for,
)

#: Short enough that the "no run id" test does not stall the suite, long enough that a thread pool
#: handing the run a worker is never the thing that times out.
FAST_SUBMIT = {"BIOAGENTS_SUBMIT_WAIT_S": "1.5"}


class SilentRunner(FakeRunner):
    """A runner that never reports a run id: the one case a submission cannot be answered with 202."""

    def run(self, agent, payload, *, caller, user_id=None, on_run_id=None):  # type: ignore[no-untyped-def]
        self.calls.append((agent, caller))
        self.users.append(user_id)
        self.started.set()
        return RunOutcome(agent=agent, status="ok", result={"ran": agent}, usage=UsageSummary(),
                          run_id=None)


def test_submitting_without_waiting_answers_with_the_run_id_and_where_to_follow_it() -> None:
    runner = FakeRunner()
    with TestClient(build_app(runner=runner, environ=FAST_SUBMIT)) as client:
        response = client.post(RUN_PATH, json=payload_for(), params={"wait": "false"}, headers=AUTH)

    assert response.status_code == 202
    body = response.json()
    assert body["status"] == "accepted"
    assert body["run_id"] == RUN_ID
    assert body["result"]["run_path"] == f"/v1/runs/{RUN_ID}"
    assert body["result"]["events_path"] == f"/v1/runs/{RUN_ID}/events"
    assert body["result"]["agent"] == RUN_AGENT
    # The run really was started, not merely acknowledged.
    assert runner.calls == [(RUN_AGENT, CALLER)]


def test_ACCEPTED_TWIN_the_default_still_waits_and_returns_the_agents_own_answer() -> None:
    runner = FakeRunner()
    with TestClient(build_app(runner=runner, environ=FAST_SUBMIT)) as client:
        response = client.post(RUN_PATH, json=payload_for(), headers=AUTH)

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["result"] == {"ran": RUN_AGENT}
    assert body["run_id"] == RUN_ID


def test_ACCEPTED_TWIN_wait_true_spelled_out_behaves_as_the_default_does() -> None:
    with TestClient(build_app(environ=FAST_SUBMIT)) as client:
        response = client.post(RUN_PATH, json=payload_for(), params={"wait": "true"}, headers=AUTH)

    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_the_submitted_run_keeps_its_slot_until_it_really_ends() -> None:
    """The 202 is not the end of the run, so it must not be the end of the run's concurrency slot."""
    gate = threading.Event()
    runner = FakeRunner(gate=gate)
    limiter = RecordingLimiter(RateLimits(requests_per_minute=60, max_concurrent_runs=1))
    app = build_app(runner=runner, limiter=limiter, environ=FAST_SUBMIT)
    try:
        with TestClient(app) as client:
            accepted = client.post(RUN_PATH, json=payload_for(), params={"wait": "false"},
                                   headers=AUTH)
            assert accepted.status_code == 202
            assert limiter.running(CALLER) == 1, "the submitted run must still hold its slot"

            # A second submission is refused while the first is in flight: one concurrent run.
            refused = client.post(RUN_PATH, json=payload_for(), params={"wait": "false"},
                                  headers=AUTH)
            assert refused.status_code == 429

            gate.set()
            assert limiter.released.wait(timeout=10), "the slot was never given back"
            assert limiter.running(CALLER) == 0
    finally:
        gate.set()
        FakeRunner.release_every_held_run()


def test_a_submission_that_reports_no_run_id_is_refused_rather_than_accepted_emptily() -> None:
    runner = SilentRunner()
    with TestClient(build_app(runner=runner, environ=FAST_SUBMIT)) as client:
        response = client.post(RUN_PATH, json=payload_for(), params={"wait": "false"}, headers=AUTH)

    assert response.status_code == 503
    assert response.json()["detail"] == NO_RUN_ID_DETAIL
    # The sentence has to admit the run may be going, because nothing can stop a Python thread.
    assert "may still be running" in NO_RUN_ID_DETAIL


class UnrecordableRunner(FakeRunner):
    """Agent 19 with no run row: it raises before it can report an id, so there is nothing to poll."""

    def run(self, agent, payload, *, caller, user_id=None, on_run_id=None):  # type: ignore[no-untyped-def]
        self.calls.append((agent, caller))
        self.users.append(user_id)
        self.started.set()
        raise RunNotRecorded("the run could not be recorded")


def test_a_run_that_cannot_be_recorded_is_reported_as_that_and_not_as_a_missing_id() -> None:
    with TestClient(build_app(runner=UnrecordableRunner(), environ=FAST_SUBMIT)) as client:
        response = client.post(RUN_PATH, json=payload_for(), params={"wait": "false"}, headers=AUTH)

    assert response.status_code == 503
    assert response.json()["detail"] == NOT_RECORDED_DETAIL


def test_an_agent_this_deployment_cannot_run_is_refused_before_a_slot_is_taken() -> None:
    reason = "agent 10 needs the AutoDock Vina binary (VINA_BINARY) and this deployment has none"
    runner = FakeRunner(unavailable={RUN_AGENT: reason})
    limiter = RecordingLimiter(RateLimits(requests_per_minute=1, max_concurrent_runs=1))
    with TestClient(build_app(runner=runner, limiter=limiter, environ=FAST_SUBMIT)) as client:
        response = client.post(RUN_PATH, json=payload_for(), params={"wait": "false"}, headers=AUTH)
        assert response.status_code == 503
        assert response.json()["detail"] == reason
        assert runner.calls == [], "an unavailable agent must not be submitted at all"
        assert limiter.running(CALLER) == 0

        # Metered before the refusal, so asking repeatedly is not free: one request per minute, spent.
        again = client.post(RUN_PATH, json=payload_for(), params={"wait": "false"}, headers=AUTH)
        assert again.status_code == 429


def test_submitting_needs_a_credential_like_every_other_run() -> None:
    with TestClient(build_app(environ=FAST_SUBMIT)) as client:
        response = client.post(RUN_PATH, json=payload_for(), params={"wait": "false"})
    assert response.status_code == 401


def test_the_body_is_still_validated_when_nobody_is_waiting_for_the_answer() -> None:
    runner = FakeRunner()
    with TestClient(build_app(runner=runner, environ=FAST_SUBMIT)) as client:
        response = client.post(RUN_PATH, json={"query": ""}, params={"wait": "false"}, headers=AUTH)
    assert response.status_code == 422
    assert runner.calls == []


def test_a_run_is_refused_outright_when_no_thread_is_free_rather_than_queued_unanswerably() -> None:
    """A queued run has no row and no id yet, so the request that started it cannot report one.

    `ThreadPoolExecutor`'s queue is unbounded, so without a thread claimed up front the submission
    waits, gives up with a 503, and the run then starts anyway: an agent billing a model for an
    answer whose caller was told it did not exist. Claiming the thread first makes the refusal
    honest and immediate, and leaves nothing running behind it.
    """
    gate = threading.Event()
    runner = FakeRunner(gate=gate)
    app = build_app(runner=runner, environ=FAST_SUBMIT, max_run_threads=1,
                    limits=RateLimits(requests_per_minute=60, max_concurrent_runs=4))
    try:
        with TestClient(app) as client:
            first = client.post(RUN_PATH, json=payload_for(), params={"wait": "false"}, headers=AUTH)
            assert first.status_code == 202
            assert runner.started.wait(timeout=5)

            # A different key, so the per-caller slot cap is not what answers: the machine itself has
            # no thread left.
            second = client.post(RUN_PATH, json=payload_for(), params={"wait": "false"},
                                 headers=OTHER_AUTH)
            assert second.status_code == 503
            assert second.json()["detail"] == NO_RUN_THREAD_DETAIL
            assert len(runner.calls) == 1, "the refused run must not have been started"
    finally:
        gate.set()


def test_ACCEPTED_TWIN_the_thread_comes_back_and_the_next_run_is_accepted() -> None:
    gate = threading.Event()
    runner = FakeRunner(gate=gate)
    limiter = RecordingLimiter(RateLimits(requests_per_minute=60, max_concurrent_runs=4))
    app = build_app(runner=runner, limiter=limiter, environ=FAST_SUBMIT, max_run_threads=1)
    with TestClient(app) as client:
        assert client.post(RUN_PATH, json=payload_for(), params={"wait": "false"},
                           headers=AUTH).status_code == 202
        assert runner.started.wait(timeout=5)
        gate.set()
        assert limiter.released.wait(timeout=5), "the first run never finished"

        second = client.post(RUN_PATH, json=payload_for(), params={"wait": "false"},
                             headers=OTHER_AUTH)
    assert second.status_code == 202, "a freed thread must be usable again"


def test_wait_is_published_as_a_query_parameter_on_every_run_route() -> None:
    """A UI builds its calls from the schema, so the parameter has to be in it, on all of them."""
    from bioagents.api.schemas import REQUEST_MODELS

    with TestClient(build_app(environ=FAST_SUBMIT)) as client:
        schema = client.get("/openapi.json", headers=AUTH).json()

    for agent in REQUEST_MODELS:
        operation = schema["paths"][f"/v1/agents/{agent}/run"]["post"]
        names = [parameter["name"] for parameter in operation.get("parameters", ())]
        assert "wait" in names, f"{agent} publishes no wait parameter"
