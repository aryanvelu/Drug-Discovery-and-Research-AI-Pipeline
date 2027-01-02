"""The FastAPI app: a typed, versioned HTTP API over the agent fleet.

Endpoints
---------
* `GET  /health`                   -- liveness only. No auth, no database, nothing configuration-shaped.
* `GET  /v1/agents`                -- every agent, each with its JSON input schema, so a UI can build its
                                      own forms from the API rather than from a copied list, and with
                                      `available` / `unavailable_reason`: whether this deployment is
                                      configured for it, answered by the runner that would refuse the run.
* `POST /v1/agents/{agent}/run`    -- run one agent. One route per agent, so each has its own validated
                                      body and its own OpenAPI entry; the names are the CLI's subcommands.
                                      `?wait=false` answers 202 with the run id as soon as the run row
                                      exists and leaves the run going (see "Submitting without waiting").
* `GET  /v1/runs/{run_id}`         -- a run **this caller owns**, read back from `runs` and `run_steps`:
                                      the signed-in person's own run, or, for a machine key with nobody
                                      signed in, a run that key started. Anyone else's run answers exactly
                                      as an id that was never issued does, so the status cannot be used to
                                      tell real ids apart.
* `GET  /v1/runs/{run_id}/events`  -- the same run's progress as server-sent events, scoped the same way:
                                      one event per recorded step, then `done` when the run row finishes
                                      (see `events.py`).

Everything but `/health` needs `Authorization: Bearer <credential>` -- a machine API key, or a Clerk
session token from a signed-in person (see `auth.py`) -- and **every authenticated endpoint spends a
request token** from the caller's bucket, which is the person's when there is one, so an
authenticated caller cannot hammer the cheap endpoints for free. Runs additionally hold one of the
caller's concurrency slots (see `ratelimit.py`). `/health` is the one unmetered endpoint, deliberately:
it is the deployment's liveness probe and has to answer while a bucket is empty.

Why the run endpoints are plain `def`
-------------------------------------
The agents are synchronous and must stay so (contract section 1). FastAPI runs a non-async endpoint in its
threadpool, so a run that takes minutes never blocks the event loop. Inside that endpoint the run is
submitted to a **second**, bounded pool, which buys one thing a bare `def` cannot: a per-request timeout.
The agent cannot be cancelled -- nothing in Python can safely kill a thread mid-run -- so a request that
times out returns 504 with the run id and the run keeps going to its end, finishes its `runs` row, and
stays readable at `/v1/runs/{run_id}`. Its concurrency slot is held until it really finishes, otherwise a
caller could start unlimited paid runs by abandoning each one.

Submitting without waiting
--------------------------
`?wait=false` changes only who waits. The run is submitted to the same pool and holds the same slot, but
the request returns 202 as soon as the run row exists, carrying `run_id` and the two paths that follow
it: `/v1/runs/{id}` for the answer and `/v1/runs/{id}/events` for the progress. Nothing then depends on
one HTTP connection outliving a four-minute run, which is what a gateway in front of this service will
not do. The answer is read back from the run row: `AgentRunner` writes the agent's own payload under
`output.result` when the run ends, so `GET /v1/runs/{id}` serves the same report the waiting caller would
have been handed.

The one thing this request does wait for is the run **id**, which is one INSERT away and arrives in
roughly a second. Without it there is nothing to poll, so a submission that never sees one answers 503
rather than 202 with nothing in it. For the id to arrive at all the run has to have *started*, so a run
is only submitted when a thread is already free: `_start_run` claims one of the pool's permits first and
refuses with 503 when there is none. A queued run would have no row, no id, and nobody able to find it.

Why the progress stream is `async` and the rest of the module is not
--------------------------------------------------------------------
A stream spends its life waiting, and as a synchronous generator it waited on a *thread*: Starlette
drives a sync body through its threadpool, so every open stream held one of anyio's forty process-wide
tokens for its whole 240 s life -- and `/health`, also a plain `def`, queued behind them until the
platform's health check gave up and replaced the machine, taking every paid run on it. So the generator
in `events.py` is asynchronous and the handler below stays a plain `def`: the refusals it makes (the
limiter round trip among them) belong on a worker thread, and the waiting does not.

Deployment notes
----------------
`BIOAGENTS_API_ENV=production` makes a missing `BIOAGENTS_API_KEYS` fatal at start-up, and puts the rate
limiter's counters in Postgres (`ratelimit.PostgresRateLimiter`) so that the per-key limits hold across
every worker and every machine rather than per process. CORS allows only
the origins named in `BIOAGENTS_CORS_ORIGINS` and never `*`, because these requests carry an
`Authorization` header. The request body is capped and so is the run time. Errors come back as
`ProblemDetail`; every `detail` on this API is a sentence written here, never an exception's message or
an upstream body, and never a DSN, a key, a path or a traceback.

What lands in the log when a request crashes
--------------------------------------------
The exception type, the route and a short reference id, at ERROR. The traceback is logged only when this
module's logger is at DEBUG, and then redacted (`steplog.redact_default`). `UnhandledErrorMiddleware` is
what makes that true: Starlette's own 500 handling always re-raises after calling its handler, so without
it the raw traceback reached uvicorn's error logger -- a driver error carries the DSN and so the Postgres
password, an HTTP error carries the URL it called with its query string. The one path that still reaches
Starlette's handler is a failure in a middleware layer *outside* that boundary (CORS, the body cap); its
reference id appears in the response as well as the log, so the two can be matched up.
"""
from __future__ import annotations

import logging
import os
import threading
import time
import traceback
import uuid
from collections.abc import Callable, Iterator, Mapping
from concurrent.futures import Future, ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeoutError
from contextlib import asynccontextmanager, contextmanager
from pathlib import Path
from typing import Any, Final

from fastapi import FastAPI, HTTPException, Query, Request, Response, status
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from bioagents.api.auth import (
    PRODUCTION_MODE,
    USER_TOKEN_HEADER,
    ApiKeyStore,
    Caller,
    Principal,
    api_mode,
    require_keys_or_fail,
)
from bioagents.api.clerk import ClerkVerifier
from bioagents.api.events import (
    DEFAULT_MAX_STREAMS,
    DEFAULT_MAX_STREAMS_PER_CALLER,
    DEFAULT_SSE_MAX_S,
    DEFAULT_SSE_POLL_S,
    ENV_SSE_MAX_S,
    ENV_SSE_MAX_STREAMS,
    ENV_SSE_MAX_STREAMS_PER_CALLER,
    ENV_SSE_POLL_S,
    GATE_TTL_SLACK_S,
    RUN_SCOPE_BY_KEY,
    RUN_SCOPE_BY_USER,
    SCOPE_TO_USER_SQL,
    SSE_MEDIA_TYPE,
    TOO_MANY_STREAMS_DETAIL,
    StreamGate,
    TooManyStreams,
    checked_user_id,
    resume_after,
    run_event_stream,
)
from bioagents.api.ratelimit import (
    DEFAULT_SLOT_TTL_S,
    ENV_RUN_SLOT_TTL_S,
    Limiter,
    PostgresRateLimiter,
    RateLimiter,
    RateLimitExceeded,
    RateLimits,
)
from bioagents.api.runner import AgentRunner, AgentUnavailable, RunNotRecorded, Runner, RunOutcome
from bioagents.api.schemas import (
    AGENT_DESCRIPTIONS,
    API_VERSION,
    REQUEST_MODELS,
    AgentInfo,
    ProblemDetail,
    RunEnvelope,
    RunInfo,
    RunStepInfo,
    StrictModel,
)
from bioagents.config import Settings, load_settings
from bioagents.llm.types import LLMClient
from bioagents.http.pool import HttpClientPool

_log = logging.getLogger(__name__)

ENV_CORS_ORIGINS: Final = "BIOAGENTS_CORS_ORIGINS"      # comma-separated, exact origins, never "*"
ENV_RUN_TIMEOUT_S: Final = "BIOAGENTS_RUN_TIMEOUT_S"
ENV_MAX_BODY_BYTES: Final = "BIOAGENTS_MAX_BODY_BYTES"
ENV_SUBMIT_WAIT_S: Final = "BIOAGENTS_SUBMIT_WAIT_S"

# 10 minutes: long enough for a report or a small screen, short enough that a stuck client gives up. The
# run itself is not stopped by this (see the module docstring).
DEFAULT_RUN_TIMEOUT_S: Final = 600.0
# 256 KiB. The largest legitimate body is a docking request: 200 SMILES of up to 500 characters each.
DEFAULT_MAX_BODY_BYTES: Final = 256 * 1024
# How long `?wait=false` waits for the run id before it gives up on being able to offer one. Generous
# because a submission may queue behind runs already holding every thread, and still far below any
# gateway's patience: this request does no agent work.
DEFAULT_SUBMIT_WAIT_S: Final = 30.0
# How many agent runs this process will hold threads for. Bigger than the per-key concurrency cap on
# purpose: a timed-out run keeps its thread until it finishes, and several keys may run at once.
RUN_THREAD_MULTIPLIER: Final = 4
# ...but never more than this. A `?wait=true` request blocks in anyio's threadpool for the whole run,
# and that pool holds forty tokens for the entire process -- `/health` among them. Letting the run pool
# grow to forty would let forty ten-minute requests queue the health check behind them until the
# platform replaces the machine, taking every paid run on it. `BIOAGENTS_MAX_CONCURRENT_RUNS` therefore
# cannot raise the thread count past this on its own; `max_run_threads` can, for a caller that knows.
MAX_DERIVED_RUN_THREADS: Final = 16
MAX_STEPS_RETURNED: Final = 200   # `/v1/runs` summarises; the full step log lives in `run_steps`

MAX_DETAIL_CHARS: Final = 500   # a `detail` is one sentence; anything longer is a mistake, so it is cut

_ALLOWED_CORS_METHODS: Final = ("GET", "POST", "OPTIONS")
_ALLOWED_CORS_HEADERS: Final = ("authorization", "content-type", USER_TOKEN_HEADER.lower())

# The sentences a caller is given when the runner refuses. Written here, from the runner's exception
# *type*, so no part of an exception's message -- which could one day carry an upstream error page or a
# connection string -- is ever echoed into a response body.
UNAVAILABLE_DETAIL: Final = "this deployment is not configured to run that agent"
NOT_RECORDED_DETAIL: Final = "the run could not be recorded, so it was not started"
NO_RUN_ID_DETAIL: Final = (
    "the run was started but reported no run id in time, so it cannot be followed; it may still be running"
)
NO_RUN_THREAD_DETAIL: Final = "this server is running as many agents as it has threads for; try again shortly"


class ApiConfigError(RuntimeError):
    """The app cannot be built safely from this configuration."""


@contextmanager
def _runner_http(runner: Runner, pool: HttpClientPool) -> Iterator[None]:
    """Let an `AgentRunner` serve every run from `pool`'s shared HTTP clients for this block.

    A runner a test passed in does its own wiring and is left alone: the `Runner` protocol is only `run`
    and `unavailable_reason`, and a fake has no HTTP clients to share.
    """
    if not isinstance(runner, AgentRunner):
        yield
        return
    with runner.use_http_pool(pool):
        yield


# ----------------------------------------------------------------------------- problems, never leaks


def _one_line(detail: str, limit: int = MAX_DETAIL_CHARS) -> str:
    """One line of at most `limit` characters: the shape a `detail` is allowed to have.

    Every detail on this API is written in this module, so this changes none of them. It is here as a
    backstop: a future sentence built from something foreign -- an upstream body, a driver message --
    cannot turn the error body into a page of someone else's bytes.
    """
    collapsed = " ".join(detail.split())
    return collapsed if len(collapsed) <= limit else f"{collapsed[:limit]}..."


def _problem(status_code: int, kind: str, title: str, detail: str,
             errors: list[dict[str, Any]] | None = None,
             headers: Mapping[str, str] | None = None) -> JSONResponse:
    """One error response, in the one shape every error on this API uses."""
    body = ProblemDetail(type=kind, title=title, status=status_code, detail=_one_line(detail),
                         errors=errors)
    return JSONResponse(body.model_dump(mode="json"), status_code=status_code,
                        headers=dict(headers) if headers else None)


def _safe_validation_errors(exc: RequestValidationError) -> list[dict[str, Any]]:
    """Field-level problems with the submitted values stripped out.

    pydantic puts the rejected input in every error. Echoing it back would reflect whatever the caller
    sent -- possibly something they should not have sent -- so only the location, the message and the
    error type survive.
    """
    safe: list[dict[str, Any]] = []
    for error in exc.errors():
        safe.append({
            "location": [str(part) for part in error.get("loc", ())],
            "message": str(error.get("msg", "invalid value")),
            "type": str(error.get("type", "value_error")),
        })
    return safe


def _log_unhandled(exc: BaseException, method: str, path: str) -> str:
    """Log a crash as its type, its route and a fresh reference id; return that id for the response.

    The traceback is logged **only** when this module's logger is at DEBUG, and then through
    `redact_default`, which masks connection-string passwords, bearer tokens and `sk-` keys. Redaction is
    good but not total (a `?api_key=` in a repr'd URL survives it), which is why a traceback is opt-in
    rather than the default: an operator who needs one turns DEBUG on for `bioagents.api.app`.
    """
    reference = uuid.uuid4().hex[:12]
    _log.error("unhandled %s serving %s %s (reference %s)", type(exc).__name__, method, path, reference)
    if _log.isEnabledFor(logging.DEBUG):
        from bioagents.steplog import redact_default

        formatted = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))
        _log.debug("reference %s traceback: %s", reference, redact_default(formatted))
    return reference


def _internal_detail(exc: BaseException, reference: str) -> str:
    """What a caller is told about a crash: the exception's type and the reference id in its log line."""
    return f"the request failed inside the server ({type(exc).__name__}); reference {reference}"


def _install_error_handlers(app: FastAPI) -> None:
    """Make every error -- auth, validation, rate limit, crash -- come back as a ProblemDetail."""

    async def http_error(request: Request, exc: Exception) -> Response:
        # Registered on Starlette's HTTPException, the base class: `fastapi.HTTPException` inherits from it,
        # and so does the router's own 404 for an unknown path, which must come back as a ProblemDetail too.
        assert isinstance(exc, StarletteHTTPException)
        detail = exc.detail if isinstance(exc.detail, str) else "the request could not be served"
        return _problem(exc.status_code, _KIND_BY_STATUS.get(exc.status_code, "error"),
                        _TITLE_BY_STATUS.get(exc.status_code, "Request failed"), detail,
                        headers=exc.headers)

    async def validation_error(request: Request, exc: Exception) -> Response:
        assert isinstance(exc, RequestValidationError)
        return _problem(status.HTTP_422_UNPROCESSABLE_CONTENT, "invalid_request", "Invalid request",
                        "the request does not match this endpoint's schema",
                        errors=_safe_validation_errors(exc))

    async def rate_limited(request: Request, exc: Exception) -> Response:
        assert isinstance(exc, RateLimitExceeded)
        return _problem(status.HTTP_429_TOO_MANY_REQUESTS, "rate_limited", "Rate limit exceeded",
                        exc.detail, headers={"Retry-After": str(exc.retry_after_s)})

    async def unhandled(request: Request, exc: Exception) -> Response:
        # Reached only by a failure in a middleware layer outside `UnhandledErrorMiddleware` (CORS, the
        # body cap): everything from the routes is answered and logged there. Starlette calls this and
        # then re-raises on purpose, so for this path uvicorn does log the raw traceback as well -- the
        # reference id below is in the response too, so the log line and the answer can be matched up.
        reference = _log_unhandled(exc, request.method, request.url.path)
        return _problem(status.HTTP_500_INTERNAL_SERVER_ERROR, "internal_error", "Internal error",
                        _internal_detail(exc, reference))

    app.add_exception_handler(StarletteHTTPException, http_error)
    app.add_exception_handler(RequestValidationError, validation_error)
    app.add_exception_handler(RateLimitExceeded, rate_limited)
    app.add_exception_handler(Exception, unhandled)


_KIND_BY_STATUS: Final[dict[int, str]] = {
    400: "invalid_request", 401: "unauthenticated", 403: "forbidden", 404: "not_found",
    413: "body_too_large", 422: "invalid_request", 429: "rate_limited",
    500: "internal_error", 503: "unavailable", 504: "run_timeout",
}
_TITLE_BY_STATUS: Final[dict[int, str]] = {
    400: "Invalid request", 401: "Authentication required", 403: "Forbidden", 404: "Not found",
    413: "Request body too large", 422: "Invalid request", 429: "Rate limit exceeded",
    500: "Internal error", 503: "Service unavailable", 504: "The run is taking too long",
}


# --------------------------------------------------------------------------- request body size limit


class _BodyTooLarge(Exception):
    """Raised inside the ASGI receive channel when a request body passes the configured cap."""


class BodySizeLimitMiddleware:
    """Refuse a request body over `max_bytes`, by its declared length and by what actually arrives.

    `Content-Length` is checked first so an oversized body is refused before it is read. A chunked request
    declares no length, so the received chunks are counted as well and the request is cut off once they
    pass the cap. Written as plain ASGI rather than `BaseHTTPMiddleware` because this has to sit in the
    receive channel, which `BaseHTTPMiddleware` does not expose.
    """

    def __init__(self, app: Any, max_bytes: int = DEFAULT_MAX_BODY_BYTES) -> None:
        self.app = app
        self.max_bytes = int(max_bytes)

    async def __call__(self, scope: Any, receive: Any, send: Any) -> None:
        """Pass the request through, counting its body; answer 413 when it is too large."""
        if scope.get("type") != "http":
            await self.app(scope, receive, send)
            return
        declared = _declared_length(scope)
        if declared is not None and declared > self.max_bytes:
            await self._too_large(scope, receive, send)
            return

        counted = 0
        responded = False

        async def counting_receive() -> Any:
            nonlocal counted
            message = await receive()
            if message.get("type") == "http.request":
                counted += len(message.get("body", b"") or b"")
                if counted > self.max_bytes:
                    raise _BodyTooLarge
            return message

        async def watching_send(message: Any) -> None:
            nonlocal responded
            if message.get("type") == "http.response.start":
                responded = True
            await send(message)

        try:
            await self.app(scope, counting_receive, watching_send)
        except _BodyTooLarge:
            if responded:  # too late to answer 413; the client has the start of a response already
                _log.warning("a request body passed the %d byte cap after the response had started",
                             self.max_bytes)
                return
            await self._too_large(scope, receive, send)

    async def _too_large(self, scope: Any, receive: Any, send: Any) -> None:
        _log.warning("refused a request body over the %d byte cap", self.max_bytes)
        response = _problem(status.HTTP_413_CONTENT_TOO_LARGE, "body_too_large", "Request body too large",
                            f"the request body must be at most {self.max_bytes} bytes")
        await response(scope, receive, send)


def _declared_length(scope: Any) -> int | None:
    for name, value in scope.get("headers", ()):
        if name == b"content-length":
            try:
                return int(value)
            except ValueError:
                return None
    return None


class UnhandledErrorMiddleware:
    """End an unhandled exception here, so no raw traceback leaves this process.

    Starlette's 500 handling calls its handler and then **re-raises by design**, so that the server
    underneath can log the error -- and what uvicorn logs is `exc_info`: the full, unredacted traceback,
    in the deployment's log, forwarded to whatever collects it. A traceback carries a DSN (so the
    Postgres password), a URL with its query string, and our own file paths. This layer sits inside the
    stack, answers the 500 itself and does not re-raise, which is what makes the module docstring's claim
    about the log true.

    Plain ASGI rather than `BaseHTTPMiddleware`, which wraps the call in a task group and would change
    how an exception propagates. Added first in `create_app`, so it is the innermost middleware: its 500
    still passes back out through the CORS layer and gets its CORS headers.
    """

    def __init__(self, app: Any) -> None:
        self.app = app

    async def __call__(self, scope: Any, receive: Any, send: Any) -> None:
        """Pass the request through; answer 500 for anything that comes back out as an exception."""
        if scope.get("type") != "http":
            await self.app(scope, receive, send)
            return

        started = False

        async def watching_send(message: Any) -> None:
            nonlocal started
            if message.get("type") == "http.response.start":
                started = True
            await send(message)

        try:
            await self.app(scope, receive, watching_send)
        except _BodyTooLarge:
            raise  # not a crash: it belongs to BodySizeLimitMiddleware, which answers 413 for it
        except Exception as exc:  # noqa: BLE001 - the whole point is that nothing escapes to the server
            reference = _log_unhandled(exc, scope.get("method", "?"), scope.get("path", "?"))
            if started:
                # The client already holds the start of a response; there is nothing left to answer with.
                # Logged above, and deliberately not re-raised: a traceback must not reach the server log.
                return
            response = _problem(status.HTTP_500_INTERNAL_SERVER_ERROR, "internal_error", "Internal error",
                                _internal_detail(exc, reference))
            await response(scope, receive, send)


# ------------------------------------------------------------------------------- mapping status to HTTP


def _http_status_for(agent_status: str) -> int:
    """Turn the agent's own status into an HTTP code, using the CLI's classification as the source of truth.

    `ok`, `not_found` and `uninformative` are successes: an honest "nothing relevant was found" is the
    agent doing its job (project rule 5), not an error. A guard refusal, an unsupported request, a loop
    that ran out of steps and a report stopped by its budget all completed without delivering, and
    repeating the identical request will not change that, so they are 422. Only `error` is a 500.
    """
    from bioagents.cli import _STATUS_FAILED, _STATUS_NOTHING, _STATUS_OK

    if agent_status in _STATUS_OK or agent_status in _STATUS_NOTHING:
        return status.HTTP_200_OK
    if agent_status == "error":
        return status.HTTP_500_INTERNAL_SERVER_ERROR
    if agent_status in _STATUS_FAILED:
        return status.HTTP_422_UNPROCESSABLE_CONTENT
    _log.warning("unrecognised agent status %r; reporting it as a failure", agent_status)
    return status.HTTP_500_INTERNAL_SERVER_ERROR


def _envelope_response(outcome: RunOutcome) -> JSONResponse:
    """The run's envelope at the HTTP status its own agent status maps to."""
    envelope = RunEnvelope(status=outcome.status, result=outcome.result, usage=outcome.usage,
                           run_id=outcome.run_id)
    return JSONResponse(envelope.model_dump(mode="json"), status_code=_http_status_for(outcome.status))


# ------------------------------------------------------------------------------------ reading a run


# Who a run belongs to is recorded on the row itself: the person in `runs.user_id` (migration 0012) and
# the API key in `config.api_caller` (`AgentRunner._create_run_row` and `_tag_run_caller`). Matching on
# it in the WHERE clause -- rather than reading the row and comparing afterwards -- means someone else's
# run is literally no row at all here, so there is no path on which an unscoped `RunInfo` could be built
# by mistake.
_RUN_COLUMNS: Final = (
    "SELECT id::text AS id, agent, model, status, started_at, finished_at, output FROM runs "
)
# The two predicates come from `events.py`, which is also what the progress stream scopes on, so the
# page that reads a finished run and the stream that follows a running one cannot drift apart.
# A signed-in person reads the runs that are theirs, whichever key started them -- the UI's key starts
# every run of every researcher, so the key cannot be what scopes this.
_RUN_BY_USER_SQL: Final = _RUN_COLUMNS + RUN_SCOPE_BY_USER
# A machine caller with nobody signed in reads the runs it started that belong to no person. The
# `user_id IS NULL` half is what stops the UI's own key reading every researcher's run: a run the UI
# started for someone is that person's, not the UI's.
_RUN_BY_KEY_SQL: Final = _RUN_COLUMNS + RUN_SCOPE_BY_KEY
# Tells migration 0012's row-level-security policies who is reading, for the length of this transaction
# only. The application's own WHERE clause is the control; this makes the database enforce the same
# answer, so a query that one day forgets the clause returns nothing rather than everyone's runs.
_SCOPE_TO_USER_SQL: Final = SCOPE_TO_USER_SQL
_STEPS_SQL: Final = (
    "SELECT step_index, kind, name, duration_ms, error FROM run_steps "
    "WHERE run_id = %s::uuid ORDER BY step_index LIMIT %s"
)
_STEP_COUNT_SQL: Final = "SELECT count(*) AS n FROM run_steps WHERE run_id = %s::uuid"


def read_run(conn_factory: Callable[[], Any], run_id: str, *, caller: str,
             user_id: str | None = None) -> RunInfo | None:
    """One run this caller owns, with a summary of its steps, or None when there is no such run.

    Scoped, not just looked up. With a `user_id` the row must belong to that person; without one,
    `caller` is the API key's name and the row must be one that key started with nobody signed in.
    Anything else -- someone else's run, or a row with no owner recorded at all, which cannot be shown
    to anyone -- is reported as absent. Both are keyword-only so no call site can read a run unscoped
    by forgetting them.

    Steps are summarised deliberately: their inputs and outputs can be large and hold quoted source text,
    and the point of this endpoint is to let a UI poll a run it started, not to replay the evidence.
    """
    # Validated here, at the boundary, rather than trusted from `clerk._check_claims` one module away
    # (project rule 4). One copy of the check, shared with the progress stream, because the two read
    # the same rows under the same policies and a check fixed in one place and left wrong in the other
    # is this project's most repeated mistake.
    checked_user_id(user_id)

    conn = conn_factory()
    try:
        with conn.cursor() as cur:
            if user_id is not None:
                cur.execute(_SCOPE_TO_USER_SQL, (user_id,))
                cur.execute(_RUN_BY_USER_SQL, (run_id, user_id))
            else:
                cur.execute(_RUN_BY_KEY_SQL, (run_id, caller))
            row = cur.fetchone()
            if row is None:
                return None
            cur.execute(_STEP_COUNT_SQL, (run_id,))
            count_row = cur.fetchone()
            cur.execute(_STEPS_SQL, (run_id, MAX_STEPS_RETURNED))
            steps = cur.fetchall()
        conn.rollback()  # a read needs no transaction left open
        return RunInfo(
            run_id=str(row["id"]),
            agent=str(row["agent"]),
            model=str(row["model"]),
            status=str(row["status"]),
            started_at=str(row["started_at"]),
            finished_at=None if row["finished_at"] is None else str(row["finished_at"]),
            output=row["output"] if isinstance(row["output"], dict) else None,
            steps=[
                RunStepInfo(
                    step_index=int(step["step_index"]), kind=str(step["kind"]), name=str(step["name"]),
                    duration_ms=int(step["duration_ms"]), failed=step["error"] is not None,
                )
                for step in steps
            ],
            steps_total=int(count_row["n"]) if count_row is not None else 0,
        )
    finally:
        try:
            conn.close()
        except Exception as exc:  # noqa: BLE001 - the type only, so the DSN cannot leak
            _log.warning("closing a database connection failed: %s", type(exc).__name__)


# ------------------------------------------------------------------------------------ the app factory


def _origins_from_env(environ: Mapping[str, str]) -> list[str]:
    """The exact allowed origins. `*` is refused: these requests carry an Authorization header."""
    raw = environ.get(ENV_CORS_ORIGINS, "")
    origins = [part.strip() for part in raw.split(",") if part.strip()]
    if "*" in origins:
        raise ApiConfigError(
            f"{ENV_CORS_ORIGINS} may not contain '*': name the UI's exact origin, e.g. https://app.example.com"
        )
    for origin in origins:
        if not origin.startswith(("https://", "http://")):
            raise ApiConfigError(f"{ENV_CORS_ORIGINS} entry {origin!r} must be a full origin with its scheme")
    return origins


def _float_from_env(environ: Mapping[str, str], name: str, default: float) -> float:
    raw = environ.get(name)
    if raw is None or not raw.strip():
        return default
    try:
        value = float(raw.strip())
    except ValueError:
        raise ApiConfigError(f"{name} must be a number, not {raw.strip()!r}") from None
    if value <= 0:
        raise ApiConfigError(f"{name} must be greater than 0")
    return value


def create_app(
    settings: Settings | None = None,
    *,
    runner: Runner | None = None,
    conn_factory: Callable[[], Any] | None = None,
    api_keys: ApiKeyStore | None = None,
    clerk: ClerkVerifier | None = None,
    limiter: Limiter | None = None,
    limits: RateLimits | None = None,
    environ: Mapping[str, str] | None = None,
    run_timeout_s: float | None = None,
    submit_wait_s: float | None = None,
    max_body_bytes: int | None = None,
    cors_origins: list[str] | None = None,
    max_run_threads: int | None = None,
    llm_factory: Callable[[Settings], LLMClient] | None = None,
    clock: Callable[[], float] = time.monotonic,
) -> FastAPI:
    """Build the API. Every dependency is injectable, so a test can run it with a fake model and no network.

    With nothing passed, settings come from the repo's `.env` plus the real environment, the runner is the
    real `AgentRunner`, and the keys, limits, CORS origins, timeout and body cap come from environment
    variables. A test typically passes `runner=` (a fake) or `AgentRunner(..., llm_factory=...)` with
    `bioagents.llm.fake.FakeLLMClient`, plus `api_keys=ApiKeyStore.parse("test:" + "k" * 32)` and an
    `environ` dict so nothing reads the real environment.

    Raises `AuthConfigError` or `ApiConfigError` when the configuration is unsafe -- an empty key list in
    production mode, `*` in the CORS origins, an unparseable limit. It never starts in a state where an
    unauthenticated caller can reach an agent.
    """
    env: Mapping[str, str] = environ if environ is not None else os.environ
    # An explicitly passed `environ` is treated as the whole environment: the repo's `.env` is not read,
    # so a test cannot accidentally pick up the real keys of the machine it runs on.
    resolved = settings if settings is not None else _load_settings(env, from_dotenv=environ is None)

    store = api_keys if api_keys is not None else ApiKeyStore.from_env(env)
    mode = api_mode(env)
    require_keys_or_fail(store, mode)
    # None when `CLERK_ISSUER` is unset, which is a deployment with no user accounts: API-key callers
    # are served exactly as before and no request can name a person.
    verifier = clerk if clerk is not None else ClerkVerifier.from_env(env)

    rate_limits = limits if limits is not None else RateLimits.from_env(env)
    origins = cors_origins if cors_origins is not None else _origins_from_env(env)
    timeout_s = run_timeout_s if run_timeout_s is not None else _float_from_env(
        env, ENV_RUN_TIMEOUT_S, DEFAULT_RUN_TIMEOUT_S)
    body_cap = int(max_body_bytes if max_body_bytes is not None else _float_from_env(
        env, ENV_MAX_BODY_BYTES, DEFAULT_MAX_BODY_BYTES))
    submit_wait = submit_wait_s if submit_wait_s is not None else _float_from_env(
        env, ENV_SUBMIT_WAIT_S, DEFAULT_SUBMIT_WAIT_S)
    poll_s = _float_from_env(env, ENV_SSE_POLL_S, DEFAULT_SSE_POLL_S)
    stream_max_s = _float_from_env(env, ENV_SSE_MAX_S, DEFAULT_SSE_MAX_S)
    stream_gate = StreamGate(
        max_total=int(_float_from_env(env, ENV_SSE_MAX_STREAMS, DEFAULT_MAX_STREAMS)),
        max_per_caller=int(_float_from_env(
            env, ENV_SSE_MAX_STREAMS_PER_CALLER, DEFAULT_MAX_STREAMS_PER_CALLER)),
        ttl_s=stream_max_s + GATE_TTL_SLACK_S,
    )
    connections = conn_factory if conn_factory is not None else _default_conn_factory(resolved)
    slot_ttl_s = _float_from_env(env, ENV_RUN_SLOT_TTL_S, DEFAULT_SLOT_TTL_S)
    rate_limiter = limiter if limiter is not None else _build_limiter(
        mode, rate_limits, connections, slot_ttl_s, clock)
    agent_runner: Runner = runner if runner is not None else AgentRunner(
        resolved, conn_factory=connections)
    threads = max_run_threads if max_run_threads is not None else min(
        MAX_DERIVED_RUN_THREADS, max(2, rate_limits.max_concurrent_runs * RUN_THREAD_MULTIPLIER))
    # One permit per run thread, taken before a run is handed to the pool. `ThreadPoolExecutor` has an
    # unbounded queue, so without this a run submitted when every thread is busy *waits* to start, and
    # a run that has not started has no `runs` row and no run id to report: the submitting request gives
    # up, answers 503, and the run then starts anyway and bills a model for an answer its caller was
    # told did not exist and cannot find. A permit makes "a thread is free" true before the submission,
    # so a run that is accepted starts at once, and a server genuinely at capacity says so instead.
    run_permits = threading.BoundedSemaphore(threads)

    if resolved.anthropic_api_key is None:
        _log.warning("ANTHROPIC_API_KEY is not set: every agent run will fail at its first model call")
    if not origins:
        _log.warning("%s is empty: no browser origin may call this API (server-to-server callers are "
                     "unaffected)", ENV_CORS_ORIGINS)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> Any:
        """Open the run thread pool and the process's HTTP client pool for the app's lifetime.

        The HTTP pool is this process's one set of per-source clients (ticket T8): without it every request
        built its own client for every source it touched and closed none of them, which in a server that
        runs for weeks leaks `httpx` connection pools and -- because each client keeps its own per-host
        clock -- hands every request a free, unspaced call to every host (`docs/BENCHMARKS.md` section 7).
        The lifespan owns it: each run holds a lease, so closing here waits for the runs still in flight.
        """
        executor = ThreadPoolExecutor(max_workers=threads, thread_name_prefix="bioagents-run")
        app.state.run_executor = executor
        with HttpClientPool() as http, _runner_http(agent_runner, http):
            app.state.http_pool = http
            _log.info("API ready in %s mode: %d key(s), user accounts %s, %d req/min, "
                      "%d concurrent run(s) per caller, %d run thread(s)", mode, len(store),
                      "via Clerk" if verifier is not None else "off", rate_limits.requests_per_minute,
                      rate_limits.max_concurrent_runs, threads)
            try:
                yield
            finally:
                # wait=False: a run that is still going keeps its thread; the process exits when it ends.
                # Its lease also keeps the HTTP clients open until it returns.
                executor.shutdown(wait=False)
                app.state.http_pool = None

    app = FastAPI(
        title="Drug Discovery and Research AI Pipeline API",
        version=f"1.0 (api_version {API_VERSION})",
        summary="Run one agent of the fleet and read back its recorded run.",
        lifespan=lifespan,
    )
    app.state.api_keys = store
    app.state.clerk = verifier
    app.state.api_mode = mode
    app.state.rate_limiter = rate_limiter
    app.state.runner = agent_runner
    app.state.conn_factory = connections
    app.state.run_timeout_s = timeout_s
    app.state.submit_wait_s = submit_wait
    app.state.sse_poll_s = poll_s
    app.state.sse_max_s = stream_max_s
    app.state.stream_gate = stream_gate
    app.state.run_permits = run_permits
    app.state.max_body_bytes = body_cap
    app.state.run_executor = None  # replaced by the lifespan; tests using TestClient get it on enter
    app.state.http_pool = None     # likewise: the shared HTTP clients live for the lifespan's lifetime

    _install_error_handlers(app)
    # Added first, so it is the innermost of the three and nothing a route raises gets past it to the
    # server's own logger; its 500 still travels back out through CORS and the body cap.
    app.add_middleware(UnhandledErrorMiddleware)
    # Added before CORS so it ends up INSIDE it: a 413 still gets its CORS headers.
    app.add_middleware(BodySizeLimitMiddleware, max_bytes=body_cap)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=origins,
        allow_methods=list(_ALLOWED_CORS_METHODS),
        allow_headers=list(_ALLOWED_CORS_HEADERS),
        allow_credentials=False,  # the caller sends a bearer key, never a cookie
        max_age=600,
    )
    _add_routes(app)
    # The question box asks this before it submits anything, so the person types a question rather than
    # choosing an agent. It runs no agent and spends nothing beyond its own one classification call.
    # Imported here rather than at module scope: `routing` reads `_meter` from this module, so a
    # top-level import would close a cycle and fail while this module is still initialising.
    from bioagents.api.routing import add_routing_routes

    add_routing_routes(app, settings=resolved, llm_factory=llm_factory)
    return app


def _build_limiter(mode: str, limits: RateLimits, conn_factory: Callable[[], Any],
                   slot_ttl_s: float, clock: Callable[[], float]) -> Limiter:
    """The shared Postgres limiter for a real deployment, the in-memory one for dev and tests.

    Production mode is the signal, because it is already what says "this process is serving real traffic"
    (it is what makes a missing key list fatal). There the limits have to hold across every uvicorn worker
    and every machine, which an in-memory counter cannot do; locally there is one process, no migration to
    have applied and a clock the tests drive, so memory is both enough and easier.

    `slot_ttl_s` (BIOAGENTS_RUN_SLOT_TTL_S) is how long a slot may sit before it is treated as abandoned.
    It is deliberately NOT the request timeout: a run outlives the request that started it, so expiring a
    slot when the client gives up would free the slot of a run that is still running and still being paid
    for.
    """
    if mode == PRODUCTION_MODE:
        _log.info("rate limits are enforced in Postgres (migration 0011): %d req/min and %d concurrent "
                  "run(s) per key across every worker, slots expiring after %gs",
                  limits.requests_per_minute, limits.max_concurrent_runs, slot_ttl_s)
        return PostgresRateLimiter(conn_factory, limits, slot_ttl_s=slot_ttl_s)
    return RateLimiter(limits, clock=clock)


def _load_settings(env: Mapping[str, str], *, from_dotenv: bool = True) -> Settings:
    """Settings from the repo's own `.env` when there is one, with environment variables on top.

    A deployment has no `.env` -- it has environment variables -- and `load_settings` skips a file that is
    not there, so the same call covers both. `from_dotenv=False` reads `env` alone (see `create_app`).
    """
    root = Path(__file__).resolve().parents[3]
    env_file = (root / ".env") if from_dotenv else None
    return load_settings(env_file, environ=None if from_dotenv else dict(env))


def _default_conn_factory(settings: Settings) -> Callable[[], Any]:
    from bioagents.cli import _conn_factory

    return _conn_factory(settings)


# ------------------------------------------------------------------------------------------- routes


def _add_routes(app: FastAPI) -> None:
    """Register every route. One run route per agent, so each carries its own validated request model."""

    @app.get("/health", tags=["service"], response_model=None)
    def health() -> Response:
        """Liveness: this process is up and serving. Checks nothing else and reveals nothing else.

        The one endpoint that is neither authenticated nor metered, on purpose. It is the deployment's
        liveness probe: a platform calls it on a schedule with no API key, so it has no bucket to spend
        from, and if it could be rate limited then a caller who exhausted a bucket would get the machine
        restarted under every other caller. It answers from constants -- no runner, no database, no
        configuration -- so an unmetered 200 says only that this process is running.
        """
        envelope = RunEnvelope(status="ok", result={"service": "bioagents-api"})
        return JSONResponse(envelope.model_dump(mode="json"))

    @app.get("/v1/agents", tags=["agents"], response_model=None)
    def list_agents(request: Request, caller: Caller) -> Response:
        """Every agent, with its description, its JSON input schema, and whether it can run here.

        The availability answer comes from the runner itself (`Runner.unavailable_reason`) -- the same
        call `run` refuses on -- so this listing cannot promise a run the run path would reject. An agent
        that cannot run is still listed, marked, and given the reason the run would have raised.

        Metered like every other authenticated endpoint: it builds fourteen JSON schemas per call, and
        "cheap" is not "free" to a caller in a loop.
        """
        _meter(request, caller)
        runner: Runner = request.app.state.runner
        agents = []
        for name, model in REQUEST_MODELS.items():
            reason = runner.unavailable_reason(name)
            agents.append(
                AgentInfo(
                    name=name,
                    description=AGENT_DESCRIPTIONS[name],
                    path=f"/v1/agents/{name}/run",
                    input_schema=model.model_json_schema(),
                    available=reason is None,
                    unavailable_reason=reason,
                ).model_dump(mode="json")
            )
        blocked = [entry["name"] for entry in agents if not entry["available"]]
        _log.info("caller %s listed %d agents; %d cannot run here%s", caller.describe(), len(agents),
                  len(blocked),
                  f" ({', '.join(blocked)})" if blocked else "")
        envelope = RunEnvelope(status="ok", result={"agents": agents})
        return JSONResponse(envelope.model_dump(mode="json"))

    @app.get("/v1/runs/{run_id}", tags=["runs"], response_model=None)
    def get_run(run_id: str, request: Request, caller: Caller) -> Response:
        """The status, output and step summary of a run **this key started**.

        A run belongs to the API key that started it. One started by another key answers with the very
        same 404 as an id that was never issued: a caller who can tell "not yours" from "no such run"
        can walk a list of ids and learn which ones are real, and a run id is enough to know that some
        other key asked this deployment about a particular gene.

        Metered before anything else happens (finding 9), so a caller cannot poll for free; the bucket is
        charged even for a malformed id, which is what probing looks like.
        """
        _meter(request, caller)
        try:
            uuid.UUID(run_id)
        except ValueError:
            raise HTTPException(status.HTTP_400_BAD_REQUEST,
                                detail="a run id is a UUID, as returned by a run endpoint") from None
        try:
            info = read_run(request.app.state.conn_factory, run_id, caller=caller.name,
                            user_id=caller.user_id)
        except Exception as exc:  # noqa: BLE001 - the type only, so the DSN cannot leak
            _log.warning("could not read run %s: %s", run_id, type(exc).__name__)
            raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE,
                                detail=f"the run store could not be read ({type(exc).__name__})") from None
        if info is None:
            # One sentence for "no such run" and for "not yours", so the two are indistinguishable.
            _log.info("caller %s asked for run %s, which is not theirs or does not exist",
                      caller.describe(), run_id)
            raise HTTPException(status.HTTP_404_NOT_FOUND, detail="no run with that id is recorded")
        _log.info("caller %s read run %s", caller.describe(), run_id)
        envelope = RunEnvelope(status=info.status, result=info.model_dump(mode="json"), run_id=info.run_id)
        return JSONResponse(envelope.model_dump(mode="json"))

    @app.get("/v1/runs/{run_id}/events", tags=["runs"], response_model=None)
    def run_events(run_id: str, request: Request, caller: Caller,
                   after: int | None = None) -> Response:
        """The progress of a run **this caller owns**, as server-sent events.

        One `run` event, one `step` event per recorded step, then `done` when the run row finishes.
        The events come from `run_steps` and the run row -- the step log every agent already writes
        (project rule 6) -- so nothing here is a second account of what a run did.

        A stream closes itself before a gateway can cut it (`BIOAGENTS_SSE_MAX_S`) and says so with a
        `stream_end` event naming the last step index it sent. Each `step` event carries that index as
        its SSE id, so a client reconnecting with `Last-Event-ID` resumes exactly there; `?after=`
        does the same for a client that is not an `EventSource`.

        Scoped and metered exactly as `GET /v1/runs/{run_id}` is: a run that is not this caller's is
        reported as absent in the same sentence an id that was never issued gets.

        This handler is not `async`: metering asks the shared limiter, which is a database round trip,
        and that belongs on a worker thread rather than on the event loop. The **stream** it returns is
        asynchronous, so the waiting between polls holds no thread at all. Everything that can refuse
        the request -- metering, the id, the scope, the number of streams already open -- is settled
        here, while a refusal can still be a status code instead of an empty 200.
        """
        _meter(request, caller)
        try:
            uuid.UUID(run_id)
        except ValueError:
            raise HTTPException(status.HTTP_400_BAD_REQUEST,
                                detail="a run id is a UUID, as returned by a run endpoint") from None
        user_id = checked_user_id(caller.user_id)
        gate: StreamGate = request.app.state.stream_gate
        try:
            place = gate.acquire(caller.rate_limit_key)
        except TooManyStreams:
            raise HTTPException(status.HTTP_429_TOO_MANY_REQUESTS,
                                detail=TOO_MANY_STREAMS_DETAIL) from None
        # `?after=` wins when given; otherwise the header an `EventSource` resends by itself.
        resume = resume_after(str(after) if after is not None else request.headers.get("last-event-id"))
        _log.info("caller %s opened the progress stream for run %s from step %d", caller.describe(),
                  run_id, resume)
        stream = run_event_stream(
            request.app.state.conn_factory, run_id, caller=caller.name, user_id=user_id,
            after_index=resume, poll_s=request.app.state.sse_poll_s,
            max_s=request.app.state.sse_max_s,
            on_start=lambda: gate.started(place),
            on_finish=lambda: gate.release(place),
        )
        return StreamingResponse(stream, media_type=SSE_MEDIA_TYPE, headers={
            "Cache-Control": "no-store",
            # Tells an nginx-shaped proxy not to buffer: a buffered event stream arrives all at once
            # at the end, which is the one thing a progress stream may not do.
            "X-Accel-Buffering": "no",
        })

    for name, model in REQUEST_MODELS.items():
        app.add_api_route(
            f"/v1/agents/{name}/run",
            _make_run_endpoint(name, model),
            methods=["POST"],
            tags=["agents"],
            name=f"run_{name}",
            summary=AGENT_DESCRIPTIONS[name],
            response_model=None,
        )


#: `?wait=` on every run route. True keeps the request open until the agent is done; false answers 202
#: with the run id and leaves the run going. The default is True so a caller that has never heard of
#: the parameter gets exactly the behaviour it always had.
_WAIT_QUERY: Final = Query(
    default=True,
    description="Wait for the answer (the default), or answer 202 with the run id and leave the run "
                "going. With false, read the answer from /v1/runs/{run_id} and the progress from "
                "/v1/runs/{run_id}/events.",
)


def _make_run_endpoint(agent: str, model: type[StrictModel]) -> Callable[..., Response]:
    """Build the POST endpoint for one agent, with that agent's request model as its body.

    A plain `def`: FastAPI runs it in its threadpool, so the event loop is never blocked by a run that
    takes minutes (see the module docstring for why there is a second pool inside it).
    """

    def run_agent(request: Request, payload: model, caller: Caller,  # type: ignore[valid-type]
                  wait: bool = _WAIT_QUERY) -> Response:
        if wait:
            return _execute_run(request, agent, payload, caller)
        return _submit_run(request, agent, payload, caller)

    run_agent.__name__ = f"run_{agent}"
    run_agent.__doc__ = f"Run {agent}. {AGENT_DESCRIPTIONS[agent]}"
    # Set as real objects, not strings: `model` is a local name that no module-level annotation could
    # resolve, and FastAPI reads these to build the body validator.
    run_agent.__annotations__ = {"request": Request, "payload": model, "caller": Caller,
                                 "wait": bool, "return": Response}
    return run_agent


def _meter(request: Request, caller: Principal) -> Limiter:
    """Charge this caller one request token and hand back the limiter, or refuse.

    The one place an authenticated request is metered, called by every authenticated endpoint -- so
    adding an endpoint and forgetting the bucket is a visible omission rather than an invisible one.
    Raises `RateLimitExceeded` (answered as 429 with a `Retry-After`) when the bucket is empty, and
    refuses with 503 when the app has no limiter at all: a misassembled app must not serve unmetered.

    The bucket is `Principal.rate_limit_key`: the signed-in person when there is one, so two
    researchers behind the same UI key get an allowance each rather than sharing one.
    """
    limiter: Limiter | None = getattr(request.app.state, "rate_limiter", None)
    if limiter is None:
        _log.error("the app has no rate limiter; refusing rather than serving unmetered requests")
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE,
                            detail="the server is not ready to accept requests")
    limiter.check_request(caller.rate_limit_key)
    return limiter


def _release_slot(limiter: Limiter, caller: str, slot: str | None) -> None:
    """Give back the concurrency slot, naming it when `start_run` issued a handle for it."""
    limiter.finish_run(caller, slot)


def _start_run(request: Request, agent: str, payload: StrictModel, caller: Principal,
               limiter: Limiter, on_run_id: Callable[[str], None]) -> Future[RunOutcome]:
    """Take a run thread and a concurrency slot, and put the run on the run pool.

    Shared by both run paths, because the difference between them is only who waits: the slot and its
    release on completion are identical, and a second copy of them is how one path comes to hold a
    slot the other gives back. The caller has already been metered -- both paths do that first, so
    that a refusal they answer before this point still costs a request token.

    The thread is claimed *before* the submission, so a run handed to the pool never sits in its queue
    waiting for one. Both are given back by the same completion callback, which runs whether the run
    succeeded, failed or raised, and whether or not the request that started it is still listening.
    """
    runner: Runner = request.app.state.runner
    executor: ThreadPoolExecutor | None = request.app.state.run_executor
    if executor is None:  # the lifespan has not run: refuse rather than run unbounded work
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE,
                            detail="the server is not ready to accept runs")

    permits: threading.BoundedSemaphore = request.app.state.run_permits
    if not permits.acquire(blocking=False):
        _log.warning("refused agent %s for caller %s: every run thread is busy", agent,
                     caller.describe())
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, detail=NO_RUN_THREAD_DETAIL)

    bucket = caller.rate_limit_key
    # A shared limiter stores the slot as a row and hands back its handle, so the release deletes that
    # run's own row rather than any row of this caller's; the in-memory limiter holds a count and returns
    # None, and is told the caller alone.
    try:
        slot = limiter.start_run(bucket)
    except BaseException:
        permits.release()  # the slot was refused, so no run will ever release this thread
        raise
    future: Future[RunOutcome] | None = None
    try:
        future = executor.submit(runner.run, agent, payload, caller=caller.name,
                                 user_id=caller.user_id, on_run_id=on_run_id)
    finally:
        if future is None:
            try:
                _release_slot(limiter, bucket, slot)  # nothing started, so nothing holds the slot
            finally:
                permits.release()
        else:
            # Held until the run really ends, even if this request has already given up. The permit
            # comes back whatever the slot release does: a slot left behind is reclaimed once it goes
            # stale, while a permit is only ever given back here, so a leak of one is permanent.
            def _done(_f: Future[RunOutcome]) -> None:
                try:
                    _release_slot(limiter, bucket, slot)
                finally:
                    permits.release()

            future.add_done_callback(_done)
    _log.info("caller %s started agent %s", caller.describe(), agent)
    return future


def _submit_run(request: Request, agent: str, payload: StrictModel, caller: Principal) -> Response:
    """Start the run, wait only for its run id, and answer 202 with the two paths that follow it.

    The run keeps going for its whole length on the run pool, holding its concurrency slot, finishing
    its `runs` row and writing its answer there. What this request does *not* do is stay open for any
    of that, which is the whole point: a four-minute HTTP response is what a gateway in front of this
    service refuses to carry.

    `AgentUnavailable` is checked here rather than caught from the future, because the waiting path
    catches it from the run and this one has already answered by then. It is a configuration question
    (`Runner.unavailable_reason`) with no database and no model call behind it, so asking first costs
    nothing and is the same answer `/v1/agents` published. It is asked *after* the bucket is charged,
    so asking it repeatedly is not free either.
    """
    runner: Runner = request.app.state.runner
    limiter = _meter(request, caller)
    reason = runner.unavailable_reason(agent)
    if reason is not None:
        _log.info("agent %s is not available to caller %s in this deployment", agent, caller.describe())
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, detail=reason)

    wait_s: float = request.app.state.submit_wait_s
    seen: dict[str, str] = {}
    arrived = threading.Event()

    def announce(run_id: str) -> None:
        # Logged the moment the row exists, not only on the success path: if this request has already
        # given up by then, the log line is the one place the run that is nonetheless billing can be
        # found by id.
        _log.info("caller %s started agent %s as run %s", caller.describe(), agent, run_id)
        seen["run_id"] = run_id
        arrived.set()

    future = _start_run(request, agent, payload, caller, limiter, announce)

    if not arrived.wait(wait_s):
        # No id means nothing to poll and nothing to stream, so 202 would be an empty promise. The run
        # itself cannot be stopped -- no thread in Python can be -- so the sentence says it may still
        # be running rather than claiming it was never started.
        if future.done() and isinstance(future.exception(), RunNotRecorded):
            _log.warning("agent %s for caller %s could not be recorded, so it was not started", agent,
                         caller.describe())
            raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, detail=NOT_RECORDED_DETAIL)
        _log.warning("agent %s for caller %s reported no run id within %gs", agent, caller.describe(),
                     wait_s)
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, detail=NO_RUN_ID_DETAIL)

    run_id = seen["run_id"]
    _log.info("caller %s submitted agent %s as run %s", caller.describe(), agent, run_id)
    envelope = RunEnvelope(status="accepted", run_id=run_id, result={
        "run_id": run_id,
        "agent": agent,
        "run_path": f"/v1/runs/{run_id}",
        "events_path": f"/v1/runs/{run_id}/events",
    })
    return JSONResponse(envelope.model_dump(mode="json"), status_code=status.HTTP_202_ACCEPTED)


def _execute_run(request: Request, agent: str, payload: StrictModel, caller: Principal) -> Response:
    """Rate-limit, start the run on its own thread, wait up to the timeout, and answer with the envelope."""
    runner: Runner = request.app.state.runner
    timeout_s: float = request.app.state.run_timeout_s
    limiter = _meter(request, caller)
    seen: dict[str, str] = {}
    future = _start_run(request, agent, payload, caller, limiter,
                        lambda run_id: seen.__setitem__("run_id", run_id))
    try:
        outcome = future.result(timeout=timeout_s)
    except FutureTimeoutError:
        run_id = seen.get("run_id")
        where = f" Its run id is {run_id}; poll /v1/runs/{run_id}." if run_id else ""
        _log.warning("agent %s for caller %s passed the %gs request timeout and is still running",
                     agent, caller.describe(), timeout_s)
        raise HTTPException(
            status.HTTP_504_GATEWAY_TIMEOUT,
            detail=f"the run did not finish within {timeout_s:g} seconds and is still going.{where}",
        ) from None
    except AgentUnavailable:
        # Our own sentence for this deployment, asked of the runner here rather than read off the
        # exception: the body carries no bytes this API did not write, whatever a future caller of
        # `AgentUnavailable` puts in its message. It is the same sentence `/v1/agents` listed.
        _log.info("agent %s is not available to caller %s in this deployment", agent, caller.describe())
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE,
                            detail=runner.unavailable_reason(agent) or UNAVAILABLE_DETAIL) from None
    except RunNotRecorded:
        _log.warning("agent %s for caller %s could not be recorded, so it was not started", agent,
                     caller.describe())
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, detail=NOT_RECORDED_DETAIL) from None
    _log.info("agent %s for caller %s finished with status %s (run %s)", agent, caller.describe(),
              outcome.status, outcome.run_id)
    return _envelope_response(outcome)


__all__ = [
    "BodySizeLimitMiddleware",
    "DEFAULT_MAX_BODY_BYTES",
    "DEFAULT_RUN_TIMEOUT_S",
    "DEFAULT_SUBMIT_WAIT_S",
    "MAX_DERIVED_RUN_THREADS",
    "MAX_DETAIL_CHARS",
    "NOT_RECORDED_DETAIL",
    "NO_RUN_ID_DETAIL",
    "NO_RUN_THREAD_DETAIL",
    "UNAVAILABLE_DETAIL",
    "ApiConfigError",
    "UnhandledErrorMiddleware",
    "create_app",
    "read_run",
]
