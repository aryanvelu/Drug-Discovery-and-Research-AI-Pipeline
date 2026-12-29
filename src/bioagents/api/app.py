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
* `GET  /v1/runs/{run_id}`         -- a recorded run read back from `runs` and `run_steps`.

Everything but `/health` needs `Authorization: Bearer <key>` (see `auth.py`), and the run endpoints are
rate limited per key by request rate and by concurrent runs (see `ratelimit.py`).

Why the run endpoints are plain `def`
-------------------------------------
The agents are synchronous and must stay so (contract section 1). FastAPI runs a non-async endpoint in its
threadpool, so a run that takes minutes never blocks the event loop. Inside that endpoint the run is
submitted to a **second**, bounded pool, which buys one thing a bare `def` cannot: a per-request timeout.
The agent cannot be cancelled -- nothing in Python can safely kill a thread mid-run -- so a request that
times out returns 504 with the run id and the run keeps going to its end, finishes its `runs` row, and
stays readable at `/v1/runs/{run_id}`. Its concurrency slot is held until it really finishes, otherwise a
caller could start unlimited paid runs by abandoning each one.

Deployment notes
----------------
`BIOAGENTS_API_ENV=production` makes a missing `BIOAGENTS_API_KEYS` fatal at start-up. CORS allows only
the origins named in `BIOAGENTS_CORS_ORIGINS` and never `*`, because these requests carry an
`Authorization` header. The request body is capped and so is the run time. Errors come back as
`ProblemDetail` and never carry a DSN, a key, a path or a traceback.
"""
from __future__ import annotations

import logging
import os
import time
import traceback
import uuid
from collections.abc import Callable, Iterator, Mapping
from concurrent.futures import Future, ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeoutError
from contextlib import asynccontextmanager, contextmanager
from pathlib import Path
from typing import Any, Final

from fastapi import FastAPI, HTTPException, Request, Response, status
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from bioagents.api.auth import ApiKeyStore, CallerName, api_mode, require_keys_or_fail
from bioagents.api.ratelimit import RateLimiter, RateLimitExceeded, RateLimits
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
from bioagents.http.pool import HttpClientPool

_log = logging.getLogger(__name__)

ENV_CORS_ORIGINS: Final = "BIOAGENTS_CORS_ORIGINS"      # comma-separated, exact origins, never "*"
ENV_RUN_TIMEOUT_S: Final = "BIOAGENTS_RUN_TIMEOUT_S"
ENV_MAX_BODY_BYTES: Final = "BIOAGENTS_MAX_BODY_BYTES"

# 10 minutes: long enough for a report or a small screen, short enough that a stuck client gives up. The
# run itself is not stopped by this (see the module docstring).
DEFAULT_RUN_TIMEOUT_S: Final = 600.0
# 256 KiB. The largest legitimate body is a docking request: 200 SMILES of up to 500 characters each.
DEFAULT_MAX_BODY_BYTES: Final = 256 * 1024
# How many agent runs this process will hold threads for. Bigger than the per-key concurrency cap on
# purpose: a timed-out run keeps its thread until it finishes, and several keys may run at once.
RUN_THREAD_MULTIPLIER: Final = 4
MAX_STEPS_RETURNED: Final = 200   # `/v1/runs` summarises; the full step log lives in `run_steps`

_ALLOWED_CORS_METHODS: Final = ("GET", "POST", "OPTIONS")
_ALLOWED_CORS_HEADERS: Final = ("authorization", "content-type")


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


def _problem(status_code: int, kind: str, title: str, detail: str,
             errors: list[dict[str, Any]] | None = None,
             headers: Mapping[str, str] | None = None) -> JSONResponse:
    """One error response, in the one shape every error on this API uses."""
    body = ProblemDetail(type=kind, title=title, status=status_code, detail=detail, errors=errors)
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
        # The type only, never the message: a driver error can carry the DSN and so the password, and a
        # traceback names internal paths. The traceback goes to the debug log, redacted, or nowhere.
        _log.error("unhandled %s serving %s %s", type(exc).__name__, request.method, request.url.path)
        if _log.isEnabledFor(logging.DEBUG):
            from bioagents.steplog import redact_default

            _log.debug("traceback: %s", redact_default(traceback.format_exc()))
        return _problem(status.HTTP_500_INTERNAL_SERVER_ERROR, "internal_error", "Internal error",
                        f"the request failed inside the server ({type(exc).__name__})")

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


_RUN_SQL: Final = (
    "SELECT id::text AS id, agent, model, status, started_at, finished_at, output "
    "FROM runs WHERE id = %s::uuid"
)
_STEPS_SQL: Final = (
    "SELECT step_index, kind, name, duration_ms, error FROM run_steps "
    "WHERE run_id = %s::uuid ORDER BY step_index LIMIT %s"
)
_STEP_COUNT_SQL: Final = "SELECT count(*) AS n FROM run_steps WHERE run_id = %s::uuid"


def read_run(conn_factory: Callable[[], Any], run_id: str) -> RunInfo | None:
    """One recorded run with a summary of its steps, or None when there is no such run.

    Steps are summarised deliberately: their inputs and outputs can be large and hold quoted source text,
    and the point of this endpoint is to let a UI poll a run it started, not to replay the evidence.
    """
    conn = conn_factory()
    try:
        with conn.cursor() as cur:
            cur.execute(_RUN_SQL, (run_id,))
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
    limiter: RateLimiter | None = None,
    limits: RateLimits | None = None,
    environ: Mapping[str, str] | None = None,
    run_timeout_s: float | None = None,
    max_body_bytes: int | None = None,
    cors_origins: list[str] | None = None,
    max_run_threads: int | None = None,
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

    rate_limits = limits if limits is not None else RateLimits.from_env(env)
    rate_limiter = limiter if limiter is not None else RateLimiter(rate_limits, clock=clock)
    origins = cors_origins if cors_origins is not None else _origins_from_env(env)
    timeout_s = run_timeout_s if run_timeout_s is not None else _float_from_env(
        env, ENV_RUN_TIMEOUT_S, DEFAULT_RUN_TIMEOUT_S)
    body_cap = int(max_body_bytes if max_body_bytes is not None else _float_from_env(
        env, ENV_MAX_BODY_BYTES, DEFAULT_MAX_BODY_BYTES))
    connections = conn_factory if conn_factory is not None else _default_conn_factory(resolved)
    agent_runner: Runner = runner if runner is not None else AgentRunner(
        resolved, conn_factory=connections)
    threads = max_run_threads if max_run_threads is not None else max(
        2, rate_limits.max_concurrent_runs * RUN_THREAD_MULTIPLIER)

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
            _log.info("API ready in %s mode: %d key(s), %d req/min, %d concurrent run(s) per key, "
                      "%d run thread(s)", mode, len(store), rate_limits.requests_per_minute,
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
    app.state.api_mode = mode
    app.state.rate_limiter = rate_limiter
    app.state.runner = agent_runner
    app.state.conn_factory = connections
    app.state.run_timeout_s = timeout_s
    app.state.max_body_bytes = body_cap
    app.state.run_executor = None  # replaced by the lifespan; tests using TestClient get it on enter
    app.state.http_pool = None     # likewise: the shared HTTP clients live for the lifespan's lifetime

    _install_error_handlers(app)
    # Added first so it ends up INSIDE the CORS middleware: a 413 still gets its CORS headers.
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
    return app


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
        """Liveness: this process is up and serving. Checks nothing else and reveals nothing else."""
        envelope = RunEnvelope(status="ok", result={"service": "bioagents-api"})
        return JSONResponse(envelope.model_dump(mode="json"))

    @app.get("/v1/agents", tags=["agents"], response_model=None)
    def list_agents(request: Request, caller: CallerName) -> Response:
        """Every agent, with its description, its JSON input schema, and whether it can run here.

        The availability answer comes from the runner itself (`Runner.unavailable_reason`) -- the same
        call `run` refuses on -- so this listing cannot promise a run the run path would reject. An agent
        that cannot run is still listed, marked, and given the reason the run would have raised.
        """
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
        _log.info("caller %s listed %d agents; %d cannot run here%s", caller, len(agents), len(blocked),
                  f" ({', '.join(blocked)})" if blocked else "")
        envelope = RunEnvelope(status="ok", result={"agents": agents})
        return JSONResponse(envelope.model_dump(mode="json"))

    @app.get("/v1/runs/{run_id}", tags=["runs"], response_model=None)
    def get_run(run_id: str, request: Request, caller: CallerName) -> Response:
        """A recorded run's status, output and step summary, read from `runs` and `run_steps`."""
        try:
            uuid.UUID(run_id)
        except ValueError:
            raise HTTPException(status.HTTP_400_BAD_REQUEST,
                                detail="a run id is a UUID, as returned by a run endpoint") from None
        try:
            info = read_run(request.app.state.conn_factory, run_id)
        except Exception as exc:  # noqa: BLE001 - the type only, so the DSN cannot leak
            _log.warning("could not read run %s: %s", run_id, type(exc).__name__)
            raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE,
                                detail=f"the run store could not be read ({type(exc).__name__})") from None
        if info is None:
            raise HTTPException(status.HTTP_404_NOT_FOUND, detail="no run with that id is recorded")
        _log.info("caller %s read run %s", caller, run_id)
        envelope = RunEnvelope(status=info.status, result=info.model_dump(mode="json"), run_id=info.run_id)
        return JSONResponse(envelope.model_dump(mode="json"))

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


def _make_run_endpoint(agent: str, model: type[StrictModel]) -> Callable[..., Response]:
    """Build the POST endpoint for one agent, with that agent's request model as its body.

    A plain `def`: FastAPI runs it in its threadpool, so the event loop is never blocked by a run that
    takes minutes (see the module docstring for why there is a second pool inside it).
    """

    def run_agent(request: Request, payload: model, caller: CallerName) -> Response:  # type: ignore[valid-type]
        return _execute_run(request, agent, payload, caller)

    run_agent.__name__ = f"run_{agent}"
    run_agent.__doc__ = f"Run {agent}. {AGENT_DESCRIPTIONS[agent]}"
    # Set as real objects, not strings: `model` is a local name that no module-level annotation could
    # resolve, and FastAPI reads these to build the body validator.
    run_agent.__annotations__ = {"request": Request, "payload": model, "caller": CallerName,
                                 "return": Response}
    return run_agent


def _execute_run(request: Request, agent: str, payload: StrictModel, caller: str) -> Response:
    """Rate-limit, start the run on its own thread, wait up to the timeout, and answer with the envelope."""
    limiter: RateLimiter = request.app.state.rate_limiter
    runner: Runner = request.app.state.runner
    executor: ThreadPoolExecutor | None = request.app.state.run_executor
    timeout_s: float = request.app.state.run_timeout_s
    if executor is None:  # the lifespan has not run: refuse rather than run unbounded work
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE,
                            detail="the server is not ready to accept runs")

    limiter.check_request(caller)
    limiter.start_run(caller)
    seen: dict[str, str] = {}
    future: Future[RunOutcome] | None = None
    try:
        future = executor.submit(runner.run, agent, payload, caller=caller,
                                 on_run_id=lambda run_id: seen.__setitem__("run_id", run_id))
    finally:
        if future is None:
            limiter.finish_run(caller)  # nothing was started, so nothing holds the slot
        else:
            # The slot is held until the run really ends, even if this request has already given up.
            future.add_done_callback(lambda _f: limiter.finish_run(caller))

    _log.info("caller %s started agent %s", caller, agent)
    try:
        outcome = future.result(timeout=timeout_s)
    except FutureTimeoutError:
        run_id = seen.get("run_id")
        where = f" Its run id is {run_id}; poll /v1/runs/{run_id}." if run_id else ""
        _log.warning("agent %s for caller %s passed the %gs request timeout and is still running",
                     agent, caller, timeout_s)
        raise HTTPException(
            status.HTTP_504_GATEWAY_TIMEOUT,
            detail=f"the run did not finish within {timeout_s:g} seconds and is still going.{where}",
        ) from None
    except AgentUnavailable as exc:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)) from None
    except RunNotRecorded as exc:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)) from None
    _log.info("agent %s for caller %s finished with status %s (run %s)", agent, caller, outcome.status,
              outcome.run_id)
    return _envelope_response(outcome)


__all__ = [
    "BodySizeLimitMiddleware",
    "DEFAULT_MAX_BODY_BYTES",
    "DEFAULT_RUN_TIMEOUT_S",
    "ApiConfigError",
    "create_app",
    "read_run",
]
