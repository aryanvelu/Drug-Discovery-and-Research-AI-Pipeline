"""The bridge from one HTTP request to one agent call: wiring, a run row, a step log and a usage total.

This is the API's equivalent of what `bioagents.cli` does for the terminal, and it deliberately reuses the
CLI's wiring rather than growing a second copy of it: the same connection factory, the same embedder
choice, the same per-source HTTP clients with their rate limits and caches, the same retrying Claude
client. An agent that behaves differently over HTTP than it does on the command line would be a bug
nobody could see, so the only differences here are the ones a server forces:

* **Nothing is printed.** Results come back as a `RunOutcome`; problems come back as exceptions the
  endpoint turns into a `ProblemDetail`.
* **The embedder is built once and shared**, because reloading BAAI/bge-large-en-v1.5 (about 1.3 GB)
  per request is not viable. Its calls are serialised behind a lock: the CLI never had two runs in one
  process, and a shared torch model being called from two threads is not a risk worth taking for the
  milliseconds a lock costs.
* **The HTTP clients are shared for the life of the process, not of a request** (`use_http_pool`), where
  the CLI shares them for the length of one command. Same clients, same rate limits and caches; the
  server just keeps them longer, because it is the same process all day.
* **The run id is published as soon as it exists** (`on_run_id`), so a request that times out can still
  tell the caller which run to poll.

What it does NOT do: it never changes what an agent decides. Every guard, refusal, citation check and
budget cap lives in the agent and its tools (contract rules 4, 5 and 6 are enforced there, and this layer
cannot reach past them).
"""
from __future__ import annotations

import logging
import threading
import uuid
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import AbstractContextManager, contextmanager, nullcontext
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Final, Protocol

from bioagents.api.schemas import REQUEST_MODELS, StrictModel, UsageSummary
from bioagents.config import ModelPrice, Settings, is_usable_contact_email, load_settings
from bioagents.http.pool import HttpClientPool

_log = logging.getLogger(__name__)

# Methods whose calls are serialised on the shared embedder (see `_SharedEmbedder`). Every one of them
# reaches the single underlying model object: the three `embed*` methods run `SentenceTransformer.encode`,
# and `count_tokens` calls the model's tokenizer (`retrieval/local_embedder.py`). Serialising the three and
# leaving the fourth open left the tokenizer reachable from several request threads at once, which is the
# same shared object with none of the protection (ticket T21 finding 4).
_EMBED_METHODS = frozenset({"embed", "embed_query", "embed_documents", "count_tokens"})

# Migration 0008's five columns, written by `AgentRunner._record_cost` after the row is finished.
_COST_SQL: Final = (
    "UPDATE runs SET cost_usd = %s, input_tokens = %s, output_tokens = %s, "
    "cache_read_tokens = %s, cache_write_tokens = %s WHERE id = %s::uuid"
)

# Merges the agent's own JSON report into the run row's `output`, under `result`. A merge rather than
# an overwrite, because the row's summary -- counts, statuses, curation, chart specs -- is written by
# `_finish_run_row` for most agents and by the pipeline itself for agents 1-4, and both are wanted.
_RESULT_SQL: Final = (
    "UPDATE runs SET output = coalesce(output, '{}'::jsonb) || %s WHERE id = %s::uuid"
)

#: At most this many chart specs are stored with one run. A spec is JSON on the run row, not an image,
#: but an agent that returned thirty landscapes should not turn its run row into a document.
MAX_CHART_SPECS: Final = 6


class AgentUnavailable(RuntimeError):
    """This deployment cannot run that agent: a required setting (NCBI contact, Vina binary) is missing."""


class RunNotRecorded(RuntimeError):
    """The run needs a `runs` row and the database could not give it one (agent 19 only)."""


# ------------------------------------------------------------------- what this deployment can run at all
#
# One source of truth for "can this deployment run that agent". `AgentRunner.run` refuses on it (through
# `_check_available`) and `/v1/agents` reports it (through `AgentRunner.unavailable_reason`), so the
# listing and the run path read the same predicate and the same sentence and cannot drift apart: a
# listing that says "available" followed by a run that raises `AgentUnavailable` is impossible by
# construction, not by two copies of a condition happening to match.


@dataclass(frozen=True)
class Capability:
    """Something a deployment must provide, and the agents that cannot run without it.

    `requirement` names the missing *capability* and the environment variable that supplies it -- never a
    path, a hostname or a value. The variable's name is in the public deployment docs; what it is set to
    is not, and a reason string is shown to anyone who can list the agents.
    """

    agents: frozenset[str]
    requirement: str
    configured: Callable[[Settings], bool]

    @property
    def reason(self) -> str:
        """The sentence a caller is given: the requirement, plus the fact that it is not met here."""
        return f"{self.requirement} and this deployment has none"


def _contact_configured(settings: Settings) -> bool:
    """Whether `NCBI_EMAIL` holds an address the clients that demand one will accept.

    Deliberately the *same* test those clients apply -- non-empty, an `@`, no whitespace -- as written in
    `literature.ncbi.NCBIClient.__init__` and `structure.sources.StructureHttp.__init__`. It has to match
    in both directions: a looser test here lists an agent as available and then lets a `ValueError` out of
    its wiring (ticket T20 finding 1), and a stricter one refuses runs those clients would have accepted.
    """
    return is_usable_contact_email(settings.ncbi_email)


# Two hosts demand a contact address and read it from the same setting: NCBI E-utilities (agents 1-4,
# through `NCBIClient`) and AlphaFold DB, which answers 403 to an anonymous agent (agents 6, 7, 8 and 10,
# through `StructureHttp` -- each of those four wires `_structure_http`). One capability rather than two,
# because the two clients want the same variable and test it identically; agent 10 additionally shells out
# to the hand-installed AutoDock Vina binary, which no container image contains.
NCBI_CONTACT: Final = Capability(
    agents=frozenset({"ask", "variant", "transcripts", "structure", "dock"}),
    requirement="agents 1-4, 6, 7, 8 and 10 need a valid contact address for NCBI and AlphaFold DB (NCBI_EMAIL)",
    configured=_contact_configured,
)
VINA_BINARY: Final = Capability(
    agents=frozenset({"dock"}),
    requirement="agent 10 needs the AutoDock Vina binary (VINA_BINARY)",
    configured=lambda settings: settings.vina_binary is not None,
)

CAPABILITIES: Final[tuple[Capability, ...]] = (NCBI_CONTACT, VINA_BINARY)

# A capability guarding an agent name no endpoint serves would gate nothing and be reported about nothing.
assert set().union(*(capability.agents for capability in CAPABILITIES)) <= set(REQUEST_MODELS), (
    "every capability must name agents this API actually serves"
)


def unavailable_reason(agent: str, settings: Settings) -> str | None:
    """Why this deployment cannot run `agent` at all, or None when it can.

    Only configuration is inspected: nothing here calls a model, touches the database or reaches the
    network, so `/v1/agents` can ask it for all fourteen agents on every request. An agent needing two
    missing capabilities is reported by the first of them, since one blocking reason is enough to stop a
    caller filling in the form.
    """
    for capability in CAPABILITIES:
        if agent in capability.agents and not capability.configured(settings):
            return capability.reason
    return None


@dataclass(frozen=True)
class RunOutcome:
    """One finished agent run as the API reports it."""

    agent: str
    status: str
    result: dict[str, Any] | None
    usage: UsageSummary
    run_id: str | None


class Runner(Protocol):
    """What `app.py` needs from a runner, so a test can hand `create_app` a fake one."""

    def run(self, agent: str, payload: StrictModel, *, caller: str, user_id: str | None = None,
            on_run_id: Callable[[str], None] | None = None) -> RunOutcome:
        """Run one agent for one request and return its outcome.

        `caller` is the label the run is logged under; `user_id` is the Clerk user id of the person it
        belongs to, or None when a machine key called with nobody signed in.
        """
        ...

    def unavailable_reason(self, agent: str) -> str | None:
        """Why this deployment cannot run that agent at all, or None when it can.

        `/v1/agents` calls this so a caller is told before filling in a form, and `run` refuses on the
        very same answer. A runner that answered one thing here and did another in `run` would be the
        bug this method exists to prevent, so implement it by asking it inside `run` as well.
        """
        ...


class _SharedEmbedder:
    """One embedder shared by every run in this process, with every call into the model serialised.

    Serialised: the three `embed*` methods **and** `count_tokens`, which is how the one tokenizer is
    reached (the chunker asks the embedder to size text while another request may be embedding). Locking
    the embedding calls alone still let two threads into the shared model through `count_tokens`.

    Plain data (`dim`, `max_tokens`, `query_prefix`) is forwarded untouched, and an attribute the wrapped
    embedder does not have still raises `AttributeError`, so `hasattr(embedder, "embed_query")` keeps
    telling the truth -- retrieval branches on exactly that (contract: `QueryEmbedder`).
    """

    def __init__(self, inner: Any) -> None:
        self._inner = inner
        # Re-entrant: an inner method that reaches another locked name *through this wrapper* would
        # otherwise deadlock on itself. `LocalEmbedder` calls its own `count_tokens` directly on itself
        # and so never does, but one lock that cannot self-deadlock is the cheaper invariant to keep.
        self._lock = threading.RLock()

    def __getattr__(self, name: str) -> Any:
        target = getattr(self._inner, name)  # AttributeError propagates on purpose
        if name in _EMBED_METHODS and callable(target):
            def locked(*args: Any, **kwargs: Any) -> Any:
                with self._lock:
                    return target(*args, **kwargs)
            return locked
        return target


def _announcing_logger(inner_cls: type, announce: Callable[[str], None]) -> type:
    """A `StepLogger` subclass that reports the run id the moment something re-points it at a run row.

    Why this exists (review finding 6). Agents 1-4 create their own `runs` row *inside* the pipeline
    (contract 12.6), so this layer did not learn the run id until the pipeline returned. A run that
    timed out or crashed therefore left either no id for the caller (a 504 naming nothing) or an
    untagged row (`config.api_caller` never written, so `GET /v1/runs/{id}` 404s forever, by the
    owner's fail-closed decision of 2026-12-29). The run was permanently invisible.

    The one thing the pipeline hands this layer *before* it does any work is the logger it re-points
    at the row it just created (`pipeline._logger_for_run` assigns `logger.run_id`, immediately after
    `create_run` commits and before the first model call). Watching that single assignment is how the
    id arrives early enough to be useful, without changing a line of the pipeline or of `steplog`.

    Built as a subclass rather than a wrapper because the pipeline reads `logger.run_id` as a plain
    attribute and every other caller passes the logger to agent code that calls `log()` and `timed()`;
    a proxy would have to forward those faithfully for no gain. `announce` must not raise -- it is
    called from inside the pipeline's own call stack -- so the caller wraps its body.
    """

    class _AnnouncingStepLogger(inner_cls):  # type: ignore[misc,valid-type]
        """A step logger that calls `announce` with each new run id it is pointed at."""

        #: Class-level default, so `StepLogger.__init__`'s own `self.run_id = ...` has something to
        #: read before the instance exists. Announcing the placeholder id would be announcing a row
        #: that was never created, so the first assignment is deliberately skipped.
        _announced: str | None = None

        def __setattr__(self, name: str, value: Any) -> None:
            super().__setattr__(name, value)
            if name != "run_id":
                return
            new_id = str(value)
            if self._announced is None:
                super().__setattr__("_announced", new_id)  # the placeholder: recorded, not announced
                return
            if self._announced == new_id:
                return
            super().__setattr__("_announced", new_id)
            announce(new_id)

    return _AnnouncingStepLogger


def usage_from_steps(records: Sequence[Any], prices: Mapping[str, ModelPrice]) -> UsageSummary:
    """Sum the token usage the run's `llm` steps recorded, and estimate what it cost.

    The step log is the one place every agent reports its model calls the same way (the loop writes
    `meta["usage"]` and `meta["model"]` for each), so this works for all fourteen without any of them
    needing a usage field on its report.

    Each step is priced on its own tokens and the per-call costs are added with `math.fsum`, by
    `orchestrator.models.step_usage` -- the one implementation of that rule, shared with the specialist
    adapters so it cannot be right here and wrong there (ticket T15). `estimated_usd` is None, never zero,
    when a model that was used has no price on file.
    """
    from bioagents.orchestrator.models import step_usage

    counted = step_usage(records, prices)
    by_model = counted.by_model
    return UsageSummary(
        model_calls=counted.model_calls,
        input_tokens=sum(b.get("input_tokens", 0) for b in by_model.values()),
        output_tokens=sum(b.get("output_tokens", 0) for b in by_model.values()),
        cache_read_tokens=sum(b.get("cache_read_tokens", 0) for b in by_model.values()),
        cache_write_tokens=sum(b.get("cache_write_tokens", 0) for b in by_model.values()),
        by_model=by_model,
        estimated_usd=counted.cost_usd,
    )


class AgentRunner:
    """Runs one agent per request with the CLI's wiring, records the run, and reports what it spent.

    Every dependency is injectable so a test can build the whole API with a fake model and no network:

        AgentRunner(settings, llm_factory=lambda _s: FakeLLMClient(script),
                    conn_factory=fake_conn_factory, embedder_factory=lambda: FakeEmbedder())

    `http` is the process's `HttpClientPool` (ticket T8), normally opened and closed by the app's lifespan
    through `use_http_pool`. Without one, every request builds its own client for every source it touches
    and closes none of them -- see `use_http_pool`.
    """

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        cache_dir: Path | None = None,
        work_dir: Path | None = None,
        report_dir: Path | None = None,
        llm_factory: Callable[[Settings], Any] | None = None,
        conn_factory: Callable[[], Any] | None = None,
        embedder_factory: Callable[[], Any] | None = None,
        http: HttpClientPool | None = None,
        curate: bool = True,
    ) -> None:
        from bioagents.cli import Deps, _conn_factory, _embedder, _llm

        self._settings = settings if settings is not None else load_settings()
        root = Path(__file__).resolve().parents[3]
        self._deps = Deps(
            settings=self._settings,
            cache_dir=Path(cache_dir) if cache_dir else root / ".cache",
            work_dir=Path(work_dir) if work_dir else root / ".work",
            http=http,
        )
        self._report_dir = Path(report_dir) if report_dir else root / "reports"
        self._llm_factory = llm_factory if llm_factory is not None else _llm
        self._conn_factory = conn_factory if conn_factory is not None else _conn_factory(self._settings)
        self._embedder_factory = embedder_factory if embedder_factory is not None else (
            lambda: _embedder(self._settings)
        )
        self._curate = curate
        self._embedder: Any | None = None
        self._embedder_lock = threading.Lock()

    # ----------------------------------------------------------------- shared, lazily built dependencies

    @property
    def settings(self) -> Settings:
        """The settings every run is wired from."""
        return self._settings

    def embedder(self) -> Any:
        """The process-wide embedder, built on first use (loading the local model takes seconds)."""
        with self._embedder_lock:
            if self._embedder is None:
                self._embedder = _SharedEmbedder(self._embedder_factory())
            return self._embedder

    @contextmanager
    def use_http_pool(self, pool: HttpClientPool) -> Iterator[HttpClientPool]:
        """Serve every run of this block from one shared set of per-source HTTP clients (ticket T8).

        The API is one long-lived process, so without this each request built a fresh client for every
        source it touched and closed none of them: the `httpx` connection pools accumulated for the life of
        the server, and -- worse -- each client starts with an empty per-host clock, so every request got a
        free, unspaced call to every host it used (`docs/BENCHMARKS.md` section 7 measured 24 requests inside
        one second against a host this project promises about 3/s).

        The pool is installed for the length of the block and taken out again afterwards, so a run that
        starts after the owner has closed it builds its own clients rather than failing on a closed pool.
        Who owns the pool's lifetime: whoever opened it, which for the HTTP service is the app's lifespan.
        """
        previous = self._deps
        self._deps = replace(self._deps, http=pool)
        try:
            yield pool
        finally:
            self._deps = previous

    def _http_lease(self) -> AbstractContextManager[Any]:
        """Hold the shared HTTP clients open for the length of one run, or nothing when there is no pool.

        Mirrors `orchestrator.adapters._http_lease`: a close while a run is still making requests is
        deferred until the last lease is released, so one request can never close a client another request
        is using.
        """
        pool = self._deps.http
        return nullcontext(None) if pool is None else pool.lease()

    def _llm(self) -> Any:
        return self._llm_factory(self._settings)

    def _session(self) -> Any:
        from bioagents.retrieval.session import RetrievalSession

        return RetrievalSession()

    # --------------------------------------------------------------------------- the run, start to finish

    def run(self, agent: str, payload: StrictModel, *, caller: str, user_id: str | None = None,
            on_run_id: Callable[[str], None] | None = None) -> RunOutcome:
        """Run one agent and return its outcome: status, payload, usage and run id.

        Raises `AgentUnavailable` when this deployment is not configured for that agent, `RunNotRecorded`
        when agent 19 cannot get the run row its evidence ledger needs, and `KeyError` for an unknown
        agent name (the route's own validation should have caught that first).

        The run holds a lease on the process's HTTP clients from here to its last line, so a shutdown
        halfway through it closes them when it ends rather than underneath it.
        """
        if agent not in REQUEST_MODELS:
            raise KeyError(agent)
        self._check_available(agent)
        with self._http_lease():
            return self._run_checked(agent, payload, caller=caller, user_id=user_id,
                                     on_run_id=on_run_id)

    def _run_checked(self, agent: str, payload: StrictModel, *, caller: str, user_id: str | None,
                     on_run_id: Callable[[str], None] | None) -> RunOutcome:
        """One run of an agent this deployment can serve: run row, step log, curation and usage."""
        inputs = payload.model_dump(mode="json")

        if agent == "ask":
            # Agents 1-4 create and finish their own run row and curate inside the pipeline (contract 12.6),
            # so this layer only supplies the logger and reads the run id back off the result.
            return self._run_ask(payload, caller=caller, user_id=user_id, on_run_id=on_run_id)

        run_id = self._create_run_row(agent, inputs, caller, user_id)
        if run_id is None and agent == "report":
            # Agent 19's ledger entries reference this row; without it an empty report would read as
            # "nothing found" (the CLI stops here too, with `require_run`).
            raise RunNotRecorded("the run could not be recorded, so no report was started")
        if run_id is not None and on_run_id is not None:
            on_run_id(run_id)

        step_logger, memory, postgres = self._build_logger(run_id)
        status = "error"
        output: dict[str, Any] = {"status": "error", "message": "the agent did not return a report"}
        # The agent's own report, stored on the row once the row is finished. None while there is
        # none, so a run that crashed stores nothing rather than an empty report.
        report: dict[str, Any] | None = None
        try:
            result = _HANDLERS[agent](self, payload, step_logger)
            final_status = self._final_status(result)
            status = final_status
            output = {
                "status": getattr(result, "status", None),
                "findings": len(getattr(result, "findings", None) or []),
                "api_caller": caller,
            }
            output.update(self._charts(agent, result, step_logger))
            # "error" while curation runs, as the CLI does: a crash from here on can leave some findings
            # committed and others not, and the run row should say so rather than claim a clean finish.
            status = "error"
            output["curation"] = "interrupted"
            try:
                curation = self._curate_findings(agent, payload, result, run_id, step_logger, final_status)
            except Exception as exc:  # noqa: BLE001 - the write-back must never swallow the agent's answer
                _log.warning("curation failed for %s: %s", agent, type(exc).__name__)
                curation = "failed"
            if curation is None:
                output.pop("curation")
            else:
                output["curation"] = curation
            status = final_status
            report = _payload_of(result)
            return RunOutcome(
                agent=agent,
                status=str(getattr(result, "status", "error")),
                result=report,
                usage=usage_from_steps(memory.records, self._settings.model_prices_usd_per_mtok),
                run_id=run_id,
            )
        finally:
            if postgres is not None:
                postgres.close()
            if run_id is not None:
                self._finish_run_row(run_id, status, output)
                # Whatever happened -- a clean finish, a crash, or a timeout the caller gave up on --
                # what this run spent belongs on its row (migration 0008).
                self._record_cost(run_id, memory.records)
                # And the report itself, so a caller who did not wait for it can still read it.
                self._record_result(run_id, report)

    # ------------------------------------------------------------------------------------- charts

    def _charts(self, agent: str, result: Any, step_logger: Any) -> dict[str, Any]:
        """The run output's chart fields: `charts`, or `charts_excluded` saying why there are none.

        Rule (b) of review finding 12 lives here: **a chart may never be the reason a run fails.** The
        agent's answer is already in hand when this is called, and a spec builder is pure arithmetic over
        data the report carries -- but "pure" is a claim about code, not a guarantee, so a failure is
        caught, recorded in the run row and logged as a step, and the run returns its answer as if the
        chart had simply not been available. The exception's type is recorded, never its message: a
        builder reads report text, and a message quoting it could carry a quoted source into the row.
        """
        try:
            specs, reason = chart_specs(agent, result)
        except Exception as exc:  # noqa: BLE001 - rule (b): the run keeps its answer
            _log.warning("chart specs for %s could not be built: %s", agent, type(exc).__name__)
            failure = f"the chart specs could not be built ({type(exc).__name__})"
            try:
                step_logger.log("guard", "charts", {"agent": agent}, output={"outcome": "failed",
                                                                             "reason": failure})
            except Exception:  # noqa: BLE001 - a logger failure must not undo rule (b) either
                _log.warning("could not record the chart failure for %s as a step", agent)
            return {"charts_excluded": failure}
        if specs:
            step_logger.log("guard", "charts", {"agent": agent}, output={"outcome": "built",
                                                                         "specs": len(specs)})
            return {"charts": specs}
        step_logger.log("guard", "charts", {"agent": agent}, output={"outcome": "none",
                                                                     "reason": reason})
        return {"charts_excluded": reason}

    def _run_ask(self, payload: StrictModel, *, caller: str, user_id: str | None,
                 on_run_id: Callable[[str], None] | None) -> RunOutcome:
        """Agents 1-4 through the pipeline, which owns its own run row and curation."""
        from bioagents.literature.ncbi import NCBIClient

        email = self._settings.ncbi_email
        # `_check_available` has already said so; never let an unusable contact reach NCBI. The same
        # predicate as the gate, so this backstop cannot come to accept an address the gate refuses.
        if not NCBI_CONTACT.configured(self._settings):
            raise AgentUnavailable(NCBI_CONTACT.requirement)
        # The run id, tagged with its caller as soon as the pipeline's row exists and before the run
        # does any work -- not after it finishes. A run that then times out or crashes is still a
        # readable, correctly-scoped record rather than nothing at all (review finding 6).
        seen: dict[str, str] = {}

        def announce(run_id: str) -> None:
            """Tag the pipeline's brand-new row with this caller and publish its id. Never raises."""
            try:
                seen["run_id"] = run_id
                # Still fail-closed: a failed tag leaves the run unreadable rather than public.
                self._tag_run_caller(run_id, caller, user_id)
                if on_run_id is not None:
                    on_run_id(run_id)
            except Exception as exc:  # noqa: BLE001 - this runs inside the pipeline; never break the run
                _log.warning("could not publish the ask run id (%s)", type(exc).__name__)

        # A placeholder id carrying the Postgres sink: the pipeline re-points the logger at the run row it
        # creates, and keeps the sinks, so the steps land on that row (as `cli.cmd_ask` does).
        step_logger, memory, postgres = self._build_logger(None, to_postgres=True, announce=announce)
        try:
            result = self._ask_pipeline(payload, step_logger, NCBIClient(email))
        finally:
            if postgres is not None:
                postgres.close()
            # Whatever happened -- a clean finish, a crash, or a timeout the caller has already given up
            # on -- the spend this run's own step log recorded belongs on its row (migration 0008).
            if seen.get("run_id"):
                self._record_cost(seen["run_id"], memory.records)
        run_id = getattr(result, "run_id", None)
        # Normally `announce` has already done both of these from inside the pipeline; this covers the
        # case where the logger was never re-pointed (the placeholder id happened to be the run's own,
        # or a future pipeline stops re-pointing) rather than trusting that it was.
        if run_id is not None and seen.get("run_id") != str(run_id):
            announce(str(run_id))
            self._record_cost(str(run_id), memory.records)  # the `finally` above had no id to write to
        report = _payload_of(result)
        # The pipeline has already finished its own row with its own summary; this adds the report to
        # it, so a caller who submitted without waiting reads the same answer back.
        if run_id is not None:
            self._record_result(str(run_id), report)
        _log.info("ask run %s finished for caller %s with status %s", run_id, caller,
                  getattr(result, "status", None))
        return RunOutcome(
            agent="ask",
            status=str(getattr(result, "status", "error")),
            result=report,
            usage=usage_from_steps(memory.records, self._settings.model_prices_usd_per_mtok),
            run_id=str(run_id) if run_id is not None else None,
        )

    def _ask_pipeline(self, payload: Any, step_logger: Any, ncbi: Any) -> Any:
        from bioagents.agents.pipeline import ask

        return ask(
            self._llm(), self._conn_factory, ncbi, self.embedder(), payload.question,
            settings=self._settings, gene=payload.gene, ingest_if_thin=payload.ingest, logger=step_logger,
        )

    # ------------------------------------------------------------------------------- availability checks

    def unavailable_reason(self, agent: str) -> str | None:
        """Why this deployment cannot run `agent`, or None when it can (see the module's `CAPABILITIES`).

        This is what `/v1/agents` reports and what `run` refuses on, so the two cannot disagree.
        """
        return unavailable_reason(agent, self._settings)  # the module function above, not this method

    def _check_available(self, agent: str) -> None:
        """Refuse before any run row or model call when this deployment cannot run the agent at all."""
        reason = self.unavailable_reason(agent)
        if reason is not None:
            raise AgentUnavailable(reason)

    # ---------------------------------------------------------------------------- run rows and step logs

    def _build_logger(self, run_id: str | None, *, to_postgres: bool | None = None,
                      announce: Callable[[str], None] | None = None) -> tuple[Any, Any, Any]:
        """A StepLogger writing to memory (for the usage total) and to Postgres when the run has a row.

        Mirrors `cli._build_logger`, minus the `--log-file` sink: a server has no per-run file to write to,
        and its steps belong in `run_steps` where `/v1/runs/{run_id}` can read them back. `to_postgres`
        overrides the default for agents 1-4, whose logger carries the sink under a placeholder id until
        the pipeline re-points it at the run row it creates itself.

        `announce` makes that re-pointing observable: it is called with the real run id the moment the
        pipeline writes it, which is how a lost agent 1-4 run stays findable (see `_announcing_logger`).
        """
        from bioagents.steplog import MemorySink, PostgresSink, StepLogger

        if to_postgres is None:
            to_postgres = run_id is not None
        memory = MemorySink()
        sinks: list[Any] = [memory]
        postgres = PostgresSink(self._conn_factory) if to_postgres else None
        if postgres is not None:
            sinks.append(postgres)
        logger_cls = StepLogger if announce is None else _announcing_logger(StepLogger, announce)
        return logger_cls(run_id=run_id or str(uuid.uuid4()), sinks=sinks), memory, postgres

    def _create_run_row(self, agent: str, inputs: dict[str, Any], caller: str,
                        user_id: str | None = None) -> str | None:
        """Create the `runs` row and return its id, or None when the database cannot record it.

        The row's `config` carries `api_caller`, the name of the key that asked for the run. That is the
        record `/v1/runs/{run_id}` scopes on, so a run is only ever readable by the caller that started
        it (see `app.read_run` and `_tag_run_caller`).

        A run that cannot be recorded still runs (the agent decides for itself whether it needs the
        database), exactly as the CLI does -- it is then not readable over the API, because a run with
        no recorded caller belongs to nobody. Only the exception's type is logged: a driver message can
        carry the DSN, and so the Postgres password.
        """
        from bioagents.steplog import create_run

        try:
            conn = self._conn_factory()
            try:
                return create_run(conn, agent, self._settings.agent_model,
                                  {"entry": "api", "api_caller": caller}, inputs, user_id=user_id)
            finally:
                _close_quietly(conn)
        except Exception as exc:  # noqa: BLE001 - reported by type; the run goes on unrecorded
            _log.warning("the %s run could not be recorded (%s); its steps are not stored and nothing is "
                         "curated", agent, type(exc).__name__)
            return None

    def _tag_run_caller(self, run_id: str, caller: str, user_id: str | None = None) -> None:
        """Record on an existing `runs` row which API key started it, for `/v1/runs/{run_id}`'s scoping.

        `GET /v1/runs/{run_id}` shows a run only to the key named in `config.api_caller`, and for every
        agent but 1-4 that name is written when `_create_run_row` creates the row. Agents 1-4 create
        their own row inside the pipeline (contract 12.6), which knows nothing about API callers, so the
        name is merged into that row's config here instead -- once, after the pipeline has finished with
        it. The caller name is a label from the key store (letters, digits, `.`, `_`, `-`), never a key.

        A tag that cannot be written leaves the run unreadable over the API rather than readable by
        everyone, which is the direction to fail in. It is reported by exception type: a driver message
        can carry the DSN, and so the Postgres password.
        """
        from psycopg.types.json import Jsonb

        try:
            conn = self._conn_factory()
            try:
                with conn.cursor() as cur:
                    cur.execute("UPDATE runs SET config = config || %s, user_id = %s WHERE id = %s::uuid",
                                (Jsonb({"entry": "api", "api_caller": caller}), user_id, run_id))
                conn.commit()
            finally:
                _close_quietly(conn)
        except Exception as exc:  # noqa: BLE001 - the run itself is done; only its readability is at stake
            _log.warning("could not record the API caller on run %s (%s); it will not be readable at "
                         "/v1/runs/%s", run_id, type(exc).__name__, run_id)

    def _record_cost(self, run_id: str, records: Sequence[Any]) -> None:
        """Write migration 0008's five columns on the run row, from this run's own step log.

        The numbers are not computed here: `usage_from_steps` calls `orchestrator.models.step_usage`,
        which prices **each model call on its own prompt** (contract 20.2's tiering rule), so the API's
        cost accounting and agent 19's budget read the same arithmetic.

        `cost_usd` is left NULL when the estimate is None -- a model that was used has no price on file.
        Migration 0008's own comment says why: a zero would read as "this run was free", which is not
        what is known. The four token counts are facts the step log recorded and are written either way.

        Its own connection and its own transaction, run **after** `finish_run` has committed, because a
        deployment whose database has not had 0008 applied must get a logged warning and a finished run
        row, not a finish rolled back by an unknown column. Reported by exception type only: a driver
        message can carry the DSN, and so the Postgres password.
        """
        try:
            usage = usage_from_steps(records, self._settings.model_prices_usd_per_mtok)
            conn = self._conn_factory()
            try:
                with conn.cursor() as cur:
                    cur.execute(_COST_SQL, (usage.estimated_usd, usage.input_tokens, usage.output_tokens,
                                            usage.cache_read_tokens, usage.cache_write_tokens, run_id))
                conn.commit()
            finally:
                _close_quietly(conn)
        except Exception as exc:  # noqa: BLE001 - accounting must never cost a caller its result
            _log.warning("could not record what run %s spent (%s); migration 0008 may not be applied",
                         run_id, type(exc).__name__)

    def _record_result(self, run_id: str, payload: dict[str, Any] | None) -> None:
        """Store the agent's own JSON report on the run row, so the answer outlives the request.

        A caller that submitted without waiting never receives the report over HTTP: by the time the
        agent finishes, its request has long been answered with the run id. `GET /v1/runs/{run_id}`
        reads the row back, so the report has to be on the row for that to be the same answer rather
        than a summary of it.

        Its own connection and its own transaction, run after the row has been finished, for the same
        reason `_record_cost` is: a database that cannot take this must leave a finished run row
        behind and a logged warning, not a rolled-back finish. Reported by exception type only -- a
        driver message can carry the DSN, and so the Postgres password.
        """
        if payload is None:
            return
        from psycopg.types.json import Jsonb

        from bioagents.steplog import redact_default

        try:
            conn = self._conn_factory()
            try:
                with conn.cursor() as cur:
                    cur.execute(_RESULT_SQL, (Jsonb({"result": redact_default(payload)}), run_id))
                conn.commit()
            finally:
                _close_quietly(conn)
        except Exception as exc:  # noqa: BLE001 - the answer is already in hand; do not lose it
            _log.warning("could not store the report of run %s (%s); it will not be readable at "
                         "/v1/runs/%s", run_id, type(exc).__name__, run_id)

    def _finish_run_row(self, run_id: str, status: str, output: dict[str, Any]) -> None:
        """Finish the `runs` row on a fresh connection; a failure is logged by type, never raised over the result."""
        from bioagents.steplog import finish_run

        try:
            conn = self._conn_factory()
            try:
                finish_run(conn, run_id, status, output)  # type: ignore[arg-type]
            finally:
                _close_quietly(conn)
        except Exception as exc:  # noqa: BLE001 - the agent's result is already in hand; do not lose it
            _log.warning("could not finish run %s: %s", run_id, type(exc).__name__)

    def _final_status(self, result: Any) -> str:
        """The `runs` row's final status, decided by the CLI's own classification (one source of truth)."""
        from bioagents.cli import _final_run_status

        return _final_run_status(result)

    # ------------------------------------------------------------------------------------- curation

    def _curate_findings(self, agent: str, payload: Any, result: Any, run_id: str | None, step_logger: Any,
                         final_status: str) -> Any:
        """Hand the report's findings to agent 4 under the same gates the CLI applies, and return the summary.

        Nothing is curated unless the run ended `ok` and has a run row, and for agents 6 and 10 unless HGNC
        and UniProt agree that each measured protein belongs to the gene the finding is filed under. A
        curation failure is reported in the run row, never raised over the agent's result.
        """
        from bioagents.cli import check_gene_protein_pairs, curate_findings

        findings = getattr(result, "findings", None)
        if not findings:
            return None  # agents 1, 14, 17-19 emit none by design, and an empty list has nothing to file
        if not self._curate:
            return "skipped (curation off)"
        if final_status != "ok":
            step_logger.log("guard", "curate", {"findings": len(findings)},
                            output={"outcome": "skipped", "reason": f"the run ended {final_status}, not ok"})
            return f"skipped (status {final_status})"
        if run_id is None:
            return "skipped (no run row)"

        identity_http = self._identity_http  # a factory: the HGNC/UniProt client is built only if needed
        protein_of = _PROTEIN_OF.get(agent)
        pair_dropped = 0
        if protein_of is not None:
            checked = check_gene_protein_pairs(findings, protein_of(payload), identity_http, step_logger)
            if isinstance(checked, str):
                _log.warning("curation skipped for %s: %s", agent, checked)
                return "skipped (gene/protein pair unchecked)"
            findings, dropped = checked
            pair_dropped = len(dropped)
            if not findings:
                return "skipped (no finding passed the gene/protein pair check)"
        curation = curate_findings(self._conn_factory, self.embedder(), findings, step_logger,
                                   identity_http=identity_http)
        if curation is None:
            return "failed"
        summary: dict[str, Any] = {
            "accepted": len(curation.accepted),
            "rejected": [reason for _, reason in curation.rejected],
            "edges": curation.edges,
            "chunks": curation.chunks,
        }
        if protein_of is not None:
            summary["pair_dropped"] = pair_dropped
        return summary

    def _identity_http(self) -> Any:
        from bioagents.cli import _identity_http

        return _identity_http(self._deps)

    # ---------------------------------------------------------------------------- per-agent HTTP clients
    #
    # One method per agent, each wiring exactly what `bioagents.cli`'s matching subcommand wires. The
    # clients are not interchangeable: each carries its own host allow-list, rate limit and cache, and
    # handing an agent the wrong one surfaces as "the source could not be read" rather than as a mistake.

    def _cache(self, name: str) -> Any:
        from bioagents.cli import _http_cache

        return _http_cache(self._deps, name)

    def _genomics_http(self, name: str = "genomics") -> Any:
        from bioagents.cli import _genomics_http

        return _genomics_http(self._deps, name)

    def _structure_http(self) -> Any:
        from bioagents.cli import _structure_http

        return _structure_http(self._deps)

    def _agent_variant(self, payload: Any, step_logger: Any) -> Any:
        from bioagents.agents.variant_interpreter import interpret_variant
        from bioagents.variants.gnomad import gnomad_http_client
        from bioagents.variants.normalise import variant_http_client

        return interpret_variant(
            self._llm(), self._conn_factory, self.embedder(),
            variant_http_client(self._settings, self._cache("variants")),
            gnomad_http_client(self._settings, self._cache("gnomad")),
            payload.query, settings=self._settings, session=self._session(), logger=step_logger,
            structure_http=self._structure_http(),
        )

    def _agent_transcripts(self, payload: Any, step_logger: Any) -> Any:
        from bioagents.agents.transcript_analyst import analyse_transcripts
        from bioagents.transcripts.ensembl import make_transcripts_client

        return analyse_transcripts(
            self._llm(), self._conn_factory, self.embedder(),
            make_transcripts_client(self._deps.cache_dir / "transcripts_http"),
            self._identity_http(), payload.question, gene=payload.gene, settings=self._settings,
            session=self._session(), cache_dir=self._deps.cache_dir / "transcripts",
            structure_http=self._structure_http(), logger=step_logger,
        )

    def _agent_singlecell(self, payload: Any, step_logger: Any) -> Any:
        from bioagents.agents.singlecell_analyst import analyse_single_cell
        from bioagents.singlecell.catalogue import make_cellxgene_client

        return analyse_single_cell(
            self._llm(), self._conn_factory, self.embedder(), self._genomics_http(),
            make_cellxgene_client(self._deps.cache_dir / "cellxgene"), payload.query,
            settings=self._settings, session=self._session(),
            cache_dir=self._deps.cache_dir / "singlecell", logger=step_logger,
        )

    def _agent_genomics(self, payload: Any, step_logger: Any) -> Any:
        from bioagents.agents.genomic_analyst import analyse_genomics

        def confirm(proposal: Any) -> str | None:
            """The human confirmation step (contract 13.1): without a name, no statistics run."""
            if not payload.confirm_as:
                return None
            _log.info("group split %s confirmed as %r over the API",
                      getattr(proposal, "proposal_id", "?"), payload.confirm_as)
            return str(payload.confirm_as)

        return analyse_genomics(
            self._llm(), self._conn_factory, self.embedder(), self._genomics_http(), payload.question,
            gene=payload.gene, settings=self._settings, session=self._session(),
            cache_dir=self._deps.cache_dir / "genomics", confirm=confirm, logger=step_logger,
        )

    def _agent_structure(self, payload: Any, step_logger: Any) -> Any:
        from bioagents.agents.structure_validator import validate_structural_claim

        return validate_structural_claim(
            self._llm(), self._conn_factory, self.embedder(), self._structure_http(), payload.question,
            settings=self._settings, session=self._session(),
            cache_dir=self._deps.cache_dir / "structure", sites=tuple(payload.sites),
            hgnc_id=payload.hgnc_id, logger=step_logger,
        )

    def _agent_dock(self, payload: Any, step_logger: Any) -> Any:
        from bioagents.agents.docking_agent import run_docking_screen
        from bioagents.compounds.chembl import compounds_http_client

        return run_docking_screen(
            self._llm(), self._conn_factory, self.embedder(), self._structure_http(),
            compounds_http_client(self._settings, cache=self._cache("chembl")), payload.query,
            settings=self._settings, session=self._session(), work_dir=self._deps.work_dir / "docking",
            library=tuple(payload.smiles), hgnc_id=payload.hgnc_id, uniprot_id=payload.uniprot_id,
            logger=step_logger,
        )

    def _agent_compound(self, payload: Any, step_logger: Any) -> Any:
        from bioagents.agents.medchem import analyse_compound
        from bioagents.compounds.chembl import compounds_http_client

        return analyse_compound(
            self._llm(), self._conn_factory, self.embedder(),
            compounds_http_client(self._settings, cache=self._cache("chembl")), payload.request,
            settings=self._settings, session=self._session(), gene_hgnc_id=payload.hgnc_id,
            gene_uniprot_id=payload.uniprot_id, identity_http=self._identity_http(), logger=step_logger,
        )

    def _agent_targets(self, payload: Any, step_logger: Any) -> Any:
        from bioagents.agents.target_prioritiser import prioritise_targets
        from bioagents.compounds.chembl import compounds_http_client
        from bioagents.targets.opentargets import opentargets_http_client

        return prioritise_targets(
            self._llm(), self._conn_factory, self.embedder(),
            opentargets_http_client(cache=self._cache("opentargets")), self._identity_http(), payload.query,
            settings=self._settings, session=self._session(), logger=step_logger,
            chembl_http=compounds_http_client(self._settings, cache=self._cache("chembl")),
        )

    def _agent_pathways(self, payload: Any, step_logger: Any) -> Any:
        from bioagents.agents.pathway_analyst import analyse_pathways
        from bioagents.pathways.enrich import reactome_analysis_client
        from bioagents.pathways.string_db import string_http_client

        return analyse_pathways(
            self._llm(), self._conn_factory, self.embedder(),
            reactome_analysis_client(cache=self._cache("reactome")),
            string_http_client(cache=self._cache("string")), self._identity_http(), payload.query,
            settings=self._settings, session=self._session(), logger=step_logger,
        )

    def _agent_trials(self, payload: Any, step_logger: Any) -> Any:
        from bioagents.agents.trials_analyst import analyse_trials
        from bioagents.trials.ctgov import ctgov_http_client

        return analyse_trials(
            self._llm(), self._conn_factory, self.embedder(),
            ctgov_http_client(cache=self._cache("ctgov")), payload.question,
            settings=self._settings, session=self._session(), logger=step_logger,
        )

    def _agent_design(self, payload: Any, step_logger: Any) -> Any:
        from bioagents.agents.experiment_designer import design_experiment

        return design_experiment(
            self._llm(), self._conn_factory, self.embedder(), payload.question, gene=payload.gene,
            settings=self._settings, session=self._session(), logger=step_logger,
        )

    def _agent_critique(self, payload: Any, step_logger: Any) -> Any:
        from bioagents.agents.hypothesis_critic import critique

        return critique(
            self._llm(), self._conn_factory, self.embedder(), payload.claim, settings=self._settings,
            session=self._session(), logger=step_logger,
            critic_http=None,  # agent 18 builds its Crossref + Europe PMC client from settings
        )

    def _agent_report(self, payload: Any, step_logger: Any) -> Any:
        from bioagents.agents.orchestrator import write_report
        from bioagents.orchestrator.adapters import make_env

        env = make_env(self._deps, step_logger, llm=self._llm(), conn_factory=self._conn_factory,
                       embedder=self.embedder())
        return write_report(payload.question, env=env, settings=self._settings, logger=step_logger,
                            out_dir=self._report_dir)


def _close_quietly(conn: Any) -> None:
    """Close a connection; failing to close must not undo work that already committed."""
    try:
        conn.close()
    except Exception as exc:  # noqa: BLE001 - the type only, so the DSN cannot leak
        _log.warning("closing a database connection failed: %s", type(exc).__name__)


def _payload_of(result: Any) -> dict[str, Any] | None:
    """The agent's report as JSON-ready dicts: exactly what `--json` prints, with nothing added or renamed."""
    if result is None:
        return None
    dump = result.model_dump(mode="json") if hasattr(result, "model_dump") else result
    return dump if isinstance(dump, dict) else {"value": dump}


# ------------------------------------------------------------------------------------- chart specs
#
# `src/bioagents/viz/` builds neutral, JSON-serialisable chart specs from what an agent's report already
# carries. Until this, nothing called it (review finding 12). Two rules decide everything below.
#
# (a) **Never invent data.** Every spec is built by a `viz` builder from a structure the report itself
#     holds -- a ranking, an enrichment, a landscape, a single-cell result -- and nothing is passed to a
#     builder that the agent did not measure. An agent whose report carries no chartable numbers gets no
#     chart and a recorded *reason*, because an empty axis reads as zero. The within-chart version of the
#     same rule is already the viz layer's: it excludes a row it cannot honestly plot and says why.
# (b) **A chart may never fail a run.** `AgentRunner._charts` catches everything and records the failure.

#: Why an agent that produced a real result still has no chart. Not an error: most agents return checked
#: sentences and citations, which no axis can carry. Where `bioagents.viz` does build a figure for the
#: subject, the sentence says so rather than claiming none is possible.
_NO_CHART_REASON: Final[dict[str, str]] = {
    "ask": (
        "this run records the answer and its citations; the publications-per-year figure is drawn by "
        "the figures command"
    ),
    "variant": (
        "this run records one variant's evidence; the lollipop figure is drawn by the figures command"
    ),
    "transcripts": "a transcript report carries checked statements, not a numeric series",
    "genomics": (
        "a GenomicReport carries checked statements and findings, not the per-gene numbers a volcano "
        "plot needs (see the module docstring of bioagents.viz)"
    ),
    "structure": (
        "this run records the verdict and its confidence; the structure view is drawn by the figures "
        "command"
    ),
    "compound": "a medchem report carries per-property statements, not a series",
    "design": "an experiment proposal carries a calculation trace, not a series",
    "critique": "a critique carries verdicts and citation checks, not a series",
    "report": "a written report carries traced sentences; its specialists' own runs carry the charts",
}

#: Agents whose report holds a list of chartable results: the field to read, the builder to call, and
#: the sentence to record when the list is empty. Agent 10 is not here -- its spec is built from the
#: whole `DockingReport`, which merges single docks and screens itself.
_CHART_COLLECTIONS: Final[dict[str, tuple[str, str, str]]] = {
    "targets": ("rankings", "target_evidence_spec", "the run ranked no target"),
    "pathways": ("enrichments", "pathway_enrichment_spec", "the run produced no enrichment result"),
    "trials": ("landscapes", "trials_landscape_spec", "the run built no registry landscape"),
    "singlecell": ("results", "", "the run returned no single-cell result"),
}

# Every agent is either charted or carries a recorded reason; a new agent must be classified here rather
# than silently charting nothing. Checked at import, like `_HANDLERS` below.
assert set(_NO_CHART_REASON) | set(_CHART_COLLECTIONS) | {"dock"} == set(REQUEST_MODELS), (
    "every agent needs either a chart builder or a recorded reason for having none"
)


def _volcano_input(view: Mapping[str, Any]) -> dict[str, Any]:
    """Agent 9's pseudobulk DE result in the shape `volcano_spec` reads, with nothing added.

    The DE rows live in the result view's own `summary.genes`, while the dataset and the evidence tier
    sit at the top of the view. Both come from the same report entry: this copies the two labels down
    beside the rows so the caption can name them, and invents nothing.
    """
    summary = view.get("summary")
    merged = dict(summary) if isinstance(summary, Mapping) else {}
    for key in ("evidence_tier", "dataset_id", "derived_from"):
        if view.get(key) is not None and key not in merged:
            merged[key] = view[key]
    return merged


def _singlecell_specs(results: Sequence[Any]) -> list[Any]:
    """One spec per agent 9 result, chosen by the tool that produced it -- never by guesswork.

    `gene_by_celltype` gives a bar per author cell type; `sc_pseudobulk_de` gives a volcano of its own
    DE rows. A result from any other tool is skipped rather than handed to a builder that would read it
    as empty and draw a "no data" panel under a title it did not earn.
    """
    from bioagents.viz.data import cell_type_expression_spec, volcano_spec

    specs: list[Any] = []
    for result in results:
        view = result if isinstance(result, Mapping) else getattr(result, "__dict__", {})
        tool = str(view.get("tool", ""))
        if tool == "gene_by_celltype":
            specs.append(cell_type_expression_spec(view))
        elif tool == "sc_pseudobulk_de":
            specs.append(volcano_spec(_volcano_input(view)))
    return specs


def chart_specs(agent: str, result: Any) -> tuple[list[dict[str, Any]], str]:
    """The chart specs for what this run actually produced, and why there are none when there are none.

    Returns `(specs, reason)`: exactly one of the two is ever non-empty. `specs` are
    `ChartSpec.model_dump(mode="json")` dicts, ready to be stored on the run row and drawn by a UI.
    """
    from bioagents.viz import data as viz

    if agent == "dock":
        if not (getattr(result, "scores", None) or getattr(result, "screens", None)):
            return [], "the run docked nothing, so there is no score to plot"
        specs = [viz.docking_score_spec(result)]
    elif agent in _CHART_COLLECTIONS:
        field, builder_name, when_empty = _CHART_COLLECTIONS[agent]
        items = list(getattr(result, field, None) or [])
        if not items:
            return [], when_empty
        items = items[:MAX_CHART_SPECS]
        specs = (_singlecell_specs(items) if not builder_name
                 else [getattr(viz, builder_name)(item) for item in items])
        if not specs:  # agent 9 returned results, but none from a tool with a chart
            return [], "no result in this run came from a tool this layer charts"
    else:
        return [], _NO_CHART_REASON[agent]
    return [spec.model_dump(mode="json") for spec in specs[:MAX_CHART_SPECS]], ""


def _structure_protein(_payload: Any) -> Callable[[Any], str | None]:
    """Agent 6: the accession each verdict actually measured, read off the finding's own payload."""
    from bioagents.cli import structure_finding_protein

    return structure_finding_protein


def _dock_protein(payload: Any) -> Callable[[Any], str | None]:
    """Agent 10: every score is filed for the protein the request named, as the CLI does."""
    accession = getattr(payload, "uniprot_id", None)
    return lambda _finding: accession


# Agents whose findings name a protein as well as a gene: their (HGNC id, accession) pair is verified
# with HGNC and UniProt before anything is curated (contract 16.14, and the CLI's own `protein_of`).
_PROTEIN_OF: dict[str, Callable[[Any], Callable[[Any], str | None]]] = {
    "structure": _structure_protein,
    "dock": _dock_protein,
}

_HANDLERS: dict[str, Callable[[AgentRunner, Any, Any], Any]] = {
    "variant": AgentRunner._agent_variant,
    "transcripts": AgentRunner._agent_transcripts,
    "singlecell": AgentRunner._agent_singlecell,
    "genomics": AgentRunner._agent_genomics,
    "structure": AgentRunner._agent_structure,
    "dock": AgentRunner._agent_dock,
    "compound": AgentRunner._agent_compound,
    "targets": AgentRunner._agent_targets,
    "pathways": AgentRunner._agent_pathways,
    "trials": AgentRunner._agent_trials,
    "design": AgentRunner._agent_design,
    "critique": AgentRunner._agent_critique,
    "report": AgentRunner._agent_report,
}
# `ask` is handled separately (the pipeline owns its run row), so the two together must cover every agent.
assert set(_HANDLERS) | {"ask"} == set(REQUEST_MODELS), "every agent needs a handler here"


__all__ = [
    "CAPABILITIES",
    "MAX_CHART_SPECS",
    "NCBI_CONTACT",
    "VINA_BINARY",
    "AgentRunner",
    "AgentUnavailable",
    "Capability",
    "RunNotRecorded",
    "RunOutcome",
    "Runner",
    "chart_specs",
    "unavailable_reason",
    "usage_from_steps",
]
