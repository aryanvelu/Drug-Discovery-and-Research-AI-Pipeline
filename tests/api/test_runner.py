"""`AgentRunner` itself: the availability gate, the run row, the step log, the cost columns, the charts.

Review finding 14: 808 lines of `src/bioagents/api/runner.py` had no test of their own. Findings 1 and 6
both lived in this file precisely because nothing executed it -- the API suite tested the layers *in
front* of the runner with a `FakeRunner`, so the runner's own wiring, bookkeeping and refusals were
never run by anything but a live request.

How the runs here are real, and what is faked
---------------------------------------------
Every run goes through the real `AgentRunner.run`: the real capability gate, the real
`steplog.create_run` / `finish_run` SQL, the real `usage_from_steps` pricing and -- for the happy path
-- the real agent 17 entry point, registry and tools, driven by a scripted `FakeLLMClient`. Agent 17 is
the one agent whose wiring needs no HTTP client at all, which is what makes an end-to-end run possible
with no network.

Faked: the model (`FakeLLMClient`, scripted, from `bioagents.llm.fake` -- never the real API), the
embedder (`FakeEmbedder`), retrieval (`hybrid_search` monkeypatched, as agent 17's own suite does) and
the database (`FakeConnection` from `tests/retrieval/helpers.py`, which records every statement and
parameter set so the tests can read back exactly what the runner wrote).

The chart tests in `TestChartSpecs` deliberately feed `chart_specs` the viz package's **own** canonical
samples (`tests/viz/samples.py`), so this file pins the *routing* -- which builder is handed which part
of which agent's report -- and does not restate what `tests/viz/test_data_honesty.py` already proves
about each builder's honesty.
"""
from __future__ import annotations

import threading
from collections.abc import Callable, Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from fastapi.testclient import TestClient

import bioagents.retrieval.tools as retrieval_tools
from bioagents.agents.docking_agent import DockingReport
from bioagents.agents.pathway_analyst import PathwayAnalysisReport
from bioagents.agents.singlecell_analyst import SingleCellReport
from bioagents.api import runner as runner_module
from bioagents.api.ratelimit import RateLimits
from bioagents.api.runner import (
    CAPABILITIES,
    NCBI_CONTACT,
    VINA_BINARY,
    AgentRunner,
    AgentUnavailable,
    chart_specs,
    unavailable_reason,
    usage_from_steps,
)
from bioagents.api.schemas import REQUEST_MODELS, DesignRequest, TargetsRequest
from bioagents.config import Settings
from bioagents.llm.fake import FakeLLMClient
from bioagents.retrieval.embedder import FakeEmbedder
from tests.agents.test_experiment_designer import (
    QUESTION,
    literature_chunk,
    literature_script,
)
from tests.api.helpers import AUTH, CALLER, FakeRunner, RUN_ID, build_app, payload_for
from tests.retrieval.helpers import FakeConnectionFactory, make_row
from tests.viz import samples as viz_samples

# A contact address of exactly the shape `literature.ncbi.NCBIClient` demands, so the NCBI capability is
# met and agents 1-4 are not gated. Not a real mailbox: nothing here reaches the network.
CONTACT = "tests@example.org"

# Generous on purpose: these tests are about the runner, not the bucket (that is `test_ratelimit.py`).
UNMETERED_ENOUGH = RateLimits(requests_per_minute=1000, max_concurrent_runs=4)


# --------------------------------------------------------------------------------- the run harness


def _chunk_responder(chunks: Sequence[Any]) -> Callable[[str, Any], list[dict[str, Any]]]:
    """Answer agent 17's `get_chunk` reads; every other statement (the `runs` writes) answers no rows."""
    by_id = {c.chunk_id: c for c in chunks}

    def respond(sql: str, params: Any) -> list[dict[str, Any]]:
        if isinstance(params, dict) and params.get("chunk_id") in by_id:
            chunk = by_id[params["chunk_id"]]
            return [make_row(chunk.chunk_id, text=chunk.text, section=chunk.section, score=0.0)]
        return []

    return respond


def _refusing_factory(fragment: str, chunks: Sequence[Any]) -> Any:
    """A connection factory that refuses one *kind* of statement and answers every other normally.

    "The database is down" and "this one statement cannot be run" are different failures with
    different correct behaviours, and a factory that fails outright cannot tell them apart: it also
    breaks the agent's own retrieval, which is a real failure and not the one under test.
    """
    import psycopg

    class Refusing(FakeConnectionFactory):
        def __call__(self) -> Any:
            conn = super().__call__()
            make_cursor = conn.cursor

            def cursor() -> Any:
                cur = make_cursor()
                inner = cur.execute

                def execute(sql: str, params: Any = None) -> None:
                    if fragment in sql:
                        raise psycopg.errors.UndefinedColumn(f"this database refuses {fragment!r}")
                    inner(sql, params)

                cur.execute = execute  # type: ignore[method-assign]
                return cur

            conn.cursor = cursor  # type: ignore[method-assign]
            return conn

    return Refusing(_chunk_responder(chunks))


class Harness:
    """One `AgentRunner` over a scripted model, canned retrieval and a recording fake database."""

    def __init__(
        self,
        monkeypatch: pytest.MonkeyPatch,
        script: Sequence[Any] | None = None,
        *,
        settings: Settings | None = None,
        llm_factory: Callable[[Settings], Any] | None = None,
        conn_factory: Any | None = None,
        tmp_path: Path | None = None,
    ) -> None:
        chunks = [literature_chunk()]

        def fake_hybrid_search(conn: Any, embedder: Any, query: str, **kwargs: Any) -> list[Any]:
            embedder.embed([query])  # a failing embedder fails the search, as in production
            return [c.model_copy() for c in chunks]

        monkeypatch.setattr(retrieval_tools, "hybrid_search", fake_hybrid_search)
        self.fake = FakeLLMClient(list(script or []))
        self.factory = conn_factory if conn_factory is not None else FakeConnectionFactory(
            _chunk_responder(chunks)
        )
        self.run_ids: list[str] = []
        self.runner = AgentRunner(
            settings if settings is not None else Settings(ncbi_email=CONTACT),
            llm_factory=llm_factory if llm_factory is not None else (lambda _s: self.fake),
            conn_factory=self.factory,
            embedder_factory=FakeEmbedder,
            curate=False,  # agent 4 is not this file's subject; `_curate_findings` has its own gate tests
            cache_dir=tmp_path,
            work_dir=tmp_path,
            report_dir=tmp_path,
        )

    def run_design(self, question: str = QUESTION) -> Any:
        """One agent 17 run through the real `AgentRunner.run`, recording every published run id."""
        return self.runner.run("design", DesignRequest(question=question), caller=CALLER,
                               on_run_id=self.run_ids.append)

    # ------------------------------------------------------------------ reading back what was written

    @property
    def statements(self) -> list[str]:
        """Every SQL statement the runner executed, across all of its connections, in order."""
        return [sql for conn in self.factory.connections for sql, _ in conn.executed]

    def params_for(self, fragment: str) -> list[Any]:
        """The parameter sets of every statement containing `fragment`."""
        return [params for conn in self.factory.connections for sql, params in conn.executed
                if fragment in sql]

    def one(self, fragment: str) -> Any:
        """The single statement containing `fragment`, asserting there is exactly one."""
        found = self.params_for(fragment)
        assert len(found) == 1, f"expected exactly one {fragment!r} statement, got {len(found)}"
        return found[0]


@pytest.fixture
def harness(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Harness:
    """A runner whose scripted model drives agent 17 to a clean, accepted plan."""
    return Harness(monkeypatch, literature_script(), tmp_path=tmp_path)


# =============================================================== 1. the availability gate (finding 14)


class TestTheAvailabilityGate:
    """`/v1/agents` and `run` must refuse on the same predicate and the same sentence."""

    def test_an_agent_whose_capability_is_missing_is_refused_before_anything_is_spent(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """No contact address means no run row, no model call and no connection -- the refusal is first."""
        harness = Harness(monkeypatch, settings=Settings(ncbi_email=""), tmp_path=tmp_path)
        with pytest.raises(AgentUnavailable) as caught:
            harness.runner.run("ask", REQUEST_MODELS["ask"](question="Does TREM2 matter?"), caller=CALLER)
        assert "NCBI_EMAIL" in str(caught.value)
        assert harness.factory.calls == 0, "a refused run must not open a database connection"
        assert harness.fake.requests == [], "a refused run must not call the model"

    def test_an_agent_with_no_unmet_capability_runs(self, harness: Harness) -> None:
        """The accepted twin. Without it, a gate that refused *everything* would pass the test above.

        Agent 17 is gated by no capability at all, and agent 1-4's gate is met by `CONTACT`, so both
        directions of the predicate are asserted rather than only the refusing one.
        """
        assert harness.runner.unavailable_reason("design") is None
        assert harness.runner.unavailable_reason("ask") is None, "a valid contact address was configured"
        outcome = harness.run_design()
        assert outcome.status == "ok", outcome.result

    def test_the_listing_and_the_run_refuse_with_the_very_same_sentence(self) -> None:
        """A listing that says "available" and a run that then refuses is the bug the gate prevents."""
        settings = Settings(ncbi_email="", vina_binary=None)
        for capability in CAPABILITIES:
            for agent in sorted(capability.agents):
                reason = unavailable_reason(agent, settings)
                assert reason is not None, f"{agent} should be gated with no capability configured"
                assert reason.endswith("and this deployment has none")

    def test_the_vina_binary_gates_the_docking_agent_and_nothing_else(self, tmp_path: Path) -> None:
        """An over-wide gate would refuse twelve agents that need no Vina (the accepted twin, enumerated)."""
        settings = Settings(ncbi_email=CONTACT, vina_binary=None)
        assert unavailable_reason("dock", settings) == VINA_BINARY.reason
        for agent in sorted(set(REQUEST_MODELS) - {"dock"}):
            assert unavailable_reason(agent, settings) is None, (
                f"{agent} was gated by the Vina capability, which only agent 10 needs"
            )

    def test_a_contact_address_the_clients_would_reject_is_also_rejected_here(self) -> None:
        """The gate's test and the clients' test must match in both directions (ticket T20 finding 1)."""
        for bad in ("", "   ", "nobody", "has space@example.org"):
            assert unavailable_reason("ask", Settings(ncbi_email=bad)) == NCBI_CONTACT.reason, bad
        for good in (CONTACT, "a.b-c_d@sub.example.co.uk"):
            assert unavailable_reason("ask", Settings(ncbi_email=good)) is None, good

    def test_an_unknown_agent_name_is_a_keyerror_not_a_run(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        harness = Harness(monkeypatch, tmp_path=tmp_path)
        with pytest.raises(KeyError):
            harness.runner.run("no-such-agent", DesignRequest(question=QUESTION), caller=CALLER)
        assert harness.factory.calls == 0


# ======================================================== 2. the happy path: row, caller, usage, finish


class TestTheHappyPath:
    """One real agent run, read back from what the runner wrote."""

    def test_the_run_is_recorded_tagged_finished_and_priced(self, harness: Harness) -> None:
        outcome = harness.run_design()

        assert outcome.agent == "design"
        assert outcome.status == "ok", outcome.result
        assert outcome.run_id is not None, "a recorded run must report its id"
        assert outcome.result is not None and outcome.result["status"] == "ok"

        inserted = harness.one("INSERT INTO runs")
        assert inserted[1] == "design", "the row records the agent that ran"
        assert inserted[3].obj == {"entry": "api", "api_caller": CALLER}, (
            "the caller must be on the row from the start: it is what GET /v1/runs/{id} scopes on"
        )

        finished = harness.one("UPDATE runs SET status")
        assert finished[0] == "ok"
        assert finished[2] == outcome.run_id
        assert finished[1].obj["api_caller"] == CALLER

        assert outcome.usage.model_calls > 0, "the step log recorded no model call"

    def test_the_run_id_is_published_before_the_agent_calls_the_model(self, harness: Harness) -> None:
        """Finding 6's whole point: the id has to exist *before* the work, not after it.

        If it were published afterwards, a run that never finished would have none to publish -- which
        is exactly how a timed-out run became unfindable.
        """
        order: list[str] = []
        original = harness.fake.complete

        def recording_complete(request: Any) -> Any:
            order.append("model")
            return original(request)

        harness.fake.complete = recording_complete  # type: ignore[method-assign]
        harness.runner.run("design", DesignRequest(question=QUESTION), caller=CALLER,
                           on_run_id=lambda run_id: order.append(f"run_id:{run_id}"))
        assert order, "nothing happened"
        assert order[0].startswith("run_id:"), f"the run id was published after the work: {order[:3]}"

    def test_the_steps_are_written_to_the_run_row_the_api_created(self, harness: Harness) -> None:
        """Rule 6: the steps belong on this run's row, where `/v1/runs/{id}` can read them back."""
        outcome = harness.run_design()
        step_run_ids = {params[0] for params in harness.params_for("INSERT INTO run_steps")}
        assert step_run_ids == {outcome.run_id}, step_run_ids

    def test_a_run_row_that_cannot_be_created_does_not_stop_the_agent(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """As the CLI does: the agent still answers, and the run is simply not readable over the API.

        Only the `runs` INSERT is refused, so this isolates "the run could not be recorded" from "the
        database is down" (which legitimately fails agent 17's retrieval and is not the subject here).

        The accepted twin of `test_the_run_is_recorded_...`: a recorded run gets an id, an unrecorded
        one gets `None` rather than an invented id that `GET /v1/runs/{id}` would 404 on anyway.
        """
        harness = Harness(monkeypatch, literature_script(), tmp_path=tmp_path,
                          conn_factory=_refusing_factory("INSERT INTO runs", [literature_chunk()]))
        outcome = harness.run_design()
        assert outcome.status == "ok", outcome.result
        assert outcome.run_id is None, "a run with no row must not claim one"
        assert not harness.params_for("UPDATE runs SET status"), (
            "there is no row to finish, so nothing may be finished"
        )


class TestTheReportOnTheRunRow:
    """A caller who did not wait for the answer reads it from the row, so the row must carry it."""

    def test_the_agents_own_report_is_stored_on_the_run_row(self, harness: Harness) -> None:
        outcome = harness.run_design()

        stored = harness.one("output = coalesce(output")
        assert stored[1] == outcome.run_id
        assert set(stored[0].obj) == {"result"}, "the merge adds the report and nothing else"
        assert stored[0].obj["result"] == outcome.result, (
            "the stored report must be the same payload a waiting caller was handed"
        )

    def test_the_report_is_stored_after_the_row_is_finished(self, harness: Harness) -> None:
        """A database that cannot take the report must leave a finished row behind, not an open one."""
        harness.run_design()
        order = [sql for sql in harness.statements
                 if "UPDATE runs SET status" in sql or "output = coalesce(output" in sql]
        assert "UPDATE runs SET status" in order[0]
        assert "output = coalesce(output" in order[-1]

    def test_a_run_with_no_row_stores_no_report(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        harness = Harness(monkeypatch, literature_script(), tmp_path=tmp_path,
                          conn_factory=_refusing_factory("INSERT INTO runs", [literature_chunk()]))
        harness.run_design()
        assert not harness.params_for("output = coalesce(output")

    def test_a_refused_report_write_does_not_cost_the_caller_its_answer(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """ACCEPTED TWIN of the happy path: storing the report is bookkeeping, never the result."""
        harness = Harness(monkeypatch, literature_script(), tmp_path=tmp_path,
                          conn_factory=_refusing_factory("output = coalesce(output",
                                                         [literature_chunk()]))
        outcome = harness.run_design()
        assert outcome.status == "ok", outcome.result
        assert outcome.result is not None


# ===================================================== 3. the exception path (findings 6 and 14)


class TestTheExceptionPath:
    """A run that raises must leave a finished, priced, correctly-tagged row -- not nothing."""

    @staticmethod
    def _exploding(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Harness:
        """A runner whose LLM *wiring* raises, which is how ticket T20's finding 1 actually failed.

        The exception comes out of `AgentRunner._llm()` while the handler is building the agent's
        arguments, so the run row already exists and the agent has not begun -- the exact shape of a
        crash that used to leave an untagged, unfinishable row.
        """
        def boom(_settings: Settings) -> Any:
            raise RuntimeError("the model client could not be built")

        return Harness(monkeypatch, tmp_path=tmp_path, llm_factory=boom)

    def test_a_crashed_run_is_still_recorded_tagged_and_finished(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        harness = self._exploding(monkeypatch, tmp_path)
        published: list[str] = []
        with pytest.raises(RuntimeError):
            harness.runner.run("design", DesignRequest(question=QUESTION), caller=CALLER,
                               on_run_id=published.append)

        assert published, "a crashed run published no id, so its caller cannot go and look"
        inserted = harness.one("INSERT INTO runs")
        assert inserted[3].obj["api_caller"] == CALLER, (
            "the row must carry its caller even though the run never reached its end"
        )
        finished = harness.one("UPDATE runs SET status")
        assert finished[0] == "error", "a crashed run must not be left 'running' for ever"
        assert finished[2] == published[0]

    def test_a_crashed_run_still_has_what_it_spent_recorded(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """A crash before the first call spent nothing, and zero tokens is the measured truth here."""
        harness = self._exploding(monkeypatch, tmp_path)
        with pytest.raises(RuntimeError):
            harness.runner.run("design", DesignRequest(question=QUESTION), caller=CALLER)
        cost = harness.one("UPDATE runs SET cost_usd")
        assert cost[1] == 0 and cost[2] == 0, cost


# ============================================================ 4. the timeout path (findings 6 and 14)


class TestTheTimeoutPath:
    """A request that gives up must hand the caller the id of the run that is still going."""

    def test_a_504_names_the_run_id_so_the_caller_can_poll_for_it(self) -> None:
        gate = threading.Event()
        runner = FakeRunner(gate=gate)
        app = build_app(runner=runner, limits=UNMETERED_ENOUGH, run_timeout_s=0.05)
        try:
            with TestClient(app) as client:
                response = client.post(f"/v1/agents/{'targets'}/run", json=payload_for("targets"),
                                       headers=AUTH)
            assert response.status_code == 504, response.text
            body = response.json()
            assert body["type"] == "run_timeout"
            assert RUN_ID in body["detail"], (
                f"the 504 does not name the run that is still going: {body['detail']!r}"
            )
            assert f"/v1/runs/{RUN_ID}" in body["detail"], "the caller is not told where to look"
        finally:
            gate.set()
            assert runner.started.wait(timeout=5)

    def test_a_run_that_finishes_in_time_is_not_reported_as_a_timeout(self) -> None:
        """The accepted twin: a guard that answered 504 to everything would pass the test above."""
        app = build_app(runner=FakeRunner(), limits=UNMETERED_ENOUGH, run_timeout_s=30.0)
        with TestClient(app) as client:
            response = client.post("/v1/agents/targets/run", json=payload_for("targets"), headers=AUTH)
        assert response.status_code == 200, response.text
        assert response.json()["run_id"] == RUN_ID


# ======================================================== 5. caller tagging on the agent 1-4 path


class TestCallerTaggingOnTheAskPath:
    """Agents 1-4 create their own row, so the caller name is merged onto it -- early (finding 6).

    The announcing logger is what makes "early" true: the pipeline re-points the logger at the row it
    just created, before its first model call, and that assignment is the signal.
    """

    @staticmethod
    def _logger(harness: Harness, announce: Callable[[str], None]) -> Any:
        logger, _memory, _postgres = harness.runner._build_logger(None, to_postgres=False,
                                                                  announce=announce)
        return logger

    def test_re_pointing_the_logger_announces_the_new_run_id(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        harness = Harness(monkeypatch, tmp_path=tmp_path)
        seen: list[str] = []
        logger = self._logger(harness, seen.append)
        assert seen == [], "the placeholder id names no row and must not be announced"
        logger.run_id = "11111111-2222-3333-4444-555555555555"
        assert seen == ["11111111-2222-3333-4444-555555555555"]

    def test_the_same_id_assigned_twice_is_announced_once(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """The accepted twin for the "announce on assignment" rule: it fires on *change*, not on write.

        Without this, a pipeline that re-assigned the same id (or a logger written to twice) would tag
        and publish the same run repeatedly.
        """
        harness = Harness(monkeypatch, tmp_path=tmp_path)
        seen: list[str] = []
        logger = self._logger(harness, seen.append)
        logger.run_id = "abc"
        logger.run_id = "abc"
        logger.run_id = "def"
        assert seen == ["abc", "def"]

    def test_the_announcing_logger_is_still_an_ordinary_step_logger(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """It is handed to agent code: `log` and `timed` must behave exactly as before."""
        from bioagents.steplog import MemorySink, StepLogger

        harness = Harness(monkeypatch, tmp_path=tmp_path)
        sink = MemorySink()
        logger = runner_module._announcing_logger(StepLogger, lambda _id: None)(
            run_id="seed", sinks=[sink]
        )
        logger.log("guard", "first", {"a": 1}, output={"ok": True})
        with logger.timed("tool", "second", {"b": 2}) as handle:
            handle.set_output({"done": True})
        assert [r.name for r in sink.records] == ["first", "second"]
        assert [r.step_index for r in sink.records] == [0, 1]
        assert isinstance(logger, StepLogger)

    def test_the_pipeline_really_does_re_point_the_logger_it_is_given(self) -> None:
        """The contract the whole fix rests on, asserted against the real pipeline function.

        `AgentRunner._run_ask` learns the run id by watching `logger.run_id` be assigned. If
        `pipeline._logger_for_run` ever stopped re-pointing a caller's logger, the fix would go
        silently inert and finding 6 would be back -- with every test that uses a stand-in pipeline
        still green. This calls the production function and watches it happen.
        """
        from bioagents.agents.pipeline import _logger_for_run
        from bioagents.steplog import MemorySink, StepLogger

        seen: list[str] = []
        logger = runner_module._announcing_logger(StepLogger, seen.append)(
            run_id="a-placeholder-id", sinks=[MemorySink()]
        )
        returned, sink = _logger_for_run("the-real-run-id", logger, lambda: None)
        assert returned is logger, "the pipeline swapped the caller's logger, so its sinks were lost"
        assert sink is None, "the pipeline must not take ownership of a caller's logger's sinks"
        assert seen == ["the-real-run-id"], (
            "the pipeline no longer re-points the logger it is given: the API can no longer learn an "
            "agent 1-4 run id before the run finishes (review finding 6 would be back)"
        )

    def test_an_announce_that_raises_cannot_break_the_run(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """`announce` runs inside the pipeline's own call stack, so the runner wraps its body.

        This asserts the wrapping at the place that owns it: `_run_ask`'s `announce` swallows, while
        the logger itself does not pretend to. A raising callback handed straight to the logger would
        propagate, which is why `_run_ask` never hands one over unwrapped.
        """
        harness = Harness(monkeypatch, tmp_path=tmp_path)
        # The production callback: tagging fails (no database), and the run is unaffected.
        harness.factory._factory_error = RuntimeError("no database")
        logger = self._logger(harness, lambda run_id: harness.runner._tag_run_caller(run_id, CALLER))
        logger.run_id = "11111111-2222-3333-4444-555555555555"  # must not raise


# ============================================================== 6. the chart layer (finding 12)


class TestChartSpecs:
    """Which builder is handed which part of which report, and what happens when there is nothing."""

    def test_every_agent_is_either_charted_or_carries_a_recorded_reason(self) -> None:
        """Enumerated over the published agents rather than a hand-written list (CLAUDE.md 18.32)."""
        classified = set(runner_module._NO_CHART_REASON) | set(runner_module._CHART_COLLECTIONS) | {"dock"}
        assert classified == set(REQUEST_MODELS)

    @pytest.mark.parametrize(
        ("agent", "report", "kind"),
        [
            ("dock", DockingReport(status="ok", scores=viz_samples.docking_report()["scores"]), "barh"),
            ("targets", SimpleNamespace(rankings=[viz_samples.target_ranking()]), "stacked_bar"),
            ("pathways", PathwayAnalysisReport(status="ok", enrichments=[viz_samples.enrichment()]), "dot"),
            ("trials", SimpleNamespace(landscapes=[viz_samples.landscape()]), "bar"),
            ("singlecell", SingleCellReport(
                status="ok", results=[dict(viz_samples.cell_type_result(), tool="gene_by_celltype")]), "bar"),
        ],
    )
    def test_a_run_that_produced_data_gets_a_captioned_chart_of_it(
        self, agent: str, report: Any, kind: str
    ) -> None:
        """The accepted twin for every exclusion rule below: real data really is plotted."""
        specs, reason = chart_specs(agent, report)
        assert reason == "", reason
        assert len(specs) == 1
        spec = specs[0]
        assert spec["kind"] == kind
        assert spec["has_data"] is True, f"{agent} produced data and nothing was plotted"
        assert spec["caption"], "a chart with no caption names neither its source nor its tier"
        assert spec["evidence_tier"], "a chart that drops the tier presents a prediction as a fact"

    @pytest.mark.parametrize("agent", sorted(REQUEST_MODELS))
    def test_an_agent_with_nothing_to_chart_records_a_reason_and_no_chart(self, agent: str) -> None:
        """Rule (a): never a zero. An empty report yields no spec and a sentence saying why."""
        specs, reason = chart_specs(agent, SimpleNamespace())
        assert specs == [], f"{agent} charted something from an empty report"
        assert reason, f"{agent} has neither a chart nor a reason for having none"

    def test_a_genomics_run_says_why_a_volcano_cannot_be_built_from_its_report(self) -> None:
        """Honesty about a real gap: `GenomicReport` carries statements, not per-gene numbers."""
        _specs, reason = chart_specs("genomics", SimpleNamespace(results=[], findings=[]))
        assert "per-gene numbers" in reason and "bioagents.viz" in reason

    def test_a_screen_whose_ranking_is_meaningless_is_excluded_with_that_reason(self) -> None:
        """Rule (a) end to end: the rows exist, they are listed as excluded, and nothing is plotted."""
        report = DockingReport(status="ok", scores=[],
                               screens=viz_samples.screen_report(meaningful=False)["screens"])
        specs, reason = chart_specs("dock", report)
        assert reason == "" and len(specs) == 1
        spec = specs[0]
        assert spec["has_data"] is False, "an unvalidated ordering must not be drawn as a ranking"
        assert spec["excluded"], "the compounds vanished instead of being excluded with a reason"
        assert all(point["reason"] for point in spec["excluded"])

    def test_a_meaningful_screen_is_plotted(self) -> None:
        """The accepted twin for the test above: the same shape of data, drawn, because it passed."""
        report = DockingReport(status="ok", scores=[],
                               screens=viz_samples.screen_report(meaningful=True)["screens"])
        specs, _reason = chart_specs("dock", report)
        assert specs[0]["has_data"] is True

    def test_a_single_cell_result_is_routed_by_the_tool_that_produced_it(self) -> None:
        """A pseudobulk DE result gets a volcano of its own rows, not a cell-type bar chart of nothing."""
        de = viz_samples.de_result()
        report = SingleCellReport(status="ok", results=[{
            "tool": "sc_pseudobulk_de", "evidence_tier": "computational_prediction",
            "dataset_id": de["dataset_id"], "summary": {"genes": de["genes"]},
        }])
        specs, reason = chart_specs("singlecell", report)
        assert reason == "" and len(specs) == 1
        assert specs[0]["kind"] == "scatter", "a DE result was not charted as a volcano"
        assert specs[0]["has_data"] is True
        assert specs[0]["evidence_tier"] == "computational_prediction", (
            "the tier was lost on the way from the result view to the volcano's caption"
        )

    def test_a_result_from_a_tool_with_no_chart_is_skipped_rather_than_mislabelled(self) -> None:
        report = SingleCellReport(status="ok", results=[{"tool": "sc_composition"}])
        specs, reason = chart_specs("singlecell", report)
        assert specs == []
        assert "charts" in reason

    def test_no_more_than_the_cap_is_stored_with_one_run(self) -> None:
        many = SimpleNamespace(landscapes=[viz_samples.landscape()] * 40)
        specs, _reason = chart_specs("trials", many)
        assert len(specs) == runner_module.MAX_CHART_SPECS

    def test_the_specs_are_json_ready(self) -> None:
        """They go into a JSONB column and out to a browser: no model objects, no NaN, no bytes."""
        import json

        specs, _reason = chart_specs("pathways", PathwayAnalysisReport(
            status="ok", enrichments=[viz_samples.enrichment()]))
        json.dumps(specs, allow_nan=False)


class TestAChartNeverFailsARun:
    """Rule (b): if spec-building raises, the run still succeeds and the failure is recorded."""

    def test_a_builder_that_raises_leaves_the_run_successful(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        harness = Harness(monkeypatch, literature_script(), tmp_path=tmp_path)

        def boom(_agent: str, _result: Any) -> Any:
            raise ZeroDivisionError("a spec builder divided by zero")

        monkeypatch.setattr(runner_module, "chart_specs", boom)
        outcome = harness.run_design()
        assert outcome.status == "ok", "a broken chart cost the caller its answer"
        finished = harness.one("UPDATE runs SET status")
        assert finished[0] == "ok"
        recorded = finished[1].obj
        assert "ZeroDivisionError" in recorded["charts_excluded"], recorded
        assert "charts" not in recorded, "a failed build must not leave a half-built chart behind"

    def test_the_failure_is_recorded_as_a_step_as_well(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """Rule 6: "the failure is recorded" means in the step log too, not only in the row."""
        harness = Harness(monkeypatch, literature_script(), tmp_path=tmp_path)
        monkeypatch.setattr(runner_module, "chart_specs",
                            lambda _a, _r: (_ for _ in ()).throw(ValueError("nope")))
        harness.run_design()
        names = [params[3] for params in harness.params_for("INSERT INTO run_steps")]
        assert "charts" in names, names

    def test_a_working_builder_records_its_reason_rather_than_an_error(self, harness: Harness) -> None:
        """The accepted twin: the ordinary no-chart outcome is not reported as a failure.

        Agent 17 legitimately has no chart, and that must read as a reason, not as an exception --
        otherwise every design run would look broken.
        """
        harness.run_design()
        recorded = harness.one("UPDATE runs SET status")[1].obj
        assert recorded["charts_excluded"] == runner_module._NO_CHART_REASON["design"]
        assert "Error" not in recorded["charts_excluded"]


# ============================================================ 7. the cost columns (migration 0008)


class TestTheCostColumns:
    """Migration 0008 added five columns and nothing wrote them (finding 12)."""

    def test_the_sql_names_exactly_the_five_columns_the_migration_added(self) -> None:
        """Read off the migration rather than restated, so a renamed column fails here."""
        root = Path(runner_module.__file__).resolve().parents[1]
        migration = (root / "db" / "migrations" / "0008_run_cost.sql").read_text()
        columns = [line.split("ADD COLUMN IF NOT EXISTS")[1].split()[0]
                   for line in migration.splitlines() if "ADD COLUMN IF NOT EXISTS" in line]
        assert len(columns) == 5, columns
        for column in columns:
            assert f"{column} = %s" in runner_module._COST_SQL, (
                f"migration 0008 adds {column} and the runner still does not write it"
            )

    def test_the_numbers_written_are_the_runs_own_step_log(self, harness: Harness) -> None:
        outcome = harness.run_design()
        cost = harness.one("UPDATE runs SET cost_usd")
        assert cost[5] == outcome.run_id
        assert (cost[0], cost[1], cost[2], cost[3], cost[4]) == (
            outcome.usage.estimated_usd, outcome.usage.input_tokens, outcome.usage.output_tokens,
            outcome.usage.cache_read_tokens, outcome.usage.cache_write_tokens,
        ), "the columns disagree with the usage the same run reported over HTTP"

    def test_an_unpriced_model_leaves_the_cost_null_rather_than_zero(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """Migration 0008's own rule: a zero would read as "this run was free", which is not known.

        The run is routed to a model id that is not in `model_prices_usd_per_mtok`, which is exactly
        what a deployment that pins a new model through `AGENT_MODEL` before its price is on file does.
        """
        harness = Harness(monkeypatch, literature_script(), tmp_path=tmp_path,
                          settings=Settings(ncbi_email=CONTACT, agent_model="nobody-prices-this-model"))
        outcome = harness.run_design()
        assert outcome.status == "ok", outcome.result
        assert outcome.usage.model_calls > 0, "nothing was spent, so nothing is being asserted"
        assert outcome.usage.estimated_usd is None, "a model with no price must not report a cost"
        cost = harness.one("UPDATE runs SET cost_usd")
        assert cost[0] is None, "an unknown cost was written as a number"

    def test_a_priced_model_really_does_get_a_number(self, harness: Harness) -> None:
        """The accepted twin: NULL is for an unknown price, not for every run.

        The default `agent_model` is priced, so this run's cost column must carry a figure -- without
        this, writing NULL unconditionally would pass the test above perfectly.
        """
        outcome = harness.run_design()
        cost = harness.one("UPDATE runs SET cost_usd")
        assert cost[0] == outcome.usage.estimated_usd
        assert cost[0] is not None, "a priced model's run must carry a cost, even if it is 0.0"

    def test_a_database_without_migration_0008_does_not_lose_the_run(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """An un-migrated deployment gets a warning and a finished row, never a failed request."""
        harness = Harness(monkeypatch, literature_script(), tmp_path=tmp_path,
                          conn_factory=_refusing_factory("cost_usd", [literature_chunk()]))
        outcome = harness.run_design()
        assert outcome.status == "ok", "a missing cost column cost the caller its answer"
        assert harness.one("UPDATE runs SET status")[0] == "ok", "the run row was still finished"

    def test_the_cost_is_written_after_the_row_is_finished(self, harness: Harness) -> None:
        """Order matters: the finish must be committed before an unknown column can abort anything."""
        harness.run_design()
        statements = harness.statements
        finished = next(i for i, sql in enumerate(statements) if "UPDATE runs SET status" in sql)
        priced = next(i for i, sql in enumerate(statements) if "cost_usd" in sql)
        assert finished < priced, statements[min(finished, priced):]


# ====================================================================== 8. usage, read off the step log


class TestUsageFromSteps:
    """`usage_from_steps` is what both the HTTP response and the cost columns are built from."""

    def test_a_run_with_no_model_call_reports_zeros_and_no_cost(self) -> None:
        usage = usage_from_steps([], Settings().model_prices_usd_per_mtok)
        assert (usage.model_calls, usage.input_tokens, usage.output_tokens) == (0, 0, 0)
        assert usage.estimated_usd is None or usage.estimated_usd == 0.0

    def test_a_priced_model_is_costed_and_an_unpriced_one_is_not(self) -> None:
        """The accepted twin pair: a known price gives a number, an unknown one gives None, never 0."""
        prices = Settings().model_prices_usd_per_mtok
        known = next(iter(prices))
        records = [SimpleNamespace(kind="llm", meta={"model": known,
                                                     "usage": {"input_tokens": 1000, "output_tokens": 100}})]
        assert (usage_from_steps(records, prices).estimated_usd or 0) > 0
        unknown = [SimpleNamespace(kind="llm", meta={"model": "nobody-prices-this",
                                                     "usage": {"input_tokens": 1000}})]
        assert usage_from_steps(unknown, prices).estimated_usd is None


# ============================================================================ 9. the mutation harness
#
# A test for a control that cannot fail is worse than no test, because it reads as proof. Each of these
# breaks one production line with `monkeypatch` (a test may not edit `src/`) and asserts that the checks
# above fail. The checks are called directly rather than collected twice (tests/test_t14_tests_can_fail.py).


def test_the_chart_rule_b_check_fails_when_the_catch_is_removed(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """If `_charts` let a builder's exception out, the run would fail -- and the test would catch it."""
    harness = Harness(monkeypatch, literature_script(), tmp_path=tmp_path)
    monkeypatch.setattr(runner_module, "chart_specs",
                        lambda _a, _r: (_ for _ in ()).throw(ZeroDivisionError("boom")))
    monkeypatch.setattr(AgentRunner, "_charts",
                        lambda self, agent, result, logger: {"charts": runner_module.chart_specs(agent, result)[0]})
    with pytest.raises(ZeroDivisionError):
        harness.run_design()  # the unprotected version really does fail the run


def test_the_cost_check_fails_when_an_unknown_price_is_written_as_zero(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The "never zero" assertion is load-bearing: with a zero substituted, it must fail."""
    harness = Harness(monkeypatch, literature_script(), tmp_path=tmp_path)
    real = runner_module.usage_from_steps
    monkeypatch.setattr(runner_module, "usage_from_steps",
                        lambda records, prices: real(records, prices).model_copy(update={"estimated_usd": 0.0}))
    harness.run_design()
    with pytest.raises(AssertionError):
        assert harness.one("UPDATE runs SET cost_usd")[0] is None


def test_the_early_run_id_check_fails_when_the_id_is_published_late(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Finding 6's fix, mutated: publishing the id after the work must fail the ordering assertion."""
    harness = Harness(monkeypatch, literature_script(), tmp_path=tmp_path)
    order: list[str] = []
    original = harness.fake.complete

    def recording_complete(request: Any) -> Any:
        order.append("model")
        return original(request)

    harness.fake.complete = recording_complete  # type: ignore[method-assign]
    # The pre-fix behaviour: the id is handed over only once the run has finished.
    outcome = harness.runner.run("design", DesignRequest(question=QUESTION), caller=CALLER)
    order.append(f"run_id:{outcome.run_id}")
    with pytest.raises(AssertionError):
        assert order[0].startswith("run_id:")


def test_the_availability_check_fails_when_the_gate_is_made_over_wide(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Widened to gate agent 10's Vina on every agent, the accepted twins above must fail.

    This is the direction the project has been bitten by twelve times: a guard that refuses correct
    work. With the Vina capability claiming every agent, `test_the_vina_binary_gates_...`'s twin and
    `test_an_agent_with_no_unmet_capability_runs` both have to notice.
    """
    monkeypatch.setattr(runner_module, "CAPABILITIES",
                        (runner_module.Capability(agents=frozenset(REQUEST_MODELS),
                                                  requirement=VINA_BINARY.requirement,
                                                  configured=lambda _s: False),))
    settings = Settings(ncbi_email=CONTACT, vina_binary=None)
    with pytest.raises(AssertionError):
        for agent in sorted(set(REQUEST_MODELS) - {"dock"}):
            assert unavailable_reason(agent, settings) is None, agent

    harness = Harness(monkeypatch, literature_script(), settings=settings, tmp_path=tmp_path)
    with pytest.raises(AgentUnavailable):
        harness.run_design()  # the over-wide gate really does refuse a correct run


def test_the_request_model_these_tests_post_is_still_the_targets_one() -> None:
    """A renamed request model should fail here rather than quietly testing a different agent."""
    assert REQUEST_MODELS["targets"] is TargetsRequest
