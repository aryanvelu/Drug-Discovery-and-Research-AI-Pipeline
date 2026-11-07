"""Adversarial tests for `bioagents.critic.tools` (contract 19.2): the seven model-callable check tools.

Every call goes through `ToolRegistry.execute`, exactly as the agent loop calls a tool, so argument
validation (rule 4) is the registry's real path. No network (MockTransport), no database (fake connection),
no LLM.
"""
from __future__ import annotations

import json
import math
from datetime import UTC, datetime
from typing import Any

import httpx
import pytest
from scipy import stats
from statsmodels.stats.multitest import multipletests

from bioagents.config import DEFAULT_RETRIEVAL_MIN_SCORE, Settings
from bioagents.critic import contradict as cd
from bioagents.critic import tools as ct
from bioagents.critic.retraction import CROSSREF_HOST, RetractionChecker
from bioagents.retrieval.embedder import FakeEmbedder
from bioagents.retrieval.session import RetrievalSession
from bioagents.steplog import MemorySink, StepLogger
from bioagents.structure.verdict import OVERCLAIM_RE
from bioagents.tools import ToolContext, ToolRegistry
from bioagents.tools.registry import STRICT_MAX_PROPERTIES, property_cost, strict_budget
from tests.critic.helpers import (
    DOI,
    MAILTO,
    PMID,
    FakeConn,
    Router,
    chunk,
    clean_router,
    crossref_body,
    crossref_entry,
    epmc_body,
    epmc_record,
    make_checker,
)
from tests.tools.strict_helpers import assert_strict_within_budget

RUN = "run-critic-1"
CTX = ToolContext(run_id=RUN)
NOW = datetime(2026, 11, 7, 12, 0, tzinfo=UTC)
TOOL_NAMES = ["check_retraction", "recompute_p", "grim_check", "adjust_pvalues", "tier_and_wording_audit",
              "check_independence", "find_contradicting_evidence"]


def no_database() -> Any:
    raise AssertionError("this test must not open a database connection")


@pytest.fixture(autouse=True)
def _no_real_search(monkeypatch):
    """The real hybrid_search never runs here; tests that need hits patch their own stub over this one."""
    def empty(*args: Any, **kwargs: Any) -> list[Any]:
        return []

    monkeypatch.setattr(cd, "hybrid_search", empty)


class Harness:
    """The seven tools in a real registry, with every dependency faked and inspectable."""

    def __init__(self, router: Router | None = None, *, conn_factory: Any = no_database,
                 settings: Settings | None = None) -> None:
        self.router = router or clean_router()
        self.session = RetrievalSession()
        self.sinks: dict[str, MemorySink] = {}
        tools, self.record = ct.make_critic_tools(
            checker=make_checker(self.router), conn_factory=conn_factory, embedder=FakeEmbedder(),
            session=self.session, settings=settings, logger_factory=self._logger, now=lambda: NOW,
        )
        self.tools = {t.name: t for t in tools}
        self.registry = ToolRegistry()
        for t in tools:
            self.registry.register(t)

    def _logger(self, run_id: str) -> StepLogger:
        sink = self.sinks.setdefault(run_id, MemorySink())
        return StepLogger(run_id, [sink])

    def run(self, name: str, args: dict[str, Any], ctx: ToolContext = CTX):
        return self.registry.execute(name, args, ctx)

    def ok(self, name: str, args: dict[str, Any], ctx: ToolContext = CTX) -> dict[str, Any]:
        result = self.run(name, args, ctx)
        assert result.ok, result.content
        json.loads(result.content)  # never cut mid-JSON by the registry's own truncation
        return result.data

    def steps(self, run_id: str = RUN):
        sink = self.sinks.get(run_id)
        return sink.records if sink else []


GOOD_ARGS: dict[str, dict[str, Any]] = {
    "check_retraction": {"doi": DOI, "pmid": ""},
    "recompute_p": {"test": "t", "statistic": 2.20, "statistic_decimals": 2, "df1": 28.0, "df2": 0.0,
                    "two_sided": True, "reported_p": "0.036"},
    "grim_check": {"mean": 5.19, "n": 28, "decimals": 2, "items": 1},
    "adjust_pvalues": {"p_values": [0.01, 0.02, 0.03], "method": "fdr_bh", "alpha": 0.05},
    "tier_and_wording_audit": {"statements": [{"text": "This proves APOE4 causes AD.", "evidence_tier": "literature",
                                               "cited_tiers": ["literature"]}]},
    "check_independence": {"items": [
        {"label": "A", "dois": [DOI], "pmids": [], "accessions": [], "cohorts": []},
        {"label": "B", "dois": [DOI.upper()], "pmids": [], "accessions": [], "cohorts": []}]},
    "find_contradicting_evidence": {"claim_text": "APOE4 increases amyloid", "k": 5},
}

BAD_ARGS: list[tuple[str, dict[str, Any]]] = [
    ("check_retraction", {"doi": "", "pmid": ""}),
    ("check_retraction", {"doi": DOI}),  # pmid required (15.13)
    ("check_retraction", {"doi": DOI, "pmid": 31579114}),  # wrong type under strict
    ("check_retraction", {"doi": DOI, "pmid": "", "url": "https://evil.example"}),
    ("check_retraction", {"doi": "x" * 301, "pmid": ""}),
    ("recompute_p", {**GOOD_ARGS["recompute_p"], "test": "anova"}),
    ("recompute_p", {**GOOD_ARGS["recompute_p"], "test": "z", "df1": 5.0}),  # z with df1 != 0
    ("recompute_p", {**GOOD_ARGS["recompute_p"], "df1": 0.0}),
    ("recompute_p", {**GOOD_ARGS["recompute_p"], "df1": -1.0}),
    ("recompute_p", {**GOOD_ARGS["recompute_p"], "df2": 3.0}),  # df2 on a t test
    ("recompute_p", {**GOOD_ARGS["recompute_p"], "test": "F", "df2": 0.0}),
    ("recompute_p", {**GOOD_ARGS["recompute_p"], "statistic": float("nan")}),
    ("recompute_p", {**GOOD_ARGS["recompute_p"], "statistic": float("inf")}),
    ("recompute_p", {**GOOD_ARGS["recompute_p"], "statistic": "2.20"}),
    ("recompute_p", {**GOOD_ARGS["recompute_p"], "statistic_decimals": 9}),
    ("recompute_p", {**GOOD_ARGS["recompute_p"], "df1": 1e8}),
    ("recompute_p", {**GOOD_ARGS["recompute_p"], "two_sided": "yes"}),
    ("recompute_p", {**GOOD_ARGS["recompute_p"], "reported_p": "0" * 41}),
    ("grim_check", {**GOOD_ARGS["grim_check"], "n": 0}),
    ("grim_check", {**GOOD_ARGS["grim_check"], "decimals": 7}),
    ("grim_check", {**GOOD_ARGS["grim_check"], "items": 0}),
    ("grim_check", {**GOOD_ARGS["grim_check"], "mean": float("nan")}),
    ("grim_check", {**GOOD_ARGS["grim_check"], "n": 28.0}),
    ("adjust_pvalues", {**GOOD_ARGS["adjust_pvalues"], "method": "bh"}),
    ("adjust_pvalues", {**GOOD_ARGS["adjust_pvalues"], "method": "BH"}),
    ("adjust_pvalues", {**GOOD_ARGS["adjust_pvalues"], "p_values": []}),
    ("adjust_pvalues", {**GOOD_ARGS["adjust_pvalues"], "p_values": [0.1, 1.5]}),
    ("adjust_pvalues", {**GOOD_ARGS["adjust_pvalues"], "p_values": [-0.01]}),
    ("adjust_pvalues", {**GOOD_ARGS["adjust_pvalues"], "p_values": [float("nan")]}),
    ("adjust_pvalues", {**GOOD_ARGS["adjust_pvalues"], "p_values": [0.1] * 1001}),
    ("adjust_pvalues", {**GOOD_ARGS["adjust_pvalues"], "alpha": 0.0}),
    ("adjust_pvalues", {**GOOD_ARGS["adjust_pvalues"], "alpha": 1.0}),
    ("tier_and_wording_audit", {"statements": []}),
    ("tier_and_wording_audit", {"statements": [{"text": "x", "evidence_tier": "opinion", "cited_tiers": []}]}),
    ("tier_and_wording_audit", {"statements": [{"text": "", "evidence_tier": "literature", "cited_tiers": []}]}),
    ("tier_and_wording_audit", {"statements": [{"text": "x", "evidence_tier": "literature"}]}),
    ("tier_and_wording_audit", {"statements": [{"text": "x", "evidence_tier": "literature",
                                                "cited_tiers": ["preprint"]}]}),
    ("check_independence", {"items": GOOD_ARGS["check_independence"]["items"][:1]}),  # needs 2
    ("check_independence", {"items": [{**GOOD_ARGS["check_independence"]["items"][0], "authors": ["X"]},
                                      GOOD_ARGS["check_independence"]["items"][1]]}),
    ("find_contradicting_evidence", {"claim_text": "   ", "k": 5}),
    ("find_contradicting_evidence", {"claim_text": "x" * 501, "k": 5}),
    ("find_contradicting_evidence", {"claim_text": "APOE4 increases amyloid", "k": 0}),
    ("find_contradicting_evidence", {"claim_text": "APOE4 increases amyloid", "k": 11}),
    ("find_contradicting_evidence", {"claim_text": "APOE4 increases amyloid"}),
]

# The function each tool body calls, by its name in `bioagents.critic.tools`.
BODIES = {
    "recompute_p": "recompute_p", "grim_check": "grim_check", "adjust_pvalues": "adjust_pvalues",
    "tier_and_wording_audit": "tier_and_wording_audit", "check_independence": "check_independence",
    "find_contradicting_evidence": "find_contradicting_evidence",
}


# ------------------------------------------------------------------------- the factory and the schemas


def test_make_critic_tools_returns_the_seven_tools_in_order():
    harness = Harness()
    assert list(harness.tools) == TOOL_NAMES
    assert isinstance(harness.record, ct.CriticRecord)


def test_make_critic_tools_refuses_a_non_checker():
    with pytest.raises(TypeError):
        ct.make_critic_tools(checker=object(), conn_factory=no_database, embedder=FakeEmbedder(),  # type: ignore[arg-type]
                             session=RetrievalSession())


def test_the_registry_fits_the_strict_budget_with_every_tool_strict():
    specs = Harness().registry.specs()
    assert_strict_within_budget(specs)
    assert all(spec.strict for spec in specs)
    budget = strict_budget(specs)
    assert budget.fits and budget.optional == 0 and budget.union == 0
    assert budget.properties <= STRICT_MAX_PROPERTIES
    # Every field is required (15.13): nothing optional, so the model always says "not given" explicitly.
    for spec in specs:
        assert property_cost(spec.input_schema) > 0
        assert set(spec.input_schema["required"]) == set(spec.input_schema["properties"]), spec.name


def _descriptions(node: Any) -> list[str]:
    found: list[str] = []
    if isinstance(node, dict):
        if isinstance(node.get("description"), str):
            found.append(node["description"])
        for value in node.values():
            found.extend(_descriptions(value))
    elif isinstance(node, list):
        for value in node:
            found.extend(_descriptions(value))
    return found


def test_every_description_passes_agent_6s_wording_guard():
    """19.6 amendment: tool and field descriptions must not say proves / established / validated / proof."""
    specs = Harness().registry.specs()
    texts = [spec.description for spec in specs]
    for spec in specs:
        texts.extend(_descriptions(spec.input_schema))
    assert len(texts) > 7 + 20  # tool descriptions plus field descriptions were really swept
    for text in texts:
        assert not OVERCLAIM_RE.search(text), text


def test_every_tool_has_a_finite_timeout():
    for t in Harness().tools.values():
        assert 0 < t.timeout_s < math.inf


# ------------------------------------------------------------------------- rule 4: validation first


@pytest.mark.parametrize("name, args", BAD_ARGS, ids=[f"{n}-{i}" for i, (n, _) in enumerate(BAD_ARGS)])
def test_bad_arguments_are_rejected_before_the_body(monkeypatch, name, args):
    called: list[Any] = []

    def boom(*a: Any, **k: Any) -> Any:
        called.append((a, k))
        raise AssertionError("the body ran on invalid arguments")

    if name in BODIES:
        monkeypatch.setattr(ct, BODIES[name], boom)
    if name == "check_retraction":
        monkeypatch.setattr(RetractionChecker, "check", boom)
    harness = Harness()
    result = harness.run(name, args)
    assert result.ok is False and result.error_kind == "invalid_arguments", result.content
    assert called == []
    assert harness.router.requests == []
    assert harness.steps() == []  # nothing logged as a step: the body never started


@pytest.mark.parametrize("name", TOOL_NAMES)
def test_the_good_arguments_are_valid(name):
    model = Harness().tools[name].input_model
    model.model_validate(GOOD_ARGS[name], strict=True)


# ------------------------------------------------------------------------- output shape


def _assert_head_and_provenance(data: dict[str, Any], tool: str) -> None:
    keys = list(data)
    assert keys[:2] == ["status", "message"], keys
    prov = data["provenance"]
    assert set(prov) == {"source", "tool_version", "parameters", "timestamp"}
    assert prov["timestamp"] == NOW.isoformat()
    assert prov["tool_version"].startswith("bioagents.critic")
    assert data["evidence_tier"] == ("database" if tool == "check_retraction" else "computational_prediction")


@pytest.mark.parametrize("name", [n for n in TOOL_NAMES if n != "find_contradicting_evidence"])
def test_status_and_message_come_first_and_provenance_is_present(name):
    data = Harness().ok(name, GOOD_ARGS[name])
    _assert_head_and_provenance(data, name)


def test_check_retraction_output_and_record():
    harness = Harness(Router(crossref_body(DOI, updated_by=[crossref_entry("retraction", "retraction-watch")]),
                             epmc_body(epmc_record())))
    data = harness.ok("check_retraction", {"doi": "https://doi.org/" + DOI, "pmid": ""})
    assert data["status"] == "retracted"
    assert data["cite_as"] == ["Crossref / Retraction Watch"]
    assert data["evidence_tier"] == "database"
    recorded = harness.record.retraction(RUN, doi=DOI)
    assert recorded is not None and recorded.status == "retracted"
    assert harness.record.retraction(RUN, pmid=PMID) is recorded  # PMID taken from Europe PMC
    assert harness.record.retractions("other-run") == []


def test_check_retraction_unknown_is_reported_as_unknown():
    harness = Harness(Router(lambda r: httpx.Response(500), epmc_body(epmc_record())))
    data = harness.ok("check_retraction", {"doi": DOI, "pmid": ""})
    assert data["status"] == "unknown"
    assert "none_found" not in data["message"]


def test_check_retraction_placeholder_doi_is_refused_without_a_request():
    harness = Harness()
    data = harness.ok("check_retraction", {"doi": "unavailable", "pmid": "0"})
    assert data["status"] == "refused"
    assert data["error_type"] == "ValueError"
    assert harness.router.requests == []
    assert harness.record.retractions(RUN) == []


def test_check_retraction_never_writes_the_mailto_into_output_or_steps():
    harness = Harness()
    result = harness.run("check_retraction", GOOD_ARGS["check_retraction"])
    assert MAILTO not in result.content
    for step in harness.steps():
        assert MAILTO not in step.model_dump_json()
    assert harness.router.to(CROSSREF_HOST)[0].url.params["mailto"] == MAILTO  # it was used, just not kept


def test_recompute_p_displays_4_sig_figs_and_records_full_precision():
    harness = Harness()
    data = harness.ok("recompute_p", GOOD_ARGS["recompute_p"])
    exact = float(2 * stats.t.sf(2.20, 28))
    assert data["p_value"] == float(f"{exact:.4g}")
    assert data["p_value"] != exact  # it really was rounded for display
    (stored,) = harness.record.stats(RUN)
    assert stored.p_value == pytest.approx(exact, rel=1e-12)
    assert data["verdict"] == stored.verdict


def test_recompute_p_z_test_passes_no_df_to_the_body():
    harness = Harness()
    data = harness.ok("recompute_p", {"test": "z", "statistic": 1.96, "statistic_decimals": 2, "df1": 0.0,
                                      "df2": 0.0, "two_sided": True, "reported_p": "0.05"})
    assert data["status"] == "ok"
    assert data["df1"] is None and data["df2"] is None
    assert data["verdict"] == "consistent"


@pytest.mark.parametrize("args", [
    {"test": "F", "statistic": -1.0, "df1": 2.0, "df2": 10.0},
    {"test": "chi2", "statistic": -0.5, "df1": 2.0},
    {"reported_p": "1.5"},
    {"reported_p": "ns"},
])
def test_recompute_p_values_the_body_refuses_give_refused_and_are_not_recorded(args):
    harness = Harness()
    data = harness.ok("recompute_p", {**GOOD_ARGS["recompute_p"], **args})
    assert data["status"] == "refused"
    assert harness.record.stats(RUN) == []


def test_recompute_p_possible_inconsistency_wording():
    harness = Harness()
    data = harness.ok("recompute_p", {**GOOD_ARGS["recompute_p"], "reported_p": "0.001"})
    assert data["verdict"] == "possible inconsistency"
    text = json.dumps(data).lower()
    for word in ("misconduct", "fraud", "fabricat"):
        assert word not in text


def test_grim_check_tool_and_record():
    harness = Harness()
    data = harness.ok("grim_check", GOOD_ARGS["grim_check"])
    assert data["verdict"] == "possible inconsistency"
    assert data["nearest_possible_means"] == [5.18, 5.21]
    assert harness.record.stats(RUN)[0].verdict == "possible inconsistency"


def test_adjust_pvalues_rows_are_trimmed_whole_with_a_dropped_count():
    harness = Harness()
    pvals = [((i * 7919) % 1000) / 1000.0 + 0.000123456 for i in range(1000)]
    pvals = [min(p, 1.0) for p in pvals]
    result = harness.run("adjust_pvalues", {"p_values": pvals, "method": "fdr_bh", "alpha": 0.05})
    assert result.ok
    assert len(result.content) <= ct.MAX_CONTENT_CHARS
    assert not result.content.endswith("...[truncated]")
    data = json.loads(result.content)
    rows = data["adjusted_rows"]
    assert data["adjusted_rows_omitted"] > 0
    assert len(rows) + data["adjusted_rows_omitted"] == 1000 == data["n"]
    for row in rows:
        assert set(row) == {"index", "p", "adjusted", "reject"}
    assert [r["index"] for r in rows] == list(range(len(rows)))  # dropped from the end, whole rows
    _, adjusted, _, _ = multipletests(pvals, alpha=0.05, method="fdr_bh")
    stored = harness.record.stats(RUN)[0]
    assert stored.adjusted == pytest.approx(list(adjusted), rel=1e-12)  # full list, full precision
    for row in rows[:20]:
        assert row["adjusted"] == float(f"{adjusted[row['index']]:.4g}")


def test_audit_tool_and_record():
    harness = Harness()
    data = harness.ok("tier_and_wording_audit", GOOD_ARGS["tier_and_wording_audit"])
    assert {f["kind"] for f in data["flags"]} == {"overclaim", "causal_language"}
    assert len(harness.record.audits(RUN)) == 1


def test_independence_tool_and_record():
    harness = Harness()
    data = harness.ok("check_independence", GOOD_ARGS["check_independence"])
    assert len(data["pairs"]) == 1
    assert data["n_independent_groups"] == 1
    assert len(harness.record.independence(RUN)) == 1


def test_the_record_notes_each_check_per_run():
    harness = Harness(conn_factory=lambda: FakeConn(12))
    other = ToolContext(run_id="run-critic-2")
    for name in TOOL_NAMES:
        harness.ok(name, GOOD_ARGS[name])
    harness.ok("grim_check", GOOD_ARGS["grim_check"], other)
    rec = harness.record
    assert len(rec.retractions(RUN)) == 1
    assert len(rec.stats(RUN)) == 3  # recompute_p, grim_check, adjust_pvalues
    assert len(rec.audits(RUN)) == 1
    assert len(rec.independence(RUN)) == 1
    assert len(rec.contradictions(RUN)) == 1
    assert len(rec.stats("run-critic-2")) == 1 and rec.audits("run-critic-2") == []


# ------------------------------------------------------------------------- rule 6: steps logged


def test_each_tool_logs_one_step_with_inputs_output_and_duration():
    harness = Harness(conn_factory=lambda: FakeConn(3))
    for name in TOOL_NAMES:
        harness.ok(name, GOOD_ARGS[name])
    steps = harness.steps()
    assert [s.name for s in steps] == TOOL_NAMES
    for step in steps:
        assert step.kind == "tool"
        assert step.run_id == RUN
        assert isinstance(step.inputs, dict) and step.inputs
        assert step.output is not None
        assert step.duration_ms >= 0
        assert step.error is None


def test_steps_are_logged_under_each_runs_own_id():
    harness = Harness()
    harness.ok("grim_check", GOOD_ARGS["grim_check"])
    harness.ok("grim_check", GOOD_ARGS["grim_check"], ToolContext(run_id="run-b"))
    assert len(harness.steps(RUN)) == 1 and len(harness.steps("run-b")) == 1


# ------------------------------------------------------------------------- find_contradicting_evidence


class SearchStub:
    def __init__(self, per_query: list[list[Any]]) -> None:
        self.per_query = per_query
        self.calls: list[dict[str, Any]] = []

    def __call__(self, conn, embedder, query, *, k, evidence_tiers, gene_id=None, min_score=None):
        self.calls.append({"query": query, "tiers": list(evidence_tiers), "min_score": min_score})
        index = len(self.calls) - 1
        return list(self.per_query[index]) if index < len(self.per_query) else []


def test_contradict_nothing_found_message_and_no_chunks_recorded(monkeypatch):
    monkeypatch.setattr(cd, "hybrid_search", SearchStub([]))
    conn = FakeConn(321)
    harness = Harness(conn_factory=lambda: conn)
    data = harness.ok("find_contradicting_evidence", GOOD_ARGS["find_contradicting_evidence"])
    assert data["status"] == "nothing_found"
    assert data["message"] == "no contradicting evidence found in the indexed corpus of 321 documents."
    assert harness.session.retrieved_ids == frozenset()
    assert conn.closed is True
    _assert_head_and_provenance(data, "find_contradicting_evidence")


def test_contradict_uses_the_settings_floor_or_the_default(monkeypatch):
    stub = SearchStub([])
    monkeypatch.setattr(cd, "hybrid_search", stub)
    Harness(conn_factory=lambda: FakeConn(1)).ok("find_contradicting_evidence", GOOD_ARGS["find_contradicting_evidence"])
    assert {c["min_score"] for c in stub.calls} == {DEFAULT_RETRIEVAL_MIN_SCORE}
    stub.calls.clear()
    settings = Settings(retrieval_min_score=0.5)
    Harness(conn_factory=lambda: FakeConn(1), settings=settings).ok(
        "find_contradicting_evidence", GOOD_ARGS["find_contradicting_evidence"])
    assert {c["min_score"] for c in stub.calls} == {0.5}


def test_contradict_shows_tier_and_records_candidates_with_full_text(monkeypatch):
    long_text = "APOE4 did not increase amyloid. " * 100  # > 1,200 characters
    monkeypatch.setattr(cd, "hybrid_search", SearchStub([
        [chunk(1, tier="computational_prediction", text=long_text)], [chunk(2, tier="database")],
        [chunk(3, tier="literature")]]))
    harness = Harness(conn_factory=lambda: FakeConn(40))
    data = harness.ok("find_contradicting_evidence", GOOD_ARGS["find_contradicting_evidence"])
    tiers = {c["chunk_id"]: c["evidence_tier"] for c in data["candidates"]}
    assert tiers == {1: "computational_prediction", 2: "database", 3: "literature"}
    assert data["tiers_searched"] == ["computational_prediction", "database", "literature"]
    shown = next(c for c in data["candidates"] if c["chunk_id"] == 1)
    assert len(shown["text"]) <= ct.MAX_CANDIDATE_TEXT and shown["text"].endswith("...")
    assert harness.session.retrieved_ids == frozenset({1, 2, 3})
    assert harness.session.get(1).text == long_text  # the session keeps the full text for the quote check
    assert "retrieved" not in data


def test_contradict_only_chunks_shown_to_the_model_become_citable(monkeypatch):
    """Thirty long candidates cannot fit the output budget: rows are dropped whole, and a dropped chunk must
    NOT be recorded in the RetrievalSession, or the model could cite a passage it never saw."""
    text = "Lorem ipsum APOE4 amyloid null result passage. " * 40
    per_query = [[chunk(q * 10 + i, text=text + str(q * 10 + i)) for i in range(10)] for q in range(4)]
    monkeypatch.setattr(cd, "hybrid_search", SearchStub(per_query))
    harness = Harness(conn_factory=lambda: FakeConn(99))
    data = harness.ok("find_contradicting_evidence", {"claim_text": "APOE4 increases amyloid", "k": 10})
    shown = {c["chunk_id"] for c in data["candidates"]}
    assert data["candidates_omitted"] > 0
    assert len(shown) + data["candidates_omitted"] == 30
    assert harness.session.retrieved_ids == frozenset(shown)
    (search,) = harness.record.contradictions(RUN)
    never_shown = {c.chunk_id for c in search.retrieved} - shown
    assert never_shown and never_shown.isdisjoint(harness.session.retrieved_ids)
    # Not even the ten chunks past the 30-candidate cap are recorded.
    all_ids = {c.chunk_id for q in per_query for c in q}
    assert len(all_ids) == 40
    assert len(harness.session.retrieved_ids) < 30


def test_contradict_scores_shown_at_4_sig_figs_and_recorded_at_full_precision(monkeypatch):
    monkeypatch.setattr(cd, "hybrid_search", SearchStub([[chunk(1, score=0.0163934426229508)]]))
    harness = Harness(conn_factory=lambda: FakeConn(5))
    data = harness.ok("find_contradicting_evidence", GOOD_ARGS["find_contradicting_evidence"])
    assert data["candidates"][0]["score"] == 0.01639
    (search,) = harness.record.contradictions(RUN)
    assert search.candidates[0].score == 0.0163934426229508


def test_contradict_database_failure_is_an_error_that_does_not_leak_the_dsn(monkeypatch):
    monkeypatch.setattr(cd, "hybrid_search", SearchStub([]))

    def broken() -> Any:
        raise OSError("could not connect to postgresql://bio:s3cret@127.0.0.1/bioagents")

    harness = Harness(conn_factory=broken)
    result = harness.run("find_contradicting_evidence", GOOD_ARGS["find_contradicting_evidence"])
    assert result.ok
    data = result.data
    assert data["status"] == "error"
    assert "s3cret" not in result.content and "postgresql://" not in result.content
    assert harness.record.contradictions(RUN) == []
    assert harness.session.retrieved_ids == frozenset()


def test_contradict_embedder_or_search_failure_is_an_error_not_nothing_found(monkeypatch):
    from bioagents.llm.errors import LLMTimeoutError

    def failing(*a: Any, **k: Any) -> Any:
        raise LLMTimeoutError("embedding timed out")

    monkeypatch.setattr(cd, "hybrid_search", failing)
    harness = Harness(conn_factory=lambda: FakeConn(5))
    data = harness.ok("find_contradicting_evidence", GOOD_ARGS["find_contradicting_evidence"])
    assert data["status"] == "error"
    assert "no contradicting evidence" not in data["message"]
