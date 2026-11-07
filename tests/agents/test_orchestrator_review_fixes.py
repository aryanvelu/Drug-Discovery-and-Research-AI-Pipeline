"""Agent 19 code-review fixes (contract 19.5), each with a rejected and an accepted twin.

Reuses the fake world of `tests/agents/test_orchestrator.py` (fake LLM, fake specialists, in-memory ledger) and
the adapter fakes of `tests/orchestrator/test_adapters.py`. No network: `check_retraction` is always stubbed.
"""
from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

from bioagents.agents import orchestrator as orch
from bioagents.agents.orchestrator import CLOUD_GPU_RE, KeptSentence, review_statements, sentence_failure
from bioagents.llm.types import LLMRequest, Message
from bioagents.orchestrator import adapters
from bioagents.orchestrator.adapters import run_specialist
from tests.agents.test_orchestrator import (
    HAPPY_PLAN,
    LIT_Q,
    RUN,
    World,
    draft,
    end,
    lit,
    result,
    route,
)
from tests.orchestrator.reports import BUILDERS
from tests.orchestrator.test_adapters import (  # noqa: F401  (fixtures used by name)
    curated,
    env,
    install,
    ledger_calls,
    offline,
    parent_logger,
    parent_sink,
    returning,
    task,
)


@pytest.fixture(autouse=True)
def no_retraction_network(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    """Every retraction check answers none_found unless a test says otherwise; nothing reaches the network."""
    calls: list[dict[str, Any]] = []

    def fake(doi: Any = None, pmid: Any = None, **kw: Any) -> Any:
        calls.append({"doi": doi, "pmid": pmid})
        return SimpleNamespace(status="none_found", message="none found")

    monkeypatch.setattr(orch, "check_retraction", fake)
    return calls


def failure(text: str, entries: dict[int, Any]) -> str | None:
    return sentence_failure(text, entries)[0]


# =================================================================== 1. marker-free sentences are not reviewed


def test_a_marker_free_sentence_is_not_sent_to_the_critic_but_a_cited_one_is() -> None:
    entries = {2: lit(2, "TREM2 is expressed by microglia.", 20, "TREM2 is expressed by microglia")}
    kept = [KeptSentence("summary", "The evidence on this question is limited.", ()),
            KeptSentence("summary", "TREM2 is expressed by microglia [L2].", (2,))]
    statements = review_statements(kept, entries)
    assert [s.text for s in statements] == ["TREM2 is expressed by microglia ."]  # marker stripped
    assert statements[0].citations


def test_a_draft_with_a_marker_free_sentence_finalises_and_keeps_it(tmp_path, monkeypatch) -> None:
    reviewed: list[Any] = []

    def review(env: Any, t: Any) -> Any:
        reviewed.append(t)
        return result("critique", verdict="pass")

    script = [HAPPY_PLAN, end(), draft(summary=["The evidence on this question is limited.",
                                                "TREM2 is expressed by microglia [L2]."]), end()]
    w = World(tmp_path, monkeypatch, script, behaviours={"critique": review})
    report = w.run()
    assert report.status == "ok" and report.finalised
    assert [s.text for s in reviewed[0].statements] == ["TREM2 is expressed by microglia ."]
    assert "The evidence on this question is limited." in report.markdown_path.read_text()


def test_a_draft_with_only_marker_free_sentences_is_not_reviewed_or_finalised(tmp_path, monkeypatch) -> None:
    script = [HAPPY_PLAN, end(), draft(summary=["The evidence on this question is limited."]), end()]
    w = World(tmp_path, monkeypatch, script)
    report = w.run()
    assert report.status == "error" and not report.finalised
    assert "critique" not in w.agents_called


# =================================================================== 2. one cited entry holds everything


TREM2 = lit(4, "TREM2 expression is higher in AD microglia.", 40, "TREM2 expression is higher")
APOE = lit(9, "APOE expression is 2.1-fold higher.", 90, "APOE expression is 2.1-fold higher")
TREM2_21 = lit(5, "TREM2 expression is 2.1-fold higher in AD microglia.", 50, "TREM2 expression is 2.1-fold higher")


def test_numbers_and_symbols_pooled_across_entries_are_refused() -> None:
    reason = failure("TREM2 expression is 2.1-fold higher [L4][L9].", {4: TREM2, 9: APOE})
    assert reason and "no single cited entry" in reason


def test_one_entry_holding_number_and_symbol_together_is_accepted() -> None:
    assert failure("TREM2 expression is 2.1-fold higher [L5][L9].", {5: TREM2_21, 9: APOE}) is None
    assert failure("TREM2 expression is 2.1-fold higher [L5].", {5: TREM2_21}) is None  # single marker unchanged


# =================================================================== 4. overclaim and causal wording


ASSOC = lit(6, "TREM2 is associated with microglial activation.", 60, "TREM2 is associated")
CAUSE = lit(7, "TREM2 loss causes microglial dysfunction.", 70, "TREM2 loss causes microglial dysfunction")


@pytest.mark.parametrize("bad", [
    "TREM2 is definitively associated with microglial activation [L6].",
    "This proves the point.",  # no marker needed to be refused
])
def test_an_overclaiming_sentence_is_refused(bad: str) -> None:
    reason = failure(bad, {6: ASSOC})
    assert reason and "overclaiming" in reason


def test_a_negated_certainty_word_is_accepted() -> None:
    assert failure("The study could not confirm that TREM2 is associated with microglial activation [L6].",
                   {6: ASSOC}) is None


def test_causal_wording_without_a_causal_cited_entry_is_refused() -> None:
    reason = failure("TREM2 causes microglial activation [L6].", {6: ASSOC})
    assert reason and "no cited entry states causation" in reason


def test_causal_wording_with_a_causal_cited_entry_is_accepted() -> None:
    assert failure("TREM2 loss causes microglial dysfunction [L7].", {7: CAUSE}) is None


# =================================================================== 5. agent-2 route retraction check


def _lit_world(tmp_path: Any, monkeypatch: pytest.MonkeyPatch, statuses: dict[str, str]) -> tuple[World, list]:
    calls: list[dict[str, Any]] = []

    def fake(doi: Any = None, pmid: Any = None, **kw: Any) -> Any:
        calls.append({"doi": doi, "pmid": pmid})
        status = statuses.get(doi or pmid, "none_found")
        return SimpleNamespace(status=status, message=f"{status}: recorded by Crossref")

    monkeypatch.setattr(orch, "check_retraction", fake)
    return World(tmp_path, monkeypatch, [route("literature_qa")], ids={"literature_qa": [1, 2]}), calls


def test_a_retracted_cited_paper_blocks_the_agent2_route(tmp_path, monkeypatch) -> None:
    w, calls = _lit_world(tmp_path, monkeypatch, {"10.1038/s100": "retracted"})
    report = w.run(LIT_Q)
    assert report.status == "blocked" and not report.finalised
    assert report.markdown_path == w.out / f"{RUN}.BLOCKED.md"
    assert any("document 100" in b and "retracted" in b for b in report.blockers)
    text = report.markdown_path.read_text()
    assert "## Blockers" in text and orch.UNREVIEWED_NOTE in text
    assert {c["doi"] or c["pmid"] for c in calls} == {"10.1038/s100", "123456"}
    assert report.steps_used == 1  # code only: no model call for the check


def test_clean_cited_papers_finalise_the_agent2_route(tmp_path, monkeypatch) -> None:
    w, _ = _lit_world(tmp_path, monkeypatch, {})
    report = w.run(LIT_Q)
    assert report.status == "ok" and report.finalised and report.blockers == []
    text = report.markdown_path.read_text()
    assert orch.UNREVIEWED_NOTE in text and "Retraction status not confirmed" not in text


def test_an_unknown_retraction_status_is_stated_not_blocking(tmp_path, monkeypatch) -> None:
    w, _ = _lit_world(tmp_path, monkeypatch, {"123456": "unknown"})
    report = w.run(LIT_Q)
    assert report.status == "ok"
    assert "Retraction status not confirmed for: document 200 (PMID 123456): unknown" in \
        report.markdown_path.read_text()


def test_a_failing_retraction_check_is_unknown_never_none_found(tmp_path, monkeypatch) -> None:
    def boom(**kw: Any) -> Any:
        raise RuntimeError("network down")

    w = World(tmp_path, monkeypatch, [route("literature_qa")], ids={"literature_qa": [1, 2]})
    monkeypatch.setattr(orch, "check_retraction", boom)
    report = w.run(LIT_Q)
    assert report.status == "ok"
    assert "document 100 (DOI 10.1038/s100): unknown" in report.markdown_path.read_text()


# =================================================================== 6. ledger only for an ok specialist


@pytest.mark.parametrize("status", ["error", "max_steps", "refused"])
def test_a_non_ok_specialist_writes_no_ledger_entries(monkeypatch, env, ledger_calls, curated, status) -> None:
    install(monkeypatch, "genomics", returning(BUILDERS["genomics"](status=status)))
    res = run_specialist(env, task("genomics"))
    assert ledger_calls == [] and res.ledger_ids == []
    assert res.status == status


@pytest.mark.parametrize("agent, status", [("genomics", "ok"), ("genomics", "not_found"),
                                           ("literature_qa", "answered")])
def test_an_ok_specialist_writes_its_ledger_entries(monkeypatch, env, ledger_calls, curated, agent, status) -> None:
    install(monkeypatch, agent, returning(BUILDERS[agent](status=status)))
    res = run_specialist(env, task(agent))
    assert len(ledger_calls) == 1 and res.ledger_ids


# =================================================================== 7. an error on an ok result is listed


def _run_stub(tmp_path: Any) -> Any:
    return SimpleNamespace(not_completed=[])


def test_an_ok_result_with_an_error_is_listed_and_a_clean_one_is_not(tmp_path) -> None:
    run = _run_stub(tmp_path)
    orch._note_incomplete(run, "Variants", result("variant", status="ok", error="ledger write failed (X)"))
    orch._note_incomplete(run, "Docking", result("dock", status="ok"))
    assert run.not_completed == ["Variants (variant): ok, but ledger write failed (X)"]


# =================================================================== 9 and 13. agent 17 ledger sentences


def _design_report(*, effect_result: str | None, sample_output: dict[str, Any]) -> Any:
    plan = SimpleNamespace(
        n_biological=12, n_technical=3, sample_size_tool="power_sample_size", sample_size_result_id="R1",
        effect_size=SimpleNamespace(statement="Assumed effect size d = 0.8, no source.",
                                    effect_size_result_id=effect_result),
        statements=[],
    )
    results = [SimpleNamespace(result_id="R1", tool="power_sample_size", output=sample_output),
               SimpleNamespace(result_id="R2", tool="effect_size_convert", output={})]
    return SimpleNamespace(claims=[], plan=plan, results=results)


POWER_OUT = {"n_meaning": "biological units in group 1; group 2 has ceil(ratio x n)", "n_biological_total": 24}


def test_the_sample_size_sentence_says_per_group_or_total() -> None:
    entries = adapters._extract_design(_design_report(effect_result=None, sample_output=POWER_OUT), "design")
    text = entries[0].claim_text
    assert "n_biological 12" in text and "biological units in group 1" in text and "n_biological_total 24" in text


def test_the_rnaseq_sample_size_sentence_says_per_group() -> None:
    out = {"n_per_group": 12, "n_total": 24}
    text = adapters._extract_design(_design_report(effect_result=None, sample_output=out), "design")[0].claim_text
    assert "per group" in text and "n_total 24" in text


def test_an_effect_size_without_its_own_result_is_not_ledgered() -> None:
    entries = adapters._extract_design(_design_report(effect_result=None, sample_output=POWER_OUT), "design")
    assert [e.claim_text for e in entries if "effect size" in e.claim_text] == []
    assert len(entries) == 1


def test_an_effect_size_with_its_convert_result_is_ledgered_under_that_result() -> None:
    entries = adapters._extract_design(_design_report(effect_result="R2", sample_output=POWER_OUT), "design")
    effect = [e for e in entries if "effect size" in e.claim_text]
    assert len(effect) == 1 and effect[0].source_ref == "tool:effect_size_convert:R2"


# =================================================================== 11. blockers survive a budget stop


def _review_that_hits_the_budget(blockers: list[str]) -> Any:
    def review(env: Any, t: Any) -> Any:
        env.llm._budget.max_steps = env.llm._budget.steps  # the review's first model call reaches the limit
        try:
            env.llm.complete(LLMRequest(model="claude-haiku-5-5", system="s",
                                        messages=[Message(role="user", content="q")]))
        except orch.BudgetExceeded:
            return result("critique", status="error", error="BudgetExceeded", blockers=blockers)
        raise AssertionError("the budget should have stopped this call")

    return review


def test_a_budget_stop_during_review_keeps_the_code_blockers(tmp_path, monkeypatch) -> None:
    script = [HAPPY_PLAN, end(), draft(summary=["TREM2 is expressed by microglia [L2]."]), end()]
    w = World(tmp_path, monkeypatch, script, behaviours={"critique": _review_that_hits_the_budget(["statement 0 (retraction): retracted"])})
    report = w.run()
    assert report.status == "budget_stopped"
    assert report.blockers == ["statement 0 (retraction): retracted"]
    assert "statement 0 (retraction): retracted" in report.markdown_path.read_text()


def test_a_budget_stop_during_review_without_blockers_lists_none(tmp_path, monkeypatch) -> None:
    script = [HAPPY_PLAN, end(), draft(summary=["TREM2 is expressed by microglia [L2]."]), end()]
    w = World(tmp_path, monkeypatch, script, behaviours={"critique": _review_that_hits_the_budget([])})
    report = w.run()
    assert report.status == "budget_stopped" and report.blockers == []
    assert "## Blockers" not in report.markdown_path.read_text()


# =================================================================== 12. cloud-GPU pattern, narrowed


@pytest.mark.parametrize("text", [
    "Run AlphaFold-Multimer on TREM2 with TYROBP.",
    "Predict the complex with ColabFold.",
    "Run molecular dynamics of the TREM2 ectodomain.",
    "Predict the structure of the TREM2-TYROBP complex.",
    "Run AlphaFold on the TREM2 ectodomain.",
    "Use a cloud GPU to model the dimer.",
])
def test_structure_prediction_and_simulation_are_refused(text: str) -> None:
    assert CLOUD_GPU_RE.search(text)


@pytest.mark.parametrize("text", [
    "Compare the PDB structure with the AlphaFold DB structure prediction.",
    "Does the precomputed AlphaFold model agree with the paper?",
    "Check the residue in AlphaFold DB.",
    "Is a GPU needed to read the PDB file?",
    "Run AlphaFold DB lookups for TREM2.",
])
def test_alphafold_db_and_bare_gpu_mentions_are_accepted(text: str) -> None:
    assert CLOUD_GPU_RE.search(text) is None
