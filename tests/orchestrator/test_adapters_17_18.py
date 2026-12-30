"""Agent 19's adapters for agents 17 (design) and 18 (critique), with mocked entry points (contract 19.3, 19.4).

Agent 17's plan numbers are ledgered as computations on the design tool result each rests on; agent 18's items
are ledgered as critique entries only (the critic adds no facts), and its verdict and blockers ride on the
AgentResult so agent 19 sees a blocker even when the ledger write fails. No network, database or model.
"""
from __future__ import annotations

from typing import Any

import pytest

from bioagents.orchestrator import adapters
from bioagents.orchestrator.adapters import _extract_critique, _extract_design, critique_blockers, run_specialist
from bioagents.orchestrator.models import ReportStatement, SpecialistTask
from tests.orchestrator.reports import CLAIM, LIT_EXPECTED, META, QUOTE, RUN
from tests.orchestrator.test_adapters import (  # noqa: F401  (fixtures)
    build_env,
    curated,
    env,
    ledger_calls,
    offline,
    parent_logger,
    parent_sink,
)

PRED = "computational_prediction"


# ====================================================================== report builders


def design_report(*, statements: list[tuple[str, str]] | None = None, effect_result_id: str | None = "r2",
                  status: str = "ok", with_plan: bool = True, claims: list[Any] | None = None) -> Any:
    from bioagents.agents.experiment_designer import (
        DesignResult,
        ExperimentDesignReport,
        ProposedEffectSize,
        ProposedPlan,
        ResultStatement,
    )

    results = [
        DesignResult(result_id="r1", tool="power_sample_size", status="ok", after_search=True, arguments={},
                     output={"n_per_group": 12}),
        DesignResult(result_id="r2", tool="effect_size_convert", status="ok", after_search=True, arguments={},
                     output={"d": 0.8}),
    ]
    if statements is None:
        statements = [("r1", "Power 0.8 needs 12 biological replicates per group."), ("r9", "An orphan statement.")]
    plan = ProposedPlan(
        hypothesis="TREM2 knockdown reduces phagocytosis.", design="two-group", assays=[], n_biological=12,
        n_technical=3, sample_size_result_id="r1", sample_size_tool="power_sample_size",
        effect_size=ProposedEffectSize(basis="assumed", value=0.8, label="assumed, no source",
                                       statement="Assumed effect size d = 0.8 (assumed, no source).",
                                       effect_size_result_id=effect_result_id),
        sensitivity=[], controls=[], randomisation="r", blinding="b", plate_layout_result_id=None,
        analysis_plan="a", assumptions=[],
        statements=[ResultStatement(result_ref=ref, statement=text) for ref, text in statements],
        literature_status="found",
    )
    return ExperimentDesignReport(status=status, claims=[CLAIM] if claims is None else claims,
                                  plan=plan if with_plan else None, results=results)


def item(index: int, check: str, severity: str, finding: str, fix: str = "", origin: str = "code") -> Any:
    from bioagents.agents.hypothesis_critic import CritiqueItem

    return CritiqueItem(statement_index=index, check=check, severity=severity, finding=finding, required_fix=fix,
                        evidence=[QUOTE, META], origin=origin)


def critique_report(*, verdict: str = "blocked", items: list[Any] | None = None, status: str = "ok") -> Any:
    from bioagents.agents.hypothesis_critic import CritiqueResult

    if items is None:
        items = [item(0, "retraction", "blocker", "The cited paper is retracted.", "Remove the claim."),
                 item(1, "tier_and_wording", "minor", "", origin="model"),
                 item(1, "citation", "blocker", "Quote not found in chunk 5.")]
    return CritiqueResult(status=status, verdict=verdict, mode="report", items=items)


def install(monkeypatch: pytest.MonkeyPatch, module: str, name: str, report: Any,
            llm_steps: list[dict[str, Any]] | None = None) -> list[dict[str, Any]]:
    import importlib

    calls: list[dict[str, Any]] = []

    def fake(*args: Any, **kwargs: Any) -> Any:
        calls.append({"args": args, "kwargs": kwargs})
        for step in llm_steps or ():
            kwargs["logger"].log("llm", step["model"], {}, meta={"model": step["model"], "usage": step["usage"]})
        return report

    monkeypatch.setattr(importlib.import_module(module), name, fake)
    return calls


def install_design(monkeypatch, report, **kw):
    return install(monkeypatch, "bioagents.agents.experiment_designer", "design_experiment", report, **kw)


def install_critique(monkeypatch, report, **kw):
    return install(monkeypatch, "bioagents.agents.hypothesis_critic", "critique", report, **kw)


DESIGN_TASK = SpecialistTask(agent="design", question="TREM2 knockdown reduces phagocytosis.", gene="TREM2")
CRITIQUE_TASK = SpecialistTask(agent="critique", question="APOE4 carriers show higher amyloid PET signal.")


def kinds(entries: list[Any]) -> list[tuple[str, str, str, str | None]]:
    return [(e.kind, e.evidence_tier, e.source_ref, e.quote) for e in entries]


# ====================================================================== agent 17: _extract_design


def test_design_ledgers_literature_claims_then_plan_computations() -> None:
    entries = _extract_design(design_report(), "design")
    assert kinds(entries) == LIT_EXPECTED + [
        ("computation", PRED, "tool:power_sample_size:r1", None),      # the sample size sentence
        ("computation", PRED, "tool:effect_size_convert:r2", None),    # the effect size, on its own result
        ("computation", PRED, "tool:power_sample_size:r1", None),      # statement on r1
    ]
    assert all(e.produced_by == "design" for e in entries)


def test_the_sample_size_sentence_carries_the_plans_own_numbers_and_says_computational() -> None:
    sample = _extract_design(design_report(), "design")[2]
    assert "n_biological 12 and n_technical 3" in sample.claim_text
    assert "computational prediction" in sample.claim_text and "nothing has been run" in sample.claim_text
    assert "power_sample_size result r1" in sample.claim_text


def test_a_statement_naming_a_result_that_does_not_exist_is_not_ledgered(caplog) -> None:
    entries = _extract_design(design_report(), "design")
    assert "An orphan statement." not in [e.claim_text for e in entries]
    assert "not among its results" in caplog.text


def test_an_effect_size_without_its_own_result_is_not_ledgered() -> None:
    """Review fix 13: an effect-size statement with no usable effect_size_convert result is skipped rather than
    filed under the sample-size result (a different tool result than its source)."""
    for missing in (None, "r42"):
        entries = _extract_design(design_report(effect_result_id=missing, statements=[]), "design")
        assert not [e for e in entries if e.claim_text.startswith("Assumed effect size")]
    entries = _extract_design(design_report(statements=[]), "design")
    assert [e for e in entries if e.claim_text.startswith("Assumed effect size")]  # twin: with its own result


def test_a_design_without_a_plan_ledgers_only_its_literature_claims() -> None:
    assert kinds(_extract_design(design_report(with_plan=False), "design")) == LIT_EXPECTED


def test_a_blank_statement_is_skipped() -> None:
    entries = _extract_design(design_report(statements=[("r1", "...")], claims=[]), "design")
    assert "..." not in [e.claim_text for e in entries]


def test_every_design_computation_is_a_prediction_with_no_quote() -> None:
    for entry in _extract_design(design_report(), "design")[2:]:
        assert entry.kind == "computation" and entry.evidence_tier == PRED and entry.quote is None


def test_design_task_reaches_agent_17_with_its_gene(monkeypatch, env, ledger_calls, curated) -> None:
    calls = install_design(monkeypatch, design_report())
    result = run_specialist(env, DESIGN_TASK)
    (call,) = calls
    assert call["args"][3] == DESIGN_TASK.question and call["kwargs"]["gene"] == "TREM2"
    assert result.status == "ok" and result.error is None
    assert kinds(ledger_calls[0]["entries"])[:2] == LIT_EXPECTED
    assert result.verdict is None and result.blockers == []  # only agent 18's adapter sets these
    assert curated == []  # agent 17 has no findings, nothing goes to agent 4


# ====================================================================== agent 18: _extract_critique


def test_critique_writes_critique_entries_only_and_adds_no_facts() -> None:
    entries = _extract_critique(critique_report(), "critique")
    assert [e.kind for e in entries] == ["critique"] * 3
    # the items carry a quote and a metadata citation as evidence; neither becomes a chunk_ref or metadata entry
    assert all(e.quote is None for e in entries)
    assert [e.source_ref for e in entries] == [
        "agent18:statement:0:retraction:blocker:code",
        "agent18:statement:1:tier_and_wording:minor:model",
        "agent18:statement:1:citation:blocker:code",
    ]
    assert entries[0].claim_text == "The cited paper is retracted. Required fix: Remove the claim."
    assert entries[1].claim_text == "tier_and_wording check, severity minor"  # an empty finding still says what fired


def test_a_critique_with_no_items_writes_nothing() -> None:
    assert _extract_critique(critique_report(verdict="pass", items=[]), "critique") == []


def test_critique_blockers_lists_every_blocker_and_nothing_else() -> None:
    assert critique_blockers(critique_report()) == [
        "statement 0 (retraction): The cited paper is retracted.",
        "statement 1 (citation): Quote not found in chunk 5.",
    ]


def test_verdict_and_blockers_are_copied_onto_the_result(monkeypatch, env, ledger_calls, curated) -> None:
    install_critique(monkeypatch, critique_report())
    result = run_specialist(env, CRITIQUE_TASK)
    assert result.agent == "critique" and result.verdict == "blocked"
    assert result.blockers == critique_blockers(critique_report())
    assert [e.kind for e in ledger_calls[0]["entries"]] == ["critique"] * 3


def test_verdict_and_blockers_survive_a_failed_ledger_write(monkeypatch, env, curated) -> None:
    def broken(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("could not connect to postgresql://postgres:s3cr3t@db/x")

    monkeypatch.setattr(adapters, "write_ledger", broken)
    install_critique(monkeypatch, critique_report())
    result = run_specialist(env, CRITIQUE_TASK)
    assert result.ledger_ids == [] and result.error and result.error.startswith("ledger write failed")
    assert result.verdict == "blocked" and len(result.blockers) == 2
    assert "s3cr3t" not in result.model_dump_json()


def test_accepted_twin_a_passing_critique_has_no_blockers(monkeypatch, env, ledger_calls, curated) -> None:
    install_critique(monkeypatch, critique_report(verdict="pass", items=[item(0, "numbers", "info", "ok")]))
    result = run_specialist(env, CRITIQUE_TASK)
    assert result.verdict == "pass" and result.blockers == []


def test_a_claim_task_sends_the_claim_text_and_a_report_task_sends_the_statements(monkeypatch, env, ledger_calls,
                                                                                curated) -> None:
    calls = install_critique(monkeypatch, critique_report(verdict="pass", items=[]))
    run_specialist(env, CRITIQUE_TASK)
    statements = [ReportStatement(text="TREM2 is expressed by microglia.", citations=[QUOTE]),
                  ReportStatement(text="A computed score.", evidence_tier=PRED)]
    run_specialist(env, SpecialistTask(agent="critique", question="Review of a draft.", statements=statements))
    assert calls[0]["args"][3] == CRITIQUE_TASK.question
    target = calls[1]["args"][3]
    assert [s["text"] for s in target] == ["TREM2 is expressed by microglia.", "A computed score."]
    assert target[0]["citations"][0]["chunk_id"] == 5 and target[1]["evidence_tier"] == PRED
    assert all(call["kwargs"]["critic_http"] is None for call in calls)


@pytest.mark.parametrize("field, value", [("gene", "TREM2"), ("hgnc_id", "HGNC:17761"), ("smiles", ["CCO"])])
def test_critique_takes_no_other_field(field: str, value: Any) -> None:
    from pydantic import ValidationError

    with pytest.raises(ValidationError):
        SpecialistTask(agent="critique", question="q", **{field: value})


def test_only_critique_takes_statements() -> None:
    from pydantic import ValidationError

    with pytest.raises(ValidationError):
        SpecialistTask(agent="design", question="q", statements=[ReportStatement(text="x")])


# ====================================================================== cost


@pytest.mark.parametrize("agent, task, installer, report", [
    ("design", DESIGN_TASK, install_design, design_report),
    ("critique", CRITIQUE_TASK, install_critique, critique_report),
])
def test_cost_is_none_when_no_model_call_was_made(monkeypatch, env, ledger_calls, curated, agent, task, installer,
                                                  report) -> None:
    installer(monkeypatch, report())
    result = run_specialist(env, task)
    assert result.cost_usd is None and result.steps == 0 and result.usage == {}


def test_cost_is_estimated_from_measured_usage(monkeypatch, env, ledger_calls, curated) -> None:
    # Opus at $4/$20 (the superseded 5-5 id, still priced so a pinned id does not fail the budget closed):
    # $0.40 input + $0.20 output. Haiku's 200,000-token prompt is above its 100K threshold, so $0.50/M = $0.10.
    steps = [{"model": "claude-opus-5-5", "usage": {"input_tokens": 100_000, "output_tokens": 10_000}},
             {"model": "claude-haiku-5-5", "usage": {"input_tokens": 200_000}}]
    install_critique(monkeypatch, critique_report(), llm_steps=steps)
    result = run_specialist(env, CRITIQUE_TASK)
    assert result.steps == 2
    assert result.usage["claude-opus-5-5"]["input_tokens"] == 100_000
    assert result.cost_usd == pytest.approx(0.4 + 0.2 + 0.1)


def test_cost_is_none_when_a_model_has_no_price(monkeypatch, env, ledger_calls, curated) -> None:
    steps = [{"model": "claude-mystery-9", "usage": {"input_tokens": 1}}]
    install_design(monkeypatch, design_report(), llm_steps=steps)
    result = run_specialist(env, DESIGN_TASK)
    assert result.steps == 1 and result.cost_usd is None


def test_run_id_of_the_ledger_write_is_the_orchestrators(monkeypatch, env, ledger_calls, curated) -> None:
    install_design(monkeypatch, design_report())
    run_specialist(env, DESIGN_TASK)
    assert ledger_calls[0]["run_id"] == RUN
