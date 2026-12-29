"""Fixes from agent 19's first live run (run f74380cd-d468-4222-b971-366aacce0f16, "Is TREM2 a good therapeutic
target for Alzheimer's disease?"). No network, no database, no real model.

1. Agent 9's catalogue client could not reach the CELLxGENE curation API ("host not allowed").
2. Agent 7's tools refused to build: the gnomAD client was not spaced by Settings.gnomad_min_interval_s, and the
   variant client could not reach the normalisers. (Agent 8's `http` could not reach Ensembl either.)
3. Agent 12's ledger entries did not say which target-disease pair a score referred to.
4. The $1 budget was overrun to $1.4651: the check refused only after the cap was crossed.
5. Agent 2's prompt did not say that every digit-holding word (TREM2, R47H) must appear in the claim's quotes.
"""
from __future__ import annotations

import importlib
from pathlib import Path
from typing import Any

import pytest

from bioagents.agents.orchestrator import Budget, BudgetedLLM, BudgetExceeded, FIRST_CALL_INPUT_TOKENS
from bioagents.cli import Deps
from bioagents.config import Settings
from bioagents.llm.fake import FakeLLMClient, text_response
from bioagents.llm.types import LLMRequest, Message, Usage
from bioagents.orchestrator import adapters
from bioagents.orchestrator.models import SpecialistTask
from bioagents.steplog import MemorySink, StepLogger
from tests.agents.test_orchestrator import (
    HAIKU,
    OPUS,
    SONNET,
    World,
    draft,
    end,
    plan,
    ptask,
    result,
)

RUN = "11111111-2222-4333-8444-555555555555"


# ====================================================================== 1, 2: the clients each adapter builds


@pytest.fixture
def env(tmp_path: Path) -> adapters.SpecialistEnv:
    settings = Settings(ncbi_email="test@example.org")
    deps = Deps(settings=settings, cache_dir=tmp_path / "cache", work_dir=tmp_path / "work")
    log = StepLogger(RUN, [MemorySink()])
    return adapters.SpecialistEnv(deps=deps, conn_factory=lambda: None, embedder=object(), llm=object(),
                                  step_logger=log, curate=False)


def capture(monkeypatch: pytest.MonkeyPatch, module: str, name: str) -> list[tuple[Any, ...]]:
    """Replace one entry point with a recorder of its positional arguments (the clients)."""
    seen: list[tuple[Any, ...]] = []

    def fake(*args: Any, **kwargs: Any) -> None:
        seen.append(args)

    monkeypatch.setattr(importlib.import_module(module), name, fake)
    return seen


def reaches(client: Any, url: str) -> bool:
    try:
        client._check_url(url)
    except ValueError:
        return False
    return True


def test_singlecell_catalogue_client_reaches_the_cellxgene_api(env, monkeypatch) -> None:
    seen = capture(monkeypatch, "bioagents.agents.singlecell_analyst", "analyse_single_cell")
    adapters._call_singlecell(env, SpecialistTask(agent="singlecell", question="TREM2 in microglia"), env.step_logger)
    http, cxg = seen[0][3], seen[0][4]
    assert reaches(cxg, "https://api.cellxgene.cziscience.com/curation/v1/datasets")
    assert reaches(http, "https://rest.genenames.org/fetch/symbol/TREM2")  # HGNC and GTEx stay on the genomics client
    assert not reaches(cxg, "https://rest.genenames.org/fetch/symbol/TREM2")  # still host-limited


def test_variant_clients_pass_the_tools_own_checks(env, monkeypatch) -> None:
    from bioagents.variants.tools import _make_support

    seen = capture(monkeypatch, "bioagents.agents.variant_interpreter", "interpret_variant")
    adapters._call_variant(env, SpecialistTask(agent="variant", question="TREM2 R47H"), env.step_logger)
    http, gnomad = seen[0][3], seen[0][4]
    settings = env.deps.settings
    assert gnomad.min_interval_s == settings.gnomad_min_interval_s
    _make_support(http, gnomad, settings, None, None)  # raised "gnomAD client spacing 0.34s is below ..." before
    for url in ("https://reg.genome.network/allele", "https://rest.ensembl.org/vep/human/hgvs/x",
                "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi"):
        assert reaches(http, url), url


def test_variant_tools_would_have_refused_the_old_gnomad_client(env) -> None:
    """Non-vacuity: the spacing check is real and the old construction fails it."""
    from bioagents.variants.gnomad import GnomadHTTPClient
    from bioagents.variants.normalise import variant_http_client
    from bioagents.variants.tools import _make_support

    settings = env.deps.settings
    with pytest.raises(ValueError, match="gnomAD client spacing"):
        _make_support(variant_http_client(settings), GnomadHTTPClient(), settings, None, None)


def test_transcripts_client_reaches_ensembl(env, monkeypatch) -> None:
    seen = capture(monkeypatch, "bioagents.agents.transcript_analyst", "analyse_transcripts")
    adapters._call_transcripts(env, SpecialistTask(agent="transcripts", question="isoforms", gene="TREM2"),
                               env.step_logger)
    http, identity = seen[0][3], seen[0][4]
    assert reaches(http, "https://rest.ensembl.org/lookup/id/ENSG00000095970")
    assert reaches(identity, "https://rest.genenames.org/fetch/symbol/TREM2")


# ====================================================================== 3: agent 12's entries name their pair


def _ranked_report(disease_id_in_assessment: str = "MONDO_0004975") -> Any:
    from bioagents.agents.target_prioritiser import TargetAssessment, TargetPrioritisationReport
    from bioagents.targets.rank import RankComponent, RankedTarget, TargetRanking

    component = RankComponent(name="genetic_association", weight=1.0, datatypes=["genetic_association"], value=0.9,
                              weighted=0.9, present=True, text_mined=False)
    row = RankedTarget(rank=1, target_id="ENSG00000095970", target_symbol="TREM2", disease_id="MONDO_0004975",
                       disease_name="Alzheimer disease", opentargets_score=0.868, opentargets_rank=3,
                       priority_score=0.9, components=[component], genetic_score=0.9, text_mined_score=0.0,
                       statement="TREM2 ranks 1.")
    ranking = TargetRanking(disease_id="MONDO_0004975", disease_name="Alzheimer disease", release="25.09",
                            enable_indirect=False, weights={"genetic_association": 1.0}, rows=[row])
    assessment = TargetAssessment(target="TREM2", disease_id=disease_id_in_assessment,
                                  statement="Open Targets overall 0.868, led by genetic association.")
    return TargetPrioritisationReport(status="ok", rankings=[ranking], assessments=[assessment])


@pytest.mark.parametrize("disease_id", ["MONDO_0004975", "MONDO:0004975"])
def test_targets_claim_names_the_target_and_disease(disease_id: str) -> None:
    entries = adapters._extract_targets(_ranked_report(disease_id), "targets")
    assert len(entries) == 1
    assert entries[0].claim_text == ("TREM2 / Alzheimer disease (MONDO_0004975): Open Targets overall 0.868, led by "
                                     "genetic association.")
    assert entries[0].kind == "computation" and entries[0].evidence_tier == "computational_prediction"


def test_targets_claim_without_a_ranked_row_still_names_the_pair() -> None:
    from bioagents.agents.target_prioritiser import TargetAssessment, TargetPrioritisationReport

    report = TargetPrioritisationReport(status="ok", assessments=[
        TargetAssessment(target="TREM2", disease_id="MONDO_0004975", statement="Genetic evidence dominates.")])
    (entry,) = adapters._extract_targets(report, "targets")
    assert entry.claim_text == "TREM2 / MONDO_0004975: Genetic evidence dominates."


# ====================================================================== 4a: the projected check


def req(model: str = OPUS, turns: int = 1, opening: str = "q", system: str = "s", max_tokens: int = 16000) -> LLMRequest:
    """A request in one loop: the same opening message, `turns` messages long (1 = the loop's first call)."""
    messages = [Message(role="user", content=opening)]
    for i in range(1, turns):
        messages.append(Message(role="assistant" if i % 2 else "user", content=f"turn {i}"))
    return LLMRequest(model=model, system=system, messages=messages, max_tokens=max_tokens)


def usage(tokens_in: int = 0, tokens_out: int = 0, **extra: int) -> Any:
    return text_response("ok", usage=Usage(input_tokens=tokens_in, output_tokens=tokens_out, **extra))


def test_first_call_projects_twenty_thousand_input_tokens_plus_max_tokens() -> None:
    b = Budget.from_settings(Settings())
    assert FIRST_CALL_INPUT_TOKENS == 20_000
    # input priced at the cache-write rate, 1.25x the input price (contract 19.10)
    assert b.projected_cost(req(OPUS)) == pytest.approx((20_000 * 1.25 * 4.0 + 16_000 * 20.0) / 1e6)  # $0.42
    assert b.projected_cost(req(HAIKU, max_tokens=4000)) == pytest.approx(
        (20_000 * 1.25 * 0.10 + 4000 * 0.50) / 1e6)


def test_a_later_call_projects_the_previous_input_of_its_own_loop() -> None:
    b = Budget.from_settings(Settings())
    b.after_call(OPUS, Usage(input_tokens=150_000, cache_read_tokens=40_000, cache_write_tokens=5_000), req(OPUS))
    assert b.projected_cost(req(OPUS, turns=3)) == pytest.approx((195_000 * 1.25 * 4.0 + 16_000 * 20.0) / 1e6)
    # another loop (different opening message, or system prompt) is not confused with it
    assert b.projected_cost(req(OPUS, turns=3, opening="other")) == pytest.approx(0.42)
    assert b.projected_cost(req(OPUS, turns=3, system="other")) == pytest.approx(0.42)


def test_the_live_run_overrun_is_refused_before_it_is_sent() -> None:
    """Shaped on the live run: earlier work, then an Opus critique loop whose next call would be ~195k input tokens.

    Before the fix the second critique call was sent because the spend was still under $1, and it alone crossed
    the cap. Now it is refused, because spend + its projection (the loop's previous input + max_tokens) is over."""
    b = Budget.from_settings(Settings())
    fake = FakeLLMClient([usage(112_500), usage(60_000, 2_000), usage(195_000, 2_000)])
    llm = BudgetedLLM(fake, b)
    llm.complete(req(OPUS, opening="earlier work"))          # $0.45
    llm.complete(req(OPUS, opening="critique"))              # 0.45 + 0.40 projected fits; real cost $0.28 -> $0.73
    with pytest.raises(BudgetExceeded):
        llm.complete(req(OPUS, opening="critique", turns=3))  # 0.73 + (60k x $4 + 16k x $20)/1M = 1.29 > 1
    assert len(fake.requests) == 2
    assert b.cost_usd() == pytest.approx(0.73) and b.cost_usd() <= 1.0
    assert "would exceed report_max_usd" in (b.stop_reason or "")


def test_overrun_never_exceeds_the_cap_with_realistic_growing_loops() -> None:
    """A loop whose input grows each turn, as agent loops do: spend stops at or below the cap, never above it."""
    b = Budget.from_settings(Settings())
    sizes = [20_000, 45_000, 70_000, 95_000, 120_000, 145_000, 170_000, 195_000, 220_000]
    fake = FakeLLMClient([usage(n, 1_500) for n in sizes])
    llm = BudgetedLLM(fake, b)
    sent = 0
    with pytest.raises(BudgetExceeded):
        for turn, _ in enumerate(sizes):
            # each turn's real input is at most the previous turn's input plus 25k (a tool result), so the
            # projection uses the previous call's input; the 16k max_tokens output term covers the growth here
            llm.complete(req(OPUS, turns=1 + 2 * turn))
            sent += 1
    assert 0 < sent < len(sizes)
    assert b.cost_usd() <= 1.0
    assert "would exceed report_max_usd" in (b.stop_reason or "")


def test_many_cheap_calls_still_run_up_to_the_cap() -> None:
    b = Budget.from_settings(Settings())
    # $0.10 of Haiku each: a 200k-token prompt is above the 100K threshold, so $0.50/M (contract 20.2). Every
    # call, and their sum, sit in the same tier, so the arithmetic of "ten cheap calls reach the cap" is unchanged.
    fake = FakeLLMClient([usage(200_000) for _ in range(11)])
    llm = BudgetedLLM(fake, b)
    for _ in range(9):
        llm.complete(req(HAIKU))
    llm.complete(req(HAIKU))  # 0.90 + projected 0.01 fits
    with pytest.raises(BudgetExceeded):
        llm.complete(req(HAIKU))
    assert b.cost_usd() == pytest.approx(1.0) and len(fake.requests) == 10


def test_unknown_price_is_still_refused_before_any_request() -> None:
    b = Budget.from_settings(Settings())
    fake = FakeLLMClient([usage(0)])
    with pytest.raises(BudgetExceeded):
        BudgetedLLM(fake, b).complete(req("claude-mystery-9"))
    assert fake.requests == [] and "cost unknown" in (b.stop_reason or "")


# ====================================================================== 4b: the review reserve


def test_reserve_setting_default() -> None:
    assert Settings().report_review_reserve_usd == 0.35
    assert Budget.from_settings(Settings()).reserve_usd == 0.35


def test_planned_specialists_stop_at_the_reserve_but_the_review_may_start() -> None:
    b = Budget.from_settings(Settings())
    # $0.65, exactly 1.00 - 0.35: 1.3M prompt tokens at Haiku's above-100K rate of $0.50/M (contract 20.2)
    b.after_call(HAIKU, Usage(input_tokens=1_300_000))
    assert b.before_specialist(keep_reserve=True) is None
    b.after_call(HAIKU, Usage(input_tokens=100))        # just past
    reason = b.before_specialist(keep_reserve=True)
    assert reason and "reserve" in reason
    assert b.stop_reason is None                         # not a budget stop
    assert b.before_specialist() is None                 # the review is still allowed
    assert b.specialist_calls == 2


def test_a_zero_reserve_changes_nothing() -> None:
    b = Budget.from_settings(Settings(report_review_reserve_usd=0.0))
    b.after_call(HAIKU, Usage(input_tokens=1_980_000))  # $0.99 at the above-100K rate: inside the cap, no reserve
    assert b.before_specialist(keep_reserve=True) is None


def _spends(dollars_in_haiku_tokens: int, ids: list[int]) -> Any:
    def behaviour(env: Any, task: Any) -> Any:
        env.llm.complete(LLMRequest(model=HAIKU, system="specialist", messages=[Message(role="user", content="x")]))
        return result(task.agent, ids)
    return behaviour


def test_specialists_stop_at_the_reserve_and_draft_and_review_still_run(tmp_path, monkeypatch) -> None:
    """Scripted run: the first specialist passes the reserve, so the second is not started; drafting and agent 18's
    review still run, inside the cap. Drafting is on the cheap model here (see the next test for Opus)."""
    reviewed: list[Any] = []

    def review(env: Any, task: Any) -> Any:
        env.llm.complete(LLMRequest(model=HAIKU, system="critic", messages=[Message(role="user", content="r")]))
        reviewed.append(task)
        return result("critique", verdict="pass")

    script = [plan(ptask(), ptask("variant", "ClinVar on TREM2 R47H?", topic="Variants")), end(),
              # the literature specialist's own call: $0.70 on Haiku, as 1.4M prompt tokens at the above-100K rate
              # of $0.50/M (contract 20.2). What this test is about is the $0.70, not the token count.
              usage(1_400_000),
              draft(topics=[("Literature", ["TREM2 is expressed by microglia [L2]."])]), end(),
              usage(100_000)]    # the review's call
    settings = Settings(reasoning_model=HAIKU)
    w = World(tmp_path, monkeypatch, script, settings=settings, ids={"variant": [4]},
              behaviours={"literature_qa": _spends(1_400_000, [2]), "critique": review})
    report = w.run()
    assert w.agents_called == ["literature_qa", "critique"]
    assert any("Variants (variant): not started" in item and "drafting and review" in item
               for item in report.not_completed)
    assert reviewed and report.status == "ok" and report.budget_stop_reason is None
    assert report.cost_usd is not None and report.cost_usd <= 1.0


def test_a_long_haiku_specialist_prompt_now_costs_five_times_as_much_and_stops_the_review(tmp_path,
                                                                                         monkeypatch) -> None:
    """The behaviour change of contract 20.2, pinned rather than papered over: the same scripted run with a
    7M-token Haiku specialist call, which the old flat price put at $0.70, now costs $3.50 and passes the $1 cap,
    so drafting and agent 18's review never start. Before the fix the report said the cap was respected."""
    reviewed: list[Any] = []

    def review(env: Any, task: Any) -> Any:
        reviewed.append(task)
        return result("critique", verdict="pass")

    script = [plan(ptask(), ptask("variant", "ClinVar on TREM2 R47H?", topic="Variants")), end(), usage(7_000_000)]
    w = World(tmp_path, monkeypatch, script, settings=Settings(reasoning_model=HAIKU), ids={"variant": [4]},
              behaviours={"literature_qa": _spends(7_000_000, [2]), "critique": review})
    report = w.run()
    assert w.agents_called == ["literature_qa"]  # no second specialist, and no review
    assert reviewed == []
    assert report.status == "budget_stopped" and "report_max_usd" in (report.budget_stop_reason or "")
    assert report.cost_usd == pytest.approx(3.5)  # 7,000,000 x $0.50/M, the rate Anthropic bills above 100K
    assert report.finalised is False


def test_with_opus_drafting_a_reserve_stop_cannot_overrun_the_cap(tmp_path, monkeypatch) -> None:
    """Opus as the writer (report_model, set explicitly: the default is Sonnet since contract 19.11): once the
    reserve is passed ($0.70, scripted as 1.4M Haiku prompt tokens at $0.50/M), an Opus draft call projects $0.42 ($0.10 input at the cache-write rate + $0.32 output) and is refused, so the report is
    budget-stopped, but the spend never crosses the cap (recorded for the owner: the UNCALIBRATED $0.35 reserve
    is smaller than one projected Opus call)."""
    script = [plan(ptask(), ptask("variant", "ClinVar on TREM2 R47H?", topic="Variants")), end(), usage(1_400_000)]
    w = World(tmp_path, monkeypatch, script, settings=Settings(report_model=OPUS), ids={"variant": [4]},
              behaviours={"literature_qa": _spends(0, [2])})
    report = w.run()
    assert w.agents_called == ["literature_qa"]
    assert report.status == "budget_stopped" and "would exceed report_max_usd" in (report.budget_stop_reason or "")
    assert report.cost_usd is not None and report.cost_usd <= 1.0


def test_with_sonnet_drafting_the_same_reserve_stop_still_drafts_and_reviews(tmp_path, monkeypatch) -> None:
    """The default writer, Sonnet ($2/$10, untiered): the same $0.70 spend leaves room for a draft call (projected about
    $0.21 for a first call), so drafting and the review run and the report is finalised inside the cap."""
    def review(env: Any, task: Any) -> Any:
        env.llm.complete(LLMRequest(model=HAIKU, system="critic", messages=[Message(role="user", content="r")]))
        return result("critique", verdict="pass")

    script = [plan(ptask(), ptask("variant", "ClinVar on TREM2 R47H?", topic="Variants")), end(), usage(1_400_000),
              draft(topics=[("Literature", ["TREM2 is expressed by microglia [L2]."])]), end(), usage(0)]
    w = World(tmp_path, monkeypatch, script, ids={"variant": [4]},
              behaviours={"literature_qa": _spends(0, [2]), "critique": review})
    report = w.run()
    assert w.settings.report_model == SONNET == "claude-sonnet-5-6"  # owner 2026-12-29, contract 20.2
    assert w.agents_called == ["literature_qa", "critique"]
    assert report.status == "ok", report.message
    assert report.cost_usd is not None and report.cost_usd <= 1.0


# ====================================================================== 5: agent 2's prompt states the rule


def test_literature_qa_prompt_states_the_identifier_rule() -> None:
    from bioagents.agents.literature_qa import SYSTEM_PROMPT

    lowered = SYSTEM_PROMPT.lower()
    assert "trem2" in lowered and "r47h" in lowered and "digit" in lowered
    assert "pick a quote that contains it, or leave it out of the statement" in lowered


def test_the_new_prompt_sentence_passes_the_wording_audit() -> None:
    """Agent 2 has no wording guard of its own; the new sentence is checked against agent 18's overclaim and causal
    patterns. (The prompt's older 'Never present ... as established fact' is a negated use, left as it was.)"""
    from bioagents.agents.literature_qa import SYSTEM_PROMPT
    from bioagents.critic.audit import CAUSAL_RE, OVERCLAIM_RE

    (line,) = [ln for ln in SYSTEM_PROMPT.splitlines() if "R47H" in ln]
    assert OVERCLAIM_RE.search(line) is None and CAUSAL_RE.search(line) is None
    # an accepted twin and a refused one, so the check is not vacuous
    assert OVERCLAIM_RE.search("This proves the quote is right.") is not None
