"""Agent 12, target prioritisation: adversarial tests from docs/CONTRACT.md 16, 16.0, 16.4, 16.7, 16.10.

The guarantees attacked here are the ones that would turn an aggregation of unequal evidence into a
confident claim about a drug target:

* an assessment must name a target this run actually ranked;
* a target Open Targets records no `genetic_association` evidence for may not be written about in genetic
  terms without an absence marker, and an absence is never "no evidence" and never "safe";
* a row whose only weighted evidence is text-mined must say "text-mined" or "co-mention";
* findings quote Open Targets' own numbers with the release, and our uncalibrated composite is never
  written back;
* `rollup_note()` travels with the report and states the cost of the indirect rollup.

No network, no model, no database: Open Targets answers through `httpx.MockTransport`, HGNC identity is
monkeypatched, retrieval runs against a fake connection factory, and the model is `FakeLLMClient`.
"""
from __future__ import annotations

import json
from typing import Any

import pytest

from bioagents.agents import target_prioritiser
from bioagents.agents.target_prioritiser import (
    SOURCE_AGENT,
    TargetPrioritisationReport,
    prioritise_targets,
)
from bioagents.config import Settings
from bioagents.genomics.ids import GeneIdentity
from bioagents.llm.fake import FakeLLMClient
from bioagents.retrieval.embedder import FakeEmbedder
from bioagents.retrieval.session import RetrievalSession
from bioagents.steplog import MemorySink, StepLogger
from bioagents.targets.models import INDIRECT_NOTE, SCORE_NOTE
from bioagents.targets.rank import WEIGHTS_NOTE
from tests.agents.wave6_fakes import (
    accepted,
    any_rejection,
    assert_assistant_content_replayed,
    assert_claude5_rules,
    blocks,
    call,
    done,
    graphql_router,
    ot_client,
    refusal,
    rejection,
    search,
    turn,
)
from tests.retrieval.helpers import FakeConnectionFactory, make_row, search_responder
from tests.targets.test_rank import (
    APOE,
    APOE_SCORES,
    APP,
    APP_SCORES,
    DISEASE,
    DISEASE_NAME,
    RELEASE,
    ot_payload,
)

TREM2 = "ENSG00000095970"
TREM2_SCORES = {"animal_model": 0.5}
CHUNK_TEXT = (
    "Amyloid precursor protein mutations segregate with early-onset disease in several pedigrees, and "
    "the trials of that pathway have so far failed to change the clinical course."
)
QUOTE = "mutations segregate with early-onset disease in several pedigrees"

IDENTITIES = {
    APP: GeneIdentity(hgnc_id="HGNC:620", symbol="APP", ensembl_id=APP),
    APOE: GeneIdentity(hgnc_id="HGNC:613", symbol="APOE", ensembl_id=APOE),
}


def payload_with_trem2() -> dict[str, Any]:
    rows = [
        {
            "score": 0.874,
            "target": {"id": APP, "approvedSymbol": "APP"},
            "datatypeScores": [{"id": name, "score": value} for name, value in APP_SCORES.items()],
        },
        {
            "score": 0.4,
            "target": {"id": APOE, "approvedSymbol": "APOE"},
            "datatypeScores": [{"id": name, "score": value} for name, value in APOE_SCORES.items()],
        },
        {
            "score": 0.2,
            "target": {"id": TREM2, "approvedSymbol": "TREM2"},
            "datatypeScores": [{"id": name, "score": value} for name, value in TREM2_SCORES.items()],
        },
    ]
    return ot_payload(rows=rows)


# --------------------------------------------------------------------------------- the run harness


class Run:
    """One `prioritise_targets` call with a scripted model and a canned Open Targets."""

    def __init__(
        self,
        script: list[Any],
        *,
        monkeypatch: pytest.MonkeyPatch,
        answer: Any = None,
        identities: dict[str, GeneIdentity] | None = None,
        query: str = "Which targets should we look at for Alzheimer disease?",
        settings: Settings | None = None,
        logger: StepLogger | None = None,
        rows: Any = None,
        chembl: bool = False,
    ) -> None:
        table = IDENTITIES if identities is None else identities
        monkeypatch.setattr(
            target_prioritiser,
            "resolve_gene_identity",
            lambda _http, term, **_kw: table.get(str(term).upper()),
        )
        self.handler = graphql_router(
            {
                "BioagentsDiseaseTargets": answer if answer is not None else payload_with_trem2(),
                "BioagentsTargetProfile": {"data": {"meta": {"dataVersion": {"year": "26", "month": "09"}}, "target": None}},
                "BioagentsKnownDrugs": {"data": {"meta": {"dataVersion": {"year": "26", "month": "09"}}, "target": None}},
            }
        )
        self.script = list(script)
        self.fake = FakeLLMClient(list(script))
        hits = [make_row(1, text=CHUNK_TEXT)] if rows is None else rows
        self.factory = FakeConnectionFactory(search_responder(vector_rows=list(hits)))
        self.session = RetrievalSession()
        self.report: TargetPrioritisationReport = prioritise_targets(
            self.fake,
            self.factory,
            FakeEmbedder(),
            ot_client(self.handler),
            object(),
            query,
            settings=settings or Settings(),
            session=self.session,
            logger=logger,
            chembl_http=object() if chembl else None,
        )

    @property
    def requests(self) -> list[Any]:
        return self.fake.requests

    def blocks(self) -> list[dict[str, Any]]:
        return blocks(self.requests)


def rank_call(disease_id: str = DISEASE, **extra: Any) -> Any:
    return call("rank_targets", disease_id=disease_id, **extra)


def assessment(
    statement: str,
    *,
    target: str = "APP",
    disease_id: str = DISEASE,
    citations: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    body: dict[str, Any] = {"target": target, "disease_id": disease_id, "statement": statement}
    if citations is not None:
        body["citations"] = citations
    return body


def submit(
    status: str = "ok",
    *,
    assessments: list[dict[str, Any]] | None = None,
    claims: list[dict[str, Any]] | None = None,
    message: str = "scope note",
) -> Any:
    return call(
        "submit_report",
        status=status,
        message=message,
        claims=claims or [],
        assessments=assessments or [],
    )


def quote_cite(chunk_id: int = 1, quote: str = QUOTE) -> dict[str, Any]:
    return {"kind": "quote", "chunk_id": chunk_id, "quote": quote}


APP_STATEMENT = (
    "Open Targets 26.09 records an overall association score of 0.874 for APP with Alzheimer disease, "
    "from genetic_association 0.936 and other datatypes; the number is quoted from Open Targets and is "
    "an aggregation of evidence of differing strength, not a mechanism."
)
APOE_STATEMENT = (
    "The only weighted evidence Open Targets records for APOE in this ranking is TEXT-MINED co-mention "
    "in papers, which is not a demonstrated relationship."
)
TREM2_STATEMENT = (
    "Open Targets lists no genetic evidence on record for TREM2 against this disease; that is an absent "
    "record, not a result about the target."
)


def ranked_run(
    monkeypatch: pytest.MonkeyPatch,
    *,
    status: str = "ok",
    assessments: list[dict[str, Any]] | None = None,
    claims: list[dict[str, Any]] | None = None,
    message: str = "scope note",
    **kwargs: Any,
) -> Run:
    """Retrieve, rank, retrieve again, submit, end the turn."""
    return Run(
        [
            turn(search()),
            turn(rank_call()),
            turn(submit(status, assessments=assessments, claims=claims, message=message)),
            done(),
        ],
        monkeypatch=monkeypatch,
        **kwargs,
    )


# ============================================================================== the registry (16.7)


class TestRegistry:
    def test_registry_holds_exactly_the_tools_the_contract_lists(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        run = Run([done()], monkeypatch=monkeypatch)
        names = {spec.name for spec in run.requests[0].tools}
        assert names == {
            "get_target_profile",
            "get_disease_targets",
            "get_known_drugs",
            "rank_targets",
            "vector_search",
            "get_chunk",
            "get_document_metadata",
            "dossier_lookup",
            "submit_report",
        }

    def test_chembl_adds_the_compound_tools_and_nothing_else(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        run = Run([done()], monkeypatch=monkeypatch, chembl=True)
        names = {spec.name for spec in run.requests[0].tools}
        assert {"resolve_compound", "find_chembl_targets", "target_bioactivity"} <= names

    def test_the_model_cannot_rank_a_shortlist_of_its_own(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Contract 16.13: `rank_targets` ranks disease -> targets only, never a caller's gene list."""
        run = Run([done()], monkeypatch=monkeypatch)
        spec = next(s for s in run.requests[0].tools if s.name == "rank_targets")
        assert set(spec.input_schema["properties"]) == {"disease_id", "max_targets"}


# ============================================================================== Claude 5.x and the loop


class TestLoopRules:
    def test_requests_carry_no_sampling_knobs_no_forced_tools_and_no_prefill(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        run = ranked_run(monkeypatch, assessments=[assessment(APP_STATEMENT)])
        assert_claude5_rules(run.requests)
        assert run.requests[0].model == Settings().agent_model

    def test_assistant_content_is_appended_back_unchanged(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        run = ranked_run(monkeypatch, assessments=[assessment(APP_STATEMENT)])
        assert_assistant_content_replayed(run.requests, run.script)

    def test_a_refusal_is_a_status_not_an_error(self, monkeypatch: pytest.MonkeyPatch) -> None:
        run = Run([refusal()], monkeypatch=monkeypatch)
        assert run.report.status == "refused"
        assert run.report.assessments == [] and run.report.findings == []

    def test_max_steps_is_respected(self, monkeypatch: pytest.MonkeyPatch) -> None:
        run = Run(
            [turn(search()) for _ in range(target_prioritiser._MAX_STEPS + 3)], monkeypatch=monkeypatch
        )
        assert run.report.status == "max_steps"
        assert len(run.requests) == target_prioritiser._MAX_STEPS == 14

    def test_a_run_that_never_submits_returns_a_status_not_the_model_text(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        run = Run(
            [turn(search()), turn(rank_call()), done("APP is the safe bet and it causes the disease.")],
            monkeypatch=monkeypatch,
        )
        assert run.report.status == "error"
        assert "safe bet" not in run.report.message and "causes" not in run.report.message
        assert run.report.assessments == [] and run.report.findings == []
        assert run.report.rankings, "the ranking the code computed is still reported"

    def test_an_llm_failure_is_a_status_not_an_exception(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from bioagents.llm.errors import LLMRateLimitError

        run = Run([LLMRateLimitError("slow down")], monkeypatch=monkeypatch)
        assert run.report.status == "error"
        assert "LLMRateLimitError" in run.report.message

    @pytest.mark.parametrize("query", ["", "   ", "z" * 2001])
    def test_an_unusable_request_never_reaches_the_model(
        self, monkeypatch: pytest.MonkeyPatch, query: str
    ) -> None:
        run = Run([done()], monkeypatch=monkeypatch, query=query)
        assert run.report.status == "error"
        assert run.requests == []

    def test_every_step_is_logged_against_the_runs_own_id(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        sink = MemorySink()
        logger = StepLogger("6f8c9e42-0000-4000-8000-000000000044", [sink])
        run = ranked_run(monkeypatch, assessments=[assessment(APP_STATEMENT)], logger=logger)
        assert run.report.run_id == logger.run_id
        assert {record.run_id for record in sink.records} == {logger.run_id}
        assert [record.step_index for record in sink.records] == list(range(len(sink.records)))
        names = [record.name for record in sink.records]
        assert "rank_targets" in names and "submit_report" in names
        assert "rank_targets:ranked" in names  # the ranking logs its own guard step
        assert "resolve_gene" in names  # the HGNC lookup behind each finding
        for record in sink.records:
            assert record.duration_ms >= 0
            if record.kind == "tool":
                assert isinstance(record.inputs, dict)


# ============================================================================== an assessment is checked


class TestAssessmentsAreCheckedAgainstTheRanking:
    def test_an_assessment_of_a_ranked_target_is_accepted(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        run = ranked_run(monkeypatch, assessments=[assessment(APP_STATEMENT)])
        accepted(run.blocks()[-1])
        assert run.report.status == "ok"
        assert [item.target for item in run.report.assessments] == ["APP"]

    def test_an_assessment_of_a_target_this_run_never_ranked_is_rejected(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        run = ranked_run(monkeypatch, assessments=[assessment(APP_STATEMENT, target="MAPT")])
        failures = " ".join(rejection(run.blocks()[-1]))
        assert "no rank_targets result in this run ranked 'MAPT'" in failures
        assert run.report.status == "error"

    def test_an_assessment_against_another_disease_is_rejected(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        run = ranked_run(
            monkeypatch, assessments=[assessment(APP_STATEMENT, disease_id="MONDO_0005180")]
        )
        assert "no rank_targets result in this run ranked" in " ".join(rejection(run.blocks()[-1]))

    def test_an_assessment_before_any_ranking_is_rejected(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        run = Run(
            [turn(search()), turn(submit("ok", assessments=[assessment(APP_STATEMENT)])), done()],
            monkeypatch=monkeypatch,
        )
        failures = " ".join(rejection(run.blocks()[-1]))
        assert "ok needs a rank_targets result in this run" in failures

    def test_ok_needs_at_least_one_assessment(self, monkeypatch: pytest.MonkeyPatch) -> None:
        run = ranked_run(monkeypatch)
        assert "needs at least one assessment" in " ".join(rejection(run.blocks()[-1]))

    def test_the_target_may_be_named_by_its_ensembl_id(self, monkeypatch: pytest.MonkeyPatch) -> None:
        run = ranked_run(monkeypatch, assessments=[assessment(APP_STATEMENT, target=APP)])
        accepted(run.blocks()[-1])

    def test_the_model_can_correct_itself_after_a_rejection(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        run = Run(
            [
                turn(search()),
                turn(rank_call()),
                turn(submit("ok", assessments=[assessment(APP_STATEMENT, target="MAPT")])),
                turn(submit("ok", assessments=[assessment(APP_STATEMENT)])),
                done(),
            ],
            monkeypatch=monkeypatch,
        )
        assert run.report.status == "ok"
        assert len(run.report.assessments) == 1


# ============================================================================== absence and text mining


class TestAbsenceAndTextMining:
    def test_genetics_may_not_be_implied_for_a_target_with_none_on_record(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        run = ranked_run(
            monkeypatch,
            assessments=[
                assessment(
                    "TREM2 has genetic support for this disease and should be prioritised.",
                    target="TREM2",
                )
            ],
        )
        failures = " ".join(rejection(run.blocks()[-1]))
        assert "say that the record is absent" in failures
        assert run.report.status == "error"

    @pytest.mark.parametrize(
        "statement",
        [
            "Rare variants in TREM2 point at this disease.",
            "The locus around TREM2 is implicated here.",
            "TREM2 is a familial risk gene for this disease.",
            "GWAS hits sit in TREM2.",
        ],
    )
    def test_every_genetics_word_triggers_the_absence_check(
        self, monkeypatch: pytest.MonkeyPatch, statement: str
    ) -> None:
        run = ranked_run(monkeypatch, assessments=[assessment(statement, target="TREM2")])
        assert "say that the record is absent" in " ".join(rejection(run.blocks()[-1]))

    def test_an_absence_marker_makes_the_same_sentence_acceptable(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        run = ranked_run(monkeypatch, assessments=[assessment(TREM2_STATEMENT, target="TREM2")])
        accepted(run.blocks()[-1])
        assert run.report.status == "ok"

    def test_the_check_does_not_fire_for_a_target_that_has_genetic_evidence(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        run = ranked_run(
            monkeypatch,
            assessments=[
                assessment(
                    "Open Targets records genetic evidence for APP here, scored 0.936 in its own "
                    "breakdown and quoted from it.",
                )
            ],
        )
        accepted(run.blocks()[-1])

    def test_a_text_mined_only_row_must_say_so(self, monkeypatch: pytest.MonkeyPatch) -> None:
        run = ranked_run(
            monkeypatch,
            assessments=[
                assessment("APOE scores 0.400 overall at Open Targets here.", target="APOE")
            ],
        )
        failures = " ".join(rejection(run.blocks()[-1]))
        assert "TEXT-MINED co-mention in papers" in failures

    @pytest.mark.parametrize(
        "statement",
        [
            "The evidence behind APOE here is text-mined co-mention only.",
            "APOE is only co-mentioned with the disease in papers.",
            "This row rests on text mining alone.",
        ],
    )
    def test_the_right_wording_passes(self, monkeypatch: pytest.MonkeyPatch, statement: str) -> None:
        run = ranked_run(monkeypatch, assessments=[assessment(statement, target="APOE")])
        accepted(run.blocks()[-1])

    @pytest.mark.parametrize(
        "statement",
        [
            "APP is a safe target for this disease.",
            "The genetics prove APP is involved.",
            "APP causes Alzheimer disease.",
            "This variant is pathogenic.",
            "APP regulates the pathway.",
            "The association is causal.",
        ],
    )
    def test_banned_wording_is_rejected(
        self, monkeypatch: pytest.MonkeyPatch, statement: str
    ) -> None:
        run = ranked_run(monkeypatch, assessments=[assessment(statement)])
        assert "banned wording" in " ".join(rejection(run.blocks()[-1]))
        assert run.report.status == "error"

    def test_a_banned_word_in_the_message_is_rejected(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        run = ranked_run(
            monkeypatch,
            assessments=[assessment(APP_STATEMENT)],
            message="APP is the safe choice here.",
        )
        assert "message uses banned wording" in " ".join(rejection(run.blocks()[-1]))

    def test_a_banned_word_in_a_literature_claim_is_rejected(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        run = ranked_run(
            monkeypatch,
            assessments=[assessment(APP_STATEMENT)],
            claims=[{"statement": "The paper proves the link.", "citations": [quote_cite()]}],
        )
        assert "claims[0].statement uses banned wording" in " ".join(rejection(run.blocks()[-1]))


# ============================================================================== citations


class TestCitations:
    def test_a_verbatim_quote_from_a_retrieved_chunk_passes(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        run = ranked_run(
            monkeypatch,
            assessments=[assessment(APP_STATEMENT, citations=[quote_cite()])],
            claims=[
                {
                    "statement": "Published work reports the pedigree evidence.",
                    "citations": [quote_cite()],
                }
            ],
        )
        accepted(run.blocks()[-1])
        assert len(run.report.claims) == 1

    @pytest.mark.parametrize("chunk_id", [999, 0, -1])
    def test_a_chunk_that_was_not_retrieved_is_rejected(
        self, monkeypatch: pytest.MonkeyPatch, chunk_id: int
    ) -> None:
        run = ranked_run(
            monkeypatch, assessments=[assessment(APP_STATEMENT, citations=[quote_cite(chunk_id)])]
        )
        any_rejection(run.blocks()[-1])

    def test_a_quote_that_is_not_verbatim_is_rejected(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        run = ranked_run(
            monkeypatch,
            assessments=[
                assessment(
                    APP_STATEMENT, citations=[quote_cite(1, "mutations always segregate with disease")]
                )
            ],
        )
        assert "failed: not_found" in " ".join(rejection(run.blocks()[-1]))

    def test_not_found_needs_a_completed_search_and_no_claims(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        run = Run([turn(submit("not_found")), done()], monkeypatch=monkeypatch)
        assert "completed vector_search" in " ".join(rejection(run.blocks()[0]))

    def test_not_found_must_not_carry_assessments(self, monkeypatch: pytest.MonkeyPatch) -> None:
        run = ranked_run(
            monkeypatch, status="not_found", assessments=[assessment(APP_STATEMENT)]
        )
        assert "must not carry claims or assessments" in " ".join(rejection(run.blocks()[-1]))

    def test_not_found_after_an_empty_search_is_accepted(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        run = Run(
            [turn(search()), turn(submit("not_found")), done()], monkeypatch=monkeypatch, rows=[]
        )
        accepted(run.blocks()[-1])
        assert run.report.status == "not_found"
        assert run.report.findings == []


# ============================================================================== findings (16.7)


class TestFindings:
    def test_a_finding_is_a_database_fact_of_kind_target(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        run = ranked_run(monkeypatch, assessments=[assessment(APP_STATEMENT)])
        assert len(run.report.findings) == 1
        finding = run.report.findings[0]
        assert finding.kind == "target"
        assert finding.evidence_tier == "database"
        assert finding.hgnc_id == "HGNC:620"
        assert finding.source_agent == SOURCE_AGENT
        assert finding.run_id == run.report.run_id
        assert finding.payload["subkind"] == "target_disease_association"
        assert finding.edges[0].subject.id == "HGNC:620"
        assert finding.edges[0].object.id == DISEASE
        assert finding.edges[0].predicate == "associated_with"

    def test_a_finding_quotes_open_targets_numbers_with_the_release(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        run = ranked_run(monkeypatch, assessments=[assessment(APP_STATEMENT)])
        finding = run.report.findings[0]
        assert f"Open Targets {RELEASE}" in finding.statement
        assert "0.874" in finding.statement and "genetic_association 0.936" in finding.statement
        assert DISEASE_NAME in finding.statement
        assert finding.payload["release"] == RELEASE
        assert finding.payload["opentargets_score"] == 0.874
        assert finding.payload["opentargets_datatype_scores"]["genetic_association"] == 0.936
        assert finding.provenance.parameters["release"] == RELEASE
        assert "opentargets" in finding.provenance.source.lower()

    def test_our_composite_score_is_never_written_back(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        run = ranked_run(monkeypatch, assessments=[assessment(APP_STATEMENT)])
        finding = run.report.findings[0]
        row = run.report.rankings[0].row_for("APP")
        assert row is not None
        composite = f"{row.priority_score:.3f}"
        assert composite not in finding.statement
        dumped = json.dumps(finding.model_dump(), default=str)
        assert composite not in dumped
        assert "priority_score" not in finding.payload
        assert "is NOT recorded here" in finding.payload["composite_score_excluded"]

    def test_a_finding_carries_the_rollup_note_and_the_score_caveat(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        run = ranked_run(monkeypatch, assessments=[assessment(APP_STATEMENT)])
        finding = run.report.findings[0]
        assert finding.payload["rollup_note"] == INDIRECT_NOTE
        assert INDIRECT_NOTE in finding.statement
        assert finding.payload["score_note"] == SCORE_NOTE
        assert finding.payload["enable_indirect"] is True

    def test_a_finding_for_a_target_with_no_genetic_evidence_says_the_record_is_absent(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        identities = {
            **IDENTITIES,
            TREM2: GeneIdentity(hgnc_id="HGNC:17761", symbol="TREM2", ensembl_id=TREM2),
        }
        run = ranked_run(
            monkeypatch,
            assessments=[assessment(TREM2_STATEMENT, target="TREM2")],
            identities=identities,
        )
        finding = run.report.findings[0]
        assert finding.payload["has_genetic_evidence"] is False
        assert "lists no genetic_association evidence" in finding.statement
        assert "absent record, not a negative result" in finding.statement
        assert "no evidence" not in finding.statement.lower()

    def test_a_target_hgnc_cannot_resolve_is_reported_not_filed_under_a_guess(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        run = ranked_run(
            monkeypatch,
            assessments=[assessment(TREM2_STATEMENT, target="TREM2")],
        )
        assert run.report.status == "ok"
        assert run.report.findings == []
        assert run.report.unresolved_targets == [TREM2]

    def test_one_finding_per_gene_and_disease_even_with_several_assessments(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        run = ranked_run(
            monkeypatch,
            assessments=[
                assessment(APP_STATEMENT),
                assessment(APP_STATEMENT + " Restated.", target=APP),
            ],
        )
        assert len(run.report.assessments) == 2
        assert len(run.report.findings) == 1

    def test_a_not_found_report_writes_nothing(self, monkeypatch: pytest.MonkeyPatch) -> None:
        run = Run(
            [turn(search()), turn(rank_call()), turn(submit("not_found")), done()],
            monkeypatch=monkeypatch,
        )
        assert run.report.status == "not_found"
        assert run.report.findings == []
        assert run.report.rankings, "the ranking is still reported"

    def test_the_report_carries_its_caveats_including_the_rollup(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        run = ranked_run(monkeypatch, assessments=[assessment(APP_STATEMENT)])
        assert WEIGHTS_NOTE in run.report.notes
        assert SCORE_NOTE in run.report.notes
        assert INDIRECT_NOTE in run.report.notes
        assert "parent term" in INDIRECT_NOTE and "subtype" in INDIRECT_NOTE

    def test_the_report_rankings_come_from_the_code_not_the_model(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        run = ranked_run(monkeypatch, assessments=[assessment(APP_STATEMENT)])
        assert len(run.report.rankings) == 1
        ranking = run.report.rankings[0]
        assert ranking.weights_calibrated is False
        # Under the Genetics-first weights (contract 18.43 item 3) TREM2's animal_model 0.5 * 0.15 = 0.075
        # outranks APOE's text-mined literature 0.9 * 0.05 = 0.045. Under the old 0.1 literature weight APOE
        # scored 0.09 and came second; the new order is what the owner's weights correctly produce.
        assert [row.target_symbol for row in ranking.rows] == ["APP", "TREM2", "APOE"]
        by_symbol = {row.target_symbol: row.priority_score for row in ranking.rows}
        assert by_symbol["TREM2"] == pytest.approx(0.15 * 0.5)
        assert by_symbol["APOE"] == pytest.approx(0.05 * 0.9)
        assert ranking.without_genetic_evidence == ["TREM2", "APOE"]


# ============================================================================== rule 4 at the boundary


class TestArgumentValidation:
    @pytest.mark.parametrize(
        "arguments",
        [
            {"status": "refused", "message": "", "claims": [], "assessments": []},
            {"status": "ok", "message": "", "claims": [], "assessments": [], "extra": 1},
        ],
    )
    def test_a_malformed_submission_never_reaches_the_guard(
        self, monkeypatch: pytest.MonkeyPatch, arguments: dict[str, Any]
    ) -> None:
        run = Run(
            [turn(search(), call("submit_report", **arguments)), done()], monkeypatch=monkeypatch
        )
        any_rejection(run.blocks()[-1])
        assert run.report.status == "error"

    @pytest.mark.parametrize(
        "body",
        [
            {"target": "APP", "disease_id": "Alzheimer disease", "statement": "x"},
            {"target": "", "disease_id": DISEASE, "statement": "x"},
            {"target": "APP", "disease_id": DISEASE, "statement": "..."},
            {"target": "APP;DROP TABLE", "disease_id": DISEASE, "statement": "x"},
        ],
    )
    def test_a_malformed_assessment_is_rejected_by_the_schema(
        self, monkeypatch: pytest.MonkeyPatch, body: dict[str, Any]
    ) -> None:
        run = ranked_run(monkeypatch, assessments=[body])
        any_rejection(run.blocks()[-1])
        assert run.report.status == "error"

    @pytest.mark.parametrize(
        "arguments",
        [
            {"disease_id": "not a disease id"},
            {"disease_id": DISEASE, "max_targets": 0},
            {"disease_id": DISEASE, "max_targets": 500},
            {"disease_id": DISEASE, "weights": {"genetic_association": 1.0}},
        ],
    )
    def test_bad_rank_targets_arguments_never_reach_open_targets(
        self, monkeypatch: pytest.MonkeyPatch, arguments: dict[str, Any]
    ) -> None:
        run = Run(
            [turn(search(), call("rank_targets", **arguments)), done()], monkeypatch=monkeypatch
        )
        assert run.blocks()[-1]["is_error"] is True
        assert run.report.rankings == []
