"""Agent 10, docking and virtual screening: adversarial tests from docs/CONTRACT.md 16, 16.0, 16.3, 16.6.

The guarantee under attack is the one that matters most in this wave: **the control gates the ranking.**
A ranking word may only be used when a screen in this run put that compound at that position and that
screen's control separated its reference compounds from its background. Everything else here follows:
a single `dock_compound` score can never support a position, an uninformative screen's ordering can never
be quoted, `status="ok"` is impossible when a screen ran without a passing control, findings come only
from screens whose control passed, and no number in a statement may come from outside the run's results.

Only the edges are fake: `FakeLLMClient`, `FakeEmbedder`, a fake connection factory and `StubWorkspace`.
No Vina binary is ever started, no PDBQT is written, and no network call is made.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from bioagents.agents import docking_agent
from bioagents.agents.docking_agent import DockingReport, SOURCE_AGENT, run_docking_screen
from bioagents.config import Settings
from bioagents.docking import screen as screen_module
from bioagents.docking.models import DockingBox, is_overclaim
from bioagents.llm.fake import FakeLLMClient
from bioagents.retrieval.embedder import FakeEmbedder
from bioagents.retrieval.session import RetrievalSession
from bioagents.steplog import MemorySink, StepLogger
from tests.agents.wave6_fakes import (
    accepted,
    any_rejection,
    assert_assistant_content_replayed,
    assert_claude5_rules,
    blocks,
    call,
    done,
    fake_inchikey,
    ok_setup,
    refused_setup,
    refusal,
    rejection,
    search,
    turn,
    StubWorkspace,
)
from tests.docking.test_screen import (
    BAD_REF,
    GOOD_REF,
    KEYS,
    LIB_SMILES,
    RECEPTOR,
    TARGET_ID,
    references,
    table,
)
from tests.retrieval.helpers import FakeConnectionFactory, make_row, search_responder

GENE = "HGNC:620"
CHUNK_TEXT = (
    "The inhibitor occupies the pocket formed by residues 273 to 280 in the crystal structure of this "
    "protein, and the co-crystallised ligand marks that site."
)
QUOTE = "occupies the pocket formed by residues 273 to 280"
# The best library compound: rank 1 of 10 at -11.0 with the default scores, and rank 4 of 10 at -9.137
# with ROUNDING_LIB, which is how the position checks and the rounding tolerance are told apart.
LIB_TOP_KEY = KEYS["CCO"]
REF_TOP_KEY = KEYS["c1ccccc1O"]
ROUNDING_LIB = (-9.137, -9.0, -8.5, -8.0, -7.0, -6.0, -5.0)


# --------------------------------------------------------------------------------- the run harness


class Run:
    """One `run_docking_screen` call with a stubbed engine and a scripted model."""

    def __init__(
        self,
        script: list[Any],
        *,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
        ref: tuple[float | None, ...] = GOOD_REF,
        lib: tuple[float | None, ...] = (-11.0, -9.0, -8.5, -8.0, -7.0, -6.0, -5.0),
        n_reference: int = 3,
        setup: Any = None,
        chembl: bool = True,
        hgnc_id: str | None = GENE,
        uniprot_id: str | None = "P05067",
        query: str = "Screen this library against the pocket of this protein.",
        logger: StepLogger | None = None,
        rows: Any = None,
        library: list[str] | None = None,
    ) -> None:
        monkeypatch.setattr(
            screen_module, "fetch_reference_compounds", lambda *a, **k: references(n_reference)
        )
        self.workspace = StubWorkspace(
            table(ref=ref, lib=lib), setup=ok_setup(RECEPTOR) if setup is None else setup
        )
        self.script = list(script)
        self.fake = FakeLLMClient(list(script))
        hits = [make_row(1, text=CHUNK_TEXT)] if rows is None else rows
        self.factory = FakeConnectionFactory(search_responder(vector_rows=list(hits)))
        self.session = RetrievalSession()
        self.report: DockingReport = run_docking_screen(
            self.fake,
            self.factory,
            FakeEmbedder(),
            None,
            object() if chembl else None,
            query,
            settings=Settings(),
            session=self.session,
            work_dir=tmp_path,
            library=LIB_SMILES if library is None else library,
            hgnc_id=hgnc_id,
            uniprot_id=uniprot_id if hgnc_id else None,
            logger=logger,
            workspace=self.workspace,
        )

    @property
    def requests(self) -> list[Any]:
        return self.fake.requests

    def blocks(self) -> list[dict[str, Any]]:
        return blocks(self.requests)


def screen_call(target: str | None = TARGET_ID, **extra: Any) -> Any:
    arguments: dict[str, Any] = {"kind": "experimental", "identifier": RECEPTOR, **extra}
    if target is not None:
        arguments["target_chembl_id"] = target
    return call("screen_library", **arguments)


def dock_call(smiles: str = "CCO") -> Any:
    return call("dock_compound", kind="experimental", identifier=RECEPTOR, smiles=smiles)


def score_claim(
    statement: str,
    *,
    inchikey: str = LIB_TOP_KEY,
    receptor: str = RECEPTOR,
    source_tool: str = "screen_library",
) -> dict[str, Any]:
    return {
        "statement": statement,
        "inchikey": inchikey,
        "receptor": receptor,
        "source_tool": source_tool,
    }


def submit(
    status: str = "ok",
    *,
    claims: list[dict[str, Any]] | None = None,
    score_claims: list[dict[str, Any]] | None = None,
    message: str = "scope note",
) -> Any:
    return call(
        "submit_report",
        status=status,
        message=message,
        claims=claims or [],
        score_claims=score_claims or [],
    )


def quote_cite(chunk_id: int = 1, quote: str = QUOTE) -> dict[str, Any]:
    return {"kind": "quote", "chunk_id": chunk_id, "quote": quote}


SCORE_ONLY = "This compound scores -11.0 kcal/mol under AutoDock Vina in this screen."
RANKED = "This compound is ranked first of 10 compounds scored in this screen."
RANKED_NO_NUMBER = "This compound is ranked first in this screen."


def screened_run(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    *,
    status: str = "ok",
    score_claims: list[dict[str, Any]] | None = None,
    claims: list[dict[str, Any]] | None = None,
    message: str = "scope note",
    **kwargs: Any,
) -> Run:
    """Retrieve, screen, retrieve again, submit, end the turn."""
    return Run(
        [
            turn(search()),
            turn(screen_call()),
            turn(submit(status, claims=claims, score_claims=score_claims, message=message)),
            done(),
        ],
        monkeypatch=monkeypatch,
        tmp_path=tmp_path,
        **kwargs,
    )


# ============================================================================== the registry (16.6)


class TestRegistry:
    def test_registry_holds_exactly_the_tools_the_contract_lists(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        run = Run([done()], monkeypatch=monkeypatch, tmp_path=tmp_path)
        names = {spec.name for spec in run.requests[0].tools}
        assert names == {
            "list_docking_sites",
            "prepare_docking_setup",
            "dock_compound",
            "screen_library",
            "resolve_compound",
            "find_chembl_targets",
            "target_bioactivity",
            "vector_search",
            "get_chunk",
            "get_document_metadata",
            "dossier_lookup",
            "submit_report",
        }

    def test_without_chembl_there_are_no_compound_tools_and_so_no_control(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        run = Run([done()], monkeypatch=monkeypatch, tmp_path=tmp_path, chembl=False)
        names = {spec.name for spec in run.requests[0].tools}
        assert "resolve_compound" not in names
        assert "screen_library" in names

    def test_no_tool_offers_to_rank_or_filter_for_toxicity(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        run = Run([done()], monkeypatch=monkeypatch, tmp_path=tmp_path)
        advertised = json.dumps([spec.model_dump() for spec in run.requests[0].tools]).lower()
        for field in ("toxicity", "toxic", "tox_score"):
            assert f'"{field}"' not in advertised


# ============================================================================== Claude 5.x and the loop


class TestLoopRules:
    def test_requests_carry_no_sampling_knobs_no_forced_tools_and_no_prefill(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        run = screened_run(monkeypatch, tmp_path, score_claims=[score_claim(SCORE_ONLY)])
        assert_claude5_rules(run.requests)
        assert run.requests[0].model == Settings().agent_model

    def test_assistant_content_is_appended_back_unchanged(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        run = screened_run(monkeypatch, tmp_path, score_claims=[score_claim(SCORE_ONLY)])
        assert_assistant_content_replayed(run.requests, run.script)

    def test_a_refusal_is_a_status_not_an_error(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        run = Run([refusal()], monkeypatch=monkeypatch, tmp_path=tmp_path)
        assert run.report.status == "refused"
        assert run.report.score_claims == [] and run.report.findings == []

    def test_max_steps_is_respected(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
        run = Run(
            [turn(search()) for _ in range(docking_agent._MAX_STEPS + 3)],
            monkeypatch=monkeypatch,
            tmp_path=tmp_path,
        )
        assert run.report.status == "max_steps"
        assert len(run.requests) == docking_agent._MAX_STEPS == 16

    def test_a_run_that_never_submits_returns_a_status_not_the_model_text(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        run = Run(
            [turn(search()), turn(screen_call()), done("CCO is the best binder, a potent hit.")],
            monkeypatch=monkeypatch,
            tmp_path=tmp_path,
        )
        assert run.report.status == "error"
        assert "potent" not in run.report.message and "binder" not in run.report.message
        assert run.report.score_claims == [] and run.report.findings == []
        assert run.report.screens, "the screen that did run is still reported"

    def test_an_llm_failure_is_a_status_not_an_exception(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        from bioagents.llm.errors import LLMServerError

        run = Run([LLMServerError("overloaded")], monkeypatch=monkeypatch, tmp_path=tmp_path)
        assert run.report.status == "error"
        assert "LLMServerError" in run.report.message

    @pytest.mark.parametrize("query", ["", "  ", "y" * 2001])
    def test_an_unusable_request_never_reaches_the_model(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, query: str
    ) -> None:
        run = Run([done()], monkeypatch=monkeypatch, tmp_path=tmp_path, query=query)
        assert run.report.status == "error"
        assert run.requests == []

    def test_every_step_is_logged_against_the_runs_own_id(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        sink = MemorySink()
        logger = StepLogger("5f8c9e42-0000-4000-8000-000000000033", [sink])
        run = screened_run(
            monkeypatch, tmp_path, score_claims=[score_claim(SCORE_ONLY)], logger=logger
        )
        assert run.report.run_id == logger.run_id
        assert {record.run_id for record in sink.records} == {logger.run_id}
        assert [record.step_index for record in sink.records] == list(range(len(sink.records)))
        names = [record.name for record in sink.records]
        assert "screen" in names and "screen_library" in names and "submit_report" in names
        for record in sink.records:
            if record.kind == "tool":
                assert isinstance(record.inputs, dict)
                assert record.duration_ms >= 0
        screen_step = next(record for record in sink.records if record.name == "screen")
        assert screen_step.output["control"] == "passed"
        assert screen_step.output["rankings_meaningful"] is True

    def test_the_library_is_the_callers_and_the_model_is_told_so(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        run = Run([done()], monkeypatch=monkeypatch, tmp_path=tmp_path)
        task = run.requests[0].messages[0].content
        assert f"{len(LIB_SMILES)} compound(s)" in task
        assert "you cannot add to them" in task


# ============================================================================== the control gates all


class TestControlGatesTheRanking:
    def test_a_ranking_claim_is_accepted_when_the_control_passed(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        run = screened_run(monkeypatch, tmp_path, score_claims=[score_claim(RANKED)])
        accepted(run.blocks()[-1])
        assert run.report.status == "ok"
        assert len(run.report.score_claims) == 1

    @pytest.mark.parametrize(
        "statement",
        [
            "This compound is ranked first of 10 compounds scored in this screen.",
            "It came top of this screen.",
            "This is the best-scoring compound of the screen.",
            "It scored lowest of the 10 compounds screened.",
            "This compound outscored the others in the screen.",
            "It is the front-runner of this screen.",
        ],
    )
    def test_every_ranking_word_is_rejected_when_the_control_failed(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, statement: str
    ) -> None:
        run = screened_run(
            monkeypatch,
            tmp_path,
            status="uninformative",
            ref=BAD_REF,
            score_claims=[score_claim(statement)],
        )
        failures = " ".join(rejection(run.blocks()[-1]))
        assert "states a position" in failures
        assert run.report.status == "error"

    def test_a_ranking_claim_is_rejected_when_there_was_no_control_at_all(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        run = screened_run(
            monkeypatch,
            tmp_path,
            status="uninformative",
            n_reference=0,
            score_claims=[score_claim(RANKED_NO_NUMBER)],
        )
        assert "states a position" in " ".join(rejection(run.blocks()[-1]))

    def test_a_number_from_an_uninformative_screen_may_still_be_reported(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        run = screened_run(
            monkeypatch,
            tmp_path,
            status="uninformative",
            ref=BAD_REF,
            score_claims=[score_claim(SCORE_ONLY)],
        )
        accepted(run.blocks()[-1])
        assert run.report.status == "uninformative"

    def test_a_single_dock_compound_score_can_never_support_a_ranking_claim(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        run = Run(
            [
                turn(search()),
                turn(dock_call("CCO")),
                turn(
                    submit(
                        "ok",
                        score_claims=[
                            score_claim(
                                "This compound is ranked first of the compounds scored.",
                                inchikey=LIB_TOP_KEY,
                                source_tool="dock_compound",
                            )
                        ],
                    )
                ),
                done(),
            ],
            monkeypatch=monkeypatch,
            tmp_path=tmp_path,
            lib=ROUNDING_LIB,
        )
        failures = " ".join(rejection(run.blocks()[-1]))
        assert "states a position" in failures
        assert run.report.status == "error"

    def test_a_single_dock_compound_score_is_reportable_as_a_number(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        run = Run(
            [
                turn(search()),
                turn(dock_call("CCO")),
                turn(
                    submit(
                        "ok",
                        score_claims=[
                            score_claim(
                                "This compound scores -9.1 kcal/mol under AutoDock Vina against this "
                                "receptor and box.",
                                inchikey=LIB_TOP_KEY,
                                source_tool="dock_compound",
                            )
                        ],
                    )
                ),
                done(),
            ],
            monkeypatch=monkeypatch,
            tmp_path=tmp_path,
            lib=ROUNDING_LIB,
        )
        accepted(run.blocks()[-1])
        assert run.report.status == "ok"
        assert run.report.scores and run.report.scores[0]["score_kcal_mol"] == -9.137

    def test_a_position_the_screen_did_not_give_this_compound_is_rejected(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """With ROUNDING_LIB this compound is ranked 4th of 10; calling it first is a wrong ranking claim.

        Contract 16.6 and the module's own docstring: a ranking word is allowed only when "a screen in this
        run put that compound at that position". The code checks only that the compound has SOME position in
        a screen whose control passed, so the ordinal word carries a position nothing verifies.
        """
        run = screened_run(
            monkeypatch,
            tmp_path,
            lib=ROUNDING_LIB,
            score_claims=[score_claim(RANKED, inchikey=LIB_TOP_KEY)],
        )
        failures = " ".join(rejection(run.blocks()[-1]))
        assert "position" in failures
        assert run.report.status == "error"


# ============================================================================== status honesty


class TestStatus:
    def test_ok_is_rejected_when_a_screen_ran_and_no_control_passed(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        run = screened_run(
            monkeypatch, tmp_path, ref=BAD_REF, score_claims=[score_claim(SCORE_ONLY)]
        )
        failures = " ".join(rejection(run.blocks()[-1]))
        assert "'uninformative', not 'ok'" in failures
        assert run.report.status == "error"

    def test_ok_is_rejected_when_no_control_was_computed_at_all(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        run = screened_run(
            monkeypatch, tmp_path, n_reference=0, score_claims=[score_claim(SCORE_ONLY)]
        )
        assert "'uninformative', not 'ok'" in " ".join(rejection(run.blocks()[-1]))

    def test_uninformative_is_rejected_when_the_control_passed(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        run = screened_run(
            monkeypatch, tmp_path, status="uninformative", score_claims=[score_claim(SCORE_ONLY)]
        )
        assert "report status 'ok'" in " ".join(rejection(run.blocks()[-1]))

    def test_uninformative_needs_a_screen(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        run = Run(
            [turn(search()), turn(submit("uninformative")), done()],
            monkeypatch=monkeypatch,
            tmp_path=tmp_path,
        )
        assert "needs a screen_library result" in " ".join(rejection(run.blocks()[-1]))

    def test_ok_needs_a_score_from_this_run(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        run = Run(
            [turn(search()), turn(submit("ok")), done()], monkeypatch=monkeypatch, tmp_path=tmp_path
        )
        assert "needs at least one score" in " ".join(rejection(run.blocks()[-1]))

    def test_refused_needs_a_tool_refusal(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        run = Run(
            [turn(search()), turn(submit("refused")), done()],
            monkeypatch=monkeypatch,
            tmp_path=tmp_path,
        )
        assert "returned a refusal" in " ".join(rejection(run.blocks()[-1]))

    def test_refused_is_allowed_after_a_real_refusal(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        run = Run(
            [turn(search()), turn(screen_call()), turn(submit("refused")), done()],
            monkeypatch=monkeypatch,
            tmp_path=tmp_path,
            setup=refused_setup(RECEPTOR),
        )
        accepted(run.blocks()[-1])
        assert run.report.status == "refused"
        assert run.report.findings == []

    def test_dock_compound_without_a_setup_refuses_and_nothing_is_scored(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        run = Run(
            [turn(search()), turn(dock_call("CCO")), turn(submit("refused")), done()],
            monkeypatch=monkeypatch,
            tmp_path=tmp_path,
            setup=refused_setup(RECEPTOR),
        )
        dock_block = json.loads(run.blocks()[1]["content"])
        assert dock_block["status"] == "refused"
        assert "no verified docking setup" in " ".join(dock_block["refusal_reasons"])
        assert run.report.scores == []
        accepted(run.blocks()[-1])

    def test_not_found_needs_a_search_and_carries_no_claims(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        run = Run(
            [turn(submit("not_found")), done()], monkeypatch=monkeypatch, tmp_path=tmp_path
        )
        failures = " ".join(rejection(run.blocks()[0]))
        assert "completed vector_search" in failures

    def test_not_found_is_allowed_after_an_empty_search(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        run = Run(
            [turn(search()), turn(submit("not_found")), done()],
            monkeypatch=monkeypatch,
            tmp_path=tmp_path,
            rows=[],
        )
        accepted(run.blocks()[-1])
        assert run.report.status == "not_found"


# ============================================================================== numbers and identity


class TestNumbersAndIdentity:
    def test_a_score_claim_with_no_matching_result_is_rejected(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        run = screened_run(
            monkeypatch,
            tmp_path,
            score_claims=[score_claim(SCORE_ONLY, inchikey=fake_inchikey("GHOST"))],
        )
        failures = " ".join(rejection(run.blocks()[-1]))
        assert "no screen_library result in this run scored" in failures

    def test_a_score_claim_against_another_receptor_is_rejected(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        run = screened_run(
            monkeypatch, tmp_path, score_claims=[score_claim(SCORE_ONLY, receptor="9XYZ")]
        )
        assert "receptor 9XYZ" in " ".join(rejection(run.blocks()[-1]))

    def test_a_screen_score_may_not_be_attributed_to_dock_compound(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        run = screened_run(
            monkeypatch,
            tmp_path,
            score_claims=[score_claim(SCORE_ONLY, source_tool="dock_compound")],
        )
        assert "no dock_compound result" in " ".join(rejection(run.blocks()[-1]))

    @pytest.mark.parametrize("number", ["-12.4", "3.14", "7500"])
    def test_an_invented_number_is_rejected(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, number: str
    ) -> None:
        run = screened_run(
            monkeypatch,
            tmp_path,
            score_claims=[
                score_claim(f"This compound scores {number} kcal/mol under AutoDock Vina.")
            ],
        )
        failures = " ".join(rejection(run.blocks()[-1]))
        assert "are not numbers this run's results reported" in failures

    def test_one_decimal_rounding_is_allowed(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        run = screened_run(
            monkeypatch,
            tmp_path,
            lib=ROUNDING_LIB,
            score_claims=[
                score_claim(
                    "This compound scores -9.1 kcal/mol under AutoDock Vina.", inchikey=LIB_TOP_KEY
                )
            ],
        )
        accepted(run.blocks()[-1])

    def test_rounding_further_than_one_decimal_is_rejected(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        run = screened_run(
            monkeypatch,
            tmp_path,
            lib=ROUNDING_LIB,
            score_claims=[
                score_claim(
                    "This compound scores -9.2 kcal/mol under AutoDock Vina.", inchikey=LIB_TOP_KEY
                )
            ],
        )
        assert "not numbers this run's results reported" in " ".join(rejection(run.blocks()[-1]))

    def test_a_literature_claim_must_cite_a_retrieved_chunk(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        run = screened_run(
            monkeypatch,
            tmp_path,
            score_claims=[score_claim(SCORE_ONLY)],
            claims=[{"statement": "The pocket is described in the literature.", "citations": [quote_cite(999)]}],
        )
        assert "was not retrieved in this run" in " ".join(rejection(run.blocks()[-1]))

    def test_a_quote_that_is_not_verbatim_is_rejected(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        run = screened_run(
            monkeypatch,
            tmp_path,
            score_claims=[score_claim(SCORE_ONLY)],
            claims=[
                {
                    "statement": "The pocket is described in the literature.",
                    "citations": [quote_cite(1, "occupies the deep pocket formed by residues")],
                }
            ],
        )
        assert "failed: not_found" in " ".join(rejection(run.blocks()[-1]))

    def test_a_verbatim_quote_from_a_retrieved_chunk_passes(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        run = screened_run(
            monkeypatch,
            tmp_path,
            score_claims=[score_claim(SCORE_ONLY)],
            claims=[
                {
                    "statement": "Published work describes the pocket this box is centred on.",
                    "citations": [quote_cite(1, QUOTE)],
                }
            ],
        )
        accepted(run.blocks()[-1])
        assert len(run.report.claims) == 1


# ====================================================== a literature claim is a claim too (16.0, 16.14)
#
# `submit_report` wording- and number-checks the message and every score claim. Until this section it did
# neither to `args.claims`, so the whole forbidden vocabulary plus any number at all was sayable by
# putting the sentence in a literature claim: the statement below was accepted with status ok and kept
# verbatim in `DockingReport.claims`. The accepted twins matter as much as the refusals: the same words
# inside a *verified* quote are the paper's, not ours, and an over-wide guard that refused them would make
# agent 10 look useless instead of wrong (contract 18.32).

OVERCLAIMING_CLAIM = (
    "Published work shows this compound is a potent, selective inhibitor that binds the active site "
    "with an IC50 of 3 nM in 97% of 4,812 assays, and is safe in humans."
)
# Verbatim in CHUNK_TEXT, so the model can quote the paper calling the ligand an inhibitor in its own
# voice. Every word the wording guard bans is in here; none of it is agent 10 making a claim.
PAPER_QUOTE = "The inhibitor occupies the pocket formed by residues 273 to 280"


def literature_run(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    statement: str,
    *,
    citations: list[dict[str, Any]] | None = None,
) -> Run:
    """A screened run whose report carries one literature claim and one honest score claim."""
    return screened_run(
        monkeypatch,
        tmp_path,
        score_claims=[score_claim(SCORE_ONLY)],
        claims=[{"statement": statement, "citations": citations or [quote_cite(1)]}],
    )


class TestLiteratureClaimWording:
    def test_the_forbidden_vocabulary_is_not_sayable_in_a_literature_claim(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        run = literature_run(monkeypatch, tmp_path, OVERCLAIMING_CLAIM)
        failures = " ".join(rejection(run.blocks()[-1]))
        assert "may not be used in your own voice" in failures
        assert run.report.status == "error"
        assert run.report.claims == []

    @pytest.mark.parametrize(
        "word", ["binds", "active", "potent", "selective", "safe", "inhibitor", "affinity", "validated"]
    )
    def test_each_banned_word_is_caught_in_a_literature_claim(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, word: str
    ) -> None:
        run = literature_run(
            monkeypatch, tmp_path, f"Published work reports that this compound {word} in that pocket."
        )
        assert "may not be used in your own voice" in " ".join(rejection(run.blocks()[-1]))

    def test_quotation_marks_the_model_invented_are_not_a_quote(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """Contract 16.14: a quoted span is data only when it is verbatim in a verified quote."""
        run = literature_run(
            monkeypatch,
            tmp_path,
            'Published work calls it "a potent, selective inhibitor of this protein".',
        )
        assert "may not be used in your own voice" in " ".join(rejection(run.blocks()[-1]))

    def test_the_papers_own_wording_inside_a_verified_quote_is_accepted(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """The accepted twin. A paper that says "inhibitor" must stay quotable, or the guard is over-wide."""
        run = literature_run(
            monkeypatch,
            tmp_path,
            f'Published work describes that pocket: "{PAPER_QUOTE}". The box is centred there.',
            citations=[quote_cite(1, PAPER_QUOTE)],
        )
        accepted(run.blocks()[-1])
        assert run.report.status == "ok"
        assert len(run.report.claims) == 1
        assert "inhibitor" in run.report.claims[0].statement


class TestLiteratureClaimNumbers:
    def test_a_number_in_no_verified_quote_is_rejected(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        run = literature_run(
            monkeypatch, tmp_path, "Published work places that pocket at residues 273 to 281."
        )
        failures = " ".join(rejection(run.blocks()[-1]))
        assert "appear in none of this claim's" in failures
        assert "281" in failures

    def test_the_numbers_of_the_quote_the_claim_cites_are_accepted(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """The accepted twin: the claim may state the numbers its own verified quote contains."""
        run = literature_run(
            monkeypatch,
            tmp_path,
            "Published work places that pocket at residues 273 to 280.",
            citations=[quote_cite(1, QUOTE)],
        )
        accepted(run.blocks()[-1])
        assert run.report.status == "ok"

    IDENTIFIER_STATEMENT = "Published work describes that pocket in PDB 1TUP, the structure of UniProt P04637."

    def test_an_identifier_in_a_literature_claim_must_be_named_by_its_quote(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """Contract 19.6 amendment: an identifier mixing letters and digits (1TUP, P04637) is matched, never
        skipped. A literature claim naming one whose verified quote does not is refused, because nothing the
        claim cites says the paper is about that entry."""
        run = literature_run(
            monkeypatch, tmp_path, self.IDENTIFIER_STATEMENT, citations=[quote_cite(1, QUOTE)]
        )
        failures = " ".join(rejection(run.blocks()[-1]))
        assert "statement contains a number that is not in its quotes" in failures
        assert run.report.claims == []

    def test_an_identifier_named_by_the_quote_is_accepted(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """The accepted twin: the same statement passes once the quote names 1TUP and P04637, so the
        identifiers are read as names (agent 10's own number check skips them) and only matched by 19.6."""
        chunk = (
            "The pocket was resolved in PDB 1TUP, the structure of UniProt P04637, and the co-crystallised "
            "ligand marks that site."
        )
        run = screened_run(
            monkeypatch,
            tmp_path,
            score_claims=[score_claim(SCORE_ONLY)],
            claims=[
                {
                    "statement": self.IDENTIFIER_STATEMENT,
                    "citations": [quote_cite(1, "resolved in PDB 1TUP, the structure of UniProt P04637")],
                }
            ],
            rows=[make_row(1, text=chunk)],
        )
        accepted(run.blocks()[-1])
        assert len(run.report.claims) == 1

    def test_a_number_inside_a_verified_quote_needs_no_other_support(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        run = literature_run(
            monkeypatch,
            tmp_path,
            f'The paper states: "{PAPER_QUOTE}".',
            citations=[quote_cite(1, PAPER_QUOTE)],
        )
        accepted(run.blocks()[-1])


# =========================================== a score belongs to one compound (16.0, 16.6)
#
# The allowed numbers of a screen used to be pooled once and handed to every ranked row, so a claim about
# compound A was checked against the scores of every other compound in the screen: the screen's minimum
# and maximum, the control's medians and best reference, and every per-compound row of `controls`. A
# compound that really scored -11.0 could therefore report a reference compound's -9.8, and a mid-ranked
# compound could report the screen's best score, with no ranking word anywhere for the position check to
# catch. Each row now carries its own score, its own position and the run-level numbers only.

REFTWO_KEY = KEYS["c1ccccc1N"]      # a reference compound, scored -9.8, ranked 3rd of 10
MIDDLE_KEY = KEYS["CCCCO"]          # a library compound, scored -8.5, ranked 6th of 10


class TestAScoreBelongsToOneCompound:
    def test_a_compound_may_not_report_a_reference_compounds_score(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        run = screened_run(
            monkeypatch,
            tmp_path,
            score_claims=[
                score_claim(
                    "This compound scores -9.8 kcal/mol under AutoDock Vina in this screen.",
                    inchikey=LIB_TOP_KEY,
                )
            ],
        )
        failures = " ".join(rejection(run.blocks()[-1]))
        assert "-9.8" in failures and "are not numbers this run's results reported" in failures
        assert run.report.status == "error"

    def test_a_mid_ranked_compound_may_not_report_the_screens_best_score(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        run = screened_run(
            monkeypatch,
            tmp_path,
            score_claims=[
                score_claim(
                    "This compound scores -11.0 kcal/mol under AutoDock Vina in this screen.",
                    inchikey=MIDDLE_KEY,
                )
            ],
        )
        failures = " ".join(rejection(run.blocks()[-1]))
        assert "-11.0" in failures and "are not numbers this run's results reported" in failures

    def test_each_compound_may_report_its_own_score(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """The accepted twin: the reference compound's -9.8 is sayable in the record that owns it."""
        run = screened_run(
            monkeypatch,
            tmp_path,
            score_claims=[
                score_claim(
                    "This compound scores -9.8 kcal/mol under AutoDock Vina in this screen.",
                    inchikey=REFTWO_KEY,
                ),
                score_claim(
                    "This compound scores -8.5 kcal/mol under AutoDock Vina in this screen.",
                    inchikey=MIDDLE_KEY,
                ),
            ],
        )
        accepted(run.blocks()[-1])
        assert run.report.status == "ok"
        assert len(run.report.score_claims) == 2

    def test_the_runs_own_counts_seed_and_exhaustiveness_are_still_allowed(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        run = screened_run(
            monkeypatch,
            tmp_path,
            score_claims=[
                score_claim(
                    "This compound scores -11.0 kcal/mol at exhaustiveness 8 with seed 0, in a screen "
                    "that scored 10 compounds."
                )
            ],
        )
        accepted(run.blocks()[-1])

    def test_the_spread_of_the_screen_cannot_be_quoted_inside_one_compounds_claim(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """The deliberate consequence: an aggregate is not a fact about the compound the claim is about.

        The spread and the control are not lost - code reports both in `DockingReport.screens`, where no
        model prose can reshape them - and each reference compound's own score is sayable in its own claim.
        """
        run = screened_run(
            monkeypatch,
            tmp_path,
            score_claims=[
                score_claim(
                    "This compound scores -11.0 kcal/mol, while the reference compounds scored between "
                    "-10.0 and -9.6 kcal/mol."
                )
            ],
        )
        failures = " ".join(rejection(run.blocks()[-1]))
        assert "are not numbers this run's results reported" in failures

    def test_the_screen_view_still_reports_the_spread_and_the_control(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        run = screened_run(monkeypatch, tmp_path, score_claims=[score_claim(SCORE_ONLY)])
        view = run.report.screens[0]
        assert view["score_distribution"]["min_kcal_mol"] == -11.0
        assert view["score_distribution"]["max_kcal_mol"] == -5.0
        assert view["control"]["best_reference"] == -10.0
        assert view["control"]["median_reference"] == -9.8

    def test_a_whole_number_must_equal_the_value_it_reports(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """Contract 17.6: "-9" does not report -9.137. Rounding needs decimal places to say how far."""
        run = screened_run(
            monkeypatch,
            tmp_path,
            lib=ROUNDING_LIB,
            score_claims=[
                score_claim(
                    "This compound scores -9 kcal/mol under AutoDock Vina.", inchikey=LIB_TOP_KEY
                )
            ],
        )
        assert "not numbers this run's results reported" in " ".join(rejection(run.blocks()[-1]))


# The box reference is free text naming a co-crystallised ligand, so the pool reads it: "E20" is a ligand
# code and its digits are not a number this run measured, while "residue 2001" is.
def _setup_with_reference(reference: str) -> Any:
    box = DockingBox(
        center=(11.0, 21.0, 31.0), size=(16.0, 16.0, 16.0), origin="ligand",
        reference=reference, padding_a=4.0,
    )
    return ok_setup(RECEPTOR).model_copy(update={"box": box})


class TestIdentifiersDoNotDonateNumbersToThePool:
    def test_a_ligand_codes_digits_are_not_a_number_this_run_reported(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        run = screened_run(
            monkeypatch,
            tmp_path,
            setup=_setup_with_reference("co-crystallised ligand E20 chain A"),
            score_claims=[
                score_claim("This compound scores -11.0 kcal/mol in this screen of 20 compounds.")
            ],
        )
        failures = " ".join(rejection(run.blocks()[-1]))
        assert "20" in failures and "are not numbers this run's results reported" in failures

    def test_a_residue_number_in_the_box_reference_is_still_a_number(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """The accepted twin: the box's own residue number is data, and must stay reportable."""
        run = screened_run(
            monkeypatch,
            tmp_path,
            setup=_setup_with_reference("co-crystallised ligand at residue 2001 chain A"),
            score_claims=[
                score_claim(
                    "This compound scores -11.0 kcal/mol in a box built on the ligand at residue 2001."
                )
            ],
        )
        accepted(run.blocks()[-1])


# ============================================================================== wording (16.0, 16.10)


class TestWording:
    @pytest.mark.parametrize(
        "word",
        ["binds", "active", "hit", "potent", "selective", "efficacy", "safe", "drug", "affinity", "IC50"],
    )
    def test_a_claim_using_the_forbidden_vocabulary_is_rejected(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, word: str
    ) -> None:
        run = screened_run(
            monkeypatch,
            tmp_path,
            score_claims=[score_claim(f"This compound {word} in this screen, scoring -11.0 kcal/mol.")],
        )
        failures = " ".join(rejection(run.blocks()[-1]))
        assert "may not be used about a docking score" in failures
        assert run.report.status == "error"

    def test_a_ligand_code_that_reads_like_a_forbidden_word_cannot_become_a_claim(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """Quoting the ligand code HIT back as our own word is still a forbidden claim (16.10)."""
        run = screened_run(
            monkeypatch,
            tmp_path,
            score_claims=[score_claim("The box is centred on HIT and this compound is a HIT.")],
        )
        assert "may not be used" in " ".join(rejection(run.blocks()[-1]))

    def test_a_banned_word_in_the_message_is_rejected(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        run = screened_run(
            monkeypatch,
            tmp_path,
            score_claims=[score_claim(SCORE_ONLY)],
            message="These are the most potent compounds of the library.",
        )
        assert any(failure.startswith("message:") for failure in rejection(run.blocks()[-1]))

    def test_nothing_the_report_generates_contains_a_forbidden_word(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        run = screened_run(monkeypatch, tmp_path, score_claims=[score_claim(RANKED)])
        for screen_view in run.report.screens:
            assert is_overclaim(screen_view["wording"]) is None
            for caveat in screen_view["caveats"]:
                assert is_overclaim(caveat) is None
        for finding in run.report.findings:
            assert is_overclaim(finding.statement) is None

    def test_a_receptor_whose_id_reads_like_a_forbidden_word_does_not_crash_the_run(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        monkeypatch.setattr(screen_module, "fetch_reference_compounds", lambda *a, **k: references())
        workspace = StubWorkspace(table(), setup=ok_setup("1HIT"))
        fake = FakeLLMClient(
            [
                turn(search()),
                turn(call("screen_library", kind="experimental", identifier="1HIT", target_chembl_id=TARGET_ID)),
                turn(
                    submit(
                        "ok",
                        score_claims=[score_claim(SCORE_ONLY, receptor="1HIT")],
                    )
                ),
                done(),
            ]
        )
        report = run_docking_screen(
            fake,
            FakeConnectionFactory(search_responder(vector_rows=[make_row(1, text=CHUNK_TEXT)])),
            FakeEmbedder(),
            None,
            object(),
            "Screen against 1HIT.",
            settings=Settings(),
            session=RetrievalSession(),
            work_dir=tmp_path,
            library=LIB_SMILES,
            hgnc_id=GENE,
            uniprot_id="P05067",
            workspace=workspace,
        )
        assert report.status == "ok"
        assert report.findings and "1HIT" in report.findings[0].statement


# ============================================================================== dossier findings (16.6)


class TestFindings:
    def test_findings_come_only_from_a_screen_whose_control_passed(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        good = screened_run(monkeypatch, tmp_path, score_claims=[score_claim(RANKED)])
        assert good.report.findings
        bad = screened_run(
            monkeypatch,
            tmp_path,
            status="uninformative",
            ref=BAD_REF,
            score_claims=[score_claim(SCORE_ONLY)],
        )
        assert bad.report.status == "uninformative"
        assert bad.report.findings == []

    def test_only_the_top_five_rows_of_a_screen_become_findings(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        run = screened_run(monkeypatch, tmp_path, score_claims=[score_claim(RANKED)])
        assert run.report.screens[0]["n_ranked_total"] == 10
        ranks = sorted(finding.payload["rank"] for finding in run.report.findings)
        assert ranks == [1, 2, 3, 4, 5]

    def test_a_finding_is_a_prediction_filed_under_the_compound_kind(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        run = screened_run(monkeypatch, tmp_path, score_claims=[score_claim(RANKED)])
        for finding in run.report.findings:
            assert finding.kind == "compound"
            assert finding.evidence_tier == "computational_prediction"
            assert finding.payload["derived_from"] == "database"
            assert finding.hgnc_id == GENE
            assert finding.source_agent == SOURCE_AGENT
            assert finding.run_id == run.report.run_id
            assert finding.payload["rankings_meaningful"] is True
            assert finding.payload["control"]["verdict"] == "passed"
            assert finding.payload["score_distribution"]["n"] == 10.0
            assert finding.provenance.parameters["seed"] == 0
            assert finding.edges[0].subject.type == "compound"
            assert finding.edges[0].predicate == "scored_against"

    def test_a_finding_states_the_score_the_engine_the_receptor_and_the_box(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        run = screened_run(monkeypatch, tmp_path, score_claims=[score_claim(RANKED)])
        statement = run.report.findings[0].statement
        assert "-11.0 kcal/mol" in statement
        assert "AutoDock Vina v1.2.7" in statement
        assert RECEPTOR in statement
        assert "box from ligand" in statement
        assert "Screen control: passed" in statement
        assert "not an affinity" in statement  # the fixed score note travels with it

    def test_no_finding_is_written_without_a_gene(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        run = screened_run(
            monkeypatch, tmp_path, hgnc_id=None, score_claims=[score_claim(RANKED)]
        )
        assert run.report.status == "ok"
        assert run.report.findings == []

    def test_a_refused_screen_writes_nothing(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        run = Run(
            [turn(search()), turn(screen_call()), turn(submit("refused")), done()],
            monkeypatch=monkeypatch,
            tmp_path=tmp_path,
            setup=refused_setup(RECEPTOR),
        )
        assert run.report.findings == []
        assert run.report.screens[0]["status"] == "refused"


# ================================================== the gene-filing gate (16.6, 16.14, 16.15)
#
# The model picks the receptor, so the caller's `hgnc_id` proves nothing on its own: a run for APP whose
# model prepares p53's 1TUP would otherwise compound a p53 docking score into APP's gene dossier, where it
# would be indistinguishable from work on APP for as long as the dossier exists. A score is filed only
# when this run tied the receptor to the accession the caller named - SIFTS chains for an experimental
# entry, the model's own identifier for a predicted one - and everything else is reported in
# `unfiled_scores` with the reason, never dropped and never filed on trust.

P53 = "P04637"   # TP53, the protein of 1TUP: the wrong gene for an APP run
APP = "P05067"   # the accession `Run` passes by default, and the one `ok_setup` carries


def filing_run(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    *,
    setup: Any,
    receptor: str = RECEPTOR,
    kind: str = "experimental",
    uniprot_id: str | None = APP,
    hgnc_id: str | None = GENE,
) -> Run:
    """Retrieve, screen one receptor, report one honest score claim about the screen's best compound."""
    return Run(
        [
            turn(search()),
            turn(call("screen_library", kind=kind, identifier=receptor, target_chembl_id=TARGET_ID)),
            turn(submit("ok", score_claims=[score_claim(SCORE_ONLY, receptor=receptor)])),
            done(),
        ],
        monkeypatch=monkeypatch,
        tmp_path=tmp_path,
        setup=setup,
        uniprot_id=uniprot_id,
        hgnc_id=hgnc_id,
    )


class TestReceptorIsTheGenesProtein:
    """The predicate itself, in isolation: it is the only thing between a score and the wrong dossier."""

    def test_an_experimental_entry_counts_when_sifts_maps_the_accession_to_a_chain(self) -> None:
        setup = ok_setup(RECEPTOR, uniprot_id=APP, uniprot_chains=("A", "B"))
        assert docking_agent.receptor_is_the_genes_protein(setup, APP) is True

    def test_an_experimental_entry_of_another_protein_does_not_count(self) -> None:
        setup = ok_setup(RECEPTOR, uniprot_id=P53, uniprot_chains=("A",))
        assert docking_agent.receptor_is_the_genes_protein(setup, APP) is False

    def test_an_experimental_entry_with_no_mapped_chain_does_not_count(self) -> None:
        """The accession alone is not a tie: SIFTS has to put it on a chain in this entry."""
        setup = ok_setup(RECEPTOR, uniprot_id=APP, uniprot_chains=())
        assert docking_agent.receptor_is_the_genes_protein(setup, APP) is False

    def test_a_predicted_model_counts_only_when_its_own_identifier_is_the_accession(self) -> None:
        mine = ok_setup("AF-P05067-F1", kind="predicted", uniprot_id=None, uniprot_chains=())
        theirs = ok_setup("AF-P04637-F1", kind="predicted", uniprot_id=None, uniprot_chains=())
        assert docking_agent.receptor_is_the_genes_protein(mine, APP) is True
        assert docking_agent.receptor_is_the_genes_protein(theirs, APP) is False

    def test_an_isoform_suffix_still_names_the_same_protein(self) -> None:
        setup = ok_setup(RECEPTOR, uniprot_id="P05067-8", uniprot_chains=("A",))
        assert docking_agent.receptor_is_the_genes_protein(setup, APP) is True

    @pytest.mark.parametrize("accession", ["", "not-an-accession"])
    def test_without_a_usable_accession_nothing_is_tied(self, accession: str) -> None:
        setup = ok_setup(RECEPTOR, uniprot_id=APP, uniprot_chains=("A",))
        assert docking_agent.receptor_is_the_genes_protein(setup, accession) is False

    def test_tied_receptors_names_only_the_receptors_this_run_tied(self) -> None:
        workspace = StubWorkspace({}, setup=ok_setup(RECEPTOR, uniprot_id=APP))
        assert docking_agent.tied_receptors(workspace, [RECEPTOR, "9XYZ"], APP) == {RECEPTOR}
        assert docking_agent.tied_receptors(workspace, [RECEPTOR], P53) == set()
        assert docking_agent.tied_receptors(workspace, [RECEPTOR], None) == set()


class TestOnlyATiedScoreIsFiled:
    def test_a_score_against_another_genes_protein_is_not_filed(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        run = filing_run(
            monkeypatch, tmp_path, setup=ok_setup(RECEPTOR, uniprot_id=P53, uniprot_chains=("A",))
        )
        accepted(run.blocks()[-1])
        assert run.report.status == "ok", "the score stands; only the filing is refused"
        assert run.report.findings == [], "a p53 score must never compound into APP's dossier"
        assert run.report.unfiled_scores, "and it must not vanish either"
        reasons = " ".join(str(item["reason"]) for item in run.report.unfiled_scores)
        assert APP in reasons and "not filed under this gene" in reasons
        assert {item["receptor"] for item in run.report.unfiled_scores} == {RECEPTOR}

    def test_a_score_against_the_genes_own_protein_is_filed(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """The accepted twin: the gate must still let the run it exists for through."""
        run = filing_run(monkeypatch, tmp_path, setup=ok_setup(RECEPTOR, uniprot_id=APP))
        assert run.report.status == "ok"
        assert run.report.findings and {f.hgnc_id for f in run.report.findings} == {GENE}
        assert run.report.unfiled_scores == []

    def test_an_experimental_entry_with_no_mapped_chain_files_nothing(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        run = filing_run(
            monkeypatch, tmp_path, setup=ok_setup(RECEPTOR, uniprot_id=APP, uniprot_chains=())
        )
        assert run.report.findings == []
        assert run.report.unfiled_scores

    def test_a_predicted_model_of_the_genes_protein_is_filed(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        run = filing_run(
            monkeypatch,
            tmp_path,
            setup=ok_setup("AF-P05067-F1", kind="predicted", uniprot_id=None, uniprot_chains=()),
            receptor="AF-P05067-F1",
            kind="predicted",
        )
        assert run.report.findings and run.report.unfiled_scores == []

    def test_a_predicted_model_of_another_protein_is_not_filed(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        run = filing_run(
            monkeypatch,
            tmp_path,
            setup=ok_setup("AF-P04637-F1", kind="predicted", uniprot_id=None, uniprot_chains=()),
            receptor="AF-P04637-F1",
            kind="predicted",
        )
        assert run.report.findings == []
        assert run.report.unfiled_scores

    def test_a_gene_with_no_accession_files_nothing_and_the_reason_says_why(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        run = filing_run(monkeypatch, tmp_path, setup=ok_setup(RECEPTOR), uniprot_id=None)
        assert run.report.findings == []
        reasons = " ".join(str(item["reason"]) for item in run.report.unfiled_scores)
        assert "no uniprot_id was given" in reasons

    def test_with_no_gene_at_all_there_is_nothing_to_file_or_to_report_unfiled(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        run = filing_run(monkeypatch, tmp_path, setup=ok_setup(RECEPTOR), hgnc_id=None)
        assert run.report.status == "ok"
        assert run.report.findings == [] and run.report.unfiled_scores == []


# ================================================== the three time limits (16.14 decision 2, 16.15)


class TestTheTimeLimitsAgree:
    def test_the_ordering_the_contract_states_is_asserted_in_code(self) -> None:
        assert screen_module.MAX_SCREEN_BUDGET_S < screen_module.SCREEN_TOOL_TIMEOUT_S
        assert screen_module.SCREEN_TOOL_TIMEOUT_S < docking_agent._MAX_WALL_S
        assert (screen_module.MAX_SCREEN_BUDGET_S, screen_module.SCREEN_TOOL_TIMEOUT_S) == (35_880.0, 36_000.0)
        assert docking_agent._MAX_WALL_S == 39_600.0

    def test_the_loop_is_given_a_wall_clock_that_can_hold_a_whole_screen(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """Read off the `LoopConfig` the agent really builds. With the 900 s default a ten-hour screen is
        discarded at fifteen minutes, which is the regression 16.14 decision 2 fixed."""
        seen: list[Any] = []
        real = docking_agent.run_agent

        def capture(llm: Any, registry: Any, task: Any, config: Any, ctx: Any, **kwargs: Any) -> Any:
            seen.append(config)
            return real(llm, registry, task, config, ctx, **kwargs)

        monkeypatch.setattr(docking_agent, "run_agent", capture)
        screened_run(monkeypatch, tmp_path, score_claims=[score_claim(SCORE_ONLY)])

        assert len(seen) == 1
        config = seen[0]
        assert config.max_wall_s == docking_agent._MAX_WALL_S
        assert config.max_wall_s > screen_module.SCREEN_TOOL_TIMEOUT_S > screen_module.MAX_SCREEN_BUDGET_S
        assert config.max_steps == docking_agent._MAX_STEPS
        assert config.llm_timeout_s == Settings().llm_timeout_s


# ============================================================================== rule 4 at the boundary


class TestArgumentValidation:
    @pytest.mark.parametrize(
        "arguments",
        [
            {"status": "best", "message": "", "claims": [], "score_claims": []},
            {"status": "ok", "message": "", "claims": [], "score_claims": [], "extra": 1},
        ],
    )
    def test_a_malformed_submission_never_reaches_the_guard(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, arguments: dict[str, Any]
    ) -> None:
        run = Run(
            [turn(search(), call("submit_report", **arguments)), done()],
            monkeypatch=monkeypatch,
            tmp_path=tmp_path,
        )
        any_rejection(run.blocks()[-1])
        assert run.report.status == "error"

    @pytest.mark.parametrize(
        "claim",
        [
            {"statement": "x", "inchikey": "not-a-key", "receptor": RECEPTOR, "source_tool": "screen_library"},
            {"statement": "x", "inchikey": LIB_TOP_KEY, "receptor": "../etc/passwd", "source_tool": "screen_library"},
            {"statement": "x", "inchikey": LIB_TOP_KEY, "receptor": RECEPTOR, "source_tool": "guesswork"},
            {"statement": "...", "inchikey": LIB_TOP_KEY, "receptor": RECEPTOR, "source_tool": "screen_library"},
        ],
    )
    def test_a_malformed_score_claim_is_rejected_by_the_schema(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, claim: dict[str, Any]
    ) -> None:
        run = screened_run(monkeypatch, tmp_path, score_claims=[claim])
        any_rejection(run.blocks()[-1])
        assert run.report.status == "error"
