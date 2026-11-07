"""Agent 10's screening ledger: adversarial tests from docs/CONTRACT.md 16, 16.0, 16.3, 16.6, 16.10.

The one rule under attack here: **a screen without a working control is not a ranking.** Every path that
could turn an unchecked box, an absent control or a failed control into an ordering is tried:

* no setup, a refused setup, no Vina binary -> `refused`, nothing scored, no ordering;
* reference compounds that do not separate from the background -> `uninformative`, `rankings_meaningful`
  false, and the tool output's ordering key is renamed so no position can be quoted from it;
* too few reference or background compounds -> treated exactly like a failed control;
* a screen that ran out of room -> the counts and `stopped_because` are reported, never hidden.

No Vina binary is started and no PDBQT is written: `StubWorkspace` answers with scores from a table.
"""
from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path
from typing import Any

import pytest

from bioagents.compounds.models import Activity
from bioagents.config import Settings
from bioagents.docking.models import (
    VINA_INSTALL_MESSAGE,
    DockingBox,
    assert_no_overclaim,
    is_overclaim,
    no_score_wording,
    score_wording,
)
from bioagents.docking.screen import (
    BACKGROUND_FROM_LIBRARY_NOTE,
    MAX_SCREEN_BUDGET_S,
    SCREEN_BUDGET_MARGIN_S,
    SCREEN_TOOL_TIMEOUT_S,
    MIN_BACKGROUND_COMPOUNDS,
    MIN_REFERENCE_COMPOUNDS,
    MIN_REFERENCE_PCHEMBL,
    MIN_SEPARATION,
    NO_CONTROL_NOTE,
    PARTIAL_NOTE,
    UNINFORMATIVE_NOTE,
    ReferenceCompound,
    ScreenSupport,
    _reference_rows,
    distribution,
    evaluate_control,
    make_screen_tools,
    screen,
    separation,
)
from bioagents.docking.vina import dock
from bioagents.steplog import MemorySink, StepLogger
from bioagents.tools import ToolContext, ToolRegistry
from tests.agents.wave6_fakes import (
    BOX,
    StubWorkspace,
    fake_inchikey,
    ok_setup,
    refused_setup,
)

RECEPTOR = "1TUP"
TARGET_ID = "CHEMBL4361"

REF_SMILES = ["c1ccccc1O", "c1ccccc1N", "c1ccccc1F"]
LIB_SMILES = ["CCO", "CCCO", "CCCCO", "CCCCCO", "CC(C)O", "CC(C)CO", "CCCCCCO"]
TAGS = {
    "c1ccccc1O": "REFONE",
    "c1ccccc1N": "REFTWO",
    "c1ccccc1F": "REFTHREE",
    "CCO": "LIBONE",
    "CCCO": "LIBTWO",
    "CCCCO": "LIBTHREE",
    "CCCCCO": "LIBFOUR",
    "CC(C)O": "LIBFIVE",
    "CC(C)CO": "LIBSIX",
    "CCCCCCO": "LIBSEVEN",
}
KEYS = {smiles: fake_inchikey(tag) for smiles, tag in TAGS.items()}

GOOD_REF = (-10.0, -9.8, -9.6)
BAD_REF = (-4.0, -4.1, -4.2)
LIB_SCORES = (-11.0, -9.0, -8.5, -8.0, -7.0, -6.0, -5.0)


def table(
    *, ref: tuple[float | None, ...] = GOOD_REF, lib: tuple[float | None, ...] = LIB_SCORES
) -> dict[str, tuple[str, float | None]]:
    """The score table the stub engine answers from."""
    pairs = list(zip(REF_SMILES, ref, strict=False)) + list(zip(LIB_SMILES, lib, strict=False))
    return {smiles: (KEYS[smiles], score) for smiles, score in pairs}


def references(n: int = 3) -> list[ReferenceCompound]:
    """Reference compounds as piece 6.1 would hand them over, with ChEMBL's own measured value."""
    return [
        ReferenceCompound(
            inchikey=KEYS[smiles],
            chembl_id=f"CHEMBL{100 + index}",
            smiles=smiles,
            pchembl_value=8.0 + index / 10,
            standard_type="IC50",
            n_rows=2,
        )
        for index, smiles in enumerate(REF_SMILES[:n])
    ]


def run_screen(
    *,
    ref: tuple[float | None, ...] = GOOD_REF,
    lib: tuple[float | None, ...] = LIB_SCORES,
    n_reference: int = 3,
    library: list[str] | None = None,
    background: list[str] = [],
    setup: Any = None,
    unavailable: bool = False,
    max_ligands: int = 5000,
    total_budget_s: float = 36_000.0,
    step_logger: StepLogger | None = None,
) -> tuple[Any, StubWorkspace]:
    workspace = StubWorkspace(
        table(ref=ref, lib=lib),
        setup=ok_setup(RECEPTOR) if setup is None else setup,
        unavailable=unavailable,
    )
    result = screen(
        workspace,
        kind="experimental",
        identifier=RECEPTOR,
        library=LIB_SMILES if library is None else library,
        reference=references(n_reference),
        background=background,
        max_ligands=max_ligands,
        total_budget_s=total_budget_s,
        step_logger=step_logger,
    )
    return result, workspace


# ============================================================================== the control gates all


class TestControlGatesTheRanking:
    def test_a_control_that_separates_makes_the_ordering_meaningful(self) -> None:
        result, _ = run_screen()
        assert result.control is not None
        assert result.control.verdict == "passed"
        assert result.control.separation is not None
        assert result.control.separation >= MIN_SEPARATION
        assert result.rankings_meaningful is True
        assert result.status == "ok"
        assert [row["rank"] for row in result.ranked] == list(range(1, 11))
        assert result.ranked[0]["score_kcal_mol"] == -11.0
        assert [row["score_kcal_mol"] for row in result.ranked] == sorted(
            row["score_kcal_mol"] for row in result.ranked
        )

    def test_a_control_that_does_not_separate_makes_the_screen_uninformative(self) -> None:
        result, _ = run_screen(ref=BAD_REF)
        assert result.control is not None and result.control.verdict == "failed"
        assert result.rankings_meaningful is False
        assert result.status == "uninformative"
        assert result.caveats[0] == UNINFORMATIVE_NOTE
        assert "no ordering to quote" in result.wording

    def test_no_reference_compound_at_all_is_treated_as_a_failed_control(self) -> None:
        result, _ = run_screen(n_reference=0)
        assert result.control is not None and result.control.verdict == "not_run"
        assert result.rankings_meaningful is False
        assert result.status == "uninformative"
        assert result.caveats[0] == NO_CONTROL_NOTE

    @pytest.mark.parametrize("n_reference", [1, 2])
    def test_too_few_reference_compounds_is_treated_as_a_failed_control(self, n_reference: int) -> None:
        result, _ = run_screen(n_reference=n_reference)
        assert result.control is not None and result.control.verdict == "not_run"
        assert result.control.min_reference_required == MIN_REFERENCE_COMPOUNDS
        assert result.rankings_meaningful is False
        assert result.status == "uninformative"

    def test_too_few_background_compounds_is_treated_as_a_failed_control(self) -> None:
        result, _ = run_screen(library=LIB_SMILES[:3])
        assert result.control is not None and result.control.verdict == "not_run"
        assert result.control.min_background_required == MIN_BACKGROUND_COMPOUNDS
        assert result.rankings_meaningful is False

    def test_the_control_is_docked_first_so_a_budget_cannot_cost_it(self) -> None:
        _result, workspace = run_screen()
        assert workspace.batches[0] == REF_SMILES

    def test_a_screen_with_no_separate_background_says_the_library_was_used(self) -> None:
        result, _ = run_screen()
        assert result.control is not None and result.control.background_source == "library"
        assert BACKGROUND_FROM_LIBRARY_NOTE in result.caveats

    def test_a_caller_background_is_used_as_the_background(self) -> None:
        result, _ = run_screen(background=LIB_SMILES[:5], library=LIB_SMILES[5:])
        assert result.control is not None and result.control.background_source == "caller"

    def test_the_spread_is_always_reported(self) -> None:
        result, _ = run_screen()
        assert result.score_distribution["n"] == 10.0
        assert result.score_distribution["min_kcal_mol"] == -11.0
        assert "median_kcal_mol" in result.score_distribution
        assert "sd_kcal_mol" in result.score_distribution

    def test_a_partial_screen_reports_its_counts_and_why_it_stopped(self) -> None:
        result, _ = run_screen(max_ligands=9)
        assert result.status == "partial"
        assert result.stopped_because and "max_ligands" in result.stopped_because
        assert (result.n_requested, result.n_attempted, result.n_docked) == (10, 9, 9)
        assert PARTIAL_NOTE in result.caveats
        assert result.rankings_meaningful is True  # the control still passed

    def test_a_failed_dock_is_not_a_score(self) -> None:
        result, _ = run_screen(lib=(None, -9.0, -8.5, -8.0, -7.0, -6.0, -5.0))
        keys = {row["inchikey"] for row in result.ranked}
        assert KEYS["CCO"] not in keys
        assert result.n_docked == 9 and result.n_failed == 1


# ============================================================================== refusals


class TestRefusals:
    def test_no_setup_refuses_and_tells_the_model_to_prepare_one(self) -> None:
        result, workspace = run_screen(setup=ok_setup("2ABC"))  # a setup for another receptor
        assert result.status == "refused"
        assert result.rankings_meaningful is False
        assert result.ranked == [] and result.n_docked == 0
        assert "prepare_docking_setup" in " ".join(result.refusal_reasons)
        assert workspace.batches == []

    def test_a_refused_setup_can_never_be_scored_against(self) -> None:
        result, workspace = run_screen(setup=refused_setup(RECEPTOR))
        assert result.status == "refused"
        assert "was refused" in " ".join(result.refusal_reasons)
        assert workspace.batches == []

    def test_a_missing_vina_binary_refuses_with_the_install_message(self) -> None:
        result, workspace = run_screen(unavailable=True)
        assert result.status == "refused"
        assert "AutoDock Vina is not installed" in " ".join(result.refusal_reasons)
        assert VINA_INSTALL_MESSAGE[:40] in " ".join(result.refusal_reasons)
        assert workspace.batches == []

    def test_an_empty_library_and_control_refuses(self) -> None:
        result, _ = run_screen(library=[], n_reference=0)
        assert result.status == "refused"
        assert "no compound was given" in " ".join(result.refusal_reasons)

    def test_a_control_that_fills_the_whole_budget_refuses(self) -> None:
        result, _ = run_screen(max_ligands=3)
        assert result.status == "refused"
        assert "would leave no room for the library" in " ".join(result.refusal_reasons)

    def test_a_refusal_says_nothing_may_be_inferred_from_it(self) -> None:
        result, _ = run_screen(setup=refused_setup(RECEPTOR))
        assert "Nothing may be inferred from this refusal" in result.wording

    @pytest.mark.parametrize("max_ligands", [0, -1, 2.5, True])
    def test_a_nonsense_cap_is_refused_at_the_boundary(self, max_ligands: Any) -> None:
        from bioagents.docking.models import DockingError

        with pytest.raises(DockingError):
            run_screen(max_ligands=max_ligands)


# ============================================================================== the arithmetic


class TestControlArithmetic:
    def test_separation_is_the_share_of_pairs_the_reference_wins(self) -> None:
        assert separation([-10.0], [-5.0]) == 1.0
        assert separation([-5.0], [-10.0]) == 0.0
        assert separation([-5.0], [-5.0]) == 0.5  # a tie counts a half
        assert separation([-10.0, -4.0], [-5.0, -6.0]) == 0.5

    def test_separation_of_an_empty_set_is_none(self) -> None:
        assert separation([], [-5.0]) is None
        assert separation([-5.0], []) is None

    def test_evaluate_control_decides_in_code_and_states_its_threshold(self) -> None:
        control = evaluate_control([-10.0] * 3, [-5.0] * 5, background_source="library")
        assert control.verdict == "passed"
        assert control.threshold == MIN_SEPARATION
        assert control.n_reference == 3 and control.n_background == 5
        assert control.best_reference == -10.0

    def test_a_control_exactly_on_the_threshold_passes(self) -> None:
        # Each of 3 reference compounds beats 7 of 10 background compounds: separation 0.7, the floor.
        background = [-11.0, -12.0, -13.0, *([-5.0] * 7)]
        control = evaluate_control([-10.0] * 3, background, background_source="library")
        assert control.separation == MIN_SEPARATION
        assert control.verdict == "passed"

    def test_a_control_just_under_the_threshold_fails(self) -> None:
        background = [-11.0, -12.0, -13.0, -10.5, *([-5.0] * 6)]
        control = evaluate_control([-10.0] * 3, background, background_source="library")
        assert control.separation is not None and control.separation < MIN_SEPARATION
        assert control.verdict == "failed"

    def test_distribution_of_one_score_has_no_spread(self) -> None:
        spread = distribution([-9.0])
        assert spread["n"] == 1.0 and spread["sd_kcal_mol"] == 0.0
        assert spread["min_kcal_mol"] == spread["max_kcal_mol"] == -9.0

    def test_distribution_of_nothing_is_a_count_of_nothing(self) -> None:
        assert distribution([]) == {"n": 0.0}


class TestReferenceCompoundsFromChembl:
    """A reference compound exists only because ChEMBL recorded a measured value (contract 16.6)."""

    @staticmethod
    def activity(**overrides: Any) -> Activity:
        row: dict[str, Any] = {
            "molecule_chembl_id": "CHEMBL1",
            "target_chembl_id": TARGET_ID,
            "standard_type": "IC50",
            "standard_relation": "=",
            "standard_value": 5.0,
            "standard_units": "nM",
            "pchembl_value": 8.3,
            "assay_type": "B",
            "assay_description": "binding assay",
            "target_organism": "Homo sapiens",
            "data_validity_comment": None,
            "document_chembl_id": "CHEMBL_DOC",
        }
        row.update(overrides)
        return Activity.model_validate(row)

    def test_a_measured_human_binding_row_becomes_a_reference(self) -> None:
        best = _reference_rows([self.activity()], min_pchembl=MIN_REFERENCE_PCHEMBL)
        assert best["CHEMBL1"][0] == 8.3

    @pytest.mark.parametrize(
        "overrides",
        [
            {"standard_relation": ">", "pchembl_value": None},   # censored: never a value
            {"standard_relation": ">", "pchembl_value": 8.3},    # censored even with a number attached
            {"assay_type": "F"},                                 # functional, not binding
            {"target_organism": "Rattus norvegicus"},            # not human
            {"data_validity_comment": "Potential transcription error"},
            {"pchembl_value": 4.0},                              # below the floor
            {"pchembl_value": None},
        ],
    )
    def test_a_row_that_may_not_carry_a_value_is_never_a_reference(self, overrides: dict[str, Any]) -> None:
        best = _reference_rows([self.activity(**overrides)], min_pchembl=MIN_REFERENCE_PCHEMBL)
        assert best == {}


# ============================================================================== the model-callable tool


def tool_result(
    *,
    ref: tuple[float | None, ...] = GOOD_REF,
    target: str | None = TARGET_ID,
    n_reference: int = 3,
    chembl: bool = True,
    monkeypatch: pytest.MonkeyPatch,
    setup: Any = None,
) -> dict[str, Any]:
    """Call `screen_library` through the real registry and return what the model would see."""
    from bioagents.docking import screen as screen_module

    monkeypatch.setattr(
        screen_module, "fetch_reference_compounds", lambda *a, **k: references(n_reference)
    )
    workspace = StubWorkspace(table(ref=ref), setup=ok_setup(RECEPTOR) if setup is None else setup)
    support = ScreenSupport(
        workspace,
        library=LIB_SMILES,
        chembl_http=object() if chembl else None,
        settings=Settings(),
    )
    registry = ToolRegistry()
    for tool in make_screen_tools(support):
        registry.register(tool)
    arguments: dict[str, Any] = {"kind": "experimental", "identifier": RECEPTOR}
    if target is not None:
        arguments["target_chembl_id"] = target
    outcome = registry.execute("screen_library", arguments, ToolContext(run_id="direct"))
    assert outcome.ok, outcome.content
    assert isinstance(outcome.data, dict)
    return outcome.data


class TestScreenLibraryTool:
    def test_a_meaningful_screen_shows_its_ordering(self, monkeypatch: pytest.MonkeyPatch) -> None:
        output = tool_result(monkeypatch=monkeypatch)
        assert output["status"] == "ok"
        assert output["rankings_meaningful"] is True
        assert output["ranked"] and "scores_without_a_usable_control" not in output
        assert output["control"]["verdict"] == "passed"
        assert output["evidence_tier"] == "computational_prediction"
        assert output["provenance"]["tool_version"]
        assert list(output)[0] == "status"

    def test_an_uninformative_screen_has_no_readable_ordering(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        output = tool_result(ref=BAD_REF, monkeypatch=monkeypatch)
        assert output["status"] == "uninformative"
        assert output["rankings_meaningful"] is False
        assert "ranked" not in output, "an uninformative screen must not expose a key called 'ranked'"
        assert output["scores_without_a_usable_control"]
        assert any(UNINFORMATIVE_NOTE == caveat for caveat in output["caveats"])

    def test_no_target_means_no_control_and_no_ordering(self, monkeypatch: pytest.MonkeyPatch) -> None:
        output = tool_result(target=None, monkeypatch=monkeypatch)
        assert output["rankings_meaningful"] is False
        assert "ranked" not in output
        assert any("no target_chembl_id was given" in caveat.lower() for caveat in output["caveats"])

    def test_a_target_with_no_chembl_rows_always_yields_an_uninformative_screen(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        output = tool_result(n_reference=0, monkeypatch=monkeypatch)
        assert output["status"] == "uninformative"
        assert output["rankings_meaningful"] is False
        assert output["control"]["verdict"] == "not_run"
        assert "ranked" not in output

    def test_chembl_unreachable_is_a_failure_to_read_not_an_absence(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        output = tool_result(chembl=False, monkeypatch=monkeypatch)
        assert output["rankings_meaningful"] is False
        assert any("not reachable" in caveat for caveat in output["caveats"])

    def test_a_refused_setup_is_returned_as_a_refusal_not_an_empty_screen(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        output = tool_result(setup=refused_setup(RECEPTOR), monkeypatch=monkeypatch)
        assert output["status"] == "refused"
        assert output["refusal_reasons"]
        assert output["n_docked"] == 0
        assert "ranked" not in output

    @pytest.mark.parametrize(
        "arguments",
        [
            {"kind": "crystal", "identifier": RECEPTOR},
            {"kind": "experimental", "identifier": "1T"},
            {"kind": "experimental", "identifier": RECEPTOR, "target_chembl_id": "BOGUS1"},
            {"kind": "experimental", "identifier": RECEPTOR, "exhaustiveness": 64},
            {"kind": "experimental", "identifier": RECEPTOR, "max_compounds": 0},
            {"kind": "experimental", "identifier": RECEPTOR, "library": ["CCO"]},
            {"kind": "experimental", "identifier": RECEPTOR, "smiles": "CCO"},
        ],
    )
    def test_bad_arguments_never_reach_the_engine(
        self, monkeypatch: pytest.MonkeyPatch, arguments: dict[str, Any]
    ) -> None:
        from bioagents.docking import screen as screen_module

        monkeypatch.setattr(screen_module, "fetch_reference_compounds", lambda *a, **k: references())
        workspace = StubWorkspace(table(), setup=ok_setup(RECEPTOR))
        support = ScreenSupport(workspace, library=LIB_SMILES, chembl_http=object(), settings=Settings())
        registry = ToolRegistry()
        for tool in make_screen_tools(support):
            registry.register(tool)
        outcome = registry.execute("screen_library", arguments, ToolContext(run_id="direct"))
        assert outcome.ok is False
        assert outcome.error_kind == "invalid_arguments"
        assert workspace.batches == []

    def test_the_model_cannot_supply_the_compounds(self) -> None:
        from bioagents.docking.screen import ScreenLibraryInput

        assert set(ScreenLibraryInput.model_fields) == {
            "kind",
            "identifier",
            "target_chembl_id",
            "max_compounds",
            "exhaustiveness",
        }


# ============================================================== the time budget (16.14 decision 2, 16.15)


class TestTheBudgetFitsInsideTheToolTimeout:
    """Three limits have to agree, or a screen that ran for hours is thrown away by the limit above it.

    The ordering is clamped budget < this tool's timeout < agent 10's wall clock. Unclamping the budget
    leaves every other test in this file passing, which is how it stayed untested: the screens here are
    seconds long, so nothing notices a budget that can never be spent.
    """

    def test_the_ordering_holds(self) -> None:
        assert MAX_SCREEN_BUDGET_S < SCREEN_TOOL_TIMEOUT_S
        assert SCREEN_TOOL_TIMEOUT_S - MAX_SCREEN_BUDGET_S == SCREEN_BUDGET_MARGIN_S

    def test_a_configured_budget_longer_than_the_timeout_is_clamped(self) -> None:
        support = ScreenSupport(
            StubWorkspace(table(), setup=ok_setup(RECEPTOR)), library=LIB_SMILES, settings=Settings()
        )
        settings = Settings()
        assert settings.screen_total_budget_s > MAX_SCREEN_BUDGET_S, "the configured budget is the one 16.8 sets"
        _cap, budget = support.limits(ToolContext(run_id="direct", settings=settings), None)
        assert budget == MAX_SCREEN_BUDGET_S
        assert budget < SCREEN_TOOL_TIMEOUT_S, "a budget the timeout kills mid-run loses the whole screen"

    def test_a_shorter_configured_budget_is_left_alone(self) -> None:
        support = ScreenSupport(
            StubWorkspace(table(), setup=ok_setup(RECEPTOR)), library=LIB_SMILES, settings=Settings()
        )
        settings = Settings(screen_total_budget_s=600.0)
        _cap, budget = support.limits(ToolContext(run_id="direct", settings=settings), None)
        assert budget == 600.0

    def test_the_tool_is_registered_with_the_timeout_the_ordering_names(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from bioagents.docking import screen as screen_module

        monkeypatch.setattr(screen_module, "fetch_reference_compounds", lambda *a, **k: references())
        support = ScreenSupport(
            StubWorkspace(table(), setup=ok_setup(RECEPTOR)), library=LIB_SMILES, settings=Settings()
        )
        tool = next(item for item in make_screen_tools(support) if item.name == "screen_library")
        assert tool.timeout_s == SCREEN_TOOL_TIMEOUT_S


# ============================================================================== wording and logging


class TestWordingAndLogging:
    def test_every_sentence_the_screen_generates_passes_the_wording_rule(self) -> None:
        for ref in (GOOD_REF, BAD_REF):
            result, _ = run_screen(ref=ref)
            assert_no_overclaim(result.wording)
            for caveat in result.caveats:
                assert_no_overclaim(caveat)

    @pytest.mark.parametrize(
        "word",
        ["binds", "active", "hit", "potent", "selective", "efficacy", "safe", "drug", "affinity", "ic50"],
    )
    def test_the_forbidden_vocabulary_is_really_forbidden(self, word: str) -> None:
        assert is_overclaim(f"this compound {word} something") is not None

    def test_no_sentence_a_screen_generates_contains_a_forbidden_word(self) -> None:
        result, _ = run_screen()
        assert result.control is not None
        sentences = [result.wording, result.control.reason, result.control.note, *result.caveats]
        for sentence in sentences:
            assert is_overclaim(sentence) is None, sentence

    def test_a_chembl_label_in_the_rows_is_carried_as_attributed_data(self) -> None:
        """"IC50" appears only as ChEMBL's own `standard_type`, in a field that names its source."""
        result, _ = run_screen()
        dumped = json.dumps(result.model_dump(), default=str)
        rows = [row for row in result.controls if row["role"] == "reference"]
        assert rows and all(row["pchembl_standard_type"] == "IC50" for row in rows)
        assert all("ChEMBL" in row["pchembl_source"] for row in rows)
        assert "IC50" not in result.wording
        assert dumped.count("IC50") == len(rows)

    def test_the_screen_is_logged_against_the_runs_own_id(self) -> None:
        sink = MemorySink()
        logger = StepLogger("4f8c9e42-0000-4000-8000-000000000022", [sink])
        run_screen(step_logger=logger)
        assert [record.name for record in sink.records] == ["screen"]
        record = sink.records[0]
        assert record.run_id == logger.run_id
        assert record.kind == "tool"
        assert record.inputs["receptor"] == RECEPTOR
        assert record.inputs["n_reference"] == 3
        assert record.output["control"] == "passed"
        assert record.output["rankings_meaningful"] is True

    def test_a_receptor_id_that_contains_a_forbidden_word_does_not_crash_the_wording(self) -> None:
        """Text we did not write is data (contract 16.10): a PDB entry such as 1HIT must not raise."""
        text = score_wording(score=-9.1, receptor="1HIT", vina_version="AutoDock Vina v1.2.7")
        assert "1HIT" in text

    def test_a_screen_against_a_receptor_named_like_a_forbidden_word_still_reports(self) -> None:
        workspace = StubWorkspace(table(), setup=ok_setup("1HIT"))
        result = screen(
            workspace,
            kind="experimental",
            identifier="1HIT",
            library=LIB_SMILES,
            reference=references(),
            max_ligands=5000,
            total_budget_s=36_000.0,
        )
        assert result.status == "ok"
        assert "1HIT" in result.wording


# ============================================================================== engine text is data


class TestEngineTextIsData:
    """Vina's own output is not our claim (contract 16.10), and it must never crash a run."""

    @staticmethod
    def _files(tmp_path: Path) -> tuple[Path, Path, Path]:
        binary = tmp_path / "vina_1.2.7"
        binary.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
        os.chmod(binary, 0o755)
        receptor = tmp_path / "receptor.pdbqt"
        receptor.write_text("ATOM      1  N   ALA A   1      0.000   0.000   0.000\n", encoding="utf-8")
        ligand = tmp_path / "lig_HIT.pdbqt"
        ligand.write_text("ATOM      1  C   HIT A   1      0.000   0.000   0.000\n", encoding="utf-8")
        return binary, receptor, ligand

    @staticmethod
    def _runner(stdout: str = "", stderr: str = "", returncode: int = 0) -> Any:
        def runner(arguments: list[str], **_kwargs: Any) -> subprocess.CompletedProcess[str]:
            if "--version" in arguments:
                return subprocess.CompletedProcess(arguments, 0, "AutoDock Vina v1.2.7\n", "")
            return subprocess.CompletedProcess(arguments, returncode, stdout, stderr)

        return runner

    def test_a_stderr_that_contains_a_forbidden_word_does_not_crash_the_run(self, tmp_path: Path) -> None:
        binary, receptor, ligand = self._files(tmp_path)
        result = dock(
            binary,
            receptor,
            ligand,
            BOX,
            exhaustiveness=8,
            seed=0,
            timeout_s=5.0,
            inchikey=fake_inchikey("HIT"),
            receptor_label="1HIT",
            runner=self._runner(stderr="Error: could not bind to the requested socket\n", returncode=1),
        )
        assert result.status == "failed"
        assert result.best_score is None
        assert "bind" in result.wording  # quoted engine text, substituted after our own check
        assert "not a low score" in result.wording

    def test_the_quoted_engine_text_never_becomes_a_claim(self) -> None:
        """Our own sentence passes the check; the engine's words are only ever substituted into it."""
        template_text = no_score_wording(receptor="1HIT", reasons=["the engine could not bind a socket"])
        assert "could not bind a socket" in template_text
        # The same words written by us, not quoted from the engine, are rejected.
        assert is_overclaim("the compound binds the pocket") is not None

    def test_a_timeout_is_a_failure_not_a_score(self, tmp_path: Path) -> None:
        binary, receptor, ligand = self._files(tmp_path)

        def runner(arguments: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
            if "--version" in arguments:
                return subprocess.CompletedProcess(arguments, 0, "AutoDock Vina v1.2.7\n", "")
            raise subprocess.TimeoutExpired(arguments, 5.0)

        result = dock(
            binary, receptor, ligand, BOX, exhaustiveness=8, seed=0, timeout_s=5.0, runner=runner
        )
        assert result.status == "failed" and result.best_score is None
        assert "did not finish" in " ".join(result.refusal_reasons)

    def test_a_blind_box_is_refused_at_the_engine_boundary(self, tmp_path: Path) -> None:
        from bioagents.docking.models import DockingError

        binary, receptor, ligand = self._files(tmp_path)
        huge = DockingBox(
            center=(0.0, 0.0, 0.0), size=(200.0, 200.0, 200.0), origin="ligand", reference="x", padding_a=4.0
        )
        with pytest.raises(DockingError):
            dock(
                binary, receptor, ligand, huge, exhaustiveness=8, seed=0, timeout_s=5.0,
                runner=self._runner(),
            )
