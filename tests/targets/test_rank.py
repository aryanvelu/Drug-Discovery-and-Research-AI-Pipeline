"""Agent 12's ranking: adversarial tests from docs/CONTRACT.md 16, 16.0, 16.4, 16.7, 16.8, 16.10, 16.13.

What is attacked here is the arithmetic and the honesty of the ranking, because a ranking that cannot be
re-derived is a number nobody can argue with:

* genetic and text-mined evidence are never summed into one number without the split being shown, and
  `genetic_association` never absorbs `genetic_literature`;
* every row can be re-derived by hand from its components, their weights and `weight_total`;
* every ranking says `weights_calibrated: false`;
* a target Open Targets lists no `genetic_association` evidence for stays in the ranking, is named, and is
  never described as having "no evidence" or as being safe;
* a text-mined-only row says "TEXT-MINED";
* `rollup_note()` travels with every result and states the cost of the indirect rollup.

No network: Open Targets answers through `httpx.MockTransport`.
"""
from __future__ import annotations

from typing import Any

import pytest

from bioagents.config import Settings
from bioagents.targets.models import (
    DIRECT_ONLY_NOTE,
    INDIRECT_NOTE,
    TEXT_MINED_DATATYPES,
    Association,
    DatatypeScore,
    banned_words,
)
from bioagents.targets.rank import (
    COMPONENT_DATATYPES,
    GENETIC_COMPONENT,
    MAX_ROWS_IN_OUTPUT,
    MISSING_COMPONENT_NOTE,
    SPLIT_NOTE,
    UNWEIGHTED_NOTE,
    WEIGHTS_NOTE,
    RankingLedger,
    RankTargetsInput,
    component_datatypes,
    make_rank_targets_tool,
    priority_score,
    rank_associations,
    rank_weights,
    ranking_statement,
)
from bioagents.tools import ToolContext, ToolRegistry
from tests.agents.wave6_fakes import graphql_router, ot_client

DISEASE = "MONDO_0004975"
DISEASE_NAME = "Alzheimer disease"
APP = "ENSG00000142192"
APOE = "ENSG00000130203"
RELEASE = "26.09"

# Verified live on 2026-11-03 and recorded in contract 16.4 / 16.10: APOE against hyperlipoproteinemia
# type 3 scores 0.803 overall from genetic_association 0.936, genetic_literature 0.847, animal_model
# 0.553, literature 0.350; APP scores 0.874 indirect against Alzheimer disease.
# `clinical` is the Open Targets 26.09 datatype id for drugs and clinical candidates; there is no
# `known_drug` datatype (contract 18.43 item 3), so a fixture that used it tested a key that never arrives.
APP_SCORES = {
    "genetic_association": 0.936,
    "clinical": 0.2,
    "animal_model": 0.553,
    "literature": 0.35,
    "somatic_mutation": 0.1,
}
APOE_SCORES = {"literature": 0.9, "genetic_literature": 0.8}


def association(
    target_id: str, symbol: str, score: float, breakdown: dict[str, float], *, disease_name: str = DISEASE_NAME
) -> Association:
    return Association(
        disease_id=DISEASE,
        disease_name=disease_name,
        score=score,
        datatype_scores=[DatatypeScore(id=name, score=value) for name, value in breakdown.items()],
        target_id=target_id,
        target_symbol=symbol,
    )


def ranking(*, enable_indirect: bool = True, extra: list[Association] | None = None) -> Any:
    associations = [
        association(APP, "APP", 0.874, APP_SCORES),
        association(APOE, "APOE", 0.4, APOE_SCORES),
        *(extra or []),
    ]
    return rank_associations(
        associations,
        release=RELEASE,
        weights=rank_weights(Settings()),
        disease_id=DISEASE,
        disease_name=DISEASE_NAME,
        enable_indirect=enable_indirect,
        targets_total=13_006,
    )


def row_for(symbol: str) -> Any:
    found = ranking().row_for(symbol)
    assert found is not None
    return found


# ============================================================================== the split (16.4, 16.7)


class TestTheSplitIsAlwaysShown:
    @pytest.mark.parametrize("symbol", ["APP", "APOE"])
    def test_the_three_parts_sum_to_the_composite(self, symbol: str) -> None:
        row = row_for(symbol)
        total = row.genetic_score + row.other_score + row.text_mined_score
        assert total == pytest.approx(row.priority_score, abs=1e-12)

    def test_genetic_and_text_mined_are_reported_separately(self) -> None:
        # Genetics-first weights (contract 18.43 item 3) total 1.0, so each part is weight * value.
        row = row_for("APP")
        assert row.genetic_score == pytest.approx(0.6 * 0.936)
        assert row.text_mined_score == pytest.approx(0.05 * 0.35)
        # clinical carries weight 0, and affected_pathway/expression are absent for APP: only animal_model.
        assert row.other_score == pytest.approx(0.15 * 0.553 + 0.0 * 0.2)
        assert row.text_mined_datatypes == ["literature"]

    def test_genetic_literature_is_never_folded_into_genetic_association(self) -> None:
        """`genetic_literature` is text-mined: counting it as genetics would invent experimental support."""
        assert component_datatypes(GENETIC_COMPONENT) == (GENETIC_COMPONENT,)
        assert set(COMPONENT_DATATYPES["literature"]) == {"literature", "genetic_literature"}
        row = row_for("APOE")
        assert row.genetic_score == 0.0
        assert row.has_genetic_evidence is False
        assert row.text_mined_score == pytest.approx(0.05 * 0.9)  # max of the two text-mined scores
        assert set(row.text_mined_datatypes) == {"literature", "genetic_literature"}
        assert TEXT_MINED_DATATYPES == frozenset({"literature", "genetic_literature"})

    def test_every_component_is_listed_with_its_weight_and_contribution(self) -> None:
        row = row_for("APP")
        # Largest weight first, ties by name; clinical (weight 0) is still listed, not dropped.
        assert [component.name for component in row.components] == [
            "genetic_association",
            "animal_model",
            "affected_pathway",
            "expression",
            "literature",
            "clinical",
        ]
        weights = rank_weights(Settings())
        for component in row.components:
            assert component.weight == weights[component.name]
            assert component.datatypes == list(component_datatypes(component.name))
            assert component.weighted == pytest.approx(component.weight * component.value)
            assert component.source == "opentargets_datatype_score"
        assert row.weight_total == pytest.approx(sum(weights.values()))

    @pytest.mark.parametrize("symbol", ["APP", "APOE"])
    def test_any_row_can_be_re_derived_by_hand(self, symbol: str) -> None:
        row = row_for(symbol)
        by_hand = sum(component.weighted for component in row.components) / row.weight_total
        assert by_hand == pytest.approx(row.priority_score, abs=1e-12)

    def test_the_split_note_travels_with_the_ranking(self) -> None:
        assert "never presented as one number without that split" in SPLIT_NOTE
        assert "co-mentioned in papers" in SPLIT_NOTE


# ============================================================================== uncalibrated weights


class TestWeightsAreUncalibrated:
    def test_every_ranking_says_the_weights_are_not_calibrated(self) -> None:
        result = ranking()
        assert result.weights_calibrated is False
        assert "UNCALIBRATED" in WEIGHTS_NOTE
        assert "uncalibrated" in ranking_statement(result).lower()

    def test_the_composite_is_our_prediction_over_database_values(self) -> None:
        result = ranking()
        assert result.evidence_tier == "computational_prediction"
        assert result.derived_from == "database"

    def test_open_targets_own_score_and_rank_travel_beside_ours(self) -> None:
        row = row_for("APP")
        assert row.opentargets_score == 0.874
        assert row.opentargets_rank == 1
        assert row.opentargets_datatype_scores["genetic_association"] == 0.936
        assert f"{row.opentargets_score:.3f}" in row.statement
        assert "Open Targets' own numbers, quoted" in row.statement

    def test_rows_are_ordered_by_our_composite_not_by_open_targets(self) -> None:
        result = ranking()
        assert [row.rank for row in result.rows] == [1, 2]
        assert [row.target_symbol for row in result.rows] == ["APP", "APOE"]
        assert [row.priority_score for row in result.rows] == sorted(
            (row.priority_score for row in result.rows), reverse=True
        )

    @pytest.mark.parametrize(
        "weights",
        [
            {},
            None,
            "genetic_association",
            {"genetic_association": 0.0},
            {"genetic_association": -0.4},
            {"genetic_association": "a lot"},
            {"genetic_association": float("inf")},
            {"genetic_association": float("nan")},
            {"genetic_association": True},
            {"": 0.4},
            {f"w{index}": 0.1 for index in range(17)},
        ],
    )
    def test_a_broken_weight_set_refuses_to_rank(self, weights: Any) -> None:
        """Fails closed: a weight set nobody chose would silently produce an order nobody chose."""

        class _Settings:
            target_rank_weights = weights

        with pytest.raises(ValueError):
            rank_weights(_Settings())  # type: ignore[arg-type]

    def test_the_configured_weights_are_the_owners_genetics_first_choice(self) -> None:
        """Contract 18.43 item 3: the owner's "Genetics-first" set, with `clinical` replacing `known_drug`."""
        assert rank_weights(Settings()) == {
            "genetic_association": 0.6,
            "animal_model": 0.15,
            "affected_pathway": 0.1,
            "expression": 0.1,
            "literature": 0.05,
            "clinical": 0.0,
        }
        assert "known_drug" not in Settings().target_rank_weights
        assert sum(Settings().target_rank_weights.values()) == pytest.approx(1.0)

    def test_a_single_zero_weight_is_accepted(self) -> None:
        """Accepted twin of the all-zero refusal: one key at 0 (as `clinical` is) is a valid choice."""

        class _Settings:
            target_rank_weights = {"genetic_association": 0.6, "clinical": 0.0}

        assert rank_weights(_Settings()) == {"genetic_association": 0.6, "clinical": 0.0}  # type: ignore[arg-type]

    def test_an_all_zero_weight_set_is_refused(self) -> None:
        class _Settings:
            target_rank_weights = {"genetic_association": 0.0, "clinical": 0.0}

        with pytest.raises(ValueError, match="all zero"):
            rank_weights(_Settings())  # type: ignore[arg-type]

    def test_an_empty_component_list_scores_zero_rather_than_dividing_by_zero(self) -> None:
        assert priority_score([]) == 0.0

    def test_the_model_cannot_pass_weights_a_query_or_a_url(self) -> None:
        assert set(RankTargetsInput.model_fields) == {"disease_id", "max_targets"}


# ============================================================================== absence is reported


class TestAbsenceIsReportedNotHidden:
    def test_a_target_with_no_genetic_evidence_stays_in_the_ranking_and_is_named(self) -> None:
        result = ranking()
        assert result.without_genetic_evidence == ["APOE"]
        assert "APOE" in [row.target_symbol for row in result.rows]
        assert "lists no genetic_association evidence" in ranking_statement(result)

    def test_the_row_statement_marks_the_absence(self) -> None:
        row = row_for("APOE")
        assert GENETIC_COMPONENT in row.missing_components
        assert "lists no" in row.statement
        assert "absent record is not a demonstrated absence" in row.statement

    @pytest.mark.parametrize("symbol", ["APP", "APOE"])
    def test_absence_is_never_worded_as_no_evidence_or_as_safe(self, symbol: str) -> None:
        row = row_for(symbol)
        assert "no evidence" not in row.statement.lower()
        assert banned_words(row.statement) == []
        assert "safe" not in row.statement.lower()

    def test_the_ranking_header_never_calls_an_absence_no_evidence(self) -> None:
        statement = ranking_statement(ranking())
        assert "no evidence" not in statement.lower()
        assert banned_words(statement) == []

    def test_a_text_mined_only_row_says_text_mined(self) -> None:
        result = ranking()
        assert result.text_mined_only_targets == ["APOE"]
        row = row_for("APOE")
        assert row.text_mined_only is True
        assert "TEXT-MINED" in row.statement
        assert "TEXT-MINED" in ranking_statement(result)

    def test_a_row_with_experimental_evidence_is_not_marked_text_mined_only(self) -> None:
        assert row_for("APP").text_mined_only is False

    def test_a_missing_component_is_shown_at_zero_rather_than_dropped(self) -> None:
        row = row_for("APP")
        for name in ("affected_pathway", "expression"):  # APP's fixture has neither datatype
            component = next(c for c in row.components if c.name == name)
            assert component.present is False
            assert component.value == 0.0 and component.weighted == 0.0
        # clinical was returned (0.2), so it is not missing even though its weight is 0.
        assert row.missing_components == ["affected_pathway", "expression"]
        assert "A component Open Targets lists no evidence for scores 0.0" in MISSING_COMPONENT_NOTE

    def test_a_datatype_no_weight_covers_is_shown_contributing_nothing(self) -> None:
        row = row_for("APP")
        # somatic_mutation has no weight key; clinical has one, at weight 0. Both are shown, contributing 0.
        assert row.unweighted_datatypes == {"clinical": 0.2, "somatic_mutation": 0.1}
        assert "contribute" in UNWEIGHTED_NOTE
        # 0.6*0.936 + 0.15*0.553 + 0.05*0.35 = 0.5616 + 0.08295 + 0.0175, over a weight total of 1.0.
        assert row.priority_score == pytest.approx(0.66205)

    def test_a_disease_name_that_contains_a_banned_word_does_not_break_the_ranking(self) -> None:
        """"benign prostatic hyperplasia" is Open Targets' word, quoted, not ours (contract 16.10)."""
        result = rank_associations(
            [association(APP, "APP", 0.5, APP_SCORES, disease_name="benign prostatic hyperplasia")],
            release=RELEASE,
            weights=rank_weights(Settings()),
            disease_id=DISEASE,
            disease_name="benign prostatic hyperplasia",
            enable_indirect=True,
        )
        statement = result.rows[0].statement
        assert '"benign prostatic hyperplasia"' in statement
        assert banned_words(statement) == []
        assert banned_words(ranking_statement(result)) == []

    def test_a_row_with_no_target_id_is_left_out_rather_than_ranked_blind(self) -> None:
        nameless = Association(
            disease_id=DISEASE,
            disease_name=DISEASE_NAME,
            score=0.9,
            datatype_scores=[DatatypeScore(id="genetic_association", score=0.9)],
        )
        result = rank_associations(
            [nameless],
            release=RELEASE,
            weights=rank_weights(Settings()),
            disease_id=DISEASE,
            enable_indirect=True,
        )
        assert result.rows == [] and result.n_ranked == 0


# ============================================================================== the rollup (16.10)


class TestRollup:
    def test_the_indirect_rollup_note_states_its_cost(self) -> None:
        assert "parent term" in INDIRECT_NOTE and "subtype" in INDIRECT_NOTE
        assert "not aggregated in" in DIRECT_ONLY_NOTE

    @pytest.mark.parametrize("indirect", [True, False])
    def test_the_ranking_records_which_rollup_produced_it(self, indirect: bool) -> None:
        result = ranking(enable_indirect=indirect)
        assert result.enable_indirect is indirect


# ============================================================================== the model-callable tool


def ot_payload(
    *,
    rows: list[dict[str, Any]] | None = None,
    disease_name: str = DISEASE_NAME,
    total: int = 13_006,
    disease: bool = True,
) -> dict[str, Any]:
    default_rows = [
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
    ]
    body: dict[str, Any] = {"meta": {"dataVersion": {"year": "26", "month": "09", "iteration": None}}}
    if disease:
        body["disease"] = {
            "id": DISEASE,
            "name": disease_name,
            "associatedTargets": {"count": total, "rows": default_rows if rows is None else rows},
        }
    else:
        body["disease"] = None
    return {"data": body}


def rank_tool_result(
    answer: Any = None, *, settings: Settings | None = None, disease_id: str = DISEASE, max_targets: int = 25
) -> tuple[dict[str, Any], RankingLedger]:
    """Call `rank_targets` through the real registry and return what the model would see."""
    handler = graphql_router({"BioagentsDiseaseTargets": answer if answer is not None else ot_payload()})
    ledger = RankingLedger()
    registry = ToolRegistry()
    registry.register(
        make_rank_targets_tool(ot_client(handler), settings=settings or Settings(), ledger=ledger)
    )
    outcome = registry.execute(
        "rank_targets", {"disease_id": disease_id, "max_targets": max_targets}, ToolContext(run_id="run-1")
    )
    assert outcome.ok, outcome.content
    assert isinstance(outcome.data, dict)
    return outcome.data, ledger


class TestRankTargetsTool:
    def test_a_ranking_carries_its_weights_its_caveats_and_its_release(self) -> None:
        output, ledger = rank_tool_result()
        assert output["status"] == "ok"
        assert list(output)[0] == "status"
        assert output["weights_calibrated"] is False
        assert output["weights"] == Settings().target_rank_weights
        assert output["release"] == RELEASE
        assert output["provenance"]["release"] == RELEASE
        assert output["evidence_tier"] == "computational_prediction"
        assert output["derived_from"] == "database"
        assert WEIGHTS_NOTE in output["notes"]
        assert INDIRECT_NOTE in output["notes"]
        assert ledger.for_run("run-1")[0].n_ranked == 2

    def test_every_row_shows_its_components_and_its_split(self) -> None:
        output, _ = rank_tool_result()
        assert output["n_ranked"] == 2 and output["rows_shown"] == 2
        for row in output["rows"]:
            assert row["components"], "a composite may never travel without its components"
            assert row["weight_total"] == pytest.approx(1.0)
            parts = row["genetic_score"] + row["other_curated_score"] + row["text_mined_score"]
            assert parts == pytest.approx(row["priority_score"], abs=1e-5)
            by_hand = sum(c["weighted"] for c in row["components"]) / row["weight_total"]
            assert by_hand == pytest.approx(row["priority_score"], abs=1e-5)
            for component in row["components"]:
                assert "opentargets_datatypes" in component and component["weight"] >= 0

    def test_the_denominator_and_the_absences_are_reported(self) -> None:
        output, _ = rank_tool_result()
        assert output["targets_total"] == 13_006
        assert output["without_genetic_evidence"] == ["APOE"]
        assert output["text_mined_only_targets"] == ["APOE"]

    def test_the_direct_only_note_is_used_when_the_rollup_is_off(self) -> None:
        output, _ = rank_tool_result(settings=Settings(ot_enable_indirect=False))
        assert output["enable_indirect"] is False
        assert DIRECT_ONLY_NOTE in output["notes"]

    def test_a_disease_name_instead_of_an_id_is_refused(self) -> None:
        handler = graphql_router({"BioagentsDiseaseTargets": ot_payload()})
        registry = ToolRegistry()
        registry.register(make_rank_targets_tool(ot_client(handler), settings=Settings()))
        outcome = registry.execute(
            "rank_targets", {"disease_id": "Alzheimer disease"}, ToolContext(run_id="run-1")
        )
        assert outcome.ok is False and outcome.error_kind == "invalid_arguments"

    def test_an_unknown_disease_id_is_not_found_not_an_empty_ranking(self) -> None:
        output, ledger = rank_tool_result(ot_payload(disease=False))
        assert output["status"] == "not_found"
        assert output["n_ranked"] == 0
        assert "lists no associated target" in output["message"]
        assert ledger.for_run("run-1") == []

    def test_a_failed_lookup_says_nothing_follows_from_it(self) -> None:
        output, ledger = rank_tool_result({"errors": [{"message": "Cannot query field 'score'"}]})
        assert output["status"] == "error"
        assert "not an absence of data" in output["message"]
        assert output["error_type"] == "ValueError"
        assert ledger.for_run("run-1") == []

    def test_a_long_ranking_is_trimmed_from_the_bottom_and_says_so(self) -> None:
        rows = [
            {
                "score": 0.9 - index / 100,
                "target": {"id": f"ENSG{index:011d}", "approvedSymbol": f"GENE{index}"},
                "datatypeScores": [{"id": name, "score": value} for name, value in APP_SCORES.items()],
            }
            for index in range(1, 13)
        ]
        output, _ = rank_tool_result(ot_payload(rows=rows, disease_name="D" * 400))
        assert output["status"] == "ok"
        assert output["n_ranked"] == 12
        assert output["rows_shown"] == len(output["rows"]) <= MAX_ROWS_IN_OUTPUT
        assert output["rows_truncated"] is True
        assert output["rows_shown"] < output["n_ranked"]
        # The caveats and the counts are never what gets trimmed.
        assert WEIGHTS_NOTE in output["notes"] and output["targets_total"] == 13_006


# ============================================================ the known_drug defect (contract 18.43 item 3)


class TestClinicalIsShownNotCalledAbsent:
    """Regression for `known_drug`: a weight key naming a datatype Open Targets never returns.

    The old key could never be matched, so every row with a real drug score had that score silently
    ignored and the statement could call it absent. `clinical` is the 26.09 datatype id; at weight 0 its
    score must still be shown (as unweighted) and must never be described as missing.
    """

    CLINICAL_ROW = {"genetic_association": 0.5, "clinical": 0.996}

    def clinical_row(self, weights: dict[str, float] | None = None) -> Any:
        result = rank_associations(
            [association(APP, "APP", 0.9, self.CLINICAL_ROW)],
            release=RELEASE,
            weights=weights if weights is not None else rank_weights(Settings()),
            disease_id=DISEASE,
            disease_name=DISEASE_NAME,
            enable_indirect=True,
        )
        return result.rows[0]

    def test_a_clinical_score_is_shown_in_unweighted_datatypes_with_its_value(self) -> None:
        row = self.clinical_row()
        assert row.unweighted_datatypes == {"clinical": 0.996}
        assert row.opentargets_datatype_scores["clinical"] == 0.996

    def test_a_returned_clinical_score_is_never_called_missing(self) -> None:
        row = self.clinical_row()
        assert "clinical" not in row.missing_components
        assert "lists no clinical" not in row.statement
        assert "no clinical evidence" not in row.statement.lower()
        clinical = next(c for c in row.components if c.name == "clinical")
        assert clinical.present is True and clinical.value == 0.996
        assert clinical.weight == 0.0 and clinical.weighted == 0.0

    def test_the_statement_quotes_the_clinical_score_and_passes_the_word_guard(self) -> None:
        """Accepted twin: a statement containing 'clinical' is legitimate output, not refused."""
        row = self.clinical_row()
        assert "clinical 0.996" in row.statement
        assert banned_words(row.statement) == []

    def test_a_zero_weight_clinical_score_does_not_move_the_composite(self) -> None:
        with_clinical = self.clinical_row().priority_score
        without = rank_associations(
            [association(APP, "APP", 0.9, {"genetic_association": 0.5})],
            release=RELEASE,
            weights=rank_weights(Settings()),
            disease_id=DISEASE,
            enable_indirect=True,
        ).rows[0].priority_score
        assert with_clinical == pytest.approx(without) == pytest.approx(0.6 * 0.5)

    def test_a_row_without_clinical_still_states_that_absence(self) -> None:
        """The other direction: an absence that is real is still named, not hidden by the weight of 0."""
        row = rank_associations(
            [association(APP, "APP", 0.9, {"genetic_association": 0.5})],
            release=RELEASE,
            weights=rank_weights(Settings()),
            disease_id=DISEASE,
            enable_indirect=True,
        ).rows[0]
        assert "clinical" in row.missing_components
        assert "clinical" not in row.unweighted_datatypes
        # clinical sorts last (weight 0), so the absence sentence ends "..., clinical evidence for this pair".
        assert "clinical evidence for this pair" in row.statement

    def test_a_positive_clinical_weight_covers_it_so_it_is_no_longer_unweighted(self) -> None:
        row = self.clinical_row({"genetic_association": 0.6, "clinical": 0.4})
        assert row.unweighted_datatypes == {}
        assert row.priority_score == pytest.approx(0.6 * 0.5 + 0.4 * 0.996)

    def test_the_model_sees_the_clinical_score_in_the_tool_output(self) -> None:
        rows = [
            {
                "score": 0.9,
                "target": {"id": APP, "approvedSymbol": "APP"},
                "datatypeScores": [{"id": name, "score": value} for name, value in self.CLINICAL_ROW.items()],
            }
        ]
        output, _ = rank_tool_result(ot_payload(rows=rows))
        (row,) = output["rows"]
        assert row["unweighted_datatypes"] == {"clinical": 0.996}
        assert "clinical" not in row["missing_components"]
        assert "lists no clinical" not in row["statement"]
