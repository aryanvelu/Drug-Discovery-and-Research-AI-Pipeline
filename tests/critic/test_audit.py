"""Adversarial tests for `bioagents.critic.audit` (contract 19.2): every flag has a rejected case and an
accepted twin (18.32), and independence is flagged on exact shared identifiers only."""
from __future__ import annotations

import pytest
from pydantic import ValidationError

from bioagents.critic.audit import check_independence, tier_and_wording_audit

LIT = "literature"
DB = "database"
PRED = "computational_prediction"


def kinds(text: str, tier: str = LIT, cited: list[str] | None = None) -> set[str]:
    result = tier_and_wording_audit([{"text": text, "evidence_tier": tier, "cited_tiers": cited or []}])
    return {flag.kind for flag in result.flags}


# ------------------------------------------------------------------------- overclaim


@pytest.mark.parametrize("text", [
    "This proves that TREM2 loss impairs microglial phagocytosis.",
    "The data definitively show APOE4 is harmful.",
    "These results establish MAPT as the target.",
    "It is beyond doubt that SNCA aggregates.",
    "LRRK2 inhibition is a breakthrough.",
    "The study clearly demonstrates an effect.",
])
def test_overclaim_rejected(text):
    assert "overclaim" in kinds(text)


@pytest.mark.parametrize("text", [
    "These results suggest that TREM2 loss impairs microglial phagocytosis.",
    "The data are consistent with APOE4 being harmful.",
    "MAPT may be a candidate target.",
])
def test_overclaim_accepted_twin(text):
    assert "overclaim" not in kinds(text)


# ------------------------------------------------------------------------- causal language


@pytest.mark.parametrize("text", [
    "APOE4 causes amyloid accumulation.",
    "TREM2 variants lead to microglial dysfunction.",
    "Tau spread is driven by neuronal activity.",
    "GBA1 loss results in lysosomal stress.",
    "LRRK2 kinase activity triggers neurodegeneration.",
])
def test_causal_language_rejected(text):
    assert "causal_language" in kinds(text)


@pytest.mark.parametrize("text", [
    "APOE4 is associated with amyloid accumulation.",
    "TREM2 variants correlate with microglial dysfunction.",
    "Tau spread was observed alongside neuronal activity.",
])
def test_causal_language_accepted_twin(text):
    assert "causal_language" not in kinds(text)


# ------------------------------------------------------------------------- prediction_unlabelled


def test_prediction_unlabelled_rejected():
    assert "prediction_unlabelled" in kinds("The variant increases binding affinity.", PRED)


@pytest.mark.parametrize("text", [
    "The variant is predicted to increase binding affinity.",
    "The computed docking score is -9.1 kcal/mol.",
    "In silico, the variant destabilises the fold.",
    "The modelled structure places R47 near the pocket.",
    "The estimated ddG is 1.2 kcal/mol.",
    "Simulations place the loop near the ligand.",
])
def test_prediction_unlabelled_accepted_twin(text):
    found = kinds(text, PRED)
    assert "prediction_unlabelled" not in found
    assert "prediction_as_fact" not in found


def test_the_same_unlabelled_sentence_is_fine_for_literature():
    assert "prediction_unlabelled" not in kinds("The variant increases binding affinity.", LIT, [LIT])


# ------------------------------------------------------------------------- prediction_as_fact


@pytest.mark.parametrize("tier", [LIT, DB])
def test_prediction_as_fact_rejected_when_a_fact_tier_cites_a_prediction(tier):
    assert "prediction_as_fact" in kinds("R47 lies 4 A from the ligand.", tier, [LIT, PRED])


@pytest.mark.parametrize("tier", [LIT, DB])
def test_prediction_as_fact_accepted_twin(tier):
    assert "prediction_as_fact" not in kinds("R47 lies 4 A from the ligand.", tier, [LIT, DB])


def test_a_prediction_with_certainty_wording_is_prediction_as_fact():
    found = kinds("The predicted structure proves the pocket is druggable.", PRED, [PRED])
    assert {"prediction_as_fact", "overclaim"} <= found
    assert "prediction_as_fact" not in kinds("The predicted structure suggests the pocket is druggable.", PRED, [PRED])


def test_counts_and_indices():
    result = tier_and_wording_audit([
        {"text": "APOE4 is associated with risk.", "evidence_tier": LIT, "cited_tiers": [LIT]},
        {"text": "This proves APOE4 causes disease.", "evidence_tier": LIT, "cited_tiers": [LIT]},
        {"text": "Binding is tight.", "evidence_tier": PRED, "cited_tiers": [PRED]},
    ])
    assert result.n_statements == 3
    assert result.n_flagged_statements == 2
    assert {f.statement_index for f in result.flags} == {1, 2}
    assert result.counts == {"overclaim": 1, "causal_language": 1, "prediction_unlabelled": 1}
    assert result.evidence_tier == PRED
    by_kind = {f.kind: f for f in result.flags}
    assert by_kind["overclaim"].matched == ["proves"]
    assert by_kind["causal_language"].matched == ["causes"]


def test_audit_rejects_bad_input():
    with pytest.raises(ValueError):
        tier_and_wording_audit("not a list")
    with pytest.raises(ValueError):
        tier_and_wording_audit([{"text": "x", "evidence_tier": LIT}] * 201)
    with pytest.raises(ValidationError):
        tier_and_wording_audit([{"text": "x", "evidence_tier": "opinion"}])
    with pytest.raises(ValidationError):
        tier_and_wording_audit([{"text": "", "evidence_tier": LIT}])
    with pytest.raises(ValidationError):
        tier_and_wording_audit([{"text": "x", "evidence_tier": LIT, "extra": 1}])
    assert tier_and_wording_audit([]).flags == []


# ------------------------------------------------------------------------- pinned behaviour (reported)
# These pin what the word rules do today on common neuroscience phrasing. They are NOT endorsements: each
# is a false positive the coordinator should know about. If the rule is narrowed, flip the assertion.


def test_pinned_validation_cohort_is_flagged_as_overclaim():
    """`validat\\w*` fires on the neutral design term 'validation cohort' (false positive, reported)."""
    assert "overclaim" in kinds("The association replicated in an independent validation cohort.")


def test_pinned_induced_pluripotent_stem_cells_is_flagged_as_causal():
    """`induc(e|es|ed|ing)` fires on 'induced pluripotent stem cell' (false positive, reported)."""
    assert "causal_language" in kinds("TREM2 expression was measured in induced pluripotent stem cell microglia.")


def test_pinned_results_in_table_is_flagged_as_causal():
    """`results? in` fires on 'the results in Table 2' (false positive, reported)."""
    assert "causal_language" in kinds("The results in Table 2 show an association with APOE4.")


def test_pinned_negated_certainty_is_still_flagged():
    """'could not confirm' is flagged overclaim: the rules do not read negation (reported)."""
    assert "overclaim" in kinds("We could not confirm the association.")


# ------------------------------------------------------------------------- check_independence


def item(label: str, **ids: list[str]) -> dict:
    return {"label": label, "dois": [], "pmids": [], "accessions": [], "cohorts": [], **ids}


def test_shared_doi_after_normalisation_pairs():
    result = check_independence([
        item("A", dois=["https://doi.org/10.1038/S41586-020-2308-7"]),
        item("B", dois=["doi:10.1038/s41586-020-2308-7"]),
    ])
    assert len(result.pairs) == 1
    assert [(s.kind, s.value) for s in result.pairs[0].shared] == [("doi", "10.1038/s41586-020-2308-7")]
    assert result.n_independent_groups == 1


def test_shared_pmid_and_case_spacing_normalised_cohort_pairs():
    result = check_independence([
        item("A", pmids=["PMID: 31579114"], cohorts=["UK  Biobank"]),
        item("B", pmids=["31579114"]),
        item("C", cohorts=["uk biobank"]),
    ])
    pairs = {(p.first, p.second): {s.kind for s in p.shared} for p in result.pairs}
    assert pairs == {(0, 1): {"pmid"}, (0, 2): {"cohort"}}
    assert result.n_independent_groups == 1


def test_shared_accession_pairs_case_insensitively():
    result = check_independence([item("A", accessions=["GSE5281"]), item("B", accessions=["gse5281"])])
    assert len(result.pairs) == 1


@pytest.mark.parametrize("a, b", [
    ({"accessions": ["GSE1234"]}, {"accessions": ["GSE12345"]}),
    ({"cohorts": ["ROSMAP"]}, {"cohorts": ["ROSMAP-2"]}),
    ({"cohorts": ["ADNI"]}, {"cohorts": ["ADNI-GO"]}),
    ({"dois": ["10.1000/abc"]}, {"dois": ["10.1000/abcd"]}),
    ({"pmids": ["123"]}, {"accessions": ["123"]}),  # same text, different kind of identifier
    ({"cohorts": ["Religious Orders Study"]}, {"cohorts": ["ROS"]}),  # never guessed from names
])
def test_near_misses_do_not_pair(a, b):
    result = check_independence([item("A", **a), item("B", **b)])
    assert result.pairs == []
    assert result.n_independent_groups == 2


@pytest.mark.parametrize("placeholder", ["", "   ", "n/a", "N/A", "NA", "none", "None", "null", "unknown",
                                         "Unavailable", "not available", "-", "0"])
def test_placeholders_never_pair(placeholder):
    result = check_independence([
        item("A", dois=[placeholder], pmids=[placeholder], accessions=[placeholder], cohorts=[placeholder]),
        item("B", dois=[placeholder], pmids=[placeholder], accessions=[placeholder], cohorts=[placeholder]),
    ])
    assert result.pairs == [], placeholder
    assert result.ignored_identifiers == []  # a placeholder is dropped silently, not reported as unusable


@pytest.mark.parametrize("placeholder", ["not applicable", "Not reported"])
def test_geo_style_placeholders_never_pair(placeholder):
    """GEO and paper metadata often say 'not applicable' / 'not reported' for a missing cohort. These are not
    in BLANK_IDS, so two items both saying it are paired as 'sharing a cohort'. Adversarial; reported."""
    result = check_independence([item("A", cohorts=[placeholder]), item("B", cohorts=[placeholder])])
    assert result.pairs == [], placeholder


def test_unusable_identifiers_are_listed_not_paired():
    result = check_independence([item("A", dois=["not-a-doi"], pmids=["abc"]),
                                 item("B", dois=["not-a-doi"], pmids=["abc"])])
    assert result.pairs == []
    assert len(result.ignored_identifiers) == 4


def test_groups_join_transitively():
    result = check_independence([
        item("A", accessions=["GSE1"]), item("B", accessions=["GSE1"], cohorts=["ROSMAP"]),
        item("C", cohorts=["ROSMAP"]), item("D", cohorts=["MSBB"]),
    ])
    assert len(result.pairs) == 2
    assert result.n_independent_groups == 2


def test_independence_rejects_bad_input():
    with pytest.raises(ValueError):
        check_independence("abc")
    with pytest.raises(ValueError):
        check_independence([item(str(i)) for i in range(101)])
    with pytest.raises(ValidationError):
        check_independence([{"label": "A", "authors": ["Smith"]}])
    with pytest.raises(ValidationError):
        check_independence([{"label": ""}])
