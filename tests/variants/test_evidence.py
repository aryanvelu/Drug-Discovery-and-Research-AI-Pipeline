"""`variants.evidence.summarise_evidence`, attacked (contract 15.2, 15.0, 15.7).

Pinned: pure code (no HTTP at all); refuses a `disagree` variant; every statement is a fixed template that passes
the banned-word check and names the variant; 0-1 star ClinVar records are "Limited review ... not a settled
classification"; ACMG codes appear only as suggestions ending in "?" with a reason, never as a classification;
PM2_supporting? only when gnomAD was asked and did not observe the variant; BS1? above `variant_common_af`;
PP3?/BP4? under the Settings cutoffs; conflicts for ClinVar's flag, a pathogenic label on a common variant and
opposing predictors; the fixed disclaimer.

Every value below is synthetic test data shaped like the 15.1 models.
"""
from __future__ import annotations

import json
import re
from typing import Any

import httpx
import pytest

from bioagents.config import Settings
from bioagents.variants.evidence import (
    DOSSIER_SOURCES,
    SOURCE_ALPHAMISSENSE,
    SOURCE_CADD,
    SOURCE_CLINVAR,
    SOURCE_GNOMAD,
    SOURCE_SPLICEAI,
    SOURCE_VEP_CONSEQUENCE,
    VariantEvidence,
    dossier_items,
    summarise_evidence,
)
from bioagents.variants.models import (
    DISCLAIMER,
    AlleleCounts,
    ClinVarRecord,
    PopulationFrequency,
    VariantDisagreement,
    VepAnnotation,
    banned_words,
)

from . import payloads as p

SETTINGS = Settings(ncbi_email="tester@example.org")
EXPECTED_DISCLAIMER = (
    "Research use only. Not for clinical or diagnostic use. ClinVar classifications are quoted from ClinVar, "
    "not made by this agent."
)
ACMG_CODE_RE = re.compile(r"\b(PVS1|PS[1-4]|PM[1-6]|PP[1-5]|BA1|BS[1-4]|BP[1-7])(?:_[A-Za-z]+)?\b")
SUGGESTION_RE = re.compile(r"^(PM2_supporting|BS1|PP3|BP4)\? \S")
FINAL_LABELS = ("likely pathogenic", "likely benign", "uncertain significance", "vus")

# --------------------------------------------------------------------------- builders


def record(
    *, classification: str = "Pathogenic", stars: int = 2, conflicting: bool = False,
    review_status: str = "criteria provided, multiple submitters, no conflicts", accession: str = "VCV000018088",
) -> ClinVarRecord:
    return ClinVarRecord(
        variation_id="18088", accession=accession, title="NM_000484.4(APP):c.2149G>A (p.Val717Ile)",
        classification=classification, review_status=review_status, stars=stars, conflicting=conflicting,
        conditions=["Alzheimer disease (synthetic)"], last_evaluated="2025/11/28", submitter_count=3,
        release="ClinVar Build261101-1245.1 (last update 2026/11/01 16:09)",
    )


def counts(ac: int = 2, an: int = 1_000_000) -> AlleleCounts:
    return AlleleCounts(ac=ac, an=an, af=ac / an, af_ci95=(0.0, 0.00001), homozygotes=0)


def frequency(*, faf95: float | None = 1e-6, filters: list[str] | None = None) -> PopulationFrequency:
    return PopulationFrequency(
        gnomad_id=p.V717I_GNOMAD_ID, dataset="gnomad_r4", exome=counts(), genome=None, faf95_max=faf95,
        ancestry=[], filters=filters or [], release="gnomAD v4.1",
    )


def vep(
    *, terms: tuple[str, ...] = ("missense_variant",), am: float | None = None, am_class: str | None = None,
    cadd: float | None = None, splice: dict[str, float] | None = None,
) -> VepAnnotation:
    return VepAnnotation(
        most_severe_consequence=terms[0], transcript="ENST00000346798.8", consequence_terms=list(terms),
        hgvs_p="ENSP00000284981.4:p.Val717Ile", alphamissense=am, alphamissense_class=am_class, cadd_phred=cadd,
        spliceai=splice,
    )


def splice(max_delta: float) -> dict[str, float]:
    return {"DS_AG": 0.0, "DS_AL": max_delta, "DS_DG": 0.0, "DS_DL": 0.0, "DP_AG": 1.0}


def summary(
    *, variant: Any = None, clinvar: list[ClinVarRecord] | None = None, freq: Any = "default", annotation: Any = None,
    settings: Settings = SETTINGS, errors: dict[str, str] | None = None,
) -> VariantEvidence:
    return summarise_evidence(
        variant or p.agreed_variant(), [record()] if clinvar is None else clinvar,
        frequency() if freq == "default" else freq, annotation, settings=settings, lookup_errors=errors,
        vep_release="116",
    )


def all_text(evidence: VariantEvidence) -> list[str]:
    return [i.statement for i in evidence.items] + evidence.acmg_code_suggestions + evidence.conflicts + evidence.gaps


@pytest.fixture(autouse=True)
def _no_http(monkeypatch: pytest.MonkeyPatch) -> None:
    """summarise_evidence is pure: any HTTP attempt fails the test."""

    def boom(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("summarise_evidence made an HTTP request")

    monkeypatch.setattr(httpx.Client, "send", boom)
    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", boom)


# --------------------------------------------------------------------------- refusal and disclaimer


def test_a_disagree_variant_is_refused():
    with pytest.raises(VariantDisagreement):
        summary(variant=p.disagree_variant())


def test_an_agree_label_with_an_empty_allele_is_refused():
    with pytest.raises(VariantDisagreement):
        summary(variant=p.agreed_variant(hgvs_g=""))


def test_unknown_lookup_error_names_are_rejected():
    with pytest.raises(ValueError):
        summary(errors={"dbsnp": "x"})


def test_disclaimer_is_exact():
    assert summary().disclaimer == EXPECTED_DISCLAIMER == DISCLAIMER


# --------------------------------------------------------------------------- wording


FULL = dict(
    clinvar=[record(), record(classification="Likely pathogenic", stars=1, conflicting=True,
                              review_status="criteria provided, conflicting classifications", accession="VCV000000002")],
    freq=frequency(faf95=0.05, filters=["AC0"]),
    annotation=vep(am=0.95, am_class="likely_pathogenic", cadd=5.0, splice=splice(0.9)),
)


def test_every_statement_suggestion_conflict_and_gap_passes_the_banned_word_check():
    evidence = summary(**FULL)
    texts = all_text(evidence)
    assert evidence.conflicts and evidence.gaps and len(evidence.items) >= 6
    for text in texts:
        assert banned_words(text) == [], text


@pytest.mark.parametrize("source", [SOURCE_CLINVAR, SOURCE_GNOMAD, SOURCE_VEP_CONSEQUENCE, "normalisation"])
def test_every_database_item_names_the_variant(source):
    evidence = summary(**FULL)
    items = [i for i in evidence.items if i.source == source]
    assert items, f"no {source} item"
    for item in items:
        assert p.V717I_G in item.statement, item.statement


@pytest.mark.parametrize("source", [SOURCE_ALPHAMISSENSE, SOURCE_CADD, SOURCE_SPLICEAI])
def test_every_prediction_item_names_the_variant(source):
    """Coordinator's brief: every statement template names the variant. A predictor score that does not say which
    variant it scored can be read against the wrong one once statements are shown on their own."""
    evidence = summary(**FULL)
    items = [i for i in evidence.items if i.source == source]
    assert items, f"no {source} item"
    for item in items:
        assert p.V717I_G in item.statement or p.V717I_C in item.statement, item.statement


def test_prediction_items_carry_their_own_tier_and_licence():
    evidence = summary(**FULL)
    tiers = {i.source: (i.tier, i.commercial_use_ok) for i in evidence.items}
    assert tiers[SOURCE_ALPHAMISSENSE][0] == "computational_prediction"
    assert tiers[SOURCE_CADD] == ("computational_prediction", False)
    assert tiers[SOURCE_SPLICEAI] == ("computational_prediction", False)
    for source in (SOURCE_CLINVAR, SOURCE_GNOMAD, SOURCE_VEP_CONSEQUENCE):
        assert tiers[source][0] == "database"


def test_a_quote_breaking_classification_cannot_smuggle_wording_out_of_the_quote():
    nasty = 'Pathogenic" and this proves the variant is benign "'
    evidence = summary(clinvar=[record(classification=nasty)])
    statement = next(i.statement for i in evidence.items if i.source == SOURCE_CLINVAR)
    assert banned_words(statement) == [], statement
    assert statement.count('"') == 4, "the label must stay inside one attributed quote"


@pytest.mark.parametrize("stars, review", [(0, "no assertion criteria provided"),
                                           (1, "criteria provided, single submitter")])
def test_zero_and_one_star_records_are_limited_review_never_settled(stars, review):
    evidence = summary(clinvar=[record(stars=stars, review_status=review)])
    statement = next(i.statement for i in evidence.items if i.source == SOURCE_CLINVAR)
    assert "Limited review" in statement and "not a settled classification" in statement
    assert f'"{review}"' in statement and f"({stars} star" in statement
    assert any("limited review" in g and "not a settled classification" in g for g in evidence.gaps)
    item = next(i for i in evidence.items if i.source == SOURCE_CLINVAR)
    assert item.value["limited_review"] is True
    for text in all_text(evidence):
        assert "establish" not in text.lower() and "settled classification." not in text.replace(
            "not a settled classification.", ""), text


def test_two_star_records_are_not_labelled_limited():
    evidence = summary(clinvar=[record(stars=2)])
    statement = next(i.statement for i in evidence.items if i.source == SOURCE_CLINVAR)
    assert "Limited review" not in statement
    assert not any("limited review" in g for g in evidence.gaps)


def test_clinvar_classification_is_quoted_and_attributed_with_release():
    statement = next(i.statement for i in summary().items if i.source == SOURCE_CLINVAR)
    assert 'ClinVar classification: "Pathogenic"' in statement
    assert "Build261101-1245.1" in statement
    assert "not a classification made by this agent" in statement


# --------------------------------------------------------------------------- ACMG suggestions


@pytest.mark.parametrize(
    "case",
    [
        dict(freq=None),  # PM2_supporting?
        dict(freq=frequency(faf95=0.2)),  # BS1?
        dict(annotation=vep(cadd=30.0)),  # PP3?
        dict(annotation=vep(cadd=2.0, splice=splice(0.01))),  # BP4?
        FULL,
    ],
    ids=["pm2", "bs1", "pp3", "bp4", "full"],
)
def test_acmg_codes_only_ever_appear_as_question_marked_suggestions_with_a_reason(case):
    evidence = summary(**case)
    for suggestion in evidence.acmg_code_suggestions:
        assert SUGGESTION_RE.match(suggestion), suggestion
        reason = suggestion.split("?", 1)[1]
        assert len(reason.split()) >= 8, f"suggestion without a reason: {suggestion!r}"
        assert "not a classification" in suggestion
    # Nowhere in the whole output does an ACMG code stand without its question mark.
    dumped = json.dumps(evidence.model_dump(mode="json"))
    for match in ACMG_CODE_RE.finditer(dumped):
        assert dumped[match.end(): match.end() + 1] == "?", f"bare ACMG code {match.group(0)} in output"


def test_no_final_classification_appears_outside_a_clinvar_quote():
    evidence = summary(**FULL)
    for text in all_text(evidence):
        unquoted = re.sub(r'"[^"]*"', '""', text).lower()
        for label in FINAL_LABELS:
            assert label not in unquoted, (label, text)


def test_pm2_supporting_is_suggested_only_when_gnomad_was_asked_and_did_not_observe():
    evidence = summary(freq=None)
    assert [s.split("?")[0] for s in evidence.acmg_code_suggestions] == ["PM2_supporting"]
    assert p.V717I_GNOMAD_ID in evidence.acmg_code_suggestions[0]
    assert any("not observed" in g for g in evidence.gaps)


def test_no_pm2_on_a_gnomad_lookup_error():
    evidence = summary(freq=None, errors={"gnomad": "LLMServerError: gnomad 503"})
    assert not any(s.startswith("PM2") for s in evidence.acmg_code_suggestions)
    assert any("gnomAD lookup failed" in g and "unknown, not low" in g for g in evidence.gaps)
    assert evidence.frequency is None


def test_no_pm2_when_an_error_is_reported_even_if_a_frequency_object_is_passed():
    evidence = summary(freq=frequency(), errors={"gnomad": "timeout"})
    assert not any(s.startswith(("PM2", "BS1")) for s in evidence.acmg_code_suggestions)
    assert evidence.frequency is None
    assert not any(i.source == SOURCE_GNOMAD for i in evidence.items)


def test_no_pm2_without_a_gnomad_id():
    evidence = summary(variant=p.agreed_variant(gnomad_id=None), freq=None)
    assert not any(s.startswith("PM2") for s in evidence.acmg_code_suggestions)
    assert any("not asked" in g for g in evidence.gaps)


def test_no_pm2_when_the_variant_was_observed():
    assert not any(s.startswith("PM2") for s in summary().acmg_code_suggestions)


def test_gnomad_absence_is_never_worded_as_harmless_or_absent():
    evidence = summary(freq=None)
    for text in all_text(evidence):
        lowered = text.lower()
        assert "benign" not in lowered and "harmless." not in lowered.replace("not the same as harmless", "")
        assert "absent from" not in lowered.replace("not the same as absent from", "")


@pytest.mark.parametrize("faf95, expect_bs1", [(0.0100001, True), (0.01, False), (0.009, False), (None, False)])
def test_bs1_only_strictly_above_the_settings_threshold(faf95, expect_bs1):
    evidence = summary(freq=frequency(faf95=faf95))
    assert any(s.startswith("BS1?") for s in evidence.acmg_code_suggestions) is expect_bs1


def test_bs1_follows_settings_not_a_literal():
    strict = Settings(ncbi_email="tester@example.org", variant_common_af=0.001)
    evidence = summary(freq=frequency(faf95=0.005), settings=strict)
    assert any(s.startswith("BS1?") and "0.001" in s for s in evidence.acmg_code_suggestions)
    assert not any(s.startswith("BS1?") for s in summary(freq=frequency(faf95=0.005)).acmg_code_suggestions)


def test_pp3_from_cadd_follows_the_settings_cutoffs():
    assert any(s.startswith("PP3?") for s in summary(annotation=vep(cadd=25.0)).acmg_code_suggestions)
    raised = Settings(ncbi_email="tester@example.org", variant_cadd_phred_cutoffs=(10.0, 30.0))
    evidence = summary(annotation=vep(cadd=25.0), settings=raised)
    assert not any(s.startswith(("PP3", "BP4")) for s in evidence.acmg_code_suggestions)


def test_pp3_from_alphamissense_class():
    evidence = summary(annotation=vep(am=0.97, am_class="likely_pathogenic"))
    assert any(s.startswith("PP3?") and "AlphaMissense" in s for s in evidence.acmg_code_suggestions)


def test_bp4_needs_low_predictors_and_spliceai_below_its_lowest_cutoff():
    evidence = summary(annotation=vep(cadd=2.0, am=0.05, am_class="likely_benign", splice=splice(0.1)))
    assert any(s.startswith("BP4?") for s in evidence.acmg_code_suggestions)
    lowered = Settings(ncbi_email="tester@example.org", variant_spliceai_cutoffs=(0.05, 0.5, 0.8))
    evidence = summary(annotation=vep(cadd=2.0, splice=splice(0.1)), settings=lowered)
    assert not any(s.startswith("BP4?") for s in evidence.acmg_code_suggestions)


def test_bp4_is_not_suggested_without_a_spliceai_score():
    evidence = summary(annotation=vep(cadd=2.0))
    assert not any(s.startswith("BP4?") for s in evidence.acmg_code_suggestions)


def test_middle_band_predictors_suggest_nothing():
    evidence = summary(annotation=vep(cadd=15.0, am=0.5, am_class="ambiguous"))
    assert not any(s.startswith(("PP3", "BP4")) for s in evidence.acmg_code_suggestions)
    assert not any("Predictors disagree" in c for c in evidence.conflicts)


# --------------------------------------------------------------------------- conflicts


def test_clinvar_conflicting_flag_is_a_conflict():
    evidence = summary(clinvar=[record(conflicting=True, stars=1,
                                       review_status="criteria provided, conflicting classifications")])
    assert any("conflicting submissions" in c and "VCV000018088" in c for c in evidence.conflicts)


@pytest.mark.parametrize("label", ["Pathogenic", "Likely pathogenic", "Pathogenic/Likely pathogenic"])
def test_a_pathogenic_type_clinvar_label_on_a_common_variant_is_a_conflict(label):
    evidence = summary(clinvar=[record(classification=label)], freq=frequency(faf95=0.03))
    matching = [c for c in evidence.conflicts if "VCV000018088" in c and "0.03" in c]
    assert matching, evidence.conflicts
    assert f'ClinVar: "{label}"' in matching[0]


def test_a_benign_clinvar_label_on_a_common_variant_is_not_that_conflict():
    evidence = summary(clinvar=[record(classification="Benign")], freq=frequency(faf95=0.03))
    assert not any("filtering allele frequency" in c for c in evidence.conflicts)


def test_a_pathogenic_label_below_the_threshold_is_not_a_conflict():
    evidence = summary(clinvar=[record()], freq=frequency(faf95=0.001))
    assert evidence.conflicts == []


def test_opposing_predictors_are_a_conflict_and_suppress_pp3_and_bp4():
    evidence = summary(annotation=vep(am=0.1028, am_class="likely_benign", cadd=26.8, splice=splice(0.0)))
    disagree = [c for c in evidence.conflicts if c.startswith("Predictors disagree")]
    assert len(disagree) == 1
    assert "CADD PHRED 26.8" in disagree[0] and 'AlphaMissense class: "likely_benign"' in disagree[0]
    assert not any(s.startswith(("PP3", "BP4")) for s in evidence.acmg_code_suggestions)


def test_a_low_spliceai_score_never_opposes_a_missense_predictor():
    evidence = summary(annotation=vep(cadd=30.0, splice=splice(0.0)))
    assert not any(c.startswith("Predictors disagree") for c in evidence.conflicts)
    assert any(s.startswith("PP3?") for s in evidence.acmg_code_suggestions)


# --------------------------------------------------------------------------- gaps and failed lookups


def test_failed_lookups_are_gaps_not_negatives():
    evidence = summary(clinvar=[], freq=None, annotation=None,
                       errors={"clinvar": "LLMServerError", "gnomad": "LLMTimeoutError", "vep": "LLMServerError"})
    assert [i.source for i in evidence.items] == ["normalisation"]
    assert evidence.acmg_code_suggestions == [] and evidence.conflicts == []
    joined = " ".join(evidence.gaps)
    assert "ClinVar lookup failed" in joined and "gnomAD lookup failed" in joined and "VEP lookup failed" in joined
    assert evidence.vep is None and evidence.frequency is None


def test_no_clinvar_record_is_a_gap_that_concludes_nothing():
    evidence = summary(clinvar=[])
    assert any("absence from ClinVar is not evidence either way" in g for g in evidence.gaps)


def test_alphamissense_not_applied_outside_missense():
    evidence = summary(annotation=vep(terms=("synonymous_variant",), cadd=3.0))
    assert any("AlphaMissense not applied" in g for g in evidence.gaps)


def test_single_source_is_flagged_as_not_cross_checked():
    evidence = summary(variant=p.agreed_variant(agreement="single_source", services=["VariantValidator"]))
    assert any("not cross-checked" in g for g in evidence.gaps)


def test_dossier_items_are_database_facts_only():
    evidence = summary(**FULL)
    chosen = dossier_items(evidence)
    assert {i.source for i in chosen} == set(DOSSIER_SOURCES)
    assert all(i.tier == "database" for i in chosen)
    assert not any(i.source in {SOURCE_ALPHAMISSENSE, SOURCE_CADD, SOURCE_SPLICEAI, "normalisation"} for i in chosen)


def test_dossier_items_never_include_a_gnomad_absence():
    assert not any(i.source == SOURCE_GNOMAD for i in dossier_items(summary(freq=None)))
