"""Banned wording, attributed-quote exemption, refusal helper and licence joining (contract 15.0, 15.2)."""
from __future__ import annotations

import pytest

from bioagents.variants import (
    DISCLAIMER,
    VariantDisagreement,
    banned_words,
    checked_statement,
    combined_licence,
    require_agreement,
)

from . import payloads as p

BANNED = [
    # contract 12.7 regex
    "prove", "proves", "proved", "proven", "proving", "proof", "validated", "validation", "validates",
    "confirm", "confirms", "confirmed", "confirmation", "establish", "established", "establishes",
    # wave 5 additions (15.0)
    "pathogenic", "benign", "causal", "causes", "regulates", "damaging",
]


@pytest.mark.parametrize("word", BANNED)
@pytest.mark.parametrize("case", [str.lower, str.upper, str.title])
def test_banned_words_raise_in_generated_statements(word, case):
    with pytest.raises(ValueError):
        checked_statement(f"This variant {case(word)} the effect.")


@pytest.mark.parametrize(
    "statement",
    [
        'ClinVar: "Pathogenic". Quoted from ClinVar Build1.',
        'ClinVar review status: "criteria provided, multiple submitters, no conflicts" (2 stars).',
        'ClinVar: "Benign".',
        'AlphaMissense: "likely_benign" (score 0.1028). A computational prediction.',
        'ClinVar: "Conflicting classifications of pathogenicity"',
    ],
)
def test_attributed_verbatim_database_labels_are_exempt(statement):
    assert checked_statement(statement) == statement


@pytest.mark.parametrize(
    "statement",
    [
        'ClinVarX: "Pathogenic"',  # not the source name
        'NotClinVar: "Pathogenic"',
        'clinvar: "Pathogenic"',  # attribution is case-sensitive: fail closed
        "ClinVar: Pathogenic",  # unquoted
        'ClinVar: "Pathogenic',  # unterminated quote
        "ClinVar: “Pathogenic”",  # typographic quotes are not the attributed form
        'Our reading: "Pathogenic"',  # not a database
        'PubMed: "pathogenic"',
        'The variant is pathogenic (ClinVar: "Pathogenic").',  # bare word outside the quote
        'ClinVar: "Pathogenic" so the variant is benign.',
        'ClinVar: "Pathogenic"\n"benign"',
    ],
)
def test_near_miss_attributions_still_raise(statement):
    with pytest.raises(ValueError):
        checked_statement(statement)


@pytest.mark.parametrize(
    "statement",
    [
        'ClinVar says this is pathogenic: "Pathogenic"',
        'gnomAD proves it is benign: "rare"',
        'VEP confirms damaging effect: "missense_variant"',
    ],
)
def test_banned_words_between_the_source_name_and_the_quote_are_not_exempt(statement):
    """Only the quoted label is exempt; our own words before the colon are still ours."""
    assert banned_words(statement), f"banned wording hidden by the attribution exemption: {statement!r}"


def test_banned_words_reports_each_word_once():
    assert banned_words("Pathogenic and pathogenic; benign") == ["benign", "pathogenic"]


def test_require_agreement_names_both_readings():
    with pytest.raises(VariantDisagreement) as info:
        require_agreement(p.disagree_variant())
    assert p.V717I_G in info.value.message and p.ALT_G in info.value.message
    assert info.value.status == "disagree"


def test_require_agreement_refuses_an_empty_allele_even_if_labelled_agree():
    with pytest.raises(VariantDisagreement):
        require_agreement(p.agreed_variant(hgvs_g=""))


@pytest.mark.parametrize("agreement", ["agree", "single_source"])
def test_require_agreement_allows_usable_variants(agreement):
    require_agreement(p.agreed_variant(agreement=agreement))


def test_disclaimer_is_the_contract_text():
    assert DISCLAIMER == (
        "Research use only. Not for clinical or diagnostic use. ClinVar classifications are quoted from ClinVar, "
        "not made by this agent."
    )


def test_combined_licence_allows_commercial_use_only_if_every_source_does():
    assert combined_licence("clinvar", "gnomad").commercial_use_ok is True
    joined = combined_licence("gnomad", "spliceai")
    assert joined.commercial_use_ok is False
    assert "gnomad:" in joined.licence and "spliceai: CC BY-NC 4.0" in joined.licence
    with pytest.raises(KeyError):
        combined_licence("not-a-source")
