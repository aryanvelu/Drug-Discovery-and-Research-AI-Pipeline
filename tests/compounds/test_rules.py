"""Lipinski, Veber and CNS MPO: heuristics that may never become claims (contract 16.0, 16.2, 16.9).

The attacks here:

* every sentence the module can produce must fail the overclaim guard if it says a compound is brain
  penetrant, orally bioavailable, drug-like, potent, selective, active, safe, or that it binds anything;
* `RuleResult` and `CNSProfile` must refuse to exist with a note that drops the required caveat, so the
  warning is structural and not a habit a later edit can lose;
* Lipinski must report N of **4**, not 5, and Veber 3 of 3, reported separately;
* CNS MPO without a pKa must score out of 5.0, name the missing component and never invent a pKa; a
  supplied pKa must be range-checked;
* the published TPSA hump edges (20, 40, 90, 120) and the monotonic curves must be exact at the breaks.
"""
from __future__ import annotations

import math

import pytest
from pydantic import ValidationError

from bioagents.compounds.properties import Descriptors, descriptors
from bioagents.compounds.rules import (
    CLOGD_PROXY_FLAG,
    CNS_MPO_NOTE,
    LIPINSKI_LIMITS,
    LIPINSKI_NOTE,
    MISSING_PKA_FLAG,
    MPO_CLOGD,
    MPO_CLOGP,
    MPO_COMPONENTS_TOTAL,
    MPO_HBD,
    MPO_MW,
    MPO_PKA,
    MPO_TPSA_HUMP,
    PKA_RANGE,
    REQUIRED_CNS_PHRASES,
    REQUIRED_RULE_PHRASES,
    VEBER_LIMITS,
    VEBER_NOTE,
    CNSProfile,
    RuleResult,
    _descending,
    _hump,
    assert_no_overclaim,
    cns_mpo,
    describe_cns,
    describe_rule,
    lipinski,
    max_mpo_score,
    veber,
)
from tests.compounds.helpers import ASPIRIN_INCHIKEY, ASPIRIN_SMILES

ASPIRIN = descriptors(ASPIRIN_SMILES)
# A deliberately heavy, greasy, polar molecule: it fails every threshold it can.
HEAVY = Descriptors(
    inchikey="AAAAAAAAAAAAAA-BBBBBBBBBB-C",
    mw=900.0, logp=8.5, tpsa=250.0, hbd=9, hba=20, rotb=18,
    arom_rings=4, heavy_atoms=60, fsp3=0.4, formal_charge=0, qed=0.1,
)


# ----------------------------------------------------------------------------- the overclaim guard


@pytest.mark.parametrize(
    "sentence",
    [
        "this compound is brain penetrant",
        "the molecule penetrates the blood-brain barrier",
        "it is CNS permeant",
        "the compound is orally bioavailable",
        "good oral bioavailability",
        "this is drug-like",
        "the molecule is druglike",
        "it has drug-likeness",
        "a potent inhibitor",
        "high potency against the target",
        "a selective ligand",
        "good selectivity",
        "it binds the receptor",
        "the compound is active",
        "these compounds are active",
        "it is a hit",
        "it is potent",
        "the molecule is non-toxic",
        "the molecule is nontoxic",
        "the compound is safe",
        "it is harmless",
        "this proves oral absorption",
        "the finding was validated",
        "the data confirm exposure",
        "this establishes the mechanism",
        "the result demonstrates efficacy",
        "good efficacy",
    ],
)
def test_the_guard_rejects_every_claim_a_property_rule_may_not_make(sentence):
    with pytest.raises(AssertionError, match="wording rule broken"):
        assert_no_overclaim(sentence)


@pytest.mark.parametrize(
    "sentence",
    [
        "Satisfies 3 of 4 criteria of the Lipinski rule of five at the rule's own thresholds.",
        "CNS MPO is a prioritisation aid, not a prediction of brain penetration.",
        "This is a count of criteria, not a conclusion about the compound.",
        "molecular weight 180.16 <= 500: met",
        "topological polar surface area 63.60 <= 140: met",
        "a heuristic with known approved-drug exceptions",
    ],
)
def test_the_guard_allows_the_wording_the_contract_requires(sentence):
    assert assert_no_overclaim(sentence) == sentence


def test_the_required_caveat_itself_passes_the_guard():
    for note in (LIPINSKI_NOTE, VEBER_NOTE, CNS_MPO_NOTE, CLOGD_PROXY_FLAG, MISSING_PKA_FLAG):
        assert assert_no_overclaim(note) == note


# ----------------------------------------------------------------------------- structural caveats


@pytest.mark.parametrize(
    "note",
    [
        "",
        "a count of criteria",
        "a heuristic",                                   # missing the approved-drug exceptions
        "with known approved-drug exceptions",           # missing "heuristic"
        "a rule of thumb with known exceptions",
        "Lipinski's rule of five (1997).",
    ],
)
def test_a_rule_result_cannot_exist_without_the_heuristic_caveat(note):
    with pytest.raises(ValidationError) as caught:
        RuleResult(rule="Lipinski", criteria=[], passes=4, total=4, failures=[], note=note)
    assert "note must state" in str(caught.value)


def test_a_rule_result_note_that_overclaims_is_refused_even_with_both_phrases():
    with pytest.raises(ValidationError):
        RuleResult(
            rule="Lipinski",
            passes=4,
            total=4,
            note=LIPINSKI_NOTE + " The compound is therefore orally bioavailable.",
        )


def test_a_rule_result_cannot_smuggle_a_claim_through_its_criteria_or_failures():
    for field in ("criteria", "failures"):
        with pytest.raises(ValidationError):
            RuleResult(rule="Lipinski", note=LIPINSKI_NOTE, **{field: ["the compound is drug-like"]})


@pytest.mark.parametrize(
    "note",
    [
        "",
        "MPO is a prioritisation aid",                       # missing the second phrase
        "not a prediction of brain penetration",             # missing "prioritisation aid"
        "a useful score for ranking compounds",
        CNS_MPO_NOTE.replace("prioritisation aid", "ranking tool"),
    ],
)
def test_a_cns_profile_cannot_exist_without_the_prioritisation_caveat(note):
    with pytest.raises(ValidationError) as caught:
        CNSProfile(inchikey=ASPIRIN_INCHIKEY, mpo_score=4.0, components={}, flags=[], note=note)
    assert "note must state" in str(caught.value)


def test_a_cns_profile_cannot_smuggle_a_claim_through_its_flags():
    with pytest.raises(ValidationError):
        CNSProfile(
            inchikey=ASPIRIN_INCHIKEY, mpo_score=5.0, flags=["the compound is brain penetrant"],
            note=CNS_MPO_NOTE,
        )


def test_the_required_phrases_are_the_ones_the_contract_names():
    assert REQUIRED_RULE_PHRASES == ("heuristic", "approved-drug exception")
    assert REQUIRED_CNS_PHRASES == ("prioritisation aid", "not a prediction of brain penetration")


# ----------------------------------------------------------------------------- Lipinski and Veber


def test_lipinski_reports_four_criteria_and_never_five():
    result = lipinski(ASPIRIN)
    sentence = describe_rule(result)

    assert result.total == 4
    assert result.passes == 4
    assert result.failures == []
    assert len(result.criteria) == 4
    assert "Satisfies 4 of 4 criteria" in sentence
    assert "of 5 criteria" not in sentence
    assert set(LIPINSKI_LIMITS) == {"mw", "logp", "hbd", "hba"}


def test_lipinskis_thresholds_are_the_published_numbers():
    assert LIPINSKI_LIMITS == {"mw": 500.0, "logp": 5.0, "hbd": 5.0, "hba": 10.0}
    assert all(str(int(limit)) in " ".join(lipinski(ASPIRIN).criteria) for limit in LIPINSKI_LIMITS.values())


def test_a_molecule_that_fails_everything_reports_four_failures_not_a_verdict():
    result = lipinski(HEAVY)

    assert (result.passes, result.total) == (0, 4)
    assert len(result.failures) == 4
    assert all("above the rule's threshold" in failure for failure in result.failures)
    assert "Satisfies 0 of 4 criteria" in describe_rule(result)


def test_veber_reports_three_of_three_and_stays_separate_from_lipinski():
    result = veber(ASPIRIN)

    assert result.total == 3
    assert result.passes == 3
    assert len(result.criteria) == 3
    assert set(VEBER_LIMITS) == {"rotb", "tpsa", "hbd_plus_hba"}
    assert VEBER_LIMITS == {"rotb": 10.0, "tpsa": 140.0, "hbd_plus_hba": 12.0}
    assert result.rule != lipinski(ASPIRIN).rule
    assert "3 of 3" in describe_rule(result)


def test_veber_counts_donors_plus_acceptors_rather_than_either_alone():
    borderline = Descriptors(
        inchikey=ASPIRIN_INCHIKEY, mw=400.0, logp=2.0, tpsa=100.0, hbd=5, hba=8, rotb=5,
        arom_rings=2, heavy_atoms=30, fsp3=0.5, formal_charge=0, qed=0.6,
    )
    result = veber(borderline)

    assert result.passes == 2
    assert any("donors + acceptors 13" in failure for failure in result.failures)


def test_a_criterion_is_met_exactly_at_the_threshold():
    at_the_limit = Descriptors(
        inchikey=ASPIRIN_INCHIKEY, mw=500.0, logp=5.0, tpsa=140.0, hbd=5, hba=10, rotb=10,
        arom_rings=2, heavy_atoms=35, fsp3=0.5, formal_charge=0, qed=0.5,
    )
    assert lipinski(at_the_limit).passes == 4
    assert veber(at_the_limit).passes == 2  # hbd + hba is 15, above Veber's 12


def test_the_caveat_travels_on_every_rule_result():
    for result in (lipinski(ASPIRIN), veber(ASPIRIN), lipinski(HEAVY), veber(HEAVY)):
        lowered = result.note.lower()
        assert "heuristic" in lowered
        assert "approved-drug exception" in lowered


# ----------------------------------------------------------------------------- CNS MPO


def test_without_a_pka_the_score_is_out_of_five_and_the_gap_is_named():
    profile = cns_mpo(ASPIRIN)

    assert len(profile.components) == 5
    assert max_mpo_score(profile) == 5.0
    assert MPO_COMPONENTS_TOTAL == 6
    assert "pka_most_basic" not in profile.components
    assert sorted(profile.components) == ["clogd", "clogp", "hbd", "mw", "tpsa"]
    assert MISSING_PKA_FLAG in profile.flags
    assert "out of 5.0 rather than 6.0" in MISSING_PKA_FLAG
    assert "no pKa has been guessed or estimated" in MISSING_PKA_FLAG
    assert 0.0 <= profile.mpo_score <= 5.0


def test_the_denominator_is_stated_in_the_sentence_a_caller_may_repeat():
    sentence = describe_cns(cns_mpo(ASPIRIN))

    assert "out of a possible 5.0" in sentence
    assert "5 of 6 components" in sentence
    assert "not a statement about brain exposure" in sentence


def test_a_supplied_pka_adds_the_sixth_component_and_moves_the_denominator():
    profile = cns_mpo(ASPIRIN, pka_basic=9.0)

    assert len(profile.components) == 6
    assert max_mpo_score(profile) == 6.0
    assert profile.components["pka_most_basic"] == 0.5  # halfway between the 8 and 10 breakpoints
    assert MISSING_PKA_FLAG not in profile.flags
    assert "out of a possible 6.0" in describe_cns(profile)


@pytest.mark.parametrize("pka", [-5.1, 20.1, 100.0, -1000.0, float("nan"), float("inf"), float("-inf")])
def test_an_implausible_pka_is_refused_rather_than_scored(pka):
    with pytest.raises(ValueError):
        cns_mpo(ASPIRIN, pka_basic=pka)


@pytest.mark.parametrize("pka", [PKA_RANGE[0], PKA_RANGE[1], 0.0, 7.4])
def test_a_pka_inside_the_aqueous_range_is_accepted(pka):
    profile = cns_mpo(ASPIRIN, pka_basic=pka)
    assert 0.0 <= profile.components["pka_most_basic"] <= 1.0


def test_the_clogd_component_can_only_lower_the_score_never_raise_it():
    """logD(7.4) is never above logP, so the Crippen proxy's stricter curve must never beat the ClogP one."""
    for smiles in (ASPIRIN_SMILES, "CCCCCCCCCCCCCCCC", "OCC(O)CO", "c1ccccc1", "CN1CCC[C@H]1c1cccnc1"):
        components = cns_mpo(descriptors(smiles)).components
        assert components["clogd"] <= components["clogp"]


def test_the_clogd_proxy_is_flagged_on_every_profile():
    for pka in (None, 9.0):
        profile = cns_mpo(ASPIRIN, pka_basic=pka)
        assert CLOGD_PROXY_FLAG in profile.flags
        assert "RDKit computes no logD" in CLOGD_PROXY_FLAG


def test_a_profile_carries_the_inchikey_it_was_computed_for():
    assert cns_mpo(ASPIRIN).inchikey == ASPIRIN_INCHIKEY == ASPIRIN.inchikey


def test_the_score_is_the_sum_of_the_components_and_nothing_else():
    profile = cns_mpo(ASPIRIN, pka_basic=9.0)
    assert profile.mpo_score == pytest.approx(sum(profile.components.values()), abs=0.011)


# ----------------------------------------------------------------------------- the desirability curves


@pytest.mark.parametrize(
    "tpsa, expected",
    [
        (0.0, 0.0),
        (20.0, 0.0),        # the lower zero edge
        (30.0, 0.5),
        (39.0, 0.95),
        (40.0, 1.0),        # the lower one edge
        (63.6, 1.0),        # aspirin
        (90.0, 1.0),        # the upper one edge
        (105.0, 0.5),
        (119.0, 1 / 30),
        (120.0, 0.0),       # the upper zero edge
        (250.0, 0.0),
    ],
)
def test_the_tpsa_hump_is_exact_at_the_published_breaks(tpsa, expected):
    assert MPO_TPSA_HUMP == (20.0, 40.0, 90.0, 120.0)
    assert _hump(tpsa, MPO_TPSA_HUMP) == pytest.approx(expected)


@pytest.mark.parametrize(
    "breaks, value, expected",
    [
        (MPO_CLOGP, 0.0, 1.0),
        (MPO_CLOGP, 3.0, 1.0),
        (MPO_CLOGP, 4.0, 0.5),
        (MPO_CLOGP, 5.0, 0.0),
        (MPO_CLOGP, 9.0, 0.0),
        (MPO_CLOGD, 2.0, 1.0),
        (MPO_CLOGD, 3.0, 0.5),
        (MPO_CLOGD, 4.0, 0.0),
        (MPO_MW, 360.0, 1.0),
        (MPO_MW, 430.0, 0.5),
        (MPO_MW, 500.0, 0.0),
        (MPO_HBD, 0.0, 1.0),
        (MPO_HBD, 0.5, 1.0),
        (MPO_HBD, 2.0, 0.5),
        (MPO_HBD, 3.5, 0.0),
        (MPO_PKA, 8.0, 1.0),
        (MPO_PKA, 9.0, 0.5),
        (MPO_PKA, 10.0, 0.0),
    ],
)
def test_the_monotonic_curves_are_exact_at_their_breakpoints(breaks, value, expected):
    assert _descending(value, *breaks) == pytest.approx(expected)


def test_every_component_stays_inside_zero_and_one():
    for smiles in (ASPIRIN_SMILES, "CCCCCCCCCCCCCCCCCCCC", "OCC(O)CO", "NCCNCCNCCN"):
        for score in cns_mpo(descriptors(smiles), pka_basic=11.0).components.values():
            assert 0.0 <= score <= 1.0
            assert math.isfinite(score)
