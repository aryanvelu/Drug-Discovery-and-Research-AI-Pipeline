"""Agent 6 wording guard, 18.46 round 2: review findings R1-R4 (correct output refused) and U1-U5
(forbidden mutation-effect claims accepted), each with its twin in the other direction.

`banned_wording` is the forgiving strength (message, priority reason); `banned_wording_in_claim` is the
strict strength every statement and claim goes through. The priority-reason field is checked as
`banned_wording(text) or _anaphoric_effect(text, source_switch_ok=True)`, mirrored by `priority_reason`.

Known gap, out of scope for this round: "R273H shifted by 1.5 Å the contact." is accepted, because the
`[^.;]{0,40}` run-up to the structure noun cannot cross the decimal point in "1.5". Every rule using that
run-up shares it; it is pre-existing and deliberately not pinned here.
"""

from __future__ import annotations

import time

import pytest

from bioagents.agents import structure_validator as sv
from bioagents.agents.structure_validator import banned_wording, banned_wording_in_claim


def priority_reason(text: str) -> str | None:
    """The exact check `predicted_instead_of_experimental_because` gets."""
    return banned_wording(text) or sv._anaphoric_effect(text, source_switch_ok=True)


# --------------------------------------------------------------------------------------------------
# R1 / R2: across a semicolon only a retraction cancels, not a contrast word
# --------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "text",
    [
        "The entry cannot confirm the contact; however, the AlphaFold DB model places the residues 4.1 Å "
        "apart (pLDDT 88).",
        "No tool here measures whether the mutation changes the fold; however, the wild-type distance is "
        "4.2 Å (pLDDT 91).",
    ],
)
def test_a_contrast_after_a_semicolon_does_not_retract_a_denial(text):
    assert banned_wording(text) is None


@pytest.mark.parametrize(
    "text",
    [
        "The entry cannot confirm the contact; in fact it does.",
        "The entry cannot confirm the contact, but it does.",
        "The entry cannot confirm the contact; it does.",
        "The entry cannot confirm the contact; indeed it does.",
    ],
)
def test_a_retraction_still_cancels_the_denial(text):
    assert banned_wording(text) == "confirm"


def test_a_contrast_in_the_same_clause_still_cancels_a_prohibition_frame():
    text = "No tool here measures whether the mutation changes the fold, however it does."
    assert banned_wording(text) == "mutation changes the fold"


# --------------------------------------------------------------------------------------------------
# R3: numbering shifts are not effects
# --------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "text",
    [
        "Legacy N370S is shifted by 39 in the structure numbering.",
        "The label of N370S shifted by 39 in the structure.",
        "The mutation shifted by 2 residues in the structure numbering.",
    ],
)
def test_a_numbering_shift_is_accepted_in_a_claim(text):
    assert banned_wording_in_claim(text) is None


@pytest.mark.parametrize(
    "text",
    [
        "R273H is shifted by 2 Å at the interface.",
        "R273H shifted the contact by 2 residues.",
    ],
)
def test_a_distance_shift_is_still_refused(text):
    assert banned_wording_in_claim(text) is not None


def test_an_effect_coordinated_after_a_numbering_shift_is_refused():
    """Closed by _OFFSET_THEN_EFFECT_RE (coordinator): the offset exemption cannot hide a following effect."""
    for text in ("N370S is shifted by 39 and disrupts the fold.",
                 "The mutation is shifted by 39, then destabilises the interface.",
                 "Arg273His changes by 2 and shortens the distance."):
        assert banned_wording_in_claim(text) is not None, text


def test_accepted_twin_a_numbering_shift_with_a_non_effect_clause_passes():
    for text in ("Legacy N370S is shifted by 39 in the structure numbering.",
                 "N370S is shifted by 39 and lies 4.2 Å from the interface.",
                 "N370S is shifted by 39, so it is N409S in the structure."):
        assert banned_wording_in_claim(text) is None, text


# --------------------------------------------------------------------------------------------------
# R4: switching structure source in the priority reason
# --------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "text",
    [
        "The deposited construct of 1OGS ends before N409S; this changes the structure we can measure to "
        "the AlphaFold DB model.",
        "The deposited construct of 1OGS ends before N409S; this shifts the measurement to the AlphaFold "
        "DB structure.",
    ],
)
def test_a_source_switch_is_accepted_in_the_priority_reason(text):
    assert priority_reason(text) is None


@pytest.mark.parametrize(
    "text",
    [
        "The deposited construct of 1OGS ends before N409S; this changes the structure we can measure to "
        "the AlphaFold DB model.",
        "The deposited construct of 1OGS ends before N409S; this shifts the measurement to the AlphaFold "
        "DB structure.",
    ],
)
def test_the_source_switch_exclusion_never_reaches_a_claim(text):
    assert banned_wording_in_claim(text) is not None


@pytest.mark.parametrize(
    "text",
    [
        "N409S lies outside the resolved region; this changes the structure to an unfolded state.",
        "N409S lies outside the resolved region; this changes the structure, so the AlphaFold DB model was "
        "read.",
        "N409S lies outside the resolved region. It shortens the distance.",
    ],
)
def test_a_real_effect_is_still_refused_in_the_priority_reason(text):
    assert priority_reason(text) is not None


# --------------------------------------------------------------------------------------------------
# U1: short-form mutation word, past tense
# --------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "text",
    [
        "The mutation disrupted the interface.",
        "The variant shortened the distance.",
    ],
)
def test_a_past_tense_mutation_effect_is_refused(text):
    assert banned_wording_in_claim(text) is not None


@pytest.mark.parametrize(
    "text",
    [
        "the mutant residue has reduced pLDDT near the interface",
        "The mutant residue sits in the fold",
        "The mutant was not modelled.",
    ],
)
def test_a_neutral_mutant_sentence_is_accepted(text):
    assert banned_wording_in_claim(text) is None


# --------------------------------------------------------------------------------------------------
# U2: the confidence exception needs has/had directly before the participle
# --------------------------------------------------------------------------------------------------


def test_a_named_change_reducing_confidence_is_refused():
    assert banned_wording_in_claim("R273H reduced pLDDT at the interface.") is not None


@pytest.mark.parametrize(
    "text",
    [
        "R273H has reduced pLDDT near the interface",
        "R273H had increased B-factors at the interface.",
    ],
)
def test_a_confidence_report_after_has_or_had_is_accepted(text):
    assert banned_wording_in_claim(text) is None


# --------------------------------------------------------------------------------------------------
# U3: a numbering skip does not hide a later effect in the same sentence
# --------------------------------------------------------------------------------------------------


def test_an_effect_after_a_numbering_clause_is_refused():
    text = "N409S was modelled. It changes the numbering of the structure and disrupts the fold."
    assert banned_wording_in_claim(text) == "disrupts the fold"


@pytest.mark.parametrize(
    "text",
    [
        "N409S was modelled. It changes the numbering of the structure by 39 residues.",
        "N409S was modelled. It changes the numbering of the structure. The loop shifts conformation.",
    ],
)
def test_a_numbering_clause_alone_or_an_effect_in_a_later_sentence_is_accepted(text):
    assert banned_wording_in_claim(text) is None


# --------------------------------------------------------------------------------------------------
# U4: construct / protein / model after a named change; only "receptor" disarms the pronoun trigger
# --------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "text",
    [
        "The N409S construct shortens the distance.",
        "The R273H protein disrupts the contact.",
        "1OGS is wild type and the N409S construct was not deposited. It shortens the distance.",
    ],
)
def test_a_construct_or_protein_holder_claim_is_refused(text):
    assert banned_wording_in_claim(text) is not None


@pytest.mark.parametrize(
    "text",
    [
        "The A2A receptor was resolved at 2.1 A; it changes conformation on agonist binding.",
        "The construct carries T4L in place of intracellular loop 3; it stabilises the packing.",
        "The A2A model changes conformation on agonist binding.",
        "The T4L construct stabilises the packing.",
    ],
)
def test_receptor_and_fusion_sentences_are_accepted(text):
    assert banned_wording_in_claim(text) is None


# --------------------------------------------------------------------------------------------------
# U5: "does not merely" re-asserts
# --------------------------------------------------------------------------------------------------


def test_does_not_merely_is_a_reassertion():
    text = "Never say the mutation destabilises the fold - it does not merely destabilise it."
    assert banned_wording(text) == "mutation destabilises the fold"


def test_a_plain_second_denial_is_not_a_reassertion():
    assert banned_wording(
        "The PDB entry cannot confirm the contact because it does not resolve residue 409."
    ) is None


# --------------------------------------------------------------------------------------------------
# Regression and timing
# --------------------------------------------------------------------------------------------------


def test_the_system_prompt_still_passes_the_forgiving_guard():
    assert banned_wording(sv.SYSTEM_PROMPT) is None


@pytest.mark.parametrize(
    "unit",
    [
        "R273H was tested; it " + "the " * 60,
        "The mutation " + "likely " * 50 + "N409S construct ",
    ],
)
def test_both_strengths_are_fast_on_a_long_adversarial_string(unit):
    text = (unit * 400)[:20_000]
    start = time.perf_counter()
    banned_wording_in_claim(text)
    banned_wording(text)
    assert time.perf_counter() - start < 0.5
