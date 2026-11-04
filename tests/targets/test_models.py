"""The data models and the sentences: no score without its breakdown, and absence is never evidence.

Contract 16.4: "Every `Association` **must** carry its `datatype_scores`; a tool result that reports
`score` without the breakdown is a bug." That is enforced by the model itself here, so there is no path
through the package that yields a bare score.

The other three rules attacked:

* `literature` and `genetic_literature` are text-mined and every statement containing one says so;
* zero safety liabilities is "records no liability", never "safe"; absence is never evidence;
* a real disease name that contains a banned word ("benign prostatic hyperplasia") is quoted source
  material, not our claim, so it must not trip the wording check.
"""
from __future__ import annotations

import pytest
from pydantic import ValidationError

from bioagents.targets.models import (
    BANNED_WORDS_RE,
    CHEMBL_SHARE_ALIKE_NOTE,
    DIRECT_ONLY_NOTE,
    DISCLAIMER,
    INDIRECT_NOTE,
    NOT_FOUND_NOTE,
    OPEN_TARGETS_DRUGS_LICENCE,
    OPEN_TARGETS_LICENCE,
    PARTIAL_LIST_NOTE,
    SAFETY_NOTE,
    SCORE_NOTE,
    TEXT_MINED_DATATYPES,
    TEXT_MINED_NOTE,
    TRACTABILITY_NOTE,
    Association,
    DatatypeScore,
    TargetProfile,
    association_statement,
    banned_words,
    checked_statement,
    quoted,
    rollup_note,
    safety_statement,
    tractability_statement,
)

from tests.targets import payloads as p


def _association(**kwargs) -> Association:
    defaults = {
        "disease_id": p.HLP3_ID,
        "disease_name": p.HLP3_NAME,
        "score": p.HLP3_SCORE,
        "datatype_scores": [DatatypeScore(id=k, score=v) for k, v in p.HLP3_DATATYPES.items()],
    }
    return Association(**{**defaults, **kwargs})


def _profile(**kwargs) -> TargetProfile:
    defaults = {
        "ensembl_id": p.APOE_ENSEMBL,
        "symbol": p.APOE_SYMBOL,
        "biotype": "protein_coding",
        "release": p.RELEASE,
    }
    return TargetProfile(**{**defaults, **kwargs})


# ------------------------------------------------------------------ no score without its breakdown


def test_an_association_cannot_exist_without_a_datatype_breakdown() -> None:
    """Contract 16.4: a score with no breakdown is a bug, so the model refuses to hold one."""
    with pytest.raises(ValidationError) as excinfo:
        Association(
            disease_id=p.HLP3_ID, disease_name=p.HLP3_NAME, score=p.HLP3_SCORE, datatype_scores=[]
        )
    assert "datatype_scores" in str(excinfo.value)


def test_an_association_cannot_omit_the_breakdown_field_entirely() -> None:
    with pytest.raises(ValidationError):
        Association(disease_id=p.HLP3_ID, disease_name=p.HLP3_NAME, score=p.HLP3_SCORE)


def test_the_same_datatype_twice_is_refused_rather_than_resolved() -> None:
    """Two scores for one datatype means we misread the response; picking one would hide that."""
    with pytest.raises(ValidationError, match="same datatype twice"):
        _association(
            datatype_scores=[
                DatatypeScore(id="literature", score=0.1), DatatypeScore(id="literature", score=0.9)
            ]
        )


def test_a_negative_score_or_an_empty_datatype_id_is_refused() -> None:
    with pytest.raises(ValidationError):
        _association(score=-0.1)
    with pytest.raises(ValidationError):
        DatatypeScore(id="", score=0.5)
    with pytest.raises(ValidationError):
        DatatypeScore(id="literature", score=-0.5)


def test_an_association_forbids_extra_fields() -> None:
    """A row cannot smuggle in a field we never read, such as a model-supplied query fragment."""
    with pytest.raises(ValidationError):
        _association(query="{ target { id } }")


def test_the_breakdown_is_ordered_by_contribution() -> None:
    association = _association()
    assert list(association.breakdown()) == [
        "genetic_association", "genetic_literature", "animal_model", "literature"
    ]
    assert association.breakdown()["genetic_association"] == 0.936


def test_a_disease_targets_row_never_puts_a_target_in_the_disease_field() -> None:
    row = _association(target_id=p.APP_ENSEMBL, target_symbol=p.APP_SYMBOL, disease_id=p.AD_ID,
                       disease_name=p.AD_NAME, score=p.APP_SCORE_DIRECT)
    assert row.disease_id == p.AD_ID
    assert row.target_id == p.APP_ENSEMBL
    assert not row.disease_id.startswith("ENSG")


# ------------------------------------------------------------------ text-mined datatypes


def test_the_text_mined_datatypes_are_the_two_the_contract_names() -> None:
    assert TEXT_MINED_DATATYPES == frozenset({"literature", "genetic_literature"})
    assert DatatypeScore(id="literature", score=0.35).text_mined is True
    assert DatatypeScore(id="genetic_literature", score=0.85).text_mined is True
    assert DatatypeScore(id="genetic_association", score=0.94).text_mined is False
    assert DatatypeScore(id="animal_model", score=0.55).text_mined is False


def test_a_statement_prints_the_whole_breakdown_beside_the_overall_score() -> None:
    """The live-verified APOE fixture: the overall number never travels alone."""
    text = association_statement(_association(), p.RELEASE, subject=p.APOE_SYMBOL)
    assert f"Open Targets {p.RELEASE}" in text
    assert "scores 0.803 overall" in text
    for name, value in p.HLP3_DATATYPES.items():
        assert f"{name} {value:.3f}" in text
    assert "not a measure of mechanism" in text
    assert p.HLP3_ID in text


def test_a_text_mined_contribution_forces_the_co_mention_wording() -> None:
    text = association_statement(_association(), p.RELEASE, subject=p.APOE_SYMBOL)
    assert "genetic_literature, literature are TEXT-MINED" in text
    assert "co-mention in papers, not a demonstrated relationship" in text


def test_one_text_mined_datatype_is_worded_in_the_singular() -> None:
    text = association_statement(
        _association(datatype_scores=[DatatypeScore(id="literature", score=0.35)]),
        p.RELEASE,
        subject=p.APOE_SYMBOL,
    )
    assert "literature is TEXT-MINED" in text


def test_a_purely_genetic_association_does_not_claim_text_mining() -> None:
    text = association_statement(
        _association(datatype_scores=[DatatypeScore(id="genetic_association", score=0.936)]),
        p.RELEASE,
        subject=p.APOE_SYMBOL,
    )
    assert "TEXT-MINED" not in text
    assert "genetic_association 0.936" in text


def test_the_text_mined_note_says_what_those_datatypes_mean() -> None:
    assert "co-mentioned in papers" in TEXT_MINED_NOTE
    assert "not that a relationship was demonstrated" in TEXT_MINED_NOTE


# ------------------------------------------------------------------ safety: absence is not evidence


def test_zero_liabilities_is_records_none_and_never_safe() -> None:
    """Contract 16.4: a liability's absence is never reported as "safe"."""
    text = safety_statement(_profile(safety_liabilities=[]), p.RELEASE)
    assert "records no safety liability" in text
    assert "says nothing about the risk" in text
    assert "has not been assessed here" in text
    assert banned_words(text) == []
    assert not BANNED_WORDS_RE.search("records no safety liability for \"APOE\"")


def test_a_recorded_liability_is_quoted_and_attributed_not_restated() -> None:
    profile = _profile(safety_liabilities=[p.liability(), p.liability(datasource="FDA")])
    text = safety_statement(profile, p.RELEASE)
    assert "records 2 safety liability entries" in text
    assert '"FDA"' in text and '"Open Targets"' in text
    assert "not this agent's assessment" in text


def test_one_liability_is_worded_in_the_singular() -> None:
    text = safety_statement(_profile(safety_liabilities=[p.liability()]), p.RELEASE)
    assert "1 safety liability entry" in text


def test_the_safety_note_spells_out_that_absence_is_not_absence_of_risk() -> None:
    assert "Open Targets lists no liability" in SAFETY_NOTE
    assert "absence of a record is not absence of a liability" in SAFETY_NOTE


# ------------------------------------------------------------------ tractability is theirs, not ours


def test_tractability_is_quoted_with_its_modality_and_attributed() -> None:
    profile = _profile(tractability=p.tractability(true_buckets=2, assessed=5))
    text = tractability_statement(profile, p.RELEASE)
    assert "Open Targets tractability (its own assessment, quoted)" in text
    assert '"Approved Drug"' in text
    assert "2 of 5 assessed buckets are true" in text


def test_no_true_bucket_is_their_assessment_not_an_absence_of_tractability() -> None:
    profile = _profile(tractability=p.tractability(true_buckets=0, assessed=4))
    text = tractability_statement(profile, p.RELEASE)
    assert "assessed 4 tractability bucket(s)" in text
    assert "marks none of them true" in text
    assert "quoted, not ours" in text


def test_no_tractability_assessment_at_all_is_an_absent_record() -> None:
    text = tractability_statement(_profile(tractability=[]), p.RELEASE)
    assert "lists no tractability assessment" in text
    assert "an absent record, not an assessment of this target" in text


def test_the_tractability_note_disowns_the_assessment() -> None:
    assert "Open Targets' own assessment" in TRACTABILITY_NOTE
    assert "not this agent's assessment" in TRACTABILITY_NOTE


# ------------------------------------------------------------------ banned words and quoted names


@pytest.mark.parametrize(
    "statement",
    [
        "This proves the target causes the disease.",
        "The association is causal.",
        "The variant is pathogenic.",
        "The variant is benign.",
        "This confirms the mechanism.",
        "The result validates the hypothesis.",
        "This establishes the link.",
        "APOE regulates the pathway.",
        "The target is safe.",
        "The compound is non-toxic.",
        "The compound is nontoxic.",
        "The substitution is damaging.",
    ],
)
def test_a_statement_we_wrote_may_not_use_a_banned_word(statement: str) -> None:
    assert banned_words(statement)
    with pytest.raises(ValueError, match="banned wording"):
        checked_statement(statement)


def test_the_noun_causality_is_allowed_so_the_notes_can_deny_it() -> None:
    """"a score is not causality" has to be sayable; the verb and the adjective stay banned."""
    assert banned_words("An association score is not causality.") == []
    assert banned_words("The association is causal.") == ["causal"]
    assert banned_words("The gene causes the disease.") == ["causes"]


def test_a_real_disease_name_with_a_banned_word_does_not_trip_the_check() -> None:
    """"benign prostatic hyperplasia" is Open Targets' own name for a disease, so it is data, not a claim."""
    association = _association(
        disease_id=p.BPH_ID, disease_name=p.BPH_NAME, score=0.42,
        datatype_scores=[DatatypeScore(id="genetic_association", score=0.42)],
    )
    text = association_statement(association, p.RELEASE, subject=p.APOE_SYMBOL)
    assert f'"{p.BPH_NAME}"' in text
    assert banned_words(text) == []


def test_a_quoted_name_is_only_exempt_in_a_statement_that_attributes_itself() -> None:
    """The exemption is tied to the attribution: without "Open Targets" nothing is exempt."""
    assert banned_words(f'the disease "{p.BPH_NAME}" is interesting') == ["benign"]
    assert banned_words(f'Open Targets lists the disease "{p.BPH_NAME}"') == []


def test_a_banned_word_outside_the_quotes_still_raises_even_with_attribution() -> None:
    with pytest.raises(ValueError, match="banned wording"):
        checked_statement(f'Open Targets {p.RELEASE} proves that "{p.BPH_NAME}" is associated.')


def test_quoted_flattens_inner_quotes_so_a_name_cannot_break_out() -> None:
    assert quoted('a "weird" name') == "\"a 'weird' name\""
    assert quoted(None) == '"None"'


def test_a_disease_name_with_a_banned_word_survives_the_safety_sentence() -> None:
    profile = _profile(symbol=p.BPH_NAME, safety_liabilities=[])
    text = safety_statement(profile, p.RELEASE)
    assert banned_words(text) == []


# ------------------------------------------------------------------ the rollup note


def test_the_indirect_note_is_the_default_and_states_its_cost() -> None:
    """Contract 16.10: the owner chose the descendant rollup, and every result states what it costs."""
    note = rollup_note(True)
    assert note == INDIRECT_NOTE
    assert "INDIRECT" in note
    assert "enableIndirect: true" in note
    assert "descendant diseases" in note
    assert "really about one subtype" in note, "the cost of the rollup has to be stated"


def test_the_direct_only_note_says_counts_are_lower_than_the_website() -> None:
    note = rollup_note(False)
    assert note == DIRECT_ONLY_NOTE
    assert "DIRECT only" in note
    assert "enableIndirect: false" in note
    assert "lower than the Open" in note


def test_the_two_rollup_notes_are_different_and_neither_is_empty() -> None:
    assert rollup_note(True) != rollup_note(False)
    assert rollup_note(True) and rollup_note(False)


# ------------------------------------------------------------------ licences and fixed notes


def test_the_licences_are_the_ones_the_contract_names() -> None:
    assert OPEN_TARGETS_LICENCE.commercial_use_ok is True
    assert "CC0 1.0" in OPEN_TARGETS_LICENCE.licence
    assert "CC BY-SA 3.0" in OPEN_TARGETS_DRUGS_LICENCE.licence
    assert "share-alike" in OPEN_TARGETS_DRUGS_LICENCE.licence
    assert "CC BY-SA 3.0" in CHEMBL_SHARE_ALIKE_NOTE


def test_the_score_note_denies_causality_an_effect_size_and_a_probability() -> None:
    assert "not causality" in SCORE_NOTE
    assert "not an effect size" in SCORE_NOTE
    assert "not a probability" in SCORE_NOTE
    assert "driven by text mining is not the same claim" in SCORE_NOTE


def test_not_found_is_never_a_negative_result() -> None:
    assert "does not list it" in NOT_FOUND_NOTE
    assert "NOT 'not a target'" in NOT_FOUND_NOTE
    assert "NOT a negative result" in NOT_FOUND_NOTE


def test_a_partial_list_says_a_missing_row_was_not_ruled_out() -> None:
    assert "was not looked at, not ruled out" in PARTIAL_LIST_NOTE


def test_the_disclaimer_says_every_number_is_quoted() -> None:
    assert "Research use only" in DISCLAIMER
    assert "not produced by this agent" in DISCLAIMER


@pytest.mark.parametrize(
    "note",
    [SCORE_NOTE, TEXT_MINED_NOTE, TRACTABILITY_NOTE, SAFETY_NOTE, INDIRECT_NOTE, DIRECT_ONLY_NOTE,
     NOT_FOUND_NOTE, PARTIAL_LIST_NOTE, DISCLAIMER, CHEMBL_SHARE_ALIKE_NOTE],
)
def test_no_fixed_note_uses_a_banned_word(note: str) -> None:
    assert banned_words(note) == [], note


# ------------------------------------------------------------------ the shown list keeps its total


def test_a_profile_carries_the_total_beside_the_rows_it_shows() -> None:
    """25 rows out of 2,836 must never look like the whole story (contract 16.4)."""
    profile = _profile(associations=[_association()], associations_total=p.APOE_ASSOCIATIONS_TOTAL)
    assert len(profile.associations) == 1
    assert profile.associations_total == p.APOE_ASSOCIATIONS_TOTAL
    assert profile.associations_total > len(profile.associations)


def test_a_profile_needs_a_release() -> None:
    """Every result records the Open Targets data release (contract 16.4), so it cannot be blank."""
    with pytest.raises(ValidationError):
        TargetProfile(ensembl_id=p.APOE_ENSEMBL, symbol=p.APOE_SYMBOL, release="")
