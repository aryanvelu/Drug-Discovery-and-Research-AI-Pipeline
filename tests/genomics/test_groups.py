"""`propose_groups` and the human confirmation step (contract 13.1).

This is the safety-critical part of agent 5: a wrong case/control split produces confident nonsense, so
every block the contract lists is tested here, as are the warnings, the "always proposed" rule and the
reasons statistics must refuse a proposal. No network, no LLM, no database: `propose_groups` is pure code.
"""
from __future__ import annotations

import pytest
from pydantic import ValidationError

from bioagents.genomics.groups import (
    COLLINEARITY_BLOCK_V,
    COLLINEARITY_WARN_V,
    MIN_SAMPLES_PER_GROUP,
    UNDERPOWERED_BELOW,
    GroupProposal,
    GroupRule,
    clip_words,
    confirm_proposal,
    cramers_v,
    metadata_hash,
    propose_groups,
    reasons_not_usable,
)
from tests.genomics.helpers import (
    AD_LABEL,
    CONTROL_LABEL,
    PD_CASE_LINE,
    PD_CONTROL_LINE,
    detail_from_soft,
    gse7621_soft,
    gse48350_soft,
    make_detail,
    sample_record,
)


def rule(label: str, field: str, *values: str) -> GroupRule:
    return GroupRule(label=label, field=field, equals=list(values))


def blocks_about(proposal: GroupProposal, text: str) -> list[str]:
    return [block for block in proposal.blocks if text in block]


def warnings_about(proposal: GroupProposal, text: str) -> list[str]:
    return [warning for warning in proposal.warnings if text in warning]


# --------------------------------------------------------------- fixtures built from the recorded traps


@pytest.fixture
def gse7621():
    """GSE7621: the disease label is in an unnamed characteristics line, so it is `characteristic_1`."""
    return detail_from_soft(gse7621_soft(), accession="GSE7621")


@pytest.fixture
def gse48350():
    """GSE48350: two brain regions per individual plus an undocumented code field."""
    return detail_from_soft(gse48350_soft(), accession="GSE48350")


def diagnosis_samples(
    *,
    cases: int = 4,
    controls: int = 4,
    platform: str = "GPL570",
    extra: tuple[str, ...] = (),
):
    """A tidy one-sample-per-donor series: `diagnosis` plus whatever extra characteristics are asked for."""
    samples = []
    for index in range(cases + controls):
        diagnosis = AD_LABEL if index < cases else CONTROL_LABEL
        samples.append(
            sample_record(
                f"GSM{index:03d}",
                title=f"sample {index}",
                characteristics=[f"donor: D{index}", f"diagnosis: {diagnosis}", *extra],
                platform_id=platform,
            )
        )
    return samples


# ------------------------------------------------------------------------------------ the normal path


def test_unnamed_characteristics_line_is_a_usable_group_label(gse7621):
    """GSE7621's "Old Control" / "Parkinson's Disease" lines carry the labels, so they must work."""
    proposal = propose_groups(
        gse7621,
        rule("PD", "characteristic_1", PD_CASE_LINE),
        rule("control", "characteristic_1", PD_CONTROL_LINE),
    )
    assert proposal.blocks == []
    assert proposal.status == "proposed"
    assert proposal.accession == "GSE7621"
    assert proposal.sample_counts == {
        "case": 16,
        "control": 9,
        "overlap": 0,
        "selected": 25,
        "series_samples": 25,
    }
    assert proposal.proposal_id.startswith("GSE7621-")
    assert proposal.data_hash == gse7621.data_hash


def test_the_verbatim_metadata_line_survives_into_the_evidence(gse7621):
    proposal = propose_groups(
        gse7621,
        rule("PD", "characteristic_1", PD_CASE_LINE),
        rule("control", "characteristic_1", PD_CONTROL_LINE),
    )
    assert PD_CASE_LINE in proposal.evidence
    assert PD_CONTROL_LINE in proposal.evidence
    assert all(len(text.split()) <= 40 for text in proposal.evidence)


def test_evidence_is_verbatim_and_clipped_to_forty_words():
    long_value = " ".join(f"word{n}" for n in range(50))
    line = f"diagnosis: {long_value}"
    samples = [
        sample_record(f"GSM{i}", characteristics=[f"donor: D{i}", line]) for i in range(3)
    ] + [
        sample_record(f"GSMc{i}", characteristics=[f"donor: C{i}", "diagnosis: normal"]) for i in range(3)
    ]
    proposal = propose_groups(
        make_detail(samples),
        rule("case", "diagnosis", long_value),
        rule("control", "diagnosis", "normal"),
    )
    [evidence] = [text for text in proposal.evidence if "word0" in text]
    assert len(evidence.split()) == 40
    assert line.startswith(evidence)  # verbatim prefix, nothing added
    assert clip_words(line) == evidence


# ------------------------------------------------------------------------------------------- blocks


def test_a_value_that_is_not_present_verbatim_blocks(gse7621):
    proposal = propose_groups(
        gse7621,
        rule("PD", "characteristic_1", PD_CASE_LINE),
        rule("control", "characteristic_1", "control"),  # the metadata says "Old Control"
    )
    assert blocks_about(proposal, "do not appear verbatim")
    assert "'control'" in proposal.blocks[0]
    assert proposal.status == "proposed"


def test_a_field_that_is_not_in_the_metadata_blocks(gse7621):
    proposal = propose_groups(
        gse7621,
        rule("PD", "disease_state", PD_CASE_LINE),
        rule("control", "characteristic_1", PD_CONTROL_LINE),
    )
    [block] = blocks_about(proposal, "is not in this series' metadata")
    assert "'disease_state'" in block
    assert "characteristic_1" in block  # the fields that do exist are listed


def test_a_covariate_field_that_is_not_in_the_metadata_blocks(gse7621):
    proposal = propose_groups(
        gse7621,
        rule("PD", "characteristic_1", PD_CASE_LINE),
        rule("control", "characteristic_1", PD_CONTROL_LINE),
        covariates=["rin"],
    )
    assert blocks_about(proposal, "covariate field 'rin' is not in this series' metadata")


def test_a_group_under_three_samples_blocks():
    samples = diagnosis_samples(cases=2, controls=5)
    proposal = propose_groups(
        make_detail(samples),
        rule("case", "diagnosis", AD_LABEL),
        rule("control", "diagnosis", CONTROL_LABEL),
    )
    [block] = blocks_about(proposal, "at least 3 are required")
    assert "the case group has 2 sample(s)" in block
    assert MIN_SAMPLES_PER_GROUP == 3


def test_the_same_sample_in_both_groups_blocks():
    """Two rules on different fields can select the same GSM; that is never a comparison."""
    samples = [
        sample_record("GSM1", characteristics=["donor: D1", f"diagnosis: {AD_LABEL}", "tissue: hippocampus"]),
        sample_record("GSM2", characteristics=["donor: D2", f"diagnosis: {AD_LABEL}", "tissue: hippocampus"]),
        sample_record("GSM3", characteristics=["donor: D3", f"diagnosis: {AD_LABEL}", "tissue: hippocampus"]),
        sample_record("GSM4", characteristics=["donor: D4", "diagnosis: normal", "tissue: hippocampus"]),
        sample_record("GSM5", characteristics=["donor: D5", "diagnosis: normal", "tissue: hippocampus"]),
        sample_record("GSM6", characteristics=["donor: D6", "diagnosis: normal", "tissue: hippocampus"]),
    ]
    proposal = propose_groups(
        make_detail(samples),
        rule("case", "diagnosis", AD_LABEL),
        rule("hippocampus", "tissue", "hippocampus"),
    )
    [block] = blocks_about(proposal, "match both groups")
    assert "3 sample(s) match both groups" in block
    assert proposal.sample_counts["overlap"] == 3


def test_the_same_donor_in_both_groups_blocks():
    samples = [
        sample_record("GSM1", characteristics=["donor: D1", f"diagnosis: {AD_LABEL}"]),
        sample_record("GSM2", characteristics=["donor: D1", "diagnosis: normal"]),  # same donor, other group
        sample_record("GSM3", characteristics=["donor: D2", f"diagnosis: {AD_LABEL}"]),
        sample_record("GSM4", characteristics=["donor: D3", f"diagnosis: {AD_LABEL}"]),
        sample_record("GSM5", characteristics=["donor: D4", "diagnosis: normal"]),
        sample_record("GSM6", characteristics=["donor: D5", "diagnosis: normal"]),
    ]
    proposal = propose_groups(
        make_detail(samples),
        rule("case", "diagnosis", AD_LABEL),
        rule("control", "diagnosis", "normal"),
    )
    assert blocks_about(proposal, "the same subject appears in both groups: donor = D1")
    assert blocks_about(proposal, "replicates are not independent samples")


def test_a_donor_with_several_regions_blocks_and_names_the_restriction(gse48350):
    """GSE48350: every individual contributes several regions, which is repeated measures, not n extra."""
    proposal = propose_groups(
        gse48350,
        rule("AD", "diagnosis", AD_LABEL),
        rule("control", "diagnosis", CONTROL_LABEL),
    )
    [block] = blocks_about(proposal, "repeated measures")
    assert "brain_region" in block
    assert "Restrict the selection to one region" in block
    assert "individual" in block
    assert proposal.status == "proposed"


def test_restricting_the_selection_to_one_region_removes_the_block(gse48350):
    """The same series is usable when the rules pick one region, so each donor contributes one sample."""
    proposal = propose_groups(
        gse48350,
        rule("AD", "source_name", f"hippocampus; {AD_LABEL}"),
        rule("control", "source_name", f"hippocampus; {CONTROL_LABEL}"),
    )
    assert proposal.blocks == []
    assert proposal.sample_counts == {
        "case": 3,
        "control": 3,
        "overlap": 0,
        "selected": 6,
        "series_samples": 12,
    }
    assert warnings_about(proposal, "exploratory, underpowered")


def test_mixed_platforms_block():
    samples = diagnosis_samples(cases=4, controls=4)
    samples[0] = sample_record(
        "GSM000",
        characteristics=["donor: D0", f"diagnosis: {AD_LABEL}"],
        platform_id="GPL571",
    )
    proposal = propose_groups(
        make_detail(samples),
        rule("case", "diagnosis", AD_LABEL),
        rule("control", "diagnosis", CONTROL_LABEL),
    )
    [block] = blocks_about(proposal, "mix platforms")
    assert "GPL570" in block and "GPL571" in block


def test_collinearity_with_a_batch_field_blocks_at_v_above_the_threshold():
    """A batch field that lines up with the groups means the comparison would measure the batch."""
    samples = []
    for index in range(8):
        diagnosis = AD_LABEL if index < 4 else CONTROL_LABEL
        batch = "B1" if index < 4 else "B2"
        samples.append(
            sample_record(
                f"GSM{index}",
                characteristics=[f"donor: D{index}", f"diagnosis: {diagnosis}", f"batch: {batch}"],
            )
        )
    proposal = propose_groups(
        make_detail(samples),
        rule("case", "diagnosis", AD_LABEL),
        rule("control", "diagnosis", CONTROL_LABEL),
    )
    [block] = blocks_about(proposal, "collinear with 'batch'")
    assert "Cramer's V = 1.00" in block
    assert "would" in block and "not the disease" in block
    assert COLLINEARITY_BLOCK_V == 0.8


def test_partial_confounding_with_a_batch_field_only_warns_at_half():
    """3/1 against 1/3 is Cramer's V exactly 0.50: a warning, not a block."""
    plan = [(AD_LABEL, "B1"), (AD_LABEL, "B1"), (AD_LABEL, "B1"), (AD_LABEL, "B2"),
            (CONTROL_LABEL, "B1"), (CONTROL_LABEL, "B2"), (CONTROL_LABEL, "B2"), (CONTROL_LABEL, "B2")]
    samples = [
        sample_record(
            f"GSM{index}",
            characteristics=[f"donor: D{index}", f"diagnosis: {diagnosis}", f"batch: {batch}"],
        )
        for index, (diagnosis, batch) in enumerate(plan)
    ]
    proposal = propose_groups(
        make_detail(samples),
        rule("case", "diagnosis", AD_LABEL),
        rule("control", "diagnosis", CONTROL_LABEL),
    )
    assert blocks_about(proposal, "collinear") == []
    [warning] = warnings_about(proposal, "partly confounded with 'batch'")
    assert "Cramer's V = 0.50" in warning
    assert COLLINEARITY_WARN_V == 0.5


def test_an_empty_series_blocks_both_groups():
    proposal = propose_groups(
        make_detail([]),
        rule("case", "diagnosis", AD_LABEL),
        rule("control", "diagnosis", CONTROL_LABEL),
    )
    assert len(blocks_about(proposal, "is not in this series' metadata")) == 2
    assert len(blocks_about(proposal, "at least 3 are required")) == 2
    assert proposal.sample_counts == {"case": 0, "control": 0, "overlap": 0, "selected": 0, "series_samples": 0}
    assert proposal.status == "proposed"


def test_identical_labels_block():
    proposal = propose_groups(
        make_detail(diagnosis_samples()),
        rule("group", "diagnosis", AD_LABEL),
        rule("group", "diagnosis", CONTROL_LABEL),
    )
    assert blocks_about(proposal, "same label")


# ------------------------------------------------------------------------------------------ warnings


def test_fewer_than_six_per_group_warns_without_blocking():
    proposal = propose_groups(
        make_detail(diagnosis_samples(cases=5, controls=3)),
        rule("case", "diagnosis", AD_LABEL),
        rule("control", "diagnosis", CONTROL_LABEL),
    )
    assert proposal.blocks == []
    assert warnings_about(proposal, "the case group has 5 samples: exploratory, underpowered")
    assert warnings_about(proposal, "the control group has 3 samples: exploratory, underpowered")
    assert UNDERPOWERED_BELOW == 6


def test_six_per_group_is_not_called_underpowered():
    proposal = propose_groups(
        make_detail(diagnosis_samples(cases=6, controls=6)),
        rule("case", "diagnosis", AD_LABEL),
        rule("control", "diagnosis", CONTROL_LABEL),
    )
    assert warnings_about(proposal, "underpowered") == []


@pytest.mark.parametrize("label", ["RIN", "PMI", "age", "sex"])
def test_missing_quality_covariates_are_reported_never_imputed(label):
    proposal = propose_groups(
        make_detail(diagnosis_samples()),
        rule("case", "diagnosis", AD_LABEL),
        rule("control", "diagnosis", CONTROL_LABEL),
    )
    [warning] = warnings_about(proposal, f"{label} is missing from the selected samples")
    assert "never imputed" in warning


def test_quality_covariates_that_are_present_are_not_reported_missing():
    extra = ("age: 80", "sex: F", "rin: 7.1", "pmi: 4 hours")
    proposal = propose_groups(
        make_detail(diagnosis_samples(extra=extra)),
        rule("case", "diagnosis", AD_LABEL),
        rule("control", "diagnosis", CONTROL_LABEL),
    )
    assert warnings_about(proposal, "is missing from the selected samples") == []


def test_a_field_name_containing_a_hint_counts_as_that_covariate():
    """Documents a substring-matching weakness: "braak stage" contains "age", so age is reported as
    present even though no age is recorded. Worth knowing before 13.2 leans on these warnings."""
    proposal = propose_groups(
        make_detail(diagnosis_samples(extra=("braak stage: V",))),
        rule("case", "diagnosis", AD_LABEL),
        rule("control", "diagnosis", CONTROL_LABEL),
    )
    assert warnings_about(proposal, "age is missing from the selected samples") == []
    assert warnings_about(proposal, "RIN is missing from the selected samples")


def test_no_subject_field_is_warned_about(gse7621):
    proposal = propose_groups(
        gse7621,
        rule("PD", "characteristic_1", PD_CASE_LINE),
        rule("control", "characteristic_1", PD_CONTROL_LINE),
    )
    assert warnings_about(proposal, "no subject/donor field was found")


def test_undocumented_code_fields_warn(gse48350):
    proposal = propose_groups(
        gse48350,
        rule("AD", "source_name", f"hippocampus; {AD_LABEL}"),
        rule("control", "source_name", f"hippocampus; {CONTROL_LABEL}"),
    )
    [warning] = warnings_about(proposal, "undocumented codes with no legend")
    assert "individual" in warning


def test_a_cell_line_series_warns():
    samples = diagnosis_samples(extra=("cell line: SH-SY5Y",))
    proposal = propose_groups(
        make_detail(samples, title="iPSC-derived neurons"),
        rule("case", "diagnosis", AD_LABEL),
        rule("control", "diagnosis", CONTROL_LABEL),
    )
    [warning] = warnings_about(proposal, "cell line or cultured material mentioned")
    assert "would not describe" in warning


def test_samples_that_do_not_report_a_batch_field_are_warned_about():
    samples = diagnosis_samples()
    samples[0] = sample_record("GSM000", characteristics=["donor: D0", f"diagnosis: {AD_LABEL}"])
    for index in range(1, 8):
        samples[index] = sample_record(
            samples[index].gsm,
            characteristics=[*samples[index].characteristics, "batch: B1"],
        )
    proposal = propose_groups(
        make_detail(samples),
        rule("case", "diagnosis", AD_LABEL),
        rule("control", "diagnosis", CONTROL_LABEL),
    )
    [warning] = warnings_about(proposal, "do not report 'batch'")
    assert "values are never imputed" in warning


def test_a_covariate_with_one_value_per_sample_is_left_to_a_human():
    samples = diagnosis_samples(extra=())
    samples = [
        sample_record(
            sample.gsm,
            characteristics=[*sample.characteristics, f"age: {60 + index}"],
        )
        for index, sample in enumerate(samples)
    ]
    proposal = propose_groups(
        make_detail(samples),
        rule("case", "diagnosis", AD_LABEL),
        rule("control", "diagnosis", CONTROL_LABEL),
        covariates=["age"],
    )
    [warning] = warnings_about(proposal, "nearly one value per sample")
    assert "must be judged by a human" in warning
    assert blocks_about(proposal, "collinear") == []


def test_series_level_warnings_are_carried_into_the_proposal():
    detail = make_detail(diagnosis_samples(), warnings=["samples span several platforms: GPL1, GPL2"])
    proposal = propose_groups(
        detail,
        rule("case", "diagnosis", AD_LABEL),
        rule("control", "diagnosis", CONTROL_LABEL),
    )
    assert "series: samples span several platforms: GPL1, GPL2" in proposal.warnings


# -------------------------------------------------------------------------------- status and hashes


@pytest.mark.parametrize(
    "case_rule, control_rule",
    [
        (("case", "diagnosis", AD_LABEL), ("control", "diagnosis", CONTROL_LABEL)),  # clean
        (("case", "diagnosis", "not in the metadata"), ("control", "diagnosis", CONTROL_LABEL)),
        (("case", "no_such_field", AD_LABEL), ("control", "diagnosis", CONTROL_LABEL)),
        (("case", "diagnosis", AD_LABEL), ("case", "diagnosis", CONTROL_LABEL)),  # same label
    ],
)
def test_propose_groups_never_returns_anything_but_proposed(case_rule, control_rule):
    proposal = propose_groups(make_detail(diagnosis_samples()), rule(*case_rule), rule(*control_rule))
    assert proposal.status == "proposed"
    assert proposal.confirmed_by is None
    assert proposal.usable() is False


def test_propose_groups_refuses_anything_that_is_not_a_series_detail():
    with pytest.raises(ValueError, match="SeriesDetail"):
        propose_groups({"samples": []}, rule("a", "f", "x"), rule("b", "f", "y"))  # type: ignore[arg-type]


def test_the_proposal_hash_covers_the_rules_and_the_selected_samples():
    detail = make_detail(diagnosis_samples())
    first = propose_groups(detail, rule("case", "diagnosis", AD_LABEL), rule("control", "diagnosis", CONTROL_LABEL))
    same = propose_groups(detail, rule("case", "diagnosis", AD_LABEL), rule("control", "diagnosis", CONTROL_LABEL))
    other_label = propose_groups(
        detail, rule("AD", "diagnosis", AD_LABEL), rule("control", "diagnosis", CONTROL_LABEL)
    )
    other_data = propose_groups(
        make_detail(diagnosis_samples(cases=5), data_hash="data-hash-2"),
        rule("case", "diagnosis", AD_LABEL),
        rule("control", "diagnosis", CONTROL_LABEL),
    )
    assert first.proposal_hash == same.proposal_hash
    assert first.proposal_hash != other_label.proposal_hash
    assert first.proposal_hash != other_data.proposal_hash


def test_metadata_hash_prefers_the_metadata_file_bytes():
    detail = make_detail(diagnosis_samples(), data_hash="file-bytes-hash")
    assert metadata_hash(detail) == "file-bytes-hash"


def test_metadata_hash_falls_back_to_the_samples_and_moves_when_they_do():
    first = make_detail(diagnosis_samples(), data_hash="")
    changed = make_detail(diagnosis_samples(cases=5, controls=3), data_hash="")
    assert metadata_hash(first) != metadata_hash(changed)
    assert metadata_hash(first) == metadata_hash(make_detail(diagnosis_samples(), data_hash=""))


# ------------------------------------------------------------------------------ Cramer's V directly


def test_cramers_v_of_a_perfect_match_is_one():
    assert cramers_v(["a", "a", "b", "b"], ["x", "x", "y", "y"]) == pytest.approx(1.0)


def test_cramers_v_of_an_independent_field_is_small():
    labels = ["a", "a", "a", "a", "b", "b", "b", "b"]
    values = ["x", "y", "x", "y", "x", "y", "x", "y"]
    assert cramers_v(labels, values) == pytest.approx(0.0)


def test_cramers_v_is_zero_when_a_vector_has_one_level():
    assert cramers_v(["a", "a", "a"], ["x", "y", "z"]) == 0.0
    assert cramers_v(["a", "b", "c"], ["x", "x", "x"]) == 0.0
    assert cramers_v([], []) == 0.0


def test_cramers_v_needs_equal_lengths():
    with pytest.raises(ValueError, match="same length"):
        cramers_v(["a"], ["x", "y"])


# ------------------------------------------------------------------------- GroupRule argument checks


@pytest.mark.parametrize(
    "kwargs",
    [
        {"label": "", "field": "diagnosis", "equals": ["x"]},
        {"label": "   ", "field": "diagnosis", "equals": ["x"]},
        {"label": "case", "field": "", "equals": ["x"]},
        {"label": "case", "field": "diagnosis", "equals": []},
        {"label": "case", "field": "diagnosis", "equals": [""]},
        {"label": "case", "field": "diagnosis", "equals": ["x" * 501]},
        {"label": "case", "field": "diagnosis", "equals": [f"v{n}" for n in range(51)]},
        {"label": "c" * 65, "field": "diagnosis", "equals": ["x"]},
        {"label": "case", "field": "f" * 129, "equals": ["x"]},
    ],
)
def test_group_rule_rejects_unusable_arguments(kwargs):
    with pytest.raises(ValidationError):
        GroupRule(**kwargs)


# ------------------------------------------------------------------- confirmation (human-facing only)


@pytest.fixture
def clean_proposal():
    detail = make_detail(diagnosis_samples(cases=6, controls=6))
    proposal = propose_groups(
        detail, rule("case", "diagnosis", AD_LABEL), rule("control", "diagnosis", CONTROL_LABEL)
    )
    assert proposal.blocks == []
    return detail, proposal


def test_confirm_proposal_marks_it_confirmed_and_records_who_did_it(clean_proposal):
    _, proposal = clean_proposal
    confirmed = confirm_proposal(proposal, confirmed_by="Aryan Velu")
    assert confirmed.status == "confirmed"
    assert confirmed.confirmed_by == "Aryan Velu"
    assert confirmed.usable() is True
    assert proposal.status == "proposed"  # the original is not mutated


@pytest.mark.parametrize("who", ["", "   ", None, 7])
def test_confirm_proposal_demands_a_named_person(clean_proposal, who):
    _, proposal = clean_proposal
    with pytest.raises(ValueError, match="confirmed_by"):
        confirm_proposal(proposal, confirmed_by=who)


def test_confirm_proposal_refuses_a_proposal_carrying_blocks():
    blocked = propose_groups(
        make_detail(diagnosis_samples(cases=2, controls=6)),
        rule("case", "diagnosis", AD_LABEL),
        rule("control", "diagnosis", CONTROL_LABEL),
    )
    assert blocked.blocks
    with pytest.raises(ValueError, match="blocked and cannot be confirmed"):
        confirm_proposal(blocked, confirmed_by="Aryan Velu")


def test_confirm_proposal_refuses_to_confirm_twice(clean_proposal):
    _, proposal = clean_proposal
    confirmed = confirm_proposal(proposal, confirmed_by="Aryan Velu")
    with pytest.raises(ValueError, match="only a proposed group split"):
        confirm_proposal(confirmed, confirmed_by="Someone Else")


def test_confirm_proposal_refuses_anything_that_is_not_a_proposal():
    with pytest.raises(ValueError, match="GroupProposal"):
        confirm_proposal({"status": "proposed", "blocks": []}, confirmed_by="Aryan Velu")  # type: ignore[arg-type]


def test_a_confirmed_proposal_with_blocks_is_still_not_usable():
    """`usable()` is the state statistics may run on: confirmed AND no blocks."""
    proposal = propose_groups(
        make_detail(diagnosis_samples(cases=2, controls=6)),
        rule("case", "diagnosis", AD_LABEL),
        rule("control", "diagnosis", CONTROL_LABEL),
    )
    forced = proposal.model_copy(update={"status": "confirmed"})
    assert forced.usable() is False


# ------------------------------------------------------------- reasons statistics must refuse (13.2)


def test_reasons_not_usable_catches_an_unconfirmed_proposal(clean_proposal):
    detail, proposal = clean_proposal
    reasons = reasons_not_usable(proposal, detail)
    assert reasons == ["the group split is proposed, not confirmed by a human"]


def test_a_confirmed_clean_proposal_has_no_reasons(clean_proposal):
    detail, proposal = clean_proposal
    assert reasons_not_usable(confirm_proposal(proposal, confirmed_by="Aryan Velu"), detail) == []


def test_reasons_not_usable_catches_a_changed_data_hash(clean_proposal):
    detail, proposal = clean_proposal
    confirmed = confirm_proposal(proposal, confirmed_by="Aryan Velu")
    moved = detail.model_copy(update={"data_hash": "a-different-file-hash"})
    reasons = reasons_not_usable(confirmed, moved)
    assert any("data_hash mismatch" in reason for reason in reasons)


def test_reasons_not_usable_catches_metadata_whose_samples_changed(clean_proposal):
    _, proposal = clean_proposal
    confirmed = confirm_proposal(proposal, confirmed_by="Aryan Velu")
    changed = make_detail(diagnosis_samples(cases=6, controls=5))  # one control sample removed
    reasons = reasons_not_usable(confirmed, changed)
    assert any("proposal_hash mismatch" in reason for reason in reasons)


def test_reasons_not_usable_catches_a_different_series(clean_proposal):
    _, proposal = clean_proposal
    confirmed = confirm_proposal(proposal, confirmed_by="Aryan Velu")
    other = make_detail(diagnosis_samples(cases=6, controls=6), accession="GSE2")
    assert any("different series" in reason for reason in reasons_not_usable(confirmed, other))


def test_reasons_not_usable_reports_blocks_on_a_hand_confirmed_proposal():
    detail = make_detail(diagnosis_samples(cases=2, controls=6))
    proposal = propose_groups(
        detail, rule("case", "diagnosis", AD_LABEL), rule("control", "diagnosis", CONTROL_LABEL)
    )
    forced = proposal.model_copy(update={"status": "confirmed"})
    assert "the group split still has blocking problems" in reasons_not_usable(forced, detail)
