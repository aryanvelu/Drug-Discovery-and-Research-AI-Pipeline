"""The confirmation gate of agent 5's statistics (contract 13.2, project rules 4 and 5).

This is the guard that matters most in piece 13.2, so every test here is an attack on it. Statistics may run
only on a split a human confirmed, for exactly the metadata and the samples that were confirmed. Each test
below moves one thing out from under a confirmed split and asserts that nothing is computed.

What is deliberately NOT tested here is the happy path on its own: the one accepting test exists only to
prove the fixture is a clean split, so that a refusal elsewhere is the gate talking and not 13.1.
"""
from __future__ import annotations

import pytest

from bioagents.genomics.groups import (
    MIN_SAMPLES_PER_GROUP,
    GroupProposal,
    GroupRule,
    confirm_proposal,
    propose_groups,
    reasons_not_usable,
)
from bioagents.genomics.stats import (
    CONFIRMATION_FIX,
    StatisticsRefused,
    assignment_from_proposal,
)
from tests.genomics.helpers import make_detail
from tests.genomics.stats_fixtures import (
    CASE_LABEL,
    CONTROL_LABEL,
    case_gsm,
    case_rule,
    confirmed,
    control_rule,
    series_samples,
)
from bioagents.genomics.geo import SampleRecord

HASH = "data-hash-1"


@pytest.fixture
def samples() -> list[SampleRecord]:
    return series_samples(n_case=8, n_control=8)


@pytest.fixture
def detail(samples):
    return make_detail(samples, data_hash=HASH)


@pytest.fixture
def proposal(detail) -> GroupProposal:
    return confirmed(detail)


def sample_ids(samples) -> list[str]:
    return [sample.gsm for sample in samples]


# ------------------------------------------------------------------ the one state statistics may run in


def test_a_confirmed_split_yields_cases_first_and_the_fixed_condition_tokens(proposal, detail, samples):
    assigned = assignment_from_proposal(proposal, detail, available_samples=sample_ids(samples))
    assert assigned.n_case == 8 and assigned.n_control == 8
    assert assigned.case_samples == [case_gsm(index) for index in range(8)]
    assert assigned.conditions == ["case"] * 8 + ["control"] * 8
    assert assigned.proposal_hash == proposal.proposal_hash
    assert assigned.data_hash == proposal.data_hash
    assert "confirmed by a human reviewer" in assigned.origin


# ------------------------------------------------------------------------------- status is not confirmed


@pytest.mark.parametrize("status", ["proposed", "rejected"])
def test_a_split_that_is_not_confirmed_computes_nothing(detail, samples, status):
    unconfirmed = propose_groups(detail, case_rule(), control_rule(), ["age", "sex"]).model_copy(
        update={"status": status}
    )
    with pytest.raises(StatisticsRefused) as caught:
        assignment_from_proposal(unconfirmed, detail, available_samples=sample_ids(samples))
    assert caught.value.reasons == [f"the group split is {status}, not confirmed by a human"]
    assert caught.value.what_to_do == CONFIRMATION_FIX
    assert "No tool can confirm one" in caught.value.what_to_do


def test_the_refusal_payload_puts_the_status_first_and_says_nothing_was_computed(detail, samples):
    proposed = propose_groups(detail, case_rule(), control_rule())
    with pytest.raises(StatisticsRefused) as caught:
        assignment_from_proposal(proposed, detail, available_samples=sample_ids(samples))
    payload = caught.value.as_dict()
    assert list(payload)[:3] == ["status", "computed", "refusal_reasons"]
    assert payload["status"] == "refused"
    assert payload["computed"] is False
    assert payload["dataset_id"] == proposed.accession


# ------------------------------------------------- the metadata or the samples moved under a confirmed split


def test_metadata_that_changed_since_confirmation_is_refused(proposal, samples):
    moved = make_detail(samples, data_hash="a-different-metadata-hash")
    with pytest.raises(StatisticsRefused) as caught:
        assignment_from_proposal(proposal, moved, available_samples=sample_ids(samples))
    assert any("data_hash mismatch" in reason for reason in caught.value.reasons)


def test_rules_that_now_select_other_samples_are_refused(proposal, samples):
    """The metadata gained a case sample but kept its hash: the confirmed split is no longer this split."""
    extra = SampleRecord(
        gsm="GSM399999",
        title="case 99",
        characteristics=[f"diagnosis: {CASE_LABEL}", "brain region: hippocampus", "age: 90", "sex: F"],
        platform_id="GPL11154",
        raw={"source_name": "hippocampus"},
    )
    grown = make_detail([*samples, extra], data_hash=HASH)
    with pytest.raises(StatisticsRefused) as caught:
        assignment_from_proposal(proposal, grown, available_samples=sample_ids([*samples, extra]))
    assert any("proposal_hash mismatch" in reason for reason in caught.value.reasons)


def test_a_proposal_made_for_another_series_is_refused(proposal, samples):
    other = make_detail(samples, accession="GSE222222", data_hash=HASH)
    with pytest.raises(StatisticsRefused) as caught:
        assignment_from_proposal(proposal, other, available_samples=sample_ids(samples))
    assert any("made for a different series" in reason for reason in caught.value.reasons)


def test_a_confirmed_proposal_whose_blocks_were_stripped_is_still_refused():
    """13.4: the blocks are re-derived from the metadata, never trusted from the proposal object."""
    samples = series_samples(n_case=2, n_control=8)  # two cases: below the hard floor of three
    detail = make_detail(samples, data_hash=HASH)
    blocked = propose_groups(detail, case_rule(), control_rule())
    assert blocked.blocks, "the fixture must be a blocked split"
    tampered = blocked.model_copy(update={"status": "confirmed", "blocks": [], "confirmed_by": "a liar"})
    with pytest.raises(StatisticsRefused) as caught:
        assignment_from_proposal(tampered, detail, available_samples=sample_ids(samples))
    assert any("the metadata blocks this split" in reason for reason in caught.value.reasons)


def test_a_rebuilt_proposal_with_blocks_is_reported_by_reasons_not_usable():
    samples = series_samples(n_case=2, n_control=8)
    detail = make_detail(samples, data_hash=HASH)
    tampered = propose_groups(detail, case_rule(), control_rule()).model_copy(
        update={"status": "confirmed", "blocks": []}
    )
    reasons = reasons_not_usable(tampered, detail)
    assert any("blocks this split" in reason for reason in reasons)
    assert any(f"at least {MIN_SAMPLES_PER_GROUP} are required" in reason for reason in reasons)


# ----------------------------------------------------------------- the data does not carry what was confirmed


def test_a_confirmed_sample_missing_from_the_matrix_is_refused(proposal, samples):
    present = sample_ids(samples)[1:]  # the first case sample is not in the counts file
    with pytest.raises(StatisticsRefused) as caught:
        assignment_from_proposal(proposal, detail_of(samples), available_samples=present)
    reason = "; ".join(caught.value.reasons)
    assert "confirmed sample(s) are not in the data matrix" in reason
    assert case_gsm(0) in reason
    assert "not the groups that were approved" in caught.value.what_to_do


def test_every_missing_sample_is_counted_not_just_the_listed_ones(proposal, samples):
    present = sample_ids(samples)[7:]  # seven confirmed cases are absent
    with pytest.raises(StatisticsRefused) as caught:
        assignment_from_proposal(proposal, detail_of(samples), available_samples=present)
    assert "7 confirmed sample(s) are not in the data matrix" in caught.value.reasons[0]


def test_an_empty_matrix_refuses_rather_than_analysing_nothing(proposal, samples):
    with pytest.raises(StatisticsRefused) as caught:
        assignment_from_proposal(proposal, detail_of(samples), available_samples=[])
    assert "16 confirmed sample(s) are not in the data matrix" in caught.value.reasons[0]


def test_extra_columns_in_the_matrix_never_join_a_group(proposal, samples):
    """A counts file with samples the human never saw must not widen the comparison."""
    assigned = assignment_from_proposal(
        proposal, detail_of(samples), available_samples=[*sample_ids(samples), "GSM999999", "GSM999998"]
    )
    assert assigned.samples == sample_ids(samples)
    assert "GSM999999" not in assigned.samples


# ------------------------------------------------------------------------------- nothing usable was handed in


@pytest.mark.parametrize("bad", [None, "GSE100001-confirmed", 7, {"status": "confirmed"}])
def test_something_that_is_not_a_group_proposal_is_refused(bad, detail, samples):
    with pytest.raises(StatisticsRefused) as caught:
        assignment_from_proposal(bad, detail, available_samples=sample_ids(samples))
    assert caught.value.reasons == ["no group proposal was given"]


@pytest.mark.parametrize("bad", [None, "GSE100001", {"samples": []}])
def test_a_proposal_with_no_metadata_to_check_against_is_refused(proposal, samples, bad):
    with pytest.raises(StatisticsRefused) as caught:
        assignment_from_proposal(proposal, bad, available_samples=sample_ids(samples))
    assert caught.value.reasons == ["no series metadata was given to check the proposal against"]


# ------------------------------------------------------------------------------------- the covariate rules


def test_the_sex_field_is_carried_even_when_it_was_not_requested(detail, samples):
    """The XIST/Y check needs it, so `sex` is always available to QC, confirmed or not."""
    proposal = confirmed(detail, covariates=())
    assigned = assignment_from_proposal(proposal, detail, available_samples=sample_ids(samples))
    assert proposal.covariates == []
    assert assigned.covariates["sex"] == ["F", "M"] * 8


def test_only_confirmed_covariates_are_carried(detail, samples):
    proposal = confirmed(detail, covariates=("age",))
    assigned = assignment_from_proposal(proposal, detail, available_samples=sample_ids(samples))
    assert set(assigned.covariates) == {"age", "sex"}
    assert "brain_region" not in assigned.covariates
    assert "diagnosis" not in assigned.covariates


def test_a_rule_label_the_model_chose_never_changes_which_samples_are_cases(detail, samples):
    """Labels are free text; the selection comes from the field and its verbatim values only."""
    nasty = confirmed(detail, case_label='AD"); import os', control_label="control ~ 1 + batch")
    assigned = assignment_from_proposal(nasty, detail, available_samples=sample_ids(samples))
    assert assigned.case_samples == [case_gsm(index) for index in range(8)]
    assert assigned.conditions == ["case"] * 8 + ["control"] * 8


def test_a_group_rule_cannot_name_a_value_the_metadata_does_not_hold(detail):
    """Matching is verbatim: a near-miss blocks instead of selecting the closest thing."""
    proposal = propose_groups(
        detail,
        GroupRule(label="case", field="diagnosis", equals=[CASE_LABEL.lower()]),
        control_rule(),
    )
    assert any("do not appear verbatim" in block for block in proposal.blocks)
    with pytest.raises(ValueError, match="blocked and cannot be confirmed"):
        confirm_proposal(proposal, confirmed_by="a human")


def test_control_values_must_also_be_verbatim(detail):
    proposal = propose_groups(
        detail, case_rule(), GroupRule(label="control", field="diagnosis", equals=["Normal"])
    )
    assert any("do not appear verbatim" in block for block in proposal.blocks)
    assert CONTROL_LABEL != "Normal"


def detail_of(samples):
    """The same SeriesDetail the fixtures build, for tests that need a second copy."""
    return make_detail(samples, data_hash=HASH)
