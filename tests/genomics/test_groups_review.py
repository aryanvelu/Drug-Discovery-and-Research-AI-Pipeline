"""Regression tests from review round 3 of genomics/groups.py (contract 13.1).

Two ways a block could be evaded:
1. only the first donor-hinted field was tested, so a series carrying a per-sample identifier that matches a hint
   (`individual_slide_barcode`) ahead of the real `donor` field hid repeated donors completely;
2. `reasons_not_usable` trusted `proposal.blocks`, which `proposal_hash` does not cover, so a proposal whose blocks
   were dropped on the way to the statistics step would have looked usable.

Everything here is pure code: no network, no database, no model.
"""
from __future__ import annotations

import pytest

from bioagents.genomics.geo import SampleRecord, SeriesDetail, SeriesSummary
from bioagents.genomics.groups import (
    GroupRule,
    confirm_proposal,
    propose_groups,
    reasons_not_usable,
    subject_fields,
)


def sample(gsm: str, *characteristics: str, platform: str = "GPL570") -> SampleRecord:
    return SampleRecord(
        gsm=gsm, title=gsm, characteristics=list(characteristics), platform_id=platform, raw={}
    )


def detail(*samples: SampleRecord, accession: str = "GSE99999") -> SeriesDetail:
    return SeriesDetail(
        summary=SeriesSummary(
            accession=accession, title="Cortex study", summary="Human post-mortem cortex.",
            taxon="Homo sapiens", gdstype="Expression profiling by high throughput sequencing",
            n_samples=len(samples), pmids=[], supp_types=["TXT"],
        ),
        samples=list(samples),
        value_combinations=[],
        has_ncbi_counts=True,
        warnings=[],
        data_hash="hash-of-the-metadata-bytes",
    )


DIAGNOSIS = GroupRule(label="AD", field="diagnosis", equals=["Alzheimer disease"])
CONTROL = GroupRule(label="control", field="diagnosis", equals=["control"])


def two_regions_per_donor() -> SeriesDetail:
    """Sixteen samples from eight donors, each donor giving cortex and cerebellum.

    `individual_slide_barcode` matches the "individual" hint and is unique per sample, while `donor` repeats.
    It is listed first, so the old code tested the barcode and found nothing. Both groups are well above the
    size floor, so without the repeated-donor block nothing at all stands in the way of confirming this split.
    """
    donors = [(f"D{i}", "Alzheimer disease") for i in range(1, 5)] + [(f"D{i}", "control") for i in range(5, 9)]
    samples = []
    for index, (donor, diagnosis) in enumerate(donors, start=1):
        for region in ("cortex", "cerebellum"):
            samples.append(
                sample(
                    f"GSM{index}{region[0]}",
                    f"individual slide barcode: BC-{index}-{region}",
                    f"donor: {donor}",
                    f"brain region: {region}",
                    f"diagnosis: {diagnosis}",
                )
            )
    return detail(*samples)


class TestRepeatedDonorsAreAlwaysCaught:
    def test_every_subject_hinted_field_is_tested_not_only_the_first(self) -> None:
        fields = subject_fields(two_regions_per_donor().samples)
        assert "individual_slide_barcode" in fields and "donor" in fields

    def test_a_donor_contributing_two_regions_blocks(self) -> None:
        proposal = propose_groups(two_regions_per_donor(), DIAGNOSIS, CONTROL)
        assert proposal.status == "proposed"
        # Nothing else objects: both groups hold 8 samples, so this block is the only thing in the way.
        assert proposal.sample_counts == {
            "case": 8, "control": 8, "overlap": 0, "selected": 16, "series_samples": 16,
        }
        assert any("repeated measures" in block for block in proposal.blocks), proposal.blocks
        assert any("donor" in block for block in proposal.blocks)
        with pytest.raises(ValueError, match="blocked"):
            confirm_proposal(proposal, confirmed_by="owner")

    def test_one_region_per_donor_is_not_blocked_for_repeats(self) -> None:
        # The same series restricted to cortex: three donors, three samples, no repeats.
        samples = [s for s in two_regions_per_donor().samples if "cortex" in s.characteristics[2]]
        proposal = propose_groups(detail(*samples), DIAGNOSIS, CONTROL)
        assert not any("repeated measures" in block or "replicates" in block for block in proposal.blocks)

    def test_a_donor_in_both_groups_blocks(self) -> None:
        samples = [
            sample("GSM1", "donor: D1", "diagnosis: Alzheimer disease"),
            sample("GSM2", "donor: D1", "diagnosis: control"),
            sample("GSM3", "donor: D2", "diagnosis: Alzheimer disease"),
            sample("GSM4", "donor: D3", "diagnosis: Alzheimer disease"),
            sample("GSM5", "donor: D4", "diagnosis: control"),
            sample("GSM6", "donor: D5", "diagnosis: control"),
        ]
        proposal = propose_groups(detail(*samples), DIAGNOSIS, CONTROL)
        assert any("both groups" in block for block in proposal.blocks), proposal.blocks


class TestBlocksCannotBeDroppedOnTheWayToStatistics:
    def test_a_proposal_with_its_blocks_removed_is_still_refused(self) -> None:
        series = two_regions_per_donor()
        blocked = propose_groups(series, DIAGNOSIS, CONTROL)
        assert blocked.blocks
        # What a tampered or lossily serialised proposal would look like: hashes intact, blocks gone.
        forged = blocked.model_copy(update={"blocks": [], "status": "confirmed", "confirmed_by": "owner"})
        reasons = reasons_not_usable(forged, series)
        assert reasons and any("metadata blocks this split" in reason for reason in reasons)

    def test_a_clean_confirmed_proposal_is_usable(self) -> None:
        samples = [
            sample(f"GSM{i}", f"donor: D{i}", f"diagnosis: {d}")
            for i, d in enumerate(["Alzheimer disease"] * 3 + ["control"] * 3, start=1)
        ]
        series = detail(*samples)
        proposal = confirm_proposal(propose_groups(series, DIAGNOSIS, CONTROL), confirmed_by="owner")
        assert proposal.usable()
        assert reasons_not_usable(proposal, series) == []

    def test_changed_metadata_is_still_caught(self) -> None:
        samples = [
            sample(f"GSM{i}", f"donor: D{i}", f"diagnosis: {d}")
            for i, d in enumerate(["Alzheimer disease"] * 3 + ["control"] * 3, start=1)
        ]
        series = detail(*samples)
        proposal = confirm_proposal(propose_groups(series, DIAGNOSIS, CONTROL), confirmed_by="owner")
        moved = series.model_copy(update={"data_hash": "something-else"})
        assert any("data_hash" in reason for reason in reasons_not_usable(proposal, moved))
