"""The GDC (TCGA) side of agent 5's statistics (contract 13.2), attacked rather than demonstrated.

Three things here can invert a whole comparison if they go wrong, so each gets its own attack:

* a file hit that lists two sample types or two sample ids must be SKIPPED, never assigned to a group: a
  tumour counted as a normal reverses the sign of every gene;
* a patient who contributed a normal sample must not reappear in the tumour group, because paired samples
  are not independent observations and v1 has no paired model;
* the manifest hash must be stable, because it is the `data_hash` a human's confirmation is bound to.

No file is downloaded: `httpx.MockTransport` answers the GDC metadata endpoints.
"""
from __future__ import annotations

from typing import Any

import pytest

from bioagents.genomics.stats import (
    MIN_TCGA_NORMALS,
    TCGA_MAX_PER_GROUP,
    TCGA_NORMAL_SAMPLE_TYPE,
    TCGA_TUMOUR_SAMPLE_TYPE,
    gdc_series_detail,
    gdc_star_counts_files,
    manifest_hash,
    propose_tcga_groups,
    tcga_group_rules,
)
from tests.genomics.helpers import Router, json_response

PROJECT = "TCGA-GBM"


def hit(file_id: str, sample_id: str, case_id: str, sample_type: str) -> dict[str, Any]:
    """One `/files` hit shaped the way the GDC nests it."""
    return {
        "file_id": file_id,
        "cases": [
            {
                "case_id": case_id,
                "samples": [
                    {"sample_id": f"{sample_id}-uuid", "submitter_id": sample_id, "sample_type": sample_type}
                ],
            }
        ],
    }


def ambiguous_hit(file_id: str) -> dict[str, Any]:
    """A hit that lists a tumour and a normal sample: it cannot be assigned to one group."""
    return {
        "file_id": file_id,
        "cases": [
            {
                "case_id": "C-ambiguous",
                "samples": [
                    {"submitter_id": "TCGA-AMB-01", "sample_type": TCGA_TUMOUR_SAMPLE_TYPE},
                    {"submitter_id": "TCGA-AMB-11", "sample_type": TCGA_NORMAL_SAMPLE_TYPE},
                ],
            }
        ],
    }


DEFAULT_HITS: list[dict[str, Any]] = [
    # one patient (C1) gave both a tumour and a normal sample
    hit("f-c1-t", "TCGA-C1-01", "C1", TCGA_TUMOUR_SAMPLE_TYPE),
    hit("f-c1-n", "TCGA-C1-11", "C1", TCGA_NORMAL_SAMPLE_TYPE),
    hit("f-c2-t", "TCGA-C2-01", "C2", TCGA_TUMOUR_SAMPLE_TYPE),
    hit("f-c3-t", "TCGA-C3-01", "C3", TCGA_TUMOUR_SAMPLE_TYPE),
    hit("f-c4-t", "TCGA-C4-01", "C4", TCGA_TUMOUR_SAMPLE_TYPE),
    hit("f-c5-n", "TCGA-C5-11", "C5", TCGA_NORMAL_SAMPLE_TYPE),
    hit("f-c6-n", "TCGA-C6-11", "C6", TCGA_NORMAL_SAMPLE_TYPE),
]


def gdc_router(hits: list[dict[str, Any]] | None = None, *, data_release: str = "46.0") -> Router:
    return Router(
        {
            "api.gdc.cancer.gov/status": json_response({"data_release": data_release, "status": "OK"}),
            "api.gdc.cancer.gov/files": json_response(
                {"data": {"hits": list(hits if hits is not None else DEFAULT_HITS)}}
            ),
        }
    )


@pytest.fixture
def http(make_http):
    client, _router = make_http(gdc_router())
    return client


# --------------------------------------------------------------------------- one sample per patient


def test_a_patient_who_gave_a_normal_sample_is_not_also_counted_as_a_tumour(http):
    chosen = gdc_star_counts_files(http, PROJECT, per_group=3)
    assert len(chosen) == 6
    assert len({entry.case_id for entry in chosen}) == 6  # six patients, six samples
    normals = [entry.sample_id for entry in chosen if entry.sample_type == TCGA_NORMAL_SAMPLE_TYPE]
    tumours = [entry.sample_id for entry in chosen if entry.sample_type == TCGA_TUMOUR_SAMPLE_TYPE]
    assert normals == ["TCGA-C1-11", "TCGA-C5-11", "TCGA-C6-11"]
    assert tumours == ["TCGA-C2-01", "TCGA-C3-01", "TCGA-C4-01"]  # C1's tumour was dropped
    assert "TCGA-C1-01" not in tumours


def test_a_file_hit_with_two_sample_types_is_skipped_not_guessed(make_http):
    client, _ = make_http(gdc_router([ambiguous_hit("f-amb"), *DEFAULT_HITS]))
    chosen = gdc_star_counts_files(client, PROJECT, per_group=3)
    assert "f-amb" not in {entry.file_id for entry in chosen}
    assert all(entry.sample_type in (TCGA_TUMOUR_SAMPLE_TYPE, TCGA_NORMAL_SAMPLE_TYPE) for entry in chosen)


@pytest.mark.parametrize(
    "broken",
    [
        {"file_id": "", "cases": [{"case_id": "C9", "samples": [{"submitter_id": "S9", "sample_type": TCGA_TUMOUR_SAMPLE_TYPE}]}]},
        {"file_id": "f-nosample", "cases": [{"case_id": "C9", "samples": [{"sample_type": TCGA_TUMOUR_SAMPLE_TYPE}]}]},
        {"file_id": "f-notype", "cases": [{"case_id": "C9", "samples": [{"submitter_id": "S9"}]}]},
        {"file_id": "f-othertype", "cases": [{"case_id": "C9", "samples": [{"submitter_id": "S9", "sample_type": "Metastatic"}]}]},
    ],
)
def test_a_hit_that_cannot_be_placed_is_dropped_rather_than_defaulted(make_http, broken):
    client, _ = make_http(gdc_router([broken, *DEFAULT_HITS]))
    chosen = gdc_star_counts_files(client, PROJECT, per_group=3)
    assert broken["file_id"] not in {entry.file_id for entry in chosen} or not broken["file_id"]
    assert len(chosen) == 6


def test_an_empty_or_malformed_files_response_yields_nothing_rather_than_an_error(make_http):
    for payload in ({"data": {"hits": []}}, {"data": {}}, {}, {"data": {"hits": "not a list"}}):
        client, _ = make_http(Router({"api.gdc.cancer.gov/files": json_response(payload)}))
        assert gdc_star_counts_files(client, PROJECT, per_group=3) == []


# --------------------------------------------------------------------------- the cap is ours, never the model's


@pytest.mark.parametrize("per_group", [0, -1, TCGA_MAX_PER_GROUP + 1, 1000])
def test_the_per_group_cap_cannot_be_pushed_past_our_own_limit(http, per_group):
    with pytest.raises(ValueError, match="per_group must be an int"):
        gdc_star_counts_files(http, PROJECT, per_group=per_group)


def test_the_cap_really_limits_how_many_files_are_taken(http):
    assert len(gdc_star_counts_files(http, PROJECT, per_group=1)) == 2
    assert len(gdc_star_counts_files(http, PROJECT, per_group=2)) == 4


@pytest.mark.parametrize("project", ["TCGA GBM", "TCGA", "../TCGA-GBM", "", "TCGA-GBM; DROP", 7])
def test_a_project_id_that_is_not_a_project_id_is_rejected(http, project):
    with pytest.raises(ValueError):
        gdc_star_counts_files(http, project, per_group=3)


def test_a_lower_case_project_id_is_normalised_not_passed_through(http):
    """13.1 upper-cases it; the tool's own input model only ever accepts the upper-case form."""
    chosen = gdc_star_counts_files(http, "tcga-gbm", per_group=3)
    assert len(chosen) == 6
    assert tools_project_pattern_rejects("tcga-gbm")


def tools_project_pattern_rejects(value: str) -> bool:
    from bioagents.genomics.tools import GdcCohortSummaryInput

    try:
        GdcCohortSummaryInput(project_id=value)
    except Exception:
        return True
    return False


# --------------------------------------------------------------------------- the manifest hash


def test_the_manifest_hash_is_stable_across_calls(http):
    first = manifest_hash(gdc_star_counts_files(http, PROJECT, per_group=3))
    second = manifest_hash(gdc_star_counts_files(http, PROJECT, per_group=3))
    assert first == second
    assert len(first) == 64


def test_the_manifest_hash_moves_when_the_files_move(make_http, http):
    baseline = manifest_hash(gdc_star_counts_files(http, PROJECT, per_group=3))
    changed = [*DEFAULT_HITS[:-1], hit("f-c7-n", "TCGA-C7-11", "C7", TCGA_NORMAL_SAMPLE_TYPE)]
    client, _ = make_http(gdc_router(changed))
    assert manifest_hash(gdc_star_counts_files(client, PROJECT, per_group=3)) != baseline


def test_a_smaller_per_group_is_a_different_manifest_so_a_confirmation_cannot_be_reused(http):
    """`propose_tcga_groups` and the tool must use the same `per_group`, or the hash no longer matches."""
    assert manifest_hash(gdc_star_counts_files(http, PROJECT, per_group=3)) != manifest_hash(
        gdc_star_counts_files(http, PROJECT, per_group=2)
    )


# --------------------------------------------------------------------------- what the detail must say


def test_a_gdc_project_described_as_a_series_states_every_caveat(http):
    detail = gdc_series_detail(http, PROJECT, per_group=3)
    text = " ".join(detail.warnings)
    assert "tumour versus adjacent normal is not disease versus healthy control" in text
    assert "one sample per patient, and no patient is in both groups" in text
    assert "laptop-sized subset of the cohort" in text
    assert "GDC data release 46.0" in text
    assert "GENCODE v36" in text
    assert detail.has_ncbi_counts is False
    assert detail.data_hash == manifest_hash(gdc_star_counts_files(http, PROJECT, per_group=3))
    assert detail.summary.taxon == "Homo sapiens (9606)"
    assert len(detail.samples) == 6


def test_too_few_normals_is_called_out_rather_than_quietly_analysed(make_http):
    few = [h for h in DEFAULT_HITS if h["file_id"] != "f-c6-n"]
    client, _ = make_http(gdc_router(few))
    detail = gdc_series_detail(client, PROJECT, per_group=3)
    assert any(
        f"fewer than {MIN_TCGA_NORMALS} normals make a tumour/normal comparison unreliable" in warning
        for warning in detail.warnings
    )


def test_the_tumour_normal_rules_are_the_gdc_s_own_curated_field():
    case, control = tcga_group_rules()
    assert case.field == control.field == "sample_type"
    assert case.equals == [TCGA_TUMOUR_SAMPLE_TYPE]
    assert control.equals == [TCGA_NORMAL_SAMPLE_TYPE]


def test_a_tcga_proposal_is_only_ever_proposed_and_needs_a_human(http):
    proposal, detail = propose_tcga_groups(http, PROJECT, per_group=3)
    assert proposal.status == "proposed"
    assert proposal.confirmed_by is None
    assert proposal.usable() is False
    assert proposal.blocks == []
    assert proposal.data_hash == detail.data_hash
    assert proposal.sample_counts["case"] == 3 and proposal.sample_counts["control"] == 3
    assert any("exploratory, underpowered" in warning for warning in proposal.warnings)
