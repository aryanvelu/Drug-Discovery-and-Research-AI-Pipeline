"""GTEx Portal API v2 reads (contract 13.1, endpoints verified in 13.3).

Two rules carry the risk here: a lookup needs the versioned GENCODE id of that dataset (an unversioned id
returns nothing, which must never read as "no expression"), and every result says GTEx donors are healthy
post-mortem donors, so nothing here is evidence about a disease.
"""
from __future__ import annotations

import pytest

from bioagents.genomics.gtex import (
    ATTRIBUTION,
    DONOR_NOTE,
    MAX_TISSUE_FILTERS,
    NOT_FOUND_NOTE,
    brain_tissue_ids,
    check_dataset_id,
    median_gene_expression,
    tissue_sites,
)
from tests.genomics.helpers import (
    BRAIN_CORTEX_MEDIAN,
    GBA1_GENCODE_V26,
    GBA1_GENCODE_V39,
    Router,
    gtex_medians,
    gtex_tissue_sites,
    json_response,
)

MEDIAN_ROUTE = "gtexportal.org/api/v2/expression/medianGeneExpression"
TISSUE_ROUTE = "gtexportal.org/api/v2/dataset/tissueSiteDetail"


def test_the_dataset_id_is_checked_against_the_known_releases():
    assert check_dataset_id("gtex_v8") == "gtex_v8"
    with pytest.raises(ValueError, match="unknown GTEx dataset"):
        check_dataset_id("gtex_v9")


# ------------------------------------------------------------------------------------- tissue list


def test_tissues_are_read_from_the_api_not_hard_coded(make_http):
    router = Router({TISSUE_ROUTE: json_response(gtex_tissue_sites())})
    http, _ = make_http(router)
    sites = tissue_sites(http, dataset_id="gtex_v8")
    assert [site.tissue_site_detail_id for site in sites] == [
        "Brain_Cortex",
        "Brain_Substantia_nigra",
        "Liver",
    ]
    assert sites[0].name == "Brain - Cortex"
    assert sites[0].rnaseq_samples == 270
    assert sites[2].rnaseq_samples == 226  # a different key name for the same count
    assert router.params[0] == {"datasetId": "gtex_v8", "itemsPerPage": "200"}


def test_a_tissue_entry_without_an_id_is_skipped(make_http):
    http, _ = make_http(
        {TISSUE_ROUTE: json_response({"data": [{"tissueSiteDetail": "Brain"}, {"tissueSiteDetailId": "Liver"}]})}
    )
    assert [site.tissue_site_detail_id for site in tissue_sites(http)] == ["Liver"]


def test_a_tissue_without_a_usable_count_reports_none(make_http):
    http, _ = make_http(
        {TISSUE_ROUTE: json_response({"data": [{"tissueSiteDetailId": "Liver", "samplesCount": True}]})}
    )
    assert tissue_sites(http)[0].rnaseq_samples is None


def test_only_brain_tissue_ids_are_returned_for_a_brain_question(make_http):
    http, _ = make_http({TISSUE_ROUTE: json_response(gtex_tissue_sites())})
    assert brain_tissue_ids(http) == ["Brain_Cortex", "Brain_Substantia_nigra"]


# ------------------------------------------------------------------------------ median expression


def test_median_expression_reports_tpm_per_tissue_with_the_donor_label(make_http):
    router = Router({MEDIAN_ROUTE: json_response(gtex_medians())})
    http, _ = make_http(router)
    result = median_gene_expression(
        http, GBA1_GENCODE_V39, dataset_id="gtex_v10", tissue_site_detail_ids=["Brain_Cortex", "Brain_Substantia_nigra"]
    )
    assert result.found is True
    assert result.gencode_version == "v39"
    assert result.gtex_symbol == "GBA"  # GTEx still calls GBA1 "GBA"
    assert [tissue.tissue_site_detail_id for tissue in result.tissues] == [
        "Brain_Cortex",
        "Brain_Substantia_nigra",
    ]
    assert result.tissues[0].median == pytest.approx(BRAIN_CORTEX_MEDIAN)
    assert result.tissues[0].unit == "TPM"
    assert result.donors == DONOR_NOTE
    assert "healthy post-mortem donors" in result.donors
    assert result.attribution == ATTRIBUTION
    assert result.evidence_tier == "database"
    assert result.note == ""
    sent = router.params[0]
    assert sent["gencodeId"] == GBA1_GENCODE_V39
    assert sent["datasetId"] == "gtex_v10"
    # GTEx validates this parameter one value at a time: the comma-joined form is HTTP 422 (verified
    # live 2026-11-06), so each tissue is sent as its own `tissueSiteDetailId`.
    assert router.requests[0].url.params.get_list("tissueSiteDetailId") == [
        "Brain_Cortex",
        "Brain_Substantia_nigra",
    ]
    assert "%2C" not in router.requests[0].url.query.decode()


def test_the_versioned_id_of_the_right_release_is_used(make_http):
    router = Router({MEDIAN_ROUTE: json_response(gtex_medians(gencode_id=GBA1_GENCODE_V26))})
    http, _ = make_http(router)
    result = median_gene_expression(http, GBA1_GENCODE_V26, dataset_id="gtex_v8")
    assert result.gencode_id == GBA1_GENCODE_V26
    assert result.gencode_version == "v26"


@pytest.mark.parametrize(
    "gencode_id", ["ENSG00000177628", "", "   ", "GBA1", "GBA.1", "177628.15", None]
)
def test_an_unversioned_gene_id_is_refused_rather_than_silently_returning_nothing(make_http, gencode_id):
    http, router = make_http({MEDIAN_ROUTE: json_response({"data": []})})
    with pytest.raises(ValueError, match="versioned GENCODE id"):
        median_gene_expression(http, gencode_id, dataset_id="gtex_v8")
    assert router.requests == []


def test_an_unknown_dataset_is_refused_before_any_request(make_http):
    http, router = make_http({MEDIAN_ROUTE: json_response({"data": []})})
    with pytest.raises(ValueError, match="unknown GTEx dataset"):
        median_gene_expression(http, GBA1_GENCODE_V39, dataset_id="gtex_v9")
    assert router.requests == []


def test_too_many_tissue_filters_are_refused(make_http):
    http, router = make_http({MEDIAN_ROUTE: json_response({"data": []})})
    with pytest.raises(ValueError, match="at most 20 tissues"):
        median_gene_expression(
            http, GBA1_GENCODE_V39, tissue_site_detail_ids=[f"T{n}" for n in range(MAX_TISSUE_FILTERS + 1)]
        )
    assert router.requests == []


def test_the_tissue_cap_is_counted_before_duplicates_are_removed(make_http):
    """21 copies of one tissue still raise: the cap guards what the caller asked for, not what survives.

    `median_gene_expression` now de-duplicates the tissue list, so a cap applied *after* that step
    would silently accept any number of repeats. Nothing pinned the order of the two operations.
    """
    http, router = make_http({MEDIAN_ROUTE: json_response({"data": []})})
    with pytest.raises(ValueError, match="at most 20 tissues"):
        median_gene_expression(
            http, GBA1_GENCODE_V39, tissue_site_detail_ids=["Brain_Cortex"] * (MAX_TISSUE_FILTERS + 1)
        )
    assert router.requests == []


def test_an_empty_result_is_not_found_in_this_source_not_not_expressed(make_http):
    http, _ = make_http({MEDIAN_ROUTE: json_response({"data": []})})
    result = median_gene_expression(http, GBA1_GENCODE_V39)
    assert result.found is False
    assert result.tissues == []
    assert result.note == NOT_FOUND_NOTE
    assert "not found in this source" in result.note
    assert "does NOT mean" in result.note


def test_entries_without_a_usable_median_are_dropped(make_http):
    payload = {
        "data": [
            {"tissueSiteDetailId": "Brain_Cortex", "median": None},
            {"tissueSiteDetailId": "Liver", "median": True},
            {"tissueSiteDetailId": "Lung", "median": "3.2"},
            {"median": 1.0},
            {"tissueSiteDetailId": "Brain_Amygdala", "median": 4},
        ]
    }
    http, _ = make_http({MEDIAN_ROUTE: json_response(payload)})
    result = median_gene_expression(http, GBA1_GENCODE_V39)
    assert [tissue.tissue_site_detail_id for tissue in result.tissues] == ["Brain_Amygdala"]
    assert result.tissues[0].median == 4.0


def test_blank_tissue_filters_are_dropped(make_http):
    router = Router({MEDIAN_ROUTE: json_response(gtex_medians())})
    http, _ = make_http(router)
    median_gene_expression(http, GBA1_GENCODE_V39, tissue_site_detail_ids=["  ", "Brain_Cortex", 7])
    assert router.requests[0].url.params.get_list("tissueSiteDetailId") == ["Brain_Cortex"]


def test_the_same_tissue_set_makes_the_same_request_whatever_the_order(make_http, cache_dir):
    """The filter is a set, so it is sorted and deduplicated: one cached body, not one per ordering."""
    router = Router({MEDIAN_ROUTE: json_response(gtex_medians())})
    http, _ = make_http(router, cache_dir=cache_dir)
    first = median_gene_expression(
        http, GBA1_GENCODE_V39, tissue_site_detail_ids=["Brain_Substantia_nigra", "Brain_Cortex"]
    )
    second = median_gene_expression(
        http, GBA1_GENCODE_V39, tissue_site_detail_ids=["Brain_Cortex", "Brain_Substantia_nigra", "Brain_Cortex"]
    )
    assert first == second
    assert len(router.requests) == 1, "the second call is the same query and comes from the cache"
    assert router.requests[0].url.params.get_list("tissueSiteDetailId") == [
        "Brain_Cortex",
        "Brain_Substantia_nigra",
    ]


def test_no_tissue_filter_means_every_tissue(make_http):
    router = Router({MEDIAN_ROUTE: json_response(gtex_medians())})
    http, _ = make_http(router)
    median_gene_expression(http, GBA1_GENCODE_V39)
    assert "tissueSiteDetailId" not in router.params[0]
