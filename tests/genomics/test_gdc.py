"""GDC (TCGA) cohort reads (contract 13.1, endpoint and the 617-case count verified in 13.3).

Metadata only: no file is downloaded, no token is ever sent, facet field names are validated against
`/cases/_mapping` rather than guessed, and an empty project is reported as "not found in this source".
"""
from __future__ import annotations

import httpx
import pytest

from bioagents.genomics.gdc import (
    DEFAULT_FACET_FIELDS,
    MAX_FACET_FIELDS,
    STAR_COUNTS_GENE_MODEL,
    check_project_id,
    clinical_field_names,
    cohort_summary,
    gdc_status,
)
from bioagents.llm.retry import RetryPolicy
from tests.genomics.helpers import GBM_CASES, Router, gdc_routes, gdc_total, json_response


@pytest.mark.parametrize("project_id", ["TCGA-GBM", "tcga-gbm", " TCGA-GBM ", "CPTAC-3", "TARGET-AML"])
def test_a_project_id_is_upper_cased(project_id):
    assert check_project_id(project_id) == project_id.strip().upper()


def test_a_project_id_containing_a_dot_is_refused():
    """Documents a deliberate narrowing: real GDC ids such as BEATAML1.0-COHORT contain a dot and are
    rejected. Harmless for this project (GDC is a cancer comparison only), but it is a real restriction."""
    with pytest.raises(ValueError, match="project_id"):
        check_project_id("BEATAML1.0-COHORT")


@pytest.mark.parametrize(
    "project_id", ["", "TCGA", "-GBM", "TCGA--GBM", "TCGA GBM", "tcga_gbm", "A-B-C-D-E", 7, None]
)
def test_an_unusable_project_id_is_refused(project_id):
    with pytest.raises(ValueError, match="project_id"):
        check_project_id(project_id)


def test_the_status_document_carries_the_data_release(make_http):
    http, _ = make_http(gdc_routes())
    assert gdc_status(http)["data_release"] == "46.0"


def test_a_non_object_status_is_an_empty_dict(make_http):
    http, _ = make_http({"api.gdc.cancer.gov/status": json_response(["nope"])})
    assert gdc_status(http) == {}


def test_clinical_field_names_come_from_the_mapping(make_http):
    http, _ = make_http({"api.gdc.cancer.gov/cases/_mapping": json_response({"fields": ["sex_at_birth", 7]})})
    assert clinical_field_names(http) == ["sex_at_birth"]


def test_a_cohort_summary_reports_cases_files_and_facets(make_http):
    router = Router(gdc_routes())
    http, _ = make_http(router)
    summary = cohort_summary(http, "tcga-gbm", gdc_symbol="GBA")

    assert summary.project_id == "TCGA-GBM"
    assert summary.cases == GBM_CASES
    assert summary.data_release == "46.0"
    assert summary.open_star_counts_files == 391
    assert summary.gene_model == STAR_COUNTS_GENE_MODEL
    assert summary.gdc_symbol == "GBA"
    assert summary.evidence_tier == "database"
    assert {facet.field for facet in summary.facets} == set(DEFAULT_FACET_FIELDS)
    sample_types = next(facet for facet in summary.facets if facet.field == "samples.sample_type")
    assert sample_types.counts == {"Primary Tumor": 592, "Solid Tissue Normal": 25}
    assert any("several diagnoses entries" in warning for warning in summary.warnings)


def test_only_open_star_count_files_are_counted(make_http):
    router = Router(gdc_routes())
    http, _ = make_http(router)
    cohort_summary(http, "TCGA-GBM")
    files_request = next(request for request in router.requests if request.url.path == "/files")
    filters = files_request.url.params["filters"]
    for expected in ("Gene Expression Quantification", "STAR - Counts", '"open"', "TCGA-GBM"):
        assert expected in filters
    assert files_request.url.params["size"] == "0"


def test_no_authorization_header_or_token_is_ever_sent(make_http):
    router = Router(gdc_routes())
    http, _ = make_http(router, ncbi_api_key="KEY-SECRET")
    cohort_summary(http, "TCGA-GBM")
    for request in router.requests:
        assert "authorization" not in {name.lower() for name in request.headers}
        query = request.url.query.decode()
        assert "token" not in query and "api_key" not in query


def test_an_empty_project_is_reported_as_not_found_in_this_source(make_http):
    http, _ = make_http(gdc_routes(cases=0, facets={}))
    summary = cohort_summary(http, "TCGA-XXX")
    assert summary.cases == 0
    assert any("not found in this source" in warning for warning in summary.warnings)
    assert any("says nothing about the biology" in warning for warning in summary.warnings)


def test_an_unreadable_case_count_is_an_error_not_a_zero(make_http):
    routes = gdc_routes()
    routes["api.gdc.cancer.gov/cases"] = json_response({"data": {"pagination": {}}})
    http, _ = make_http(routes)
    with pytest.raises(ValueError, match="case count could not be read"):
        cohort_summary(http, "TCGA-GBM")


def test_an_unreadable_file_count_warns_and_reports_zero(make_http):
    routes = gdc_routes()
    routes["api.gdc.cancer.gov/files"] = json_response({"data": {}})
    http, _ = make_http(routes)
    summary = cohort_summary(http, "TCGA-GBM")
    assert summary.open_star_counts_files == 0
    assert any("file count could not be read" in warning for warning in summary.warnings)


def test_a_facet_field_the_gdc_does_not_expose_is_skipped(make_http):
    routes = gdc_routes(mapping_fields=("disease_type",))
    http, _ = make_http(routes)
    summary = cohort_summary(http, "TCGA-GBM", facet_fields=("demographic.gender", "disease_type"))
    assert [facet.field for facet in summary.facets] == ["disease_type"]
    assert any("does not expose a case field named 'demographic.gender'" in w for w in summary.warnings)
    assert any("sample types are unknown" in w for w in summary.warnings)


def test_an_unreadable_mapping_warns_but_does_not_stop_the_summary(make_http):
    routes = gdc_routes()
    routes["api.gdc.cancer.gov/cases/_mapping"] = httpx.Response(500)
    http, _ = make_http(routes, retry=RetryPolicy(max_attempts=1))
    summary = cohort_summary(http, "TCGA-GBM")
    assert any("field mapping could not be read" in warning for warning in summary.warnings)
    assert len(summary.facets) == len(DEFAULT_FACET_FIELDS)


def test_a_facet_with_no_buckets_is_reported(make_http):
    http, _ = make_http(gdc_routes(facets={"disease_type": {}}))
    summary = cohort_summary(http, "TCGA-GBM", facet_fields=("disease_type",))
    assert summary.facets == []
    assert any("facet 'disease_type' returned no buckets" in warning for warning in summary.warnings)


def test_too_many_facet_fields_are_refused(make_http):
    http, router = make_http(gdc_routes())
    with pytest.raises(ValueError, match="at most 6 facet fields"):
        cohort_summary(http, "TCGA-GBM", facet_fields=[f"f{n}" for n in range(MAX_FACET_FIELDS + 1)])
    assert router.requests == []


def test_no_facet_fields_means_no_facet_calls(make_http):
    router = Router(gdc_routes())
    http, _ = make_http(router)
    summary = cohort_summary(http, "TCGA-GBM", facet_fields=())
    assert summary.facets == []
    assert "/cases/_mapping" not in router.targets
    assert any("sample types are unknown" in warning for warning in summary.warnings)


def test_a_missing_data_release_is_reported_as_incomplete_provenance(make_http):
    routes = gdc_routes(data_release="")
    http, _ = make_http(routes)
    summary = cohort_summary(http, "TCGA-GBM")
    assert summary.data_release == ""
    assert any("provenance is incomplete" in warning for warning in summary.warnings)


def test_bucket_counts_that_are_not_numbers_are_ignored(make_http):
    routes = gdc_routes()
    routes["api.gdc.cancer.gov/cases"] = lambda request: json_response(
        gdc_total(GBM_CASES)
        if not request.url.params.get("facets")
        else {
            "data": {
                "aggregations": {
                    "disease_type": {
                        "buckets": [
                            {"key": "Gliomas", "doc_count": True},
                            {"key": 7, "doc_count": 1},
                            {"key": "Other", "doc_count": 3},
                            "not a bucket",
                        ]
                    }
                }
            }
        }
    )
    http, _ = make_http(routes)
    summary = cohort_summary(http, "TCGA-GBM", facet_fields=("disease_type",))
    assert [facet.counts for facet in summary.facets] == [{"Other": 3}]
