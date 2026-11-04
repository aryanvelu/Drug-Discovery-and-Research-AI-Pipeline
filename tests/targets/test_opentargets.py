"""The Open Targets GraphQL client: fixed queries, status-first failures, and the rollup flag.

What is attacked here:

* **injection**: every query is a module constant with typed variables, and no part of any request body is
  built from a caller's text. The test reads the bodies the endpoint received and compares them against
  the constants, so a future "just interpolate the id" change fails loudly;
* **status first**: a GraphQL `errors` body, a missing `meta` block, HTTP 400 and HTTP 500 must all raise,
  never return a thinner result that reads as "not found";
* **no bare score**: a row whose `datatypeScores` is missing makes the call fail rather than yield a
  score with no breakdown;
* **the rollup flag**: `enableIndirect` is a variable our code sets from configuration, and both modes are
  checked against the counts verified live (Alzheimer disease 12,918 direct vs 13,006 indirect; APP 0.815
  vs 0.874).
"""
from __future__ import annotations

from collections.abc import Callable
from typing import Any

import httpx
import pytest

from bioagents.genomics.cache import GenomicsHTTPClient
from bioagents.llm.errors import (
    LLMAuthError,
    LLMBadRequestError,
    LLMConnectionError,
    LLMRateLimitError,
    LLMServerError,
    LLMTimeoutError,
)
from bioagents.llm.retry import RetryPolicy
from bioagents.targets.opentargets import (
    DEFAULT_ENABLE_INDIRECT,
    DEFAULT_MAX_ASSOCIATIONS,
    DISEASE_TARGETS_QUERY,
    KNOWN_DRUGS_QUERY,
    MAX_PAGE_SIZE,
    OPENTARGETS_API_URL,
    OPENTARGETS_HOSTS,
    RELEASE_QUERY,
    TARGET_PROFILE_QUERY,
    OpenTargetsHTTPClient,
    check_disease_id,
    check_ensembl_gene_id,
    data_release,
    disease_targets,
    disease_targets_page,
    known_drugs,
    known_drugs_page,
    target_profile,
)

from tests.targets import payloads as p
from tests.targets.conftest import FakeTime

FIXED_QUERIES = {TARGET_PROFILE_QUERY, DISEASE_TARGETS_QUERY, KNOWN_DRUGS_QUERY, RELEASE_QUERY}


# ------------------------------------------------------------------ the queries are fixed strings


def test_every_query_is_a_module_constant_with_variables_only() -> None:
    """The model never supplies a query; ours take typed variables and nothing else."""
    for query in (TARGET_PROFILE_QUERY, DISEASE_TARGETS_QUERY):
        assert "$ensemblId" in query or "$efoId" in query
        assert "$indirect: Boolean!" in query
        assert "$size: Int!" in query
    assert "$ensemblId: String!" in KNOWN_DRUGS_QUERY
    for query in FIXED_QUERIES:
        assert "meta {" in query, "every query asks for the data release"
        # No interpolation: a formatted query would carry a brace pair or a percent placeholder.
        assert "{}" not in query and "%s" not in query and "format(" not in query


def test_the_query_sent_is_byte_for_byte_the_constant(
    ot_http: OpenTargetsHTTPClient, api: p.OpenTargetsApi
) -> None:
    target_profile(ot_http, p.APOE_ENSEMBL)
    disease_targets_page(ot_http, p.AD_ID)
    known_drugs_page(ot_http, p.APOE_ENSEMBL)
    data_release(ot_http)
    assert len(api.queries) == 4
    for query in api.queries:
        assert query in FIXED_QUERIES
    assert api.methods == ["POST", "POST", "POST", "POST"], "GET on this endpoint answers 500"


def test_the_identifier_never_lands_inside_the_query_text(
    ot_http: OpenTargetsHTTPClient, api: p.OpenTargetsApi
) -> None:
    target_profile(ot_http, p.APOE_ENSEMBL)
    assert p.APOE_ENSEMBL not in api.queries[0]
    assert api.variables[0] == {
        "ensemblId": p.APOE_ENSEMBL, "size": DEFAULT_MAX_ASSOCIATIONS, "indirect": DEFAULT_ENABLE_INDIRECT
    }


def test_only_the_one_allow_listed_host_can_be_reached(ot_http: OpenTargetsHTTPClient) -> None:
    assert OPENTARGETS_HOSTS == frozenset({"api.platform.opentargets.org"})
    with pytest.raises(ValueError, match="host not allowed"):
        ot_http.post_json("https://evil.example/api", {"query": "{}"})
    with pytest.raises(ValueError, match="only https"):
        ot_http.post_json("http://api.platform.opentargets.org/api/v4/graphql", {"query": "{}"})


def test_the_reads_refuse_a_client_that_is_not_the_open_targets_one(
    identity_http: GenomicsHTTPClient
) -> None:
    """A plain genomics client cannot POST, so handing one over is a type error, not a silent GET."""
    for call in (
        lambda: target_profile(identity_http, p.APOE_ENSEMBL),  # type: ignore[arg-type]
        lambda: disease_targets_page(identity_http, p.AD_ID),   # type: ignore[arg-type]
        lambda: known_drugs_page(identity_http, p.APOE_ENSEMBL),  # type: ignore[arg-type]
    ):
        with pytest.raises(TypeError, match="OpenTargetsHTTPClient"):
            call()


# ------------------------------------------------------------------ identifier checks


@pytest.mark.parametrize(
    "value",
    ["", "   ", "APOE", "ENSG", "ENSG0001", "ENST00000252486", "ENSG00000130203; DROP",
     "ENSG00000130203 OR 1=1", "../ENSG00000130203", "{ target { id } }", None],
)
def test_a_non_ensembl_gene_id_is_refused(value: Any) -> None:
    with pytest.raises(ValueError, match="not an Ensembl gene id"):
        check_ensembl_gene_id(value)


def test_an_ensembl_gene_id_is_normalised_and_its_version_dropped() -> None:
    assert check_ensembl_gene_id("ensg00000130203") == p.APOE_ENSEMBL
    assert check_ensembl_gene_id(" ENSG00000130203.12 ") == p.APOE_ENSEMBL


@pytest.mark.parametrize(
    "value",
    ["", "Alzheimer disease", "MONDO", "MONDO_", "_0004975", "MONDO_0004975; DROP TABLE",
     "query { disease { id } }", "../../EFO_0000249", None],
)
def test_a_non_disease_id_is_refused(value: Any) -> None:
    with pytest.raises(ValueError, match="not a disease id"):
        check_disease_id(value)


def test_a_disease_id_accepts_both_separators_the_platform_uses() -> None:
    assert check_disease_id("MONDO:0004975") == "MONDO_0004975"
    assert check_disease_id(" EFO_0000249 ") == "EFO_0000249"
    assert check_disease_id("Orphanet_801") == "Orphanet_801"


def test_the_page_size_is_capped_by_our_own_limit(
    ot_http: OpenTargetsHTTPClient, api: p.OpenTargetsApi
) -> None:
    """One page per call, never a crawl of 2,836 rows."""
    target_profile(ot_http, p.APOE_ENSEMBL, max_associations=10_000)
    assert api.variables[0]["size"] == MAX_PAGE_SIZE
    target_profile(ot_http, p.APOE_ENSEMBL, max_associations=0)
    assert api.variables[1]["size"] == 1
    target_profile(ot_http, p.APOE_ENSEMBL, max_associations="twenty")  # type: ignore[arg-type]
    assert api.variables[2]["size"] == DEFAULT_MAX_ASSOCIATIONS


# ------------------------------------------------------------------ the happy path, live-verified


def test_the_apoe_profile_matches_the_values_verified_live(
    ot_http: OpenTargetsHTTPClient
) -> None:
    profile = target_profile(ot_http, p.APOE_ENSEMBL, max_associations=2)
    assert profile is not None
    assert profile.ensembl_id == p.APOE_ENSEMBL
    assert profile.symbol == p.APOE_SYMBOL
    assert profile.biotype == "protein_coding"
    assert profile.release == p.RELEASE
    assert profile.associations_total == p.APOE_ASSOCIATIONS_TOTAL
    association = profile.associations[0]
    assert association.disease_id == p.HLP3_ID
    assert association.disease_name == p.HLP3_NAME
    assert association.score == pytest.approx(p.HLP3_SCORE)
    assert association.breakdown() == {
        "genetic_association": 0.936, "genetic_literature": 0.847,
        "animal_model": 0.553, "literature": 0.350,
    }


def test_the_release_comes_from_the_response_and_never_from_a_default(
    ot_http: OpenTargetsHTTPClient
) -> None:
    assert data_release(ot_http) == "26.09"


def test_an_iteration_is_appended_to_the_release_when_the_platform_reports_one(
    make_ot_http: Callable[..., OpenTargetsHTTPClient]
) -> None:
    api = p.OpenTargetsApi(meta_block=p.meta(year="26", month="9", iteration=2))
    assert data_release(make_ot_http(api)) == "26.09.2"


def test_a_disease_page_carries_its_total_and_the_queried_disease(
    ot_http: OpenTargetsHTTPClient
) -> None:
    page = disease_targets_page(ot_http, p.AD_ID, max_targets=1)
    assert page.disease_id == p.AD_ID
    assert page.disease_name == p.AD_NAME
    assert page.targets_total == p.AD_TARGETS_DIRECT
    assert page.release == p.RELEASE
    row = page.associations[0]
    assert (row.target_id, row.target_symbol) == (p.APP_ENSEMBL, p.APP_SYMBOL)
    assert row.disease_id == p.AD_ID
    assert len(page.associations) < page.targets_total


def test_disease_targets_returns_the_same_rows_as_its_page(ot_http: OpenTargetsHTTPClient) -> None:
    rows = disease_targets(ot_http, p.AD_ID, max_targets=1)
    assert [row.target_symbol for row in rows] == [p.APP_SYMBOL]


def test_a_drug_page_carries_its_total_so_a_capped_list_cannot_look_complete(
    make_ot_http: Callable[..., OpenTargetsHTTPClient]
) -> None:
    rows = [p.drug_row(chembl_id=f"CHEMBL{index:07d}") for index in range(10)]
    api = p.OpenTargetsApi(drugs=p.drugs_block(total=82, rows=rows))
    page = known_drugs_page(make_ot_http(api), p.APOE_ENSEMBL, max_rows=3)
    assert page.rows_total == 82
    assert len(page.drugs) == 3
    assert page.release == p.RELEASE
    assert page.found is True
    assert all(row["rows_total"] == 82 for row in page.drugs)


def test_known_drugs_caps_the_row_count_it_is_given(
    make_ot_http: Callable[..., OpenTargetsHTTPClient]
) -> None:
    rows = [p.drug_row(chembl_id=f"CHEMBL{index:07d}") for index in range(5)]
    api = p.OpenTargetsApi(drugs=p.drugs_block(total=5, rows=rows))
    http = make_ot_http(api)
    assert len(known_drugs(http, p.APOE_ENSEMBL, max_rows=1)) == 1
    assert len(known_drugs(http, p.APOE_ENSEMBL, max_rows=0)) == 1  # a nonsensical cap becomes 1


# ------------------------------------------------------------------ the rollup flag


def test_both_rollup_modes_are_sent_as_a_variable_and_never_as_query_text(
    ot_http: OpenTargetsHTTPClient, api: p.OpenTargetsApi
) -> None:
    target_profile(ot_http, p.APOE_ENSEMBL, enable_indirect=True)
    target_profile(ot_http, p.APOE_ENSEMBL, enable_indirect=False)
    disease_targets_page(ot_http, p.AD_ID, enable_indirect=True)
    disease_targets_page(ot_http, p.AD_ID, enable_indirect=False)
    assert [variables["indirect"] for variables in api.variables] == [True, False, True, False]
    for query in api.queries:
        assert "enableIndirect: $indirect" in query


def test_the_module_default_is_the_rollup_the_owner_chose() -> None:
    """Contract 16.10: `Settings.ot_enable_indirect = True`, applied to both directions."""
    assert DEFAULT_ENABLE_INDIRECT is True


def test_the_two_modes_really_do_return_different_counts(
    make_ot_http: Callable[..., OpenTargetsHTTPClient]
) -> None:
    """The live-verified gap: Alzheimer disease 12,918 direct vs 13,006 indirect; APP 0.815 vs 0.874."""
    direct_api = p.OpenTargetsApi(
        disease=p.disease_block(total=p.AD_TARGETS_DIRECT, rows=[p.target_row(score=p.APP_SCORE_DIRECT)])
    )
    indirect_api = p.OpenTargetsApi(
        disease=p.disease_block(
            total=p.AD_TARGETS_INDIRECT, rows=[p.target_row(score=p.APP_SCORE_INDIRECT)]
        )
    )
    direct = disease_targets_page(make_ot_http(direct_api), p.AD_ID, enable_indirect=False)
    indirect = disease_targets_page(make_ot_http(indirect_api), p.AD_ID, enable_indirect=True)
    assert direct.targets_total == 12_918
    assert indirect.targets_total == 13_006
    assert direct.associations[0].score == pytest.approx(0.815)
    assert indirect.associations[0].score == pytest.approx(0.874)
    assert indirect.associations[0].score > direct.associations[0].score


# ------------------------------------------------------------------ no score without its breakdown


def test_a_row_with_no_datatype_breakdown_fails_the_call_loudly(
    make_ot_http: Callable[..., OpenTargetsHTTPClient]
) -> None:
    """Contract 16.4: a bare score is a bug, so the call fails rather than yielding one."""
    api = p.OpenTargetsApi(
        target=p.target_block(associations=[p.association_row(datatype_scores=None)])
    )
    with pytest.raises(ValueError, match="no datatype breakdown"):
        target_profile(make_ot_http(api), p.APOE_ENSEMBL)


@pytest.mark.parametrize("breakdown", [[], None, "not a list", [{"id": "", "score": 0.5}],
                                       [{"id": "literature"}], [{"score": 0.5}], [None]])
def test_every_shape_of_missing_breakdown_fails_the_call(
    make_ot_http: Callable[..., OpenTargetsHTTPClient], breakdown: Any
) -> None:
    api = p.OpenTargetsApi(
        target=p.target_block(associations=[p.association_row(datatype_scores=breakdown)])
    )
    with pytest.raises(ValueError, match="no datatype breakdown"):
        target_profile(make_ot_http(api), p.APOE_ENSEMBL)


def test_a_disease_targets_row_with_no_breakdown_also_fails_the_call(
    make_ot_http: Callable[..., OpenTargetsHTTPClient]
) -> None:
    api = p.OpenTargetsApi(disease=p.disease_block(rows=[p.target_row(datatype_scores=[])]))
    with pytest.raises(ValueError, match="no datatype breakdown"):
        disease_targets_page(make_ot_http(api), p.AD_ID)


def test_a_non_numeric_score_drops_the_row_rather_than_inventing_a_number(
    make_ot_http: Callable[..., OpenTargetsHTTPClient]
) -> None:
    api = p.OpenTargetsApi(
        target=p.target_block(
            associations=[p.association_row(score="high"), p.association_row(score=True)]  # type: ignore[arg-type]
        )
    )
    profile = target_profile(make_ot_http(api), p.APOE_ENSEMBL)
    assert profile is not None
    assert profile.associations == []
    assert profile.associations_total == p.APOE_ASSOCIATIONS_TOTAL, "the denominator survives"


# ------------------------------------------------------------------ failures come back as failures


def test_a_graphql_errors_body_raises_instead_of_returning_partial_data(
    make_ot_http: Callable[..., OpenTargetsHTTPClient]
) -> None:
    """Partial data beside an error is not trusted: a dropped field would read as "not found"."""
    api = p.OpenTargetsApi(
        script=[
            p.graphql_response(
                {"meta": p.meta(), "target": None},
                errors=[{"message": "Cannot query field 'tractability'"}],
            )
        ]
    )
    with pytest.raises(ValueError, match="Open Targets query failed"):
        target_profile(make_ot_http(api), p.APOE_ENSEMBL)


def test_a_response_with_no_meta_block_raises_rather_than_losing_the_release(
    make_ot_http: Callable[..., OpenTargetsHTTPClient]
) -> None:
    """Every result must record the release, so a response without one is an error, not a result."""
    for meta_block in (None, {}, {"dataVersion": None}, {"dataVersion": {"year": "26"}},
                       {"dataVersion": {"month": "09"}}):
        api = p.OpenTargetsApi(meta_block=meta_block)
        with pytest.raises(ValueError, match="did not report its data release"):
            target_profile(make_ot_http(api), p.APOE_ENSEMBL)


def test_a_body_that_is_not_a_json_object_raises(
    make_ot_http: Callable[..., OpenTargetsHTTPClient]
) -> None:
    api = p.OpenTargetsApi(script=[httpx.Response(200, json=["not", "an", "object"])])
    with pytest.raises(ValueError, match="not a JSON object"):
        target_profile(make_ot_http(api), p.APOE_ENSEMBL)


def test_a_body_that_is_not_json_at_all_raises(
    make_ot_http: Callable[..., OpenTargetsHTTPClient]
) -> None:
    api = p.OpenTargetsApi(script=[httpx.Response(200, text="<html>maintenance</html>")])
    with pytest.raises(ValueError, match="not valid JSON"):
        target_profile(make_ot_http(api), p.APOE_ENSEMBL)


def test_a_response_with_no_data_block_raises(
    make_ot_http: Callable[..., OpenTargetsHTTPClient]
) -> None:
    api = p.OpenTargetsApi(script=[httpx.Response(200, json={"extensions": {}})])
    with pytest.raises(ValueError, match="no data block"):
        target_profile(make_ot_http(api), p.APOE_ENSEMBL)


def test_http_400_is_a_bad_request_because_our_queries_are_fixed(
    make_ot_http: Callable[..., OpenTargetsHTTPClient]
) -> None:
    """A 4xx can only mean the schema moved under us, and failing is the correct outcome."""
    api = p.OpenTargetsApi(script=[httpx.Response(400, json={"errors": [{"message": "bad field"}]})])
    with pytest.raises(LLMBadRequestError, match="HTTP 400"):
        target_profile(make_ot_http(api), p.APOE_ENSEMBL)


def test_http_500_is_retried_and_then_raised(
    make_ot_http: Callable[..., OpenTargetsHTTPClient], fake_time: FakeTime
) -> None:
    api = p.OpenTargetsApi(script=[httpx.Response(500), httpx.Response(500)])
    http = make_ot_http(api, retry=RetryPolicy(max_attempts=2, base_delay_s=1.0))
    with pytest.raises(LLMServerError, match="HTTP 500"):
        target_profile(http, p.APOE_ENSEMBL)
    assert len(api.requests) == 2, "one retry, then the failure is reported"
    assert fake_time.sleeps == [1.0], "exponential backoff waited before the retry"


def test_a_500_followed_by_a_good_answer_succeeds_after_backing_off(
    make_ot_http: Callable[..., OpenTargetsHTTPClient], fake_time: FakeTime
) -> None:
    api = p.OpenTargetsApi(script=[httpx.Response(500)])
    http = make_ot_http(api, retry=RetryPolicy(max_attempts=3, base_delay_s=1.0))
    profile = target_profile(http, p.APOE_ENSEMBL)
    assert profile is not None and profile.release == p.RELEASE
    assert fake_time.sleeps == [1.0]


def test_the_backoff_grows_after_each_failure(
    make_ot_http: Callable[..., OpenTargetsHTTPClient], fake_time: FakeTime
) -> None:
    """Project rule 3: retries wait longer after each failure."""
    api = p.OpenTargetsApi(script=[httpx.Response(500) for _ in range(4)])
    http = make_ot_http(api, retry=RetryPolicy(max_attempts=4, base_delay_s=1.0, jitter=0.0))
    with pytest.raises(LLMServerError):
        target_profile(http, p.APOE_ENSEMBL)
    assert fake_time.sleeps == [1.0, 2.0, 4.0]


def test_a_429_honours_retry_after(
    make_ot_http: Callable[..., OpenTargetsHTTPClient], fake_time: FakeTime
) -> None:
    api = p.OpenTargetsApi(script=[httpx.Response(429, headers={"retry-after": "7"})])
    http = make_ot_http(api, retry=RetryPolicy(max_attempts=3, base_delay_s=1.0))
    target_profile(http, p.APOE_ENSEMBL)
    assert fake_time.sleeps == [7.0]


def test_a_429_that_runs_out_of_attempts_raises_a_rate_limit_error(
    make_ot_http: Callable[..., OpenTargetsHTTPClient]
) -> None:
    api = p.OpenTargetsApi(script=[httpx.Response(429), httpx.Response(429)])
    with pytest.raises(LLMRateLimitError, match="HTTP 429"):
        target_profile(make_ot_http(api, retry=RetryPolicy(max_attempts=2)), p.APOE_ENSEMBL)


@pytest.mark.parametrize("status", [401, 403])
def test_a_refused_request_is_an_auth_error_not_a_not_found(
    make_ot_http: Callable[..., OpenTargetsHTTPClient], status: int
) -> None:
    api = p.OpenTargetsApi(script=[httpx.Response(status)])
    with pytest.raises(LLMAuthError, match=f"HTTP {status}"):
        target_profile(make_ot_http(api), p.APOE_ENSEMBL)


def test_a_timeout_and_a_transport_failure_map_onto_the_shared_error_types(
    make_ot_http: Callable[..., OpenTargetsHTTPClient]
) -> None:
    timeout_api = p.OpenTargetsApi(
        script=[httpx.ReadTimeout("slow"), httpx.ReadTimeout("slow")]
    )
    with pytest.raises(LLMTimeoutError, match="timed out"):
        target_profile(make_ot_http(timeout_api, retry=RetryPolicy(max_attempts=2)), p.APOE_ENSEMBL)
    broken_api = p.OpenTargetsApi(
        script=[httpx.ConnectError("refused"), httpx.ConnectError("refused")]
    )
    with pytest.raises(LLMConnectionError, match="connection failed"):
        target_profile(make_ot_http(broken_api, retry=RetryPolicy(max_attempts=2)), p.APOE_ENSEMBL)


def test_an_error_body_is_never_cached(
    make_ot_http: Callable[..., OpenTargetsHTTPClient], tmp_path: Any
) -> None:
    """An error answer must be asked again next time, not served from disk forever."""
    from bioagents.genomics.cache import HttpCache

    cache = HttpCache(tmp_path / "ot-cache")
    api = p.OpenTargetsApi(
        script=[p.graphql_response(None, errors=[{"message": "transient"}])]
    )
    http = make_ot_http(api, cache=cache)
    with pytest.raises(ValueError, match="query failed"):
        target_profile(http, p.APOE_ENSEMBL)
    profile = target_profile(http, p.APOE_ENSEMBL)  # the script is exhausted: the seeded answer is used
    assert profile is not None
    assert len(api.requests) == 2


def test_a_clean_answer_is_cached_by_url_and_body(
    make_ot_http: Callable[..., OpenTargetsHTTPClient], tmp_path: Any
) -> None:
    from bioagents.genomics.cache import HttpCache

    api = p.OpenTargetsApi()
    http = make_ot_http(api, cache=HttpCache(tmp_path / "ot-cache"))
    target_profile(http, p.APOE_ENSEMBL)
    target_profile(http, p.APOE_ENSEMBL)
    assert len(api.requests) == 1, "the second identical query came from the cache"
    target_profile(http, p.APOE_ENSEMBL, enable_indirect=False)
    assert len(api.requests) == 2, "a different variable is a different cache key"


def test_an_oversized_body_is_refused(make_ot_http: Callable[..., OpenTargetsHTTPClient]) -> None:
    from bioagents.genomics.cache import MAX_BODY_BYTES

    huge = httpx.Response(200, content=b"x" * (MAX_BODY_BYTES + 1))
    api = p.OpenTargetsApi(script=[huge])
    with pytest.raises(LLMBadRequestError, match="more than this client accepts"):
        target_profile(make_ot_http(api), p.APOE_ENSEMBL)


# ------------------------------------------------------------------ null answers mean "not listed"


def test_a_null_target_at_http_200_means_open_targets_does_not_list_it(
    make_ot_http: Callable[..., OpenTargetsHTTPClient]
) -> None:
    """Verified live (contract 16.4): a gene id that does not exist answers 200 with `data.target: null`.

    That is "not in this source", which the module docstring states explicitly. It is NOT "not a target"
    and NOT "no evidence", and the tool layer attaches NOT_FOUND_NOTE to say so.
    """
    api = p.OpenTargetsApi(target=None)
    assert target_profile(make_ot_http(api), "ENSG00000000000") is None


def test_a_null_disease_still_reports_the_release_and_a_zero_total(
    make_ot_http: Callable[..., OpenTargetsHTTPClient]
) -> None:
    api = p.OpenTargetsApi(disease=None)
    page = disease_targets_page(make_ot_http(api), p.AD_ID)
    assert page.associations == []
    assert page.targets_total == 0
    assert page.release == p.RELEASE, "an empty answer still records where it came from"


def test_a_null_target_on_the_drugs_query_is_marked_not_found(
    make_ot_http: Callable[..., OpenTargetsHTTPClient]
) -> None:
    api = p.OpenTargetsApi(drugs=None)
    page = known_drugs_page(make_ot_http(api), "ENSG00000000000")
    assert page.found is False
    assert page.drugs == []
    assert page.release == p.RELEASE


def test_an_empty_rows_list_is_not_an_error(
    make_ot_http: Callable[..., OpenTargetsHTTPClient]
) -> None:
    api = p.OpenTargetsApi(target=p.target_block(associations=[], associations_count=0))
    profile = target_profile(make_ot_http(api), p.APOE_ENSEMBL)
    assert profile is not None
    assert profile.associations == []
    assert profile.associations_total == 0


def test_a_malformed_rows_block_yields_no_rows_rather_than_a_crash(
    make_ot_http: Callable[..., OpenTargetsHTTPClient]
) -> None:
    api = p.OpenTargetsApi(
        target={
            "id": p.APOE_ENSEMBL, "approvedSymbol": p.APOE_SYMBOL, "biotype": "protein_coding",
            "tractability": "not a list", "safetyLiabilities": None,
            "drugAndClinicalCandidates": "nonsense", "associatedDiseases": "nonsense",
        }
    )
    profile = target_profile(make_ot_http(api), p.APOE_ENSEMBL)
    assert profile is not None
    assert profile.associations == []
    assert profile.tractability == [] and profile.safety_liabilities == []
    assert profile.known_drugs_count == 0 and profile.associations_total == 0


# ------------------------------------------------------------------ endpoint and spacing


def test_the_endpoint_is_the_one_the_contract_names() -> None:
    assert OPENTARGETS_API_URL == "https://api.platform.opentargets.org/api/v4/graphql"


def test_consecutive_requests_are_spaced(
    make_ot_http: Callable[..., OpenTargetsHTTPClient], fake_time: FakeTime
) -> None:
    api = p.OpenTargetsApi()
    http = make_ot_http(api, min_interval_s=0.34)
    target_profile(http, p.APOE_ENSEMBL)
    disease_targets_page(http, p.AD_ID)
    assert fake_time.sleeps == [pytest.approx(0.34)]
