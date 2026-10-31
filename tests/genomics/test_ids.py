"""Gene identity: HGNC first, each source's own symbol, and GTEx's versioned GENCODE id (contract 13.1, 13.3).

The traps here are the ones the research recorded live: HGNC `fetch/symbol/GBA` finds nothing while
`search/prev_symbol/GBA` finds `GBA1` (HGNC:4177); GTEx and the GDC still call that gene `GBA` while GEO
uses the approved symbol; and a GTEx gene lookup needs the versioned GENCODE id of that dataset, because
the wrong version returns an empty `data` list with no error, which must never be read as "not expressed".
"""
from __future__ import annotations

import httpx
import pytest

from bioagents.genomics.ids import (
    DEFAULT_GTEX_DATASET,
    GTEX_DATASETS,
    GeneIdentity,
    cross_check_ids,
    gtex_dataset_gencode_version,
    gtex_gencode_id,
    gtex_response_data,
    resolve_gene_identity,
    search_terms,
    source_symbol,
)
from bioagents.llm.errors import LLMServerError
from bioagents.llm.retry import RetryPolicy
from tests.genomics.helpers import (
    GBA1_ENSEMBL,
    GBA1_GENCODE_V26,
    GBA1_GENCODE_V39,
    Router,
    hgnc_docs,
    hgnc_gene,
    json_response,
    text_response,
)

EMPTY = json_response(hgnc_docs())


def hgnc_routes(**overrides):
    """HGNC routes that find nothing by default, so each test only says what its gene answers."""
    routes = {
        "rest.genenames.org/fetch/hgnc_id": EMPTY,
        "rest.genenames.org/fetch/ensembl_gene_id": EMPTY,
        "rest.genenames.org/fetch/symbol": EMPTY,
        "rest.genenames.org/search/prev_symbol": EMPTY,
        "rest.genenames.org/search/alias_symbol": EMPTY,
    }
    for key, value in overrides.items():
        routes[f"rest.genenames.org/{key.replace('__', '/')}"] = value
    return routes


# ----------------------------------------------------------------- the GBA1 rename trap (13.1, 13.3)


def test_gba1_resolves_through_the_previous_symbol_route(make_http):
    """"GBA" is not an approved symbol: HGNC answers only through search/prev_symbol."""
    router = Router(
        hgnc_routes(
            search__prev_symbol=json_response(hgnc_docs({"hgnc_id": "HGNC:4177", "symbol": "GBA1"})),
            fetch__hgnc_id=json_response(hgnc_docs(hgnc_gene())),
        )
    )
    http, _ = make_http(router)
    identity = resolve_gene_identity(http, "GBA")

    assert identity is not None
    assert identity.hgnc_id == "HGNC:4177"
    assert identity.symbol == "GBA1"
    assert identity.ensembl_id == GBA1_ENSEMBL
    assert identity.prev_symbols == ["GBA"]
    assert router.targets == [
        "rest.genenames.org/fetch/symbol/GBA",  # tried first, finds nothing
        "rest.genenames.org/search/prev_symbol/GBA",
        "rest.genenames.org/fetch/hgnc_id/HGNC:4177",
    ]


def test_each_source_keeps_its_own_symbol_for_gba1(make_http):
    http, _ = make_http(hgnc_routes(fetch__symbol=json_response(hgnc_docs(hgnc_gene()))))
    identity = resolve_gene_identity(http, "GBA1")
    assert source_symbol(identity, "gtex") == "GBA"
    assert source_symbol(identity, "gdc") == "GBA"
    assert source_symbol(identity, "geo") == "GBA1"


def test_a_gene_with_no_override_uses_the_approved_symbol_everywhere(make_http):
    doc = hgnc_gene(symbol="APOE", hgnc_id="HGNC:613", ensembl_id="ENSG00000130203", prev_symbol=(), alias_symbol=("ApoE",))
    http, _ = make_http(hgnc_routes(fetch__symbol=json_response(hgnc_docs(doc))))
    identity = resolve_gene_identity(http, "APOE")
    assert [source_symbol(identity, source) for source in ("gtex", "gdc", "geo")] == ["APOE"] * 3


def test_source_symbol_refuses_an_unknown_source():
    identity = GeneIdentity(hgnc_id="HGNC:613", symbol="APOE", ensembl_id="ENSG00000130203")
    with pytest.raises(ValueError, match="unknown source"):
        source_symbol(identity, "arrayexpress")  # type: ignore[arg-type]


def test_search_terms_cover_renamed_genes(make_http):
    http, _ = make_http(hgnc_routes(fetch__symbol=json_response(hgnc_docs(hgnc_gene()))))
    identity = resolve_gene_identity(http, "GBA1")
    assert search_terms(identity) == ["GBA1", "GBA", "glucocerebrosidase"]


def test_search_terms_de_duplicate_and_drop_blanks():
    identity = GeneIdentity(
        hgnc_id="HGNC:1", symbol="X", ensembl_id="", prev_symbols=["X", "", "Y"], aliases=["Y", "Z"]
    )
    assert search_terms(identity) == ["X", "Y", "Z"]


# ---------------------------------------------------------------------------- the resolution order


def test_an_approved_symbol_costs_one_call(make_http):
    router = Router(hgnc_routes(fetch__symbol=json_response(hgnc_docs(hgnc_gene()))))
    http, _ = make_http(router)
    assert resolve_gene_identity(http, "GBA1").symbol == "GBA1"
    assert router.targets == ["rest.genenames.org/fetch/symbol/GBA1"]


def test_an_hgnc_id_is_looked_up_by_id_first(make_http):
    router = Router(hgnc_routes(fetch__hgnc_id=json_response(hgnc_docs(hgnc_gene()))))
    http, _ = make_http(router)
    assert resolve_gene_identity(http, "hgnc:4177").hgnc_id == "HGNC:4177"
    assert router.targets == ["rest.genenames.org/fetch/hgnc_id/HGNC:4177"]
    assert router.requests[0].url.raw_path.endswith(b"/fetch/hgnc_id/HGNC%3A4177")  # the colon is escaped


def test_a_versioned_ensembl_id_is_stripped_before_the_lookup(make_http):
    router = Router(hgnc_routes(fetch__ensembl_gene_id=json_response(hgnc_docs(hgnc_gene()))))
    http, _ = make_http(router)
    assert resolve_gene_identity(http, "ENSG00000177628.16").symbol == "GBA1"
    assert router.targets == [f"rest.genenames.org/fetch/ensembl_gene_id/{GBA1_ENSEMBL}"]


def test_an_alias_is_the_last_route_tried(make_http):
    router = Router(
        hgnc_routes(
            search__alias_symbol=json_response(hgnc_docs({"hgnc_id": "HGNC:4177", "symbol": "GBA1"})),
            fetch__hgnc_id=json_response(hgnc_docs(hgnc_gene())),
        )
    )
    http, _ = make_http(router)
    assert resolve_gene_identity(http, "glucocerebrosidase").symbol == "GBA1"
    assert router.targets[:3] == [
        "rest.genenames.org/fetch/symbol/glucocerebrosidase",
        "rest.genenames.org/search/prev_symbol/glucocerebrosidase",
        "rest.genenames.org/search/alias_symbol/glucocerebrosidase",
    ]


def test_nothing_found_in_hgnc_is_not_an_error(make_http):
    http, _ = make_http(hgnc_routes())
    assert resolve_gene_identity(http, "NOTAGENE") is None


def test_a_term_matching_two_genes_is_treated_as_unknown(make_http):
    """Guessing between two genes would attach evidence to the wrong one."""
    two = json_response(hgnc_docs(hgnc_gene(), hgnc_gene(symbol="GBAP1", hgnc_id="HGNC:4178")))
    http, _ = make_http(hgnc_routes(fetch__symbol=two))
    assert resolve_gene_identity(http, "GBA1") is None


def test_a_search_matching_two_genes_is_treated_as_unknown(make_http):
    two = json_response(
        hgnc_docs({"hgnc_id": "HGNC:4177", "symbol": "GBA1"}, {"hgnc_id": "HGNC:9999", "symbol": "OTHER"})
    )
    http, _ = make_http(hgnc_routes(search__prev_symbol=two))
    assert resolve_gene_identity(http, "GBA") is None


def test_a_document_without_an_hgnc_id_or_symbol_is_not_a_gene(make_http):
    http, _ = make_http(hgnc_routes(fetch__symbol=json_response(hgnc_docs({"ensembl_gene_id": "ENSG1"}))))
    assert resolve_gene_identity(http, "GBA1") is None


@pytest.mark.parametrize(
    "payload",
    [
        {"response": {"docs": "not a list"}},
        {"response": "not an object"},
        ["not", "an", "object"],
        {},
    ],
)
def test_an_unexpected_hgnc_shape_is_not_a_gene(make_http, payload):
    http, _ = make_http(hgnc_routes(fetch__symbol=json_response(payload)))
    assert resolve_gene_identity(http, "GBA1") is None


def test_a_gene_with_no_ensembl_id_resolves_with_an_empty_one(make_http):
    doc = hgnc_gene(ensembl_id=None)
    http, _ = make_http(hgnc_routes(fetch__symbol=json_response(hgnc_docs(doc))))
    assert resolve_gene_identity(http, "GBA1").ensembl_id == ""


def test_a_string_prev_symbol_field_is_accepted(make_http):
    doc = hgnc_gene(prev_symbol="GBA", alias_symbol=3)
    http, _ = make_http(hgnc_routes(fetch__symbol=json_response(hgnc_docs(doc))))
    identity = resolve_gene_identity(http, "GBA1")
    assert identity.prev_symbols == ["GBA"]
    assert identity.aliases == []


def test_hgnc_is_asked_for_json(make_http):
    router = Router(hgnc_routes(fetch__symbol=json_response(hgnc_docs(hgnc_gene()))))
    http, _ = make_http(router)
    resolve_gene_identity(http, "GBA1")
    assert router.requests[0].headers["accept"] == "application/json"


# ------------------------------------------------------------------- hostile and empty gene terms


@pytest.mark.parametrize(
    "term",
    [
        "",
        "   ",
        "A" * 65,
        "GBA1; DROP TABLE genes",
        "../../etc/passwd",
        "GBA1 OR 1=1",
        "<script>alert(1)</script>",
        "GBA1\x00",
        "symbol GBA1",
        None,
        7,
        ["GBA1"],
    ],
)
def test_an_unusable_term_makes_no_request_at_all(make_http, term):
    http, router = make_http(hgnc_routes())
    assert resolve_gene_identity(http, term) is None
    assert router.requests == []


def test_surrounding_whitespace_is_stripped_from_a_term(make_http):
    router = Router(hgnc_routes(fetch__symbol=json_response(hgnc_docs(hgnc_gene()))))
    http, _ = make_http(router)
    assert resolve_gene_identity(http, " GBA1\n").symbol == "GBA1"
    assert router.targets == ["rest.genenames.org/fetch/symbol/GBA1"]


def test_an_hgnc_failure_without_a_dossier_is_raised_not_swallowed(make_http):
    http, _ = make_http({"rest.genenames.org": httpx.Response(503)}, retry=RetryPolicy(max_attempts=1))
    with pytest.raises(LLMServerError):
        resolve_gene_identity(http, "GBA1")


def test_a_malformed_hgnc_body_without_a_dossier_is_raised(make_http):
    http, _ = make_http({"rest.genenames.org": text_response("<html>oops</html>")})
    with pytest.raises(ValueError, match="not valid JSON"):
        resolve_gene_identity(http, "GBA1")


# --------------------------------------------------------- GTEx versioned GENCODE ids (13.1, 13.3)


def test_the_dataset_to_gencode_table_matches_the_verified_releases():
    assert GTEX_DATASETS == {"gtex_v8": "v26", "gtex_v10": "v39", "gtex_v11": "v47"}
    assert DEFAULT_GTEX_DATASET == "gtex_v10"
    assert gtex_dataset_gencode_version("gtex_v8") == "v26"


def test_an_unknown_gtex_dataset_is_refused():
    with pytest.raises(ValueError, match="unknown GTEx dataset"):
        gtex_dataset_gencode_version("gtex_v9")


def test_the_versioned_id_comes_from_the_dataset_release(make_http):
    """13.3: geneId=ENSG00000177628 with gencodeVersion=v26 answers ENSG00000177628.15."""
    router = Router(
        {
            "gtexportal.org/api/v2/reference/gene": json_response(
                {"data": [{"gencodeId": GBA1_GENCODE_V26, "geneSymbol": "GBA"}]}
            )
        }
    )
    http, _ = make_http(router)
    assert gtex_gencode_id(http, GBA1_ENSEMBL, "gtex_v8") == GBA1_GENCODE_V26
    sent = router.params[0]
    assert sent["geneId"] == GBA1_ENSEMBL
    assert sent["gencodeVersion"] == "v26"
    assert "genomeBuild" not in sent


def test_a_version_in_the_ensembl_id_is_ignored_in_favour_of_the_dataset(make_http):
    router = Router(
        {"gtexportal.org": json_response({"data": [{"gencodeId": GBA1_GENCODE_V39, "geneSymbol": "GBA"}]})}
    )
    http, _ = make_http(router)
    assert gtex_gencode_id(http, "ensg00000177628.15", "gtex_v10") == GBA1_GENCODE_V39
    assert router.params[0]["gencodeVersion"] == "v39"


def test_a_gene_the_release_does_not_list_is_not_found_not_unexpressed(make_http):
    http, _ = make_http({"gtexportal.org": json_response({"data": []})})
    assert gtex_gencode_id(http, GBA1_ENSEMBL, "gtex_v8") is None


def test_an_entry_for_another_gene_is_not_accepted(make_http):
    http, _ = make_http(
        {"gtexportal.org": json_response({"data": [{"gencodeId": "ENSG00000130203.10"}]})}
    )
    assert gtex_gencode_id(http, GBA1_ENSEMBL, "gtex_v8") is None


@pytest.mark.parametrize("ensembl_id", ["", "   ", "GBA1", "ENSG", "ENSGABCDEF", "ENS00000177628", None])
def test_an_unversioned_or_unusable_ensembl_id_is_refused_rather_than_silently_empty(make_http, ensembl_id):
    """An id GTEx cannot resolve returns an empty `data` list with no error, so refuse before asking."""
    http, router = make_http({"gtexportal.org": json_response({"data": []})})
    with pytest.raises(ValueError, match="ensembl_id must look like"):
        gtex_gencode_id(http, ensembl_id, "gtex_v8")
    assert router.requests == []


def test_an_unknown_dataset_is_refused_before_any_request(make_http):
    http, router = make_http({"gtexportal.org": json_response({"data": []})})
    with pytest.raises(ValueError, match="unknown GTEx dataset"):
        gtex_gencode_id(http, GBA1_ENSEMBL, "gtex_v99")
    assert router.requests == []


@pytest.mark.parametrize(
    "payload, expected",
    [
        ({"data": [{"a": 1}]}, [{"a": 1}]),
        ([{"a": 1}], [{"a": 1}]),
        ({"data": None}, []),
        ({}, []),
        ("nonsense", []),
        ({"data": [1, "two", {"a": 1}]}, [{"a": 1}]),
    ],
)
def test_gtex_response_data_tolerates_odd_shapes(payload, expected):
    assert gtex_response_data(payload) == expected


# --------------------------------------------------------------- MyGene.info is a cross-check only


def test_the_cross_check_reports_a_different_hgnc_id(make_http):
    identity = GeneIdentity(hgnc_id="HGNC:4177", symbol="GBA1", ensembl_id=GBA1_ENSEMBL)
    http, _ = make_http(
        {"mygene.info": json_response({"hits": [{"HGNC": "9999", "ensembl": {"gene": GBA1_ENSEMBL}}]})}
    )
    notes = cross_check_ids(http, identity)
    assert any("MyGene.info reports HGNC:9999 where HGNC reports HGNC:4177" in note for note in notes)


def test_the_cross_check_reports_the_second_ensembl_id_the_research_found(make_http):
    identity = GeneIdentity(hgnc_id="HGNC:4177", symbol="GBA1", ensembl_id=GBA1_ENSEMBL)
    http, _ = make_http(
        {
            "mygene.info": json_response(
                {"hits": [{"HGNC": "4177", "ensembl": [{"gene": GBA1_ENSEMBL}, {"gene": "ENSG00000262446"}]}]}
            )
        }
    )
    [note] = cross_check_ids(http, identity)
    assert "ENSG00000262446" in note


def test_the_cross_check_reports_a_disagreeing_ensembl_id(make_http):
    identity = GeneIdentity(hgnc_id="HGNC:4177", symbol="GBA1", ensembl_id=GBA1_ENSEMBL)
    http, _ = make_http({"mygene.info": json_response({"hits": [{"ensembl": {"gene": "ENSG00000262446"}}]})})
    [note] = cross_check_ids(http, identity)
    assert "but HGNC says" in note


def test_the_cross_check_says_so_when_mygene_has_no_hit(make_http):
    identity = GeneIdentity(hgnc_id="HGNC:4177", symbol="GBA1", ensembl_id=GBA1_ENSEMBL)
    http, _ = make_http({"mygene.info": json_response({"hits": []})})
    assert cross_check_ids(http, identity) == ["MyGene.info has no hit for symbol GBA1"]


def test_the_cross_check_never_fails_the_lookup(make_http):
    identity = GeneIdentity(hgnc_id="HGNC:4177", symbol="GBA1", ensembl_id=GBA1_ENSEMBL)
    http, _ = make_http({"mygene.info": httpx.Response(500)}, retry=RetryPolicy(max_attempts=1))
    assert cross_check_ids(http, identity) == ["cross-check with MyGene.info was unavailable"]


def test_the_cross_check_queries_by_symbol_only(make_http):
    identity = GeneIdentity(hgnc_id="HGNC:4177", symbol="GBA1", ensembl_id=GBA1_ENSEMBL)
    http, router = make_http({"mygene.info": json_response({"hits": []})})
    cross_check_ids(http, identity)
    sent = router.params[0]
    assert sent["q"] == "symbol:GBA1"  # a bare q=GBA returns the wrong gene first (research)
    assert sent["species"] == "human"
