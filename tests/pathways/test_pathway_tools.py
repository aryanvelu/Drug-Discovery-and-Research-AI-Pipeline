"""Piece 7.4, `pathways/tools.py`: the six model-callable tools and the ledger (contract 18.0, 18.4).

What is attacked here:

1. **Every argument is validated before the tool body runs** (rule 4): wrong types, both edges of every
   range (`required_score` 0 / 1000 / 1001, `limit` 50 / 51, `top_n` 1 / 50 / 51, list size 3 / 20 / 21),
   a value that could smuggle a second identifier into a query, and `additionalProperties: false` on every
   advertised schema. Each rejection has an **accepted twin** differing in one number or word, so the
   harness cannot be trivially always-reject, and a recorder proves no body ran.
2. **Absence is not failure.** A Reactome `NOT_FOUND` 404 is `status="not_found"` with a real sentence; a
   connection failure is `status="error"` and says "it is a failed request, not an absence of data". The
   two are produced from the same call site and compared.
3. **KEGG never reaches the model**, and the number of dropped rows is reported to it.
4. **A list that quietly shrank is refused**, at both sides of the 10% boundary, naming the items.
5. **A differential-expression list is refused before any HTTP request**, pointing at `string_enrichment`.
6. **Tiers**: a membership and an edge are `database`; enrichment and `network_metrics` are
   `computational_prediction`, and `TOOL_TIERS` says so for every tool.
7. **The ledger records what the run really retrieved**, which is what `network_metrics` measures and what
   the agentic layer is allowed to report.

No network, no database, no model: Reactome and STRING answer through `httpx.MockTransport`, HGNC identity
is monkeypatched, and the socket guard in this package's conftest makes a real connection fail loudly.
"""
from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any

import httpx
import pytest

from bioagents.genomics.ids import GeneIdentity
from bioagents.pathways import tools as pt
from bioagents.pathways.enrich import (
    ALLOWED_STRING_CATEGORIES,
    PREDICTION_TIER,
    ReactomeAnalysisHTTPClient,
)
from bioagents.pathways.reactome import DATABASE_TIER, NOT_FOUND_NOTE
from bioagents.pathways.string_db import (
    DEFAULT_LIMIT,
    DEFAULT_REQUIRED_SCORE,
    MAX_LIMIT,
    MAX_REQUIRED_SCORE,
    STRING_VERSION,
)
from bioagents.pathways.tools import (
    MAX_UNMAPPED_FRACTION,
    PATHWAY_TOOL_NAMES,
    TOOL_TIERS,
    GeneInput,
    PathwayLedger,
    make_pathway_tools,
)
from bioagents.tools import ToolContext, ToolRegistry

from tests.genomics.helpers import Router, json_response, text_response
from tests.pathways.payloads import (
    ANALYSIS_ROUTE,
    ENRICHMENT_ROUTE,
    MAPPING_ROUTE,
    PARTNERS_ROUTE,
    PLATELET_ST_ID,
    RELEASE,
    RESOLVE_ROUTE,
    VERSION_ROUTE,
    analysis_body,
    analysis_pathway,
    mixed_enrichment_body,
)
from tests.pathways.test_reactome import pathway_record
from tests.pathways.test_string_db import LRRK2_ID, SNCA_ID, live_row, string_ids_handler

RUN = "pathway-tools-run"
CTX = ToolContext(run_id=RUN)

IDENTITIES: dict[str, GeneIdentity] = {
    "APP": GeneIdentity(hgnc_id="HGNC:620", symbol="APP", ensembl_id="ENSG00000142192",
                        uniprot_ids=["P05067"], entrez_id="351"),
    "LRRK2": GeneIdentity(hgnc_id="HGNC:18618", symbol="LRRK2", ensembl_id="ENSG00000188906",
                          uniprot_ids=["Q5S007"], entrez_id="120892"),
    "SNCA": GeneIdentity(hgnc_id="HGNC:11138", symbol="SNCA", ensembl_id="ENSG00000145335",
                         uniprot_ids=["P37840"], entrez_id="6622"),
    "MAPT": GeneIdentity(hgnc_id="HGNC:6893", symbol="MAPT", ensembl_id="ENSG00000186868",
                         uniprot_ids=["P10636"], entrez_id="4137"),
    "NOPROTEIN": GeneIdentity(hgnc_id="HGNC:99999", symbol="NOPROTEIN", ensembl_id="ENSG00000999999"),
}
STRING_MAP = {"LRRK2": LRRK2_ID, "SNCA": SNCA_ID, "APP": "9606.ENSP00000284981",
              "MAPT": "9606.ENSP00000340820"}

THREE_GENES = ["APP", "LRRK2", "SNCA"]


class Recorder:
    """Records every gene term HGNC resolution was asked for, so a test can prove no body ran."""

    def __init__(self, table: dict[str, GeneIdentity] | None = None) -> None:
        self.table = IDENTITIES if table is None else table
        self.terms: list[str] = []

    def __call__(self, _http: Any, term: str, **_kw: Any) -> GeneIdentity | None:
        self.terms.append(str(term))
        return self.table.get(str(term).upper())


class Harness:
    """The six real tools over mocked transports, in a real `ToolRegistry` (so rule 4 runs as it would live)."""

    def __init__(
        self,
        monkeypatch: pytest.MonkeyPatch,
        make_analysis_http: Callable[..., tuple[ReactomeAnalysisHTTPClient, Router]],
        make_string_http: Callable[..., tuple[Any, Router]],
        *,
        reactome: dict[str, Any] | None = None,
        string: dict[str, Any] | None = None,
        identities: dict[str, GeneIdentity] | None = None,
        logger_factory: Any = None,
    ) -> None:
        self.resolver = Recorder(identities)
        monkeypatch.setattr(pt, "resolve_gene_identity", self.resolver)
        self.reactome_http, self.reactome_router = make_analysis_http(
            {VERSION_ROUTE: text_response(RELEASE), **(reactome or {})}
        )
        self.string_http, self.string_router = make_string_http(string or {})
        self.tools, self.ledger = make_pathway_tools(
            self.reactome_http, self.string_http, object(), logger_factory=logger_factory
        )
        self.registry = ToolRegistry()
        for tool in self.tools:
            self.registry.register(tool)

    def run(self, name: str, **arguments: Any) -> Any:
        """Execute one tool through the registry; returns the ToolResult."""
        return self.registry.execute(name, arguments, CTX)

    def ok(self, name: str, **arguments: Any) -> dict[str, Any]:
        """Execute one tool and return its payload, failing loudly if the registry rejected the call."""
        result = self.run(name, **arguments)
        assert result.ok, result.content
        return json.loads(result.content)

    def schema(self, name: str) -> dict[str, Any]:
        return {spec.name: spec.input_schema for spec in self.registry.specs()}[name]

    @property
    def http_requests(self) -> list[httpx.Request]:
        return [*self.reactome_router.requests, *self.string_router.requests]


@pytest.fixture
def harness(
    monkeypatch: pytest.MonkeyPatch, make_analysis_http: Any, make_string_http: Any
) -> Callable[..., Harness]:
    def _build(**kwargs: Any) -> Harness:
        return Harness(monkeypatch, make_analysis_http, make_string_http, **kwargs)

    return _build


def reactome_ok() -> dict[str, Any]:
    return {
        MAPPING_ROUTE: json_response(
            [pathway_record(), pathway_record(st_id="R-HSA-109582", display_name="Hemostasis")]
        ),
        ANALYSIS_ROUTE: json_response(analysis_body([analysis_pathway()], pathways_found=125)),
    }


def string_ok() -> dict[str, Any]:
    return {
        RESOLVE_ROUTE: string_ids_handler(STRING_MAP),
        PARTNERS_ROUTE: json_response([live_row()]),
        ENRICHMENT_ROUTE: json_response(mixed_enrichment_body()),
    }


# ============================================================ the six tools and their advertised shape


def test_the_six_tools_are_registered_with_closed_schemas(harness: Callable[..., Harness]) -> None:
    tools = harness()
    assert [tool.name for tool in tools.tools] == list(PATHWAY_TOOL_NAMES)
    assert len(PATHWAY_TOOL_NAMES) == 6
    for spec in tools.registry.specs():
        schema = spec.input_schema
        assert schema["additionalProperties"] is False, spec.name
        assert spec.description.strip()
        # Every object inside the schema is closed too, not only the top level.
        for node in schema.get("$defs", {}).values():
            if node.get("type") == "object" or "properties" in node:
                assert node["additionalProperties"] is False, spec.name
    assert set(TOOL_TIERS) == set(PATHWAY_TOOL_NAMES)


def test_the_model_can_never_pass_a_url_a_host_a_species_or_a_category(
    harness: Callable[..., Harness],
) -> None:
    """The hosts are version-pinned in code and the category allow-list lives in piece 7.3: none of them is
    an argument, so no model call can steer a request or re-admit KEGG."""
    forbidden = {"url", "host", "species", "taxon", "category", "categories", "version", "page_token",
                 "background_string_identifiers", "fields"}
    for spec in harness().registry.specs():
        assert not (set(spec.input_schema.get("properties", {})) & forbidden), spec.name


def test_the_factory_refuses_mismatched_clients(
    make_analysis_http: Any, make_string_http: Any
) -> None:
    reactome_http, _ = make_analysis_http({VERSION_ROUTE: text_response(RELEASE)})
    string_http, _ = make_string_http({})
    with pytest.raises(TypeError, match="reactome_http"):
        make_pathway_tools(string_http, string_http, object())
    with pytest.raises(TypeError, match="string_http"):
        make_pathway_tools(reactome_http, reactome_http, object())
    with pytest.raises(TypeError, match="identity_http"):
        make_pathway_tools(reactome_http, string_http, string_http)


# ====================================================== rule 4: validated before the body, both edges


REJECTED: list[tuple[str, dict[str, Any], str]] = [
    # reactome_pathways_for_gene
    ("reactome_pathways_for_gene", {"gene": ""}, "gene"),
    ("reactome_pathways_for_gene", {"gene": "APP\rSNCA"}, "gene"),
    ("reactome_pathways_for_gene", {"gene": "APP;DROP TABLE chunks"}, "gene"),
    ("reactome_pathways_for_gene", {"gene": "A" * 65}, "gene"),
    ("reactome_pathways_for_gene", {"gene": 620}, "gene"),
    ("reactome_pathways_for_gene", {"gene": ["APP"]}, "gene"),
    ("reactome_pathways_for_gene", {}, "gene"),
    ("reactome_pathways_for_gene", {"gene": "APP", "species": 9606}, "species"),
    # string_resolve
    ("string_resolve", {"genes": []}, "genes"),
    ("string_resolve", {"genes": "APP"}, "genes"),
    ("string_resolve", {"genes": [1, 2, 3]}, "genes"),
    ("string_resolve", {"genes": [f"G{i}" for i in range(101)]}, "genes"),
    # string_neighbours: both edges of required_score and limit
    ("string_neighbours", {"genes": ["LRRK2"], "required_score": 1001, "limit": 20}, "required_score"),
    ("string_neighbours", {"genes": ["LRRK2"], "required_score": -1, "limit": 20}, "required_score"),
    ("string_neighbours", {"genes": ["LRRK2"], "required_score": "700", "limit": 20}, "required_score"),
    ("string_neighbours", {"genes": ["LRRK2"], "required_score": 700.0, "limit": 20}, "required_score"),
    ("string_neighbours", {"genes": ["LRRK2"], "required_score": True, "limit": 20}, "required_score"),
    ("string_neighbours", {"genes": ["LRRK2"], "required_score": 700, "limit": 51}, "limit"),
    ("string_neighbours", {"genes": ["LRRK2"], "required_score": 700, "limit": 0}, "limit"),
    ("string_neighbours", {"genes": ["LRRK2"], "limit": 20}, "required_score"),
    ("string_neighbours", {"genes": ["LRRK2"], "required_score": 700}, "limit"),
    ("string_neighbours", {"genes": [f"G{i}" for i in range(21)], "required_score": 700, "limit": 20},
     "genes"),
    # the enrichment tools: the three-gene floor and the hundred-gene cap
    ("reactome_overrepresentation",
     {"genes": ["APP", "LRRK2"], "genes_from_differential_expression": False}, "genes"),
    ("reactome_overrepresentation",
     {"genes": [f"G{i}" for i in range(101)], "genes_from_differential_expression": False}, "genes"),
    ("reactome_overrepresentation", {"genes": THREE_GENES}, "genes_from_differential_expression"),
    ("reactome_overrepresentation",
     {"genes": THREE_GENES, "genes_from_differential_expression": "yes"},
     "genes_from_differential_expression"),
    ("string_enrichment",
     {"genes": ["APP", "LRRK2"], "background_genes": [], "genes_from_differential_expression": False},
     "genes"),
    ("string_enrichment", {"genes": THREE_GENES, "genes_from_differential_expression": False},
     "background_genes"),
    ("string_enrichment",
     {"genes": THREE_GENES, "background_genes": [f"G{i}" for i in range(101)],
      "genes_from_differential_expression": False},
     "background_genes"),
    # network_metrics: both edges of top_n
    ("network_metrics", {"top_n": 0}, "top_n"),
    ("network_metrics", {"top_n": 51}, "top_n"),
    ("network_metrics", {"top_n": -1}, "top_n"),
    ("network_metrics", {"top_n": 10.0}, "top_n"),
    ("network_metrics", {"top_n": "10"}, "top_n"),
    ("network_metrics", {}, "top_n"),
    ("network_metrics", {"top_n": 10, "edges": []}, "edges"),
]


@pytest.mark.parametrize(
    ("tool", "arguments", "field"), REJECTED, ids=[f"{t}-{f}-{i}" for i, (t, _, f) in enumerate(REJECTED)]
)
def test_a_bad_argument_is_rejected_before_the_tool_body_runs(
    harness: Callable[..., Harness], tool: str, arguments: dict[str, Any], field: str
) -> None:
    tools = harness(reactome=reactome_ok(), string=string_ok())
    result = tools.run(tool, **arguments)
    assert result.ok is False, result.content
    assert result.error_kind == "invalid_arguments", result.content
    assert field in result.content
    # Nothing was looked up and nothing was fetched: the body never started.
    assert tools.resolver.terms == []
    assert [r for r in tools.http_requests if VERSION_ROUTE not in r.url.path] == []
    assert tools.ledger.metrics(RUN) == [] and tools.ledger.edges(RUN) == []


ACCEPTED: list[tuple[str, dict[str, Any]]] = [
    # The twin of every rejection above, differing in one number or one word.
    ("reactome_pathways_for_gene", {"gene": "APP"}),
    ("reactome_pathways_for_gene", {"gene": "HGNC:620"}),
    ("string_resolve", {"genes": ["LRRK2", "SNCA"]}),
    ("string_resolve", {"genes": [f"G{i}" for i in range(100)]}),
    ("string_neighbours", {"genes": ["LRRK2", "SNCA"], "required_score": 0, "limit": 20}),
    ("string_neighbours", {"genes": ["LRRK2", "SNCA"], "required_score": MAX_REQUIRED_SCORE, "limit": 20}),
    ("string_neighbours", {"genes": ["LRRK2"], "required_score": 700, "limit": MAX_LIMIT}),
    ("string_neighbours", {"genes": ["LRRK2"], "required_score": 700, "limit": 1}),
    ("string_neighbours", {"genes": [f"G{i}" for i in range(20)], "required_score": 700, "limit": 20}),
    ("reactome_overrepresentation", {"genes": THREE_GENES, "genes_from_differential_expression": False}),
    ("reactome_overrepresentation", {"genes": THREE_GENES, "genes_from_differential_expression": True}),
    ("string_enrichment",
     {"genes": THREE_GENES, "background_genes": [], "genes_from_differential_expression": False}),
    ("network_metrics", {"top_n": 1}),
    ("network_metrics", {"top_n": 50}),
]


@pytest.mark.parametrize(
    ("tool", "arguments"), ACCEPTED, ids=[f"{t}-{i}" for i, (t, _) in enumerate(ACCEPTED)]
)
def test_the_accepted_twin_of_every_rejection_passes_validation(
    harness: Callable[..., Harness], tool: str, arguments: dict[str, Any]
) -> None:
    """Without these, "every bad call is rejected" could be satisfied by rejecting everything."""
    tools = harness(reactome=reactome_ok(), string=string_ok())
    result = tools.run(tool, **arguments)
    assert result.ok is True, result.content
    assert result.error_kind is None
    payload = json.loads(result.content)
    assert payload["status"] in {"ok", "not_found", "refused"}


def test_an_argument_model_is_strict_about_types_not_merely_about_ranges() -> None:
    """Strict mode: a number is not a string and a string is not a number, so a model cannot pass "700"."""
    assert GeneInput.model_config["extra"] == "forbid"
    assert GeneInput.model_config["strict"] is True
    for model in (pt.GeneListInput, pt.NeighboursInput, pt.ReactomeEnrichmentInput,
                  pt.StringEnrichmentInput, pt.NetworkMetricsInput):
        assert model.model_config["extra"] == "forbid", model.__name__
        assert model.model_config["strict"] is True, model.__name__


def test_the_range_the_schema_cannot_express_is_stated_in_the_description(
    harness: Callable[..., Harness],
) -> None:
    """Strict tool schemas drop `minimum`/`maximum`, so the bound has to reach the model as text."""
    schema = harness().schema("string_neighbours")
    properties = schema["properties"]
    assert "0-1000" in properties["required_score"]["description"]
    assert str(DEFAULT_REQUIRED_SCORE) in properties["required_score"]["description"]
    assert str(MAX_LIMIT) in properties["limit"]["description"]
    assert str(DEFAULT_LIMIT) in properties["limit"]["description"]
    assert set(schema["required"]) == {"genes", "required_score", "limit"}


# ======================================================== absence is not failure (the shipped inversion)


def test_a_reactome_not_found_404_is_an_answer(harness: Callable[..., Harness]) -> None:
    body = {"code": 404, "reason": "NOT_FOUND", "messages": ["No pathways found for UniProt:P05067"]}
    tools = harness(reactome={MAPPING_ROUTE: json_response(body, status=404)})
    payload = tools.ok("reactome_pathways_for_gene", gene="APP")
    assert payload["status"] == "not_found"
    assert "lists no pathway" in payload["message"]
    assert payload["pathways_total"] == 0
    assert payload["evidence_tier"] == DATABASE_TIER
    assert payload["source_version"] == RELEASE
    assert any(NOT_FOUND_NOTE in reason for reason in payload["reasons"])
    assert "error_type" not in payload


def test_a_connection_failure_is_an_error_that_says_it_is_one(harness: Callable[..., Harness]) -> None:
    tools = harness(reactome={MAPPING_ROUTE: httpx.ConnectError("no route to host")})
    payload = tools.ok("reactome_pathways_for_gene", gene="APP")
    assert payload["status"] == "error"
    assert "it is a failed request, not an absence of data" in payload["message"]
    assert payload["error_type"] == "LLMConnectionError"
    assert payload["error_detail"]


def test_the_two_are_distinguishable_from_one_call_site(harness: Callable[..., Harness]) -> None:
    absent = harness(
        reactome={MAPPING_ROUTE: json_response({"code": 404, "reason": "NOT_FOUND", "messages": []},
                                               status=404)}
    ).ok("reactome_pathways_for_gene", gene="APP")
    broken = harness(reactome={MAPPING_ROUTE: httpx.ConnectError("down")}).ok(
        "reactome_pathways_for_gene", gene="APP"
    )
    assert (absent["status"], broken["status"]) == ("not_found", "error")
    assert "error_type" in broken and "error_type" not in absent


def test_a_wrong_path_404_is_a_failure_not_an_absence(harness: Callable[..., Harness]) -> None:
    """Spring's own 404 body has no `reason`, so it means the API moved under us (contract 18.17 item 2)."""
    spring = {"timestamp": "2026-11-06T00:00:00", "status": 404, "error": "Not Found", "path": "/x"}
    tools = harness(reactome={MAPPING_ROUTE: json_response(spring, status=404)})
    payload = tools.ok("reactome_pathways_for_gene", gene="APP")
    assert payload["status"] == "error"
    assert payload["error_type"] == "LLMBadRequestError"


def test_no_partner_at_a_threshold_is_an_absence_at_that_threshold(
    harness: Callable[..., Harness],
) -> None:
    tools = harness(string={RESOLVE_ROUTE: string_ids_handler(STRING_MAP),
                            PARTNERS_ROUTE: json_response([])})
    payload = tools.ok("string_neighbours", genes=["LRRK2", "SNCA"], required_score=900, limit=20)
    assert payload["status"] == "not_found"
    assert "absence at this threshold" in payload["message"]
    assert payload["edges_total"] == 0
    assert payload["required_score"] == 900


def test_a_gene_with_no_protein_product_is_refused_not_called_absent(
    harness: Callable[..., Harness],
) -> None:
    tools = harness(reactome=reactome_ok())
    payload = tools.ok("reactome_pathways_for_gene", gene="NOPROTEIN")
    assert payload["status"] == "refused"
    assert "no UniProt accession" in payload["message"]
    assert "not a statement about the gene" in payload["message"]


def test_an_unresolvable_gene_term_is_not_found_and_reactome_is_not_asked(
    harness: Callable[..., Harness],
) -> None:
    tools = harness(reactome=reactome_ok())
    payload = tools.ok("reactome_pathways_for_gene", gene="NOTAGENE")
    assert payload["status"] == "not_found"
    assert "was not resolved to a gene by HGNC" in payload["message"]
    assert [r for r in tools.reactome_router.requests if MAPPING_ROUTE in r.url.path] == []


# ============================================================== KEGG, through the tool the model calls


def test_the_enrichment_tool_shows_the_model_the_allow_list_and_the_drop(
    harness: Callable[..., Harness],
) -> None:
    tools = harness(string=string_ok())
    payload = tools.ok(
        "string_enrichment", genes=THREE_GENES, background_genes=[],
        genes_from_differential_expression=False,
    )
    assert payload["status"] == "ok"
    assert payload["dropped_categories"]["KEGG"] == 2
    assert not [term for term in payload["terms"] if "KEGG" in term["category"].upper()]
    assert "KEGG" in payload["message"] or "KEGG" in " ".join(payload["notes"])
    assert set(ALLOWED_STRING_CATEGORIES) <= {
        term["category"].split(" (")[0] for term in payload["terms"]
    }
    # The tool's own description warns the model, and it names KEGG as excluded.
    description = {tool.name: tool.description for tool in tools.tools}["string_enrichment"]
    assert "KEGG" in description and "dropped" in description
    assert "never uses" in description


def test_no_request_any_tool_makes_names_a_category(harness: Callable[..., Harness]) -> None:
    tools = harness(reactome=reactome_ok(), string=string_ok())
    tools.ok("string_enrichment", genes=THREE_GENES, background_genes=[],
             genes_from_differential_expression=False)
    tools.ok("string_neighbours", genes=["LRRK2", "SNCA"], required_score=700, limit=20)
    tools.ok("reactome_pathways_for_gene", gene="APP")
    for request in tools.http_requests:
        assert "kegg" not in str(request.url).lower()


# ====================================================== the >10% unmapped refusal, at the boundary


def ten_genes(unresolvable: int) -> list[str]:
    """Ten gene terms of which `unresolvable` are not in HGNC."""
    terms = ["APP", "LRRK2", "SNCA", "MAPT"]
    extra = [f"REAL{index}" for index in range(6 - unresolvable)]
    missing = [f"NOTAGENE{index}" for index in range(unresolvable)]
    return [*terms, *extra, *missing]


@pytest.fixture
def wide_identities() -> dict[str, GeneIdentity]:
    table = dict(IDENTITIES)
    for index in range(6):
        table[f"REAL{index}"] = GeneIdentity(
            hgnc_id=f"HGNC:1000{index}", symbol=f"REAL{index}", ensembl_id=f"ENSG0000010000{index}",
            uniprot_ids=[f"P0000{index}"],
        )
    return table


@pytest.mark.parametrize("unresolvable, refused", [(1, False), (2, True)])
def test_the_ten_percent_boundary_in_the_tool_layer(
    harness: Callable[..., Harness],
    wide_identities: dict[str, GeneIdentity],
    unresolvable: int,
    refused: bool,
) -> None:
    """One of ten is exactly the limit and is analysed; two is over it and the call refuses by name."""
    string_routes = {
        RESOLVE_ROUTE: string_ids_handler({**STRING_MAP, **{f"REAL{i}": f"9606.ENSP0000090000{i}"
                                                            for i in range(6)}}),
        ENRICHMENT_ROUTE: json_response(mixed_enrichment_body()),
    }
    tools = harness(string=string_routes, identities=wide_identities)
    payload = tools.ok(
        "string_enrichment", genes=ten_genes(unresolvable), background_genes=[],
        genes_from_differential_expression=False,
    )
    assert MAX_UNMAPPED_FRACTION == 0.1
    if refused:
        assert payload["status"] == "refused"
        reasons = " ".join(payload["reasons"])
        assert "could not map 2 of 10" in reasons
        assert "NOTAGENE0" in reasons and "NOTAGENE1" in reasons
        assert "quietly shrank" in reasons
        assert [r for r in tools.string_router.requests] == []  # nothing was analysed
    else:
        assert payload["status"] == "ok"
        assert payload["terms"]


# ============================================================================= background rules


def test_a_differential_expression_list_is_refused_before_any_request(
    harness: Callable[..., Harness],
) -> None:
    tools = harness(reactome=reactome_ok(), string=string_ok())
    payload = tools.ok(
        "reactome_overrepresentation", genes=THREE_GENES, genes_from_differential_expression=True
    )
    assert payload["status"] == "refused"
    assert payload["error_type"] == "BackgroundNotSupported"
    assert "string_enrichment" in payload["error_detail"]
    assert "takes no background" in payload["error_detail"]
    assert tools.resolver.terms == []  # refused before even identifier resolution
    assert [r for r in tools.http_requests if VERSION_ROUTE not in r.url.path] == []
    assert payload["evidence_tier"] == PREDICTION_TIER


def test_string_refuses_a_statistics_list_with_an_empty_background(
    harness: Callable[..., Harness],
) -> None:
    tools = harness(string=string_ok())
    payload = tools.ok(
        "string_enrichment", genes=THREE_GENES, background_genes=[],
        genes_from_differential_expression=True,
    )
    assert payload["status"] == "refused"
    assert payload["error_type"] == "BackgroundRequired"
    assert "inflate every term" in payload["error_detail"]
    assert tools.string_router.requests == []


def test_string_accepts_the_same_call_with_a_background(harness: Callable[..., Harness]) -> None:
    """The accepted twin: one argument different, and the analysis runs against the right reference."""
    tools = harness(string=string_ok())
    payload = tools.ok(
        "string_enrichment", genes=THREE_GENES, background_genes=["APP", "LRRK2", "SNCA", "MAPT"],
        genes_from_differential_expression=True,
    )
    assert payload["status"] == "ok"
    assert payload["background_size"] == 4
    (enrichment_call,) = [r for r in tools.string_router.requests if "enrichment" in r.url.path]
    assert "background_string_identifiers" in dict(enrichment_call.url.params)


# ========================================================================= tiers and provenance


def test_each_tool_result_carries_the_tier_of_what_it_is(harness: Callable[..., Harness]) -> None:
    tools = harness(reactome=reactome_ok(), string=string_ok())
    membership = tools.ok("reactome_pathways_for_gene", gene="APP")
    resolved = tools.ok("string_resolve", genes=["LRRK2", "SNCA"])
    edges = tools.ok("string_neighbours", genes=["LRRK2", "SNCA"], required_score=700, limit=20)
    enrichment = tools.ok("string_enrichment", genes=THREE_GENES, background_genes=[],
                          genes_from_differential_expression=False)
    metrics = tools.ok("network_metrics", top_n=10)
    assert membership["evidence_tier"] == DATABASE_TIER
    assert resolved["evidence_tier"] == DATABASE_TIER
    assert edges["evidence_tier"] == DATABASE_TIER
    assert enrichment["evidence_tier"] == PREDICTION_TIER
    assert metrics["evidence_tier"] == PREDICTION_TIER
    assert TOOL_TIERS == {
        "reactome_pathways_for_gene": DATABASE_TIER,
        "string_resolve": DATABASE_TIER,
        "string_neighbours": DATABASE_TIER,
        "reactome_overrepresentation": PREDICTION_TIER,
        "string_enrichment": PREDICTION_TIER,
        "network_metrics": PREDICTION_TIER,
    }
    # Each row carries its own tier too, so a row lifted out of the result keeps it.
    assert {row["evidence_tier"] for row in membership["pathways"]} == {DATABASE_TIER}
    assert {row["evidence_tier"] for row in edges["edges"]} == {DATABASE_TIER}
    assert {row["evidence_tier"] for row in enrichment["terms"]} == {PREDICTION_TIER}


def test_every_result_carries_licence_commercial_flag_version_and_provenance(
    harness: Callable[..., Harness],
) -> None:
    tools = harness(reactome=reactome_ok(), string=string_ok())
    for payload in (
        tools.ok("reactome_pathways_for_gene", gene="APP"),
        tools.ok("string_resolve", genes=["LRRK2", "SNCA"]),
        tools.ok("string_neighbours", genes=["LRRK2", "SNCA"], required_score=700, limit=20),
        tools.ok("network_metrics", top_n=10),
    ):
        assert payload["licence"]
        assert isinstance(payload["commercial_use_ok"], bool)
        assert payload["source_version"]
        provenance = payload["provenance"]
        assert provenance["source"] and provenance["tool_version"] == pt.TOOL_VERSION
        assert provenance["timestamp"]
        assert isinstance(provenance["parameters"], dict)
        assert payload["disclaimer"]
        assert any("Human only" in note for note in payload["notes"])


def test_an_edge_reaches_the_model_only_with_all_seven_channels(
    harness: Callable[..., Harness],
) -> None:
    tools = harness(string=string_ok())
    payload = tools.ok("string_neighbours", genes=["LRRK2", "SNCA"], required_score=700, limit=20)
    (row,) = payload["edges"]
    assert set(row["channel_scores"]) == {"nscore", "fscore", "pscore", "ascore", "escore", "dscore",
                                          "tscore"}
    assert set(row["channel_meanings"]) == set(row["channel_scores"])
    assert row["dominant_channel"] == "tscore"
    assert row["text_mining_driven"] is True
    assert row["combined_score"] == 0.986
    assert "text-mining driven" in row["statement"]
    assert payload["n_text_mining_driven"] == 1
    assert "not a probability of physical binding" in payload["message"]


def test_an_edge_missing_a_channel_fails_the_call_rather_than_reading_as_zero(
    harness: Callable[..., Harness],
) -> None:
    broken = live_row()
    del broken["escore"]
    tools = harness(string={RESOLVE_ROUTE: string_ids_handler(STRING_MAP),
                            PARTNERS_ROUTE: json_response([broken])})
    payload = tools.ok("string_neighbours", genes=["LRRK2", "SNCA"], required_score=700, limit=20)
    assert payload["status"] == "error"
    assert payload["error_type"] == "ValueError"


# =============================================================================== the ledger


def test_the_ledger_records_what_the_run_retrieved_and_metrics_measure_exactly_that(
    harness: Callable[..., Harness],
) -> None:
    tools = harness(reactome=reactome_ok(), string=string_ok())
    assert tools.ok("network_metrics", top_n=10)["status"] == "not_found"  # nothing retrieved yet

    tools.ok("string_neighbours", genes=["LRRK2", "SNCA"], required_score=700, limit=20)
    assert len(tools.ledger.edges(RUN)) == 1
    assert tools.ledger.required_scores(RUN) == [700]

    metrics = tools.ok("network_metrics", top_n=10)
    assert metrics["status"] == "ok"
    assert (metrics["n_nodes"], metrics["n_edges"]) == (2, 1)
    assert metrics["required_scores"] == [700]
    # Both calls are recorded, the empty one included: the ledger is a record of what the run did.
    assert [item.status for item in tools.ledger.metrics(RUN)] == ["not_found", "ok"]

    tools.ok("reactome_pathways_for_gene", gene="APP")
    records = tools.ledger.memberships(RUN)
    assert [record.pathway.st_id for record in records] == [PLATELET_ST_ID, "R-HSA-109582"]
    assert {record.hgnc_id for record in records} == {"HGNC:620"}
    assert {record.uniprot_accession for record in records} == {"P05067"}
    assert all("Reactome v98 lists UniProt P05067" in record.statement for record in records)


def test_the_ledger_separates_runs(harness: Callable[..., Harness]) -> None:
    tools = harness(string=string_ok())
    tools.ok("string_neighbours", genes=["LRRK2", "SNCA"], required_score=700, limit=20)
    assert tools.ledger.edges("another-run") == []
    other = tools.registry.execute("network_metrics", {"top_n": 10},
                                   ToolContext(run_id="another-run"))
    assert json.loads(other.content)["status"] == "not_found"


def test_a_ledger_can_be_shared_between_tool_sets(
    monkeypatch: pytest.MonkeyPatch, make_analysis_http: Any, make_string_http: Any
) -> None:
    book = PathwayLedger()
    first = Harness(monkeypatch, make_analysis_http, make_string_http, string=string_ok())
    tools, returned = make_pathway_tools(first.reactome_http, first.string_http, object(), ledger=book)
    assert returned is book
    assert [tool.name for tool in tools] == list(PATHWAY_TOOL_NAMES)


# ============================================================ steps are logged (rule 6)


def test_every_internal_step_is_logged_with_its_inputs_and_duration(
    harness: Callable[..., Harness],
) -> None:
    from bioagents.steplog import MemorySink, StepLogger

    sink = MemorySink()
    logger = StepLogger(RUN, [sink])
    tools = harness(reactome=reactome_ok(), string=string_ok(), logger_factory=lambda _id: logger)
    tools.ok("reactome_pathways_for_gene", gene="APP")
    tools.ok("string_neighbours", genes=["LRRK2", "SNCA"], required_score=700, limit=20)
    names = [record.name for record in sink.records]
    assert "resolve_gene" in names
    assert "reactome_uniprot_pathways" in names
    assert "string_get_string_ids" in names
    assert "string_interaction_partners" in names
    for record in sink.records:
        assert record.run_id == RUN
        assert isinstance(record.inputs, dict)
        assert record.duration_ms >= 0
        assert record.kind in {"tool", "guard"}
    partners = [r for r in sink.records if r.name == "string_interaction_partners"][0]
    assert partners.inputs["required_score"] == 700


def test_a_refusal_is_logged_as_a_guard_step(harness: Callable[..., Harness]) -> None:
    from bioagents.steplog import MemorySink, StepLogger

    sink = MemorySink()
    logger = StepLogger(RUN, [sink])
    tools = harness(reactome=reactome_ok(), string=string_ok(), logger_factory=lambda _id: logger)
    tools.ok("reactome_overrepresentation", genes=THREE_GENES,
             genes_from_differential_expression=True)
    refusals = [r for r in sink.records if r.name.endswith(":refused")]
    assert refusals and refusals[0].kind == "guard"
    assert refusals[0].inputs["reason"] == "BackgroundNotSupported"
    assert refusals[0].error


def test_a_broken_step_logger_never_breaks_a_lookup(harness: Callable[..., Harness]) -> None:
    def explode(_run_id: str) -> Any:
        raise RuntimeError("no sink today")

    tools = harness(reactome=reactome_ok(), logger_factory=explode)
    assert tools.ok("reactome_pathways_for_gene", gene="APP")["status"] == "ok"


# ======================================================== the output budget (contract 15.13)


def test_a_huge_answer_is_trimmed_from_the_least_important_end(
    harness: Callable[..., Harness],
) -> None:
    """Status, the reasons and the caveats serialise first, so a refusal can never be the part cut away."""
    rows = [
        pathway_record(st_id=f"R-HSA-{100000 + index}", display_name=f"Pathway {index} " + "x" * 400)
        for index in range(60)
    ]
    tools = harness(reactome={MAPPING_ROUTE: json_response(rows)})
    result = tools.run("reactome_pathways_for_gene", gene="APP")
    assert result.ok
    payload = json.loads(result.content)
    assert len(result.content) <= pt.MAX_OUTPUT_CHARS
    assert payload["status"] == "ok"
    assert payload["pathways_total"] == 60
    assert payload["pathways_shown"] == len(payload["pathways"])
    assert payload["notes"] and payload["message"]
    assert payload["pathways_shown"] <= pt.MAX_PATHWAYS_SHOWN
    assert "truncated" not in result.content or payload.get("pathways_truncated") is True


def test_the_statement_is_carried_for_the_first_rows_and_the_caveat_for_all(
    harness: Callable[..., Harness],
) -> None:
    rows = [pathway_record(st_id=f"R-HSA-{200000 + index}", display_name=f"Pathway {index}")
            for index in range(12)]
    tools = harness(reactome={MAPPING_ROUTE: json_response(rows)})
    payload = tools.ok("reactome_pathways_for_gene", gene="APP")
    with_statement = [row for row in payload["pathways"] if row.get("statement")]
    assert len(with_statement) == pt.MAX_STATEMENTS_SHOWN
    assert len(payload["statements"]) == pt.MAX_STATEMENTS_SHOWN
    assert any("Membership is not a mechanism" in note for note in payload["notes"])


def test_a_renamed_symbol_is_reported_rather_than_hidden(harness: Callable[..., Harness]) -> None:
    """STRING resolves GBA1 to GBA: the rename is a fact the model must see (contract 18.2)."""
    table = {**IDENTITIES, "GBA1": GeneIdentity(hgnc_id="HGNC:4177", symbol="GBA1",
                                                ensembl_id="ENSG00000177628", uniprot_ids=["P04062"])}
    routes = {RESOLVE_ROUTE: string_ids_handler({"GBA1": "9606.ENSP00000327247"},
                                                preferred={"GBA1": "GBA"})}
    tools = harness(string=routes, identities=table)
    payload = tools.ok("string_resolve", genes=["GBA1"])
    assert payload["status"] == "ok"
    assert payload["renamed_by_string"] == ["GBA1 -> GBA"]
    assert payload["mapped"][0]["renamed_by_string"] is True
    assert any("which it calls \"GBA\"" in statement for statement in payload["statements"])
    assert payload["source_version"] == STRING_VERSION


def test_the_reactome_enrichment_tool_reports_its_token_and_terms(
    harness: Callable[..., Harness],
) -> None:
    tools = harness(
        reactome={
            ANALYSIS_ROUTE: json_response(
                analysis_body([analysis_pathway(fdr=0.001)], pathways_found=125)
            ),
            MAPPING_ROUTE: json_response([pathway_record()]),
        }
    )
    payload = tools.ok(
        "reactome_overrepresentation", genes=THREE_GENES, genes_from_differential_expression=False
    )
    assert payload["status"] == "ok"
    assert payload["analysis_token"]
    assert payload["analysis_url"].startswith("https://reactome.org/PathwayBrowser/")
    assert payload["terms_total"] == 125
    assert payload["n_significant"] == 1
    term = payload["terms"][0]
    assert term["fdr"] == 0.001 and term["p_value"] == 0.000417
    assert term["significant_at_threshold"] is True
    assert "FDR" in term["statement"]
