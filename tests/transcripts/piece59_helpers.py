"""Builders for the piece-5.9 tests (contract 17.3): GTEx gene and transcript medians, VEP all-transcript answers,
and a registry of the transcript tools wired to fake Ensembl, MANE, GTEx and HGNC hosts (httpx.MockTransport).

Nothing here reaches the network: every host is a `Router`, and a request with no route fails the test.
"""
from __future__ import annotations

from collections.abc import Callable, Iterable
from datetime import UTC, datetime
from typing import Any

import httpx

from bioagents.tools import ToolRegistry
from bioagents.transcripts.tools import make_transcript_tools
from tests.transcripts.helpers import (
    FakeEnsembl,
    FakeTranscript,
    Router,
    hgnc_routes,
    json_response,
    mane_routes,
    t1,
    tst1_hgnc,
)

FROZEN_NOW = datetime(2026, 11, 5, 12, 0, 0, tzinfo=UTC)
GENE = "ENSG00000000001"
GENCODE = "ENSG00000000001.5"  # the gene's versioned id in the GTEx dataset (GENCODE v39 for gtex_v10)
GTEX_REF = "gtexportal.org/api/v2/reference/gene"
GTEX_GENE = "gtexportal.org/api/v2/expression/medianGeneExpression"
GTEX_TX = "gtexportal.org/api/v2/expression/medianTranscriptExpression"
GTEX_EXON = "gtexportal.org/api/v2/reference/exon"  # contract 17.8 piece 5.12: GTEx's own exon models
VEP = "rest.ensembl.org/vep/human/hgvs/"
GENE_LOOKUP = f"rest.ensembl.org/lookup/id/{GENE}"


def gtex_ref(gencode: str | None = GENCODE, symbol: str = "TST1") -> httpx.Response:
    """GTEx `reference/gene`: the dataset's versioned GENCODE id for the gene (none: the dataset does not list it)."""
    return json_response({"data": [{"gencodeId": gencode, "geneSymbol": symbol}]} if gencode else {"data": []})


def gene_medians(medians: dict[str, float], *, gencode: str = GENCODE, symbol: str = "TST1") -> httpx.Response:
    """GTEx `medianGeneExpression`: one median TPM per tissue."""
    rows = [{"tissueSiteDetailId": tissue, "median": value, "unit": "TPM", "gencodeId": gencode,
             "geneSymbol": symbol} for tissue, value in medians.items()]
    return json_response({"data": rows})


def transcript_medians(table: dict[str, dict[str, float]], *, gencode: str = GENCODE,
                       symbol: str = "TST1") -> httpx.Response:
    """GTEx `medianTranscriptExpression`: {tissue: {versioned GTEx transcript id: median TPM}}."""
    rows = [{"median": value, "transcriptId": transcript, "tissueSiteDetailId": tissue, "geneSymbol": symbol,
             "gencodeId": gencode} for tissue, by_tx in table.items() for transcript, value in by_tx.items()]
    return json_response({"data": rows, "paging_info": {"numberOfPages": 1, "page": 0}})


def gtex_exon_rows(models: dict[str, list[tuple[int, int]]], *, chromosome: Any = "chr21", strand: Any = "-",
                   gencode: str = GENCODE) -> list[dict[str, Any]]:
    """GTEx `reference/exon` rows in the live shape (verified 2026-11-06 on APP): one per exon per transcript."""
    rows: list[dict[str, Any]] = []
    for transcript, exons in models.items():
        for number, (start, end) in enumerate(exons, start=1):
            rows.append({"featureType": "exon", "start": start, "end": end, "exonId": f"ENSE{number:011d}.1",
                         "chromosome": chromosome, "transcriptId": transcript, "strand": strand,
                         "exonNumber": str(number), "gencodeVersion": "v39", "gencodeId": gencode,
                         "geneSymbol": "TST1"})
    return rows


def gtex_exon_page(rows: list[dict[str, Any]], *, page: int = 0, pages: int = 1) -> httpx.Response:
    """One page of GTEx `reference/exon` with its `paging_info`."""
    return json_response({"data": rows, "paging_info": {"numberOfPages": pages, "page": page,
                                                        "maxItemsPerPage": 1000, "totalNumberOfItems": len(rows)}})


def html_response(status: int = 200) -> httpx.Response:
    """An HTML error page answered where JSON was expected (seen live from Ensembl with an unencoded `>`)."""
    return httpx.Response(status, content=b"<html><body>Service unavailable</body></html>",
                          headers={"content-type": "text/html"})


def csq(transcript_id: str, terms: list[str], *, gene_id: str = GENE, gene_symbol: str = "TST1",
        **extra: Any) -> dict[str, Any]:
    """One VEP `transcript_consequences` entry (unversioned transcript id, as VEP gives it)."""
    return {"transcript_id": transcript_id, "gene_id": gene_id, "gene_symbol": gene_symbol,
            "consequence_terms": terms, **extra}


def vep_payload(consequences: list[dict[str, Any]], *, assembly: str = "GRCh38",
                most_severe: str = "missense_variant") -> list[dict[str, Any]]:
    """VEP's answer for one HGVS: a one-element list."""
    return [{"input": "NC_000001.11:g.1001C>T", "assembly_name": assembly, "most_severe_consequence": most_severe,
             "transcript_consequences": consequences}]


def build_registry(
    make_client: Callable[..., Any],
    make_identity_client: Callable[..., Any],
    background_dir: Any,
    *,
    transcripts: Iterable[FakeTranscript] = (),
    routes: dict[str, Any] | None = None,
    hgnc: tuple[dict[str, Any], ...] | None = None,
    variant_http: Any = None,
    structure_http: Any = None,
    logger_factory: Any = None,
) -> tuple[ToolRegistry, Router, Router]:
    """The ten transcript tools on fake hosts. `routes` go FIRST, so a test can override an Ensembl path."""
    fake = FakeEnsembl(*(list(transcripts) or [t1()]))
    all_routes: dict[str, Any] = dict(routes or {})
    for key, value in {**fake.routes(), **mane_routes()}.items():
        all_routes.setdefault(key, value)
    http, router = make_client(Router(all_routes))
    identity_http, hgnc_router = make_identity_client(Router(hgnc_routes(*(hgnc if hgnc is not None
                                                                          else (tst1_hgnc(),)))))
    registry = ToolRegistry()
    for tool in make_transcript_tools(http, identity_http, background_dir, now=lambda: FROZEN_NOW,
                                      logger_factory=logger_factory, mirna_http=http,
                                      variant_http=variant_http, structure_http=structure_http):
        registry.register(tool)
    return registry, router, hgnc_router


def requests_to(router: Router, fragment: str) -> list[httpx.Request]:
    """The requests whose host+path contains `fragment`."""
    return [r for r in router.requests if fragment in f"{r.url.host}{r.url.path}"]


def keys_anywhere(value: Any) -> set[str]:
    """Every dict key in a nested output, lower-cased."""
    found: set[str] = set()
    if isinstance(value, dict):
        for key, sub in value.items():
            found.add(str(key).lower())
            found |= keys_anywhere(sub)
    elif isinstance(value, list):
        for sub in value:
            found |= keys_anywhere(sub)
    return found
