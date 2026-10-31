"""Builders for the genomics tests: a routing MockTransport handler, SOFT text, and API payloads.

The GEO fixtures are modelled on the two traps the research recorded (research/02-genomics-mrna-singlecell.md,
verified live 2026-10-29/30):

* GSE7621 keeps the disease label in an UNNAMED characteristics line ("Old Control" / "Parkinson's Disease"),
  so the label is only reachable as `characteristic_1`.
* GSE48350 has four brain regions per individual (repeated measures) and the undocumented code
  "individual: 12, AA" with no legend in the sample rows.

The GTEx and GDC payloads use the values section 13.3 of the contract verified live: `ENSG00000177628`
resolves to `ENSG00000177628.15` with `geneSymbol` `GBA` in GENCODE v26, Brain_Cortex median 10.6011 TPM,
and TCGA-GBM has 617 cases.
"""
from __future__ import annotations

import json
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import httpx

from bioagents.genomics.cache import sha256_hex
from bioagents.genomics.geo import (
    SampleRecord,
    SeriesDetail,
    SeriesSummary,
    parse_soft,
    value_combinations,
)

# --------------------------------------------------------------------------- transport


class Router:
    """MockTransport handler that answers by host+path, records every request and never guesses.

    A route key is a substring of "<host><path>". A route item is an `httpx.Response`, an exception (raised,
    like a network failure), a callable taking the request, or a list used as a script (popped in order).
    A request that matches no route and has no `default` fails the test loudly instead of reaching the
    internet.
    """

    def __init__(
        self,
        routes: Mapping[str, Any] | None = None,
        *,
        default: Any = None,
        on_request: Callable[[httpx.Request], None] | None = None,
    ) -> None:
        self.routes: dict[str, Any] = dict(routes or {})
        self.default = default
        self.on_request = on_request
        self.requests: list[httpx.Request] = []

    def add(self, key: str, item: Any) -> Router:
        self.routes[key] = item
        return self

    @property
    def targets(self) -> list[str]:
        """"<host><path>" of each request, in order."""
        return [f"{request.url.host}{request.url.path}" for request in self.requests]

    @property
    def params(self) -> list[dict[str, str]]:
        """Query parameters of each request, as plain dicts."""
        return [dict(request.url.params) for request in self.requests]

    @property
    def methods(self) -> list[str]:
        return [request.method for request in self.requests]

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        if self.on_request is not None:
            self.on_request(request)
        target = f"{request.url.host}{request.url.path}"
        item = self.default
        for key, candidate in self.routes.items():
            if key in target:
                item = candidate
                break
        if item is None:
            raise AssertionError(f"no route for {request.method} {target}?{request.url.query.decode()}")
        return self._answer(item, request)

    @staticmethod
    def _answer(item: Any, request: httpx.Request) -> httpx.Response:
        if isinstance(item, list):
            if not item:
                raise AssertionError(f"route script exhausted for {request.url}")
            item = item.pop(0)
        if isinstance(item, BaseException):
            raise item
        if isinstance(item, httpx.Response):
            return item
        if callable(item):
            return item(request)
        raise AssertionError(f"unusable route item: {item!r}")


def json_response(payload: Any, status: int = 200, headers: Mapping[str, str] | None = None) -> httpx.Response:
    """A canned JSON response."""
    head = {"content-type": "application/json"}
    head.update(headers or {})
    return httpx.Response(status, content=json.dumps(payload).encode("utf-8"), headers=head)


def text_response(body: str, status: int = 200, headers: Mapping[str, str] | None = None) -> httpx.Response:
    """A canned text/plain response (the GEO text view)."""
    head = {"content-type": "text/plain; charset=UTF-8"}
    head.update(headers or {})
    return httpx.Response(status, content=body.encode("utf-8"), headers=head)


# --------------------------------------------------------------------------- GEO SOFT text


def soft_sample(
    gsm: str,
    *,
    title: str = "",
    characteristics: Sequence[str] = (),
    platform_id: str | None = "GPL570",
    source_name: str | None = None,
    extra: Sequence[str] = (),
) -> str:
    """One `^SAMPLE` block of GEO SOFT text."""
    lines = [f"^SAMPLE = {gsm}", f"!Sample_title = {title}"]
    if source_name is not None:
        lines.append(f"!Sample_source_name_ch1 = {source_name}")
    lines.extend(f"!Sample_characteristics_ch1 = {line}" for line in characteristics)
    if platform_id is not None:
        lines.append(f"!Sample_platform_id = {platform_id}")
    lines.extend(extra)
    return "\n".join(lines)


def soft_series(
    accession: str = "GSE1",
    *,
    title: str = "Postmortem brain expression",
    summary: str = "A short description of the series.",
    series_type: str = "Expression profiling by array",
    taxid: str = "9606",
    platform_ids: Sequence[str] = ("GPL570",),
    pmids: Sequence[str] = (),
    samples: Sequence[Mapping[str, Any]] = (),
    sample_ids: Sequence[str] | None = None,
) -> str:
    """A whole SOFT text view: one `^SERIES` block followed by one `^SAMPLE` block per sample."""
    gsms = [str(sample["gsm"]) for sample in samples] if sample_ids is None else list(sample_ids)
    lines = [
        f"^SERIES = {accession}",
        f"!Series_title = {title}",
        f"!Series_summary = {summary}",
        f"!Series_type = {series_type}",
        f"!Series_sample_taxid = {taxid}",
    ]
    lines.extend(f"!Series_platform_id = {platform}" for platform in platform_ids)
    lines.extend(f"!Series_pubmed_id = {pmid}" for pmid in pmids)
    lines.extend(f"!Series_sample_id = {gsm}" for gsm in gsms)
    blocks = [soft_sample(**dict(sample)) for sample in samples]  # type: ignore[arg-type]
    return "\n".join([*lines, *blocks, ""])


def detail_from_soft(text: str, *, accession: str = "GSE1", has_ncbi_counts: bool = False,
                     warnings: Sequence[str] = ()) -> SeriesDetail:
    """Parse SOFT text into a SeriesDetail the way `inspect_geo_series` would, without any HTTP.

    The summary is built here rather than by `geo._summary_from_series_block` (a private helper); the real
    path through `inspect_geo_series` is tested in test_geo.py.
    """
    series, samples = parse_soft(text)
    by_gsm: dict[str, SampleRecord] = {}
    for sample in samples:
        by_gsm.setdefault(sample.gsm, sample)
    samples = list(by_gsm.values())
    summary = SeriesSummary(
        accession=accession,
        title=(series.get("title") or [""])[0],
        summary=" ".join(series.get("summary") or []),
        taxon="Homo sapiens (9606)",
        gdstype=" ".join(series.get("type") or []),
        n_samples=len(samples),
        pmids=[pmid for pmid in series.get("pubmed_id") or [] if pmid.isdigit()],
        supp_types=[],
        platform_ids=[platform.upper() for platform in series.get("platform_id") or []],
    )
    return SeriesDetail(
        summary=summary,
        samples=samples,
        value_combinations=value_combinations(samples),
        has_ncbi_counts=has_ncbi_counts,
        warnings=list(warnings),
        data_hash=sha256_hex(text.encode("utf-8")),
    )


def sample_record(
    gsm: str,
    *,
    characteristics: Sequence[str] = (),
    title: str = "",
    platform_id: str | None = "GPL570",
    raw: Mapping[str, str] | None = None,
) -> SampleRecord:
    """A SampleRecord built directly, for group tests that do not need SOFT text."""
    return SampleRecord(
        gsm=gsm,
        title=title,
        characteristics=list(characteristics),
        platform_id=platform_id,
        raw=dict(raw or {}),
    )


def make_detail(
    samples: Sequence[SampleRecord],
    *,
    accession: str = "GSE1",
    title: str = "Postmortem brain expression",
    summary: str = "A short description.",
    warnings: Sequence[str] = (),
    data_hash: str = "data-hash-1",
) -> SeriesDetail:
    """A SeriesDetail around hand-built samples."""
    return SeriesDetail(
        summary=SeriesSummary(
            accession=accession,
            title=title,
            summary=summary,
            taxon="Homo sapiens (9606)",
            gdstype="Expression profiling by array",
            n_samples=len(samples),
            pmids=[],
            supp_types=[],
            platform_ids=sorted({s.platform_id for s in samples if s.platform_id}),
        ),
        samples=list(samples),
        value_combinations=value_combinations(samples),
        has_ncbi_counts=False,
        warnings=list(warnings),
        data_hash=data_hash,
    )


# --------------------------------------------------------------------------- the recorded GEO traps

PD_CONTROL_LINE = "Old Control"
PD_CASE_LINE = "Parkinson's Disease"


def gse7621_soft(*, cases: int = 16, controls: int = 9) -> str:
    """GSE7621-style SOFT text: the disease label lives in an UNNAMED characteristics line."""
    samples: list[dict[str, Any]] = []
    for index in range(controls):
        samples.append(
            {
                "gsm": f"GSM1843{index:02d}",
                "title": f"control {index + 1}",
                "characteristics": [PD_CONTROL_LINE],
                "source_name": "substantia nigra",
                "platform_id": "GPL570",
            }
        )
    for index in range(cases):
        samples.append(
            {
                "gsm": f"GSM1844{index:02d}",
                "title": f"PD {index + 1}",
                "characteristics": [PD_CASE_LINE],
                "source_name": "substantia nigra",
                "platform_id": "GPL570",
            }
        )
    return soft_series(
        "GSE7621",
        title="Human substantia nigra, Parkinson disease and control",
        summary="Whole genome expression of postmortem substantia nigra.",
        samples=samples,
    )


AD_LABEL = "Alzheimer's disease"
CONTROL_LABEL = "normal"
GSE48350_REGIONS = ("hippocampus", "entorhinal cortex")


def gse48350_soft(*, donors: int = 6, regions: Sequence[str] = GSE48350_REGIONS) -> str:
    """GSE48350-style SOFT text: several brain regions per individual, plus an undocumented code field."""
    samples: list[dict[str, Any]] = []
    for donor in range(donors):
        code = f"{10 + donor}, A{chr(ord('A') + donor)}"  # "10, AA": a code with no legend
        diagnosis = AD_LABEL if donor < donors // 2 else CONTROL_LABEL
        for region_index, region in enumerate(regions):
            samples.append(
                {
                    "gsm": f"GSM11{donor:02d}{region_index}",
                    "title": f"{region} donor {donor}",
                    "characteristics": [
                        f"individual: {code}",
                        f"diagnosis: {diagnosis}",
                        f"brain region: {region}",
                        f"age: {70 + donor}",
                        f"sex: {'M' if donor % 2 else 'F'}",
                    ],
                    "source_name": f"{region}; {diagnosis}",
                    "platform_id": "GPL570",
                }
            )
    return soft_series(
        "GSE48350",
        title="Aging and Alzheimer brain regions",
        summary="Four brain regions per individual.",
        samples=samples,
    )


def big_series_soft(*, n_samples: int = 1200, accession: str = "GSE999999") -> str:
    """A series with over a thousand samples: two samples per donor, mixed platforms, a collinear scan date."""
    samples: list[dict[str, Any]] = []
    for index in range(n_samples):
        donor = index // 2
        diagnosis = AD_LABEL if donor % 2 == 0 else CONTROL_LABEL
        samples.append(
            {
                "gsm": f"GSM9{index:06d}",
                "title": f"sample {index} of a very long and wordy sample title for budget testing",
                "characteristics": [
                    f"individual: D{donor:05d}",
                    f"diagnosis: {diagnosis}",
                    "brain region: hippocampus",
                    f"age: {60 + donor % 30}",
                    f"sex: {'M' if donor % 2 else 'F'}",
                    f"scan date: {'2011-04-01' if diagnosis == AD_LABEL else '2012-09-02'}",
                ],
                "source_name": "hippocampus",
                "platform_id": "GPL570" if index % 2 == 0 else "GPL571",
            }
        )
    return soft_series(accession, title="A very large series", samples=samples)


def geo_router(soft_text: str, *, counts: bool = True, extra: Mapping[str, Any] | None = None) -> Router:
    """A Router that serves one series' SOFT text and answers the NCBI-counts HEAD check."""
    routes: dict[str, Any] = {
        "www.ncbi.nlm.nih.gov/geo/query/acc.cgi": text_response(soft_text),
        "www.ncbi.nlm.nih.gov/geo/download": httpx.Response(200 if counts else 404),
    }
    routes.update(extra or {})
    return Router(routes)


# --------------------------------------------------------------------------- HGNC / MyGene payloads


def hgnc_docs(*docs: Mapping[str, Any]) -> dict[str, Any]:
    """An HGNC REST response envelope."""
    return {"responseHeader": {"status": 0}, "response": {"numFound": len(docs), "docs": [dict(d) for d in docs]}}


def hgnc_gene(
    *,
    symbol: str = "GBA1",
    hgnc_id: str = "HGNC:4177",
    ensembl_id: str | None = "ENSG00000177628",
    prev_symbol: Any = ("GBA",),
    alias_symbol: Any = ("glucocerebrosidase",),
) -> dict[str, Any]:
    """One HGNC `fetch` document."""
    doc: dict[str, Any] = {"hgnc_id": hgnc_id, "symbol": symbol}
    if ensembl_id is not None:
        doc["ensembl_gene_id"] = ensembl_id
    if prev_symbol is not None:
        doc["prev_symbol"] = list(prev_symbol) if isinstance(prev_symbol, (list, tuple)) else prev_symbol
    if alias_symbol is not None:
        doc["alias_symbol"] = list(alias_symbol) if isinstance(alias_symbol, (list, tuple)) else alias_symbol
    return doc


GBA1_HGNC_ROUTES: dict[str, Any] = {
    "rest.genenames.org/fetch/symbol": json_response(hgnc_docs(hgnc_gene())),
    "mygene.info": json_response(
        {"hits": [{"symbol": "GBA1", "entrezgene": 2629, "ensembl": {"gene": "ENSG00000177628"}, "HGNC": "4177"}]}
    ),
}


# --------------------------------------------------------------------------- GTEx payloads

GBA1_ENSEMBL = "ENSG00000177628"
GBA1_GENCODE_V26 = "ENSG00000177628.15"  # verified live, contract 13.3
GBA1_GENCODE_V39 = "ENSG00000177628.16"
BRAIN_CORTEX_MEDIAN = 10.6011  # verified live, contract 13.3


def gtex_reference_gene(gencode_id: str = GBA1_GENCODE_V39, symbol: str = "GBA") -> dict[str, Any]:
    return {"data": [{"gencodeId": gencode_id, "geneSymbol": symbol, "chromosome": "chr1"}]}


def gtex_tissue_sites() -> dict[str, Any]:
    return {
        "data": [
            {
                "tissueSiteDetailId": "Brain_Cortex",
                "tissueSiteDetail": "Brain - Cortex",
                "rnaSeqSampleSummary": {"totalCount": 270},
            },
            {
                "tissueSiteDetailId": "Brain_Substantia_nigra",
                "tissueSiteDetail": "Brain - Substantia nigra",
                "rnaSeqSampleSummary": {"totalCount": 183},
            },
            {"tissueSiteDetailId": "Liver", "tissueSiteDetail": "Liver", "rnaSeqSampleCount": 226},
        ]
    }


def gtex_medians(*, gencode_id: str = GBA1_GENCODE_V39) -> dict[str, Any]:
    return {
        "data": [
            {
                "tissueSiteDetailId": "Brain_Substantia_nigra",
                "median": 7.5,
                "unit": "TPM",
                "gencodeId": gencode_id,
                "geneSymbol": "GBA",
            },
            {
                "tissueSiteDetailId": "Brain_Cortex",
                "median": BRAIN_CORTEX_MEDIAN,
                "unit": "TPM",
                "gencodeId": gencode_id,
                "geneSymbol": "GBA",
            },
        ]
    }


GTEX_ROUTES: dict[str, Any] = {
    "gtexportal.org/api/v2/reference/gene": json_response(gtex_reference_gene()),
    "gtexportal.org/api/v2/dataset/tissueSiteDetail": json_response(gtex_tissue_sites()),
    "gtexportal.org/api/v2/expression/medianGeneExpression": json_response(gtex_medians()),
}


# --------------------------------------------------------------------------- GDC payloads

GBM_CASES = 617  # verified live, contract 13.3


def gdc_total(total: int) -> dict[str, Any]:
    return {"data": {"pagination": {"total": total}}}


def gdc_facet(field: str, counts: Mapping[str, int]) -> dict[str, Any]:
    return {
        "data": {
            "aggregations": {
                field: {"buckets": [{"key": key, "doc_count": count} for key, count in counts.items()]}
            }
        }
    }


def gdc_cases_handler(
    *,
    cases: int = GBM_CASES,
    facets: Mapping[str, Mapping[str, int]] | None = None,
) -> Callable[[httpx.Request], httpx.Response]:
    """Answer `/cases`: the count when `facets` is absent from the query, otherwise that field's buckets."""
    tables = {field: dict(counts) for field, counts in (facets or {}).items()}

    def handler(request: httpx.Request) -> httpx.Response:
        field = request.url.params.get("facets")
        if not field:
            return json_response(gdc_total(cases))
        return json_response(gdc_facet(field, tables.get(field, {})))

    return handler


def gdc_routes(
    *,
    cases: int = GBM_CASES,
    files: int = 391,
    mapping_fields: Sequence[str] = ("samples.sample_type", "disease_type", "primary_site"),
    facets: Mapping[str, Mapping[str, int]] | None = None,
    data_release: str = "46.0",
) -> dict[str, Any]:
    table = facets if facets is not None else {
        "samples.sample_type": {"Primary Tumor": 592, "Solid Tissue Normal": 25},
        "disease_type": {"Gliomas": cases},
        "primary_site": {"Brain": cases},
    }
    return {
        "api.gdc.cancer.gov/status": json_response({"data_release": data_release, "status": "OK"}),
        "api.gdc.cancer.gov/cases/_mapping": json_response({"fields": list(mapping_fields)}),
        "api.gdc.cancer.gov/files": json_response(gdc_total(files)),
        "api.gdc.cancer.gov/cases": gdc_cases_handler(cases=cases, facets=table),
    }
