"""Helpers for the bioagents.ingest tests: a fake NCBI service, a fake document store, counting embedders.

Nothing here touches the network, a real NCBI service or an LLM. HTTP answers are built from the real NCBI
samples in tests/literature/fixtures and the small XML builders in tests/literature/helpers.py.
"""
from __future__ import annotations

import re
from typing import Any

import httpx

from bioagents.config import EMBEDDING_DIM
from bioagents.ingest.tagger import GeneTerm
from bioagents.literature.models import Article, Section
from tests.literature.helpers import esearch_xml, jats_article, license_block, pubmed_article, pubmed_set

CC_BY = "https://creativecommons.org/licenses/by/4.0/"
PUBLISHER_LICENSE = "https://publisher.example/terms"

GENES = [
    GeneTerm(hgnc_id="HGNC:18618", terms=["LRRK2", "PARK8"]),
    GeneTerm(hgnc_id="HGNC:613", terms=["APOE", "ApoE", "APOE4"]),
    GeneTerm(hgnc_id="HGNC:6893", terms=["MAPT", "tau protein"]),
]
GENE_ROWS = [
    {"hgnc_id": g.hgnc_id, "symbol": g.terms[0], "aliases": g.terms[1:]} for g in GENES
]


def xml_response(body: str | bytes, status: int = 200, headers: dict[str, str] | None = None) -> httpx.Response:
    """A canned HTTP response carrying XML (same shape as the literature tests use)."""
    head = {"content-type": "text/xml; charset=UTF-8"}
    head.update(headers or {})
    return httpx.Response(status, content=body.encode("utf-8") if isinstance(body, str) else body, headers=head)


# ------------------------------------------------------------------ PubMed / PMC XML builders


def abstract_xml(*parts: str | tuple[str, str]) -> str:
    """Inner XML of <Abstract>: plain strings become unlabelled parts, (label, text) a structured one."""
    out = []
    for part in parts:
        if isinstance(part, tuple):
            out.append(f'<AbstractText Label="{part[0]}">{part[1]}</AbstractText>')
        else:
            out.append(f"<AbstractText>{part}</AbstractText>")
    return "".join(out)


def paper(
    pmid: str = "40000001",
    *,
    title: str = "LRRK2 kinase activity in Alzheimer disease",
    abstract: str | None = "LRRK2 levels were elevated in patient cerebrospinal fluid samples.",
    pmcid: str | None = None,
    doi: str | None = "10.1000/test.1",
    year: str = "2023",
) -> str:
    """One <PubmedArticle> with the parts the ingest pipeline reads."""
    ids = f'<ArticleId IdType="pubmed">{pmid}</ArticleId>'
    if doi:
        ids += f'<ArticleId IdType="doi">{doi}</ArticleId>'
    if pmcid:
        ids += f'<ArticleId IdType="pmc">{pmcid}</ArticleId>'
    return pubmed_article(
        pmid,
        title=title,
        pub_date=f"<Year>{year}</Year><Month>Mar</Month><Day>05</Day>",
        abstract=abstract_xml(abstract) if abstract is not None else None,
        authors="<Author><LastName>Smith</LastName><ForeName>Ada</ForeName></Author>",
        article_ids=ids,
    )


def jats_body(
    *, license_url: str | None = CC_BY, sections: tuple[tuple[str, str], ...] = (("Results", "The APOE4 allele was enriched."),)
) -> str:
    """A JATS article for a PMC id with a machine-readable licence and one <sec> per section."""
    body = "".join(f"<sec><title>{name}</title><p>{text}</p></sec>" for name, text in sections)
    permissions = license_block(license_url) if license_url is not None else "<copyright-statement>All rights reserved.</copyright-statement>"
    return jats_article(pmcid=None, permissions=permissions, body=body)


# ------------------------------------------------------------------ fake NCBI service


def _answer(item: Any, request: httpx.Request) -> httpx.Response:
    if isinstance(item, BaseException):
        raise item
    if callable(item):
        return item(request)
    if isinstance(item, httpx.Response):
        return item
    return xml_response(item)


class FakeNCBI:
    """`httpx.MockTransport` handler for E-utilities: PubMed search/fetch and the PMC open-access gate.

    Every slot accepts an XML string, an `httpx.Response`, an Exception (raised, like a network failure) or a
    callable taking the request. `oa_uids` is the set of numeric PMC ids inside the Open Access subset.
    """

    def __init__(
        self,
        *,
        search_ids: list[str] | None = None,
        search: Any = None,
        articles: Any = None,
        oa_uids: set[str] | None = None,
        oa_search: Any = None,
        jats: dict[str, Any] | None = None,
    ) -> None:
        self.search = search if search is not None else esearch_xml(list(search_ids or []))
        self.articles = articles if articles is not None else pubmed_set()
        self.oa_uids = set(oa_uids or ())
        self.oa_search = oa_search
        self.jats: dict[str, Any] = jats or {}
        self.requests: list[httpx.Request] = []

    # -- what tests inspect ------------------------------------------------
    @property
    def params(self) -> list[dict[str, str]]:
        return [dict(r.url.params) for r in self.requests]

    def calls(self, path: str, db: str) -> list[dict[str, str]]:
        """Parameters of every request to `path` (e.g. "esearch.fcgi") for database `db`."""
        return [
            dict(r.url.params)
            for r in self.requests
            if r.url.path.endswith(path) and dict(r.url.params).get("db") == db
        ]

    @property
    def pubmed_terms(self) -> list[str]:
        return [p["term"] for p in self.calls("esearch.fcgi", "pubmed")]

    # -- the transport handler ---------------------------------------------
    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        params = dict(request.url.params)
        path = request.url.path
        db = params.get("db")
        if path.endswith("esearch.fcgi") and db == "pubmed":
            return _answer(self.search, request)
        if path.endswith("efetch.fcgi") and db == "pubmed":
            return _answer(self.articles, request)
        if path.endswith("esearch.fcgi") and db == "pmc":
            if self.oa_search is not None:
                return _answer(self.oa_search, request)
            match = re.match(r"([0-9]+)\[uid\]", params.get("term", ""))
            uid = match.group(1) if match else ""
            return xml_response(esearch_xml([uid] if uid in self.oa_uids else []))
        if path.endswith("efetch.fcgi") and db == "pmc":
            uid = params.get("id", "")
            if uid not in self.jats:
                raise AssertionError(f"unexpected PMC efetch for {uid!r}")
            return _answer(self.jats[uid], request)
        raise AssertionError(f"unexpected request: {path} {params}")


# ------------------------------------------------------------------ fake document store


class FakeStore:
    """Answers the SQL that `bioagents.ingest` issues, in memory, so the pipeline can run without Postgres.

    `on_execute(sql, params)` is called before every statement and may raise to simulate a database failure.
    """

    def __init__(
        self,
        *,
        genes: list[dict[str, Any]] | None = None,
        indexed: set[str] | None = None,
        on_execute: Any = None,
    ) -> None:
        self.genes = GENE_ROWS if genes is None else genes
        self.indexed = set(indexed or ())  # PMIDs/PMCIDs that already have chunks
        self.on_execute = on_execute
        self.documents: list[dict[str, Any]] = []
        self.chunks: list[dict[str, Any]] = []
        self.updates: list[dict[str, Any]] = []
        self.statements: list[str] = []

    @property
    def chunk_texts(self) -> list[str]:
        return [c["text"] for c in self.chunks]

    def __call__(self, sql: str, params: Any) -> list[dict[str, Any]]:
        self.statements.append(sql)
        if self.on_execute is not None:
            self.on_execute(sql, params)
        if "FROM genes WHERE" in sql:
            wanted = params["id"]
            rows = [g for g in self.genes if wanted in (g["symbol"], g["hgnc_id"])]
            return [{"symbol": r["symbol"], "aliases": list(r["aliases"])} for r in rows[:1]]
        if "FROM genes" in sql:
            return [dict(g) for g in self.genes]
        if "FROM documents d" in sql:  # document_has_chunks
            hit = any(v is not None and v in self.indexed for v in (params["pmid"], params["pmcid"]))
            return [{"exists": 1}] if hit else []
        if sql.strip().startswith("INSERT INTO documents"):
            if any(d["pmid"] is not None and d["pmid"] == params["pmid"] for d in self.documents):
                return []  # unique violation swallowed by ON CONFLICT DO NOTHING
            row = {**params, "id": len(self.documents) + 1}
            self.documents.append(row)
            return [{"id": row["id"]}]
        if sql.strip().startswith("SELECT id FROM documents"):
            return [
                {"id": d["id"]}
                for d in self.documents
                if (params["pmid"] is not None and d["pmid"] == params["pmid"])
                or (params["pmcid"] is not None and d["pmcid"] == params["pmcid"])
            ]
        if sql.strip().startswith("UPDATE documents"):
            self.updates.append(dict(params))
            return []
        if sql.strip().startswith("INSERT INTO chunks"):
            row = {**params, "id": len(self.chunks) + 1}
            self.chunks.append(row)
            return [{"id": row["id"]}]
        raise AssertionError(f"unexpected SQL: {sql[:120]}")


class CountingEmbedder:
    """FakeEmbedder with a call and text tally, so a test can prove nothing was embedded twice."""

    def __init__(self, dim: int = EMBEDDING_DIM) -> None:
        from bioagents.retrieval.embedder import FakeEmbedder

        self._inner = FakeEmbedder(dim)
        self.dim = dim
        self.calls: list[list[str]] = []

    @property
    def texts(self) -> list[str]:
        return [text for call in self.calls for text in call]

    def embed(self, texts: list[str]) -> list[list[float]]:
        self.calls.append(list(texts))
        return self._inner.embed(texts)


class BadLengthEmbedder:
    """Returns vectors of the wrong length (a model or config mismatch)."""

    def __init__(self, length: int = 8, dim: int = EMBEDDING_DIM) -> None:
        self.dim = dim
        self.length = length

    def embed(self, texts: list[str]) -> list[list[float]]:
        return [[0.1] * self.length for _ in texts]


def article(
    pmid: str | None = "40000001",
    *,
    pmcid: str | None = None,
    title: str = "A paper about LRRK2",
    abstract: str | None = "An abstract sentence about LRRK2.",
    **overrides: Any,
) -> Article:
    """An Article as the PubMed parser would produce it."""
    fields: dict[str, Any] = {
        "pmid": pmid,
        "pmcid": pmcid,
        "doi": "10.1000/test.1",
        "title": title,
        "authors": [],
        "journal": "Journal of Tests",
        "pub_year": 2023,
        "pub_date": None,
        "abstract_sections": [Section(name="abstract", text=abstract)] if abstract is not None else [],
        "license": None,
        "has_full_text": False,
        "url": f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/",
    }
    fields.update(overrides)
    return Article(**fields)
