"""Deterministic ingestion: PubMed search, licence-checked full text, chunk, tag, embed, store (contract section 12.2).

The PubMed syntax used by build_gene_query (field tags, trailing `*` wildcard with at least 4 leading characters)
was checked against https://pubmed.ncbi.nlm.nih.gov/help/ on 2026-10-31.
"""
from __future__ import annotations

import logging
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from typing import Any

import psycopg
from psycopg import Connection
from pydantic import BaseModel

from bioagents.config import MAX_RESULTS_CAP, MIN_PUB_YEAR
from bioagents.ingest.chunker import chunk_sections
from bioagents.ingest.store import document_has_chunks, insert_chunks, upsert_document
from bioagents.ingest.tagger import GeneTerm, load_gene_terms, tag_genes
from bioagents.literature import (
    Article,
    NCBIClient,
    Section,
    fetch_articles,
    fetch_pmc_fulltext,
    search_pubmed,
)
from bioagents.retrieval.embedder import Embedder
from bioagents.steplog import StepLogger
from bioagents.steplog.logger import StepHandle

_log = logging.getLogger(__name__)

_MAX_FAILURE_DETAIL_CHARS = 200
_ABSTRACT_SECTION = "abstract"

DISEASE_SCOPE = (
    'Alzheimer*[Title/Abstract] OR Parkinson*[Title/Abstract] OR "amyotrophic lateral sclerosis"[Title/Abstract] '
    'OR "ALS"[Title/Abstract] OR Huntington*[Title/Abstract]'
)
# Excludes only records indexed as animal-only, so recent papers not yet MeSH-indexed are kept.
HUMAN_SCOPE_EXCLUSION = "NOT (animals[MeSH Terms] NOT humans[MeSH Terms])"


class IngestReport(BaseModel):
    """What one ingest call did."""

    query: str
    found: int
    new_documents: int
    skipped_existing: int
    full_text_documents: int
    chunks: int
    failures: list[str]


def build_gene_query(symbol: str, aliases: Sequence[str] = ()) -> str:
    """PubMed query for a gene's symbol and aliases within the disease and human scope."""
    terms: list[str] = []
    seen: set[str] = set()
    for raw in (symbol, *aliases):
        if not isinstance(raw, str) or not raw.strip():
            raise ValueError("gene terms must be non-empty strings")
        term = raw.strip()
        if any(ch in term for ch in '"[]()'):  # would change the meaning of the query
            raise ValueError(f"gene term contains a PubMed syntax character: {term!r}")
        if term.casefold() not in seen:  # PubMed is case-insensitive
            seen.add(term.casefold())
            terms.append(term)
    gene_clause = " OR ".join(f'"{term}"[Title/Abstract]' for term in terms)
    return f"({gene_clause}) AND ({DISEASE_SCOPE}) {HUMAN_SCOPE_EXCLUSION}"


def _describe_failure(exc: Exception) -> str:
    """Short failure text for a report; driver messages can name the DSN, so database errors give only their type."""
    if isinstance(exc, psycopg.Error):
        return f"database error ({type(exc).__name__})"
    return f"{type(exc).__name__}: {str(exc)[:_MAX_FAILURE_DETAIL_CHARS]}"


@contextmanager
def _step(logger: StepLogger | None, name: str, inputs: dict[str, Any]) -> Iterator[StepHandle]:
    """Log the block as one step when a logger is given (rule 6)."""
    if logger is None:
        yield StepHandle()
        return
    with logger.timed("tool", name, inputs) as handle:
        yield handle


def _rollback_quietly(conn: Connection[Any]) -> None:
    try:
        conn.rollback()
    except Exception:  # noqa: BLE001 - a dead connection must not hide the original failure
        _log.warning("rollback failed")


def _article_label(article: Article) -> str:
    return f"PMID {article.pmid}" if article.pmid else f"{article.pmcid}"


def _with_full_text(ncbi: NCBIClient, article: Article, report: IngestReport) -> tuple[Article, list[Section]]:
    """The article plus its licensed body sections; no permission or a failed fetch means abstract only."""
    if not article.pmcid:
        return article, []
    try:
        info, sections = fetch_pmc_fulltext(ncbi, article.pmcid)  # one call behind pmc_open_access_info's gate
    except Exception as exc:  # noqa: BLE001 - the abstract is still worth having; the report says what happened
        _log.warning("full text fetch failed for %s: %s", article.pmcid, type(exc).__name__)
        report.failures.append(f"{_article_label(article)}: abstract only, full text failed: {_describe_failure(exc)}")
        return article, []
    if info is None:
        return article, []
    return article.model_copy(update={"license": info.license, "has_full_text": bool(sections)}), sections


def _sections_to_chunk(article: Article, body: Sequence[Section]) -> list[Section]:
    """Abstract parts (journal labels replaced by `abstract`, text untouched), then the licensed body."""
    abstract = [Section(name=_ABSTRACT_SECTION, text=s.text) for s in article.abstract_sections]
    return [*abstract, *body]


def _index_article(
    conn: Connection[Any],
    ncbi: NCBIClient,
    embedder: Embedder,
    article: Article,
    genes: Sequence[GeneTerm],
    report: IngestReport,
) -> None:
    """Index one paper in its own transaction. Slow network calls run before the transaction starts."""
    already_indexed = document_has_chunks(conn, article.pmid, article.pmcid)
    conn.commit()
    if already_indexed:
        report.skipped_existing += 1
        return
    enriched, body = _with_full_text(ncbi, article, report)
    # The embedder goes in so chunks are sized by its own tokenizer: an over-long chunk is refused, not
    # truncated (contract 18.12), so the producer has to respect the limit of the model that will embed it.
    drafts = chunk_sections(_sections_to_chunk(enriched, body), embedder=embedder)
    if not drafts:
        report.failures.append(f"{_article_label(article)}: no abstract or licensed full text to index; not stored")
        return
    embeddings = embedder.embed([draft.text for draft in drafts])
    gene_ids = [tag_genes(draft.text, article.title, genes) for draft in drafts]
    document_id, _ = upsert_document(conn, enriched, "pmc" if enriched.has_full_text else "pubmed")
    insert_chunks(conn, document_id, drafts, embeddings, gene_ids, embedding_dim=embedder.dim)
    conn.commit()
    report.new_documents += 1
    report.full_text_documents += int(enriched.has_full_text)
    report.chunks += len(drafts)


def _check_query_args(query: str, max_results: int) -> None:
    if not isinstance(query, str) or not query.strip():
        raise ValueError("query must be a non-empty string")
    if isinstance(max_results, bool) or not isinstance(max_results, int) or not 1 <= max_results <= MAX_RESULTS_CAP:
        raise ValueError(f"max_results must be an integer from 1 to {MAX_RESULTS_CAP}")


def _load_genes(conn: Connection[Any], report: IngestReport) -> list[GeneTerm] | None:
    """Gene terms for tagging; on failure the report says so and None stops the run (untagged chunks are worse)."""
    try:
        genes = load_gene_terms(conn)
        conn.commit()
        return genes
    except Exception as exc:  # noqa: BLE001
        _rollback_quietly(conn)
        report.failures.append(f"loading gene terms: {_describe_failure(exc)}")
        return None


def _search(
    ncbi: NCBIClient,
    query: str,
    max_results: int,
    min_year: int,
    report: IngestReport,
    logger: StepLogger | None,
) -> list[Article]:
    """Search and fetch metadata; a failure is reported, so it cannot be mistaken for "no papers found"."""
    try:
        inputs = {"query": query, "max_results": max_results, "min_year": min_year}
        with _step(logger, "pubmed_search", inputs) as handle:
            pmids = search_pubmed(ncbi, query, max_results=max_results, min_year=min_year)
            report.found = len(pmids)
            articles = fetch_articles(ncbi, pmids, min_year=min_year) if pmids else []
            handle.set_output({"pmids": pmids, "articles": len(articles)})
        return articles
    except Exception as exc:  # noqa: BLE001
        report.failures.append(f"PubMed search: {_describe_failure(exc)}")
        return []


def ingest_query(
    conn: Connection[Any],
    ncbi: NCBIClient,
    embedder: Embedder,
    query: str,
    *,
    max_results: int = 10,
    min_year: int = MIN_PUB_YEAR,
    logger: StepLogger | None = None,
) -> IngestReport:
    """Ingest up to `max_results` papers matching a PubMed query; each paper commits or fails on its own.

    `max_results` is 1..MAX_RESULTS_CAP and `min_year` the publication-date floor (`Settings.min_pub_year`).
    `conn` must not hold uncommitted work: it is committed and rolled back here. A bad `query` or
    `max_results` raises ValueError before anything runs; a `min_year` outside the allowed range is
    refused by the search itself and arrives as an entry in the report's `failures`, as NCBI, embedding
    and database failures do.
    """
    _check_query_args(query, max_results)
    report = IngestReport(
        query=query, found=0, new_documents=0, skipped_existing=0, full_text_documents=0, chunks=0, failures=[]
    )
    genes = _load_genes(conn, report)
    if genes is None:
        return report
    for article in _search(ncbi, query, max_results, min_year, report, logger):
        try:
            with _step(logger, "ingest_document", {"pmid": article.pmid, "pmcid": article.pmcid}) as handle:
                _index_article(conn, ncbi, embedder, article, genes, report)
                handle.set_output({"chunks_so_far": report.chunks, "new_documents_so_far": report.new_documents})
        except Exception as exc:  # noqa: BLE001 - one bad paper must not stop the others
            _rollback_quietly(conn)
            _log.warning("ingest failed for %s: %s", _article_label(article), type(exc).__name__)
            report.failures.append(f"{_article_label(article)}: {_describe_failure(exc)}")
    return report


def _find_gene(conn: Connection[Any], symbol_or_hgnc: str) -> dict[str, Any] | None:
    with conn.cursor() as cur:
        cur.execute(
            "SELECT symbol, aliases FROM genes WHERE symbol = %(id)s OR hgnc_id = %(id)s", {"id": symbol_or_hgnc}
        )
        return cur.fetchone()


def ingest_gene(
    conn: Connection[Any],
    ncbi: NCBIClient,
    embedder: Embedder,
    symbol_or_hgnc: str,
    *,
    max_results: int = 10,
    min_year: int = MIN_PUB_YEAR,
    logger: StepLogger | None = None,
) -> IngestReport:
    """Ingest papers for a gene in the `genes` table, named by exact symbol or HGNC id; unknown -> ValueError."""
    gene = _find_gene(conn, symbol_or_hgnc)
    conn.commit()
    if gene is None:
        raise ValueError(f"unknown gene: {symbol_or_hgnc!r}")
    query = build_gene_query(gene["symbol"], gene["aliases"])
    return ingest_query(conn, ncbi, embedder, query, max_results=max_results, min_year=min_year, logger=logger)
