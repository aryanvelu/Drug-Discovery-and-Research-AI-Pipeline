"""The whole ingest pipeline against REAL Postgres (contract 12.2). Skipped unless RUN_DB_TESTS=1.

NCBI is still faked (httpx.MockTransport) and the embedder is the deterministic FakeEmbedder: no network, no
API keys. Each test owns a throw-away database (`temp_db_dsn`), because an ingested paper is committed and the
chunks it writes are what later agents cite.
"""
from __future__ import annotations

import re
from typing import Any

import pytest

from bioagents.config import EMBEDDING_DIM
from bioagents.ingest import ingest_gene, ingest_query
from bioagents.llm.errors import LLMServerError
from bioagents.retrieval.guard import verify_quote
from tests.ingest.helpers import CC_BY, CountingEmbedder, jats_body, paper
from tests.literature.helpers import pubmed_set

pytestmark = pytest.mark.db

QUERY = '("LRRK2"[Title/Abstract]) AND (Alzheimer*[Title/Abstract])'
ABSTRACT = "LRRK2 levels were elevated in patient cerebrospinal fluid samples."
BODY = (
    "The APOE4 allele was enriched in carriers, and soft­hyphenated words, curly “quotes”, 10² copies "
    "and a non breaking space all appear in this paragraph of the licensed full text."
)


def rows(conn: Any, sql: str, params: tuple[Any, ...] | None = None) -> list[dict[str, Any]]:
    return conn.execute(sql, params).fetchall()


def count(conn: Any, table: str) -> int:
    return conn.execute(f"SELECT count(*) AS n FROM {table}").fetchone()["n"]  # noqa: S608 - test literal


class FailingEmbedder:
    """Embeds everything except texts holding `marker`, where it fails like a provider outage."""

    def __init__(self, marker: str) -> None:
        self.dim = EMBEDDING_DIM
        self.marker = marker
        self._inner = CountingEmbedder()

    def embed(self, texts: list[str]) -> list[list[float]]:
        if any(self.marker in text for text in texts):
            raise LLMServerError("embedding service unavailable")
        return self._inner.embed(texts)


# ------------------------------------------------------------------ the normal path


def test_one_paper_with_full_text_lands_in_documents_and_chunks(ingest_conn, make_ncbi) -> None:
    client, _ = make_ncbi(
        search_ids=["40000001"],
        articles=pubmed_set(paper("40000001", abstract=ABSTRACT, pmcid="PMC777")),
        oa_uids={"777"},
        jats={"777": jats_body(license_url=CC_BY, sections=(("Results", BODY),))},
    )
    embedder = CountingEmbedder()
    report = ingest_query(ingest_conn, client, embedder, QUERY, max_results=5)

    assert (report.found, report.new_documents, report.full_text_documents, report.chunks) == (1, 1, 1, 2)
    assert report.failures == []
    (document,) = rows(ingest_conn, "SELECT * FROM documents")
    assert document["pmid"] == "40000001" and document["pmcid"] == "PMC777"
    assert document["source"] == "pmc" and document["has_full_text"] is True
    assert document["license"] == "CC BY 4.0" and document["pub_year"] == 2023
    chunks = rows(ingest_conn, "SELECT * FROM chunks ORDER BY chunk_index")
    assert [c["section"] for c in chunks] == ["abstract", "results"]
    assert all(c["evidence_tier"] == "literature" for c in chunks)
    assert all(len(c["embedding"].to_list()) == EMBEDDING_DIM for c in chunks)
    assert [list(c["gene_ids"]) for c in chunks] == [["HGNC:18618"], ["HGNC:18618", "HGNC:613"]]
    assert len(embedder.calls) == 1 and len(embedder.texts) == 2


def test_stored_chunks_stay_quotable_word_for_word(ingest_conn, make_ncbi) -> None:
    """The point of the exact-slice rule: a quote taken from a stored chunk must verify against it."""
    client, _ = make_ncbi(
        search_ids=["40000001"],
        articles=pubmed_set(paper("40000001", abstract=ABSTRACT, pmcid="PMC777")),
        oa_uids={"777"},
        jats={"777": jats_body(license_url=CC_BY, sections=(("Results", BODY),))},
    )
    ingest_query(ingest_conn, client, CountingEmbedder(), QUERY)
    for chunk in rows(ingest_conn, "SELECT text FROM chunks ORDER BY chunk_index"):
        words = re.findall(r"\S+", chunk["text"])
        for size in (3, 7):
            for start in range(0, max(1, len(words) - size), 3):
                quote = " ".join(words[start : start + size])
                assert verify_quote(quote, chunk["text"]).ok, quote


# ------------------------------------------------------------------ idempotence (no embedding spend)


def test_a_second_ingest_of_the_same_paper_stores_and_embeds_nothing(ingest_conn, make_ncbi) -> None:
    client, service = make_ncbi(
        search_ids=["40000001"],
        articles=pubmed_set(paper("40000001", abstract=ABSTRACT, pmcid="PMC777")),
        oa_uids={"777"},
        jats={"777": jats_body(license_url=CC_BY, sections=(("Results", BODY),))},
    )
    embedder = CountingEmbedder()
    first = ingest_query(ingest_conn, client, embedder, QUERY)
    assert (first.new_documents, first.chunks, first.skipped_existing) == (1, 2, 0)
    calls_after_first = len(embedder.calls)
    requests_after_first = len(service.requests)

    second = ingest_query(ingest_conn, client, embedder, QUERY)

    assert (second.new_documents, second.chunks, second.skipped_existing) == (0, 0, 1)
    assert second.failures == []
    assert len(embedder.calls) == calls_after_first, "the paper must not be embedded again"
    assert count(ingest_conn, "documents") == 1 and count(ingest_conn, "chunks") == 2
    # Only the search and the metadata fetch happen again; the licensed full text is never re-fetched.
    assert len(service.requests) == requests_after_first + 2


def test_a_paper_already_present_without_chunks_is_ingested_and_the_row_is_reused(ingest_conn, make_ncbi) -> None:
    ingest_conn.execute(
        "INSERT INTO documents (source, pmid, title, pub_year) VALUES ('pubmed', '40000001', 'Older title', 2023)"
    )
    ingest_conn.commit()
    client, _ = make_ncbi(search_ids=["40000001"], articles=pubmed_set(paper("40000001", abstract=ABSTRACT)))
    report = ingest_query(ingest_conn, client, CountingEmbedder(), QUERY)
    assert report.new_documents == 1 and report.skipped_existing == 0
    assert count(ingest_conn, "documents") == 1
    (document,) = rows(ingest_conn, "SELECT * FROM documents")
    assert document["title"].startswith("LRRK2 kinase activity")  # refreshed, not duplicated
    assert count(ingest_conn, "chunks") == 1


# ------------------------------------------------------------------ failure isolation in the database


def test_a_failed_paper_leaves_no_rows_and_the_others_are_committed(ingest_conn, make_ncbi) -> None:
    papers = [
        paper("40000001", abstract="First paper about LRRK2 in patients."),
        paper("40000002", abstract="Second paper about POISON content."),
        paper("40000003", abstract="Third paper about MAPT pathology."),
    ]
    client, _ = make_ncbi(search_ids=["40000001", "40000002", "40000003"], articles=pubmed_set(*papers))
    report = ingest_query(ingest_conn, client, FailingEmbedder("POISON"), QUERY)

    assert report.new_documents == 2 and report.chunks == 2
    assert len(report.failures) == 1 and "40000002" in report.failures[0]
    assert sorted(r["pmid"] for r in rows(ingest_conn, "SELECT pmid FROM documents")) == ["40000001", "40000003"]
    assert count(ingest_conn, "chunks") == 2


def test_an_ingested_paper_is_visible_to_another_connection_at_once(ingest_conn, make_ncbi, second_conn) -> None:
    client, _ = make_ncbi(search_ids=["40000001"], articles=pubmed_set(paper("40000001", abstract=ABSTRACT)))
    ingest_query(ingest_conn, client, CountingEmbedder(), QUERY)
    assert count(second_conn(), "chunks") == 1  # each paper commits on its own


# ------------------------------------------------------------------ ingest_gene against the seeded genes


def test_ingest_gene_uses_the_seeded_gene_row(ingest_conn, make_ncbi) -> None:
    client, service = make_ncbi(
        search_ids=["40000001"],
        articles=pubmed_set(paper("40000001", abstract="APOE4 carriers had a higher burden.")),
    )
    report = ingest_gene(ingest_conn, client, CountingEmbedder(), "APOE", max_results=1)
    term = service.calls("esearch.fcgi", "pubmed")[0]["term"]
    assert '"APOE"[Title/Abstract]' in term and '"apolipoprotein E"[Title/Abstract]' in term
    assert report.new_documents == 1
    (chunk,) = rows(ingest_conn, "SELECT gene_ids FROM chunks")
    # APOE from the abstract's "APOE4" (an alias added by migration 0003) and LRRK2 from the default title, which
    # contract 12.2 says tags every chunk of that document. Sorted HGNC ids, so LRRK2 comes first.
    assert list(chunk["gene_ids"]) == ["HGNC:18618", "HGNC:613"]


def test_ingest_gene_refuses_a_gene_that_is_not_in_the_table(ingest_conn, make_ncbi) -> None:
    client, service = make_ncbi()
    with pytest.raises(ValueError, match="unknown gene"):
        ingest_gene(ingest_conn, client, CountingEmbedder(), "NOTAGENE")
    assert service.requests == []
    assert count(ingest_conn, "documents") == 0
