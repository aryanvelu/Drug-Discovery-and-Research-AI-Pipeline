"""Writes documents and chunks to Postgres (contract section 12.2). The caller owns the transaction: nothing here commits."""
from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Literal

from pgvector import Vector
from psycopg import Connection
from psycopg.types.json import Jsonb

from bioagents.config import EMBEDDING_DIM
from bioagents.ingest.chunker import ChunkDraft
from bioagents.literature.models import Article

_LITERATURE_TIER = "literature"

_INSERT_DOCUMENT = """
INSERT INTO documents (source, pmid, pmcid, doi, title, authors, journal, pub_year, pub_date, abstract, license,
                       has_full_text, url)
VALUES (%(source)s, %(pmid)s, %(pmcid)s, %(doi)s, %(title)s, %(authors)s, %(journal)s, %(pub_year)s, %(pub_date)s,
        %(abstract)s, %(license)s, %(has_full_text)s, %(url)s)
ON CONFLICT DO NOTHING
RETURNING id
"""

# A value already known is never replaced by NULL, and a paper once stored with full text stays marked as such.
_UPDATE_DOCUMENT = """
UPDATE documents SET
  source = CASE WHEN %(source)s::text = 'pmc' THEN 'pmc' ELSE source END,
  pmid = COALESCE(pmid, %(pmid)s::text),
  pmcid = COALESCE(pmcid, %(pmcid)s::text),
  doi = COALESCE(%(doi)s::text, doi),
  title = %(title)s,
  authors = %(authors)s,
  journal = COALESCE(%(journal)s::text, journal),
  pub_year = %(pub_year)s,
  pub_date = COALESCE(%(pub_date)s::date, pub_date),
  abstract = COALESCE(%(abstract)s::text, abstract),
  license = COALESCE(%(license)s::text, license),
  has_full_text = has_full_text OR %(has_full_text)s,
  url = COALESCE(%(url)s::text, url),
  fetched_at = now()
WHERE id = %(id)s
"""

_INSERT_CHUNK = """
INSERT INTO chunks (document_id, chunk_index, section, text, evidence_tier, gene_ids, embedding, token_count)
VALUES (%(document_id)s, %(chunk_index)s, %(section)s, %(text)s, %(evidence_tier)s, %(gene_ids)s, %(embedding)s,
        %(token_count)s)
RETURNING id
"""


def _document_params(article: Article, source: str) -> dict[str, Any]:
    abstract = "\n\n".join(section.text for section in article.abstract_sections)
    return {
        "source": source,
        "pmid": article.pmid,
        "pmcid": article.pmcid,
        "doi": article.doi,
        "title": article.title,
        "authors": Jsonb([author.model_dump() for author in article.authors]),
        "journal": article.journal,
        "pub_year": article.pub_year,
        "pub_date": article.pub_date,
        "abstract": abstract or None,
        "license": article.license,
        "has_full_text": article.has_full_text,
        "url": article.url,
    }


def _matching_document_ids(conn: Connection[Any], pmid: str | None, pmcid: str | None) -> list[int]:
    """Rows sharing the PMID or PMCID; a PMID match comes first."""
    with conn.cursor() as cur:
        cur.execute(
            "SELECT id FROM documents WHERE pmid = %(pmid)s OR pmcid = %(pmcid)s "
            "ORDER BY (pmid IS NOT DISTINCT FROM %(pmid)s) DESC, id",
            {"pmid": pmid, "pmcid": pmcid},
        )
        return [row["id"] for row in cur.fetchall()]


def upsert_document(conn: Connection[Any], article: Article, source: Literal["pubmed", "pmc"]) -> tuple[int, bool]:
    """Insert the paper or refresh its existing row; returns (document id, created). Does not commit."""
    if source not in ("pubmed", "pmc"):
        raise ValueError("source must be 'pubmed' or 'pmc'")
    if article.pmid is None and article.pmcid is None:
        raise ValueError("an article needs a PMID or a PMCID")
    params = _document_params(article, source)
    with conn.cursor() as cur:
        # No conflict target: pmid and pmcid are both unique, and either may already exist.
        cur.execute(_INSERT_DOCUMENT, params)
        row = cur.fetchone()
        if row is not None:
            return row["id"], True
        ids = _matching_document_ids(conn, article.pmid, article.pmcid)
        if not ids:
            raise RuntimeError("document insert conflicted but no matching row was found")
        if len(ids) > 1:  # PMID and PMCID sit on two rows: filling either in would break a unique constraint
            params = {**params, "pmid": None, "pmcid": None}
        cur.execute(_UPDATE_DOCUMENT, {**params, "id": ids[0]})
        return ids[0], False


def document_has_chunks(conn: Connection[Any], pmid: str | None, pmcid: str | None) -> bool:
    """True if a stored document with this PMID or PMCID already has chunks. Does not commit."""
    with conn.cursor() as cur:
        cur.execute(
            "SELECT 1 FROM documents d WHERE (d.pmid = %(pmid)s OR d.pmcid = %(pmcid)s) "
            "AND EXISTS (SELECT 1 FROM chunks c WHERE c.document_id = d.id) LIMIT 1",
            {"pmid": pmid, "pmcid": pmcid},
        )
        return cur.fetchone() is not None


def _check_chunk_inputs(
    drafts: Sequence[ChunkDraft],
    embeddings: Sequence[Sequence[float]],
    gene_ids_per_chunk: Sequence[Sequence[str]],
    embedding_dim: int,
) -> None:
    if isinstance(embedding_dim, bool) or not isinstance(embedding_dim, int) or embedding_dim < 1:
        raise ValueError(f"embedding_dim must be a positive integer, got {embedding_dim!r}")
    if not len(drafts) == len(embeddings) == len(gene_ids_per_chunk):
        raise ValueError("drafts, embeddings and gene_ids_per_chunk must have the same length")
    for embedding in embeddings:
        if len(embedding) != embedding_dim:
            raise ValueError(f"an embedding has {len(embedding)} values, expected {embedding_dim}")


def insert_chunks(
    conn: Connection[Any],
    document_id: int,
    drafts: Sequence[ChunkDraft],
    embeddings: Sequence[Sequence[float]],
    gene_ids_per_chunk: Sequence[Sequence[str]],
    *,
    embedding_dim: int = EMBEDDING_DIM,
) -> list[int]:
    """Store chunks as `literature` tier with their embeddings and gene tags; returns chunk ids. Does not commit.

    Every embedding must have `embedding_dim` values (the embedder's `dim`). Postgres still refuses a vector that
    does not fit the chunks.embedding column (vector(1024), migration 0005), so a mismatch there is never silent.
    """
    _check_chunk_inputs(drafts, embeddings, gene_ids_per_chunk, embedding_dim)
    chunk_ids: list[int] = []
    with conn.cursor() as cur:
        for draft, embedding, gene_ids in zip(drafts, embeddings, gene_ids_per_chunk, strict=True):
            cur.execute(
                _INSERT_CHUNK,
                {
                    "document_id": document_id,
                    "chunk_index": draft.chunk_index,
                    "section": draft.section,
                    "text": draft.text,
                    "evidence_tier": _LITERATURE_TIER,
                    "gene_ids": list(gene_ids),
                    "embedding": Vector([float(x) for x in embedding]),
                    "token_count": draft.token_count,
                },
            )
            row = cur.fetchone()
            assert row is not None  # INSERT ... RETURNING always returns the new row
            chunk_ids.append(row["id"])
    return chunk_ids
