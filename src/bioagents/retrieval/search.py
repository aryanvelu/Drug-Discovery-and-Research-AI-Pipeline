"""Chunk search over Postgres: vector, keyword and hybrid (reciprocal rank fusion). All SQL is parameterised."""
from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

from pgvector import Vector
from psycopg import Connection
from pydantic import BaseModel

from bioagents.config import EMBEDDING_DIM, MIN_PUB_YEAR
from bioagents.retrieval.embedder import Embedder, QueryEmbedder

ALLOWED_TIERS = frozenset({"literature", "database", "computational_prediction"})
MAX_K = 20
RRF_CONSTANT = 60
_HYBRID_POOL_FACTOR = 3  # each ranking contributes its top 3*k to the fusion

_SELECT_COLUMNS = """
    c.id AS chunk_id, c.document_id, c.text, c.section, c.evidence_tier,
    d.title, d.pmid, d.pmcid, d.doi, d.pub_year, d.journal
"""


class RetrievedChunk(BaseModel):
    """One chunk returned by a search, with the document fields needed to cite it."""

    chunk_id: int
    document_id: int
    text: str
    section: str
    evidence_tier: str
    score: float  # cosine similarity in [-1, 1] for vector hits; ts_rank for keyword hits; RRF score for hybrid
    title: str
    pmid: str | None
    pmcid: str | None
    doi: str | None
    pub_year: int
    journal: str | None


def _validate_filters(
    k: int, evidence_tiers: Sequence[str], min_year: int, gene_id: str | None, document_id: int | None
) -> tuple[list[str], dict[str, Any]]:
    """Check the shared arguments; return the de-duplicated tiers and the WHERE parameters."""
    if isinstance(k, bool) or not isinstance(k, int) or not 1 <= k <= MAX_K:
        raise ValueError(f"k must be an integer between 1 and {MAX_K}")
    if isinstance(evidence_tiers, str):
        raise ValueError("evidence_tiers must be a sequence of tier names, not a string")
    tiers = sorted(set(evidence_tiers))
    if not tiers or not set(tiers) <= ALLOWED_TIERS:
        raise ValueError(f"evidence_tiers must be a non-empty subset of {sorted(ALLOWED_TIERS)}")
    if isinstance(min_year, bool) or not isinstance(min_year, int) or min_year < MIN_PUB_YEAR:
        raise ValueError(f"min_year must be an integer >= {MIN_PUB_YEAR}")
    if gene_id is not None and (not isinstance(gene_id, str) or not gene_id.strip()):
        raise ValueError("gene_id must be a non-empty string when given")
    if document_id is not None and (isinstance(document_id, bool) or not isinstance(document_id, int) or document_id < 1):
        raise ValueError("document_id must be a positive integer when given")
    params: dict[str, Any] = {"tiers": tiers, "min_year": min_year}
    if gene_id is not None:
        params["gene_id"] = gene_id
    if document_id is not None:
        params["document_id"] = document_id
    return tiers, params


def _where_clauses(params: dict[str, Any]) -> list[str]:
    """SQL conditions for the filters present in `params` (only present filters are added)."""
    clauses = ["c.evidence_tier = ANY(%(tiers)s::text[])", "d.pub_year >= %(min_year)s"]
    if "gene_id" in params:
        clauses.append("c.gene_ids @> ARRAY[%(gene_id)s::text]")  # uses the GIN index on gene_ids
    if "document_id" in params:
        clauses.append("c.document_id = %(document_id)s")
    return clauses


def _validate_min_score(min_score: float | None) -> None:
    """None (no floor) or a finite number in [-1, 1], the range of cosine similarity."""
    if min_score is None:
        return
    if isinstance(min_score, bool) or not isinstance(min_score, (int, float)) or not -1.0 <= min_score <= 1.0:
        raise ValueError("min_score must be None or a number between -1 and 1")  # NaN fails the range test too


def _above_floor(chunks: list[RetrievedChunk], min_score: float | None) -> list[RetrievedChunk]:
    """Drop vector hits whose similarity is below `min_score` (they are sorted, so this only trims the tail)."""
    return chunks if min_score is None else [c for c in chunks if c.score >= min_score]


def _check_embedding_dim(embedding_dim: int) -> int:
    """A configured embedding dimension must be a positive int (a bool is refused); returns it unchanged."""
    if isinstance(embedding_dim, bool) or not isinstance(embedding_dim, int) or embedding_dim < 1:
        raise ValueError(f"embedding_dim must be a positive integer, got {embedding_dim!r}")
    return embedding_dim


def _check_embedder_dim(embedder: Embedder, embedding_dim: int) -> None:
    """Refuse an embedder whose `dim` is not the configured dimension, before any text is embedded.

    Settings.embedding_dim (env EMBEDDING_DIM) and the embedder are set separately, and the chunks.embedding
    column is a third, fixed size (vector(1024), migration 0005). Saying which two disagree here is clearer
    than a vector-length error later, or Postgres refusing the vector after the work was done.
    """
    actual = getattr(embedder, "dim", None)
    if actual != embedding_dim:
        raise ValueError(
            f"the embedder makes {actual}-dimensional vectors but the configured embedding_dim is {embedding_dim} "
            f"(Settings.embedding_dim / env EMBEDDING_DIM; the chunks.embedding column is vector({EMBEDDING_DIM}) "
            "as of migration 0005)"
        )


def _validate_embedding(query_embedding: Sequence[float], embedding_dim: int = EMBEDDING_DIM) -> None:
    """The vector must have the configured dimension and contain only finite numbers."""
    if len(query_embedding) != embedding_dim:
        raise ValueError(f"query_embedding must have {embedding_dim} values, got {len(query_embedding)}")
    if not all(isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) for x in query_embedding):
        raise ValueError("query_embedding must contain only finite numbers")


def _embed_query(embedder: Embedder | QueryEmbedder, query: str) -> list[float]:
    """Embed a search query on the embedder's own query path when it has one, else on the document path.

    bge-style retrieval models are asymmetric: the query side expects an instruction prefix and the document
    side must have none, and mixing the two degrades retrieval with no visible symptom (contract 18.12), so
    `LocalEmbedder` offers `embed_query`. `OpenAIEmbedder` and `FakeEmbedder` are symmetric and have only
    `embed`. Stored chunks are embedded through `embed` either way, so this is a query-side choice alone and
    nothing in the index needs re-embedding.
    """
    query_path = getattr(embedder, "embed_query", None)
    if callable(query_path):
        return query_path(query)
    return embedder.embed([query])[0]


def _validate_query(query: str) -> str:
    if not isinstance(query, str) or not query.strip():
        raise ValueError("query must be a non-empty string")
    return query


def _run_vector(conn: Connection[Any], query_embedding: Sequence[float], limit: int, params: dict[str, Any]) -> list[RetrievedChunk]:
    """Nearest chunks by cosine distance; ORDER BY keeps the bare distance operator so the HNSW index is usable."""
    clauses = ["c.embedding IS NOT NULL", *_where_clauses(params)]
    sql = (
        f"SELECT {_SELECT_COLUMNS}, 1 - (c.embedding <=> %(q)s) AS score "
        "FROM chunks c JOIN documents d ON d.id = c.document_id "
        f"WHERE {' AND '.join(clauses)} "
        "ORDER BY c.embedding <=> %(q)s "
        "LIMIT %(limit)s"
    )
    with conn.cursor() as cur:
        # The HNSW index filters after the scan; iterative scan keeps going until LIMIT rows pass the filters.
        # Transaction-local (is_local = true), so nothing leaks to other statements. Needs pgvector >= 0.8.
        cur.execute("SELECT set_config('hnsw.iterative_scan', 'relaxed_order', true)")
        cur.execute(sql, {**params, "q": Vector([float(x) for x in query_embedding]), "limit": limit})
        rows = cur.fetchall()
    return _ordered([_to_chunk(row) for row in rows])


def _run_keyword(conn: Connection[Any], query: str, limit: int, params: dict[str, Any]) -> list[RetrievedChunk]:
    """Chunks matching the query by Postgres full-text search, best ts_rank first."""
    tsquery = "plainto_tsquery('english', %(query)s::text)"
    clauses = [f"to_tsvector('english', c.text) @@ {tsquery}", *_where_clauses(params)]
    sql = (
        f"SELECT {_SELECT_COLUMNS}, ts_rank(to_tsvector('english', c.text), {tsquery}) AS score "
        "FROM chunks c JOIN documents d ON d.id = c.document_id "
        f"WHERE {' AND '.join(clauses)} "
        "ORDER BY score DESC, c.id "
        "LIMIT %(limit)s"
    )
    with conn.cursor() as cur:
        cur.execute(sql, {**params, "query": query, "limit": limit})
        rows = cur.fetchall()
    return _ordered([_to_chunk(row) for row in rows])


def _to_chunk(row: dict[str, Any]) -> RetrievedChunk:
    return RetrievedChunk.model_validate({**row, "score": float(row["score"])})


def _ordered(chunks: list[RetrievedChunk]) -> list[RetrievedChunk]:
    """Best score first; equal scores by chunk ID so results are reproducible."""
    return sorted(chunks, key=lambda c: (-c.score, c.chunk_id))


def vector_search(
    conn: Connection[Any],
    query_embedding: list[float],
    *,
    k: int = 5,
    evidence_tiers: Sequence[str] = ("literature",),
    min_year: int = MIN_PUB_YEAR,
    gene_id: str | None = None,
    document_id: int | None = None,
    min_score: float | None = None,
    embedding_dim: int = EMBEDDING_DIM,
) -> list[RetrievedChunk]:
    """Top-k chunks by cosine similarity (1 - cosine distance); chunks without an embedding never match.

    With `min_score`, hits whose similarity is below it are dropped, so fewer than k (or none) may come back.
    `embedding_dim` is the dimension in use (pass Settings.embedding_dim); the vector must have exactly that many.
    """
    _, params = _validate_filters(k, evidence_tiers, min_year, gene_id, document_id)
    _validate_min_score(min_score)
    _validate_embedding(query_embedding, _check_embedding_dim(embedding_dim))
    return _above_floor(_run_vector(conn, query_embedding, k, params), min_score)


def keyword_search(
    conn: Connection[Any],
    query: str,
    *,
    k: int = 5,
    evidence_tiers: Sequence[str] = ("literature",),
    min_year: int = MIN_PUB_YEAR,
    gene_id: str | None = None,
    document_id: int | None = None,
) -> list[RetrievedChunk]:
    """Top-k chunks by Postgres full-text rank (plainto_tsquery, ts_rank)."""
    _, params = _validate_filters(k, evidence_tiers, min_year, gene_id, document_id)
    return _run_keyword(conn, _validate_query(query), k, params)


def reciprocal_rank_fusion(rankings: Sequence[Sequence[RetrievedChunk]], k: int) -> list[RetrievedChunk]:
    """Fuse ranked lists: score = sum of 1/(60 + rank) over the lists a chunk appears in; return the top k."""
    scores: dict[int, float] = {}
    first_seen: dict[int, RetrievedChunk] = {}
    for ranking in rankings:
        for rank, chunk in enumerate(ranking, start=1):
            scores[chunk.chunk_id] = scores.get(chunk.chunk_id, 0.0) + 1.0 / (RRF_CONSTANT + rank)
            first_seen.setdefault(chunk.chunk_id, chunk)
    fused = [first_seen[cid].model_copy(update={"score": score}) for cid, score in scores.items()]
    return _ordered(fused)[:k]


def hybrid_search(
    conn: Connection[Any],
    embedder: Embedder,
    query: str,
    *,
    k: int = 5,
    evidence_tiers: Sequence[str] = ("literature",),
    min_year: int = MIN_PUB_YEAR,
    gene_id: str | None = None,
    document_id: int | None = None,
    min_score: float | None = None,
    embedding_dim: int = EMBEDDING_DIM,
) -> list[RetrievedChunk]:
    """Vector and keyword search fused by reciprocal rank fusion (constant 60) over the top 3*k of each.

    `min_score` is a similarity floor for the vector leg only: vector hits below it are dropped before fusion.
    Keyword hits are not affected (their ts_rank is not a similarity). `embedding_dim` is the dimension in use
    (pass Settings.embedding_dim): the embedder's `dim` and the query vector must both match it.
    """
    _, params = _validate_filters(k, evidence_tiers, min_year, gene_id, document_id)
    _validate_min_score(min_score)
    _validate_query(query)
    _check_embedder_dim(embedder, _check_embedding_dim(embedding_dim))
    embedding = _embed_query(embedder, query)
    _validate_embedding(embedding, embedding_dim)
    pool = _HYBRID_POOL_FACTOR * k
    vector_hits = _above_floor(_run_vector(conn, embedding, pool, params), min_score)
    keyword_hits = _run_keyword(conn, query, pool, params)
    return reciprocal_rank_fusion([vector_hits, keyword_hits], k)
