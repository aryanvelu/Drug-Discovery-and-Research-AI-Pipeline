"""Retrieval tools for the agent loop: vector_search, get_chunk, get_document_metadata (contract 9.1)."""
from __future__ import annotations

import logging
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Any

import psycopg
from psycopg import Connection
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from bioagents.config import MIN_PUB_YEAR
from bioagents.retrieval.embedder import Embedder
from bioagents.retrieval.search import RetrievedChunk, hybrid_search
from bioagents.retrieval.session import RetrievalSession
from bioagents.tools import Tool, ToolContext

logger = logging.getLogger(__name__)

MAX_TEXT_CHARS = 2000  # cap on chunk text in tool output only; the session keeps the full text
_TRUNCATION_MARKER = "...[truncated]"
_VECTOR_SEARCH_TIMEOUT_S = 120.0  # covers the query embedding call, which has its own timeout and retries

ConnFactory = Callable[[], Connection[Any]]


class VectorSearchInput(BaseModel):
    """Arguments the model may pass to vector_search."""

    model_config = ConfigDict(extra="forbid", strict=True)

    query: str = Field(min_length=1, max_length=500, description="What to look for, in plain words.")
    k: int = Field(default=5, ge=1, le=10, description="How many chunks to return.")
    gene_id: str | None = Field(default=None, min_length=1, max_length=64, description="Only chunks tagged with this gene ID.")
    year_from: int | None = Field(default=None, ge=MIN_PUB_YEAR, le=2100, description="Earliest publication year.")

    @field_validator("query", "gene_id")
    @classmethod
    def _not_blank(cls, value: str | None) -> str | None:
        if value is not None and not value.strip():
            raise ValueError("must not be blank")
        return value


class GetChunkInput(BaseModel):
    """Arguments the model may pass to get_chunk."""

    model_config = ConfigDict(extra="forbid", strict=True)

    chunk_id: int = Field(ge=1, description="ID of a chunk, as returned by vector_search.")


class DocumentMetadataInput(BaseModel):
    """Arguments the model may pass to get_document_metadata: exactly one of document_id or pmid."""

    model_config = ConfigDict(extra="forbid", strict=True)

    document_id: int | None = Field(default=None, ge=1, description="Internal document ID.")
    pmid: str | None = Field(default=None, pattern=r"^[0-9]{1,12}$", description="PubMed ID (digits only).")

    @model_validator(mode="after")
    def _exactly_one(self) -> DocumentMetadataInput:
        if (self.document_id is None) == (self.pmid is None):
            raise ValueError("provide exactly one of document_id or pmid")
        return self


@contextmanager
def _database(conn_factory: ConnFactory) -> Iterator[Connection[Any]]:
    """Open a connection for one tool call, close it afterwards, and keep driver messages (which may name the DSN) out of errors."""
    try:
        conn = conn_factory()
    except Exception as exc:
        logger.warning("database connection failed: %s", type(exc).__name__)
        raise RuntimeError("database connection failed") from None
    try:
        yield conn
    except psycopg.Error as exc:
        logger.warning("database query failed: %s", type(exc).__name__)
        raise RuntimeError(f"database query failed ({type(exc).__name__})") from None
    finally:
        try:
            conn.close()
        except Exception:
            logger.warning("closing the database connection failed")


def _cap_text(text: str) -> str:
    if len(text) <= MAX_TEXT_CHARS:
        return text
    return text[: MAX_TEXT_CHARS - len(_TRUNCATION_MARKER)] + _TRUNCATION_MARKER


def _chunk_dict(chunk: RetrievedChunk) -> dict[str, Any]:
    """The shape the model sees for a chunk."""
    return {
        "chunk_id": chunk.chunk_id,
        "title": chunk.title,
        "pmid": chunk.pmid,
        "doi": chunk.doi,
        "pub_year": chunk.pub_year,
        "section": chunk.section,
        "evidence_tier": chunk.evidence_tier,
        "score": chunk.score,
        "text": _cap_text(chunk.text),
    }


def make_vector_search_tool(conn_factory: ConnFactory, embedder: Embedder, session: RetrievalSession) -> Tool:
    """Build the `vector_search` tool: hybrid search over literature chunks; every hit is recorded in the session."""

    def run(args: BaseModel, ctx: ToolContext) -> list[dict[str, Any]]:
        assert isinstance(args, VectorSearchInput)
        with _database(conn_factory) as conn:
            chunks = hybrid_search(
                conn, embedder, args.query, k=args.k, gene_id=args.gene_id,
                min_year=args.year_from if args.year_from is not None else MIN_PUB_YEAR,
            )
        session.record(chunks)  # all returned chunks, full text
        return [_chunk_dict(c) for c in chunks]

    return Tool(
        name="vector_search",
        description=(
            "Search the literature knowledge base for passages relevant to a query (hybrid semantic and keyword "
            "search over published papers). Returns chunks with chunk_id, title, pmid, doi, pub_year, section, "
            "evidence_tier, score and text. Cite only chunk_ids returned by this tool. An empty list means "
            "nothing relevant was found."
        ),
        input_model=VectorSearchInput,
        fn=run,
        timeout_s=_VECTOR_SEARCH_TIMEOUT_S,
    )


_GET_CHUNK_SQL = """
SELECT c.id AS chunk_id, c.document_id, c.text, c.section, c.evidence_tier, 0.0 AS score,
       d.title, d.pmid, d.pmcid, d.doi, d.pub_year, d.journal
FROM chunks c JOIN documents d ON d.id = c.document_id
WHERE c.id = %(chunk_id)s
"""


def make_get_chunk_tool(conn_factory: ConnFactory, session: RetrievalSession) -> Tool:
    """Build the `get_chunk` tool: fetch one chunk by ID and record it in the session."""

    def run(args: BaseModel, ctx: ToolContext) -> dict[str, Any]:
        assert isinstance(args, GetChunkInput)
        with _database(conn_factory) as conn, conn.cursor() as cur:
            cur.execute(_GET_CHUNK_SQL, {"chunk_id": args.chunk_id})
            row = cur.fetchone()
        if row is None:
            raise ValueError("chunk not found")
        chunk = RetrievedChunk.model_validate({**row, "score": float(row["score"])})  # score 0.0: not a search hit
        session.record([chunk])
        return _chunk_dict(chunk)

    return Tool(
        name="get_chunk",
        description="Fetch one chunk of text by its chunk_id (for example to re-read a passage before quoting it).",
        input_model=GetChunkInput,
        fn=run,
    )


_DOCUMENT_COLUMNS = (
    "id AS document_id, title, authors, journal, pub_year, pub_date, doi, pmid, pmcid, license, url"
)


def make_document_metadata_tool(conn_factory: ConnFactory) -> Tool:
    """Build the `get_document_metadata` tool: bibliographic facts (such as publication year) for one document."""

    def run(args: BaseModel, ctx: ToolContext) -> dict[str, Any]:
        assert isinstance(args, DocumentMetadataInput)
        if args.document_id is not None:
            where, value = "id = %(value)s", args.document_id
        else:
            where, value = "pmid = %(value)s", args.pmid
        with _database(conn_factory) as conn, conn.cursor() as cur:
            cur.execute(f"SELECT {_DOCUMENT_COLUMNS} FROM documents WHERE {where}", {"value": value})
            row = cur.fetchone()
        if row is None:
            raise ValueError("document not found")
        row["pub_date"] = row["pub_date"].isoformat() if row["pub_date"] is not None else None
        return dict(row)

    return Tool(
        name="get_document_metadata",
        description=(
            "Look up bibliographic metadata (title, authors, journal, pub_year, pub_date, doi, pmid, pmcid, "
            "license, url) for one document. Give exactly one of document_id or pmid. Use this for facts such "
            "as the publication year."
        ),
        input_model=DocumentMetadataInput,
        fn=run,
    )
