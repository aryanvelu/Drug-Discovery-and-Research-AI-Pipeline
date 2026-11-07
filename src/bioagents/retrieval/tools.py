"""Retrieval tools for the agent loop: vector_search, get_chunk, get_document_metadata (contract 9.1)."""
from __future__ import annotations

import logging
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Any

import psycopg
from psycopg import Connection
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator
from pydantic_core import to_json

from bioagents.config import DEFAULT_RETRIEVAL_MIN_SCORE, EMBEDDING_DIM, MIN_PUB_YEAR, Settings
from bioagents.retrieval.embedder import Embedder
from bioagents.retrieval.search import RetrievedChunk, hybrid_search
from bioagents.retrieval.session import RetrievalSession
from bioagents.tools import Tool, ToolContext
from bioagents.tools.registry import MAX_CONTENT_CHARS

logger = logging.getLogger(__name__)

MAX_TEXT_CHARS = 2000  # cap on chunk text in tool output only; the session keeps the full text
_TRUNCATION_MARKER = "...[truncated]"
# The registry cuts tool content at MAX_CONTENT_CHARS, which would leave invalid JSON and chunks the model never saw.
# Output is built so that its JSON stays within this budget, and only what fits is recorded in the session.
MAX_OUTPUT_CHARS = MAX_CONTENT_CHARS - 1_000
# The query embedding alone can take about 250 s in the worst case (4 attempts x 60 s timeout, plus backoff waits;
# a long Retry-After can add more), so the tool gets 300 s. The registry abandons a tool thread that outlives its
# timeout but cannot stop it, so each tool also stops itself a margin before the timeout (see _Deadline).
_VECTOR_SEARCH_TIMEOUT_S = 300.0
_OTHER_TOOL_TIMEOUT_S = 30.0  # the Tool default, stated here because the deadline is computed from it
_DEADLINE_MARGIN_S = 2.0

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


class _Deadline:
    """When a tool must stop recording. The registry gives up on a tool at its timeout and tells the model it
    failed; anything recorded after that would make a chunk citable that the model never saw."""

    def __init__(self, monotonic: Callable[[], float], timeout_s: float, name: str) -> None:
        self._monotonic = monotonic
        self._deadline = monotonic() + timeout_s - _DEADLINE_MARGIN_S
        self._name = name

    def check(self) -> None:
        """Raise TimeoutError if the deadline has passed (called just before recording and returning)."""
        if self._monotonic() >= self._deadline:
            raise TimeoutError(f"{self._name} ran out of time; nothing was recorded")


def _json_chars(value: Any) -> int:
    """Length of the JSON the registry will make of `value` (same serialiser and options as the registry)."""
    return len(to_json(value, fallback=str, inf_nan_mode="null").decode("utf-8"))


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


def _fit_chunks(chunks: list[RetrievedChunk]) -> tuple[list[RetrievedChunk], list[dict[str, Any]]]:
    """The best-ranked prefix of `chunks` whose JSON stays within MAX_OUTPUT_CHARS, with its output dicts."""
    included: list[RetrievedChunk] = []
    items: list[dict[str, Any]] = []
    for chunk in chunks:
        candidate = [*items, _chunk_dict(chunk)]
        if _json_chars(candidate) > MAX_OUTPUT_CHARS:
            break
        included.append(chunk)
        items = candidate
    if chunks and not included:
        raise ValueError("search results are too large to return")  # not "nothing found": that would mislead the model
    return included, items


def make_vector_search_tool(
    conn_factory: ConnFactory,
    embedder: Embedder,
    session: RetrievalSession,
    min_score: float | None = None,
    settings: Settings | None = None,
    monotonic: Callable[[], float] = time.monotonic,
) -> Tool:
    """Build the `vector_search` tool: hybrid search over literature chunks.

    Only chunks that are in the returned output are recorded in the session, and only if the tool is still within
    its time budget. `min_score` is the similarity floor for vector hits; None means `settings.retrieval_min_score`
    (or DEFAULT_RETRIEVAL_MIN_SCORE when no settings are given). The embedder must make `settings.embedding_dim`
    vectors (EMBEDDING_DIM without settings); a mismatch fails the call before any SQL. Nothing here reads the
    environment.
    """
    floor = min_score if min_score is not None else (
        settings.retrieval_min_score if settings is not None else DEFAULT_RETRIEVAL_MIN_SCORE
    )
    embedding_dim = settings.embedding_dim if settings is not None else EMBEDDING_DIM

    def run(args: BaseModel, ctx: ToolContext) -> list[dict[str, Any]]:
        assert isinstance(args, VectorSearchInput)
        deadline = _Deadline(monotonic, _VECTOR_SEARCH_TIMEOUT_S, "vector_search")
        with _database(conn_factory) as conn:
            chunks = hybrid_search(
                conn, embedder, args.query, k=args.k, gene_id=args.gene_id,
                min_year=args.year_from if args.year_from is not None else MIN_PUB_YEAR,
                min_score=floor, embedding_dim=embedding_dim,
            )
        included, items = _fit_chunks(chunks)
        deadline.check()
        session.record(included)  # exactly the chunks in the output, full text
        return items

    return Tool(
        name="vector_search",
        description=(
            "Search the literature knowledge base for passages relevant to a query (hybrid semantic and keyword "
            "search over published papers). Returns chunks with chunk_id, title, pmid, doi, pub_year, section, "
            "evidence_tier, score and text. Cite only chunk_ids returned by this tool. An empty list means "
            "nothing relevant was found (weakly similar passages are filtered out)."
        ),
        input_model=VectorSearchInput,
        fn=run,
        timeout_s=_VECTOR_SEARCH_TIMEOUT_S,
    )


_GET_CHUNK_SQL = """
SELECT c.id AS chunk_id, c.document_id, c.text, c.section, c.evidence_tier, 0.0 AS score,
       d.title, d.pmid, d.pmcid, d.doi, d.pub_year, d.journal
FROM chunks c JOIN documents d ON d.id = c.document_id
WHERE c.id = %(chunk_id)s AND c.evidence_tier = 'literature'
"""


def make_get_chunk_tool(
    conn_factory: ConnFactory, session: RetrievalSession, monotonic: Callable[[], float] = time.monotonic
) -> Tool:
    """Build the `get_chunk` tool: fetch one literature chunk by ID and record it in the session.

    A chunk of any other evidence tier is reported as "chunk not found": predictions and database entries are
    never retrieved as if they were literature.
    """

    def run(args: BaseModel, ctx: ToolContext) -> dict[str, Any]:
        assert isinstance(args, GetChunkInput)
        deadline = _Deadline(monotonic, _OTHER_TOOL_TIMEOUT_S, "get_chunk")
        with _database(conn_factory) as conn, conn.cursor() as cur:
            cur.execute(_GET_CHUNK_SQL, {"chunk_id": args.chunk_id})
            row = cur.fetchone()
        if row is None:
            raise ValueError("chunk not found")
        chunk = RetrievedChunk.model_validate({**row, "score": float(row["score"])})  # score 0.0: not a search hit
        item = _chunk_dict(chunk)
        if _json_chars(item) > MAX_OUTPUT_CHARS:
            raise ValueError("chunk is too large to return")
        deadline.check()
        session.record([chunk])
        return item

    return Tool(
        name="get_chunk",
        description="Fetch one chunk of text by its chunk_id (for example to re-read a passage before quoting it).",
        input_model=GetChunkInput,
        fn=run,
        timeout_s=_OTHER_TOOL_TIMEOUT_S,
    )


_DOCUMENT_COLUMNS = (
    "id AS document_id, title, authors, journal, pub_year, pub_date, doi, pmid, pmcid, license, url"
)


def _fit_metadata(row: dict[str, Any]) -> dict[str, Any]:
    """The metadata with as many authors as fit in MAX_OUTPUT_CHARS (a paper can have thousands of authors)."""
    if _json_chars(row) <= MAX_OUTPUT_CHARS:
        return row
    authors = row.get("authors")
    if isinstance(authors, list) and authors:
        low, high = 0, len(authors)  # largest number of authors that fits
        while low < high:
            mid = (low + high + 1) // 2
            if _json_chars({**row, "authors": authors[:mid]}) <= MAX_OUTPUT_CHARS:
                low = mid
            else:
                high = mid - 1
        trimmed = {**row, "authors": authors[:low]}
        if _json_chars(trimmed) <= MAX_OUTPUT_CHARS:
            return trimmed
    raise ValueError("document metadata is too large to return")


def make_document_metadata_tool(
    conn_factory: ConnFactory,
    session: RetrievalSession | None = None,
    monotonic: Callable[[], float] = time.monotonic,
) -> Tool:
    """Build the `get_document_metadata` tool: bibliographic facts (such as publication year) for one document.

    With a session, the document ID is recorded when the metadata is returned in time, so a citation of kind
    `metadata` can be checked against the documents the model has actually seen.
    """

    def run(args: BaseModel, ctx: ToolContext) -> dict[str, Any]:
        assert isinstance(args, DocumentMetadataInput)
        deadline = _Deadline(monotonic, _OTHER_TOOL_TIMEOUT_S, "get_document_metadata")
        if args.document_id is not None:
            where, value = "id = %(value)s", args.document_id
        else:
            where, value = "pmid = %(value)s", args.pmid
        with _database(conn_factory) as conn, conn.cursor() as cur:
            # source <> 'agent': the synthetic dossier documents are not papers and must never become citable (12.1).
            cur.execute(f"SELECT {_DOCUMENT_COLUMNS} FROM documents WHERE {where} AND source <> 'agent'", {"value": value})
            row = cur.fetchone()
        if row is None:
            raise ValueError("document not found")
        row["pub_date"] = row["pub_date"].isoformat() if row["pub_date"] is not None else None
        output = _fit_metadata(dict(row))
        deadline.check()
        if session is not None:
            session.record_document(int(output["document_id"]))
        return output

    return Tool(
        name="get_document_metadata",
        description=(
            "Look up bibliographic metadata (title, authors, journal, pub_year, pub_date, doi, pmid, pmcid, "
            "license, url) for one document. Give exactly one of document_id or pmid. Use this for facts such "
            "as the publication year."
        ),
        input_model=DocumentMetadataInput,
        fn=run,
        timeout_s=_OTHER_TOOL_TIMEOUT_S,
    )
