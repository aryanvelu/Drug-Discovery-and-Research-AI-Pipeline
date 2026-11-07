"""Retrieval over the shared knowledge base plus the citation guard (project rule 5)."""
from __future__ import annotations

from bioagents.retrieval.embedder import (
    Embedder,
    FakeEmbedder,
    OpenAIEmbedder,
    QueryEmbedder,
    make_embedder,
)
from bioagents.retrieval.guard import (
    IdCheck,
    QuoteCheck,
    check_cited_documents,
    check_cited_ids,
    normalize_text,
    verify_quote,
)
from bioagents.retrieval.search import (
    RetrievedChunk,
    hybrid_search,
    keyword_search,
    vector_search,
)
from bioagents.retrieval.session import RetrievalSession
from bioagents.retrieval.tools import (
    make_document_metadata_tool,
    make_get_chunk_tool,
    make_vector_search_tool,
)

__all__ = [
    "Embedder",
    "FakeEmbedder",
    "IdCheck",
    "OpenAIEmbedder",
    "QueryEmbedder",
    "QuoteCheck",
    "RetrievalSession",
    "RetrievedChunk",
    "check_cited_documents",
    "check_cited_ids",
    "hybrid_search",
    "keyword_search",
    "make_document_metadata_tool",
    "make_embedder",
    "make_get_chunk_tool",
    "make_vector_search_tool",
    "normalize_text",
    "vector_search",
    "verify_quote",
]
