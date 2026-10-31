"""Deterministic literature ingestion: chunk, tag, embed and store papers (piece 1.2). No LLM here."""
from __future__ import annotations

from bioagents.ingest.chunker import ChunkDraft, chunk_sections
from bioagents.ingest.pipeline import IngestReport, build_gene_query, ingest_gene, ingest_query
from bioagents.ingest.store import insert_chunks, upsert_document
from bioagents.ingest.tagger import GeneTerm, load_gene_terms, retag_chunks, tag_genes

__all__ = [
    "ChunkDraft",
    "GeneTerm",
    "IngestReport",
    "build_gene_query",
    "chunk_sections",
    "ingest_gene",
    "ingest_query",
    "insert_chunks",
    "load_gene_terms",
    "retag_chunks",
    "tag_genes",
    "upsert_document",
]
