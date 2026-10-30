"""Per-run record of which chunks and documents were actually retrieved (the source of truth for rule 5)."""
from __future__ import annotations

import threading
from collections.abc import Iterable

from bioagents.retrieval.search import RetrievedChunk


class RetrievalSession:
    """Remembers every chunk a run retrieved, with its full text, plus the documents the model has seen."""

    def __init__(self) -> None:
        self._chunks: dict[int, RetrievedChunk] = {}  # dicts keep first-insertion order
        self._document_ids: set[int] = set()
        self._lock = threading.Lock()  # tools run in worker threads

    def record(self, chunks: Iterable[RetrievedChunk]) -> None:
        """Add chunks (and their document IDs); a chunk ID seen before keeps its first entry (and its position)."""
        copies = [chunk.model_copy() for chunk in chunks]  # copies: later changes to the originals cannot alter the record
        with self._lock:
            for chunk in copies:
                self._chunks.setdefault(chunk.chunk_id, chunk)
                self._document_ids.add(chunk.document_id)

    def record_document(self, document_id: int) -> None:
        """Note that the model has seen the metadata of this document (so a metadata citation may point at it)."""
        with self._lock:
            self._document_ids.add(document_id)

    @property
    def retrieved_ids(self) -> frozenset[int]:
        """IDs of every chunk recorded so far."""
        with self._lock:
            return frozenset(self._chunks)

    @property
    def retrieved_document_ids(self) -> frozenset[int]:
        """IDs of every document seen so far, through a recorded chunk or a metadata lookup."""
        with self._lock:
            return frozenset(self._document_ids)

    def get(self, chunk_id: int) -> RetrievedChunk | None:
        """The chunk exactly as retrieved (full text), or None if it was never retrieved."""
        with self._lock:
            chunk = self._chunks.get(chunk_id)
        return chunk.model_copy() if chunk is not None else None

    def all(self) -> list[RetrievedChunk]:
        """All recorded chunks, de-duplicated, in the order they were first retrieved."""
        with self._lock:
            return [chunk.model_copy() for chunk in self._chunks.values()]
