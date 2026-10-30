"""Per-run record of which chunks were actually retrieved (the source of truth for rule 5)."""
from __future__ import annotations

import threading
from collections.abc import Iterable

from bioagents.retrieval.search import RetrievedChunk


class RetrievalSession:
    """Remembers every chunk a run retrieved, with its full text, so citations can be checked against it."""

    def __init__(self) -> None:
        self._chunks: dict[int, RetrievedChunk] = {}  # dicts keep first-insertion order
        self._lock = threading.Lock()  # tools run in worker threads

    def record(self, chunks: Iterable[RetrievedChunk]) -> None:
        """Add chunks; a chunk ID seen before keeps its first entry (and its position)."""
        copies = [chunk.model_copy() for chunk in chunks]  # copies: later changes to the originals cannot alter the record
        with self._lock:
            for chunk in copies:
                self._chunks.setdefault(chunk.chunk_id, chunk)

    @property
    def retrieved_ids(self) -> frozenset[int]:
        """IDs of every chunk recorded so far."""
        with self._lock:
            return frozenset(self._chunks)

    def get(self, chunk_id: int) -> RetrievedChunk | None:
        """The chunk exactly as retrieved (full text), or None if it was never retrieved."""
        with self._lock:
            chunk = self._chunks.get(chunk_id)
        return chunk.model_copy() if chunk is not None else None

    def all(self) -> list[RetrievedChunk]:
        """All recorded chunks, de-duplicated, in the order they were first retrieved."""
        with self._lock:
            return [chunk.model_copy() for chunk in self._chunks.values()]
