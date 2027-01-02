"""The external sources behind the fleet: their shared Postgres response cache, and per-gene prefetch.

`cache` holds `source_cache`, the Postgres copy of the response bodies the on-disk cache already keeps,
and the tiered cache that reads the disk first and the database second. `prefetch` warms both for one
gene before a specialist asks for it.
"""
from __future__ import annotations

from bioagents.sources.cache import (
    SOURCE_CACHE_SLOT,
    SOURCE_CACHE_TTL_S,
    SOURCE_SLOTS,
    SourceCache,
    TieredCache,
    current_gene,
    install_source_caches,
    pooled_source_cache,
)
from bioagents.sources.prefetch import (
    MAX_PREFETCH_GENES,
    PREFETCH_SOURCES,
    GenePrefetch,
    PrefetchOutcome,
)

__all__ = [
    "MAX_PREFETCH_GENES",
    "PREFETCH_SOURCES",
    "SOURCE_CACHE_SLOT",
    "SOURCE_CACHE_TTL_S",
    "SOURCE_SLOTS",
    "GenePrefetch",
    "PrefetchOutcome",
    "SourceCache",
    "TieredCache",
    "current_gene",
    "install_source_caches",
    "pooled_source_cache",
]
