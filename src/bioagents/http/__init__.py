"""Process-wide HTTP client sharing (ticket T8): one connection pool per source, closed once."""
from __future__ import annotations

from bioagents.http.pool import HttpClientPool, PoolClosedError

__all__ = ["HttpClientPool", "PoolClosedError"]
