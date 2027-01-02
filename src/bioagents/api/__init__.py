"""The HTTP API over the agent fleet: a typed, versioned, authenticated front door.

`create_app()` builds the FastAPI application. Everything it needs is injectable, so a test can build the
whole API with a fake model client and no network, no database and no API keys of its own.

Serve it with `uvicorn bioagents.api.app:create_app --factory` (and `PYTHONPATH=src`). The environment
variables it reads are documented in `auth.py` (`BIOAGENTS_API_KEYS`, `BIOAGENTS_API_ENV`),
`ratelimit.py` (`BIOAGENTS_RATE_PER_MINUTE`, `BIOAGENTS_MAX_CONCURRENT_RUNS`), `app.py`
(`BIOAGENTS_CORS_ORIGINS`, `BIOAGENTS_RUN_TIMEOUT_S`, `BIOAGENTS_MAX_BODY_BYTES`,
`BIOAGENTS_SUBMIT_WAIT_S`) and `events.py` (`BIOAGENTS_SSE_MAX_S`, `BIOAGENTS_SSE_POLL_S`,
`BIOAGENTS_SSE_MAX_STREAMS`, `BIOAGENTS_SSE_MAX_STREAMS_PER_CALLER`).
"""
from __future__ import annotations

from bioagents.api.app import create_app

__all__ = ["create_app"]
