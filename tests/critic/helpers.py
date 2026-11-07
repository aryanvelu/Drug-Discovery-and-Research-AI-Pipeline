"""Shared fakes for the agent 18 check-layer tests: a routed MockTransport for Crossref and Europe PMC,
body builders in the live field shapes recorded in `critic/retraction.py`, and fake DB rows for the
contradiction search. No network, no database, no LLM."""
from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any

import httpx

from bioagents.critic.retraction import (
    CROSSREF_HOST,
    EUROPEPMC_HOST,
    RetractionChecker,
    critic_http_client,
)
from bioagents.retrieval.search import RetrievedChunk

MAILTO = "tester@example.org"
DOI = "10.1177/1758835919874651"
PMID = "31579114"

Handler = Callable[[httpx.Request], httpx.Response]


def crossref_body(doi: str = DOI, *, updated_by: list[dict[str, Any]] | None = None,
                  update_to: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    """A Crossref works/{DOI} body. Crossref prints DOIs in mixed case, so upper-case it on purpose."""
    work: dict[str, Any] = {"DOI": doi.upper(), "type": "journal-article", "relation": {}}
    if updated_by is not None:
        work["updated-by"] = updated_by
    if update_to is not None:
        work["update-to"] = update_to
    return {"status": "ok", "message-type": "work", "message": work}


def crossref_entry(kind: str, source: str = "publisher", doi: str = "10.1177/17588359211061903") -> dict[str, Any]:
    """One `updated-by` entry in the live shape."""
    entry: dict[str, Any] = {
        "DOI": doi, "type": kind, "label": kind.replace("_", " ").title(), "source": source,
        "updated": {"date-parts": [[2021, 12, 15]], "date-time": "2021-12-15T00:00:00Z"},
    }
    if source == "retraction-watch":
        entry["record-id"] = "34999"
    return entry


def epmc_record(doi: str | None = DOI, pmid: str | None = PMID, *, pub_types: list[str] | None = None,
                comments: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    record: dict[str, Any] = {"id": pmid or "X", "source": "MED"}
    if pmid is not None:
        record["pmid"] = pmid
    if doi is not None:
        record["doi"] = doi
    record["pubTypeList"] = {"pubType": pub_types if pub_types is not None else ["research-article", "Journal Article"]}
    if comments is not None:
        record["commentCorrectionList"] = {"commentCorrection": comments}
    return record


def epmc_comment(kind: str) -> dict[str, Any]:
    return {"id": "34999999", "source": "MED", "reference": "Ther Adv Med Oncol. 2021. doi: 10.1177/17588359211061903.",
            "type": kind, "orderIn": 1}


def epmc_body(*records: dict[str, Any], hit_count: int | None = None) -> dict[str, Any]:
    return {"version": "6.9", "hitCount": len(records) if hit_count is None else hit_count,
            "resultList": {"result": list(records)}}


def json_response(body: Any, status: int = 200) -> httpx.Response:
    return httpx.Response(status, content=json.dumps(body).encode("utf-8"),
                          headers={"content-type": "application/json"})


class Router:
    """Dispatches by host to one handler per source and records every request."""

    def __init__(self, crossref: Handler | Any, europepmc: Handler | Any) -> None:
        self.crossref = crossref
        self.europepmc = europepmc
        self.requests: list[httpx.Request] = []

    @staticmethod
    def _answer(target: Handler | Any, request: httpx.Request) -> httpx.Response:
        if callable(target):
            return target(request)
        if isinstance(target, httpx.Response):
            return target
        return json_response(target)

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        host = request.url.host
        if host == CROSSREF_HOST:
            return self._answer(self.crossref, request)
        if host == EUROPEPMC_HOST:
            return self._answer(self.europepmc, request)
        raise AssertionError(f"unexpected host {host}")

    def to(self, host: str) -> list[httpx.Request]:
        return [r for r in self.requests if r.url.host == host]


def make_checker(router: Router, *, mailto: str | None = MAILTO, sleeps: list[float] | None = None,
                 clock: Callable[[], float] | None = None, **kw: Any) -> RetractionChecker:
    """A checker on the restricted client, MockTransport, no real sleeping, deterministic jitter."""
    sleep_log = sleeps if sleeps is not None else []
    http = critic_http_client(
        transport=httpx.MockTransport(router), min_interval_s=0.0, sleep=sleep_log.append, rng=lambda: 0.5,
    )
    extra: dict[str, Any] = dict(kw)
    if clock is not None:
        extra["clock"] = clock
    return RetractionChecker(http, mailto=mailto, **extra)


def clean_router(doi: str = DOI, pmid: str = PMID) -> Router:
    """Both sources hold the paper and list no notice."""
    return Router(crossref_body(doi, updated_by=[]), epmc_body(epmc_record(doi, pmid)))


def chunk(chunk_id: int, *, document_id: int | None = None, tier: str = "literature", text: str | None = None,
          score: float = 0.5) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=chunk_id, document_id=document_id if document_id is not None else 1000 + chunk_id,
        text=text if text is not None else f"Passage {chunk_id}: APOE4 did not increase tau in this cohort.",
        section="results", evidence_tier=tier, score=score, title=f"Paper {chunk_id}", pmid=str(30000000 + chunk_id),
        pmcid=None, doi=f"10.1000/paper.{chunk_id}", pub_year=2022, journal="J Test",
    )


class FakeCursor:
    def __init__(self, n: int, log: list[Any]) -> None:
        self._n = n
        self._log = log

    def __enter__(self) -> FakeCursor:
        return self

    def __exit__(self, *exc: object) -> None:
        return None

    def execute(self, sql: str, params: Any = None) -> None:
        self._log.append((sql, params))

    def fetchone(self) -> dict[str, int]:
        return {"n": self._n}


class FakeConn:
    """Just enough of a psycopg connection for `count_indexed_documents` (dict rows)."""

    def __init__(self, n_documents: int) -> None:
        self.n = n_documents
        self.executed: list[Any] = []
        self.closed = False

    def cursor(self) -> FakeCursor:
        return FakeCursor(self.n, self.executed)

    def close(self) -> None:
        self.closed = True
