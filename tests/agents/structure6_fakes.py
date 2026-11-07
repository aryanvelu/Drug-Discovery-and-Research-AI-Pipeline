"""Shared fakes and a run harness for agent 6's agentic layer (docs/CONTRACT.md 18.14).

Nothing here touches the network, a database, a real model or a real structure service. The edges are:

* `FakeLLMClient` for the model (scripted turns, every request recorded) -- the project's own fake;
* `Api` + `httpx.MockTransport` from `tests/structure/conftest.py` for UniProt, PDBe, RCSB and
  AlphaFold DB, with the GBA1 coordinate fixtures of contract 14.1/14.2 behind them;
* `FakeConnectionFactory` from `tests/retrieval/helpers.py` for Postgres.

The GBA1 fixture is the one the live run of 2026-11-06 used, and it is what makes the numbering-guard
tests non-vacuous in both directions: in UniProt canonical P04062, **409 is N** (so `N409` passes the
guard and a distance is actually measured) while **370 is F** (so the legacy name `N370` fails it).
"""
from __future__ import annotations

import json
import socket
import threading
import time
from pathlib import Path
from typing import Any

import httpx
import pytest

from bioagents.agents import structure_validator as sv
from bioagents.agents.structure_validator import ClaimSite, StructureReport, validate_structural_claim
from bioagents.config import Settings
from bioagents.llm.fake import FakeLLMClient
from bioagents.retrieval.embedder import FakeEmbedder
from bioagents.retrieval.session import RetrievalSession
from bioagents.steplog import MemorySink, StepLogger
from bioagents.structure import StructureHttp
from bioagents.structure.tools import make_geometry_tools, make_structure_tools
from tests.agents.wave6_fakes import call, done, refusal, turn  # noqa: F401  (re-exported)
from tests.retrieval.helpers import FakeConnectionFactory, make_row, search_responder
from tests.structure import helpers as h
from tests.structure.conftest import Api, seed_geometry

CONTACT = "tester@example.org"
GBA = h.GBA_ID  # P04062

# Contract 14.1: GBA1 P04062 has a 39-residue signal peptide, so the literature's "N370S" is N409S.
# Canonical 409 is N (the guard passes); canonical 370 is F (the guard must stop the run).
SITE_N409 = ClaimSite(uniprot_id=GBA, wild_type="N", position=409, numbering_frame="UniProt canonical")
SITE_LEGACY_N370 = ClaimSite(
    uniprot_id=GBA,
    wild_type="N",
    position=370,
    numbering_frame="mature protein, signal peptide 1-39 removed",
    legacy_name="N370S",
    frame_source="the original report numbered the mature chain",
)

QUESTION = "Does N409 of glucocerebrosidase lie within 8 A of F370, as the paper states?"

CHUNK_TEXT = (
    "Glucocerebrosidase is a lysosomal enzyme and the residue sits in the catalytic domain of the "
    "protein, where the original report numbered it from the mature chain rather than from the "
    "UniProt canonical sequence, which is why two different names are used for the same position in "
    "the literature on this gene and its variants today."
)
QUOTE = "the residue sits in the catalytic domain"
LONG_QUOTE = " ".join(CHUNK_TEXT.split()[:45])  # verbatim, but 45 words: over the 40-word limit
CLAIM_TEXT = "The residue sits in the catalytic domain of glucocerebrosidase."

# Statements that ARE backed by the fixture's tool results (one recorded result each).
RESOLVE_STATEMENT = "resolve_protein reports that UniProt P04062 holds a sequence of 536 residues."
MEASURE_STATEMENT = (
    "measure_geometry puts the closest heavy atoms of N409 and F370 at 5 A, with pLDDT 95 and 92 "
    "beside that distance."
)
EVALUATE_STATEMENT = (
    "evaluate_claim is consistent with the paper: the distance measured 5 A at pLDDT 95 and 92."
)
PRIORITY_REASON = (
    "The residue is not in the deposited construct of the experimental entry, so the AlphaFold DB "
    "model was read instead."
)


# ----------------------------------------------------------------------------- safety nets


@pytest.fixture(autouse=True)
def _no_real_network(monkeypatch: pytest.MonkeyPatch) -> None:
    """A real socket in an agent 6 test fails loudly instead of reaching UniProt, PDBe, RCSB or AFDB."""

    def deny(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("real network access attempted in an agent 6 test")

    monkeypatch.setattr(socket.socket, "connect", deny)
    monkeypatch.setattr(socket, "create_connection", deny)
    monkeypatch.setattr(socket, "getaddrinfo", deny)


class JumpClock:
    """A monotonic stand-in that returns the given readings in order (then the last one for ever)."""

    def __init__(self, *readings: float) -> None:
        self.readings = list(readings) or [0.0]
        self.calls = 0

    def __call__(self) -> float:
        value = self.readings[min(self.calls, len(self.readings) - 1)]
        self.calls += 1
        return value


class FailingAfter:
    """A conn_factory that works `ok_calls` times and then raises: the claim checks must fail closed."""

    def __init__(self, inner: Any, ok_calls: int, error: BaseException | None = None) -> None:
        self.inner = inner
        self.ok_calls = ok_calls
        self.error = error or RuntimeError("database unavailable")
        self.calls = 0

    def __call__(self) -> Any:
        self.calls += 1
        if self.calls > self.ok_calls:
            raise self.error
        return self.inner()


def structure_api(**seed: Any) -> Api:
    """The GBA1 Api of contract 14.2: UniProt, two PDB entries, one AlphaFold model, with coordinates."""
    api = seed_geometry(Api().seed_proteins().seed_gba_structures())
    if seed.get("no_structures"):
        api.rcsb_search = h.rcsb_search_result()  # no experimental entry
        api.afdb.clear()  # and no AlphaFold model: find_structures answers count 0
    return api


def structure_http(api: Api) -> StructureHttp:
    """A StructureHttp over the fixture Api, with no real sleeping and no rate-limit waiting."""
    return StructureHttp(
        CONTACT,
        transport=httpx.MockTransport(api),
        min_interval_s=0.0,
        sleep=lambda _s: None,
        clock=time.monotonic,
        rng=lambda: 0.5,
    )


# ----------------------------------------------------------------------------- scripted tool calls


def search(query: str = "GBA1 N409 numbering in the literature", **extra: Any) -> Any:
    return call("vector_search", query=query, **extra)


def resolve(uniprot_id: str = GBA) -> Any:
    return call("resolve_protein", uniprot_id=uniprot_id)


def check_numbering(position: int = 409, wild_type: str = "N", **extra: Any) -> Any:
    return call(
        "check_residue_numbering", uniprot_id=GBA, wild_type=wild_type, position=position, **extra
    )


def find(**extra: Any) -> Any:
    body: dict[str, Any] = {"uniprot_id": GBA, "include_predicted": True, "max_results": 5}
    body.update(extra)
    return call("find_structures", **body)


def fetch(kind: str = "predicted", identifier: str = GBA, **extra: Any) -> Any:
    return call("fetch_structure", kind=kind, identifier=identifier, **extra)


_PAIR: dict[str, Any] = {
    "kind": "predicted",
    "identifier": GBA,
    "uniprot_id": GBA,
    "wild_type_a": "N",
    "position_a": 409,
    "wild_type_b": "F",
    "position_b": 370,
}
_CLAIM: dict[str, Any] = {
    **_PAIR,
    "claim_statement": "N409 lies within 8 A of F370.",
    "relation": "less_than",
    "claimed_distance_a": 8.0,
}


def measure(**over: Any) -> Any:
    return call("measure_geometry", **{**_PAIR, **over})


def evaluate(**over: Any) -> Any:
    return call("evaluate_claim", **{**_CLAIM, **over})


def confidence(**over: Any) -> Any:
    return call("get_confidence", **{"kind": "predicted", "identifier": GBA, **over})


def statement(tool: str, text: str, tier: str | None = None) -> dict[str, Any]:
    """One tool-result statement for submit_report; the tier defaults to the one that tool returns."""
    return {"tool": tool, "statement": text, "evidence_tier": tier or sv.TOOL_TIERS[tool]}


def literature_claim(
    text: str = CLAIM_TEXT, *, chunk_id: int = 1, quote: str = QUOTE, citations: Any = None
) -> dict[str, Any]:
    if citations is None:
        citations = [{"kind": "quote", "chunk_id": chunk_id, "quote": quote}]
    return {"statement": text, "citations": list(citations)}


def submit(
    status: str = "ok",
    *,
    message: str = "One structural claim checked against public structures.",
    results: Any = (),
    claims: Any = (),
    because: str = "",
    **override: Any,
) -> Any:
    body: dict[str, Any] = {
        "status": status,
        "message": message,
        "results": list(results),
        "claims": list(claims),
        "predicted_instead_of_experimental_because": because,
    }
    body.update(override)
    return call("submit_report", **body)


# ----------------------------------------------------------------------------- the run harness


class Run:
    """One `validate_structural_claim` call with a scripted model and the GBA1 fixture behind the tools."""

    def __init__(
        self,
        script: list[Any],
        *,
        tmp_path: Path,
        sites: Any = (SITE_N409,),
        question: str = QUESTION,
        hgnc_id: str | None = None,
        rows: Any = None,
        api: Api | None = None,
        settings: Settings | None = None,
        conn_factory: Any = None,
        llm: Any = None,
        logger: StepLogger | None = None,
        monotonic: Any = time.monotonic,
    ) -> None:
        self.api = api if api is not None else structure_api()
        self.http = structure_http(self.api)
        self.fake = FakeLLMClient(list(script))
        self.sink = MemorySink()
        self.logger = logger if logger is not None else StepLogger("agent6-test-run", [self.sink])
        hits = [make_row(1, text=CHUNK_TEXT)] if rows is None else list(rows)
        self.factory = (
            conn_factory
            if conn_factory is not None
            else FakeConnectionFactory(search_responder(vector_rows=hits))
        )
        self.session = RetrievalSession()
        try:
            self.report: StructureReport = validate_structural_claim(
                llm if llm is not None else self.fake,
                self.factory,
                FakeEmbedder(),
                self.http,
                question,
                settings=settings if settings is not None else Settings(),
                session=self.session,
                cache_dir=tmp_path / "structures",
                sites=list(sites),
                hgnc_id=hgnc_id,
                logger=self.logger,
                monotonic=monotonic,
            )
        finally:
            self.http.close()

    # -- reading what happened ---------------------------------------------------------------

    @property
    def requests(self) -> list[Any]:
        return self.fake.requests

    @property
    def urls(self) -> list[str]:
        return self.api.urls

    @property
    def records(self) -> list[Any]:
        return self.sink.records

    def fetched_coordinates(self) -> list[str]:
        """Every coordinate-file URL the run downloaded (empty means nothing was measured)."""
        return [url for url in self.urls if "/files/" in url or "/download/" in url]

    def results_for(self, tool: str) -> list[dict[str, Any]]:
        """The tool_result payloads of one tool, in order, as the model saw them."""
        found: list[dict[str, Any]] = []
        ids = {
            block["id"]: block["name"]
            for response in self.fake.requests
            for message in response.messages
            if message.role == "assistant" and isinstance(message.content, list)
            for block in message.content
            if block.get("type") == "tool_use"
        }
        seen: set[str] = set()
        for request in self.fake.requests:
            for message in request.messages:
                if message.role != "user" or not isinstance(message.content, list):
                    continue
                for block in message.content:
                    if block.get("type") != "tool_result":
                        continue
                    key = str(block.get("tool_use_id"))
                    if key in seen or ids.get(key) != tool:
                        continue
                    seen.add(key)
                    try:
                        found.append(json.loads(block["content"]))
                    except (TypeError, ValueError):
                        found.append({"_raw": block["content"]})
        return found

    def last_result_for(self, tool: str) -> dict[str, Any]:
        payloads = self.results_for(tool)
        assert payloads, f"the run has no recorded {tool} result"
        return payloads[-1]


# ----------------------------------------------------------------------------- the real registry


def agent6_registry(http: StructureHttp, tmp_path: Path, *, settings: Settings | None = None) -> Any:
    """Agent 6's registry exactly as `validate_structural_claim` builds it (14 tools)."""
    tools = [
        *make_structure_tools(http, tmp_path / "structures"),
        *make_geometry_tools(http, tmp_path / "structures"),
    ]
    return sv._registry(
        tools,
        gate=sv.NumberingGate(http),
        outputs=sv.ToolOutputs(),
        searched=threading.Event(),
        sink=[],
        conn_factory=lambda: None,
        embedder=FakeEmbedder(),
        session=RetrievalSession(),
        settings=settings if settings is not None else Settings(),
        monotonic=time.monotonic,
    )
