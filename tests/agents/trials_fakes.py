"""Offline doubles for agent 14's agentic layer (`agents/trials_analyst.py`, contract 18.9).

Nothing here touches the network, a database, a real model or a real key. The edges are:

* `FakeLLMClient` for the model (scripted; every request recorded) -- from `tests.agents.wave6_fakes`;
* `FakeConnectionFactory` from `tests.retrieval.helpers` for Postgres;
* `CtApi` behind `httpx.MockTransport` for ClinicalTrials.gov -- from `tests.trials.helpers`, so the
  **real** client, parser, guards, counts and stop rules run and only the HTTP responses are canned.

The records are the ones piece 7.7's tests count, so the numbers a statement may quote are the numbers
the real code computes: 4 records, 4 trials, 2 COMPLETED, 1 with posted results, 50.0% of 2.
"""
from __future__ import annotations

from collections.abc import Sequence
from datetime import UTC, datetime
from typing import Any

from bioagents.agents import trials_analyst as ta
from bioagents.agents.trials_analyst import TrialsReport, analyse_trials
from bioagents.config import Settings
from bioagents.llm.fake import FakeLLMClient
from bioagents.llm.types import ToolCall
from bioagents.retrieval.embedder import FakeEmbedder
from bioagents.retrieval.session import RetrievalSession
from bioagents.steplog import MemorySink, StepLogger
from tests.agents.wave6_fakes import blocks, call, done, payload, turn
from tests.retrieval.helpers import FakeConnectionFactory, make_row
from tests.trials.helpers import (
    AD_CONDITION,
    AZELIRAGON_WHY_STOPPED,
    DATA_TIMESTAMP,
    SPONSOR_DECISION,
    CtApi,
    ct_client,
    record,
)

RUN_ID = "9c2d1b70-0000-4000-8000-00000000014f"
QUESTION = "What does ClinicalTrials.gov record about anti-amyloid trials in Alzheimer disease?"

#: The tools stamp their provenance with the wall clock. That used to reach the number check -- it ran over
#: the WHOLE tool result, provenance included -- so "40" could be backed by a run that happened at 04:40,
#: which made one test here flaky before the clock was pinned. Fixed on 2026-11-06: `_candidate_numbers`
#: skips `provenance` at every depth and `_RunEvidence` records results without it (contract 17.5; see
#: `test_trials_analyst.py::TestProvenanceIsNotEvidence`). The clock stays pinned anyway -- a test whose
#: result depends on the time of day is worth nothing.
FIXED_NOW = datetime(2026, 11, 6, 9, 0, tzinfo=UTC)

PD_CONDITION = "Parkinson Disease"
VASCULAR = "Vascular Dementia"
HEART_FAILURE_CONDITION = "Heart Failure"

ADAS_COG = "Change From Baseline in ADAS-Cog 13 Score at Week 78"
ADAS_DESCRIPTION = (
    "The Alzheimer's Disease Assessment Scale - Cognitive Subscale. Analysed for efficacy in the "
    "modified intention-to-treat population using a validated rating instrument."
)

# The retrieved chunk and the one quote that is verbatim inside it (<= 40 words, no ellipsis).
CHUNK = (
    "No peer-reviewed publication reports the outcome of the terminated phase 3 programme, and the "
    "registry record remains the only public account of why the sponsor stopped it."
)
QUOTE = "No peer-reviewed publication reports the outcome of the terminated phase 3 programme"
CLAIM_TEXT = "No peer-reviewed publication reports the outcome of this programme."


def ad_records() -> list[dict[str, Any]]:
    """Four Alzheimer records: two COMPLETED (one with results), two TERMINATED with different texts."""
    return [
        record(
            "NCT10000001",
            overall_status="COMPLETED",
            phases=("PHASE2",),
            enrollment=(505, "ACTUAL"),
            has_results=True,
            results_first_post_date="2025-02-01",
            primary_outcomes=(
                {"measure": ADAS_COG, "description": ADAS_DESCRIPTION, "timeFrame": "Baseline to week 78"},
            ),
        ),
        record("NCT10000002", overall_status="COMPLETED", phases=("PHASE3",), enrollment=(300, "ESTIMATED")),
        record(
            "NCT10000003",
            overall_status="TERMINATED",
            why_stopped=SPONSOR_DECISION,
            phases=("PHASE2", "PHASE3"),
            lead_sponsor=("National Institute on Aging", "NIH"),
        ),
        record(
            "NCT10000004",
            overall_status="TERMINATED",
            why_stopped=AZELIRAGON_WHY_STOPPED,
            phases=("PHASE3",),
            last_known_status="ACTIVE_NOT_RECRUITING",
        ),
    ]


def pd_records() -> list[dict[str, Any]]:
    """One Parkinson record whose enrolment number appears in no Alzheimer result."""
    return [
        record(
            "NCT20000001",
            overall_status="RECRUITING",
            conditions=(PD_CONDITION,),
            interventions=(("DRUG", "BIIB122"),),
            enrollment=(777, "ACTUAL"),
        )
    ]


def thirds_records() -> list[dict[str, Any]]:
    """Three COMPLETED records, one with results: percent_with_results is 33.3 of 3."""
    return [
        record("NCT30000001", overall_status="COMPLETED", has_results=True),
        record("NCT30000002", overall_status="COMPLETED"),
        record("NCT30000003", overall_status="COMPLETED"),
    ]


def registry_api() -> CtApi:
    """The registry this run reads: Alzheimer by default, plus three other conditions."""
    return CtApi(
        ad_records(),
        by_condition={
            PD_CONDITION: pd_records(),
            VASCULAR: thirds_records(),
            HEART_FAILURE_CONDITION: ad_records(),
            "Nothing At All": [],
        },
    )


# ------------------------------------------------------------------------------- scripted model turns


def search(query: str = "anti-amyloid antibody other names and codes", **kw: Any) -> ToolCall:
    return call("vector_search", query=query, **kw)


def version_call() -> ToolCall:
    return call("ct_data_version")


def search_call(condition: str = AD_CONDITION, **overrides: Any) -> ToolCall:
    arguments: dict[str, Any] = {
        "condition": condition,
        "intervention": "",
        "status": "",
        "phase": "",
        "max_studies": 100,
    }
    arguments.update(overrides)
    return call("ct_search_studies", **arguments)


def counts_call(search_id: str = "s1") -> ToolCall:
    return call("ct_landscape_counts", search_id=search_id)


def stop_call(search_id: str = "s1") -> ToolCall:
    return call("ct_stop_reasons", search_id=search_id)


def stmt(
    statement: str,
    *,
    tool: str = "ct_landscape_counts",
    nct_id: str = "",
    tier: str = "database",
) -> dict[str, Any]:
    """One registry statement. The default tool is the counts, and counts read off registry records are
    tier `database` (contract 18.41, 18.43 item 2), so that is the default tier."""
    return {"tool": tool, "nct_id": nct_id, "statement": statement, "evidence_tier": tier}


def quote_cite(chunk_id: int = 1, text: str = QUOTE) -> dict[str, Any]:
    return {"kind": "quote", "chunk_id": chunk_id, "quote": text}


def claim(statement: str = CLAIM_TEXT, citations: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    return {"statement": statement, "citations": citations if citations is not None else [quote_cite()]}


SCOPE_MESSAGE = "Scope: ClinicalTrials.gov records only, one disease, as of the snapshot named below."


def submit(
    status: str = "ok",
    *,
    statements: list[dict[str, Any]] | None = None,
    claims: list[dict[str, Any]] | None = None,
    message: str = SCOPE_MESSAGE,
    **extra: Any,
) -> ToolCall:
    body: dict[str, Any] = {
        "status": status,
        "message": message,
        "statements": statements or [],
        "claims": claims or [],
    }
    body.update(extra)
    return call("submit_report", **body)


# ------------------------------------------------------------------------------- the statements that pass

VERSION_STATEMENT = (
    "Every ClinicalTrials.gov field in this run is as of the snapshot dataTimestamp "
    f"{DATA_TIMESTAMP} (API 2.0.5)."
)
SEARCH_STATEMENT = (
    "ct_search_studies reports that the registry holds 4 record(s) matching this query and that 4 were "
    "read as search s1."
)
COUNTS_STATEMENT = (
    "ct_landscape_counts over search s1 reports 4 distinct trial(s) from 4 record(s) read, of which 2 "
    "carry registry status COMPLETED; 1 of those 2 completed trial(s) carries posted results (50.0% of 2 "
    "completed trial(s))."
)
STOP_TEXT_STATEMENT = (
    "ClinicalTrials.gov record NCT10000003: registry status TERMINATED; whyStopped text as recorded: "
    f'"{SPONSOR_DECISION}".'
)
STOP_CLASS_STATEMENT = (
    "The rules in code give ClinicalTrials.gov record NCT10000004 the class efficacy_readout_recorded "
    "over the sponsor's own words; it is this agent's label, not a verdict on the trial."
)
AZELIRAGON_QUOTE_STATEMENT = (
    "ClinicalTrials.gov record NCT10000004: registry status TERMINATED; whyStopped text as recorded: "
    f'"{AZELIRAGON_WHY_STOPPED}"'
)


def good_statements() -> list[dict[str, Any]]:
    """One statement per tool of the happy run, each backed by that tool's own recorded result."""
    return [
        stmt(VERSION_STATEMENT, tool="ct_data_version", tier="database"),
        stmt(SEARCH_STATEMENT, tool="ct_search_studies", tier="database"),
        stmt(COUNTS_STATEMENT, tool="ct_landscape_counts", tier="database"),
        stmt(STOP_TEXT_STATEMENT, tool="ct_stop_reasons", nct_id="NCT10000003", tier="database"),
        stmt(
            STOP_CLASS_STATEMENT,
            tool="ct_stop_reasons",
            nct_id="NCT10000004",
            tier="computational_prediction",
        ),
    ]


def happy(
    *,
    statements: list[dict[str, Any]] | None = None,
    claims: list[dict[str, Any]] | None = None,
    status: str = "ok",
    message: str = SCOPE_MESSAGE,
    condition: str = AD_CONDITION,
) -> list[Any]:
    """Retrieve, read the snapshot, search, count, read the stop texts, retrieve again, submit, end."""
    return [
        turn(search()),
        turn(version_call()),
        turn(search_call(condition)),
        turn(counts_call()),
        turn(stop_call()),
        turn(search(query="publications reporting the readout or the stop")),
        turn(
            submit(
                status,
                statements=statements if statements is not None else good_statements(),
                claims=claims,
                message=message,
            )
        ),
        done(),
    ]


# ------------------------------------------------------------------------------- the run harness


def corpus(rows: list[dict[str, Any]]) -> Any:
    """A responder for `FakeConnectionFactory`: vector hits for a `<=>` query, one row by chunk_id, and the
    document record of each row's paper for agent 3's metadata-value check (contract 19.6)."""
    stored = {row["chunk_id"]: row for row in rows}
    documents = {
        row["document_id"]: {
            "id": row["document_id"], "source": "pubmed", "title": row.get("title"), "authors": [],
            "journal": row.get("journal"), "pub_year": row.get("pub_year"), "doi": row.get("doi"),
            "pmid": row.get("pmid"), "pmcid": row.get("pmcid"),
        }
        for row in rows
    }

    def respond(sql: str, params: Any) -> list[dict[str, Any]]:
        if "<=>" in sql:
            return [dict(row) for row in rows]
        if "FROM documents WHERE id = %s" in sql and isinstance(params, tuple):
            record = documents.get(params[0])
            return [dict(record)] if record else []
        if isinstance(params, dict) and "chunk_id" in params:
            row = stored.get(params["chunk_id"])
            return [dict(row)] if row else []
        return []

    return respond


class Run:
    """One `analyse_trials` call with a scripted model, a mocked registry and no database."""

    def __init__(
        self,
        script: Sequence[Any],
        *,
        api: CtApi | None = None,
        question: str = QUESTION,
        rows: list[dict[str, Any]] | None = None,
        settings: Settings | None = None,
        logger: Any = "default",
        embedder: Any = None,
        http: Any = None,
        wrap_llm: Any = None,
    ) -> None:
        self.api = api if api is not None else registry_api()
        self.router = self.api.router()
        self.owns_http = http is None
        self.http = ct_client(self.router) if http is None else http
        self.script = list(script)
        self.fake = FakeLLMClient(list(script))
        self.rows = [make_row(1, text=CHUNK)] if rows is None else rows
        self.factory = FakeConnectionFactory(corpus(self.rows))
        self.session = RetrievalSession()
        self.sink = MemorySink()
        self.logger = StepLogger(RUN_ID, [self.sink]) if logger == "default" else logger
        self.settings = settings or Settings()
        # The tool factory is wrapped only to pin its clock, so provenance timestamps are reproducible.
        real_factory = ta.make_trials_tools

        def fixed_clock_factory(http: Any, **kwargs: Any) -> Any:
            kwargs.setdefault("now", lambda: FIXED_NOW)
            return real_factory(http, **kwargs)

        ta.make_trials_tools = fixed_clock_factory  # type: ignore[assignment]
        try:
            self.report: TrialsReport = analyse_trials(
                self.fake if wrap_llm is None else wrap_llm(self.fake),
                self.factory,
                embedder if embedder is not None else FakeEmbedder(),
                self.http,
                question,
                settings=self.settings,
                session=self.session,
                logger=self.logger,
            )
        finally:
            ta.make_trials_tools = real_factory  # type: ignore[assignment]
            if self.owns_http:
                self.http.close()

    @property
    def requests(self) -> list[Any]:
        return self.fake.requests

    def blocks(self) -> list[dict[str, Any]]:
        return blocks(self.requests)

    def result_for(self, tool: str) -> dict[str, Any]:
        """The payload of the first tool_result that came back for `tool` (matched by its call id)."""
        wanted = {
            item.id
            for response in self.script
            for item in getattr(response, "tool_calls", [])
            if item.name == tool
        }
        for block in self.blocks():
            if block["tool_use_id"] in wanted:
                return payload(block)
        raise AssertionError(f"no tool_result for {tool}")

    def submissions(self) -> list[dict[str, Any]]:
        found: list[dict[str, Any]] = []
        for block in self.blocks():
            try:
                body = payload(block)
            except (ValueError, TypeError):
                continue
            if isinstance(body, dict) and "accepted" in body:
                found.append(body)
        return found

    def sql(self) -> list[str]:
        return [sql for conn in self.factory.connections for sql in conn.statements]


def failures_of(run: Run) -> list[str]:
    """The guard's reasons for refusing the last submission (and the assertion that it refused)."""
    submissions = run.submissions()
    assert submissions, "the model never got a submit_report result"
    assert submissions[-1]["accepted"] is False, submissions[-1]
    return [str(item) for item in submissions[-1]["failures"]]
