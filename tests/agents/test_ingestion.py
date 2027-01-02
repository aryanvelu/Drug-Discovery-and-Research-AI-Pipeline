"""Agent 1, agentic ingestion layer (contract 12.2a and 12.7): the model only picks queries.

The real loop, registry, budget, retrieval tools and deterministic pipeline all run; only the edges are fake:
FakeLLMClient, httpx.MockTransport for NCBI, FakeEmbedder and a fake connection factory. No network, no
database, no API keys.
"""
from __future__ import annotations

import itertools
import json
import socket
import threading
import time
from typing import Any

import pytest

from bioagents.agents import ingestion
from bioagents.agents.ingestion import (
    DEFAULT_MAX_PAPERS,
    MAX_INGEST_CALLS,
    MAX_PAPERS_LIMIT,
    MAX_STEPS,
    PAPERS_PER_CALL,
    SYSTEM_PROMPT,
    CoverageReport,
    IngestBudget,
    make_ingest_tools,
    run_ingestion_agent,
)
from bioagents.config import MAX_RESULTS_CAP, Settings
from bioagents.ingest.pipeline import HUMAN_SCOPE_EXCLUSION
from bioagents.literature.ncbi import NCBIClient
from bioagents.llm.fake import FakeLLMClient, text_response, tool_call_response
from bioagents.llm.types import ToolCall
from bioagents.retrieval.embedder import FakeEmbedder
from bioagents.retrieval.session import RetrievalSession
from bioagents.steplog import MemorySink, StepLogger
from bioagents.tools import ToolContext, ToolRegistry
from tests.ingest.helpers import CountingEmbedder, FakeNCBI, FakeStore, paper
from tests.literature.helpers import pubmed_set
from tests.retrieval.helpers import FakeConnectionFactory, make_row
from tests.tools.strict_helpers import assert_strict_within_budget

import httpx

SUBJECT = "LRRK2 in Alzheimer disease"
GENE = "HGNC:18618"
EMAIL = "tester@example.org"
ABSTRACT = "LRRK2 levels were elevated in patient cerebrospinal fluid samples."
SETTINGS = Settings()
_ids = itertools.count(1)


@pytest.fixture(autouse=True)
def _forbid_real_network(monkeypatch: pytest.MonkeyPatch) -> None:
    """Safety net: no test here may open a real socket."""

    def deny(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("real network access attempted in an ingestion-agent test")

    monkeypatch.setattr(socket.socket, "connect", deny)
    monkeypatch.setattr(socket, "create_connection", deny)
    monkeypatch.setattr(socket, "getaddrinfo", deny)


# ------------------------------------------------------------------------------ fakes


class AgentDB:
    """One responder for both jobs a connection does here: retrieval queries and the ingest statements."""

    def __init__(self, hits: Any = (), store: FakeStore | None = None) -> None:
        self.hits = list(hits)
        self.store = store if store is not None else FakeStore()

    def __call__(self, sql: str, params: Any) -> list[dict[str, Any]]:
        if "set_config" in sql or "ts_rank" in sql:
            return []
        if "<=>" in sql:
            return [dict(row) for row in self.hits]
        return self.store(sql, params)


def ncbi(fake: FakeNCBI) -> NCBIClient:
    return NCBIClient(
        EMAIL,
        transport=httpx.MockTransport(fake),
        min_interval_s=0.0,
        sleep=lambda seconds: None,
        clock=lambda: 0.0,
        rng=lambda: 0.5,
    )


def service(*, pmids: list[str] | None = None, **kwargs: Any) -> FakeNCBI:
    """A fake NCBI that finds `pmids` and can return a metadata record for each of them."""
    ids = pmids if pmids is not None else []
    kwargs.setdefault("search_ids", ids)
    kwargs.setdefault("articles", pubmed_set(*[paper(pmid, abstract=ABSTRACT) for pmid in ids]))
    return FakeNCBI(**kwargs)


def call(name: str, **arguments: Any) -> ToolCall:
    return ToolCall(id=f"call_{next(_ids)}", name=name, input=arguments)


def preview(query: str = "LRRK2 AND Alzheimer") -> ToolCall:
    return call("preview_pubmed", query=query)


def ingest(query: str = "LRRK2 AND Alzheimer") -> ToolCall:
    return call("ingest_pubmed", query=query)


def search(**arguments: Any) -> ToolCall:
    arguments.setdefault("query", "LRRK2 coverage")
    return call("vector_search", **arguments)


def finish(status: str = "sufficient", **arguments: Any) -> ToolCall:
    return call("finish", status=status, **arguments)


def turn(*calls: ToolCall) -> Any:
    return tool_call_response(*calls)


def done(text: str = "Finished.") -> Any:
    return text_response(text)


class Run:
    """One run_ingestion_agent call, with what the model, NCBI and the fake database saw."""

    def __init__(
        self,
        script: list[Any],
        *,
        hits: Any = (),
        store: FakeStore | None = None,
        pmids: list[str] | None = None,
        ncbi_service: FakeNCBI | None = None,
        subject: Any = SUBJECT,
        gene_id: str | None = None,
        max_papers: int = DEFAULT_MAX_PAPERS,
        logger: StepLogger | None = None,
        embedder: Any = None,
        factory: Any = None,
        settings: Settings | None = None,
    ) -> None:
        self.fake = FakeLLMClient(script)
        self.db = AgentDB(hits=hits, store=store)
        self.factory = factory if factory is not None else FakeConnectionFactory(self.db)
        self.service = ncbi_service if ncbi_service is not None else service(pmids=pmids)
        self.client = ncbi(self.service)
        self.embedder = embedder if embedder is not None else CountingEmbedder()
        try:
            self.report = run_ingestion_agent(
                self.fake,
                self.factory,
                self.client,
                self.embedder,
                subject,
                settings=settings or SETTINGS,
                logger=logger,
                gene_id=gene_id,
                max_papers=max_papers,
            )
        finally:
            self.client.close()

    @property
    def store(self) -> FakeStore:
        return self.db.store

    @property
    def requests(self) -> list[Any]:
        return self.fake.requests

    def blocks(self) -> list[dict[str, Any]]:
        """Every tool_result the model was sent, in order (needs one LLM call after the last tool call)."""
        found: list[dict[str, Any]] = []
        for message in self.requests[-1].messages:
            if message.role == "user" and isinstance(message.content, list):
                found.extend(b for b in message.content if b.get("type") == "tool_result")
        return found

    def last_block(self) -> dict[str, Any]:
        return self.blocks()[-1]


def error_text(block: dict[str, Any]) -> str:
    assert block["is_error"] is True, f"expected a refused tool call, got {block['content'][:200]}"
    return str(block["content"])


def payload(block: dict[str, Any]) -> Any:
    assert block["is_error"] is False, block["content"]
    return json.loads(block["content"])


# ============================================================================== wiring and prompt


def test_the_agent_gets_exactly_the_contract_tools() -> None:
    tools = make_ingest_tools(
        FakeConnectionFactory(AgentDB()), ncbi(service()), FakeEmbedder(), RetrievalSession(), IngestBudget()
    )
    # The dossier lookup is the fifth: CLAUDE.md requires one in every agent (contract 12.9).
    assert [t.name for t in tools] == [
        "preview_pubmed", "ingest_pubmed", "vector_search", "dossier_lookup", "finish",
    ]
    assert all(t.input_model.model_config.get("extra") == "forbid" for t in tools)


def test_the_request_uses_the_configured_model_prompt_and_timeout() -> None:
    run = Run([done("nothing to do")])
    request = run.requests[0]
    assert request.model == SETTINGS.agent_model
    assert request.system == SYSTEM_PROMPT
    assert request.timeout_s == SETTINGS.llm_timeout_s
    assert sorted(spec.name for spec in request.tools) == [
        "dossier_lookup", "finish", "ingest_pubmed", "preview_pubmed", "vector_search",
    ]
    # Contract 15.13: strict within the API's limits, the critical finish tool always strict (this registry
    # fits whole, so every tool is strict).
    assert_strict_within_budget(request.tools, critical=["finish"])


def test_the_subject_is_handed_over_as_data_with_the_budget() -> None:
    run = Run([done()], max_papers=7)
    task = run.requests[0].messages[-1].content
    assert f"<subject>{SUBJECT}</subject>" in task
    assert "at most 7 new papers and 5 ingest calls" in task


def test_a_required_gene_is_named_in_the_task() -> None:
    run = Run([done()], gene_id=GENE)
    assert f'gene_id="{GENE}"' in run.requests[0].messages[-1].content


def test_the_contract_limits_are_the_ones_in_the_code() -> None:
    assert (MAX_STEPS, MAX_INGEST_CALLS, DEFAULT_MAX_PAPERS, MAX_PAPERS_LIMIT) == (12, 5, 30, 50)


# ============================================================================== the human-only scope filter


def test_the_scope_filter_is_added_to_every_query_the_model_supplies() -> None:
    run = Run([turn(preview("LRRK2 AND Alzheimer"), ingest("APOE AND dementia")), done()], pmids=["40000001"])
    terms = run.service.pubmed_terms
    assert terms == [
        f"(LRRK2 AND Alzheimer) {HUMAN_SCOPE_EXCLUSION}",
        f"(APOE AND dementia) {HUMAN_SCOPE_EXCLUSION}",
    ]


@pytest.mark.parametrize(
    "query",
    [
        "mice[MeSH Terms]",  # the model trying to leave the human scope
        "LRRK2) OR (1=1",  # unbalanced brackets
        "animals[MeSH Terms] NOT humans[MeSH Terms]",
        "LRRK2 NOT (animals[MeSH Terms] NOT humans[MeSH Terms])",
    ],
)
def test_the_scope_filter_cannot_be_dropped_whatever_the_model_writes(query) -> None:
    run = Run([turn(preview(query)), done()])
    assert run.service.pubmed_terms == [f"({query}) {HUMAN_SCOPE_EXCLUSION}"]


def test_the_year_floor_and_the_per_call_cap_are_applied_for_the_model() -> None:
    run = Run([turn(ingest()), done()], pmids=["40000001"])
    (search_params,) = run.service.calls("esearch.fcgi", "pubmed")
    assert search_params["mindate"] == str(SETTINGS.min_pub_year) and search_params["datetype"] == "pdat"
    assert search_params["retmax"] == str(PAPERS_PER_CALL)


def test_the_configured_year_floor_is_the_one_the_tools_use() -> None:
    settings = SETTINGS.model_copy(update={"min_pub_year": 1975})
    run = Run([turn(preview()), done()], settings=settings)
    assert run.service.calls("esearch.fcgi", "pubmed")[0]["mindate"] == "1975"


def test_the_report_keeps_the_models_own_query_text() -> None:
    run = Run([turn(ingest("LRRK2 AND tau")), done()], pmids=["40000001"])
    assert run.report.queries == ["LRRK2 AND tau"]
    assert run.report.reports[0].query == f"(LRRK2 AND tau) {HUMAN_SCOPE_EXCLUSION}"


# ============================================================================== preview stores nothing


def test_previewing_touches_no_database_and_stores_nothing() -> None:
    run = Run([turn(preview()), done()], pmids=["40000001", "40000002"])
    assert run.factory.calls == 0, "preview_pubmed must not open a connection"
    assert run.store.documents == [] and run.store.chunks == []
    assert run.embedder.calls == []
    titles = payload(run.last_block())
    assert [t["pmid"] for t in titles] == ["40000001", "40000002"]
    assert set(titles[0]) == {"pmid", "title"}


def test_a_preview_asks_for_at_most_the_per_call_number_of_titles() -> None:
    run = Run([turn(preview()), done()], pmids=["40000001"])
    assert run.service.calls("esearch.fcgi", "pubmed")[0]["retmax"] == str(PAPERS_PER_CALL)


def test_preview_titles_are_cut_so_one_page_cannot_flood_the_context() -> None:
    long_title = "T" * 900
    run = Run(
        [turn(preview()), done()],
        ncbi_service=service(pmids=["40000001"], articles=pubmed_set(paper("40000001", title=long_title, abstract=ABSTRACT))),
    )
    (item,) = payload(run.last_block())
    assert len(item["title"]) == 500


def test_a_preview_alone_never_counts_as_coverage() -> None:
    run = Run([turn(preview()), turn(finish("sufficient")), done()], pmids=["40000001"])
    assert "sufficient" in error_text(run.last_block())
    assert run.report.status == "error"


# ============================================================================== the ingest path


def test_an_ingest_call_runs_the_deterministic_pipeline() -> None:
    run = Run([turn(ingest()), done()], pmids=["40000001"])
    report = payload(run.last_block())
    assert report["found"] == 1 and report["new_documents"] == 1 and report["chunks"] == 1
    assert run.store.chunks[0]["evidence_tier"] == "literature"
    assert run.store.chunks[0]["gene_ids"] == [GENE]
    assert run.report.reports[0].new_documents == 1
    assert run.factory.calls == 1 and run.factory.connections[0].closed is True


def test_a_database_failure_is_reported_without_leaking_the_dsn() -> None:
    import psycopg

    boom = psycopg.OperationalError("connection to 127.0.0.1 failed: password=super-secret dbname=bioagents")
    run = Run([turn(ingest()), done()], factory=FakeConnectionFactory(factory_error=boom))
    message = error_text(run.last_block())
    assert "database connection failed" in message
    assert "secret" not in message and "127.0.0.1" not in message


# ============================================================================== the paper and call budget


def test_the_call_budget_stops_the_sixth_ingest() -> None:
    script = [turn(ingest(f"query {i}")) for i in range(MAX_INGEST_CALLS + 1)] + [done()]
    run = Run(script, pmids=[])
    blocks = run.blocks()
    assert len(blocks) == MAX_INGEST_CALLS + 1
    assert all(b["is_error"] is False for b in blocks[:MAX_INGEST_CALLS])
    assert "at most 5 ingest calls" in error_text(blocks[-1])
    assert len(run.report.queries) == MAX_INGEST_CALLS, "a refused call is not recorded as a query"
    assert len(run.service.calls("esearch.fcgi", "pubmed")) == MAX_INGEST_CALLS


def test_the_paper_budget_caps_the_first_call_and_refuses_the_next() -> None:
    run = Run(
        [turn(ingest("first")), turn(ingest("second")), done()],
        pmids=["40000001", "40000002", "40000003"],
        max_papers=2,
    )
    searches = run.service.calls("esearch.fcgi", "pubmed")
    assert searches[0]["retmax"] == "2", "the call may only ask for the papers left in the budget"
    first, second = run.blocks()
    assert payload(first)["new_documents"] == 2
    assert "at most 2 new papers" in error_text(second)
    assert len(run.store.documents) == 2
    assert len(searches) == 1, "the refused call never reaches NCBI"


def test_the_per_call_cap_holds_even_with_a_large_budget() -> None:
    run = Run([turn(ingest()), done()], pmids=[], max_papers=MAX_PAPERS_LIMIT)
    assert run.service.calls("esearch.fcgi", "pubmed")[0]["retmax"] == str(PAPERS_PER_CALL)


def test_a_loop_step_asks_for_far_fewer_papers_than_the_pipeline_allows() -> None:
    """The agent's per-call limit and the deterministic pipeline's cap are separate numbers on purpose:
    one loop step has to stay small enough for its output limit and its timeout."""
    assert PAPERS_PER_CALL < MAX_RESULTS_CAP


def test_papers_that_were_already_indexed_do_not_use_up_the_budget() -> None:
    store = FakeStore(indexed={"40000001"})
    run = Run(
        [turn(ingest("first")), turn(ingest("second")), done()],
        pmids=["40000001"],
        store=store,
        max_papers=1,
    )
    first, second = run.blocks()
    assert payload(first)["skipped_existing"] == 1
    assert payload(second)["skipped_existing"] == 1, "no paper was added, so the budget still allows a call"


# ------------------------------------------------------------------ an abandoned ingest cannot overspend


class BlockingFactory:
    """A connection factory that hangs until released, to model an ingest the registry gives up waiting for."""

    def __init__(self, db: AgentDB) -> None:
        self.release = threading.Event()
        self.started = threading.Event()
        self.db = db
        self.calls = 0

    def __call__(self) -> Any:
        self.calls += 1
        self.started.set()
        if not self.release.wait(timeout=10):
            raise AssertionError("the blocked ingest was never released")
        from tests.retrieval.helpers import FakeConnection

        return FakeConnection(self.db)


def test_an_ingest_abandoned_on_timeout_cannot_push_the_run_over_budget() -> None:
    """The registry cannot kill a timed-out tool thread, so papers are reserved before the ingest starts."""
    budget = IngestBudget(max_papers=10, max_ingest_calls=3)
    db = AgentDB()
    factory = BlockingFactory(db)
    tools = make_ingest_tools(factory, ncbi(service(pmids=[])), FakeEmbedder(), RetrievalSession(), budget)
    registry = ToolRegistry()
    for tool in tools:
        registry.register(tool.model_copy(update={"timeout_s": 0.2}) if tool.name == "ingest_pubmed" else tool)
    ctx = ToolContext(run_id="timeout-test")

    timed_out = registry.execute("ingest_pubmed", {"query": "hanging"}, ctx)
    assert timed_out.ok is False and timed_out.error_kind == "timeout"
    assert factory.started.is_set()

    # The abandoned thread still holds its reservation: all 10 papers are claimed, so a second call is refused.
    while_in_flight = registry.execute("ingest_pubmed", {"query": "second"}, ctx)
    assert while_in_flight.ok is False
    assert "at most 10 new papers" in while_in_flight.content
    assert budget.ingest_calls == 1, "the abandoned call used one call; the refused one used none"
    assert budget.queries == ["hanging"]

    factory.release.set()
    for _ in range(200):  # let the abandoned thread finish and release what it did not use
        if budget.reports:
            break
        time.sleep(0.02)
    assert budget.papers_used == 0 and len(budget.reports) == 1

    allowed_again = registry.execute("ingest_pubmed", {"query": "third"}, ctx)
    assert allowed_again.ok is True, "the reservation was released when the abandoned ingest ended"
    assert registry.execute("ingest_pubmed", {"query": "fourth"}, ctx).ok is True
    assert budget.ingest_calls == 3
    assert "at most 3 ingest calls" in registry.execute("ingest_pubmed", {"query": "fifth"}, ctx).content


def test_a_search_during_an_unfinished_ingest_does_not_count_as_evidence() -> None:
    budget = IngestBudget(max_papers=10)
    budget.reserve("in flight")
    budget.note_search_hits()
    with pytest.raises(ValueError, match="after the last ingest"):
        budget.conclude(ingestion._FinishInput(status="sufficient"))


@pytest.mark.parametrize("max_papers", [0, -1, 51, 100, True, False, 1.5, "10", None])
def test_an_impossible_paper_budget_is_refused(max_papers) -> None:
    with pytest.raises(ValueError, match="max_papers"):
        IngestBudget(max_papers=max_papers)


@pytest.mark.parametrize("max_calls", [0, -1, True, 2.5, "5", None])
def test_an_impossible_call_budget_is_refused(max_calls) -> None:
    with pytest.raises(ValueError, match="max_ingest_calls"):
        IngestBudget(max_ingest_calls=max_calls)


# ============================================================================== "sufficient" needs evidence


HITS = [make_row(1, text="LRRK2 levels were elevated in patients."), make_row(2, text="A second passage.")]


def test_sufficient_is_accepted_after_a_search_that_returned_hits() -> None:
    run = Run([turn(search()), turn(finish("sufficient", gaps=[], message="Covered.")), done()], hits=HITS)
    assert payload(run.last_block()) == {"accepted": "sufficient"}
    assert run.report.status == "sufficient" and run.report.message == "Covered."


def test_sufficient_without_any_search_is_refused() -> None:
    run = Run([turn(finish("sufficient")), done()])
    assert "vector_search hits after the last ingest" in error_text(run.last_block())
    assert run.report.status == "error"
    assert run.report.message == "the model stopped without calling finish"


def test_sufficient_after_a_search_that_found_nothing_is_refused() -> None:
    run = Run([turn(search()), turn(finish("sufficient")), done()], hits=[])
    assert payload(run.blocks()[0]) == []  # an empty list means nothing relevant was found
    assert "vector_search hits" in error_text(run.last_block())
    assert run.report.status == "error"


def test_an_ingest_after_the_last_search_invalidates_the_evidence() -> None:
    run = Run(
        [turn(search()), turn(ingest()), turn(finish("sufficient")), done()],
        hits=HITS,
        pmids=["40000001"],
    )
    assert "after the last ingest" in error_text(run.last_block())
    assert run.report.status == "error"


def test_searching_again_after_the_ingest_restores_the_evidence() -> None:
    run = Run(
        [turn(search()), turn(ingest()), turn(search()), turn(finish("sufficient")), done()],
        hits=HITS,
        pmids=["40000001"],
    )
    assert payload(run.last_block()) == {"accepted": "sufficient"}
    assert run.report.status == "sufficient"


def test_with_a_required_gene_only_searches_filtered_to_it_count() -> None:
    run = Run([turn(search()), turn(finish("sufficient")), done()], hits=HITS, gene_id=GENE)
    assert "vector_search hits" in error_text(run.last_block())
    assert run.report.status == "error"


def test_with_a_required_gene_a_filtered_search_counts() -> None:
    run = Run([turn(search(gene_id=GENE)), turn(finish("sufficient")), done()], hits=HITS, gene_id=GENE)
    assert payload(run.last_block()) == {"accepted": "sufficient"}
    assert run.report.status == "sufficient"


def test_a_search_for_another_gene_does_not_count() -> None:
    run = Run([turn(search(gene_id="HGNC:613")), turn(finish("sufficient")), done()], hits=HITS, gene_id=GENE)
    assert "vector_search hits" in error_text(run.last_block())


@pytest.mark.parametrize("status", ["insufficient", "exhausted"])
def test_the_honest_statuses_need_no_evidence(status) -> None:
    run = Run([turn(finish(status, gaps=["no trials data"], message="Thin.")), done()])
    assert payload(run.last_block()) == {"accepted": status}
    assert run.report.status == status
    assert run.report.gaps == ["no trials data"] and run.report.message == "Thin."


def test_the_last_accepted_conclusion_wins() -> None:
    run = Run(
        [turn(finish("insufficient", message="first")), turn(finish("exhausted", message="second")), done()],
    )
    assert run.report.status == "exhausted" and run.report.message == "second"


# ============================================================================== free text is never a conclusion


def test_free_text_claiming_coverage_is_not_a_conclusion() -> None:
    run = Run([done("The knowledge base now covers the subject sufficiently.")])
    assert run.report.status == "error"
    assert run.report.message == "the model stopped without calling finish"
    assert run.report.gaps == []


def test_free_text_cannot_upgrade_an_honest_conclusion() -> None:
    run = Run([turn(finish("insufficient", message="gaps remain")), done("Actually the coverage is sufficient.")])
    assert run.report.status == "insufficient" and run.report.message == "gaps remain"


def test_a_refused_ingest_plus_free_text_is_still_an_error() -> None:
    run = Run([turn(ingest("")), done("I ingested everything; coverage is sufficient.")])
    assert run.report.status == "error"
    assert run.report.queries == []


def test_reaching_the_step_limit_is_reported_as_max_steps() -> None:
    run = Run([turn(search()) for _ in range(MAX_STEPS)], hits=[])
    assert len(run.requests) == MAX_STEPS
    assert run.report.status == "max_steps"
    assert "max_steps=12" in run.report.message


def test_an_accepted_conclusion_survives_a_later_llm_failure() -> None:
    from bioagents.llm.errors import LLMServerError

    run = Run([turn(finish("insufficient", message="kept")), LLMServerError("down")])
    assert run.report.status == "insufficient" and run.report.message == "kept"


def test_a_refusal_is_reported_as_refused() -> None:
    run = Run([text_response("I cannot help with that.", stop_reason="refusal", stop_details={"category": "other"})])
    assert run.report.status == "refused"
    assert "refusal" in run.report.message


def test_an_llm_error_ends_the_run_as_an_error() -> None:
    from bioagents.llm.errors import LLMTimeoutError

    run = Run([LLMTimeoutError("timed out")])
    assert run.report.status == "error" and "LLMTimeoutError" in run.report.message


# ============================================================================== argument validation (rule 4)


@pytest.mark.parametrize(
    "arguments",
    [
        {"query": ""},
        {"query": "   "},
        {"query": "x" * 501},
        {"query": 7},
        {"query": None},
        {"query": ["LRRK2"]},
        {},
        {"query": "LRRK2", "max_results": 50},
        {"query": "LRRK2", "min_year": 1990},
    ],
)
def test_a_bad_ingest_argument_is_rejected_before_the_tool_runs(arguments) -> None:
    run = Run([turn(call("ingest_pubmed", **arguments)), done()])
    assert "Invalid arguments" in error_text(run.last_block())
    assert run.service.requests == [], "NCBI is never called for a rejected argument"
    assert run.report.queries == [] and run.store.documents == []


@pytest.mark.parametrize(
    "arguments",
    [
        {"status": "great"},
        {"status": "sufficient", "gaps": "a string"},
        {"status": "insufficient", "message": "m" * 2001},
        {"status": "insufficient", "gaps": ["g" * 501]},
        {"status": "insufficient", "gaps": [f"gap {i}" for i in range(21)]},
        {"status": None},
        {},
    ],
)
def test_a_bad_finish_argument_is_rejected_and_records_no_conclusion(arguments) -> None:
    run = Run([turn(call("finish", **arguments)), done()])
    assert "Invalid arguments" in error_text(run.last_block())
    assert run.report.status == "error"


def test_an_unknown_tool_is_refused() -> None:
    run = Run([turn(call("store_everything", query="x")), done()])
    assert "Unknown tool" in error_text(run.last_block())
    assert run.report.status == "error"


@pytest.mark.parametrize("subject", ["", "   ", "\n", None, 7, ["a subject"]])
def test_an_empty_subject_is_refused(subject) -> None:
    with pytest.raises(ValueError, match="subject"):
        Run([done()], subject=subject)


def test_the_subject_is_trimmed() -> None:
    run = Run([done()], subject="  LRRK2  ")
    assert run.report.subject == "LRRK2"


@pytest.mark.parametrize("max_papers", [0, 51, True, "30"])
def test_run_ingestion_agent_validates_the_paper_budget(max_papers) -> None:
    with pytest.raises(ValueError, match="max_papers"):
        Run([done()], max_papers=max_papers)


# ============================================================================== step logging (rule 6)


def test_every_llm_call_and_tool_call_is_logged() -> None:
    sink = MemorySink()
    logger = StepLogger(run_id="22222222-2222-2222-2222-222222222222", sinks=[sink])
    Run([turn(ingest("logged query")), turn(finish("insufficient")), done()], pmids=["40000001"], logger=logger)
    names = [r.name for r in sink.records]
    assert names.count(SETTINGS.agent_model) == 3, "one step per LLM call"
    assert "ingest_pubmed" in names and "finish" in names
    # The deterministic pipeline logs its own steps inside the tool call.
    assert "pubmed_search" in names and "ingest_document" in names
    tool_steps = [r for r in sink.records if r.name == "ingest_pubmed"]
    assert tool_steps[0].inputs == {"query": "logged query"}
    assert tool_steps[0].duration_ms >= 0 and tool_steps[0].error is None
    assert "new_documents" in str(tool_steps[0].output)
    assert [r.step_index for r in sink.records] == list(range(len(sink.records)))


def test_a_rejected_tool_call_is_logged_with_its_error_kind() -> None:
    sink = MemorySink()
    logger = StepLogger(run_id="22222222-2222-2222-2222-222222222222", sinks=[sink])
    Run([turn(ingest("")), done()], logger=logger)
    rejected = [r for r in sink.records if r.name == "ingest_pubmed"]
    assert len(rejected) == 1 and rejected[0].error == "invalid_arguments"


def test_the_run_id_is_shared_with_the_logger() -> None:
    sink = MemorySink()
    logger = StepLogger(run_id="33333333-3333-3333-3333-333333333333", sinks=[sink])
    Run([done()], logger=logger)
    assert {r.run_id for r in sink.records} == {"33333333-3333-3333-3333-333333333333"}


# ============================================================================== the report


def test_the_report_carries_everything_that_happened() -> None:
    run = Run(
        [turn(ingest("first")), turn(search()), turn(finish("sufficient", gaps=["older papers"], message="Good.")), done()],
        hits=HITS,
        pmids=["40000001"],
    )
    assert isinstance(run.report, CoverageReport)
    assert run.report.model_dump()["status"] == "sufficient"
    assert run.report.subject == SUBJECT
    assert run.report.queries == ["first"]
    assert len(run.report.reports) == 1 and run.report.reports[0].new_documents == 1
    assert run.report.gaps == ["older papers"]


def test_the_report_lists_ingests_even_when_the_run_ends_badly() -> None:
    from bioagents.llm.errors import LLMTimeoutError

    run = Run([turn(ingest("partial")), LLMTimeoutError("gone")])
    assert run.report.status == "error"
    assert run.report.queries == ["partial"]
    assert len(run.report.reports) == 1
