"""Adversarial tests for agent 18, the hypothesis critic (contract 19.4, check layer 19.2, citation check 19.6).

Every test goes end to end through `critique()`: a scripted `FakeLLMClient` plays the model, Crossref and
Europe PMC answer through `httpx.MockTransport` (body builders from `tests/critic/helpers.py`), the database
is a small in-memory fake that answers exactly the SQL the critic sends, and `hybrid_search` is stubbed so the
contradiction search never touches pgvector. No network, no database, no real key.

What is pinned:

* the code-written blockers (a retracted cited paper, a citation failing the shared check) are present
  whatever the model submits, and a lower model severity on the same statement and check is raised, with
  `severity_raised_from` recorded;
* the mandatory checklist refuses a submission until every cited DOI/PMID was retraction-checked, the audit
  covered every statement with its own text, tier and cited tiers, and a contradiction search ran per
  distinct statement -- each omission named on its own;
* unclear retraction statuses must be stated in a `retraction` item naming the document; an unmatched number
  needs a `numbers` item and yields `pass_with_issues`, not `blocked`;
* item evidence passes the shared citation check; every number in the critic's prose comes from the target,
  a critic result or the item's verified quotes; accusing words and absolute-absence phrases are refused,
  each with an accepted twin;
* statuses and verdicts on refusal, the step limit, no accepted critique, bad targets and a prefetch failure;
* full precision in `CriticRecord` against 4-significant-figure values shown to the model; nothing written
  to the dossier; the reasoning model runs the loop; the Claude 5.x request rules;
* a pinned finding: a retraction result that lands after the registry's timeout still satisfies the
  checklist (no deadline guard like agent 8's).
"""
from __future__ import annotations

import itertools
import json
import re
import threading
import time
from collections.abc import Callable, Sequence
from typing import Any
from urllib.parse import unquote

import httpx
import pytest

from bioagents.agents import hypothesis_critic as hc
from bioagents.config import Settings
from bioagents.critic import contradict as cd
from bioagents.critic import tools as ct
from bioagents.critic.contradict import NOTHING_FOUND
from bioagents.critic.retraction import critic_http_client
from bioagents.llm.fake import FakeLLMClient, text_response, tool_call_response
from bioagents.llm.types import LLMRequest, LLMResponse, ToolCall
from bioagents.retrieval.embedder import FakeEmbedder
from bioagents.retrieval.search import RetrievedChunk
from bioagents.retrieval.session import RetrievalSession
from bioagents.steplog import MemorySink, StepLogger
from tests.critic.helpers import (
    MAILTO,
    Router,
    crossref_body,
    crossref_entry,
    epmc_body,
    epmc_record,
    json_response,
)

RUN = "run-critic-e2e"  # no digits, so the run id can never supply a number to the number check
N_DOCUMENTS = 42

# ---------------------------------------------------------------------------------------------- the corpus

# document id -> identifiers on record, and how Crossref / Europe PMC answer for it.
DOCS: dict[int, dict[str, Any]] = {
    101: {"doi": "10.1000/clean.1", "pmid": "31000001", "status": "clean"},
    102: {"doi": "10.1000/retracted.2", "pmid": "31000002", "status": "retracted"},
    103: {"doi": "10.1000/eoc.3", "pmid": None, "status": "eoc"},
    104: {"doi": "10.1000/corr.4", "pmid": None, "status": "corrected"},
    105: {"doi": "10.1000/unknown.5", "pmid": None, "status": "unknown"},
    106: {"doi": None, "pmid": None, "status": "no_identifier"},
    107: {"doi": None, "pmid": "31000007", "status": "pmid_only"},
}

# chunk id -> (document id, tier, full text)
CHUNKS: dict[int, tuple[int, str, str]] = {
    11: (101, "literature", "In this cohort, APOE4 carriers had higher amyloid PET signal than non-carriers. "
                            "A subgroup of 64 participants was scanned twice."),
    12: (102, "literature", "APOE4 carriers showed faster cognitive decline than non-carriers over follow-up."),
    13: (103, "literature", "TREM2 variants were associated with higher microglial activation in carriers."),
    14: (104, "literature", "Plasma p-tau217 rose earlier than amyloid PET positivity in this cohort."),
    15: (105, "literature", "LRRK2 kinase activity was elevated in patient-derived neurons."),
    16: (106, "literature", "SNCA aggregation increased after lysosomal stress in cultured neurons."),
    17: (101, "computational_prediction", "Docking predicted that compound X binds APOE4 with a score of -9.1."),
    18: (107, "literature", "GBA1 variant carriers had lower glucocerebrosidase activity in blood."),
}


def quote(chunk_id: int, text: str) -> dict[str, Any]:
    return {"kind": "quote", "chunk_id": chunk_id, "quote": text}


S_CLEAN = {"text": "APOE4 carriers had higher amyloid PET signal than non-carriers.",
           "citations": [quote(11, "APOE4 carriers had higher amyloid PET signal than non-carriers")]}
S_RETRACTED = {"text": "APOE4 carriers showed faster cognitive decline than non-carriers.",
               "citations": [quote(12, "APOE4 carriers showed faster cognitive decline than non-carriers")]}
S_EOC = {"text": "TREM2 variants were associated with higher microglial activation.",
         "citations": [quote(13, "TREM2 variants were associated with higher microglial activation")]}
S_CORRECTED = {"text": "Plasma p-tau217 rose earlier than amyloid PET positivity.",
               "citations": [quote(14, "Plasma p-tau217 rose earlier than amyloid PET positivity")]}
S_UNKNOWN = {"text": "LRRK2 kinase activity was elevated in patient-derived neurons.",
             "citations": [quote(15, "LRRK2 kinase activity was elevated in patient-derived neurons")]}
S_NO_ID = {"text": "SNCA aggregation increased after lysosomal stress.",
           "citations": [quote(16, "SNCA aggregation increased after lysosomal stress")]}
S_PMID_ONLY = {"text": "GBA1 variant carriers had lower glucocerebrosidase activity in blood.",
               "citations": [quote(18, "GBA1 variant carriers had lower glucocerebrosidase activity in blood")]}
# The number 2.5 is nowhere in its citation: a numbers flag, not a citation failure.
S_NUMBERS = {"text": "APOE4 carriers had 2.5-fold higher amyloid PET signal than non-carriers.",
             "citations": [quote(11, "APOE4 carriers had higher amyloid PET signal than non-carriers")]}
# Citations that fail the shared check in three different ways.
S_BAD_QUOTE = {"text": "APOE4 carriers had higher amyloid PET signal than non-carriers.",
               "citations": [quote(11, "APOE4 carriers had dramatically higher amyloid PET signal")]}
S_UNRETRIEVED = {"text": "APOE4 carriers had higher amyloid PET signal than non-carriers.",
                 "citations": [quote(999, "APOE4 carriers had higher amyloid PET signal")]}
S_PREDICTION_CITED = {"text": "Compound X binds APOE4.",
                      "citations": [quote(17, "compound X binds APOE4")]}

# A literature chunk the contradiction search returns (not cited by any target).
COUNTER = RetrievedChunk(
    chunk_id=77, document_id=1077, section="results", evidence_tier="literature", score=0.9,
    text="In an independent cohort, APOE4 carriers did not show higher amyloid PET signal.",
    title="Counter paper", pmid="32000077", pmcid=None, doi="10.1000/counter.77", pub_year=2023, journal="J Test",
)
COUNTER_PREDICTION = COUNTER.model_copy(update={
    "chunk_id": 78, "document_id": 1078, "evidence_tier": "computational_prediction",
    "text": "A model predicted that APOE4 carriers would not show higher amyloid PET signal.",
})
COUNTER_QUOTE = "APOE4 carriers did not show higher amyloid PET signal"


def document_row(doc_id: int) -> dict[str, Any]:
    info = DOCS[doc_id]
    return {"id": doc_id, "document_id": doc_id, "source": "pubmed", "title": f"Paper {doc_id}", "authors": [],
            "journal": "J Test", "pub_year": 2022, "doi": info["doi"], "pmid": info["pmid"], "pmcid": None}


def chunk_row(chunk_id: int) -> dict[str, Any]:
    doc_id, tier, text = CHUNKS[chunk_id]
    doc = document_row(doc_id)
    return {"chunk_id": chunk_id, "document_id": doc_id, "text": text, "section": "results", "evidence_tier": tier,
            "score": 0.0, "title": doc["title"], "pmid": doc["pmid"], "pmcid": None, "doi": doc["doi"],
            "pub_year": 2022, "journal": "J Test"}


# ---------------------------------------------------------------------------------------------- fake database


class FakeCursor:
    def __init__(self, db: FakeDB) -> None:
        self.db = db
        self._many: list[dict[str, Any]] = []
        self._one: dict[str, Any] | None = None

    def __enter__(self) -> FakeCursor:
        return self

    def __exit__(self, *exc: object) -> None:
        return None

    def execute(self, sql: str, params: Any = None) -> None:
        self.db.executed.append((sql, params))
        flat = " ".join(sql.split())
        if "count(DISTINCT c.document_id)" in flat:
            self._one = {"n": self.db.n_documents}
        elif "FROM chunks c JOIN documents d" in flat and "ANY(%(ids)s)" in flat:
            self._many = [chunk_row(i) for i in params["ids"] if i in CHUNKS]
        elif "FROM documents WHERE id = ANY(%(ids)s)" in flat:
            self._many = [{"document_id": i, "source": "pubmed", "doi": DOCS[i]["doi"], "pmid": DOCS[i]["pmid"]}
                          for i in params["ids"] if i in DOCS]
        elif "FROM documents WHERE id = %s" in flat:
            doc_id = params[0]
            self._one = document_row(doc_id) if doc_id in DOCS else None
        else:
            raise AssertionError(f"unexpected SQL from the critic: {flat[:200]}")

    def fetchall(self) -> list[dict[str, Any]]:
        return list(self._many)

    def fetchone(self) -> dict[str, Any] | None:
        return self._one


class FakeConn:
    def __init__(self, db: FakeDB) -> None:
        self.db = db
        self.closed = False

    def cursor(self) -> FakeCursor:
        return FakeCursor(self.db)

    def rollback(self) -> None:
        return None

    def close(self) -> None:
        self.closed = True


class FakeDB:
    def __init__(self, n_documents: int = N_DOCUMENTS) -> None:
        self.n_documents = n_documents
        self.executed: list[Any] = []
        self.connections: list[FakeConn] = []

    def factory(self) -> FakeConn:
        conn = FakeConn(self)
        self.connections.append(conn)
        return conn


# ---------------------------------------------------------------------------------------------- the harness


def _doc_by_doi(doi: str) -> int | None:
    return next((i for i, d in DOCS.items() if d["doi"] and d["doi"] == doi.lower()), None)


def _doc_by_pmid(pmid: str) -> int | None:
    return next((i for i, d in DOCS.items() if d["pmid"] == pmid), None)


class Critic:
    """One `critique()` run with every dependency faked and inspectable."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, *, candidates: Sequence[RetrievedChunk] = (),
                 settings: Settings | None = None, conn_factory: Callable[[], Any] | None = None,
                 epmc_gate: threading.Event | None = None) -> None:
        self.db = FakeDB()
        self.conn_factory = conn_factory or self.db.factory
        self.candidates = list(candidates)
        self.epmc_gate = epmc_gate
        self.settings = settings or Settings(ncbi_email=MAILTO)
        self.sink = MemorySink()
        self.session = RetrievalSession()
        self.router = Router(self._crossref, self._europepmc)
        self.record: ct.CriticRecord | None = None
        self.searches: list[str] = []
        monkeypatch.setattr(cd, "hybrid_search", self._search)
        real = hc.make_critic_tools

        def capture(**kwargs: Any) -> Any:
            tools, record = real(**kwargs)
            self.record = record
            return tools, record

        monkeypatch.setattr(hc, "make_critic_tools", capture)

    # -- fakes
    def _search(self, conn: Any, embedder: Any, query: str, **kwargs: Any) -> list[RetrievedChunk]:
        self.searches.append(query)
        return [c.model_copy() for c in self.candidates]

    def _crossref(self, request: httpx.Request) -> httpx.Response:
        doi = unquote(request.url.path.split("/v1/works/", 1)[1]).lower()
        doc_id = _doc_by_doi(doi)
        if doc_id is None:
            return json_response({"status": "error"}, status=404)
        status = DOCS[doc_id]["status"]
        updated_by = {
            "retracted": [crossref_entry("retraction", "retraction-watch")],
            "eoc": [crossref_entry("expression_of_concern")],
            "corrected": [crossref_entry("correction")],
        }.get(status, [])
        return json_response(crossref_body(doi, updated_by=updated_by))

    def _europepmc(self, request: httpx.Request) -> httpx.Response:
        if self.epmc_gate is not None:
            self.epmc_gate.wait(10)
        query = request.url.params.get("query", "")
        by_doi = re.fullmatch(r'DOI:"(.+)"', query)
        by_pmid = re.match(r"EXT_ID:(\d+)", query)
        doc_id = _doc_by_doi(by_doi.group(1)) if by_doi else _doc_by_pmid(by_pmid.group(1)) if by_pmid else None
        if doc_id is None or DOCS[doc_id]["status"] == "unknown":
            return json_response(epmc_body())  # hitCount 0: Europe PMC does not hold it -> unknown
        info = DOCS[doc_id]
        return json_response(epmc_body(epmc_record(info["doi"], info["pmid"])))

    # -- the run
    def run(self, target: Any, script: Sequence[LLMResponse | Exception] = (), *,
            llm: FakeLLMClient | None = None) -> hc.CritiqueResult:
        self.llm = llm or FakeLLMClient(list(script))
        http = critic_http_client(transport=httpx.MockTransport(self.router), min_interval_s=0.0,
                                  sleep=lambda _s: None, rng=lambda: 0.5)
        try:
            self.result = hc.critique(
                self.llm, self.conn_factory, FakeEmbedder(), target, settings=self.settings,
                session=self.session, logger=StepLogger(RUN, [self.sink]), critic_http=http,
            )
        finally:
            http.close()
        return self.result

    # -- inspection
    def tool_results(self) -> dict[str, dict[str, Any]]:
        """Every tool_result block the fake received, by tool_use_id."""
        out: dict[str, dict[str, Any]] = {}
        for request in self.llm.requests:
            for message in request.messages:
                if message.role == "user" and isinstance(message.content, list):
                    for block in message.content:
                        if block.get("type") == "tool_result":
                            out[block["tool_use_id"]] = block
        return out

    def result_of(self, call: ToolCall) -> dict[str, Any]:
        block = self.tool_results()[call.id]
        return json.loads(block["content"])


# ---------------------------------------------------------------------------------------------- script helpers

_ids = itertools.count(1)


def call(name: str, **arguments: Any) -> ToolCall:
    return ToolCall(id=f"toolu_{name}_{next(_ids)}", name=name, input=arguments)


def step(*calls: ToolCall) -> LLMResponse:
    return tool_call_response(*calls)


def done() -> LLMResponse:
    return text_response("done")


def as_statement(s: str | dict[str, Any]) -> dict[str, Any]:
    return {"text": s, "citations": []} if isinstance(s, str) else s


def cited_docs(statements: Sequence[dict[str, Any]]) -> list[int]:
    docs: list[int] = []
    for s in statements:
        for c in s.get("citations", []):
            if c["kind"] == "quote" and c["chunk_id"] in CHUNKS:
                doc = CHUNKS[c["chunk_id"]][0]
                if doc not in docs:
                    docs.append(doc)
    return docs


def cited_tiers(s: dict[str, Any]) -> list[str]:
    return sorted({CHUNKS[c["chunk_id"]][1] for c in s.get("citations", [])
                   if c["kind"] == "quote" and c["chunk_id"] in CHUNKS})


def retraction_call(doc_id: int) -> ToolCall:
    info = DOCS[doc_id]
    return call("check_retraction", doi=info["doi"] or "", pmid=info["pmid"] or "")


def audit_row(s: dict[str, Any]) -> dict[str, Any]:
    return {"text": s["text"], "evidence_tier": s.get("evidence_tier", "literature"), "cited_tiers": cited_tiers(s)}


def audit_call(statements: Sequence[dict[str, Any]]) -> ToolCall:
    return call("tier_and_wording_audit", statements=[audit_row(s) for s in statements])


def search_call(text: str) -> ToolCall:
    return call("find_contradicting_evidence", claim_text=text[:500], k=5)


def checklist(target: Any) -> list[ToolCall]:
    """Every call the mandatory checklist needs for this target, done correctly."""
    statements = [as_statement(s) for s in ([target] if isinstance(target, str) else target)]
    calls = [retraction_call(d) for d in cited_docs(statements) if DOCS[d]["doi"] or DOCS[d]["pmid"]]
    calls.append(audit_call(statements))
    seen: set[str] = set()
    for s in statements:
        if s["text"] not in seen:
            seen.add(s["text"])
            calls.append(search_call(s["text"]))
    return calls


def submit(items: Sequence[dict[str, Any]] = (), message: str = "") -> ToolCall:
    return call("submit_critique", message=message, items=list(items))


def item(index: int, check: str, severity: str, finding: str, fix: str = "",
         evidence: Sequence[dict[str, Any]] = ()) -> dict[str, Any]:
    return {"statement_index": index, "check": check, "severity": severity, "finding": finding,
            "required_fix": fix, "evidence": list(evidence)}


def standard_script(target: Any, *submissions: ToolCall) -> list[LLMResponse]:
    return [step(*checklist(target)), *(step(s) for s in submissions), done()]


def accepted(critic: Critic, submission: ToolCall) -> bool:
    return critic.result_of(submission)["accepted"] is True


def failures(critic: Critic, submission: ToolCall) -> list[str]:
    payload = critic.result_of(submission)
    assert payload["accepted"] is False, payload
    return payload["failures"]


def joined(lines: Sequence[str]) -> str:
    return "\n".join(lines)


# ============================================================================== 2. end to end through critique()


def test_a_clean_claim_passes(monkeypatch):
    critic = Critic(monkeypatch)
    claim = "APOE4 carriers show higher amyloid PET signal"
    final = submit()
    result = critic.run(claim, standard_script(claim, final))
    assert accepted(critic, final)
    assert result.status == "ok", result.message
    assert result.verdict == "pass"
    assert result.mode == "claim"
    assert result.items == []
    assert result.run_id == RUN
    assert result.contradiction_searches[0]["searches"][0]["n_documents_indexed"] == N_DOCUMENTS
    assert result.contradiction_searches[0]["searches"][0]["status"] == "nothing_found"


def test_a_clean_cited_report_passes_with_none_found_recorded(monkeypatch):
    critic = Critic(monkeypatch)
    final = submit()
    result = critic.run([S_CLEAN], standard_script([S_CLEAN], final))
    assert result.status == "ok" and result.verdict == "pass", result.message
    assert result.mode == "report"
    (fact,) = result.checks
    assert fact.citation_failures == [] and fact.numbers_found_in_citations is True
    assert [d.retraction_status for d in fact.documents] == ["none_found"]


def test_a_retracted_citation_labelled_minor_is_raised_to_blocker(monkeypatch):
    critic = Critic(monkeypatch)
    model_item = item(0, "retraction", "minor", "The cited paper is recorded as retracted.")
    final = submit([model_item])
    result = critic.run([S_RETRACTED], standard_script([S_RETRACTED], final))
    assert accepted(critic, final)
    assert result.status == "ok"
    assert result.verdict == "blocked"
    code = [i for i in result.items if i.origin == "code"]
    model = [i for i in result.items if i.origin == "model"]
    assert len(code) == 1 and code[0].check == "retraction" and code[0].severity == "blocker"
    assert "10.1000/retracted.2" in code[0].finding and "Crossref / Retraction Watch" in code[0].finding
    assert len(model) == 1
    assert model[0].severity == "blocker"
    assert model[0].severity_raised_from == "minor"
    assert result.checks[0].documents[0].retraction_status == "retracted"


def test_a_retracted_citation_is_blocked_even_when_the_model_lists_nothing(monkeypatch):
    critic = Critic(monkeypatch)
    final = submit([])
    result = critic.run([S_RETRACTED, S_CLEAN], standard_script([S_RETRACTED, S_CLEAN], final))
    assert accepted(critic, final)
    assert result.verdict == "blocked"
    assert [(i.statement_index, i.check, i.severity, i.origin) for i in result.items] == [
        (0, "retraction", "blocker", "code")]


def test_a_model_item_that_does_not_mention_retraction_is_not_raised_but_the_code_blocker_stays(monkeypatch):
    critic = Critic(monkeypatch)
    final = submit([item(0, "retraction", "info", "Status noted for this statement.")])
    result = critic.run([S_RETRACTED], standard_script([S_RETRACTED], final))
    assert result.verdict == "blocked"
    model = [i for i in result.items if i.origin == "model"]
    assert model[0].severity == "info" and model[0].severity_raised_from is None
    assert any(i.origin == "code" and i.severity == "blocker" for i in result.items)


@pytest.mark.parametrize(
    ("statement", "reason"),
    [
        (S_BAD_QUOTE, "quote for chunk_id 11 failed"),
        (S_UNRETRIEVED, "chunk_id 999 was not retrieved in this run"),
        (S_PREDICTION_CITED, "evidence tier 'computational_prediction', not literature"),
    ],
    ids=["not_verbatim", "never_retrieved", "prediction_cited_as_literature"],
)
def test_a_citation_failing_the_shared_check_is_a_blocker_the_model_cannot_remove(monkeypatch, statement, reason):
    critic = Critic(monkeypatch)
    final = submit([])  # the model tries to say nothing about it
    result = critic.run([statement], standard_script([statement], final))
    assert accepted(critic, final)
    assert result.status == "ok"
    assert result.verdict == "blocked"
    (blocker,) = result.items
    assert (blocker.check, blocker.severity, blocker.origin) == ("citation", "blocker", "code")
    assert reason in blocker.finding
    assert reason in joined(result.checks[0].citation_failures)


def test_a_model_citation_item_at_a_lower_severity_is_raised(monkeypatch):
    critic = Critic(monkeypatch)
    final = submit([item(0, "citation", "info", "The quote does not match its passage.")])
    result = critic.run([S_BAD_QUOTE], standard_script([S_BAD_QUOTE], final))
    model = [i for i in result.items if i.origin == "model"]
    assert model[0].severity == "blocker" and model[0].severity_raised_from == "info"
    assert result.verdict == "blocked"


def test_the_task_tells_the_model_what_code_found(monkeypatch):
    critic = Critic(monkeypatch)
    result = critic.run([S_BAD_QUOTE, S_NUMBERS], [done()])
    task = json.loads(critic.llm.requests[0].messages[0].content)
    rows = task["statements"]
    assert rows[0]["code_checks"]["citation_failures"]
    assert rows[1]["code_checks"]["numbers_found_in_citations"] is False
    assert rows[1]["cited_documents"] == [{"document_id": 101, "doi": "10.1000/clean.1", "pmid": "31000001"}]
    assert rows[1]["cited_tiers"] == ["literature"]
    assert result.status == "error"


# ---- the mandatory checklist, each omission named on its own

TWO = [S_CLEAN, S_RETRACTED]


def _drop_retraction(calls: list[ToolCall], doc: int) -> list[ToolCall]:
    return [c for c in calls if not (c.name == "check_retraction" and c.input["doi"] == DOCS[doc]["doi"])]


def _replace_audit(calls: list[ToolCall], rows: list[dict[str, Any]] | None) -> list[ToolCall]:
    out = [c for c in calls if c.name != "tier_and_wording_audit"]
    if rows is not None:
        out.append(call("tier_and_wording_audit", statements=rows))
    return out


def _drop_search(calls: list[ToolCall], text: str) -> list[ToolCall]:
    return [c for c in calls if not (c.name == "find_contradicting_evidence" and c.input["claim_text"] == text)]


def _search_instead(calls: list[ToolCall], text: str, replacement: str) -> list[ToolCall]:
    return [*_drop_search(calls, text), search_call(replacement)]


CHECKLIST_DEFECTS: list[tuple[str, Callable[[list[ToolCall]], list[ToolCall]], str]] = [
    ("no_retraction_check", lambda c: _drop_retraction(c, 102),
     "check_retraction was not run for document 102 (doi 10.1000/retracted.2, pmid 31000002), cited by "
     "statement(s) [1]"),
    ("no_audit", lambda c: _replace_audit(c, None), "tier_and_wording_audit has not covered statement(s) [0, 1]"),
    ("audit_paraphrased", lambda c: _replace_audit(c, [
        audit_row(S_CLEAN),
        {**audit_row(S_RETRACTED), "text": "APOE4 carriers declined faster than non-carriers."}]),
     "tier_and_wording_audit has not covered statement(s) [1]"),
    ("audit_wrong_tier", lambda c: _replace_audit(c, [
        {**audit_row(S_CLEAN), "evidence_tier": "database"}, audit_row(S_RETRACTED)]),
     "tier_and_wording_audit has not covered statement(s) [0]"),
    ("audit_cited_tiers_missing", lambda c: _replace_audit(c, [
        {**audit_row(S_CLEAN), "cited_tiers": []}, audit_row(S_RETRACTED)]),
     "tier_and_wording_audit has not covered statement(s) [0]"),
    ("audit_only_one_statement", lambda c: _replace_audit(c, [audit_row(S_RETRACTED)]),
     "tier_and_wording_audit has not covered statement(s) [0]"),
    ("no_search_for_statement_1", lambda c: _drop_search(c, S_RETRACTED["text"]),
     "find_contradicting_evidence has not been run for statement(s) [1]"),
    ("search_paraphrased", lambda c: _search_instead(c, S_CLEAN["text"], "APOE4 raises amyloid"),
     "find_contradicting_evidence has not been run for statement(s) [0]"),
]


@pytest.mark.parametrize(("name", "defect", "expected"), CHECKLIST_DEFECTS, ids=[d[0] for d in CHECKLIST_DEFECTS])
def test_the_checklist_names_each_omission(monkeypatch, name, defect, expected):
    critic = Critic(monkeypatch)
    final = submit([])
    result = critic.run(TWO, [step(*defect(checklist(TWO))), step(final), done()])
    found = failures(critic, final)
    assert len(found) == 1 and found[0].startswith(expected), found  # exactly this omission, nothing else
    assert result.status == "error"
    assert result.verdict in ("blocked", None)


def test_a_submission_before_any_check_lists_every_omission(monkeypatch):
    critic = Critic(monkeypatch)
    first = submit([])
    critic.run(TWO, [step(first), done()])
    text = joined(failures(critic, first))
    assert "check_retraction was not run for document 101" in text
    assert "check_retraction was not run for document 102" in text
    assert "tier_and_wording_audit has not covered statement(s) [0, 1]" in text
    assert "find_contradicting_evidence has not been run for statement(s) [0, 1]" in text


def test_a_pmid_only_document_must_be_checked_too(monkeypatch):
    critic = Critic(monkeypatch)
    calls = [c for c in checklist([S_PMID_ONLY]) if c.name != "check_retraction"]
    final = submit([])
    critic.run([S_PMID_ONLY], [step(*calls), step(final), done()])
    assert "check_retraction was not run for document 107 (pmid 31000007)" in joined(failures(critic, final))


def test_a_refused_submission_then_a_complete_one_is_accepted(monkeypatch):
    critic = Critic(monkeypatch)
    early, final = submit([]), submit([])
    result = critic.run(TWO, [step(early), *(step(c) for c in checklist(TWO)), step(final), done()])
    assert critic.result_of(early)["accepted"] is False
    assert accepted(critic, final)
    assert result.status == "ok" and result.verdict == "blocked"  # S_RETRACTED


def test_duplicate_statements_need_one_contradiction_search(monkeypatch):
    critic = Critic(monkeypatch)
    target = [S_CLEAN, S_CLEAN]
    calls = checklist(target)
    assert [c.name for c in calls].count("find_contradicting_evidence") == 1
    final = submit([])
    result = critic.run(target, [step(*calls), step(final), done()])
    assert accepted(critic, final) and result.verdict == "pass"


def test_audit_text_matches_after_whitespace_and_trailing_punctuation(monkeypatch):
    critic = Critic(monkeypatch)
    calls = _replace_audit(checklist([S_CLEAN]), [
        {**audit_row(S_CLEAN), "text": "APOE4 carriers  had higher amyloid PET signal\nthan non-carriers"}])
    final = submit([])
    critic.run([S_CLEAN], [step(*calls), step(final), done()])
    assert accepted(critic, final)


def test_a_long_statement_is_covered_by_its_first_500_characters_but_not_by_300(monkeypatch):
    long_claim = ("APOE4 carriers had higher amyloid PET signal than non-carriers in a longitudinal cohort study "
                  * 9)[:700].strip()
    assert len(long_claim) > 500
    critic = Critic(monkeypatch)
    short_search = [c for c in checklist(long_claim) if c.name != "find_contradicting_evidence"]
    short_search.append(call("find_contradicting_evidence", claim_text=long_claim[:300], k=5))
    refused, final = submit([]), submit([])
    result = critic.run(long_claim, [step(*short_search), step(refused), step(search_call(long_claim)),
                                     step(final), done()])
    assert "find_contradicting_evidence has not been run for statement(s) [0]" in joined(failures(critic, refused))
    assert accepted(critic, final) and result.status == "ok"


# ---- unclear retraction statuses must be stated

UNCLEAR = [
    (S_EOC, 103, "expression_of_concern", "The cited paper DOI 10.1000/eoc.3 has an expression of concern recorded."),
    (S_CORRECTED, 104, "corrected", "The cited paper DOI 10.1000/corr.4 has a correction recorded."),
    (S_UNKNOWN, 105, "unknown", "The retraction status of DOI 10.1000/unknown.5 is unknown."),
    (S_PMID_ONLY, 107, "unknown", "The retraction status of PMID 31000007 is unknown."),
    (S_NO_ID, 106, "unknown", "The retraction status of document 106 is unknown: no DOI or PMID is on record."),
]


@pytest.mark.parametrize(("statement", "doc", "status", "finding"), UNCLEAR,
                         ids=["expression_of_concern", "corrected", "unknown", "pmid_only_unknown", "no_identifier"])
def test_an_unclear_retraction_status_must_be_stated_naming_the_document(monkeypatch, statement, doc, status, finding):
    critic = Critic(monkeypatch)
    silent, stated = submit([]), submit([item(0, "retraction", "minor", finding)])
    result = critic.run([statement], standard_script([statement], silent, stated))
    text = joined(failures(critic, silent))
    assert f"document {doc}" in text and f"retraction status {status!r}" in text, text
    if doc == 106:
        assert "no DOI or PMID on record" in text
    assert accepted(critic, stated)
    assert result.status == "ok"
    assert result.verdict == "pass_with_issues"
    assert result.checks[0].documents[0].retraction_status == (None if doc == 106 else status)


EOC_REFUSED_TWINS = [
    ("status_without_the_document", [item(0, "retraction", "minor", "An expression of concern is recorded.")]),
    ("document_without_the_status", [item(0, "retraction", "minor", "Check DOI 10.1000/eoc.3 before relying on it.")]),
    ("wrong_check", [item(0, "other", "minor", "DOI 10.1000/eoc.3 has an expression of concern recorded.")]),
    ("statement_that_does_not_cite_it", [item(1, "retraction", "minor",
                                              "DOI 10.1000/eoc.3 has an expression of concern recorded.")]),
]


@pytest.mark.parametrize(("name", "items"), EOC_REFUSED_TWINS, ids=[t[0] for t in EOC_REFUSED_TWINS])
def test_the_status_statement_must_name_status_and_document_on_a_citing_statement(monkeypatch, name, items):
    critic = Critic(monkeypatch)
    target = [S_EOC, S_CLEAN]
    attempt = submit(items)
    critic.run(target, standard_script(target, attempt))
    assert "document 103 (DOI 10.1000/eoc.3) has retraction status 'expression_of_concern'" in joined(
        failures(critic, attempt))


# ---- numbers not in the citations: a numbers item, pass_with_issues

def test_numbers_missing_from_citations_need_a_numbers_item_and_give_pass_with_issues(monkeypatch):
    critic = Critic(monkeypatch)
    silent = submit([])
    flagged = submit([item(0, "numbers", "major", "The figure 2.5-fold is not in the cited quote.",
                           "Cite the passage that reports 2.5-fold or remove it.")])
    result = critic.run([S_NUMBERS], standard_script([S_NUMBERS], silent, flagged))
    text = joined(failures(critic, silent))
    assert "statement 0:" in text and "2.5" in text and 'check "numbers"' in text
    assert accepted(critic, flagged)
    assert result.status == "ok"
    assert result.verdict == "pass_with_issues"  # not blocked: a number problem is not a citation failure
    assert all(i.origin == "model" for i in result.items)
    assert result.checks[0].numbers_found_in_citations is False
    assert result.checks[0].citation_failures == []


def test_a_numbers_item_on_another_statement_does_not_count(monkeypatch):
    critic = Critic(monkeypatch)
    target = [S_CLEAN, S_NUMBERS]
    wrong = submit([item(0, "numbers", "minor", "The figure 2.5-fold is not in the cited quote.")])
    critic.run(target, standard_script(target, wrong))
    assert "statement 1:" in joined(failures(critic, wrong))


# ---- item evidence passes the shared citation check

def test_counter_evidence_from_a_returned_candidate_is_accepted(monkeypatch):
    critic = Critic(monkeypatch, candidates=[COUNTER])
    counter = item(0, "contradicting_evidence", "major",
                   "A retrieved passage reports a possible inconsistency with this statement.",
                   evidence=[quote(77, COUNTER_QUOTE)])
    final = submit([counter])
    result = critic.run([S_CLEAN], standard_script([S_CLEAN], final))
    assert accepted(critic, final), critic.result_of(final)
    assert result.verdict == "pass_with_issues"
    assert result.items[0].evidence[0].chunk_id == 77


@pytest.mark.parametrize(
    ("evidence", "reason"),
    [
        ([quote(999, "APOE4 carriers did not show higher amyloid")], "chunk_id 999 was not retrieved in this run"),
        ([quote(77, "APOE4 carriers never showed higher amyloid PET signal")], "quote for chunk_id 77 failed"),
        ([quote(78, "APOE4 carriers would not show higher amyloid PET signal")],
         "evidence tier 'computational_prediction', not literature"),
    ],
    ids=["unretrieved_chunk", "not_verbatim", "prediction_as_counter_evidence"],
)
def test_item_evidence_failing_the_shared_check_is_refused(monkeypatch, evidence, reason):
    critic = Critic(monkeypatch, candidates=[COUNTER, COUNTER_PREDICTION])
    bad = submit([item(0, "contradicting_evidence", "major", "A retrieved passage may disagree.", evidence=evidence)])
    critic.run([S_CLEAN], standard_script([S_CLEAN], bad))
    text = joined(failures(critic, bad))
    assert "items[0].evidence.citations[0]" in text and reason in text, text


def test_an_item_on_a_statement_that_does_not_exist_is_refused(monkeypatch):
    critic = Critic(monkeypatch)
    bad = submit([item(3, "other", "minor", "A wording point.")])
    critic.run([S_CLEAN], standard_script([S_CLEAN], bad))
    assert "items[0]: statement_index 3 does not exist (the target has 1)" in joined(failures(critic, bad))


# ---- the critic adds no new numbers

NEW_NUMBER = "4.71"


@pytest.mark.parametrize("where", ["finding", "required_fix", "message"])
def test_a_number_from_nowhere_is_refused_in_finding_fix_and_message(monkeypatch, where):
    critic = Critic(monkeypatch)
    text = f"The effect differs by {NEW_NUMBER} units from the source."
    finding = text if where == "finding" else "A wording point."
    fix = text if where == "required_fix" else ""
    message = text if where == "message" else ""
    bad = submit([item(0, "other", "minor", finding, fix)], message=message)
    critic.run([S_CLEAN], standard_script([S_CLEAN], bad))
    prefix = "message" if where == "message" else f"items[0].{where}"
    found = joined(failures(critic, bad))
    assert f"{prefix}: ['{NEW_NUMBER}'] does not appear" in found, found


def test_numbers_from_the_target_and_from_a_critic_result_are_accepted(monkeypatch):
    critic = Critic(monkeypatch)
    final = submit([
        item(0, "numbers", "minor", "The statement's 2.5-fold is not in its quote."),  # from the target
        item(0, "contradicting_evidence", "info", f"The search covered {N_DOCUMENTS} indexed documents."),  # result
    ])
    critic.run([S_NUMBERS], standard_script([S_NUMBERS], final))
    assert accepted(critic, final), critic.result_of(final)


def test_a_number_from_the_items_own_verified_quote_is_accepted_and_refused_without_it(monkeypatch):
    critic = Critic(monkeypatch)
    finding = "The cited cohort had a subgroup of 64 participants scanned twice."
    without = submit([item(0, "other", "info", finding)])
    with_quote = submit([item(0, "other", "info", finding,
                              evidence=[quote(11, "A subgroup of 64 participants was scanned twice")])])
    critic.run([S_CLEAN], standard_script([S_CLEAN], without, with_quote))
    assert "['64'] does not appear" in joined(failures(critic, without))
    assert accepted(critic, with_quote), critic.result_of(with_quote)


# ---- accusing words refused, with accepted twins

ACCUSING_TARGET = 'A commentary called the earlier APOE4 amyloid data "fabricated".'

REFUSED_ACCUSATIONS = [
    "The claim suggests misconduct by the authors.",
    "This looks like fraud.",
    "The data appear fabricated.",
    "The figures were falsified.",
    "The text shows plagiarism.",
    "There are signs of data manipulation.",
    'The claim implies "fraud" by the authors.',  # quoted, but not in the target
    'The claim repeats "fabricated" and the figures look falsified.',  # exempt span beside a banned word
    "The figures may be fabrications.",
    "The authors manipulated the images.",
]


@pytest.mark.parametrize("where", ["finding", "required_fix", "message"])
@pytest.mark.parametrize("text", REFUSED_ACCUSATIONS)
def test_accusing_words_are_refused(monkeypatch, text, where):
    critic = Critic(monkeypatch)
    bad = submit([item(0, "tier_and_wording", "minor", text if where == "finding" else "A wording point.",
                       text if where == "required_fix" else "")], message=text if where == "message" else "")
    critic.run(ACCUSING_TARGET, standard_script(ACCUSING_TARGET, bad))
    assert "is not allowed" in joined(failures(critic, bad))


@pytest.mark.parametrize("text", [
    "There are signs of manipulation of data.",  # the exact phrase SYSTEM_PROMPT forbids
    "The images were manipulated.",  # passive voice of "manipulated the images", which IS refused
])
def test_accusing_phrasings_the_prompt_itself_names_are_refused(monkeypatch, text):
    """SYSTEM_PROMPT tells the model never to write 'manipulation of data'; the guard must refuse it too.
    Both cases currently FAIL (MISCONDUCT_RE needs 'data manipulation' / 'manipulated (the) data|images'):
    a real gap, reported, deliberately left failing."""
    critic = Critic(monkeypatch)
    bad = submit([item(0, "tier_and_wording", "minor", text)])
    critic.run(ACCUSING_TARGET, standard_script(ACCUSING_TARGET, bad))
    assert critic.result_of(bad)["accepted"] is False, f"accepted an accusation: {text!r}"


@pytest.mark.parametrize("text", [
    "There is a possible inconsistency between the claim and its sources.",
    'The claim repeats the commentary word "fabricated" without a citation.',
])
def test_neutral_wording_and_a_quoted_span_from_the_target_are_accepted(monkeypatch, text):
    critic = Critic(monkeypatch)
    final = submit([item(0, "tier_and_wording", "minor", text)], message=text)
    result = critic.run(ACCUSING_TARGET, standard_script(ACCUSING_TARGET, final))
    assert accepted(critic, final), critic.result_of(final)
    assert result.status == "ok"


# ---- absence phrases

REFUSED_ABSENCE = [
    "None exists in the indexed papers.",
    "There is no evidence against this claim.",
    "No contradicting evidence exists.",
    "We found no contradicting evidence for this claim.",
    "Nothing in the literature contradicts it.",
    # Currently ACCEPTED (a real gap, left failing): _NO_COUNTER_RE needs a space after "counter-<word>",
    # and ABSENCE_RE wants "was ever", so the hyphenated form of a refused sentence slips through.
    "No counter-evidence was found.",
]


@pytest.mark.parametrize("text", REFUSED_ABSENCE)
def test_absence_phrases_are_refused(monkeypatch, text):
    critic = Critic(monkeypatch)
    bad = submit([item(0, "contradicting_evidence", "info", text)])
    critic.run([S_CLEAN], standard_script([S_CLEAN], bad))
    assert critic.result_of(bad)["accepted"] is False, f"accepted an absence claim: {text!r}"


def test_the_exact_nothing_found_sentence_with_the_reported_n_is_accepted(monkeypatch):
    critic = Critic(monkeypatch)
    sentence = NOTHING_FOUND.format(n=N_DOCUMENTS)
    final = submit([item(0, "contradicting_evidence", "info", sentence[0].upper() + sentence[1:] + ".")],
                   message=sentence + ".")
    result = critic.run([S_CLEAN], standard_script([S_CLEAN], final))
    assert accepted(critic, final), critic.result_of(final)
    assert result.verdict == "pass"


def test_the_nothing_found_sentence_with_a_wrong_n_is_refused(monkeypatch):
    critic = Critic(monkeypatch)
    bad = submit([item(0, "contradicting_evidence", "info", NOTHING_FOUND.format(n=N_DOCUMENTS + 1) + ".")])
    critic.run([S_CLEAN], standard_script([S_CLEAN], bad))
    found = joined(failures(critic, bad))
    assert f"N = {N_DOCUMENTS + 1} is not the corpus size a contradiction search of this run reported" in found


# ============================================================================== 3. statuses and verdicts


def test_a_refusal_is_refused_and_never_a_pass(monkeypatch):
    critic = Critic(monkeypatch)
    result = critic.run("APOE4 raises amyloid", [text_response("I will not.", stop_reason="refusal")])
    assert result.status == "refused"
    assert result.verdict is None and result.items == []


def test_a_refusal_after_checks_keeps_only_the_code_blockers(monkeypatch):
    critic = Critic(monkeypatch)
    target = [S_RETRACTED, S_BAD_QUOTE]
    result = critic.run(target, [step(retraction_call(102)), text_response("No.", stop_reason="refusal")])
    assert result.status == "refused"
    assert result.verdict == "blocked"
    assert {(i.statement_index, i.check) for i in result.items} == {(0, "retraction"), (1, "citation")}
    assert all(i.origin == "code" and i.severity == "blocker" for i in result.items)


def test_the_step_limit_is_max_steps(monkeypatch):
    critic = Critic(monkeypatch)
    claim = "APOE4 raises amyloid"
    result = critic.run(claim, [step(audit_call([as_statement(claim)])) for _ in range(hc.MAX_STEPS)])
    assert result.status == "max_steps"
    assert str(hc.MAX_STEPS) in result.message
    assert len(critic.llm.requests) == hc.MAX_STEPS
    assert result.verdict is None and result.items == []


def test_ending_without_an_accepted_critique_keeps_code_items_only(monkeypatch):
    critic = Critic(monkeypatch)
    rejected = submit([item(0, "other", "minor", "A wording point.")])  # refused: checklist not done
    result = critic.run([S_BAD_QUOTE], [step(rejected), done()])
    assert critic.result_of(rejected)["accepted"] is False
    assert result.status == "error" and "no accepted critique" in result.message
    assert result.items and all(i.origin == "code" for i in result.items)
    assert result.verdict == "blocked"


def test_ending_without_a_critique_and_without_blockers_has_no_verdict(monkeypatch):
    critic = Critic(monkeypatch)
    result = critic.run([S_CLEAN], [done()])
    assert result.status == "error"
    assert result.verdict is None  # never "pass" without an accepted critique
    assert result.items == []


@pytest.mark.parametrize(
    "target",
    [[], [S_CLEAN] * (hc.MAX_STATEMENTS + 1), b"APOE4 raises amyloid", {"text": "APOE4"}, 42,
     [{"text": "...", "citations": []}], [{"text": "APOE4", "evidence_tier": "rumour"}],
     [{"text": "APOE4", "extra": True}]],
    ids=["zero_statements", "twenty_six_statements", "bytes", "dict", "int", "no_text", "bad_tier", "extra_field"],
)
def test_an_unreadable_target_is_an_error_before_any_model_call(monkeypatch, target):
    critic = Critic(monkeypatch)
    result = critic.run(target, [])
    assert result.status == "error"
    assert result.message.startswith("the target could not be read")
    assert critic.llm.requests == []
    assert critic.db.connections == []


def test_twenty_five_statements_are_allowed(monkeypatch):
    critic = Critic(monkeypatch)
    result = critic.run([S_CLEAN] * hc.MAX_STATEMENTS, [done()])
    assert result.mode == "report" and len(result.statements) == hc.MAX_STATEMENTS


def test_an_uncited_literature_statement_in_a_report_is_a_blocker(monkeypatch):
    critic = Critic(monkeypatch)
    target = [{"text": "APOE4 raises amyloid.", "citations": []},
              {"text": "APOE4 is listed in a curated database.", "evidence_tier": "database", "citations": []}]
    final = submit([])
    result = critic.run(target, standard_script(target, final))
    assert accepted(critic, final)
    assert result.verdict == "blocked"
    (blocker,) = result.items
    assert (blocker.statement_index, blocker.check, blocker.origin) == (0, "citation", "code")
    assert "a literature statement with no citations" in blocker.finding


def test_an_uncited_claim_is_not_a_blocker(monkeypatch):
    critic = Critic(monkeypatch)
    claim = "APOE4 raises amyloid."
    final = submit([])
    result = critic.run(claim, standard_script(claim, final))
    assert result.verdict == "pass" and result.checks[0].citation_failures == []


def test_a_prefetch_database_failure_is_an_error_without_leaking_the_dsn(monkeypatch):
    def broken() -> Any:
        raise RuntimeError("could not connect to postgresql://postgres:hunter2@127.0.0.1/bioagents")

    critic = Critic(monkeypatch, conn_factory=broken)
    result = critic.run([S_CLEAN], [done()])
    assert result.status == "error"
    assert "RuntimeError" in result.message
    assert "hunter2" not in result.message and "postgresql" not in result.message
    assert critic.llm.requests == []
    assert result.verdict is None


def test_a_query_failure_during_prefetch_is_an_error(monkeypatch):
    class Exploding(FakeConn):
        def cursor(self) -> Any:
            raise OSError("server closed the connection")

    db = FakeDB()
    critic = Critic(monkeypatch, conn_factory=lambda: Exploding(db))
    result = critic.run([S_CLEAN], [done()])
    assert result.status == "error" and "OSError" in result.message
    assert critic.llm.requests == []


# ============================================================================== 4. report contents


def test_the_record_keeps_full_precision_while_the_model_sees_four_significant_figures(monkeypatch):
    critic = Critic(monkeypatch)
    p_call = call("recompute_p", test="t", statistic=2.2, statistic_decimals=2, df1=28.0, df2=0.0,
                  two_sided=True, reported_p="0.036")
    critic.run("APOE4 raises amyloid", [step(p_call), done()])
    shown = critic.result_of(p_call)
    assert critic.record is not None
    (full,) = critic.record.stats(RUN)
    full_values = {k: v for k, v in full.model_dump().items() if isinstance(v, float)}
    assert full_values, "recompute_p returned no float to compare"
    differs = False
    for key, value in full_values.items():
        if key in shown and isinstance(shown[key], float):
            assert shown[key] == float(f"{value:.4g}"), key
            differs |= shown[key] != value
    assert differs, "no float had more than 4 significant figures, so the test proves nothing"

    def walk(node: Any) -> None:
        if isinstance(node, dict):
            for key, value in node.items():
                if key != "provenance":
                    walk(value)
        elif isinstance(node, list):
            for value in node:
                walk(value)
        elif isinstance(node, float):
            assert float(f"{node:.4g}") == node, node

    walk(shown)


def test_nothing_is_written_to_the_dossier(monkeypatch):
    assert hc.WRITES_DOSSIER_FINDINGS is False
    assert "findings" not in hc.CritiqueResult.model_fields
    critic = Critic(monkeypatch)
    final = submit([])
    result = critic.run([S_CLEAN], standard_script([S_CLEAN], final))
    assert result.writes_dossier_findings is False
    assert not hasattr(result, "findings")
    assert result.evidence_tier == "computational_prediction"
    assert "findings" not in result.model_dump()


def test_the_loop_uses_the_critic_model(monkeypatch):
    """Contract 19.12: agent 18 runs on Settings.critic_model, not reasoning_model or agent_model."""
    settings = Settings(ncbi_email=MAILTO, critic_model="critic-reasoner-test", reasoning_model="not-the-critic",
                        agent_model="bulk-loop-test")
    critic = Critic(monkeypatch, settings=settings)
    claim = "APOE4 raises amyloid"
    critic.run(claim, standard_script(claim, submit([])))
    assert critic.llm.requests
    assert {r.model for r in critic.llm.requests} == {"critic-reasoner-test"}
    assert all(r.timeout_s == settings.llm_timeout_s for r in critic.llm.requests)


def test_every_step_is_logged_with_tool_inputs_duration_and_output(monkeypatch):
    critic = Critic(monkeypatch)
    calls = checklist([S_CLEAN])
    final = submit([])
    critic.run([S_CLEAN], [step(*calls), step(final), done()])
    records = critic.sink.records
    assert all(r.run_id == RUN for r in records)
    guard = [r for r in records if r.kind == "guard" and r.name == "critic_prefetch_and_citation_check"]
    assert len(guard) == 1 and guard[0].output == {"documents": 1, "citation_failures": 0}
    loop_tools = [r for r in records if r.kind == "tool" and r.inputs in [c.input for c in [*calls, final]]]
    for c in [*calls, final]:
        matching = [r for r in loop_tools if r.name == c.name and r.inputs == c.input]
        assert matching, f"no step logged for {c.name}"
        assert matching[-1].duration_ms >= 0 and matching[-1].output is not None
    assert [r for r in records if r.kind == "llm"]


def test_the_contradiction_search_runs_opposing_and_null_queries(monkeypatch):
    critic = Critic(monkeypatch)
    claim = "APOE4 increases amyloid"
    critic.run(claim, standard_script(claim, submit([])))
    assert any("decreases" in q for q in critic.searches)
    assert any(q.startswith("no significant association") for q in critic.searches)


# ============================================================================== 5. Claude 5.x request rules


def test_requests_follow_the_claude_5_rules(monkeypatch):
    critic = Critic(monkeypatch)
    claim = "APOE4 raises amyloid"
    calls = checklist(claim)
    thinking = {"type": "thinking", "thinking": "Run the checklist first.", "signature": "sig-abc"}
    first = LLMResponse(
        text="", tool_calls=calls, stop_reason="tool_use", model="fake",
        assistant_content=[thinking, *({"type": "tool_use", "id": c.id, "name": c.name, "input": c.input}
                                       for c in calls)],
    )
    final = submit([])
    result = critic.run(claim, [first, step(final), done()])
    assert result.status == "ok"
    requests: list[LLMRequest] = critic.llm.requests
    assert len(requests) == 3
    for request in requests:
        dumped = request.model_dump()
        for forbidden in ("temperature", "top_p", "top_k", "tool_choice", "budget_tokens", "thinking"):
            assert forbidden not in dumped, forbidden
        assert request.messages[-1].role == "user", "no assistant prefill"
        assert request.system == hc.SYSTEM_PROMPT
        specs = {s.name: s for s in request.tools}
        assert specs["submit_critique"].strict is True
    # The assistant turn, thinking block included, is appended unchanged in every later request.
    for request in requests[1:]:
        assert request.messages[1].role == "assistant"
        assert request.messages[1].content == first.assistant_content
    assert requests[2].messages[3].content == step(final).assistant_content


def test_the_registry_holds_the_critic_tools_retrieval_and_submit(monkeypatch):
    critic = Critic(monkeypatch)
    critic.run("APOE4 raises amyloid", [done()])
    names = [s.name for s in critic.llm.requests[0].tools]
    assert names == ["submit_critique", "check_retraction", "recompute_p", "grim_check", "adjust_pvalues",
                     "tier_and_wording_audit", "check_independence", "find_contradicting_evidence",
                     "vector_search", "get_chunk"]


def test_malformed_submit_arguments_are_rejected_before_the_checklist_runs(monkeypatch):
    critic = Critic(monkeypatch)
    bad_calls = [
        call("submit_critique", items=[]),  # message missing
        call("submit_critique", message="", items=[{**item(0, "other", "minor", "x"), "severity": "critical"}]),
        call("submit_critique", message="", items=[{**item(0, "other", "minor", "x"), "statement_index": "0"}]),
        call("submit_critique", message="", items=[{**item(0, "other", "minor", "x"), "statement_index": -1}]),
        call("submit_critique", message="", items=[{**item(0, "other", "minor", "x"), "check": "vibes"}]),
        call("submit_critique", message="", items=[item(0, "other", "minor", "")]),  # empty finding
        call("submit_critique", message="", items=[], verdict="pass"),  # the verdict is code's, not the model's
    ]
    result = critic.run("APOE4 raises amyloid", [step(*bad_calls), done()])
    blocks = critic.tool_results()
    for c in bad_calls:
        assert blocks[c.id]["is_error"] is True, c.input
        assert "Invalid arguments for submit_critique" in blocks[c.id]["content"]
    assert result.status == "error" and result.verdict is None


def test_the_code_written_findings_and_the_nothing_found_sentence_pass_the_wording_guard():
    """18.39: an agent's guard must not refuse what the agent itself is told or built to write."""
    assert hc.banned_critic_wording(NOTHING_FOUND.format(n=N_DOCUMENTS)) == []
    assert hc.nothing_found_failures(NOTHING_FOUND.format(n=N_DOCUMENTS), {N_DOCUMENTS}) == []
    assert hc.banned_critic_wording("possible inconsistency") == []
    facts = [hc.StatementFacts(index=0, citation_failures=["statements[0].citations[0]: chunk_id 9 was not "
                                                            "retrieved in this run"],
                               documents=[hc.CitedDocument(document_id=1, doi="10.1/x", retraction_status="retracted",
                                                           cite_as=["Crossref / Retraction Watch"])])]
    for blocker in hc.code_blockers(facts):
        assert hc.banned_critic_wording(blocker.finding) == [], blocker.finding
        assert hc.banned_critic_wording(blocker.required_fix) == [], blocker.required_fix
    # The prompt names the banned words only inside its prohibition line; every other line passes.
    for line in hc.SYSTEM_PROMPT.splitlines():
        if hc.banned_critic_wording(line):
            assert line.startswith("Wording:"), line


# ============================================================================== 6. pinned finding


def test_pinned_finding_a_late_retraction_result_still_satisfies_the_checklist(monkeypatch):
    """PINNED FINDING, not a fix: check_retraction times out in the registry (the model is told so), but the
    abandoned worker thread later writes its result into CriticRecord, and the checklist reads CriticRecord,
    so a submission made after that is accepted as if the check had completed. Agent 8 has a deadline guard
    against exactly this; agent 18 has none. If a guard is added, this test should be inverted."""
    monkeypatch.setattr(ct, "_RETRACTION_TIMEOUT_S", 0.2)
    gate = threading.Event()
    critic = Critic(monkeypatch, epmc_gate=gate)

    class GatedLLM(FakeLLMClient):
        def complete(self, request: LLMRequest) -> LLMResponse:
            if len(self.requests) == 1:  # the check_retraction result (a timeout) has just been sent
                gate.set()
                deadline = time.monotonic() + 10
                while time.monotonic() < deadline:
                    if critic.record is not None and critic.record.retraction(RUN, doi=DOCS[101]["doi"]):
                        break
                    time.sleep(0.01)
            return super().complete(request)

    retraction = retraction_call(101)
    rest = [c for c in checklist([S_CLEAN]) if c.name != "check_retraction"]
    final = submit([])
    llm = GatedLLM([step(retraction), step(*rest), step(final), done()])
    result = critic.run([S_CLEAN], llm=llm)
    block = critic.tool_results()[retraction.id]
    assert block["is_error"] is True and "timed out" in block["content"]  # what the model was told
    assert accepted(critic, final)  # ...and yet the checklist counts the late result
    assert result.status == "ok" and result.verdict == "pass"
    assert result.checks[0].documents[0].retraction_status == "none_found"
