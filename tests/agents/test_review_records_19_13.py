"""Contract 19.13, adversarially and in both directions: agent 18 sees database records, and reports render
agent 18's review items.

What is pinned (every refusal has an accepted twin):

* `RecordCitation` validation: kind, ledger_id >= 1, `tool:<name>[:detail]` source_ref, non-blank claim_text of
  at most 4000 characters, tier `database` only, no extra fields; at most 5 records on a statement.
* agent 19's `_record_for` / `review_statements`: only a database-tier `metadata` entry with a `tool:` ref
  becomes a record, carrying claim_text verbatim; literature and computational entries never do; at most 5.
* agent 18's `record_failures` against a fake ledger: the matching row passes; any one-field difference fails
  and becomes a code blocker; no records means no ledger query.
* `precheck_target`: a database statement is cited by its record and its numbers are checked against it; a
  literature statement is never cited by a record and never takes its numbers from one.
* the retraction and failing-citation blockers are unchanged when records ride along (full `critique()` runs on
  the agent 18 test harness).
* `critique_review_items`, `order_review_items`, `OrchestratorReport.review_items` (filled only on a finished
  review) and the "Review by agent 18" markdown section (position, verdict line, clipping, escaping).
* end to end through agent 19's test world: a registry-backed sentence reaches agent 18 with its record, and
  the critic's items reach the report and its markdown.

No network, no database, no real model.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from pydantic import ValidationError

import tests.agents.test_hypothesis_critic as th
import tests.agents.test_orchestrator as to
from bioagents.agents import hypothesis_critic as hc
from bioagents.agents import orchestrator as orch
from bioagents.agents.claims import RecordCitation
from bioagents.agents.orchestrator import KeptSentence, order_review_items, render_markdown, review_statements
from bioagents.config import Settings
from bioagents.orchestrator import adapters
from bioagents.orchestrator.adapters import critique_review_items
from bioagents.orchestrator.models import AgentResult, LedgerEntry, ReportStatement, SpecialistTask
from bioagents.retrieval.session import RetrievalSession
from bioagents.steplog import MemorySink, StepLogger
from tests.critic.helpers import chunk

RUN_ID = "11111111-2222-4333-8444-555555555555"  # the same run id as the agent 19 test world
OTHER_RUN = "22222222-3333-4444-8555-666666666666"
NOW = to.NOW

REC_ID = 7
REC_REF = "tool:ct_stop_reasons:NCT01234567"
REC_TEXT = "ClinicalTrials.gov lists 3 terminated TREM2 trials."


def record(**kw: Any) -> RecordCitation:
    base: dict[str, Any] = {"ledger_id": REC_ID, "source_ref": REC_REF, "claim_text": REC_TEXT}
    base.update(kw)
    return RecordCitation(**base)


def ledger_row(**kw: Any) -> dict[str, Any]:
    row: dict[str, Any] = {"id": REC_ID, "run_id": RUN_ID, "kind": "metadata", "source_ref": REC_REF,
                           "claim_text": REC_TEXT, "evidence_tier": "database", "verified": True}
    row.update(kw)
    return row


# ============================================================================ a fake ledger connection


class LedgerCursor:
    def __init__(self, ledger: FakeLedger) -> None:
        self.ledger = ledger
        self._rows: list[dict[str, Any]] = []

    def __enter__(self) -> LedgerCursor:
        return self

    def __exit__(self, *exc: object) -> None:
        return None

    def execute(self, sql: str, params: Any = None) -> None:
        flat = " ".join(sql.split())
        self.ledger.executed.append((flat, params))
        if "FROM ledger_entries" not in flat:
            raise AssertionError(f"unexpected SQL: {flat[:200]}")
        ids = list(params["ids"])
        self._rows = [dict(r) for r in self.ledger.rows if r["id"] in ids]

    def fetchall(self) -> list[dict[str, Any]]:
        return list(self._rows)

    def fetchone(self) -> dict[str, Any] | None:
        return self._rows[0] if self._rows else None


class LedgerConn:
    def __init__(self, ledger: FakeLedger) -> None:
        self.ledger = ledger

    def cursor(self) -> LedgerCursor:
        return LedgerCursor(self.ledger)

    def rollback(self) -> None:
        return None

    def close(self) -> None:
        self.ledger.closed += 1


class FakeLedger:
    """Answers only agent 18's ledger read; any other SQL fails the test."""

    def __init__(self, rows: list[dict[str, Any]] | None = None) -> None:
        self.rows = list(rows if rows is not None else [ledger_row()])
        self.executed: list[tuple[str, Any]] = []
        self.connections = 0
        self.closed = 0

    def factory(self) -> LedgerConn:
        self.connections += 1
        return LedgerConn(self)

    @property
    def ledger_queries(self) -> list[tuple[str, Any]]:
        return [q for q in self.executed if "FROM ledger_entries" in q[0]]


def target(text: str = REC_TEXT, tier: str = "database", citations: list[dict[str, Any]] | None = None,
           records: list[RecordCitation] | None = None) -> hc.TargetStatement:
    return hc.TargetStatement(text=text, evidence_tier=tier, citations=citations or [],
                              records=[record()] if records is None else records)


def precheck(statements: list[hc.TargetStatement], ledger: FakeLedger | None = None,
             session: RetrievalSession | None = None, run_id: str | None = RUN_ID) -> list[hc.StatementFacts]:
    ledger = ledger or FakeLedger()
    return hc.precheck_target(statements, "report", session or RetrievalSession(), {}, ledger.factory, run_id=run_id)


# ============================================================================ RecordCitation validation


def test_a_minimal_record_is_accepted_with_its_defaults() -> None:
    r = record()
    assert r.kind == "record" and r.evidence_tier == "database"
    assert r.model_dump() == {"kind": "record", "ledger_id": REC_ID, "source_ref": REC_REF, "claim_text": REC_TEXT,
                              "evidence_tier": "database"}


@pytest.mark.parametrize("bad, good", [(0, 1), (-1, 1), (-10**9, 10**9)])
def test_ledger_id_must_be_positive(bad: int, good: int) -> None:
    with pytest.raises(ValidationError):
        record(ledger_id=bad)
    assert record(ledger_id=good).ledger_id == good


@pytest.mark.parametrize("bad", [7.5, None, "seven", [7]])
def test_ledger_id_must_be_an_int(bad: Any) -> None:
    with pytest.raises(ValidationError):
        record(ledger_id=bad)


@pytest.mark.parametrize("ref", [
    "tool:x", "tool:ct_stop_reasons", "tool:ct_stop_reasons:NCT01234567", "tool:a1_b2:detail with spaces: and colons",
    "tool:" + "a" * 64, "tool:summarise_evidence:", "tool:x:" + "d" * 493,  # exactly 500 characters
])
def test_accepted_source_refs(ref: str) -> None:
    assert record(source_ref=ref).source_ref == ref


@pytest.mark.parametrize("ref", [
    "", "chunk:5", "document:1#doi", "tool:", "tool:Upper", "tool:1abc", "tool:_x", "Tool:x", " tool:x",
    "tool:x\nmore", "tool:x\n", "tool:ab-c", "tool:" + "a" * 65, "tool:x:" + "d" * 494,  # 501 characters
    "agent18:statement:0:citation:blocker:code", "tool :x",
])
def test_refused_source_refs(ref: str) -> None:
    with pytest.raises(ValidationError):
        record(source_ref=ref)


@pytest.mark.parametrize("text", ["", "   ", "...", "\n\t", "- - -"])
def test_blank_or_punctuation_only_claim_text_is_refused(text: str) -> None:
    with pytest.raises(ValidationError):
        record(claim_text=text)


@pytest.mark.parametrize("text", ["a", "3", "x" * 4000, "  padded text kept verbatim  ", "ε4"])
def test_accepted_twin_claim_texts_are_kept_verbatim(text: str) -> None:
    assert record(claim_text=text).claim_text == text


def test_claim_text_over_4000_characters_is_refused() -> None:
    with pytest.raises(ValidationError):
        record(claim_text="x" * 4001)


@pytest.mark.parametrize("tier", ["literature", "computational_prediction", "Database", "", None])
def test_only_the_database_tier_is_allowed(tier: Any) -> None:
    with pytest.raises(ValidationError):
        record(evidence_tier=tier)
    assert record(evidence_tier="database").evidence_tier == "database"


@pytest.mark.parametrize("kind", ["quote", "metadata", "Record", ""])
def test_only_kind_record_is_allowed(kind: str) -> None:
    with pytest.raises(ValidationError):
        record(kind=kind)
    assert record(kind="record").kind == "record"


@pytest.mark.parametrize("extra", [{"quote": "x"}, {"chunk_id": 3}, {"verified": True}, {"run_id": RUN_ID}])
def test_extra_fields_are_forbidden(extra: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        record(**extra)


@pytest.mark.parametrize("model", [hc.TargetStatement, ReportStatement])
def test_a_statement_takes_at_most_five_records(model: Any) -> None:
    five = [record(ledger_id=i) for i in range(1, 6)]
    assert len(model(text=REC_TEXT, evidence_tier="database", records=five).records) == 5
    with pytest.raises(ValidationError):
        model(text=REC_TEXT, evidence_tier="database", records=[*five, record(ledger_id=6)])


def test_report_statement_round_trips_into_agent_18s_target_statement() -> None:
    """The adapter sends `task.statements` as model_dump()s; agent 18 must read them back unchanged."""
    statement = ReportStatement(text=REC_TEXT, evidence_tier="database", records=[record()])
    (back,) = hc.parse_target([statement.model_dump()])[1]
    assert back.records == [record()] and back.evidence_tier == "database"


# ============================================================================ agent 19: _record_for / review_statements


def lentry(entry_id: int, kind: str, source_ref: str, claim: str, tier: str, quote: str | None = None,
           run: str = RUN_ID) -> LedgerEntry:
    return LedgerEntry(id=entry_id, run_id=run, kind=kind, source_ref=source_ref, claim_text=claim, quote=quote,
                       evidence_tier=tier, produced_by="trials", verified=True, verification="checked",
                       parent_ids=[], created_at=NOW)


DB_ENTRY = lentry(REC_ID, "metadata", REC_REF, REC_TEXT, "database")
LIT_CHUNK = lentry(1, "chunk_ref", "chunk:10", "TREM2 is expressed by microglia.", "literature",
                   "TREM2 is expressed by microglia")
LIT_DOC = lentry(2, "metadata", "document:100#pub_year", "The paper was published in 2022.", "literature", "2022")
COMP = lentry(3, "computation", "tool:dock_compound:5ELI:CCO", "Predicted Vina score -7.1.", "computational_prediction")


def kept(*ids: int, text: str = "Sentence") -> KeptSentence:
    return KeptSentence(section="topic:T", text=text + " " + "".join(f"[L{i}]" for i in ids) + ".", ledger_ids=ids)


def test_a_database_tool_entry_becomes_exactly_one_record_with_its_text_verbatim() -> None:
    odd = lentry(9, "metadata", "tool:ct_stop_reasons:NCT0001", "  Stopped:  low   enrollment (n=3).  ", "database")
    assert orch._record_for(odd) == [{"kind": "record", "ledger_id": 9, "source_ref": "tool:ct_stop_reasons:NCT0001",
                                      "claim_text": "  Stopped:  low   enrollment (n=3).  "}]
    (statement,) = review_statements([kept(9)], {9: odd})
    assert statement.evidence_tier == "database" and statement.citations == []
    assert [r.model_dump() for r in statement.records] == [{
        "kind": "record", "ledger_id": 9, "source_ref": "tool:ct_stop_reasons:NCT0001",
        "claim_text": "  Stopped:  low   enrollment (n=3).  ", "evidence_tier": "database"}]


@pytest.mark.parametrize("entry", [LIT_CHUNK, LIT_DOC, COMP], ids=["chunk", "document_metadata", "computation"])
def test_literature_and_computational_entries_get_no_record(entry: LedgerEntry) -> None:
    assert orch._record_for(entry) == []
    (statement,) = review_statements([kept(entry.id)], {entry.id: entry})
    assert statement.records == []


def test_a_database_entry_without_a_tool_ref_gets_no_record() -> None:
    """LedgerEntry is read back as stored; a database-tier row whose ref is not tool: must not be sent as a record."""
    for ref in ("document:100#doi", "chunk:5", "Tool:x", "tool:"):
        assert orch._record_for(lentry(11, "metadata", ref, REC_TEXT, "database")) == [], ref
    assert orch._record_for(lentry(11, "computation", "tool:x", REC_TEXT, "database")) == []  # wrong kind


def test_a_mixed_sentence_is_literature_with_its_quote_and_its_record() -> None:
    (statement,) = review_statements([kept(1, REC_ID)], {1: LIT_CHUNK, REC_ID: DB_ENTRY})
    assert statement.evidence_tier == "literature"
    assert [c.chunk_id for c in statement.citations] == [10]
    assert [r.ledger_id for r in statement.records] == [REC_ID]


def test_a_computational_sentence_citing_a_database_entry_keeps_the_record_but_is_a_prediction() -> None:
    (statement,) = review_statements([kept(3, REC_ID)], {3: COMP, REC_ID: DB_ENTRY})
    assert statement.evidence_tier == "computational_prediction"
    assert [r.ledger_id for r in statement.records] == [REC_ID]


def test_at_most_five_records_per_statement() -> None:
    entries = {i: lentry(i, "metadata", f"tool:t{i}", f"Row {i}.", "database") for i in range(20, 26)}
    (statement,) = review_statements([kept(*entries)], entries)
    assert [r.ledger_id for r in statement.records] == [20, 21, 22, 23, 24]


def test_a_sentence_without_markers_is_not_sent() -> None:
    assert review_statements([KeptSentence(section="summary", text="The evidence is thin.", ledger_ids=())],
                             {}) == []


# ============================================================================ agent 18: record_failures


def failures_for(row: dict[str, Any] | None, run_id: str | None = RUN_ID) -> list[str]:
    rows = {} if row is None else {int(row["id"]): row}
    return hc.record_failures("statements[0]", target(), rows, run_id)


def test_accepted_twin_the_matching_ledger_row_passes() -> None:
    assert failures_for(ledger_row()) == []


def test_accepted_twin_the_run_id_compares_as_a_uuid_not_a_string() -> None:
    assert failures_for(ledger_row(run_id=RUN_ID.upper())) == []
    assert failures_for(ledger_row(), run_id=RUN_ID.upper()) == []


MUTATIONS: list[tuple[str, dict[str, Any], str]] = [
    ("text_one_digit", {"claim_text": REC_TEXT.replace("3", "4")}, "does not match its ledger entry verbatim"),
    ("text_one_letter", {"claim_text": REC_TEXT.replace("lists", "list")}, "does not match its ledger entry verbatim"),
    ("text_case", {"claim_text": REC_TEXT.replace("ClinicalTrials", "Clinicaltrials")}, "verbatim"),
    ("text_trailing_space", {"claim_text": REC_TEXT + " "}, "verbatim"),
    ("text_no_full_stop", {"claim_text": REC_TEXT.rstrip(".")}, "verbatim"),
    ("source_ref_detail", {"source_ref": "tool:ct_stop_reasons:NCT01234568"}, "verbatim"),
    ("source_ref_tool", {"source_ref": "tool:ct_search:NCT01234567"}, "verbatim"),
    ("other_run", {"run_id": OTHER_RUN}, "belongs to another run"),
    ("non_uuid_run", {"run_id": "not-a-uuid"}, "belongs to another run"),
    ("null_run", {"run_id": None}, "belongs to another run"),
    ("unverified", {"verified": False}, "is not verified"),
    ("verified_null", {"verified": None}, "is not verified"),
    ("verified_truthy_string", {"verified": "true"}, "is not verified"),
    ("verified_one", {"verified": 1}, "is not verified"),
    ("tier_literature", {"evidence_tier": "literature"}, "is not a database-tier record"),
    ("tier_prediction", {"evidence_tier": "computational_prediction"}, "is not a database-tier record"),
    ("kind_chunk_ref", {"kind": "chunk_ref"}, "is not a database-tier record"),
    ("kind_computation", {"kind": "computation"}, "is not a database-tier record"),
    ("kind_critique", {"kind": "critique"}, "is not a database-tier record"),
]


@pytest.mark.parametrize("change, reason", [(c, r) for _n, c, r in MUTATIONS], ids=[n for n, _c, _r in MUTATIONS])
def test_each_one_field_difference_fails(change: dict[str, Any], reason: str) -> None:
    (failure,) = failures_for(ledger_row(**change))
    assert failure.startswith(f"statements[0]: record L{REC_ID} ") and reason in failure


def test_a_missing_row_fails() -> None:
    assert failures_for(None) == [f"statements[0]: record L{REC_ID} is not in the ledger"]


def test_a_row_for_a_different_id_does_not_stand_in() -> None:
    assert failures_for(ledger_row(id=REC_ID + 1)) == [f"statements[0]: record L{REC_ID} is not in the ledger"]


@pytest.mark.parametrize("change, reason", [(c, r) for _n, c, r in MUTATIONS], ids=[n for n, _c, _r in MUTATIONS])
def test_each_failing_record_is_a_citation_failure_and_a_code_blocker(change: dict[str, Any], reason: str) -> None:
    facts = precheck([target()], FakeLedger([ledger_row(**change)]))
    assert any(reason in f for f in facts[0].citation_failures), facts[0].citation_failures
    assert REC_TEXT not in facts[0].evidence_texts  # a failing record supplies no evidence
    assert facts[0].numbers_found_in_citations is None
    (blocker,) = hc.code_blockers(facts)
    assert (blocker.statement_index, blocker.check, blocker.severity, blocker.origin) == (0, "citation", "blocker", "code")
    assert reason in blocker.finding


def test_a_missing_row_is_a_code_blocker_through_precheck() -> None:
    facts = precheck([target()], FakeLedger([]))
    (blocker,) = hc.code_blockers(facts)
    assert "is not in the ledger" in blocker.finding and blocker.severity == "blocker"


def test_accepted_twin_the_matching_record_makes_no_blocker_through_precheck() -> None:
    facts = precheck([target()])
    assert facts[0].citation_failures == [] and hc.code_blockers(facts) == []


def test_one_bad_record_among_good_ones_still_blocks() -> None:
    second = ledger_row(id=8, claim_text="Second row.", source_ref="tool:ct_search")
    statement = target(records=[record(), record(ledger_id=8, claim_text="Second row (edited).",
                                                 source_ref="tool:ct_search")])
    facts = precheck([statement], FakeLedger([ledger_row(), second]))
    assert facts[0].citation_failures == [f"statements[0]: record L8 does not match its ledger entry verbatim"]


def test_no_records_means_no_ledger_query() -> None:
    def must_not_connect() -> Any:
        raise AssertionError("prefetch_records opened a connection with no records to read")

    assert hc.prefetch_records(must_not_connect, [target(records=[])]) == {}
    session = RetrievalSession()
    session.record([chunk(10, document_id=100, text="TREM2 is expressed by microglia in the brain.")])
    ledger = FakeLedger()
    facts = precheck([target("TREM2 is expressed by microglia.", "literature",
                             [{"kind": "quote", "chunk_id": 10, "quote": "TREM2 is expressed by microglia"}],
                             records=[])], ledger, session)
    assert facts[0].citation_failures == []
    assert ledger.ledger_queries == []


def test_shared_record_ids_are_read_in_one_query_and_the_connection_is_closed() -> None:
    ledger = FakeLedger()
    precheck([target(), target(text="The registry lists 3 terminated TREM2 trials.")], ledger)
    assert len(ledger.ledger_queries) == 1 and ledger.ledger_queries[0][1] == {"ids": [REC_ID]}
    assert ledger.closed == ledger.connections  # every connection opened was closed


def test_a_ledger_read_failure_propagates_so_critique_reports_an_error() -> None:
    def broken() -> Any:
        raise RuntimeError("postgresql://u:secret@db/x refused")

    with pytest.raises(RuntimeError):
        hc.prefetch_records(broken, [target()])


# ============================================================================ precheck semantics


def test_a_database_statement_with_only_a_matching_record_is_cited() -> None:
    (fact,) = precheck([target()])
    assert fact.citation_failures == []
    assert fact.numbers_found_in_citations is True and fact.missing_numbers == []
    assert fact.cited_tiers == ["database"]
    assert fact.evidence_texts == [REC_TEXT]


def test_a_database_statement_number_absent_from_its_record_is_flagged() -> None:
    (fact,) = precheck([target("ClinicalTrials.gov lists 4 terminated TREM2 trials.")])
    assert fact.citation_failures == []
    assert fact.numbers_found_in_citations is False
    assert fact.missing_numbers == ["4"]


def test_a_database_statement_identifier_absent_from_its_record_is_flagged() -> None:
    (fact,) = precheck([target("ClinicalTrials.gov lists 3 terminated APOE4 trials.")])
    assert fact.numbers_found_in_citations is False and "APOE4" in fact.missing_numbers


def test_accepted_twin_a_database_statement_without_numbers_is_cited() -> None:
    (fact,) = precheck([target("ClinicalTrials.gov lists terminated trials.")])
    assert fact.citation_failures == [] and fact.numbers_found_in_citations is True


def test_a_literature_statement_backed_only_by_records_is_still_a_blocker() -> None:
    (fact,) = precheck([target(tier="literature")])
    assert fact.citation_failures == [
        "statements[0]: a literature statement with no citations (a database record is not literature support)"]
    (blocker,) = hc.code_blockers([fact])
    assert blocker.severity == "blocker" and "(a database record is not literature support)" in blocker.finding


def test_accepted_twin_an_uncited_literature_statement_without_records_has_the_plain_message() -> None:
    (fact,) = precheck([target(tier="literature", records=[])])
    assert fact.citation_failures == ["statements[0]: a literature statement with no citations"]


def test_an_uncited_database_statement_without_records_is_not_a_citation_failure() -> None:
    """Pinned: the pre-19.13 rule only blocks an uncited *literature* statement."""
    (fact,) = precheck([target(records=[])])
    assert fact.citation_failures == [] and fact.numbers_found_in_citations is None


LIT_CHUNK_TEXT = "TREM2 variants were associated with higher microglial activation in carriers."
LIT_QUOTE = "TREM2 variants were associated with higher microglial activation"
# The number 3 is only in the record, never in the quote.
SAME_SHAPE = "TREM2 variants were associated with higher microglial activation in 3 trials."


def lit_session() -> RetrievalSession:
    session = RetrievalSession()
    session.record([chunk(13, document_id=103, text=LIT_CHUNK_TEXT)])
    return session


def quoted(text: str, tier: str) -> hc.TargetStatement:
    return target(text, tier, [{"kind": "quote", "chunk_id": 13, "quote": LIT_QUOTE}])


def test_records_never_supply_a_literature_statements_numbers() -> None:
    (fact,) = precheck([quoted(SAME_SHAPE, "literature")], session=lit_session())
    assert fact.citation_failures == []
    assert fact.numbers_found_in_citations is False


def test_accepted_twin_a_database_statement_of_the_same_shape_takes_its_numbers_from_its_record() -> None:
    (fact,) = precheck([quoted(SAME_SHAPE, "database")], session=lit_session())
    assert fact.citation_failures == []
    assert fact.numbers_found_in_citations is True and fact.missing_numbers == []


def test_a_literature_statements_missing_numbers_name_the_number_its_quotes_lack() -> None:
    """numbers_found_in_citations is False for this statement (coordinator rule: records never supply a literature
    statement's numbers), so the missing-number list the model is shown must name "3". It is computed against
    evidence_texts, which include the record text, so it can come out empty while the flag says a number is
    missing."""
    (fact,) = precheck([quoted(SAME_SHAPE, "literature")], session=lit_session())
    assert fact.numbers_found_in_citations is False
    assert fact.missing_numbers == ["3"], fact.missing_numbers


def test_accepted_twin_a_literature_statement_whose_number_is_in_its_quote_passes_with_records() -> None:
    session = RetrievalSession()
    session.record([chunk(14, document_id=104, text="In 3 trials TREM2 variants were associated with activation.")])
    statement = target("In 3 trials TREM2 variants were associated with activation.", "literature",
                       [{"kind": "quote", "chunk_id": 14, "quote": "In 3 trials TREM2 variants were associated"}])
    (fact,) = precheck([statement], session=session)
    assert fact.citation_failures == [] and fact.numbers_found_in_citations is True
    assert fact.cited_tiers == ["database", "literature"]


def test_a_failing_literature_quote_still_fails_when_a_valid_record_is_present() -> None:
    statement = target(SAME_SHAPE, "literature",
                       [{"kind": "quote", "chunk_id": 13, "quote": "TREM2 variants were strongly associated"}])
    (fact,) = precheck([statement], session=lit_session())
    assert any("quote" in f and "13" in f for f in fact.citation_failures), fact.citation_failures
    assert hc.code_blockers([fact])[0].severity == "blocker"


def test_an_unretrieved_chunk_still_fails_when_a_valid_record_is_present() -> None:
    statement = target(SAME_SHAPE, "literature", [{"kind": "quote", "chunk_id": 999, "quote": LIT_QUOTE}])
    (fact,) = precheck([statement], session=lit_session())
    assert any("999" in f for f in fact.citation_failures)


def test_a_database_statement_with_a_good_quote_and_a_bad_record_is_blocked() -> None:
    statement = quoted(LIT_CHUNK_TEXT, "database")
    (fact,) = precheck([statement], FakeLedger([ledger_row(verified=False)]), lit_session())
    assert fact.citation_failures == [f"statements[0]: record L{REC_ID} is not verified"]


def test_the_task_shows_the_model_each_record() -> None:
    statements = [target()]
    facts = precheck(statements)
    task = json.loads(hc._task_text("report", statements, facts))
    assert task["statements"][0]["records"] == [record().model_dump()]
    assert task["statements"][0]["cited_tiers"] == ["database"]


def test_the_system_prompt_states_the_record_rules() -> None:
    prompt = " ".join(hc.SYSTEM_PROMPT.split())
    assert "a record is never literature support" in prompt
    assert "a literature statement's numbers must be in its quotes" in prompt


# ============================================================================ full critique() runs (agent 18 harness)


class _WrappedCursor:
    """Serves the ledger read, hands every other query to the agent 18 harness's own fake database."""

    def __init__(self, inner: Any, rows: list[dict[str, Any]], log: list[Any]) -> None:
        self.inner = inner
        self.rows = rows
        self.log = log
        self._ledger: list[dict[str, Any]] | None = None

    def __enter__(self) -> _WrappedCursor:
        return self

    def __exit__(self, *exc: object) -> None:
        return None

    def execute(self, sql: str, params: Any = None) -> None:
        if "FROM ledger_entries" in sql:
            self.log.append(params)
            self._ledger = [dict(r) for r in self.rows if r["id"] in params["ids"]]
            return
        self._ledger = None
        self.inner.execute(sql, params)

    def fetchall(self) -> list[dict[str, Any]]:
        return list(self._ledger) if self._ledger is not None else self.inner.fetchall()

    def fetchone(self) -> dict[str, Any] | None:
        return self.inner.fetchone()


class _WrappedConn:
    def __init__(self, inner: Any, rows: list[dict[str, Any]], log: list[Any]) -> None:
        self.inner, self.rows, self.log = inner, rows, log

    def cursor(self) -> _WrappedCursor:
        return _WrappedCursor(self.inner.cursor(), self.rows, self.log)

    def rollback(self) -> None:
        return None

    def close(self) -> None:
        self.inner.close()


def critic_with_ledger(monkeypatch: pytest.MonkeyPatch, rows: list[dict[str, Any]]) -> tuple[Any, list[Any]]:
    monkeypatch.setattr(th, "RUN", RUN_ID)  # records must belong to the critic's run, which must be a UUID
    critic = th.Critic(monkeypatch)
    log: list[Any] = []
    inner_factory = critic.db.factory
    critic.conn_factory = lambda: _WrappedConn(inner_factory(), rows, log)
    return critic, log


def audit_for(statements: list[dict[str, Any]], tiers: list[list[str]]) -> Any:
    rows = [{"text": s["text"], "evidence_tier": s.get("evidence_tier", "literature"), "cited_tiers": t}
            for s, t in zip(statements, tiers, strict=True)]
    return th.call("tier_and_wording_audit", statements=rows)


def test_full_run_a_registry_sentence_with_its_record_passes(monkeypatch) -> None:
    """The live run 6 gap: a correctly sourced registry sentence must not be flagged as citing nothing."""
    critic, log = critic_with_ledger(monkeypatch, [ledger_row()])
    s = {"text": REC_TEXT, "evidence_tier": "database", "records": [record().model_dump()]}
    final = th.submit()
    script = [th.step(audit_for([s], [["database"]]), th.search_call(REC_TEXT)), th.step(final), th.done()]
    result = critic.run([s], script)
    assert th.accepted(critic, final), critic.result_of(final)
    assert result.status == "ok" and result.verdict == "pass", result.message
    assert result.items == []
    assert result.checks[0].citation_failures == [] and result.checks[0].numbers_found_in_citations is True
    assert log == [{"ids": [REC_ID]}]
    task = json.loads(critic.llm.requests[0].messages[0].content)
    assert task["statements"][0]["records"] == [record().model_dump()]


def test_full_run_a_record_of_another_run_blocks_whatever_the_model_says(monkeypatch) -> None:
    critic, _ = critic_with_ledger(monkeypatch, [ledger_row(run_id=OTHER_RUN)])
    s = {"text": REC_TEXT, "evidence_tier": "database", "records": [record().model_dump()]}
    final = th.submit()
    script = [th.step(audit_for([s], [["database"]]), th.search_call(REC_TEXT)), th.step(final), th.done()]
    result = critic.run([s], script)
    assert result.verdict == "blocked"
    (blocker,) = result.items
    assert (blocker.check, blocker.severity, blocker.origin) == ("citation", "blocker", "code")
    assert "belongs to another run" in blocker.finding


def test_full_run_a_literature_statement_backed_only_by_a_record_blocks(monkeypatch) -> None:
    critic, _ = critic_with_ledger(monkeypatch, [ledger_row()])
    s = {"text": REC_TEXT, "evidence_tier": "literature", "records": [record().model_dump()]}
    final = th.submit()
    script = [th.step(audit_for([s], [["database"]]), th.search_call(REC_TEXT)), th.step(final), th.done()]
    result = critic.run([s], script)
    assert result.verdict == "blocked"
    (blocker,) = result.items
    assert blocker.check == "citation" and "(a database record is not literature support)" in blocker.finding


def _retracted_with(record_dump: dict[str, Any]) -> dict[str, Any]:
    return {**th.S_RETRACTED, "records": [record_dump]}


def test_full_run_a_retracted_citation_still_blocks_with_a_valid_record(monkeypatch) -> None:
    critic, _ = critic_with_ledger(monkeypatch, [ledger_row()])
    s = _retracted_with(record().model_dump())
    final = th.submit()
    script = [th.step(th.retraction_call(102), audit_for([s], [["database", "literature"]]),
                      th.search_call(s["text"])), th.step(final), th.done()]
    result = critic.run([s], script)
    assert th.accepted(critic, final), critic.result_of(final)
    assert result.verdict == "blocked"
    assert [(i.statement_index, i.check, i.severity, i.origin) for i in result.items] == [
        (0, "retraction", "blocker", "code")]  # the valid record adds no citation blocker


def test_full_run_a_retracted_citation_and_a_bad_record_are_two_blockers(monkeypatch) -> None:
    critic, _ = critic_with_ledger(monkeypatch, [ledger_row(claim_text=REC_TEXT + " (edited)")])
    s = _retracted_with(record().model_dump())
    final = th.submit()
    script = [th.step(th.retraction_call(102), audit_for([s], [["database", "literature"]]),
                      th.search_call(s["text"])), th.step(final), th.done()]
    result = critic.run([s], script)
    assert result.verdict == "blocked"
    kinds = sorted((i.check, i.severity, i.origin) for i in result.items)
    assert kinds == [("citation", "blocker", "code"), ("retraction", "blocker", "code")]
    assert any("verbatim" in i.finding for i in result.items if i.check == "citation")


def test_full_run_a_failing_quote_still_blocks_with_a_valid_record(monkeypatch) -> None:
    critic, _ = critic_with_ledger(monkeypatch, [ledger_row()])
    s = {**th.S_BAD_QUOTE, "records": [record().model_dump()]}
    final = th.submit()
    script = [th.step(th.retraction_call(101), audit_for([s], [["database", "literature"]]),
                      th.search_call(s["text"])), th.step(final), th.done()]
    result = critic.run([s], script)
    assert result.verdict == "blocked"
    (blocker,) = result.items
    assert blocker.check == "citation" and "quote for chunk_id 11 failed" in blocker.finding


# ============================================================================ review items: adapter and ordering


def crit_result(items: list[hc.CritiqueItem], n_statements: int = 2, **kw: Any) -> hc.CritiqueResult:
    statements = [hc.TargetStatement(text=f"Statement number {chr(65 + i)}.") for i in range(n_statements)]
    base: dict[str, Any] = {"status": "ok", "verdict": hc.overall_verdict(items), "mode": "report",
                            "statements": statements, "items": items}
    base.update(kw)
    return hc.CritiqueResult(**base)


def citem(index: int, severity: str = "minor", check: str = "numbers", origin: str = "model", **kw: Any) -> hc.CritiqueItem:
    return hc.CritiqueItem(statement_index=index, check=check, severity=severity, origin=origin,
                           finding=kw.pop("finding", f"Finding on {index}."), **kw)


KEYS = {"statement_index", "statement", "check", "severity", "finding", "required_fix", "origin"}


def test_review_items_have_the_contract_shape_and_the_statement_text() -> None:
    report = crit_result([citem(1, "major", "tier_and_wording", required_fix="Say predicted."),
                          citem(0, "blocker", "citation", "code")])
    items = critique_review_items(report)
    assert all(set(i) == KEYS for i in items)
    assert items[0] == {"statement_index": 1, "statement": "Statement number B.", "check": "tier_and_wording",
                        "severity": "major", "finding": "Finding on 1.", "required_fix": "Say predicted.",
                        "origin": "model"}
    assert items[1]["statement"] == "Statement number A." and items[1]["required_fix"] == ""
    assert items[1]["origin"] == "code"


@pytest.mark.parametrize("index", [2, 99, -1, -2])
def test_an_out_of_range_index_gets_an_empty_statement(index: int) -> None:
    """-1 must not pick the last statement by Python's negative indexing."""
    (item,) = critique_review_items(crit_result([citem(index)]))
    assert item["statement"] == "" and item["statement_index"] == index


def test_review_items_of_a_result_with_no_items_or_statements() -> None:
    assert critique_review_items(crit_result([])) == []
    assert critique_review_items(SimpleNamespace(items=[citem(0)], statements=None))[0]["statement"] == ""
    assert critique_review_items(SimpleNamespace()) == []


def test_order_is_blocker_major_minor_info_unknown_last_and_stable() -> None:
    items = [{"severity": "info", "n": 1}, {"severity": "minor", "n": 2}, {"severity": "blocker", "n": 3},
             {"severity": "weird", "n": 4}, {"severity": "major", "n": 5}, {"severity": "blocker", "n": 6},
             {"n": 7}, {"severity": None, "n": 8}, {"severity": "Blocker", "n": 9}]
    assert [i["n"] for i in order_review_items(items)] == [3, 6, 5, 2, 1, 4, 7, 8, 9]
    assert order_review_items([]) == []


def test_the_adapter_puts_review_items_on_the_agent_result() -> None:
    report = crit_result([citem(0, "minor"), citem(1, "blocker", "citation", "code")])
    env = SimpleNamespace(step_logger=StepLogger(RUN_ID, [MemorySink()]), conn_factory=lambda: None, curate=False)
    task = SpecialistTask(agent="critique", question="Review.", statements=[ReportStatement(text="x")])
    memory = MemorySink()
    child = StepLogger(RUN_ID, [memory])
    out = adapters._run(env, task, lambda e, t, log: report, lambda r, p: [], child, memory)
    assert isinstance(out, AgentResult)
    assert out.verdict == "blocked" and out.blockers and len(out.review_items) == 2
    assert out.review_items == critique_review_items(report)


def test_a_non_critique_adapter_result_has_no_review_items() -> None:
    report = SimpleNamespace(status="ok", items=[citem(0)], statements=[], message="", claims=[])
    env = SimpleNamespace(step_logger=StepLogger(RUN_ID, [MemorySink()]), conn_factory=lambda: None, curate=False)
    task = SpecialistTask(agent="trials", question="TREM2 trials?")
    memory = MemorySink()
    out = adapters._run(env, task, lambda e, t, log: report, lambda r, p: [], StepLogger(RUN_ID, [memory]), memory)
    assert out.review_items == [] and out.verdict is None


# ============================================================================ render_markdown


def render(**kw: Any) -> str:
    base: dict[str, Any] = {"run_id": RUN_ID, "question": "What about TREM2?", "status": "ok", "banner": None,
                            "kept": [], "notes": orch._Notes(), "not_completed": [], "blockers": [],
                            "generated_at": NOW, "summary_fallback": "No summary."}
    base.update(kw)
    return render_markdown(**base)


def item(**kw: Any) -> dict[str, Any]:
    base = {"statement_index": 0, "statement": "TREM2 is expressed by microglia.", "check": "numbers",
            "severity": "minor", "finding": "A number is not in the citation.", "required_fix": "", "origin": "model"}
    base.update(kw)
    return base


def review_section(text: str) -> str:
    after = text.split("## Review by agent 18", 1)[1]
    return re.split(r"\n## ", after, maxsplit=1)[0]


def test_existing_callers_without_the_new_arguments_still_render_with_the_unreviewed_note() -> None:
    text = render(not_completed=["Something"], blockers=["statement 0 (citation): bad"],
                  notes=orch._Notes(references=[("Ref one.", [1])]))
    for heading in ("## Question", "## Summary", "## Findings by topic", "## Computational predictions",
                    "## Not completed", "## Blockers (agent 18)", "## References"):
        assert heading in text
    assert review_section(text).strip() == orch.UNREVIEWED_NOTE
    assert "Verdict:" not in text


def test_the_review_section_sits_after_not_completed_and_before_blockers_and_references() -> None:
    text = render(not_completed=["x"], blockers=["b"], notes=orch._Notes(references=[("Ref.", [1])]),
                  review_verdict="blocked", review_items=[item(severity="blocker")])
    order = [text.index(h) for h in ("## Not completed", "## Review by agent 18", "## Blockers (agent 18)",
                                     "## References")]
    assert order == sorted(order)
    assert text.count("## Review by agent 18") == 1


def test_without_blockers_the_review_section_is_just_before_references() -> None:
    text = render(review_verdict="pass", review_items=[])
    assert text.index("## Not completed") < text.index("## Review by agent 18") < text.index("## References")
    assert "## Blockers" not in text


@pytest.mark.parametrize("items, count", [([], "(0 items)"), ([item()], "(1 item)"), ([item(), item()], "(2 items)")])
def test_the_verdict_line_counts_the_items(items: list[dict[str, Any]], count: str) -> None:
    section = review_section(render(review_verdict="pass_with_issues", review_items=items))
    assert f"Verdict: **pass\\_with\\_issues** {count}" in section
    assert len([line for line in section.splitlines() if line.startswith("- ")]) == len(items)


def test_one_line_per_item_in_severity_order_with_the_fix() -> None:
    items = [item(severity="info", finding="Info note"), item(severity="blocker", check="citation",
                                                              statement_index=2, statement="Stmt two.",
                                                              finding="Quote missing.", required_fix="Cite it.")]
    lines = [l for l in review_section(render(review_verdict="blocked", review_items=items)).splitlines()
             if l.startswith("- ")]
    assert lines == ['- **blocker** (citation, statement 2: "Stmt two."). Quote missing. Required fix: Cite it.',
                     '- **info** (numbers, statement 0: "TREM2 is expressed by microglia."). Info note.']


def test_an_item_without_statement_text_omits_the_quote() -> None:
    (line,) = [l for l in review_section(render(review_verdict="pass_with_issues",
                                                review_items=[item(statement="", statement_index=9)])).splitlines()
               if l.startswith("- ")]
    assert line == "- **minor** (numbers, statement 9). A number is not in the citation."


def test_statements_clip_at_200_and_findings_and_fixes_at_300() -> None:
    long_item = item(statement="s" * 500, finding="f" * 500, required_fix="r" * 500)
    (line,) = [l for l in review_section(render(review_verdict="pass_with_issues",
                                                review_items=[long_item])).splitlines() if l.startswith("- ")]
    assert '"' + "s" * 197 + '..."' in line and "s" * 198 not in line
    assert " " + "f" * 297 + "..." in line and "f" * 298 not in line
    assert "Required fix: " + "r" * 297 + "..." in line and "r" * 298 not in line


def test_accepted_twin_short_texts_are_not_clipped() -> None:
    ok = item(statement="s" * 200, finding="f" * 299 + ".", required_fix="r" * 300)
    (line,) = [l for l in review_section(render(review_verdict="pass_with_issues", review_items=[ok])).splitlines()
               if l.startswith("- ")]
    assert '"' + "s" * 200 + '"' in line and "f" * 299 + "." in line and "r" * 300 in line
    assert "..." not in line


@pytest.mark.parametrize("char", list("`*_[]<>#|~\\"))
def test_every_markdown_special_character_is_escaped(char: str) -> None:
    rendered = review_section(render(review_verdict="pass_with_issues",
                                     review_items=[item(finding=f"left{char}right", statement=f"a{char}b",
                                                        required_fix=f"c{char}d", check=f"k{char}")]))
    assert f"left\\{char}right" in rendered
    assert f"a\\{char}b" in rendered and f"c\\{char}d" in rendered and f"k\\{char}" in rendered


def test_a_link_in_reviewer_text_is_not_rendered_as_a_link() -> None:
    rendered = review_section(render(review_verdict="pass_with_issues", review_items=[
        item(finding="See [L12](javascript:x) now", statement="[L3](http://evil)", required_fix="![img](x)")]))
    assert re.search(r"(?<!\\)\[[^\]]*(?<!\\)\]\(", rendered) is None, rendered
    assert "\\[L12\\](javascript:x)" in rendered


def test_a_heading_or_html_in_reviewer_text_cannot_start_a_block() -> None:
    text = render(review_verdict="pass_with_issues", review_items=[
        item(finding="\n# heading\n<script>alert(1)</script>", statement="\n## Blockers (agent 18)\n",
             required_fix="| a | b |\n---")])
    for line in text.splitlines():
        if line.startswith("#"):
            assert line in {"# Research report: What about TREM2?", "## Question", "## Summary",
                            "## Findings by topic", "## Computational predictions", "## Not completed",
                            "## Review by agent 18", "## References"}, line
    assert "<script>" not in text and "\\<script\\>" in text
    assert text.count("## Blockers (agent 18)") == 0


def test_accepted_twin_plain_scientific_text_renders_unescaped() -> None:
    plain = "TREM2 R47H carriers had a 2.9-fold higher risk (n=3); see p-tau217, 10.1000/x.1."
    (line,) = [l for l in review_section(render(review_verdict="pass_with_issues",
                                                review_items=[item(finding=plain)])).splitlines()
               if l.startswith("- ")]
    assert line.endswith(" " + plain) and "\\" not in line


def test_a_verdict_of_none_renders_the_unreviewed_note_even_with_items() -> None:
    section = review_section(render(review_verdict=None, review_items=[item(finding="Should not show")]))
    assert section.strip() == orch.UNREVIEWED_NOTE and "Should not show" not in section


def test_odd_item_values_do_not_crash_the_renderer() -> None:
    weird = [{"severity": None, "check": None, "statement_index": None, "statement": None, "finding": None,
              "required_fix": None}, {}]
    section = review_section(render(review_verdict="pass_with_issues", review_items=weird))
    assert "(2 items)" in section


# ============================================================================ end to end through agent 19's world


@pytest.fixture(autouse=True)
def no_retraction_network(monkeypatch: pytest.MonkeyPatch) -> None:
    """As in test_orchestrator.py: the agent-2 route's code-only retraction check must not reach the network."""
    monkeypatch.setattr(orch, "check_retraction",
                        lambda doi=None, pmid=None, **kw: SimpleNamespace(status="none_found", message="none found"))


def _rows_from(entries: list[LedgerEntry]) -> list[dict[str, Any]]:
    return [{"id": e.id, "run_id": e.run_id, "kind": e.kind, "source_ref": e.source_ref, "claim_text": e.claim_text,
             "evidence_tier": e.evidence_tier, "verified": e.verified} for e in entries]


class Reviewer:
    """A stand-in agent 18 that keeps the task, builds a real CritiqueResult over the statements it was sent
    and returns it through the real adapter's `critique_review_items`."""

    def __init__(self, *, status: str = "ok", verdict: str | None = "pass_with_issues", items: Any = None) -> None:
        self.tasks: list[SpecialistTask] = []
        self.status, self.verdict, self.items = status, verdict, items

    def __call__(self, env: Any, task: SpecialistTask) -> AgentResult:
        self.tasks.append(task)
        statements = [hc.TargetStatement.model_validate(s.model_dump()) for s in task.statements]
        db_index = next(i for i, s in enumerate(statements) if s.evidence_tier == "database")
        items = self.items if self.items is not None else [
            citem(0, "info", "other", finding="The summary is short."),
            citem(db_index, "minor", "numbers", finding="The registry count is from one record."),
            citem(1, "major", "tier_and_wording", finding="Say [risk](x) carefully.", required_fix="Soften it."),
        ]
        report = hc.CritiqueResult(status="ok", verdict=self.verdict, mode="report", statements=statements, items=items)
        blockers = adapters.critique_blockers(report)
        return to.result("critique", status=self.status, verdict=self.verdict, blockers=blockers,
                         review_items=critique_review_items(report))


def test_end_to_end_a_registry_sentence_reaches_agent_18_with_its_record(tmp_path: Path, monkeypatch) -> None:
    reviewer = Reviewer()
    w = to.happy(tmp_path, monkeypatch, behaviours={"critique": reviewer})
    report = w.run()
    (task,) = reviewer.tasks
    db_statements = [s for s in task.statements if s.evidence_tier == "database"]
    (db,) = db_statements
    assert db.citations == []
    assert db.records == [RecordCitation(ledger_id=4, source_ref="tool:summarise_evidence",
                                         claim_text="ClinVar lists 12 TREM2 variants as pathogenic.")]
    assert all(s.records == [] for s in task.statements if s.evidence_tier != "database")
    # The record passes agent 18's own check against the world's ledger rows for this run.
    targets = [hc.TargetStatement.model_validate(s.model_dump()) for s in db_statements]
    (fact,) = hc.precheck_target(targets, "report", RetrievalSession(), {}, FakeLedger(_rows_from(w.entries)).factory,
                                 run_id=to.RUN)
    assert fact.citation_failures == [] and fact.numbers_found_in_citations is True
    assert report.status == "ok", report.message


def test_end_to_end_the_critics_items_reach_the_report_and_its_markdown(tmp_path: Path, monkeypatch) -> None:
    reviewer = Reviewer()
    report = to.happy(tmp_path, monkeypatch, behaviours={"critique": reviewer}).run()
    assert report.status == "ok" and report.finalised
    assert [i["severity"] for i in report.review_items] == ["major", "minor", "info"]
    assert all(set(i) == KEYS for i in report.review_items)
    by_check = {i["check"]: i for i in report.review_items}
    assert by_check["numbers"]["statement"] == next(s.text for s in reviewer.tasks[0].statements
                                                    if s.evidence_tier == "database")
    text = report.markdown_path.read_text()
    section = review_section(text)
    assert "Verdict: **pass\\_with\\_issues** (3 items)" in section
    lines = [l for l in section.splitlines() if l.startswith("- ")]
    assert len(lines) == 3 and lines[0].startswith("- **major** (tier\\_and\\_wording, statement 1")
    assert "Say \\[risk\\](x) carefully. Required fix: Soften it." in lines[0]
    assert "The registry count is from one record." in lines[1]
    assert text.index("## Not completed") < text.index("## Review by agent 18") < text.index("## References")


def test_end_to_end_a_blocked_review_shows_its_items_before_the_blockers(tmp_path: Path, monkeypatch) -> None:
    reviewer = Reviewer(verdict="blocked", items=[citem(0, "minor"), citem(0, "blocker", "citation", "code",
                                                                           finding="A citation fails.")])
    w = to.happy(tmp_path, monkeypatch, behaviours={"critique": reviewer})
    report = w.run()
    assert report.status == "blocked" and w.files() == [f"{to.RUN}.BLOCKED.md"]
    assert [i["severity"] for i in report.review_items] == ["blocker", "minor"]
    text = report.markdown_path.read_text()
    assert text.index("## Review by agent 18") < text.index("## Blockers (agent 18)") < text.index("## References")
    assert "Verdict: **blocked** (2 items)" in text


@pytest.mark.parametrize("status", ["error", "max_steps", "refused", "not_found"])
def test_end_to_end_a_review_that_did_not_complete_has_no_items(tmp_path: Path, monkeypatch, status: str) -> None:
    reviewer = Reviewer(status=status, verdict="pass_with_issues")
    report = to.happy(tmp_path, monkeypatch, behaviours={"critique": reviewer}).run()
    assert report.status == "blocked" and report.review_items == []
    section = review_section(report.markdown_path.read_text())
    assert section.strip() == orch.UNREVIEWED_NOTE


def test_end_to_end_a_review_with_no_verdict_has_no_items(tmp_path: Path, monkeypatch) -> None:
    reviewer = Reviewer(verdict=None)
    report = to.happy(tmp_path, monkeypatch, behaviours={"critique": reviewer}).run()
    assert report.review_items == []
    assert review_section(report.markdown_path.read_text()).strip() == orch.UNREVIEWED_NOTE


def test_end_to_end_a_budget_stop_during_review_has_no_items(tmp_path: Path, monkeypatch) -> None:
    def stopped_with_items(env: Any, task: Any) -> AgentResult:
        try:
            env.llm.complete(to.request(env.deps.settings.critic_model))
        except orch.BudgetExceeded as exc:
            return to.result("critique", status="error", error=f"BudgetExceeded: {exc}", verdict="pass_with_issues",
                             review_items=[item(finding="Must not appear")])
        raise AssertionError("the unpriced critic model should have been refused")

    w = to.World(tmp_path, monkeypatch, [to.HAPPY_PLAN, to.end(), to.HAPPY_DRAFT, to.end()],
                 settings=Settings(critic_model="claude-mystery-9"), behaviours={"critique": stopped_with_items})
    report = w.run()
    assert report.status == "budget_stopped" and report.review_items == []
    text = report.markdown_path.read_text()
    assert "Must not appear" not in text
    assert review_section(text).strip() == orch.UNREVIEWED_NOTE


def test_end_to_end_a_budget_stop_before_review_has_no_items(tmp_path: Path, monkeypatch) -> None:
    script = [to.plan(to.ptask(topic="First"), to.ptask("variant", "ClinVar on TREM2 R47H?", topic="Second"),
                      to.ptask("trials", "TREM2 trials?", topic="Third")), to.end()]
    w = to.World(tmp_path, monkeypatch, script, settings=Settings(report_max_specialist_calls=2),
                 ids={"literature_qa": [2], "variant": [4]})
    report = w.run()
    assert report.status == "budget_stopped" and report.review_items == []
    assert review_section(report.markdown_path.read_text()).strip() == orch.UNREVIEWED_NOTE


def test_end_to_end_the_agent_2_route_has_no_items(tmp_path: Path, monkeypatch) -> None:
    w = to.World(tmp_path, monkeypatch, [to.route("literature_qa")], ids={"literature_qa": [1, 2]})
    report = w.run(to.LIT_Q)
    assert report.route == "literature_qa" and report.status == "ok" and report.review_items == []
    assert review_section(report.markdown_path.read_text()).strip() == orch.UNREVIEWED_NOTE
    assert "critique" not in w.agents_called


@pytest.mark.parametrize("script", [[to.refusal()], [to.plan(to.ptask()), to.end(), to.refusal()]])
def test_end_to_end_refused_runs_have_no_items(tmp_path: Path, monkeypatch, script: list[Any]) -> None:
    w = to.World(tmp_path, monkeypatch, script, ids={"literature_qa": [2]})
    report = w.run()
    assert report.status == "refused" and report.review_items == []


def test_end_to_end_an_error_before_review_has_no_items(tmp_path: Path, monkeypatch) -> None:
    script = [to.plan(to.ptask()), to.end(), to.draft(topics=[("Literature", ["APOE is everywhere."])]), to.end()]
    w = to.World(tmp_path, monkeypatch, script, ids={"literature_qa": [2]})
    report = w.run()
    assert report.status == "error" and report.review_items == []
