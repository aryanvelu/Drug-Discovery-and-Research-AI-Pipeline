"""ledger.append / verify / entries_for_run against a real Postgres (contract 19.3). Skipped unless RUN_DB_TESTS=1."""
from __future__ import annotations

from typing import Any

import psycopg
import pytest

from bioagents.orchestrator import ledger
from bioagents.orchestrator.ledger import LedgerError
from bioagents.orchestrator.models import NewLedgerEntry
from tests.db.helpers import count, insert_chunk, insert_document
from tests.orchestrator.conftest import requires_db

pytestmark = requires_db

CHUNK_TEXT = ("Rare TREM2 variants increase the risk of Alzheimer disease roughly threefold in carriers. "
              "The effect was replicated in two independent cohorts of European ancestry.")
LONG_TEXT = " ".join(f"w{i}" for i in range(60))


def chunk_entry(chunk_id: int, quote: str, tier: str = "literature", **kw: Any) -> NewLedgerEntry:
    return NewLedgerEntry(kind="chunk_ref", source_ref=f"chunk:{chunk_id}", claim_text="TREM2 variants raise risk.",
                          quote=quote, evidence_tier=tier, produced_by="literature_qa", **kw)


def doc_entry(document_id: int, field: str, value: str) -> NewLedgerEntry:
    return NewLedgerEntry(kind="metadata", source_ref=f"document:{document_id}#{field}", claim_text="Metadata fact.",
                          quote=value, evidence_tier="literature", produced_by="literature_qa")


def tool_entry(tool: str, kind: str = "computation", **kw: Any) -> NewLedgerEntry:
    tier = "computational_prediction" if kind == "computation" else "database"
    return NewLedgerEntry(kind=kind, source_ref=f"tool:{tool}:detail", claim_text="A tool-backed statement.",
                          evidence_tier=tier, produced_by="trials", **kw)


def critique() -> NewLedgerEntry:
    return NewLedgerEntry(kind="critique", source_ref="free form", claim_text="The claim overreaches.",
                          evidence_tier="literature", produced_by="critic")


@pytest.fixture
def chunk(migrated_conn: psycopg.Connection) -> int:
    document = insert_document(migrated_conn, pmid="31000001")
    chunk_id = insert_chunk(migrated_conn, document, text=CHUNK_TEXT)
    migrated_conn.commit()
    return chunk_id


def add(conn: psycopg.Connection, run_id: str, entry: NewLedgerEntry) -> int:
    entry_id = ledger.append(conn, run_id, entry)
    conn.commit()
    return entry_id


def check(conn: psycopg.Connection, entry_id: int, ran: frozenset[str] = frozenset()) -> Any:
    result = ledger.verify(conn, entry_id, ran_tools=ran)
    conn.commit()
    return result


# ============================================================================== append


class TestAppend:
    def test_returns_an_id_and_stores_the_entry_unverified(self, migrated_conn, run_id) -> None:
        entry_id = add(migrated_conn, run_id, tool_entry("ct_landscape_counts"))
        (stored,) = ledger.entries_for_run(migrated_conn, run_id)
        assert stored.id == entry_id
        assert stored.run_id == run_id
        assert stored.verified is False and stored.verification is None
        assert stored.source_ref == "tool:ct_landscape_counts:detail"
        assert stored.produced_by == "trials"

    def test_append_does_not_commit(self, migrated_conn, run_id) -> None:
        ledger.append(migrated_conn, run_id, tool_entry("x"))
        migrated_conn.rollback()
        assert count(migrated_conn, "ledger_entries") == 0

    def test_a_parent_of_the_same_run_is_accepted(self, migrated_conn, run_id) -> None:
        parent = add(migrated_conn, run_id, tool_entry("x"))
        child = add(migrated_conn, run_id, tool_entry("y", parent_ids=[parent]))
        stored = {e.id: e for e in ledger.entries_for_run(migrated_conn, run_id)}
        assert stored[child].parent_ids == [parent]

    def test_a_parent_from_another_run_is_refused(self, migrated_conn, run_id, other_run_id) -> None:
        foreign = add(migrated_conn, other_run_id, tool_entry("x"))
        with pytest.raises(LedgerError):
            ledger.append(migrated_conn, run_id, tool_entry("y", parent_ids=[foreign]))
        migrated_conn.rollback()
        assert ledger.entries_for_run(migrated_conn, run_id) == []

    def test_one_foreign_parent_among_good_ones_is_refused(self, migrated_conn, run_id, other_run_id) -> None:
        own = add(migrated_conn, run_id, tool_entry("x"))
        foreign = add(migrated_conn, other_run_id, tool_entry("x"))
        with pytest.raises(LedgerError):
            ledger.append(migrated_conn, run_id, tool_entry("y", parent_ids=[own, foreign]))
        migrated_conn.rollback()

    def test_a_parent_that_does_not_exist_is_refused(self, migrated_conn, run_id) -> None:
        with pytest.raises(LedgerError):
            ledger.append(migrated_conn, run_id, tool_entry("y", parent_ids=[987654]))
        migrated_conn.rollback()

    def test_a_duplicated_parent_id_is_accepted_as_the_same_parent(self, migrated_conn, run_id) -> None:
        parent = add(migrated_conn, run_id, tool_entry("x"))
        add(migrated_conn, run_id, tool_entry("y", parent_ids=[parent, parent]))

    def test_a_run_that_does_not_exist_is_refused(self, migrated_conn) -> None:
        with pytest.raises((LedgerError, psycopg.Error)):
            ledger.append(migrated_conn, "6f1c1d2e-0000-4000-8000-000000000000", tool_entry("x"))
        migrated_conn.rollback()
        assert count(migrated_conn, "ledger_entries") == 0

    def test_run_id_in_upper_case_is_the_same_run(self, migrated_conn, run_id) -> None:
        add(migrated_conn, run_id.upper(), tool_entry("x"))
        assert len(ledger.entries_for_run(migrated_conn, run_id)) == 1


# ============================================================================== verify: chunk_ref


class TestVerifyChunkRef:
    def test_a_verbatim_quote_passes(self, migrated_conn, run_id, chunk) -> None:
        entry_id = add(migrated_conn, run_id, chunk_entry(chunk, "Rare TREM2 variants increase the risk"))
        result = check(migrated_conn, entry_id)
        assert result.verified is True
        assert f"chunk {chunk}" in result.verification

    def test_a_quote_with_curly_quotes_and_extra_spaces_still_passes(self, migrated_conn, run_id, chunk) -> None:
        entry_id = add(migrated_conn, run_id, chunk_entry(chunk, "“increase   the risk of Alzheimer disease”"))
        assert check(migrated_conn, entry_id).verified is True

    @pytest.mark.parametrize("quote", [
        "TREM2 variants decrease the risk",          # wrong word
        "rare TREM2 variants increase the risk",     # case differs
        "increase the risk ... threefold",           # ellipsis stitches two pieces
        "TREM2 variants increase the risk of Parkinson disease",
        "isk of Alzheimer",                          # starts mid-word
    ])
    def test_a_wrong_quote_fails(self, migrated_conn, run_id, chunk, quote) -> None:
        entry_id = add(migrated_conn, run_id, chunk_entry(chunk, quote))
        result = check(migrated_conn, entry_id)
        assert result.verified is False
        assert "quote failed" in result.verification

    def test_a_chunk_of_another_tier_fails(self, migrated_conn, run_id) -> None:
        document = insert_document(migrated_conn, pmid="31000002")
        db_chunk = insert_chunk(migrated_conn, document, evidence_tier="database", text=CHUNK_TEXT)
        migrated_conn.commit()
        entry_id = add(migrated_conn, run_id, chunk_entry(db_chunk, "Rare TREM2 variants"))
        result = check(migrated_conn, entry_id)
        assert result.verified is False
        assert "database-tier" in result.verification

    def test_a_quote_over_40_words_fails_even_though_it_is_verbatim(self, migrated_conn, run_id) -> None:
        document = insert_document(migrated_conn, pmid="31000003")
        long_chunk = insert_chunk(migrated_conn, document, text=LONG_TEXT)
        migrated_conn.commit()
        words = LONG_TEXT.split()
        exactly_40 = add(migrated_conn, run_id, chunk_entry(long_chunk, " ".join(words[:40])))
        forty_one = add(migrated_conn, run_id, chunk_entry(long_chunk, " ".join(words[:41])))
        assert check(migrated_conn, exactly_40).verified is True
        result = check(migrated_conn, forty_one)
        assert result.verified is False
        assert "too_long" in result.verification

    def test_a_missing_chunk_fails(self, migrated_conn, run_id) -> None:
        entry_id = add(migrated_conn, run_id, chunk_entry(987654, "anything"))
        result = check(migrated_conn, entry_id)
        assert result.verified is False
        assert "not found" in result.verification

    def test_the_failed_entry_stays_in_the_ledger(self, migrated_conn, run_id, chunk) -> None:
        entry_id = add(migrated_conn, run_id, chunk_entry(chunk, "not in the chunk"))
        check(migrated_conn, entry_id)
        (stored,) = ledger.entries_for_run(migrated_conn, run_id)
        assert stored.id == entry_id and stored.verified is False and stored.verification


# ============================================================================== verify: literature metadata


class TestVerifyDocumentMetadata:
    @pytest.fixture
    def document(self, migrated_conn: psycopg.Connection) -> int:
        doc = insert_document(migrated_conn, pmid="32000001", pub_year=2022, title="TREM2 and microglia")
        migrated_conn.commit()
        return doc

    @pytest.mark.parametrize("field, value", [("pub_year", "2022"), ("pmid", "32000001"),
                                              ("title", "TREM2 and microglia"), ("title", "  TREM2  and microglia ")])
    def test_a_matching_value_passes(self, migrated_conn, run_id, document, field, value) -> None:
        entry_id = add(migrated_conn, run_id, doc_entry(document, field, value))
        result = check(migrated_conn, entry_id)
        assert result.verified is True, result.verification

    @pytest.mark.parametrize("field, value", [("pub_year", "2021"), ("pub_year", "2022a"), ("pmid", "32000002"),
                                              ("title", "TREM2 and"), ("title", "trem2 and microglia")])
    def test_a_mismatched_value_fails(self, migrated_conn, run_id, document, field, value) -> None:
        entry_id = add(migrated_conn, run_id, doc_entry(document, field, value))
        result = check(migrated_conn, entry_id)
        assert result.verified is False
        assert "does not match" in result.verification

    def test_a_field_the_document_lacks_fails(self, migrated_conn, run_id, document) -> None:
        entry_id = add(migrated_conn, run_id, doc_entry(document, "doi", "10.1000/xyz"))
        result = check(migrated_conn, entry_id)
        assert result.verified is False
        assert "has no doi" in result.verification

    def test_an_agent_written_document_is_not_literature(self, migrated_conn, run_id) -> None:
        dossier = insert_document(migrated_conn, pmid=None, source="agent", title="dossier HGNC:17761", pub_year=2026)
        migrated_conn.commit()
        entry_id = add(migrated_conn, run_id, doc_entry(dossier, "title", "dossier HGNC:17761"))
        result = check(migrated_conn, entry_id)
        assert result.verified is False  # the value matches exactly; the source is what fails it
        assert "agent-written" in result.verification

    def test_a_missing_document_fails(self, migrated_conn, run_id) -> None:
        entry_id = add(migrated_conn, run_id, doc_entry(987654, "pub_year", "2022"))
        result = check(migrated_conn, entry_id)
        assert result.verified is False
        assert "not found" in result.verification


# ============================================================================== verify: tool-backed, critique


class TestVerifyToolBacked:
    @pytest.mark.parametrize("kind", ["computation", "metadata"])
    def test_passes_only_with_an_error_free_step_of_that_tool(self, migrated_conn, run_id, kind) -> None:
        ok_id = add(migrated_conn, run_id, tool_entry("ct_landscape_counts", kind))
        bad_id = add(migrated_conn, run_id, tool_entry("ct_landscape_counts", kind))
        assert check(migrated_conn, ok_id, frozenset({"ct_landscape_counts"})).verified is True
        result = check(migrated_conn, bad_id, frozenset({"ct_search_studies"}))
        assert result.verified is False
        assert "no successful step" in result.verification

    def test_no_ran_tools_means_no_pass(self, migrated_conn, run_id) -> None:
        entry_id = add(migrated_conn, run_id, tool_entry("rank_targets"))
        assert check(migrated_conn, entry_id).verified is False

    def test_a_critique_is_recorded_unverified(self, migrated_conn, run_id) -> None:
        entry_id = add(migrated_conn, run_id, critique())
        result = check(migrated_conn, entry_id, frozenset({"anything"}))
        assert result.verified is False
        assert result.verification and "critique" in result.verification


class TestVerifyOnce:
    def test_a_second_verify_raises(self, migrated_conn, run_id) -> None:
        entry_id = add(migrated_conn, run_id, tool_entry("x"))
        check(migrated_conn, entry_id, frozenset({"x"}))
        with pytest.raises(LedgerError):
            ledger.verify(migrated_conn, entry_id, ran_tools={"x"})
        migrated_conn.rollback()

    def test_a_second_verify_of_a_failed_entry_raises(self, migrated_conn, run_id) -> None:
        entry_id = add(migrated_conn, run_id, tool_entry("x"))
        assert check(migrated_conn, entry_id).verified is False
        with pytest.raises(LedgerError):
            ledger.verify(migrated_conn, entry_id, ran_tools={"x"})  # now the tool "ran": still no second chance
        migrated_conn.rollback()
        (stored,) = ledger.entries_for_run(migrated_conn, run_id)
        assert stored.verified is False

    def test_verifying_an_unknown_entry_raises(self, migrated_conn) -> None:
        with pytest.raises(LedgerError):
            ledger.verify(migrated_conn, 987654)
        migrated_conn.rollback()

    def test_verify_does_not_commit(self, migrated_conn, run_id) -> None:
        entry_id = add(migrated_conn, run_id, tool_entry("x"))
        ledger.verify(migrated_conn, entry_id, ran_tools={"x"})
        migrated_conn.rollback()
        (stored,) = ledger.entries_for_run(migrated_conn, run_id)
        assert stored.verified is False and stored.verification is None


# ============================================================================== entries_for_run


class TestEntriesForRun:
    def test_order_is_insertion_order_and_other_runs_are_excluded(self, migrated_conn, run_id, other_run_id) -> None:
        ids = [add(migrated_conn, run_id, tool_entry(f"t{i}")) for i in range(3)]
        add(migrated_conn, other_run_id, tool_entry("elsewhere"))
        ids.append(add(migrated_conn, run_id, critique()))
        assert [e.id for e in ledger.entries_for_run(migrated_conn, run_id)] == ids

    def test_verified_only_returns_only_passed_entries(self, migrated_conn, run_id) -> None:
        passed = add(migrated_conn, run_id, tool_entry("good"))
        failed = add(migrated_conn, run_id, tool_entry("bad"))
        pending = add(migrated_conn, run_id, tool_entry("good"))
        check(migrated_conn, passed, frozenset({"good"}))
        check(migrated_conn, failed, frozenset({"good"}))
        assert [e.id for e in ledger.entries_for_run(migrated_conn, run_id, verified_only=True)] == [passed]
        assert [e.id for e in ledger.entries_for_run(migrated_conn, run_id)] == [passed, failed, pending]

    def test_an_empty_run_gives_an_empty_list(self, migrated_conn, run_id) -> None:
        assert ledger.entries_for_run(migrated_conn, run_id) == []
        assert ledger.entries_for_run(migrated_conn, run_id, verified_only=True) == []
