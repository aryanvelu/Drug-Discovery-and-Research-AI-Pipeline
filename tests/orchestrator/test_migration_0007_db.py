"""Migration 0007 (agent 19's evidence ledger) against a real Postgres. Skipped unless RUN_DB_TESTS=1.

Contract 19.3: `ledger_entries` is append-only. An entry is inserted unverified; the one allowed UPDATE sets
`verified` and `verification` once, from (false, null); nothing else may change, ever. These tests write raw
SQL so the trigger is tested on its own, without the Python layer that normally sits in front of it.
"""
from __future__ import annotations

import uuid
from pathlib import Path
from typing import Any

import psycopg
import pytest
from psycopg import errors, sql

from bioagents.db import applied_versions, apply_migrations, connect
from bioagents.db.migrate import DEFAULT_MIGRATIONS_DIR
from tests.db.helpers import count, insert_run
from tests.orchestrator.conftest import requires_db

pytestmark = requires_db

VERSION = "0007_ledger"
LATER_VERSIONS = sorted(p.stem for p in DEFAULT_MIGRATIONS_DIR.glob("*.sql") if p.stem > VERSION)


def insert_entry(conn: psycopg.Connection, run_id: str, /, **columns: Any) -> int:
    """Insert one row with raw SQL (defaults: an unverified computation) and return its id.

    `run_id` is positional-only, so `run_id=None` in `columns` overrides it (the NOT NULL case).
    """
    values: dict[str, Any] = {
        "run_id": uuid.UUID(run_id),
        "kind": "computation",
        "source_ref": "tool:ct_landscape_counts",
        "claim_text": "12 trials are recruiting.",
        "quote": None,
        "evidence_tier": "computational_prediction",
        "produced_by": "trials",
    }
    values.update(columns)
    names = list(values)
    query = sql.SQL("INSERT INTO ledger_entries ({}) VALUES ({}) RETURNING id").format(
        sql.SQL(", ").join(sql.Identifier(n) for n in names),
        sql.SQL(", ").join(sql.Placeholder() * len(names)),
    )
    return conn.execute(query, [values[n] for n in names]).fetchone()["id"]


def row(conn: psycopg.Connection, entry_id: int) -> dict[str, Any]:
    return conn.execute("SELECT * FROM ledger_entries WHERE id = %s", (entry_id,)).fetchone()


@pytest.fixture
def entry(migrated_conn: psycopg.Connection, run_id: str) -> int:
    """A committed, unverified entry."""
    entry_id = insert_entry(migrated_conn, run_id)
    migrated_conn.commit()
    return entry_id


def verify_raw(conn: psycopg.Connection, entry_id: int, verified: bool, verification: str) -> None:
    conn.execute("UPDATE ledger_entries SET verified = %s, verification = %s WHERE id = %s",
                 (verified, verification, entry_id))
    conn.commit()


# ============================================================================== insert


class TestInsert:
    def test_an_entry_arrives_unverified(self, migrated_conn: psycopg.Connection, entry: int) -> None:
        stored = row(migrated_conn, entry)
        assert stored["verified"] is False
        assert stored["verification"] is None
        assert list(stored["parent_ids"]) == []
        assert stored["created_at"] is not None

    def test_inserting_an_already_verified_entry_is_refused(self, migrated_conn, run_id) -> None:
        with pytest.raises(errors.RaiseException):
            insert_entry(migrated_conn, run_id, verified=True)
        migrated_conn.rollback()

    def test_inserting_with_a_verification_text_is_refused(self, migrated_conn, run_id) -> None:
        # verified stays false here: the failed-check form may not be pre-written either.
        with pytest.raises(errors.RaiseException):
            insert_entry(migrated_conn, run_id, verification="looked fine to me")
        migrated_conn.rollback()

    def test_inserting_verified_with_verification_is_refused(self, migrated_conn, run_id) -> None:
        with pytest.raises(errors.RaiseException):
            insert_entry(migrated_conn, run_id, verified=True, verification="ok")
        migrated_conn.rollback()

    @pytest.mark.parametrize("kind", ["claim", "Chunk_ref", "", "chunk_ref "])
    def test_kind_outside_the_four_is_refused(self, migrated_conn, run_id, kind) -> None:
        with pytest.raises(errors.CheckViolation):
            insert_entry(migrated_conn, run_id, kind=kind)
        migrated_conn.rollback()

    @pytest.mark.parametrize("kind", ["chunk_ref", "computation", "metadata", "critique"])
    def test_each_of_the_four_kinds_is_accepted(self, migrated_conn, run_id, kind) -> None:
        insert_entry(migrated_conn, run_id, kind=kind)
        migrated_conn.commit()

    @pytest.mark.parametrize("tier", ["peer_review", "Literature", "prediction", ""])
    def test_tier_outside_the_three_is_refused(self, migrated_conn, run_id, tier) -> None:
        with pytest.raises(errors.CheckViolation):
            insert_entry(migrated_conn, run_id, evidence_tier=tier)
        migrated_conn.rollback()

    @pytest.mark.parametrize("tier", ["literature", "database", "computational_prediction"])
    def test_each_of_the_three_tiers_is_accepted(self, migrated_conn, run_id, tier) -> None:
        insert_entry(migrated_conn, run_id, evidence_tier=tier)
        migrated_conn.commit()

    def test_run_id_must_reference_a_run(self, migrated_conn: psycopg.Connection) -> None:
        with pytest.raises(errors.ForeignKeyViolation):
            insert_entry(migrated_conn, str(uuid.uuid4()))
        migrated_conn.rollback()

    @pytest.mark.parametrize("column", ["run_id", "kind", "source_ref", "claim_text", "evidence_tier", "produced_by"])
    def test_required_columns_are_not_null(self, migrated_conn, run_id, column) -> None:
        with pytest.raises(errors.NotNullViolation):
            insert_entry(migrated_conn, run_id, **{column: None})
        migrated_conn.rollback()

    def test_a_run_that_holds_ledger_rows_cannot_be_deleted(self, migrated_conn, run_id, entry) -> None:
        with pytest.raises(errors.ForeignKeyViolation):
            migrated_conn.execute("DELETE FROM runs WHERE id = %s::uuid", (run_id,))
        migrated_conn.rollback()
        assert count(migrated_conn, "ledger_entries") == 1


# ============================================================================== delete / truncate


class TestNoRemoval:
    def test_delete_is_refused(self, migrated_conn: psycopg.Connection, entry: int) -> None:
        with pytest.raises(errors.RaiseException):
            migrated_conn.execute("DELETE FROM ledger_entries WHERE id = %s", (entry,))
        migrated_conn.rollback()
        assert count(migrated_conn, "ledger_entries") == 1

    def test_delete_of_a_verified_entry_is_refused(self, migrated_conn, entry) -> None:
        verify_raw(migrated_conn, entry, True, "checked")
        with pytest.raises(errors.RaiseException):
            migrated_conn.execute("DELETE FROM ledger_entries")
        migrated_conn.rollback()
        assert count(migrated_conn, "ledger_entries") == 1

    def test_truncate_is_refused(self, migrated_conn: psycopg.Connection, entry: int) -> None:
        with pytest.raises(errors.RaiseException):
            migrated_conn.execute("TRUNCATE ledger_entries")
        migrated_conn.rollback()
        assert count(migrated_conn, "ledger_entries") == 1

    def test_truncate_of_an_empty_table_is_refused_too(self, migrated_conn: psycopg.Connection) -> None:
        with pytest.raises(errors.RaiseException):
            migrated_conn.execute("TRUNCATE ledger_entries")
        migrated_conn.rollback()


# ============================================================================== update


# column -> SQL expression that changes it. run_id is handled separately (needs a second run).
MUTATIONS = {
    "claim_text": "'a different claim'",
    "quote": "'a new quote'",
    "evidence_tier": "'database'",
    "kind": "'critique'",
    "source_ref": "'tool:other_tool'",
    "produced_by": "'someone_else'",
    "parent_ids": "ARRAY[1]::bigint[]",
    "created_at": "created_at - interval '1 day'",
    "id": "id + 1000",
}


class TestUpdateOfContentIsRefused:
    @pytest.mark.parametrize("column", sorted(MUTATIONS))
    def test_on_an_unverified_row_even_alongside_a_valid_verification(self, migrated_conn, entry, column) -> None:
        # The verification part is valid; the extra change must still sink the whole UPDATE.
        statement = sql.SQL("UPDATE ledger_entries SET {} = " + MUTATIONS[column]
                            + ", verified = true, verification = 'ok' WHERE id = %s").format(sql.Identifier(column))
        with pytest.raises(errors.RaiseException):
            migrated_conn.execute(statement, (entry,))
        migrated_conn.rollback()
        stored = row(migrated_conn, entry)
        assert stored["verified"] is False and stored["verification"] is None

    @pytest.mark.parametrize("column", sorted(MUTATIONS))
    def test_on_an_unverified_row_alone(self, migrated_conn, entry, column) -> None:
        statement = sql.SQL("UPDATE ledger_entries SET {} = " + MUTATIONS[column] + " WHERE id = %s").format(
            sql.Identifier(column))
        with pytest.raises(errors.RaiseException):
            migrated_conn.execute(statement, (entry,))
        migrated_conn.rollback()

    @pytest.mark.parametrize("verified", [True, False])
    @pytest.mark.parametrize("column", sorted(MUTATIONS))
    def test_on_a_verified_row(self, migrated_conn, entry, column, verified) -> None:
        verify_raw(migrated_conn, entry, verified, "checked in code")
        statement = sql.SQL("UPDATE ledger_entries SET {} = " + MUTATIONS[column] + " WHERE id = %s").format(
            sql.Identifier(column))
        with pytest.raises(errors.RaiseException):
            migrated_conn.execute(statement, (entry,))
        migrated_conn.rollback()

    @pytest.mark.parametrize("already_verified", [None, True, False])
    def test_moving_an_entry_to_another_run(self, migrated_conn, run_id, other_run_id, already_verified) -> None:
        entry_id = insert_entry(migrated_conn, run_id)
        migrated_conn.commit()
        extra = ""
        if already_verified is None:
            extra = ", verified = true, verification = 'ok'"
        else:
            verify_raw(migrated_conn, entry_id, already_verified, "checked")
        with pytest.raises(errors.RaiseException):
            migrated_conn.execute(f"UPDATE ledger_entries SET run_id = %s::uuid{extra} WHERE id = %s",
                                  (other_run_id, entry_id))
        migrated_conn.rollback()
        assert str(row(migrated_conn, entry_id)["run_id"]) == run_id

    def test_a_no_op_update_is_refused(self, migrated_conn, entry) -> None:
        # Nothing changes, but it is not the verification step either (verification stays null).
        with pytest.raises(errors.RaiseException):
            migrated_conn.execute("UPDATE ledger_entries SET claim_text = claim_text WHERE id = %s", (entry,))
        migrated_conn.rollback()


class TestTheVerificationStep:
    @pytest.mark.parametrize("verified, text", [(True, "quote found verbatim in chunk 1"),
                                                (False, "quote failed against chunk 1: not_found")])
    def test_the_single_allowed_update_succeeds(self, migrated_conn, entry, verified, text) -> None:
        before = row(migrated_conn, entry)
        verify_raw(migrated_conn, entry, verified, text)
        after = row(migrated_conn, entry)
        assert after["verified"] is verified
        assert after["verification"] == text
        for column in ("id", "run_id", "kind", "source_ref", "claim_text", "quote", "evidence_tier",
                       "produced_by", "parent_ids", "created_at"):
            assert after[column] == before[column], column

    def test_verified_true_cannot_go_back_to_false(self, migrated_conn, entry) -> None:
        verify_raw(migrated_conn, entry, True, "passed")
        with pytest.raises(errors.RaiseException):
            migrated_conn.execute("UPDATE ledger_entries SET verified = false WHERE id = %s", (entry,))
        migrated_conn.rollback()
        assert row(migrated_conn, entry)["verified"] is True

    def test_a_passed_verification_text_cannot_be_rewritten(self, migrated_conn, entry) -> None:
        verify_raw(migrated_conn, entry, True, "passed")
        with pytest.raises(errors.RaiseException):
            migrated_conn.execute("UPDATE ledger_entries SET verification = 'passed, really' WHERE id = %s",
                                  (entry,))
        migrated_conn.rollback()

    def test_a_failed_verification_is_final(self, migrated_conn, entry) -> None:
        verify_raw(migrated_conn, entry, False, "tool x has no successful step in this run")
        with pytest.raises(errors.RaiseException):
            migrated_conn.execute(
                "UPDATE ledger_entries SET verified = true, verification = 'second try passed' WHERE id = %s",
                (entry,))
        migrated_conn.rollback()
        stored = row(migrated_conn, entry)
        assert stored["verified"] is False
        assert stored["verification"] == "tool x has no successful step in this run"

    def test_a_failed_verification_cannot_be_cleared_back_to_null(self, migrated_conn, entry) -> None:
        verify_raw(migrated_conn, entry, False, "failed")
        with pytest.raises(errors.RaiseException):
            migrated_conn.execute("UPDATE ledger_entries SET verification = NULL WHERE id = %s", (entry,))
        migrated_conn.rollback()

    @pytest.mark.parametrize("text", ["", "   ", "\t\n "])
    def test_a_blank_verification_is_refused(self, migrated_conn, entry, text) -> None:
        with pytest.raises(errors.RaiseException):
            migrated_conn.execute("UPDATE ledger_entries SET verified = true, verification = %s WHERE id = %s",
                                  (text, entry))
        migrated_conn.rollback()

    def test_verified_true_without_a_verification_is_refused(self, migrated_conn, entry) -> None:
        with pytest.raises(errors.RaiseException):
            migrated_conn.execute("UPDATE ledger_entries SET verified = true WHERE id = %s", (entry,))
        migrated_conn.rollback()
        assert row(migrated_conn, entry)["verified"] is False

    def test_verifying_one_row_leaves_its_neighbours_unverified(self, migrated_conn, run_id) -> None:
        first = insert_entry(migrated_conn, run_id)
        second = insert_entry(migrated_conn, run_id)
        migrated_conn.commit()
        verify_raw(migrated_conn, first, True, "passed")
        assert row(migrated_conn, second)["verified"] is False
        verify_raw(migrated_conn, second, False, "failed")
        assert row(migrated_conn, first)["verification"] == "passed"


# ============================================================================== schema and runner


class TestSchemaAndRunner:
    def test_the_migration_is_recorded(self, migrated_conn: psycopg.Connection) -> None:
        assert VERSION in applied_versions(migrated_conn)

    def test_the_run_id_index_exists(self, migrated_conn: psycopg.Connection) -> None:
        defs = {r["indexname"]: r["indexdef"] for r in migrated_conn.execute(
            "SELECT indexname, indexdef FROM pg_indexes WHERE tablename = 'ledger_entries'").fetchall()}
        assert "ledger_entries_run_id" in defs
        assert "(run_id)" in defs["ledger_entries_run_id"]

    def test_the_defaults_are_the_contracts(self, migrated_conn: psycopg.Connection) -> None:
        rows = migrated_conn.execute(
            "SELECT column_name, is_nullable, column_default, data_type FROM information_schema.columns "
            "WHERE table_name = 'ledger_entries'").fetchall()
        cols = {r["column_name"]: r for r in rows}
        assert set(cols) == {"id", "run_id", "kind", "source_ref", "claim_text", "quote", "evidence_tier",
                             "produced_by", "verified", "verification", "parent_ids", "created_at"}
        assert cols["run_id"]["data_type"] == "uuid"
        assert cols["id"]["data_type"] == "bigint"
        assert cols["parent_ids"]["data_type"] == "ARRAY"
        assert cols["quote"]["is_nullable"] == "YES"
        assert cols["verification"]["is_nullable"] == "YES"
        assert cols["verified"]["is_nullable"] == "NO"
        assert "false" in (cols["verified"]["column_default"] or "").lower()

    def test_applying_twice_changes_nothing(self, migrated_conn: psycopg.Connection) -> None:
        assert apply_migrations(migrated_conn) == []
        assert count(migrated_conn, "schema_migrations", "version = %s", (VERSION,)) == 1

    def test_a_database_with_rows_reapplies_cleanly(self, migrated_conn, entry) -> None:
        assert apply_migrations(migrated_conn) == []
        assert count(migrated_conn, "ledger_entries") == 1

    def test_upgrading_from_0006_applies_0007(self, temp_db_dsn: str, tmp_path: Path) -> None:
        directory = tmp_path / "upto_0006"
        directory.mkdir()
        for path in sorted(DEFAULT_MIGRATIONS_DIR.glob("*.sql")):
            if path.stem < VERSION:
                (directory / path.name).write_text(path.read_text(encoding="utf-8"), encoding="utf-8")
        conn = connect(dsn=temp_db_dsn)
        try:
            apply_migrations(conn, directory)
            assert VERSION not in applied_versions(conn)
            run = insert_run(conn)
            conn.commit()
            assert apply_migrations(conn) == [VERSION, *LATER_VERSIONS]
            entry_id = insert_entry(conn, run)
            conn.commit()
            assert row(conn, entry_id)["verified"] is False
        finally:
            conn.close()

    def test_the_older_append_only_tables_are_untouched(self, migrated_conn: psycopg.Connection) -> None:
        # 0007 reuses 0002's forbid_change() for TRUNCATE; it must not have redefined it.
        triggers = {r["tgname"] for r in migrated_conn.execute(
            "SELECT tgname FROM pg_trigger WHERE NOT tgisinternal").fetchall()}
        assert {"dossier_findings_append_only", "graph_edges_append_only", "citations_no_truncate",
                "ledger_entries_append_only", "ledger_entries_no_truncate"} <= triggers
