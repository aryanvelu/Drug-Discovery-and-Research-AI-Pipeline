"""The dossier is append-only: Postgres itself must refuse UPDATE, DELETE and TRUNCATE.

Migration 0002 puts a statement-level BEFORE UPDATE OR DELETE OR TRUNCATE trigger on
`dossier_findings` and `graph_edges` (docs/CONTRACT.md sections 12.1 and 12.5). Only a real database
can show this, so every test here runs in its own throw-away database (12.7).
"""
from __future__ import annotations

import os
from typing import Any

import psycopg
import pytest
from psycopg import errors

from tests.dossier.helpers import (
    APOE,
    count,
    must_fail,
    new_chunk,
    new_citation,
    new_document,
    new_run,
    raw_edge,
    raw_finding,
    write_back_chunk,
)

pytestmark = [
    pytest.mark.db,
    pytest.mark.skipif(os.environ.get("RUN_DB_TESTS") != "1", reason="set RUN_DB_TESTS=1 to run Postgres tests"),
]

STATEMENT = "APOE is expressed in astrocytes."
APPEND_ONLY = "is append-only"


@pytest.fixture
def stored(migrated_conn: psycopg.Connection[Any]) -> dict[str, Any]:
    """One literature finding with a citation behind it, and one edge pointing at it."""
    conn = migrated_conn
    run_id = new_run(conn)
    document_id = new_document(conn)
    chunk_id = new_chunk(conn, document_id)
    citation_id = new_citation(conn, run_id, document_id, chunk_id=chunk_id, claim=STATEMENT)
    finding_id = raw_finding(conn, run_id=run_id, citation_ids=[citation_id], statement=STATEMENT)
    edge_id = raw_edge(conn, finding_id, ("gene", APOE), "mentioned_in", ("paper", "12345"))
    return {
        "conn": conn, "run_id": run_id, "document_id": document_id, "chunk_id": chunk_id,
        "citation_id": citation_id, "finding_id": finding_id, "edge_id": edge_id,
    }


# ------------------------------------------------------------------------------- dossier_findings

def test_updating_a_finding_is_refused(stored: dict[str, Any]) -> None:
    conn = stored["conn"]
    with must_fail(conn, error=errors.RaiseException, message=APPEND_ONLY):
        conn.execute("UPDATE dossier_findings SET statement = 'rewritten' WHERE id = %s", (stored["finding_id"],))
    row = conn.execute("SELECT statement FROM dossier_findings WHERE id = %s", (stored["finding_id"],)).fetchone()
    assert row["statement"] == STATEMENT


def test_deleting_a_finding_is_refused(stored: dict[str, Any]) -> None:
    conn = stored["conn"]
    with must_fail(conn, error=errors.RaiseException, message=APPEND_ONLY):
        conn.execute("DELETE FROM dossier_findings WHERE id = %s", (stored["finding_id"],))
    assert count(conn, "dossier_findings") == 1


def test_truncating_findings_and_edges_together_is_refused(stored: dict[str, Any]) -> None:
    """Truncating both tables at once satisfies the foreign key, so only the trigger can refuse it."""
    conn = stored["conn"]
    with must_fail(conn, error=errors.RaiseException, message=APPEND_ONLY):
        conn.execute("TRUNCATE dossier_findings, graph_edges")
    assert count(conn, "dossier_findings") == 1
    assert count(conn, "graph_edges") == 1


def test_truncating_findings_alone_is_refused(stored: dict[str, Any]) -> None:
    conn = stored["conn"]
    with must_fail(conn):  # the foreign key from graph_edges may be reported before the trigger
        conn.execute("TRUNCATE dossier_findings")
    assert count(conn, "dossier_findings") == 1


def test_truncate_cascade_on_findings_is_refused(stored: dict[str, Any]) -> None:
    conn = stored["conn"]
    with must_fail(conn, error=errors.RaiseException, message=APPEND_ONLY):
        conn.execute("TRUNCATE dossier_findings CASCADE")
    assert count(conn, "dossier_findings") == 1
    assert count(conn, "graph_edges") == 1


def test_update_matching_no_row_is_still_refused(stored: dict[str, Any]) -> None:
    """The trigger is statement-level, so it fires even when the WHERE clause selects nothing."""
    conn = stored["conn"]
    with must_fail(conn, error=errors.RaiseException, message=APPEND_ONLY):
        conn.execute("UPDATE dossier_findings SET statement = 'x' WHERE id = -1")


def test_delete_matching_no_row_is_still_refused(stored: dict[str, Any]) -> None:
    conn = stored["conn"]
    with must_fail(conn, error=errors.RaiseException, message=APPEND_ONLY):
        conn.execute("DELETE FROM dossier_findings WHERE id = -1")


def test_deleting_the_run_cannot_take_the_finding_with_it(stored: dict[str, Any]) -> None:
    """`dossier_findings.run_id` has no cascade, so the evidence trail cannot be cut from the run side."""
    conn = stored["conn"]
    with must_fail(conn):
        conn.execute("DELETE FROM runs WHERE id = %s", (stored["run_id"],))
    assert count(conn, "dossier_findings") == 1


# ----------------------------------------------------------------------------------- graph_edges

def test_updating_an_edge_is_refused(stored: dict[str, Any]) -> None:
    conn = stored["conn"]
    with must_fail(conn, error=errors.RaiseException, message=APPEND_ONLY):
        conn.execute("UPDATE graph_edges SET predicate = 'rewritten' WHERE id = %s", (stored["edge_id"],))
    row = conn.execute("SELECT predicate FROM graph_edges WHERE id = %s", (stored["edge_id"],)).fetchone()
    assert row["predicate"] == "mentioned_in"


def test_deleting_an_edge_is_refused(stored: dict[str, Any]) -> None:
    conn = stored["conn"]
    with must_fail(conn, error=errors.RaiseException, message=APPEND_ONLY):
        conn.execute("DELETE FROM graph_edges WHERE id = %s", (stored["edge_id"],))
    assert count(conn, "graph_edges") == 1


def test_truncating_edges_is_refused(stored: dict[str, Any]) -> None:
    conn = stored["conn"]
    with must_fail(conn, error=errors.RaiseException, message="graph_edges is append-only"):
        conn.execute("TRUNCATE graph_edges")
    assert count(conn, "graph_edges") == 1


def test_edge_must_point_at_an_existing_finding(migrated_conn: psycopg.Connection[Any]) -> None:
    with must_fail(migrated_conn, error=errors.ForeignKeyViolation):
        raw_edge(migrated_conn, 999_999, ("gene", APOE), "mentioned_in", ("paper", "1"))


# ------------------------------------------------------------------------------------- citations

def test_truncating_citations_is_refused(stored: dict[str, Any]) -> None:
    """Migration 0003 extends the same guard to citations, which are a finding's evidence."""
    conn = stored["conn"]
    with must_fail(conn, error=errors.RaiseException, message="citations is append-only"):
        conn.execute("TRUNCATE citations")
    assert count(conn, "citations") == 1


# -------------------------------------------------------------------- appending is still allowed

def test_appending_more_findings_and_edges_works(stored: dict[str, Any]) -> None:
    conn = stored["conn"]
    chunk_id = write_back_chunk(conn, evidence_tier="database", text="A curated database statement.")
    second = raw_finding(
        conn, run_id=stored["run_id"], kind="expression_result", evidence_tier="database",
        statement="A curated database statement.", chunk_id=chunk_id,
    )
    raw_edge(conn, second, ("gene", APOE), "measured_in", ("dataset", "GTEx"))
    assert count(conn, "dossier_findings") == 2
    assert count(conn, "graph_edges") == 2
