"""`dossier_lookup` against a real Postgres: the read-only promise is enforced by the server.

A fake connection can only show that `read_only = True` was set; only Postgres can show that the
setting actually refuses writes. Each test gets its own throw-away database (docs/CONTRACT.md 12.7).
"""
from __future__ import annotations

import os
from typing import Any

import psycopg
import pytest
from psycopg import errors

from bioagents.db import connect
from bioagents.dossier.tools import make_dossier_lookup_tool
from bioagents.tools import ToolContext, ToolRegistry
from tests.dossier.helpers import (
    APOE,
    new_chunk,
    new_citation,
    new_document,
    new_run,
    raw_finding,
    write_back_chunk,
)

pytestmark = [
    pytest.mark.db,
    pytest.mark.skipif(os.environ.get("RUN_DB_TESTS") != "1", reason="set RUN_DB_TESTS=1 to run Postgres tests"),
]

STATEMENT = "APOE is expressed in astrocytes."


@pytest.fixture
def committed(migrated_conn: psycopg.Connection[Any], temp_db_dsn: str) -> dict[str, Any]:
    """Two committed APOE findings, so a second connection can read them."""
    conn = migrated_conn
    run_id = new_run(conn)
    document_id = new_document(conn)
    chunk_id = new_chunk(conn, document_id)
    citation_id = new_citation(conn, run_id, document_id, chunk_id=chunk_id, claim=STATEMENT)
    first = raw_finding(conn, run_id=run_id, statement=STATEMENT, citation_ids=[citation_id])
    write_back = write_back_chunk(conn, evidence_tier="database", text="APOE expression is high in cortex.")
    second = raw_finding(
        conn, run_id=run_id, kind="expression_result", evidence_tier="database",
        statement="APOE expression is high in cortex.", chunk_id=write_back,
    )
    conn.commit()
    return {"dsn": temp_db_dsn, "ids": [first, second]}


def lookup(dsn: str, **args: Any) -> Any:
    registry = ToolRegistry()
    registry.register(make_dossier_lookup_tool(lambda: connect(dsn=dsn)))
    return registry.execute("dossier_lookup", args, ToolContext(run_id="run-1"))


def test_lookup_reads_real_findings_newest_first(committed: dict[str, Any]) -> None:
    result = lookup(committed["dsn"], gene="APOE")
    assert result.ok is True
    assert result.data["hgnc_id"] == APOE
    assert [f["finding_id"] for f in result.data["findings"]] == list(reversed(committed["ids"]))
    assert {f["evidence_tier"] for f in result.data["findings"]} == {"literature", "database"}


def test_lookup_accepts_a_symbol_an_alias_and_an_hgnc_id(committed: dict[str, Any]) -> None:
    for term in ("APOE", "ApoE", APOE, "ENSG00000130203"):
        assert lookup(committed["dsn"], gene=term).data["hgnc_id"] == APOE


def test_lookup_of_a_gene_with_nothing_stored_is_empty_not_an_error(committed: dict[str, Any]) -> None:
    result = lookup(committed["dsn"], gene="TREM2")
    assert result.ok is True
    assert result.data["findings"] == []


def test_unknown_gene_is_an_error_not_an_empty_dossier(committed: dict[str, Any]) -> None:
    result = lookup(committed["dsn"], gene="NOTAGENE")
    assert result.ok is False
    assert result.content == "ValueError: gene not found"


def test_the_read_only_connection_really_refuses_writes(committed: dict[str, Any]) -> None:
    """The same `read_only = True` the tool sets; Postgres, not our code, blocks the INSERT."""
    conn = connect(dsn=committed["dsn"])
    try:
        conn.rollback()
        conn.read_only = True
        with pytest.raises(errors.ReadOnlySqlTransaction):
            conn.execute("INSERT INTO genes (hgnc_id, symbol, ensembl_id, name) "
                         "VALUES ('HGNC:99999', 'X', 'ENSG09999999', 'x')")
        conn.rollback()
        with pytest.raises(errors.ReadOnlySqlTransaction):
            conn.execute("UPDATE genes SET symbol = 'X' WHERE hgnc_id = %s", (APOE,))
    finally:
        conn.close()


def test_lookup_leaves_the_data_unchanged(committed: dict[str, Any]) -> None:
    lookup(committed["dsn"], gene="APOE")
    conn = connect(dsn=committed["dsn"])
    try:
        row = conn.execute("SELECT count(*) AS n FROM dossier_findings").fetchone()
        assert row["n"] == 2
    finally:
        conn.close()
