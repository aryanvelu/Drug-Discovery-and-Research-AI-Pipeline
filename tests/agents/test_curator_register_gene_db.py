"""Gene registration against a real Postgres (docs/CONTRACT.md 18.43.4, piece 8.5).

The fake-backed tests (test_curator_register_gene.py) pin the logic; these pin what only Postgres can show:
the real `INSERT ... ON CONFLICT DO NOTHING` against migration 0002's UNIQUE keys, that an existing row is
never rewritten (its `xmin` system column is unchanged, which an UPDATE to identical values would still
change), and that `dossier_lookup` resolves a newly registered gene. Each test gets its own throw-away
database; skipped unless RUN_DB_TESTS=1. No network or API key.
"""
from __future__ import annotations

import os
from typing import Any

import psycopg
import pytest

from bioagents.agents.claims import Finding, Provenance
from bioagents.agents.curator import VerifiedGene, curate
from bioagents.db import connect
from bioagents.dossier.tools import make_dossier_lookup_tool
from bioagents.steplog import MemorySink, StepLogger
from bioagents.tools import ToolContext, ToolRegistry
from tests.agents.gene_registry_fakes import GBA1, GBA1_ENSEMBL, MYH7, MYH7_DOC, MYH7_ENSEMBL, hgnc_for
from tests.dossier.helpers import APOE, new_run

pytestmark = [
    pytest.mark.db,
    pytest.mark.skipif(os.environ.get("RUN_DB_TESTS") != "1", reason="set RUN_DB_TESTS=1 to run Postgres tests"),
]

PROVENANCE = Provenance(source="fake-agent", tool_version="0", parameters={}, timestamp="2026-11-07T00:00:00Z")
UNKNOWN = "HGNC:99999"


def myh7(**overrides: Any) -> VerifiedGene:
    values: dict[str, Any] = {
        "source": "hgnc", "hgnc_id": MYH7, "symbol": "MYH7", "ensembl_id": MYH7_ENSEMBL,
        "uniprot_ids": ["P12883"],
    }
    values.update(overrides)
    return VerifiedGene(**values)


@pytest.fixture
def setup(migrated_conn: psycopg.Connection[Any]) -> dict[str, Any]:
    run_id = new_run(migrated_conn)
    migrated_conn.commit()
    sink = MemorySink()
    return {"conn": migrated_conn, "run_id": run_id, "sink": sink, "logger": StepLogger(run_id, [sink])}


def finding(setup: dict[str, Any], hgnc_id: str = MYH7, statement: str = "MYH7 is listed in the record.") -> Finding:
    return Finding(hgnc_id=hgnc_id, kind="other", evidence_tier="database", statement=statement, payload={},
                   source_agent="fake-agent", run_id=setup["run_id"], provenance=PROVENANCE)


def run_curate(setup: dict[str, Any], findings: list[Finding], genes: Any, embedder: Any) -> Any:
    return curate(setup["conn"], embedder, findings, genes=genes, step_logger=setup["logger"])


def gene_row(conn: psycopg.Connection[Any], hgnc_id: str) -> dict[str, Any] | None:
    row = conn.execute(
        "SELECT xmin::text AS xmin, hgnc_id, symbol, ensembl_id, uniprot_id, name, aliases "
        "FROM genes WHERE hgnc_id = %s", (hgnc_id,)
    ).fetchone()
    conn.rollback()
    return row


def gene_count(conn: psycopg.Connection[Any]) -> int:
    row = conn.execute("SELECT count(*) AS n FROM genes").fetchone()
    conn.rollback()
    return int(row["n"])


def register_steps(setup: dict[str, Any]) -> list[Any]:
    return [r for r in setup["sink"].records if (r.kind, r.name) == ("guard", "register_gene")]


def test_myh7_is_inserted_its_finding_filed_and_dossier_lookup_resolves_it(
        setup: dict[str, Any], fake_embedder: Any, temp_db_dsn: str) -> None:
    conn = setup["conn"]
    findings = [finding(setup), finding(setup, statement="MYH7 second database fact.")]
    result = run_curate(setup, findings, {MYH7: myh7(ensembl_id=f"{MYH7_ENSEMBL}.13")}, fake_embedder)

    assert result.rejected == [] and len(result.accepted) == 2
    row = gene_row(conn, MYH7)
    assert row is not None
    del row["xmin"]
    assert row == {"hgnc_id": MYH7, "symbol": "MYH7", "ensembl_id": MYH7_ENSEMBL, "uniprot_id": "P12883",
                   "name": "", "aliases": []}  # symbol only (contract 18.45.1)
    assert len(register_steps(setup)) == 1

    registry = ToolRegistry()
    registry.register(make_dossier_lookup_tool(lambda: connect(dsn=temp_db_dsn)))
    for term in ("MYH7", MYH7, MYH7_ENSEMBL):  # no alias is stored, so none is looked up (18.45.1)
        looked = registry.execute("dossier_lookup", {"gene": term}, ToolContext(run_id="run-1"))
        assert looked.ok is True, (term, looked)
        assert looked.data["hgnc_id"] == MYH7
        assert sorted(f["finding_id"] for f in looked.data["findings"]) == sorted(result.accepted)


def test_an_existing_row_is_never_rewritten(setup: dict[str, Any], fake_embedder: Any) -> None:
    conn = setup["conn"]
    before = gene_row(conn, APOE)
    changed = VerifiedGene(source="hgnc", hgnc_id=APOE, symbol="APOE2", ensembl_id="ENSG00000130203",
                           uniprot_ids=["Q99999"], name="changed")
    result = run_curate(setup, [finding(setup, APOE, "APOE is listed in the record.")], {APOE: changed},
                        fake_embedder)

    assert gene_row(conn, APOE) == before  # xmin included: not even a no-op UPDATE happened
    assert len(result.accepted) == 1
    (step,) = register_steps(setup)
    assert step.output == {"outcome": "already present", "reason": None}


def test_gba1_is_already_seeded_and_stays_gba1(setup: dict[str, Any], fake_embedder: Any) -> None:
    conn = setup["conn"]
    before = gene_row(conn, GBA1)
    gene = VerifiedGene(source="hgnc", hgnc_id=GBA1, symbol="GBA1", ensembl_id=GBA1_ENSEMBL, uniprot_ids=["P04062"])
    result = run_curate(setup, [finding(setup, GBA1, "GBA1 is listed in the record.")], {GBA1: gene}, fake_embedder)
    assert len(result.accepted) == 1
    assert gene_row(conn, GBA1) == before and before is not None and before["symbol"] == "GBA1"


@pytest.mark.parametrize(("symbol", "ensembl", "expected"), [
    ("APOE", "ENSG00000999999", f"symbol APOE already belongs to {APOE} in the gene table"),
    ("NEWGENE1", "ENSG00000130203", f"Ensembl id ENSG00000130203 already belongs to {APOE} in the gene table"),
])
def test_a_key_held_by_another_row_is_refused_naming_that_row(setup: dict[str, Any], fake_embedder: Any,
                                                              symbol: str, ensembl: str, expected: str) -> None:
    conn = setup["conn"]
    count = gene_count(conn)
    gene = VerifiedGene(source="hgnc", hgnc_id=UNKNOWN, symbol=symbol, ensembl_id=ensembl)
    result = run_curate(setup, [finding(setup, UNKNOWN, "A database fact.")], {UNKNOWN: gene}, fake_embedder)

    assert result.accepted == []
    assert result.rejected[0][1] == f"unknown gene: {UNKNOWN} (not registered: {expected})"
    assert gene_count(conn) == count and gene_row(conn, UNKNOWN) is None


def test_an_identity_for_another_id_inserts_nothing(setup: dict[str, Any], fake_embedder: Any) -> None:
    conn = setup["conn"]
    count = gene_count(conn)
    result = run_curate(setup, [finding(setup, APOE, "APOE is listed in the record.")], {APOE: myh7()},
                        fake_embedder)
    assert result.rejected[0][1].endswith(f"the identity supplied is for {MYH7}, not {APOE})")
    assert gene_count(conn) == count and gene_row(conn, MYH7) is None


def test_no_identity_refuses_and_inserts_nothing(setup: dict[str, Any], fake_embedder: Any) -> None:
    conn = setup["conn"]
    count = gene_count(conn)
    result = run_curate(setup, [finding(setup)], {}, fake_embedder)
    assert result.rejected[0][1] == (
        f"unknown gene: {MYH7} (not registered: no HGNC-verified identity was supplied for it)")
    assert gene_count(conn) == count


def test_the_registered_row_stores_no_aliases_even_when_hgnc_lists_some(
        setup: dict[str, Any], fake_embedder: Any) -> None:
    """Contract 18.45.1: HGNC's record for MYH7 lists CMH1 and MPD1; the stored row is symbol only."""
    from bioagents.cli import _hgnc_verified_gene

    gene = _hgnc_verified_gene(hgnc_for(MYH7_DOC), MYH7)
    assert isinstance(gene, VerifiedGene)
    run_curate(setup, [finding(setup)], {MYH7: gene}, fake_embedder)
    row = gene_row(setup["conn"], MYH7)
    assert row is not None and row["aliases"] == []


def test_a_gene_whose_only_finding_fails_content_inserts_no_row(setup: dict[str, Any], fake_embedder: Any) -> None:
    """Contract 18.45: nothing is registered when no finding of the gene could pass."""
    conn = setup["conn"]
    count = gene_count(conn)
    result = run_curate(setup, [finding(setup, statement="MYH7 is confirmed in the record.")], {MYH7: myh7()},
                        fake_embedder)
    assert result.rejected[0][1] == "database finding uses forbidden wording: 'confirmed'"
    assert gene_count(conn) == count and gene_row(conn, MYH7) is None
    (step,) = register_steps(setup)
    assert step.output["outcome"] == "skipped"


def test_several_uniprot_accessions_store_null(setup: dict[str, Any], fake_embedder: Any) -> None:
    run_curate(setup, [finding(setup)], {MYH7: myh7(uniprot_ids=["P12883", "Q14896"])}, fake_embedder)
    row = gene_row(setup["conn"], MYH7)
    assert row is not None and row["uniprot_id"] is None
