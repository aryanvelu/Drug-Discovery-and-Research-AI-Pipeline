"""Regression tests from review round 2 of agents/curator.py (contract 12.7).

Two rules of 12.7 were missing from `curate`:
1. a literature finding whose gene is not tagged on a cited chunk must be rejected, or a real quote about one gene
   could be filed as evidence about another, and nothing in the database would catch it;
2. the forbidden-word check matches word stems ("confirmed", "proven") and also covers the `database` tier, so a
   prediction or a curated value cannot be written as established fact.

The fake connection answers the queries `curate` makes, so these run without Postgres. A database test of the same
rules belongs with the dossier's `db` tests.
"""
from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import pytest

from bioagents.agents.claims import Edge, Entity, Finding, Provenance
from bioagents.config import EMBEDDING_DIM
from bioagents.agents.curator import curate
from bioagents.retrieval.embedder import FakeEmbedder

GENE = "HGNC:613"
OTHER_GENE = "HGNC:6893"
RUN_ID = "11111111-2222-3333-4444-555555555555"


class FakeCursor:
    """Answers only the statements `curate` issues, chosen by a fragment of their SQL."""

    def __init__(self, conn: FakeConnection) -> None:
        self._conn = conn
        self._rows: list[dict[str, Any]] = []

    def __enter__(self) -> FakeCursor:
        return self

    def __exit__(self, *exc: object) -> None:
        return None

    def execute(self, sql: str, params: Any = None) -> None:
        self._conn.executed.append(sql)
        self._rows = self._conn.answer(sql, params)

    def fetchall(self) -> list[dict[str, Any]]:
        return list(self._rows)

    def fetchone(self) -> dict[str, Any] | None:
        return self._rows[0] if self._rows else None


class FakeConnection:
    """A connection just able to carry `curate`: commit, transaction, cursor."""

    closed = False
    broken = False

    def __init__(self, *, cited_gene_ids: list[str] | None = None, cited_source: str = "pubmed") -> None:
        self.cited_gene_ids = cited_gene_ids if cited_gene_ids is not None else [GENE]
        self.cited_source = cited_source
        self.executed: list[str] = []
        self.commits = 0
        self.inserted_findings = 0

    def commit(self) -> None:
        self.commits += 1

    def rollback(self) -> None:
        return None

    @contextmanager
    def transaction(self) -> Iterator[FakeConnection]:
        yield self

    def cursor(self) -> FakeCursor:
        return FakeCursor(self)

    def answer(self, sql: str, params: Any) -> list[dict[str, Any]]:
        if "FROM genes" in sql and "match_rank" in sql:
            return [{
                "hgnc_id": GENE, "symbol": "APOE", "ensembl_id": "ENSG00000130203", "uniprot_id": "P02649",
                "name": "apolipoprotein E", "aliases": ["ApoE"], "match_rank": 0,
            }]
        if "FROM runs" in sql:
            return [{"found": 1}]
        if "FROM citations" in sql:
            return [{"id": 7, "evidence_tier": "literature", "gene_ids": self.cited_gene_ids, "source": self.cited_source}]
        if "FROM genes WHERE hgnc_id = ANY" in sql:
            return [{"hgnc_id": gene} for gene in sorted(set(params["ids"]))]
        if "FROM dossier_findings" in sql:
            return []  # never a duplicate
        if "INSERT INTO dossier_findings" in sql:
            self.inserted_findings += 1
            return [{"id": 42}]
        if "FROM documents WHERE source = 'agent'" in sql or "INSERT INTO documents" in sql:
            return [{"id": 5}]  # the gene's synthetic dossier document
        if "INSERT INTO chunks" in sql:
            return [{"id": 99}]
        if "pg_advisory_xact_lock" in sql or "INSERT INTO graph_edges" in sql:
            return []
        raise AssertionError(f"unexpected statement: {sql}")


def literature_finding(**overrides: Any) -> Finding:
    values: dict[str, Any] = {
        "hgnc_id": GENE, "kind": "literature_claim", "evidence_tier": "literature",
        "statement": "APOE4 carriers showed higher amyloid burden.", "citation_ids": [7],
        "source_agent": "literature_qa", "run_id": RUN_ID,
        "provenance": Provenance(source="literature_qa", tool_version="1", timestamp="2026-10-31T00:00:00Z"),
        **overrides,
    }
    return Finding.model_validate(values)


def prediction_finding(statement: str, tier: str = "computational_prediction") -> Finding:
    return Finding(
        hgnc_id=GENE, kind="other", evidence_tier=tier, statement=statement, source_agent="structure",
        run_id=RUN_ID,
        provenance=Provenance(source="structure", tool_version="1", timestamp="2026-10-31T00:00:00Z"),
    )


def run_curate(conn: FakeConnection, finding: Finding) -> tuple[list[int], str | None]:
    result = curate(conn, FakeEmbedder(EMBEDDING_DIM), [finding])
    reason = result.rejected[0][1] if result.rejected else None
    return result.accepted, reason


class TestGeneMustBeTaggedOnACitedChunk:
    def test_a_claim_filed_under_an_untagged_gene_is_rejected(self) -> None:
        # The quote is real and the citation belongs to this run, so the 0003 trigger would accept it.
        conn = FakeConnection(cited_gene_ids=[OTHER_GENE])
        accepted, reason = run_curate(conn, literature_finding())
        assert accepted == []
        assert reason is not None and GENE in reason and "tagged" in reason
        assert conn.inserted_findings == 0

    def test_a_metadata_only_citation_cannot_carry_a_gene_claim(self) -> None:
        # A metadata citation has no chunk, so nothing ties the evidence to a gene.
        conn = FakeConnection(cited_gene_ids=None)
        conn.cited_gene_ids = []
        accepted, reason = run_curate(conn, literature_finding())
        assert accepted == [] and reason is not None and "tagged" in reason

    def test_a_tagged_gene_is_still_accepted(self) -> None:
        conn = FakeConnection(cited_gene_ids=[OTHER_GENE, GENE])
        finding = literature_finding(
            edges=[Edge(subject=Entity(type="gene", id=GENE), predicate="mentioned_in",
                        object=Entity(type="paper", id="36000001"))]
        )
        accepted, reason = run_curate(conn, finding)
        assert reason is None and accepted == [42]
        assert conn.inserted_findings == 1

    def test_a_non_literature_finding_needs_no_gene_tag(self) -> None:
        # Its evidence is its own write-back chunk, which the curator tags itself.
        conn = FakeConnection(cited_gene_ids=[])
        accepted, reason = run_curate(conn, prediction_finding("Distance is 8.4 A (pLDDT 85)."))
        assert reason is None and accepted == [42]


class TestForbiddenWordingCoversStemsAndBothUnprovenTiers:
    @pytest.mark.parametrize("statement", [
        "AlphaFold confirmed the contact.",
        "The model proves the interaction.",
        "A proven interaction between the domains.",
        "Docking proved the pose.",
        "This proof rests on the predicted model.",
        "Validation of the predicted interface.",
        "This establishes the binding site.",
        "CONFIRMS the contact at 4 A.",
    ])
    def test_prediction_wording_is_rejected(self, statement: str) -> None:
        accepted, reason = run_curate(FakeConnection(), prediction_finding(statement))
        assert accepted == []
        assert reason is not None and "forbidden wording" in reason

    def test_database_tier_is_covered_too(self) -> None:
        finding = prediction_finding("ClinVar confirms the variant is pathogenic.", tier="database")
        accepted, reason = run_curate(FakeConnection(), finding)
        assert accepted == [] and reason is not None and "forbidden wording" in reason

    @pytest.mark.parametrize("statement", [
        "The predicted distance is consistent with the paper.",
        "Improvised wording about provenance and proofreading.",
    ])
    def test_ordinary_wording_still_passes(self, statement: str) -> None:
        # "provenance" and "proofreading" only contain the stems; the word boundary must keep them out.
        accepted, reason = run_curate(FakeConnection(), prediction_finding(statement))
        assert reason is None and accepted == [42]

    def test_a_literature_finding_may_say_confirmed(self) -> None:
        # Published evidence is allowed to report a confirmation; the rule is about our own output.
        conn = FakeConnection(cited_gene_ids=[GENE])
        accepted, reason = run_curate(conn, literature_finding(statement="The authors confirmed the association."))
        assert reason is None and accepted == [42]
