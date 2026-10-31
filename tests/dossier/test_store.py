"""`bioagents.dossier.store`: the checks that happen before any SQL runs (no database needed).

Argument validation has to come first, so a bad `limit` or an unknown `kind` can never reach the
database as text (project rule 4). The fake connection records every statement, so these tests can
assert that nothing was executed at all.
"""
from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

import pytest

from bioagents.dossier.store import MAX_FINDINGS_LIMIT, finding_dict, findings_for_gene, resolve_gene
from tests.retrieval.helpers import FakeConnection

APOE = "HGNC:613"


def gene_row(hgnc_id: str = APOE, symbol: str = "APOE", rank: int = 0, **kw: Any) -> dict[str, Any]:
    row = {
        "hgnc_id": hgnc_id, "symbol": symbol, "ensembl_id": "ENSG00000130203",
        "uniprot_id": "P02649", "name": "apolipoprotein E", "aliases": ["ApoE"], "match_rank": rank,
    }
    row.update(kw)
    return row


# ------------------------------------------------------------------------------------ resolve_gene

@pytest.mark.parametrize("term", ["", None, 0, 1, b"APOE", ["APOE"], "APOE\x00"])
def test_unusable_term_resolves_to_none_without_querying(term: Any) -> None:
    conn = FakeConnection(lambda sql, params: [gene_row()])
    assert resolve_gene(conn, term) is None
    assert conn.statements == []


def test_no_match_returns_none() -> None:
    conn = FakeConnection(lambda sql, params: [])
    assert resolve_gene(conn, "NOTAGENE") is None


def test_single_match_drops_the_rank_helper_column() -> None:
    conn = FakeConnection(lambda sql, params: [gene_row()])
    gene = resolve_gene(conn, APOE)
    assert gene is not None
    assert "match_rank" not in gene
    assert gene["symbol"] == "APOE"


def test_better_ranked_match_wins_over_an_alias_match() -> None:
    """A term that is one gene's symbol and another gene's alias resolves to the symbol owner."""
    rows = [gene_row(rank=2), gene_row("HGNC:9999", "OTHER", rank=3)]
    conn = FakeConnection(lambda sql, params: rows)
    gene = resolve_gene(conn, "APOE")
    assert gene is not None
    assert gene["hgnc_id"] == APOE


def test_two_genes_at_the_same_rank_are_treated_as_unknown() -> None:
    """Guessing would attach the evidence to the wrong gene, so an ambiguous alias resolves to None."""
    rows = [gene_row(rank=3), gene_row("HGNC:9999", "OTHER", rank=3)]
    conn = FakeConnection(lambda sql, params: rows)
    assert resolve_gene(conn, "tau") is None


def test_resolve_passes_the_term_as_a_parameter() -> None:
    conn = FakeConnection(lambda sql, params: [gene_row()])
    resolve_gene(conn, "ApoE")
    (_, params), = conn.executed
    assert params == {"term": "ApoE"}


# ------------------------------------------------------------------------------- findings_for_gene

@pytest.mark.parametrize("limit", [0, -1, MAX_FINDINGS_LIMIT + 1, True, False, 1.5, "5", None])
def test_bad_limit_raises_before_any_query(limit: Any) -> None:
    conn = FakeConnection(lambda sql, params: [])
    with pytest.raises(ValueError, match="limit must be an integer"):
        findings_for_gene(conn, APOE, limit=limit)
    assert conn.statements == []


@pytest.mark.parametrize("limit", [1, 200, MAX_FINDINGS_LIMIT])
def test_limit_boundaries_are_accepted(limit: int) -> None:
    conn = FakeConnection(lambda sql, params: [])
    assert findings_for_gene(conn, APOE, limit=limit) == []


@pytest.mark.parametrize("kinds", [[], ("structure", "nonsense"), ["LITERATURE_CLAIM"], [None], ["", "structure"]])
def test_bad_kinds_raise_before_any_query(kinds: Any) -> None:
    conn = FakeConnection(lambda sql, params: [])
    with pytest.raises(ValueError, match="kinds must be"):
        findings_for_gene(conn, APOE, kinds=kinds)
    assert conn.statements == []


def test_a_bare_string_is_not_a_kinds_filter() -> None:
    """A string is iterable, so without this guard "structure" would become ['s','t','r',...]."""
    conn = FakeConnection(lambda sql, params: [])
    with pytest.raises(ValueError, match="must be a sequence of values, not a string"):
        findings_for_gene(conn, APOE, kinds="structure")
    assert conn.statements == []


@pytest.mark.parametrize("tiers", [[], ["opinion"], ["Literature"], "literature"])
def test_bad_tiers_raise_before_any_query(tiers: Any) -> None:
    conn = FakeConnection(lambda sql, params: [])
    with pytest.raises(ValueError):
        findings_for_gene(conn, APOE, tiers=tiers)
    assert conn.statements == []


def test_no_filters_means_no_filter_clauses() -> None:
    conn = FakeConnection(lambda sql, params: [])
    findings_for_gene(conn, APOE)
    (sql, params), = conn.executed
    assert "kind = ANY" not in sql
    assert "evidence_tier = ANY" not in sql
    assert params == {"hgnc_id": APOE, "limit": 200}
    assert "ORDER BY id DESC" in sql  # newest first


def test_filters_are_passed_as_parameters_not_inlined() -> None:
    conn = FakeConnection(lambda sql, params: [])
    findings_for_gene(conn, APOE, kinds=["structure"], tiers=["computational_prediction"], limit=7)
    (sql, params), = conn.executed
    assert "kind = ANY(%(kinds)s::text[])" in sql
    assert "evidence_tier = ANY(%(tiers)s::text[])" in sql
    assert params == {
        "hgnc_id": APOE, "limit": 7, "kinds": ["structure"], "tiers": ["computational_prediction"],
    }


# ---------------------------------------------------------------------------------- finding_dict

def test_finding_dict_makes_uuid_and_timestamp_json_safe() -> None:
    import uuid

    run_id = uuid.uuid4()
    moment = datetime(2026, 10, 31, 12, 0, tzinfo=UTC)
    out = finding_dict({"id": 1, "run_id": run_id, "created_at": moment, "statement": "s"})
    assert out["run_id"] == str(run_id)
    assert out["created_at"] == moment.isoformat()
    assert out["statement"] == "s"


def test_finding_dict_tolerates_a_missing_timestamp() -> None:
    out = finding_dict({"run_id": "abc", "created_at": None})
    assert out["created_at"] is None
    assert out["run_id"] == "abc"


def test_finding_dict_copies_rather_than_mutating_the_row() -> None:
    row = {"run_id": "abc", "created_at": None}
    finding_dict(row)
    assert row == {"run_id": "abc", "created_at": None}
