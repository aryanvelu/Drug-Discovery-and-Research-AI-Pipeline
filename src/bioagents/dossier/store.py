"""Reads and low-level inserts for the dossier and gene tables. Only agents/curator.py may call the insert functions."""
from __future__ import annotations

import logging
from collections.abc import Sequence
from typing import Any, get_args

from psycopg import Connection
from psycopg.types.json import Jsonb

from bioagents.agents.claims import Edge, EvidenceTier, Finding, FindingKind

logger = logging.getLogger(__name__)

MAX_FINDINGS_LIMIT = 1000

FINDING_COLUMNS = (
    "id, hgnc_id, kind, evidence_tier, statement, payload, source_agent, run_id, "
    "provenance, citation_ids, chunk_id, created_at"
)

_RESOLVE_SQL = """
SELECT hgnc_id, symbol, ensembl_id, uniprot_id, name, aliases,
       CASE WHEN hgnc_id = %(term)s THEN 0
            WHEN ensembl_id = %(term)s THEN 1
            WHEN symbol = %(term)s THEN 2
            ELSE 3 END AS match_rank
FROM genes
WHERE hgnc_id = %(term)s OR ensembl_id = %(term)s OR symbol = %(term)s OR %(term)s::text = ANY(aliases)
ORDER BY match_rank, hgnc_id
"""


def resolve_gene(conn: Connection[Any], symbol_or_id: str) -> dict[str, Any] | None:
    """Find a gene by exact HGNC ID, Ensembl ID, symbol or alias; None if unknown or if an alias is ambiguous."""
    if not isinstance(symbol_or_id, str) or not symbol_or_id or "\x00" in symbol_or_id:
        return None
    with conn.cursor() as cur:
        cur.execute(_RESOLVE_SQL, {"term": symbol_or_id})
        rows = [dict(row) for row in cur.fetchall()]
    if not rows:
        return None
    best = [row for row in rows if row["match_rank"] == rows[0]["match_rank"]]
    if len(best) > 1:  # guessing between two genes would attach evidence to the wrong one
        logger.warning("gene term matches %d genes; treated as unknown", len(best))
        return None
    gene = best[0]
    del gene["match_rank"]
    return gene


def insert_gene(
    conn: Connection[Any],
    *,
    hgnc_id: str,
    symbol: str,
    ensembl_id: str,
    uniprot_id: str | None,
    name: str,
    aliases: Sequence[str],
) -> bool:
    """Insert one gene row in the caller's transaction (no commit); True if inserted, False if any key existed.

    Insert-only (contract 18.43.4): an existing row is never updated, whichever of hgnc_id, symbol or
    ensembl_id it shares, so the caller must check which gene now holds the HGNC id.
    """
    sql = (
        "INSERT INTO genes (hgnc_id, symbol, ensembl_id, uniprot_id, name, aliases) "
        "VALUES (%(hgnc_id)s, %(symbol)s, %(ensembl_id)s, %(uniprot_id)s, %(name)s, %(aliases)s::text[]) "
        "ON CONFLICT DO NOTHING RETURNING hgnc_id"
    )
    params = {
        "hgnc_id": hgnc_id, "symbol": symbol, "ensembl_id": ensembl_id,
        "uniprot_id": uniprot_id, "name": name, "aliases": list(aliases),
    }
    with conn.cursor() as cur:
        cur.execute(sql, params)
        return cur.fetchone() is not None


def insert_finding(conn: Connection[Any], finding: Finding, chunk_id: int | None) -> int:
    """Insert one finding row in the caller's transaction (no commit) and return its ID."""
    sql = (
        "INSERT INTO dossier_findings (hgnc_id, kind, evidence_tier, statement, payload, source_agent, "
        "run_id, provenance, citation_ids, chunk_id) "
        "VALUES (%s, %s, %s, %s, %s, %s, %s::uuid, %s, %s::bigint[], %s) RETURNING id"
    )
    params = (
        finding.hgnc_id, finding.kind, finding.evidence_tier, finding.statement, Jsonb(finding.payload),
        finding.source_agent, finding.run_id, Jsonb(finding.provenance.model_dump(mode="json")),
        list(finding.citation_ids), chunk_id,
    )
    with conn.cursor() as cur:
        cur.execute(sql, params)
        row = cur.fetchone()
    return int(row["id"])


def insert_edges(conn: Connection[Any], finding_id: int, edges: Sequence[Edge]) -> None:
    """Insert graph edges that all point at `finding_id`, in the caller's transaction (no commit)."""
    sql = (
        "INSERT INTO graph_edges (subject_type, subject_id, predicate, object_type, object_id, finding_id) "
        "VALUES (%s, %s, %s, %s, %s, %s)"
    )
    with conn.cursor() as cur:
        for edge in edges:
            cur.execute(
                sql,
                (edge.subject.type, edge.subject.id, edge.predicate, edge.object.type, edge.object.id, finding_id),
            )


def _check_filter(name: str, values: Sequence[str] | None, allowed: tuple[str, ...]) -> list[str] | None:
    """None means no filter; otherwise a non-empty sequence of allowed values."""
    if values is None:
        return None
    if isinstance(values, str):
        raise ValueError(f"{name} must be a sequence of values, not a string")
    chosen = list(values)
    if not chosen or not set(chosen) <= set(allowed):
        raise ValueError(f"{name} must be a non-empty subset of {sorted(allowed)}")
    return chosen


def finding_dict(row: Any) -> dict[str, Any]:
    """A finding row with its UUID and timestamp as strings, so it serialises to JSON."""
    out = dict(row)
    out["run_id"] = str(out["run_id"])
    created_at = out.get("created_at")
    out["created_at"] = created_at.isoformat() if hasattr(created_at, "isoformat") else created_at
    return out


def findings_for_gene(
    conn: Connection[Any],
    hgnc_id: str,
    *,
    kinds: Sequence[str] | None = None,
    tiers: Sequence[str] | None = None,
    limit: int = 200,
) -> list[dict[str, Any]]:
    """The gene's findings, newest first, optionally filtered by kind and evidence tier."""
    if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= MAX_FINDINGS_LIMIT:
        raise ValueError(f"limit must be an integer between 1 and {MAX_FINDINGS_LIMIT}")
    params: dict[str, Any] = {"hgnc_id": hgnc_id, "limit": limit}
    clauses = ["hgnc_id = %(hgnc_id)s"]
    chosen_kinds = _check_filter("kinds", kinds, get_args(FindingKind))
    if chosen_kinds is not None:
        clauses.append("kind = ANY(%(kinds)s::text[])")
        params["kinds"] = chosen_kinds
    chosen_tiers = _check_filter("tiers", tiers, get_args(EvidenceTier))
    if chosen_tiers is not None:
        clauses.append("evidence_tier = ANY(%(tiers)s::text[])")
        params["tiers"] = chosen_tiers
    sql = (
        f"SELECT {FINDING_COLUMNS} FROM dossier_findings WHERE {' AND '.join(clauses)} "
        "ORDER BY id DESC LIMIT %(limit)s"
    )
    with conn.cursor() as cur:
        cur.execute(sql, params)
        return [finding_dict(row) for row in cur.fetchall()]
