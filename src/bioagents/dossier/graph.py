"""The per-gene evidence graph, and tracing any edge back to its finding, citations and verbatim quotes."""
from __future__ import annotations

from typing import Any

from psycopg import Connection
from pydantic import BaseModel

from bioagents.dossier.store import FINDING_COLUMNS, finding_dict

MAX_DEPTH = 3

_NEIGHBOUR_EDGES_SQL = """
SELECT e.id, e.subject_type, e.subject_id, e.predicate, e.object_type, e.object_id, e.finding_id, f.evidence_tier
FROM graph_edges e JOIN dossier_findings f ON f.id = e.finding_id
WHERE (e.subject_type, e.subject_id) IN (SELECT * FROM unnest(%(types)s::text[], %(ids)s::text[]))
   OR (e.object_type, e.object_id) IN (SELECT * FROM unnest(%(types)s::text[], %(ids)s::text[]))
ORDER BY e.id
"""

_EDGE_SQL = """
SELECT id, subject_type, subject_id, predicate, object_type, object_id, finding_id, created_at
FROM graph_edges WHERE id = %(edge_id)s
"""

_CITATIONS_SQL = """
SELECT c.id AS citation_id, c.kind, c.claim, c.quote, c.quote_word_count, c.ref_number, c.run_id,
       c.chunk_id, ch.text AS chunk_text, ch.section AS chunk_section, ch.evidence_tier AS chunk_evidence_tier,
       d.id AS document_id, d.title, d.doi, d.pmid, d.pmcid, d.pub_year, d.journal, d.url
FROM citations c
JOIN documents d ON d.id = c.document_id
LEFT JOIN chunks ch ON ch.id = c.chunk_id
WHERE c.id = ANY(%(ids)s::bigint[])
"""

_CHUNK_SQL = "SELECT id, document_id, section, text, evidence_tier FROM chunks WHERE id = %(chunk_id)s"


class GraphNode(BaseModel):
    """One entity in the graph, such as a gene (HGNC ID) or a paper."""

    type: str
    id: str


class GraphEdge(BaseModel):
    """A relation between two nodes, with the finding that justifies it. `edge_id` is the input to trace_edge."""

    subject: GraphNode
    predicate: str
    object: GraphNode
    finding_id: int
    evidence_tier: str
    edge_id: int | None = None


class GeneGraph(BaseModel):
    """Everything reachable from a gene. `counts_by_tier` counts the edges in `edges` by tier (absent means 0)."""

    hgnc_id: str
    symbol: str
    nodes: list[GraphNode]
    edges: list[GraphEdge]
    counts_by_tier: dict[str, int]


def _edge_from_row(row: Any) -> GraphEdge:
    return GraphEdge(
        subject=GraphNode(type=row["subject_type"], id=row["subject_id"]),
        predicate=row["predicate"],
        object=GraphNode(type=row["object_type"], id=row["object_id"]),
        finding_id=row["finding_id"],
        evidence_tier=row["evidence_tier"],
        edge_id=row["id"],
    )


def _edges_touching(conn: Connection[Any], frontier: list[tuple[str, str]]) -> list[Any]:
    """Edges with a frontier node at either end; edges are followed in both directions."""
    params = {"types": [node[0] for node in frontier], "ids": [node[1] for node in frontier]}
    with conn.cursor() as cur:
        cur.execute(_NEIGHBOUR_EDGES_SQL, params)
        return cur.fetchall()


def gene_graph(conn: Connection[Any], hgnc_id: str, *, depth: int = 1) -> GeneGraph:
    """Walk the graph outward from a gene for `depth` hops (1..3); each node is expanded once, so cycles are safe."""
    if isinstance(depth, bool) or not isinstance(depth, int) or not 1 <= depth <= MAX_DEPTH:
        raise ValueError(f"depth must be an integer between 1 and {MAX_DEPTH}")
    with conn.cursor() as cur:
        cur.execute("SELECT hgnc_id, symbol FROM genes WHERE hgnc_id = %(hgnc_id)s", {"hgnc_id": hgnc_id})
        gene = cur.fetchone()
    if gene is None:
        raise ValueError(f"unknown gene: {hgnc_id}")

    start = ("gene", gene["hgnc_id"])
    seen: dict[tuple[str, str], None] = {start: None}  # insertion-ordered, so node order is reproducible
    edges: dict[int, GraphEdge] = {}
    frontier = [start]
    for _ in range(depth):
        if not frontier:
            break
        next_frontier: list[tuple[str, str]] = []
        for row in _edges_touching(conn, frontier):
            edges.setdefault(row["id"], _edge_from_row(row))
            for node in ((row["subject_type"], row["subject_id"]), (row["object_type"], row["object_id"])):
                if node not in seen:
                    seen[node] = None
                    next_frontier.append(node)
        frontier = next_frontier

    ordered = [edges[edge_id] for edge_id in sorted(edges)]
    counts: dict[str, int] = {}
    for edge in ordered:
        counts[edge.evidence_tier] = counts.get(edge.evidence_tier, 0) + 1
    return GeneGraph(
        hgnc_id=gene["hgnc_id"], symbol=gene["symbol"],
        nodes=[GraphNode(type=t, id=i) for t, i in seen],
        edges=ordered, counts_by_tier=counts,
    )


def _citation_dict(row: Any) -> dict[str, Any]:
    """A citation with its quote, the chunk it came from and its document record."""
    return {
        "citation_id": row["citation_id"],
        "kind": row["kind"],
        "claim": row["claim"],
        "quote": row["quote"],
        "quote_word_count": row["quote_word_count"],
        "ref_number": row["ref_number"],
        "run_id": str(row["run_id"]),
        "chunk_id": row["chunk_id"],
        "chunk_section": row["chunk_section"],
        "chunk_evidence_tier": row["chunk_evidence_tier"],
        "chunk_text": row["chunk_text"],  # included so a reader can check the quote against its source
        "document": {
            "document_id": row["document_id"],
            "title": row["title"],
            "doi": row["doi"],
            "pmid": row["pmid"],
            "pmcid": row["pmcid"],
            "pub_year": row["pub_year"],
            "journal": row["journal"],
            "url": row["url"],
        },
    }


def trace_edge(conn: Connection[Any], edge_id: int) -> dict[str, Any]:
    """Follow an edge to its finding, then to each citation's document and verbatim quote (ValueError if no such edge).

    Keys: `edge`, `finding`, `citations` (in the finding's order), `missing_citation_ids` (ids on the finding with
    no citation row any more; citation_ids has no foreign key) and `write_back_chunk` (non-literature findings).
    A citation of kind `metadata` has `quote` None: it points at the document record instead.
    """
    with conn.cursor() as cur:
        cur.execute(_EDGE_SQL, {"edge_id": edge_id})
        edge = cur.fetchone()
        if edge is None:
            raise ValueError("edge not found")
        cur.execute(f"SELECT {FINDING_COLUMNS} FROM dossier_findings WHERE id = %(id)s", {"id": edge["finding_id"]})
        finding = finding_dict(cur.fetchone())
        cur.execute(_CITATIONS_SQL, {"ids": finding["citation_ids"]})
        citations = {row["citation_id"]: _citation_dict(row) for row in cur.fetchall()}
        chunk = None
        if finding["chunk_id"] is not None:
            cur.execute(_CHUNK_SQL, {"chunk_id": finding["chunk_id"]})
            chunk = cur.fetchone()
    return {
        "edge": {
            "id": edge["id"],
            "subject": {"type": edge["subject_type"], "id": edge["subject_id"]},
            "predicate": edge["predicate"],
            "object": {"type": edge["object_type"], "id": edge["object_id"]},
            "created_at": edge["created_at"].isoformat(),
        },
        "finding": finding,
        "citations": [citations[cid] for cid in dict.fromkeys(finding["citation_ids"]) if cid in citations],
        "missing_citation_ids": [cid for cid in finding["citation_ids"] if cid not in citations],
        "write_back_chunk": dict(chunk) if chunk is not None else None,
    }
