"""`gene_graph` and `trace_edge` against a real Postgres (docs/CONTRACT.md section 12.5).

The graph walk and the trace are pure SQL, so only a database can show that depth 1-3 expands the
right nodes, that a cycle terminates, and that any edge leads back to its finding, its citations, their
verbatim quotes and the document record. Each test gets its own throw-away database (12.7).
"""
from __future__ import annotations

import os
from typing import Any

import psycopg
import pytest

from bioagents.dossier.graph import gene_graph, trace_edge
from tests.dossier.helpers import (
    APOE,
    SNCA,
    TREM2,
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
QUOTE = "expressed in astrocytes"
CHUNK_TEXT = "APOE is expressed in astrocytes throughout the human cortex."
PAPER = "31234567"
DISEASE = "alzheimers_disease"


@pytest.fixture
def graph(migrated_conn: psycopg.Connection[Any]) -> dict[str, Any]:
    """A four-edge graph around APOE that contains a cycle.

        gene:APOE  --mentioned_in-->  paper:PAPER        (e1, literature)
        paper:PAPER --studies-->      disease:alzheimers (e2, database)
        disease:alzheimers --linked_to--> gene:SNCA      (e3, database)
        gene:SNCA  --mentioned_in-->  paper:PAPER        (e4, database)

    SNCA is reachable both through the paper (2 hops) and through the disease (3 hops), so the walk
    has to cope with a node it can reach twice.
    """
    conn = migrated_conn
    run_id = new_run(conn)
    document_id = new_document(conn, pmid=PAPER, doi="10.1000/apoe.astro", url=f"https://pubmed.ncbi.nlm.nih.gov/{PAPER}/")
    chunk_id = new_chunk(conn, document_id, text=CHUNK_TEXT)
    citation_id = new_citation(conn, run_id, document_id, chunk_id=chunk_id, claim=STATEMENT, quote=QUOTE)

    f1 = raw_finding(conn, run_id=run_id, statement=STATEMENT, citation_ids=[citation_id])
    e1 = raw_edge(conn, f1, ("gene", APOE), "mentioned_in", ("paper", PAPER))

    apoe_chunk = write_back_chunk(conn, evidence_tier="database", text="APOE is studied in Alzheimer cohorts.")
    f2 = raw_finding(
        conn, run_id=run_id, kind="other", evidence_tier="database",
        statement="APOE is studied in Alzheimer cohorts.", chunk_id=apoe_chunk,
    )
    e2 = raw_edge(conn, f2, ("paper", PAPER), "studies", ("disease", DISEASE))

    snca_chunk_a = write_back_chunk(
        conn, evidence_tier="database", hgnc_id=SNCA, symbol="SNCA",
        text="SNCA is linked to Alzheimer co-pathology.", chunk_index=0,
    )
    f3 = raw_finding(
        conn, run_id=run_id, hgnc_id=SNCA, kind="other", evidence_tier="database",
        statement="SNCA is linked to Alzheimer co-pathology.", chunk_id=snca_chunk_a,
    )
    e3 = raw_edge(conn, f3, ("disease", DISEASE), "linked_to", ("gene", SNCA))

    snca_document = conn.execute(
        "SELECT document_id FROM chunks WHERE id = %s", (snca_chunk_a,)
    ).fetchone()["document_id"]
    snca_chunk_b = write_back_chunk(
        conn, evidence_tier="database", hgnc_id=SNCA, symbol="SNCA",
        text="SNCA is mentioned in the same paper.", document_id=snca_document, chunk_index=1,
    )
    f4 = raw_finding(
        conn, run_id=run_id, hgnc_id=SNCA, kind="other", evidence_tier="database",
        statement="SNCA is mentioned in the same paper.", chunk_id=snca_chunk_b,
    )
    e4 = raw_edge(conn, f4, ("gene", SNCA), "mentioned_in", ("paper", PAPER))

    return {
        "conn": conn, "run_id": run_id, "document_id": document_id, "chunk_id": chunk_id,
        "citation_id": citation_id, "findings": {"f1": f1, "f2": f2, "f3": f3, "f4": f4},
        "edges": {"e1": e1, "e2": e2, "e3": e3, "e4": e4},
        "write_back": {"f2": apoe_chunk, "f3": snca_chunk_a, "f4": snca_chunk_b},
    }


def nodes_of(result: Any) -> set[tuple[str, str]]:
    return {(node.type, node.id) for node in result.nodes}


def edge_ids(result: Any) -> list[int]:
    return [edge.edge_id for edge in result.edges]


# ------------------------------------------------------------------------------------- gene_graph

def test_depth_one_returns_only_the_genes_own_edges(graph: dict[str, Any]) -> None:
    result = gene_graph(graph["conn"], APOE, depth=1)
    assert result.hgnc_id == APOE
    assert result.symbol == "APOE"
    assert edge_ids(result) == [graph["edges"]["e1"]]
    assert nodes_of(result) == {("gene", APOE), ("paper", PAPER)}
    assert result.counts_by_tier == {"literature": 1}
    assert (result.nodes[0].type, result.nodes[0].id) == ("gene", APOE)  # the start node comes first


def test_depth_one_is_the_default(graph: dict[str, Any]) -> None:
    assert gene_graph(graph["conn"], APOE) == gene_graph(graph["conn"], APOE, depth=1)


def test_depth_two_follows_edges_in_both_directions(graph: dict[str, Any]) -> None:
    result = gene_graph(graph["conn"], APOE, depth=2)
    edges = graph["edges"]
    # e2 leaves the paper, e4 arrives at it: an edge is followed whichever end the frontier touches.
    assert edge_ids(result) == sorted([edges["e1"], edges["e2"], edges["e4"]])
    assert nodes_of(result) == {("gene", APOE), ("paper", PAPER), ("disease", DISEASE), ("gene", SNCA)}
    assert result.counts_by_tier == {"literature": 1, "database": 2}


def test_depth_three_reaches_the_whole_cycle_and_stops(graph: dict[str, Any]) -> None:
    result = gene_graph(graph["conn"], APOE, depth=3)
    assert edge_ids(result) == sorted(graph["edges"].values())
    assert nodes_of(result) == {("gene", APOE), ("paper", PAPER), ("disease", DISEASE), ("gene", SNCA)}
    assert result.counts_by_tier == {"literature": 1, "database": 3}


def test_each_node_is_listed_once_despite_the_cycle(graph: dict[str, Any]) -> None:
    result = gene_graph(graph["conn"], APOE, depth=3)
    keys = [(node.type, node.id) for node in result.nodes]
    assert len(keys) == len(set(keys))
    assert len(edge_ids(result)) == len(set(edge_ids(result)))


def test_counts_by_tier_omits_tiers_with_no_edges(graph: dict[str, Any]) -> None:
    result = gene_graph(graph["conn"], APOE, depth=3)
    assert "computational_prediction" not in result.counts_by_tier
    assert sum(result.counts_by_tier.values()) == len(result.edges)


def test_graph_from_the_other_end_of_the_cycle(graph: dict[str, Any]) -> None:
    result = gene_graph(graph["conn"], SNCA, depth=1)
    assert edge_ids(result) == sorted([graph["edges"]["e3"], graph["edges"]["e4"]])
    assert nodes_of(result) == {("gene", SNCA), ("disease", DISEASE), ("paper", PAPER)}


def test_known_gene_with_no_findings_gives_an_empty_graph(graph: dict[str, Any]) -> None:
    result = gene_graph(graph["conn"], TREM2, depth=3)
    assert [(n.type, n.id) for n in result.nodes] == [("gene", TREM2)]
    assert result.edges == []
    assert result.counts_by_tier == {}


def test_unknown_gene_raises(graph: dict[str, Any]) -> None:
    with pytest.raises(ValueError, match="unknown gene"):
        gene_graph(graph["conn"], "HGNC:999999")


def test_a_symbol_is_not_a_gene_id_here(graph: dict[str, Any]) -> None:
    """`gene_graph` takes the stable HGNC ID only; resolving a symbol is `resolve_gene`'s job."""
    with pytest.raises(ValueError, match="unknown gene"):
        gene_graph(graph["conn"], "APOE")


@pytest.mark.parametrize("depth", [0, -1, 4, 100, True, False, 1.5, "2", None])
def test_depth_out_of_range_raises(graph: dict[str, Any], depth: Any) -> None:
    with pytest.raises(ValueError, match="depth must be an integer between 1 and 3"):
        gene_graph(graph["conn"], APOE, depth=depth)


def test_bad_depth_is_checked_before_any_query(graph: dict[str, Any]) -> None:
    """An unknown gene and a bad depth together must complain about the depth: validation comes first."""
    with pytest.raises(ValueError, match="depth"):
        gene_graph(graph["conn"], "HGNC:999999", depth=9)


# ------------------------------------------------------------------------------------- trace_edge

def test_trace_edge_returns_the_finding_its_citation_quote_and_document(graph: dict[str, Any]) -> None:
    traced = trace_edge(graph["conn"], graph["edges"]["e1"])

    assert traced["edge"]["id"] == graph["edges"]["e1"]
    assert traced["edge"]["subject"] == {"type": "gene", "id": APOE}
    assert traced["edge"]["predicate"] == "mentioned_in"
    assert traced["edge"]["object"] == {"type": "paper", "id": PAPER}
    assert isinstance(traced["edge"]["created_at"], str)

    finding = traced["finding"]
    assert finding["id"] == graph["findings"]["f1"]
    assert finding["hgnc_id"] == APOE
    assert finding["kind"] == "literature_claim"
    assert finding["evidence_tier"] == "literature"
    assert finding["statement"] == STATEMENT
    assert finding["citation_ids"] == [graph["citation_id"]]
    assert finding["run_id"] == graph["run_id"]
    assert isinstance(finding["created_at"], str)

    assert traced["missing_citation_ids"] == []
    assert traced["write_back_chunk"] is None  # a literature finding never creates a chunk (12.1)

    (citation,) = traced["citations"]
    assert citation["citation_id"] == graph["citation_id"]
    assert citation["kind"] == "quote"
    assert citation["claim"] == STATEMENT
    assert citation["quote"] == QUOTE
    assert citation["quote_word_count"] == len(QUOTE.split())
    assert citation["run_id"] == graph["run_id"]
    assert citation["chunk_id"] == graph["chunk_id"]
    assert citation["chunk_section"] == "abstract"
    assert citation["chunk_evidence_tier"] == "literature"
    # The chunk text travels with the citation so a reader can check the quote against its source.
    assert citation["chunk_text"] == CHUNK_TEXT
    assert citation["quote"] in citation["chunk_text"]
    assert citation["document"] == {
        "document_id": graph["document_id"],
        "title": citation["document"]["title"],
        "doi": "10.1000/apoe.astro",
        "pmid": PAPER,
        "pmcid": None,
        "pub_year": 2023,
        "journal": "Journal of Dossier Tests",
        "url": f"https://pubmed.ncbi.nlm.nih.gov/{PAPER}/",
    }


def test_trace_edge_on_a_prediction_returns_its_write_back_chunk(graph: dict[str, Any]) -> None:
    traced = trace_edge(graph["conn"], graph["edges"]["e2"])
    assert traced["finding"]["evidence_tier"] == "database"
    assert traced["citations"] == []
    chunk = traced["write_back_chunk"]
    assert chunk is not None
    assert chunk["id"] == graph["write_back"]["f2"]
    assert chunk["evidence_tier"] == "database"
    assert chunk["text"] == traced["finding"]["statement"]


def test_trace_edge_keeps_the_findings_citation_order_and_drops_duplicates(
    graph: dict[str, Any]
) -> None:
    conn = graph["conn"]
    second = new_citation(
        conn, graph["run_id"], graph["document_id"], chunk_id=graph["chunk_id"],
        claim=STATEMENT, quote="astrocytes throughout the human cortex", ref_number=2,
    )
    ids = [second, graph["citation_id"], second]
    finding_id = raw_finding(conn, run_id=graph["run_id"], statement=STATEMENT, citation_ids=ids)
    edge_id = raw_edge(conn, finding_id, ("gene", APOE), "mentioned_in", ("paper", PAPER))

    traced = trace_edge(conn, edge_id)
    assert [c["citation_id"] for c in traced["citations"]] == [second, graph["citation_id"]]
    assert traced["missing_citation_ids"] == []


def test_trace_edge_reports_a_metadata_citation_without_a_quote(graph: dict[str, Any]) -> None:
    conn = graph["conn"]
    statement = "The paper was published in 2023."
    citation_id = new_citation(
        conn, graph["run_id"], graph["document_id"], kind="metadata", claim=statement, quote=None, ref_number=3,
    )
    finding_id = raw_finding(conn, run_id=graph["run_id"], statement=statement, citation_ids=[citation_id])
    edge_id = raw_edge(conn, finding_id, ("gene", APOE), "mentioned_in", ("paper", PAPER))

    (citation,) = trace_edge(conn, edge_id)["citations"]
    assert citation["kind"] == "metadata"
    assert citation["quote"] is None
    assert citation["chunk_id"] is None
    assert citation["chunk_text"] is None
    assert citation["document"]["pub_year"] == 2023


def test_trace_edge_with_an_unknown_edge_raises(graph: dict[str, Any]) -> None:
    with pytest.raises(ValueError, match="edge not found"):
        trace_edge(graph["conn"], 999_999)


def test_every_edge_in_the_graph_can_be_traced(graph: dict[str, Any]) -> None:
    """Rule 5 in graph form: no edge exists that cannot be led back to its evidence."""
    result = gene_graph(graph["conn"], APOE, depth=3)
    for edge in result.edges:
        traced = trace_edge(graph["conn"], edge.edge_id)
        assert traced["finding"]["id"] == edge.finding_id
        assert traced["finding"]["evidence_tier"] == edge.evidence_tier
        # literature means citations, anything else means a write-back chunk of its own tier
        if edge.evidence_tier == "literature":
            assert traced["citations"]
            assert traced["write_back_chunk"] is None
        else:
            assert traced["write_back_chunk"]["evidence_tier"] == edge.evidence_tier
