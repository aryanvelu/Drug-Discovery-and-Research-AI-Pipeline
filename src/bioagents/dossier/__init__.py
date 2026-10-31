"""The gene dossier: append-only findings and the per-gene evidence graph (docs/CONTRACT.md section 12.5)."""
from __future__ import annotations

from bioagents.dossier.graph import GeneGraph, GraphEdge, GraphNode, gene_graph, trace_edge
from bioagents.dossier.store import findings_for_gene, insert_edges, insert_finding, resolve_gene
from bioagents.dossier.tools import make_dossier_lookup_tool

__all__ = [
    "GeneGraph",
    "GraphEdge",
    "GraphNode",
    "findings_for_gene",
    "gene_graph",
    "insert_edges",
    "insert_finding",
    "make_dossier_lookup_tool",
    "resolve_gene",
    "trace_edge",
]
