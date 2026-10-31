"""python -m bioagents.dossier APOE: print a gene's findings and graph as JSON."""
from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable, Sequence
from typing import Any

import psycopg

from bioagents.db import connect
from bioagents.dossier.graph import gene_graph
from bioagents.dossier.store import findings_for_gene, resolve_gene


def main(argv: Sequence[str] | None = None, conn_factory: Callable[[], Any] = connect) -> int:
    """Print the dossier of one gene to stdout; return 0, or 1 if the gene is unknown or the database fails."""
    parser = argparse.ArgumentParser(prog="python -m bioagents.dossier", description=__doc__)
    parser.add_argument("gene", help="gene symbol, HGNC ID, Ensembl ID or alias")
    args = parser.parse_args(argv)
    try:
        with conn_factory() as conn:
            gene = resolve_gene(conn, args.gene)
            if gene is None:
                sys.stderr.write(f"unknown gene: {args.gene}\n")
                return 1
            output = {
                "gene": gene,
                "findings": findings_for_gene(conn, gene["hgnc_id"]),
                "graph": gene_graph(conn, gene["hgnc_id"]).model_dump(),
            }
    except psycopg.Error as exc:  # the type only: a driver message can contain the DSN
        sys.stderr.write(f"database error: {type(exc).__name__}\n")
        return 1
    sys.stdout.write(json.dumps(output, indent=2, default=str) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
