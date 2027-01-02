"""Command line: python -m bioagents.ingest --gene APOE [--max-results 10], --query "..." or --gene-set.

Prints one report per ingest as JSON.
"""
from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence

import psycopg

from bioagents.config import MAX_RESULTS_CAP, Settings, load_settings
from bioagents.db import connect
from bioagents.ingest.genes import NEURODEGENERATION_GENES, ingest_gene_set
from bioagents.ingest.pipeline import IngestReport, ingest_gene, ingest_query
from bioagents.literature import NCBIClient
from bioagents.llm.errors import LLMAuthError
from bioagents.retrieval.embedder import make_embedder

# Papers per gene or query unless the operator asks for more, the same default `ingest_query` has. The ceiling
# is MAX_RESULTS_CAP: a whole-corpus sweep is asked for, never the accident of leaving the flag off.
DEFAULT_MAX_RESULTS = 10


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m bioagents.ingest", description="Ingest PubMed papers.")
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument("--gene", help="gene symbol or HGNC id from the genes table")
    target.add_argument("--query", help="PubMed query")
    target.add_argument(
        "--gene-set",
        action="store_true",
        help=f"ingest every gene of the neurodegeneration set ({len(NEURODEGENERATION_GENES)} genes, in order)",
    )
    parser.add_argument(
        "--max-results",
        type=int,
        default=DEFAULT_MAX_RESULTS,
        choices=range(1, MAX_RESULTS_CAP + 1),
        metavar=f"1..{MAX_RESULTS_CAP}",
        help="papers per gene or query (default: %(default)s)",
    )
    return parser


def _run(args: argparse.Namespace, settings: Settings) -> list[IngestReport]:
    key = settings.ncbi_api_key.get_secret_value() if settings.ncbi_api_key else None
    embedder = make_embedder(settings)  # Settings.embedder decides: local bge or OpenAI
    papers, year = args.max_results, settings.min_pub_year
    with NCBIClient(settings.ncbi_email or "", api_key=key) as ncbi:
        conn = connect(settings)
        try:
            if args.gene:
                return [ingest_gene(conn, ncbi, embedder, args.gene, max_results=papers, min_year=year)]
            if args.query:
                return [ingest_query(conn, ncbi, embedder, args.query, max_results=papers, min_year=year)]
            return ingest_gene_set(conn, ncbi, embedder, max_results=papers, min_year=year)
        finally:
            conn.close()


def main(argv: Sequence[str] | None = None) -> int:
    """Run the ingest and print each report as JSON; returns 0 if nothing failed, 1 otherwise."""
    args = _parser().parse_args(argv)
    settings = load_settings()
    try:
        reports = _run(args, settings)
    except psycopg.Error as exc:  # the driver's message can name the connection details
        sys.stderr.write(f"database error ({type(exc).__name__})\n")
        return 1
    except (ValueError, LLMAuthError) as exc:
        sys.stderr.write(f"{exc}\n")
        return 1
    for report in reports:
        sys.stdout.write(report.model_dump_json(indent=2) + "\n")
    return 1 if any(report.failures for report in reports) else 0


if __name__ == "__main__":
    sys.exit(main())
