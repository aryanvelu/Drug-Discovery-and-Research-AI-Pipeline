"""Command line: python -m bioagents.ingest --gene APOE [--max-results 10], or --query "..."; prints the report."""
from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence

import psycopg

from bioagents.config import Settings, load_settings
from bioagents.db import connect
from bioagents.ingest.pipeline import MAX_RESULTS_CAP, IngestReport, ingest_gene, ingest_query
from bioagents.literature import NCBIClient
from bioagents.llm.errors import LLMAuthError
from bioagents.retrieval.embedder import OpenAIEmbedder


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m bioagents.ingest", description="Ingest PubMed papers.")
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument("--gene", help="gene symbol or HGNC id from the genes table")
    target.add_argument("--query", help="PubMed query")
    parser.add_argument(
        "--max-results", type=int, default=MAX_RESULTS_CAP, choices=range(1, MAX_RESULTS_CAP + 1), metavar="1..10"
    )
    return parser


def _run(args: argparse.Namespace, settings: Settings) -> IngestReport:
    key = settings.ncbi_api_key.get_secret_value() if settings.ncbi_api_key else None
    embedder_key = settings.openai_api_key.get_secret_value() if settings.openai_api_key else None
    embedder = OpenAIEmbedder(api_key=embedder_key, model=settings.embedding_model, dim=settings.embedding_dim)
    with NCBIClient(settings.ncbi_email or "", api_key=key) as ncbi:
        conn = connect(settings)
        try:
            if args.gene:
                return ingest_gene(conn, ncbi, embedder, args.gene, max_results=args.max_results)
            return ingest_query(conn, ncbi, embedder, args.query, max_results=args.max_results)
        finally:
            conn.close()


def main(argv: Sequence[str] | None = None) -> int:
    """Run one ingest and print its report as JSON; returns 0 if nothing failed, 1 otherwise."""
    args = _parser().parse_args(argv)
    settings = load_settings()
    try:
        report = _run(args, settings)
    except psycopg.Error as exc:  # the driver's message can name the connection details
        sys.stderr.write(f"database error ({type(exc).__name__})\n")
        return 1
    except (ValueError, LLMAuthError) as exc:
        sys.stderr.write(f"{exc}\n")
        return 1
    sys.stdout.write(report.model_dump_json(indent=2) + "\n")
    return 1 if report.failures else 0


if __name__ == "__main__":
    sys.exit(main())
