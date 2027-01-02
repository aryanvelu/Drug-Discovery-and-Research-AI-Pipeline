"""The neurodegeneration gene set this knowledge base is pre-built around, and a sweep that ingests it."""
from __future__ import annotations

import logging
from collections.abc import Sequence
from typing import Any

from psycopg import Connection

from bioagents.config import MIN_PUB_YEAR
from bioagents.ingest.pipeline import IngestReport, build_gene_query, ingest_gene, ingest_query
from bioagents.literature import NCBIClient
from bioagents.retrieval.embedder import Embedder
from bioagents.steplog import StepLogger

_log = logging.getLogger(__name__)

# Genes reported in the GWAS Catalog association sets for Alzheimer's disease (EFO_0000249), Parkinson's
# disease (MONDO_0005180), amyotrophic lateral sclerosis (MONDO_0004976) and Huntington's disease
# (MONDO_0007739) -- the mapped genes of the published meta-analyses those sets index, together with the
# Mendelian genes of the same four diseases -- plus this project's seven starter genes (APOE, TREM2, MAPT,
# APP, SNCA, LRRK2, GBA1, seeded by migration 0002). Assembled from the published association tables, not
# from a live Catalog download, so a symbol here is a research starting point and not a curated claim.
NEURODEGENERATION_GENES: tuple[str, ...] = (
    "ABCA1", "ABCA7", "ABI3", "ACE", "ADAM10", "ALS2", "ANXA11", "APH1B", "APOE", "APP",
    "ATP13A2", "ATXN2", "BIN1", "BLNK", "BST1", "C9orf72", "CASS4", "CCNF", "CD2AP", "CD33",
    "CHCHD10", "CLU", "CR1", "CTSB", "CTSH", "DCTN1", "DLG2", "DNAJC6", "ELOVL7", "EPHA1",
    "ERBB4", "FAN1", "FBXO7", "FERMT2", "FUS", "GAK", "GBA1", "GCH1", "GLT8D1", "GRN",
    "HLA-DRB1", "HNRNPA1", "HTT", "INPP5D", "INPP5F", "KIF5A", "LIG1", "LRRK2", "MAPT", "MATR3",
    "MCCC1", "MLH1", "MS4A6A", "MSH3", "NEK1", "NUCKS1", "OPTN", "PARK7", "PFN1", "PICALM",
    "PINK1", "PLA2G6", "PLCG2", "PMS1", "PMS2", "PRKN", "PSEN1", "PSEN2", "PTK2B", "RAB29",
    "RIT2", "RRM2B", "SARM1", "SCARB2", "SCIMP", "SETX", "SH3GL2", "SNCA", "SOD1", "SORL1",
    "SORT1", "SPG11", "SPI1", "SPPL2A", "SQSTM1", "STK39", "SYNJ1", "TARDBP", "TBK1", "TCERG1",
    "TIA1", "TMEM106B", "TMEM175", "TNIP1", "TREM2", "TUBA4A", "UBQLN2", "UNC13A", "VCP", "VPS13C",
    "VPS35",
)


def _ingest_one(
    conn: Connection[Any],
    ncbi: NCBIClient,
    embedder: Embedder,
    symbol: str,
    *,
    max_results: int,
    min_year: int,
    logger: StepLogger | None,
) -> IngestReport:
    """Ingest one gene: through its `genes` row when it has one (so its aliases search too), by symbol when not."""
    try:
        return ingest_gene(
            conn, ncbi, embedder, symbol, max_results=max_results, min_year=min_year, logger=logger
        )
    except ValueError:
        # Only the seven starter genes have a `genes` row, and a chunk is tagged with a gene only from that
        # table: an unregistered gene's papers are stored and searchable, but not filtered by gene id.
        _log.info("%s has no genes row; ingesting by symbol, so its chunks carry no gene tag", symbol)
        return ingest_query(
            conn,
            ncbi,
            embedder,
            build_gene_query(symbol),
            max_results=max_results,
            min_year=min_year,
            logger=logger,
        )


def ingest_gene_set(
    conn: Connection[Any],
    ncbi: NCBIClient,
    embedder: Embedder,
    symbols: Sequence[str] = NEURODEGENERATION_GENES,
    *,
    max_results: int = 10,
    min_year: int = MIN_PUB_YEAR,
    logger: StepLogger | None = None,
) -> list[IngestReport]:
    """Ingest `max_results` papers for each gene in `symbols`, in order; returns one report per gene.

    Papers already indexed are skipped by the pipeline, so re-running this costs searches and no embeddings.
    """
    reports: list[IngestReport] = []
    for position, symbol in enumerate(symbols, start=1):
        _log.info("ingesting gene %d of %d: %s", position, len(symbols), symbol)
        reports.append(
            _ingest_one(
                conn, ncbi, embedder, symbol, max_results=max_results, min_year=min_year, logger=logger
            )
        )
    return reports
