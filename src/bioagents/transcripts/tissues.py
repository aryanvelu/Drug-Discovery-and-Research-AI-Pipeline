"""GTEx gene-level tissue ranking with the dominant isoform per tissue (contract 17.3, piece 5.9).

Inputs are two GTEx reads that already exist: `genomics.gtex.median_gene_expression` (gene-level median TPM per
tissue) and 15.4's `transcripts.isoforms.isoform_usage` (median transcript TPM per tissue), both for the
versioned GENCODE id of the dataset (`genomics.ids.gtex_gencode_id`, so GTEx's own symbol, e.g. `GBA` for HGNC's
`GBA1`, never matters).

This is DESCRIPTIVE. GTEx publishes medians from healthy post-mortem donors, so nothing here is a p-value and
nothing is evidence about a disease. Tiers:

* `database`: each tissue's median TPM, its dominant isoform and the dominant isoform's fraction (a ratio of
  GTEx medians, as in 15.4).
* `computational_prediction` (derived from database): the rank (competition ranking: tied medians share a rank,
  the next rank skips), each tissue's median as a fraction of the highest tissue median, the gene-level tau
  across tissues (Yanai 2005, on log2(TPM + 1), the same definition as 15.4) and the ranks of the brain tissues.
"""
from __future__ import annotations

import logging

from pydantic import BaseModel

from bioagents.genomics.gtex import GtexExpression
from bioagents.transcripts.isoforms import BRAIN_PREFIX, IsoformUsage, tau

logger = logging.getLogger(__name__)

RANKING_METHOD = (
    "tissues sorted by GTEx median gene TPM, highest first; competition ranking (tied medians share a rank and "
    "the next rank skips); fraction_of_top = tissue median / highest tissue median; tau (Yanai 2005) on "
    "log2(TPM + 1) across all listed tissues, 0 = same in every tissue, 1 = one tissue only"
)


class RankedTissue(BaseModel):
    """One tissue in the ranking: GTEx median (database) beside our rank and ratio (computed)."""

    rank: int
    tissue: str
    brain: bool
    median_tpm: float
    fraction_of_top: float | None
    dominant_isoform: str | None = None
    dominant_fraction: float | None = None
    dominant_tied: list[str] = []


class TissueRanking(BaseModel):
    """A gene's GTEx tissues ranked by median TPM; `found=False` means "not found in this source"."""

    dataset_id: str
    gencode_version: str
    gencode_id: str
    gtex_symbol: str
    found: bool
    tissues: list[RankedTissue]
    tau: float | None
    brain_ranks: dict[str, int]
    isoforms_found: bool
    tissues_without_isoform_data: list[str]


def _is_brain(tissue: str) -> bool:
    """GTEx brain tissues are the `Brain_*` ids (read from the API, never hard-coded)."""
    return tissue.lower().startswith(BRAIN_PREFIX)


def competition_ranks(values: list[float]) -> list[int]:
    """Ranks of already descending-sorted values, ties sharing a rank: [5, 3, 3, 1] -> [1, 2, 2, 4]."""
    ranks: list[int] = []
    for index, value in enumerate(values):
        ranks.append(ranks[-1] if index and value == values[index - 1] else index + 1)
    return ranks


def rank_tissues(expression: GtexExpression, usage: IsoformUsage | None) -> TissueRanking:
    """Rank the gene's tissues by GTEx median TPM and attach the dominant isoform of each tissue (pure)."""
    medians: dict[str, float] = {}
    for item in expression.tissues:
        # One median per tissue is expected; a repeated tissue id is kept once at its first value.
        medians.setdefault(item.tissue_site_detail_id, max(0.0, float(item.median)))
    ordered = sorted(medians.items(), key=lambda kv: (-kv[1], kv[0]))
    top = ordered[0][1] if ordered else 0.0
    ranks = competition_ranks([value for _, value in ordered])
    by_tissue = {view.tissue: view for view in usage.per_tissue} if usage is not None and usage.found else {}
    rows: list[RankedTissue] = []
    for rank, (tissue, median) in zip(ranks, ordered, strict=True):
        view = by_tissue.get(tissue)
        rows.append(RankedTissue(
            rank=rank, tissue=tissue, brain=_is_brain(tissue), median_tpm=round(median, 3),
            fraction_of_top=round(median / top, 4) if top > 0 else None,
            dominant_isoform=view.dominant if view else None,
            dominant_fraction=view.dominant_fraction if view else None,
            dominant_tied=list(view.tied) if view else [],
        ))
    gene_tau = tau([value for _, value in ordered])
    return TissueRanking(
        dataset_id=expression.dataset_id,
        gencode_version=expression.gencode_version,
        gencode_id=expression.gencode_id,
        gtex_symbol=expression.gtex_symbol or (usage.gtex_symbol if usage is not None else ""),
        found=bool(rows),
        tissues=rows,
        tau=round(gene_tau, 4) if gene_tau is not None else None,
        brain_ranks={row.tissue: row.rank for row in rows if row.brain},
        isoforms_found=bool(by_tissue),
        tissues_without_isoform_data=[row.tissue for row in rows if row.tissue not in by_tissue] if by_tissue else [],
    )
