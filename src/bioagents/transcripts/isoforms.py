"""Isoform usage across GTEx tissues: fractions, dominant isoform, tau and entropy (contract 15.4).

Verified live 2026-11-03 (rule 10): `GET https://gtexportal.org/api/v2/expression/medianTranscriptExpression`
with `gencodeId=<versioned id of the dataset>&datasetId=gtex_v10&itemsPerPage=1000&page=<n>` returns
`{"data": [{"median", "transcriptId" (versioned ENST), "tissueSiteDetailId", "ontologyId", "datasetId",
"gencodeId", "geneSymbol", "unit": "TPM"}], "paging_info": {"numberOfPages", "page", "maxItemsPerPage",
"totalNumberOfItems"}}`. APP (ENSG00000142192.21 in gtex_v10): 918 rows = 17 transcripts x 54 tissues. An
unversioned id returns `data: []` with no error, so the versioned id always comes from `gtex_gencode_id`.

This is DESCRIPTIVE: GTEx publishes medians only, so no p-value is computed or claimed. The donors are
healthy post-mortem donors, so nothing here is evidence about a disease. Definitions:

* isoform fraction in a tissue = median TPM of the isoform / sum of the medians of all the gene's isoforms in
  that tissue (a ratio of medians, not a median of per-donor ratios);
* dominant isoform = the highest fraction (a tie names no dominant); a tissue where every isoform median is 0
  has no dominant isoform;
* tau (Yanai et al. 2005) per isoform over tissues on log2(TPM + 1): sum(1 - x_i / max) / (n - 1), 0 = same in
  every tissue, 1 = in one tissue only;
* Shannon entropy per isoform over tissues on TPM: -sum p_i log2 p_i with p_i = TPM_i / sum TPM, also divided by
  log2(n) (1 = even across tissues);
* brain switch: the isoform dominant in most brain tissues (`Brain_*`) differs from the one dominant in most
  other tissues.

Medians and dominant isoforms are `database` facts; tau and entropy are our computations
(`computational_prediction`, derived from database).
"""
from __future__ import annotations

import logging
import math
from collections import Counter
from typing import Any

from pydantic import BaseModel

from bioagents.genomics.cache import GenomicsHTTPClient
from bioagents.genomics.gtex import ATTRIBUTION, check_dataset_id
from bioagents.genomics.ids import GTEX_API_BASE, gtex_dataset_gencode_version, gtex_response_data

logger = logging.getLogger(__name__)

MEDIAN_TRANSCRIPT_URL = f"{GTEX_API_BASE}/expression/medianTranscriptExpression"
ITEMS_PER_PAGE = 1000
MAX_PAGES = 20  # 20,000 rows = 370 isoforms x 54 tissues; more means a wrong id, not a real gene
BRAIN_PREFIX = "brain_"
DONOR_NOTE = (
    "GTEx medians from healthy post-mortem donors: baseline isoform usage, descriptive only (no p-values), "
    "never evidence about a disease."
)
GTEX_LICENCE = "GTEx Portal open-access data (attribution required, no endorsement implied)"
GTEX_COMMERCIAL_USE_OK = True


class TissueIsoforms(BaseModel):
    """Isoform fractions in one tissue and its dominant isoform (database facts, ratios of medians)."""

    tissue: str
    brain: bool
    total_median_tpm: float
    dominant: str | None
    dominant_fraction: float | None
    tied: list[str] = []
    fractions: dict[str, float]


class IsoformSpecificity(BaseModel):
    """Tissue specificity of one isoform: tau and Shannon entropy (our computation)."""

    transcript_id: str
    max_median_tpm: float
    max_tissue: str | None
    tau: float | None
    entropy_bits: float | None
    entropy_normalised: float | None
    n_tissues_dominant: int


class BrainSwitch(BaseModel):
    """Whether the dominant isoform differs between brain and other tissues (None when undecidable)."""

    switch: bool | None
    brain_dominant: str | None
    brain_tissues_with_it: int
    brain_tissues_with_dominant: int
    other_dominant: str | None
    other_tissues_with_it: int
    other_tissues_with_dominant: int


class IsoformUsage(BaseModel):
    """GTEx isoform usage of one gene across tissues; `found=False` means "not found in this source"."""

    dataset_id: str
    gencode_version: str
    gencode_id: str
    gtex_symbol: str
    found: bool
    transcripts: list[str]
    tissues: list[str]
    missing_cells: int  # transcript-tissue pairs GTEx did not list (treated as 0 TPM)
    per_tissue: list[TissueIsoforms]
    per_isoform: list[IsoformSpecificity]
    brain_switch: BrainSwitch | None
    donors: str = DONOR_NOTE
    attribution: str = ATTRIBUTION


def median_transcript_rows(http: GenomicsHTTPClient, gencode_id: str, dataset_id: str) -> list[dict[str, Any]]:
    """Every (transcript, tissue, median TPM) row GTEx lists for one versioned GENCODE gene id, all pages."""
    check_dataset_id(dataset_id)
    if "." not in gencode_id or not gencode_id.upper().startswith("ENSG"):
        raise ValueError("gencode_id must be the versioned GENCODE id of this dataset, e.g. ENSG00000142192.21")
    rows: list[dict[str, Any]] = []
    for page in range(MAX_PAGES):
        payload = http.get_json(
            MEDIAN_TRANSCRIPT_URL,
            {"gencodeId": gencode_id, "datasetId": dataset_id, "itemsPerPage": ITEMS_PER_PAGE, "page": page},
        )
        rows.extend(gtex_response_data(payload))
        pages = payload.get("paging_info", {}).get("numberOfPages") if isinstance(payload, dict) else None
        if not isinstance(pages, int) or page + 1 >= pages:
            return rows
    raise ValueError(f"GTEx listed more than {MAX_PAGES} pages of transcripts for {gencode_id}; refusing to guess")


def _matrix(rows: list[dict[str, Any]]) -> tuple[dict[tuple[str, str], float], list[str], list[str], str]:
    """(transcript, tissue) -> median TPM, the sorted transcripts and tissues, and GTEx's own symbol."""
    values: dict[tuple[str, str], float] = {}
    symbol = ""
    for row in rows:
        median, transcript, tissue = row.get("median"), row.get("transcriptId"), row.get("tissueSiteDetailId")
        if isinstance(median, bool) or not isinstance(median, (int, float)) or not math.isfinite(median):
            continue
        if not isinstance(transcript, str) or not isinstance(tissue, str):
            continue
        values[(transcript, tissue)] = max(0.0, float(median))
        if not symbol and isinstance(row.get("geneSymbol"), str):
            symbol = row["geneSymbol"]
    transcripts = sorted({t for t, _ in values})
    tissues = sorted({s for _, s in values})
    return values, transcripts, tissues, symbol


def _tissue_view(tissue: str, transcripts: list[str], values: dict[tuple[str, str], float]) -> TissueIsoforms:
    """Fractions and the dominant isoform in one tissue."""
    tpm = {t: values.get((t, tissue), 0.0) for t in transcripts}
    total = sum(tpm.values())
    brain = tissue.lower().startswith(BRAIN_PREFIX)
    if total <= 0:
        return TissueIsoforms(tissue=tissue, brain=brain, total_median_tpm=0.0, dominant=None,
                              dominant_fraction=None, fractions={})
    fractions = {t: round(v / total, 4) for t, v in tpm.items()}
    top = max(tpm.values())
    leaders = [t for t, v in tpm.items() if v == top]
    dominant = leaders[0] if len(leaders) == 1 else None
    return TissueIsoforms(
        tissue=tissue, brain=brain, total_median_tpm=round(total, 3), dominant=dominant,
        dominant_fraction=round(top / total, 4), tied=leaders if dominant is None else [], fractions=fractions,
    )


def tau(values: list[float]) -> float | None:
    """Yanai's tissue-specificity index on log2(TPM + 1); None for fewer than 2 tissues or all zero."""
    logs = [math.log2(v + 1.0) for v in values]
    top = max(logs, default=0.0)
    if len(logs) < 2 or top <= 0:
        return None
    return sum(1.0 - x / top for x in logs) / (len(logs) - 1)


def shannon_entropy(values: list[float]) -> tuple[float | None, float | None]:
    """(entropy in bits, entropy / log2(n)) of TPM across tissues; (None, None) when all zero."""
    total = sum(values)
    if total <= 0 or not values:
        return None, None
    h = -sum((v / total) * math.log2(v / total) for v in values if v > 0)
    return h, (h / math.log2(len(values)) if len(values) > 1 else None)


def _specificity(
    transcript: str, tissues: list[str], values: dict[tuple[str, str], float], per_tissue: list[TissueIsoforms]
) -> IsoformSpecificity:
    """Tau, entropy and peak tissue of one isoform."""
    series = [values.get((transcript, s), 0.0) for s in tissues]
    top = max(series, default=0.0)
    h, h_norm = shannon_entropy(series)
    t = tau(series)
    return IsoformSpecificity(
        transcript_id=transcript,
        max_median_tpm=round(top, 3),
        max_tissue=tissues[series.index(top)] if top > 0 else None,
        tau=round(t, 4) if t is not None else None,
        entropy_bits=round(h, 4) if h is not None else None,
        entropy_normalised=round(h_norm, 4) if h_norm is not None else None,
        n_tissues_dominant=sum(1 for view in per_tissue if view.dominant == transcript),
    )


def brain_switch(per_tissue: list[TissueIsoforms]) -> BrainSwitch | None:
    """Compare the isoform dominant in most brain tissues with the one dominant in most other tissues."""
    brain = Counter(v.dominant for v in per_tissue if v.brain and v.dominant)
    other = Counter(v.dominant for v in per_tissue if not v.brain and v.dominant)
    if not brain and not other:
        return None
    brain_top = _mode(brain)
    other_top = _mode(other)
    decided = brain_top is not None and other_top is not None
    return BrainSwitch(
        switch=(brain_top != other_top) if decided else None,
        brain_dominant=brain_top,
        brain_tissues_with_it=brain.get(brain_top, 0) if brain_top else 0,
        brain_tissues_with_dominant=sum(brain.values()),
        other_dominant=other_top,
        other_tissues_with_it=other.get(other_top, 0) if other_top else 0,
        other_tissues_with_dominant=sum(other.values()),
    )


def _mode(counts: Counter[str]) -> str | None:
    """The single most common item; None when empty or when two items tie for first."""
    ranked = counts.most_common(2)
    if not ranked or (len(ranked) == 2 and ranked[0][1] == ranked[1][1]):
        return None
    return ranked[0][0]


def isoform_usage(http: GenomicsHTTPClient, gencode_id: str, dataset_id: str) -> IsoformUsage:
    """Isoform fractions, dominant isoform per tissue, tau, entropy and the brain switch for one gene."""
    version = gtex_dataset_gencode_version(dataset_id)
    values, transcripts, tissues, symbol = _matrix(median_transcript_rows(http, gencode_id, dataset_id))
    per_tissue = [_tissue_view(s, transcripts, values) for s in tissues]
    per_isoform = [_specificity(t, tissues, values, per_tissue) for t in transcripts]
    per_isoform.sort(key=lambda item: (-item.n_tissues_dominant, -item.max_median_tpm, item.transcript_id))
    return IsoformUsage(
        dataset_id=dataset_id,
        gencode_version=version,
        gencode_id=gencode_id,
        gtex_symbol=symbol,
        found=bool(values),
        transcripts=transcripts,
        tissues=tissues,
        missing_cells=len(transcripts) * len(tissues) - len(values),
        per_tissue=per_tissue,
        per_isoform=per_isoform,
        brain_switch=brain_switch(per_tissue),
    )
