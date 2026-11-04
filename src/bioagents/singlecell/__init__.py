"""Agent 9, round 1: single-cell discovery, licence gate, download, QC and cell-type expression (contract 15.5).

Data comes from CELLxGENE Discover per-dataset H5AD files (the Census cannot be installed on Python 3.14) and
the GTEx snRNA-seq pilot. Nothing is loaded unless its collection's licence is on the owner's allow-list.
"""
from __future__ import annotations

from bioagents.singlecell.catalogue import (
    ScDataset,
    catalogue_records,
    filter_datasets,
    find_datasets,
    get_dataset,
    make_cellxgene_client,
)
from bioagents.singlecell.celltype import (
    CellTypeExpression,
    GtexNucleusCellType,
    gene_by_celltype,
    gtex_single_nucleus_expression,
)
from bioagents.singlecell.download import DownloadRefused, download_h5ad, evict_lru
from bioagents.singlecell.licences import (
    APPROVED_COLLECTIONS,
    UNKNOWN_LICENCE,
    LicenceEntry,
    LicenceRefused,
    is_approved,
    licence_for,
    require_approved,
)
from bioagents.singlecell.load import LoadRefused, NotIntegerCounts, downsample_per_donor, load_slice
from bioagents.singlecell.qc import QCReport, qc_report
from bioagents.singlecell.tools import HandleStore, SingleCellSupport, make_singlecell_tools

__all__ = [
    "APPROVED_COLLECTIONS",
    "CellTypeExpression",
    "DownloadRefused",
    "GtexNucleusCellType",
    "HandleStore",
    "LicenceEntry",
    "LicenceRefused",
    "LoadRefused",
    "NotIntegerCounts",
    "QCReport",
    "ScDataset",
    "SingleCellSupport",
    "UNKNOWN_LICENCE",
    "catalogue_records",
    "download_h5ad",
    "downsample_per_donor",
    "evict_lru",
    "filter_datasets",
    "find_datasets",
    "gene_by_celltype",
    "get_dataset",
    "gtex_single_nucleus_expression",
    "is_approved",
    "licence_for",
    "load_slice",
    "make_cellxgene_client",
    "make_singlecell_tools",
    "qc_report",
    "require_approved",
]
