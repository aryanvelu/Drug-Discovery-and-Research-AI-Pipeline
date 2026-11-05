"""Agent 9: single-cell discovery, licence gate, download, QC and cell-type expression (contract 15.5), the
donor-level statistics: pseudobulk differential expression and cell-type composition (contract 15.6), combined
SEA-AD per-cell-type datasets (17.1) and CELLxGENE Gene Expression across the body (17.2).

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
from bioagents.singlecell.combine import (
    CombinedResult,
    CombinePlan,
    CombineRefused,
    catalogue_refusal,
    combine_datasets,
    plan_combination,
)
from bioagents.singlecell.expression_atlas import (
    AtlasCellType,
    AtlasHTTPClient,
    AtlasRefused,
    AtlasResult,
    AtlasTissue,
    expression_across_body,
    make_atlas_client,
)
from bioagents.singlecell.composition import (
    CompositionRefused,
    CompositionResult,
    CompositionRow,
    composition_from_file,
    composition_from_obs,
    composition_test,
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
from bioagents.singlecell.load import (
    NON_PRIMARY_NOTE,
    LoadRefused,
    NotIntegerCounts,
    combination_refusal,
    downsample_per_donor,
    load_slice,
    primary_cell_mask,
)
from bioagents.singlecell.pseudobulk import (
    PseudobulkCounts,
    PseudobulkRefused,
    build_assignment,
    composition_guard,
    pseudobulk_counts,
    pseudobulk_de,
)
from bioagents.singlecell.qc import QCReport, qc_report
from bioagents.singlecell.tools import (
    HandleStore,
    ResultLedger,
    ResultRecord,
    SingleCellSupport,
    make_singlecell_tools,
)

__all__ = [
    "APPROVED_COLLECTIONS",
    "AtlasCellType",
    "AtlasHTTPClient",
    "AtlasRefused",
    "AtlasResult",
    "AtlasTissue",
    "CombinePlan",
    "CombineRefused",
    "CombinedResult",
    "catalogue_refusal",
    "combine_datasets",
    "expression_across_body",
    "make_atlas_client",
    "plan_combination",
    "CellTypeExpression",
    "CompositionRefused",
    "CompositionResult",
    "CompositionRow",
    "DownloadRefused",
    "GtexNucleusCellType",
    "HandleStore",
    "LicenceEntry",
    "LicenceRefused",
    "LoadRefused",
    "NON_PRIMARY_NOTE",
    "NotIntegerCounts",
    "PseudobulkCounts",
    "PseudobulkRefused",
    "QCReport",
    "ResultLedger",
    "ResultRecord",
    "ScDataset",
    "SingleCellSupport",
    "UNKNOWN_LICENCE",
    "build_assignment",
    "catalogue_records",
    "combination_refusal",
    "composition_from_file",
    "composition_from_obs",
    "composition_guard",
    "composition_test",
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
    "primary_cell_mask",
    "pseudobulk_counts",
    "pseudobulk_de",
    "qc_report",
    "require_approved",
]
