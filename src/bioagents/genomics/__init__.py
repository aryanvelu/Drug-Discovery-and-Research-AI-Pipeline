"""Agent 5: gene identity, public dataset discovery, group proposals (4.1) and statistics (4.2).

Group proposals are pure code and can only be confirmed by a human, never by a model-callable tool, and
every statistics entry point refuses a split that is not confirmed or whose hashes have moved.
"""
from __future__ import annotations

from bioagents.genomics.cache import GenomicsHTTPClient, HttpCache
from bioagents.genomics.gdc import CohortFacet, GdcCohortSummary, cohort_summary, gdc_status
from bioagents.genomics.geo import (
    SampleRecord,
    SeriesDetail,
    SeriesSummary,
    inspect_geo_series,
    ncbi_counts_url,
    sample_fields,
    search_geo_series,
)
from bioagents.genomics.groups import (
    GroupProposal,
    GroupRule,
    confirm_proposal,
    cramers_v,
    propose_groups,
    reasons_not_usable,
)
from bioagents.genomics.gtex import (
    GtexExpression,
    TissueMedian,
    TissueSite,
    brain_tissue_ids,
    median_gene_expression,
    tissue_sites,
)
from bioagents.genomics.ids import (
    GeneIdentity,
    PairCheck,
    gtex_gencode_id,
    identity_http_client,
    resolve_gene_identity,
    search_terms,
    source_symbol,
    verify_gene_protein_pair,
)
from bioagents.genomics.ledger import AnalysisLedger, GeneEffect, LedgerEntry, LedgerSummary
from bioagents.genomics.stats import (
    CombinedResult,
    CorrelationResult,
    DEResult,
    ExpressionMatrix,
    GroupAssignment,
    QCReport,
    StatisticsRefused,
    assignment_from_proposal,
    combine_results,
    correlate,
    de_rank_test,
    de_rnaseq_counts,
    load_ncbi_counts,
    matrix_from_frame,
    propose_tcga_groups,
    run_qc,
)
from bioagents.genomics.tools import make_genomics_tools, make_statistics_tools

__all__ = [
    "AnalysisLedger",
    "CohortFacet",
    "CombinedResult",
    "CorrelationResult",
    "DEResult",
    "ExpressionMatrix",
    "GdcCohortSummary",
    "GeneEffect",
    "GeneIdentity",
    "GenomicsHTTPClient",
    "GroupAssignment",
    "GroupProposal",
    "GroupRule",
    "GtexExpression",
    "HttpCache",
    "LedgerEntry",
    "LedgerSummary",
    "PairCheck",
    "QCReport",
    "SampleRecord",
    "SeriesDetail",
    "SeriesSummary",
    "StatisticsRefused",
    "TissueMedian",
    "TissueSite",
    "assignment_from_proposal",
    "brain_tissue_ids",
    "cohort_summary",
    "combine_results",
    "confirm_proposal",
    "correlate",
    "cramers_v",
    "de_rank_test",
    "de_rnaseq_counts",
    "gdc_status",
    "gtex_gencode_id",
    "identity_http_client",
    "inspect_geo_series",
    "load_ncbi_counts",
    "make_genomics_tools",
    "make_statistics_tools",
    "matrix_from_frame",
    "median_gene_expression",
    "ncbi_counts_url",
    "propose_groups",
    "propose_tcga_groups",
    "reasons_not_usable",
    "resolve_gene_identity",
    "run_qc",
    "sample_fields",
    "search_geo_series",
    "search_terms",
    "source_symbol",
    "tissue_sites",
    "verify_gene_protein_pair",
]
