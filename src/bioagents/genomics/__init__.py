"""Agent 5, first half: gene identity, public dataset discovery and case/control group proposals (piece 4.1).

No statistics live here (piece 13.2 of the contract is blocked). Group proposals are pure code and can only
be confirmed by a human, never by a model-callable tool.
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
    gtex_gencode_id,
    resolve_gene_identity,
    search_terms,
    source_symbol,
)
from bioagents.genomics.tools import make_genomics_tools

__all__ = [
    "CohortFacet",
    "GdcCohortSummary",
    "GeneIdentity",
    "GenomicsHTTPClient",
    "GroupProposal",
    "GroupRule",
    "GtexExpression",
    "HttpCache",
    "SampleRecord",
    "SeriesDetail",
    "SeriesSummary",
    "TissueMedian",
    "TissueSite",
    "brain_tissue_ids",
    "cohort_summary",
    "confirm_proposal",
    "cramers_v",
    "gdc_status",
    "gtex_gencode_id",
    "inspect_geo_series",
    "make_genomics_tools",
    "median_gene_expression",
    "ncbi_counts_url",
    "propose_groups",
    "reasons_not_usable",
    "resolve_gene_identity",
    "sample_fields",
    "search_geo_series",
    "search_terms",
    "source_symbol",
    "tissue_sites",
]
