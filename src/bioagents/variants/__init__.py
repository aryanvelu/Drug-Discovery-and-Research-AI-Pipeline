"""Agent 7, round 1: variant normalisation, ClinVar, gnomAD, VEP and dbSNP data and tools (contract 15.1).

Evidence summaries only: ClinVar's classification is quoted and attributed, never assigned here. GRCh38
only, MANE Select by default. Not built here: the evidence summary and the agentic layer (contract 15.2).
"""
from __future__ import annotations

from bioagents.variants.clinvar import (
    REVIEW_STATUS_STARS,
    UnknownReviewStatus,
    clinvar_lookup,
    clinvar_records,
    clinvar_release,
    is_limited_review,
    stars_for,
)
from bioagents.variants.dbsnp import dbsnp_history, parse_rsid, resolve_rsid
from bioagents.variants.gnomad import (
    GNOMAD_DATASET,
    GnomadHTTPClient,
    gnomad_http_client,
    population_frequency,
    wilson_interval,
)
from bioagents.variants.models import (
    DISCLAIMER,
    LICENCES,
    AlleleCounts,
    AmbiguousVariant,
    AncestryAF,
    ClinVarRecord,
    InvalidVariant,
    Licence,
    NormalisedVariant,
    NotQueryable,
    NumberingMismatch,
    PopulationFrequency,
    UnsupportedVariant,
    VariantDisagreement,
    VariantQuery,
    VariantRefusal,
    VepAnnotation,
    banned_words,
    checked_statement,
    combined_licence,
    require_agreement,
)
from bioagents.variants.normalise import (
    GRCH38_CHROMOSOMES,
    VARIANT_HOSTS,
    check_hgvs,
    encode_hgvs,
    hgvs_from_genomic,
    normalise_variant,
    unsupported_reason,
    variant_http_client,
)
from bioagents.variants.tools import RsidInput, VariantInput, make_variant_tools
from bioagents.variants.vep import VEP_OPTIONS, ensembl_release, vep_annotation, vep_lookup

__all__ = [
    "DISCLAIMER", "GNOMAD_DATASET", "GRCH38_CHROMOSOMES", "LICENCES", "REVIEW_STATUS_STARS", "VARIANT_HOSTS",
    "VEP_OPTIONS", "AlleleCounts", "AmbiguousVariant", "AncestryAF", "ClinVarRecord", "GnomadHTTPClient",
    "InvalidVariant", "Licence", "NormalisedVariant", "NotQueryable", "NumberingMismatch", "PopulationFrequency",
    "RsidInput", "UnknownReviewStatus", "UnsupportedVariant", "VariantDisagreement", "VariantInput",
    "VariantQuery", "VariantRefusal", "VepAnnotation", "banned_words", "check_hgvs", "checked_statement",
    "clinvar_lookup", "clinvar_records", "clinvar_release", "combined_licence", "dbsnp_history",
    "encode_hgvs", "ensembl_release", "gnomad_http_client", "hgvs_from_genomic", "is_limited_review",
    "make_variant_tools", "normalise_variant", "parse_rsid", "population_frequency", "require_agreement",
    "resolve_rsid", "stars_for", "unsupported_reason", "variant_http_client", "vep_annotation", "vep_lookup",
    "wilson_interval",
]
