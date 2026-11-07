"""Agent 18's check layer (contract 19.2): retraction status, statistics re-computation, audits, counter-search.

* `retraction` -- Crossref + Europe PMC retraction status (tier `database`); `none_found` only when both
  sources hold the paper and list no notice, any failure is `unknown`.
* `stats_checks` -- recompute p from t/F/chi2/z, GRIM, multiple-comparison adjustment.
* `audit` -- rule-based tier and wording audit; independence by exact shared identifier only.
* `contradict` -- opposing and null-result queries over the hybrid search, all tiers.

Everything except retraction status is `computational_prediction`, and a discrepancy is a "possible
inconsistency", never misconduct. Agent 18 writes nothing to the dossier. The model-callable tools are in
`critic.tools`, which is not imported here, so `import bioagents.critic` stays a light import.
"""
from __future__ import annotations

from bioagents.critic.audit import (
    AuditFlag,
    AuditResult,
    AuditStatement,
    DependentPair,
    EvidenceItem,
    IndependenceResult,
    check_independence,
    tier_and_wording_audit,
)
from bioagents.critic.contradict import (
    NOTHING_FOUND,
    ContradictionCandidate,
    ContradictionQuery,
    ContradictionSearch,
    build_contradiction_queries,
    count_indexed_documents,
    find_contradicting_evidence,
    flip_direction,
)
from bioagents.critic.retraction import (
    CITE_CROSSREF,
    CITE_CROSSREF_RW,
    CITE_EUROPEPMC,
    CRITIC_HOSTS,
    RetractionChecker,
    RetractionNotice,
    RetractionResult,
    RetractionStatus,
    SourceAnswer,
    check_retraction,
    critic_http_client,
    normalise_doi,
    normalise_pmid,
)
from bioagents.critic.stats_checks import (
    ADJUST_METHODS,
    AdjustedPValues,
    GrimResult,
    PRecomputation,
    ReportedP,
    adjust_pvalues,
    grim_check,
    parse_reported_p,
    recompute_p,
)

__all__ = [
    "ADJUST_METHODS",
    "CITE_CROSSREF",
    "CITE_CROSSREF_RW",
    "CITE_EUROPEPMC",
    "CRITIC_HOSTS",
    "NOTHING_FOUND",
    "AdjustedPValues",
    "AuditFlag",
    "AuditResult",
    "AuditStatement",
    "ContradictionCandidate",
    "ContradictionQuery",
    "ContradictionSearch",
    "DependentPair",
    "EvidenceItem",
    "GrimResult",
    "IndependenceResult",
    "PRecomputation",
    "ReportedP",
    "RetractionChecker",
    "RetractionNotice",
    "RetractionResult",
    "RetractionStatus",
    "SourceAnswer",
    "adjust_pvalues",
    "build_contradiction_queries",
    "check_independence",
    "check_retraction",
    "count_indexed_documents",
    "critic_http_client",
    "find_contradicting_evidence",
    "flip_direction",
    "grim_check",
    "normalise_doi",
    "normalise_pmid",
    "parse_reported_p",
    "recompute_p",
    "tier_and_wording_audit",
]
