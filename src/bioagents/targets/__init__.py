"""Agent 12, round 1: the Open Targets Platform client, models and tools (contract 16.4).

Open Targets is read over one GraphQL endpoint with queries that are fixed strings in our code; the model
supplies identifiers only. Every association carries the `datatypeScores` breakdown that produced its
overall score, because the overall number alone hides whether it came from genetics or from text mining,
and an association score is not causality. Tractability and safety liabilities are quoted and attributed
to Open Targets. Every result records the Open Targets data release, the licence (CC0) and
`commercial_use_ok`.

Not built here: the ranking and the agentic layer of agent 12 (`targets/rank.py`,
`agents/target_prioritiser.py`, contract 16.7).
"""
from __future__ import annotations

from bioagents.targets.models import (
    CHEMBL_SHARE_ALIKE_NOTE,
    DATABASE_TIER,
    DIRECT_ONLY_NOTE,
    INDIRECT_NOTE,
    DISCLAIMER,
    NOT_FOUND_NOTE,
    OPEN_TARGETS_DRUGS_LICENCE,
    OPEN_TARGETS_LICENCE,
    PARTIAL_LIST_NOTE,
    SAFETY_NOTE,
    SCORE_NOTE,
    TEXT_MINED_DATATYPES,
    TEXT_MINED_NOTE,
    TRACTABILITY_NOTE,
    Association,
    DatatypeScore,
    DiseaseTargetsPage,
    KnownDrugsPage,
    Licence,
    TargetProfile,
    association_statement,
    banned_words,
    banned_words_in_model_text,
    blank_verified_quotes,
    checked_statement,
    quoted,
    rollup_note,
    rollup_phrase,
    safety_statement,
    tractability_statement,
)
from bioagents.targets.opentargets import (
    DEFAULT_MAX_ASSOCIATIONS,
    DEFAULT_MAX_DRUG_ROWS,
    DEFAULT_MAX_TARGETS,
    DISEASE_TARGETS_QUERY,
    KNOWN_DRUGS_QUERY,
    MAX_PAGE_SIZE,
    OPENTARGETS_API_URL,
    OPENTARGETS_HOST,
    OPENTARGETS_HOSTS,
    TARGET_PROFILE_QUERY,
    OpenTargetsHTTPClient,
    check_disease_id,
    check_ensembl_gene_id,
    data_release,
    disease_targets,
    disease_targets_page,
    known_drugs,
    known_drugs_page,
    opentargets_http_client,
    target_profile,
)
from bioagents.targets.tools import (
    DiseaseTargetsInput,
    KnownDrugsInput,
    TargetProfileInput,
    make_get_disease_targets_tool,
    make_get_known_drugs_tool,
    make_get_target_profile_tool,
    make_target_tools,
)

__all__ = [
    "CHEMBL_SHARE_ALIKE_NOTE", "DATABASE_TIER", "DEFAULT_MAX_ASSOCIATIONS", "DEFAULT_MAX_DRUG_ROWS",
    "DEFAULT_MAX_TARGETS", "DIRECT_ONLY_NOTE", "INDIRECT_NOTE", "DISCLAIMER", "DISEASE_TARGETS_QUERY",
    "KNOWN_DRUGS_QUERY", "MAX_PAGE_SIZE", "NOT_FOUND_NOTE", "OPENTARGETS_API_URL", "OPENTARGETS_HOST",
    "OPENTARGETS_HOSTS",
    "OPEN_TARGETS_DRUGS_LICENCE", "OPEN_TARGETS_LICENCE", "PARTIAL_LIST_NOTE", "SAFETY_NOTE", "SCORE_NOTE",
    "TARGET_PROFILE_QUERY", "TEXT_MINED_DATATYPES", "TEXT_MINED_NOTE", "TRACTABILITY_NOTE", "Association",
    "DatatypeScore", "DiseaseTargetsInput", "DiseaseTargetsPage", "KnownDrugsInput", "KnownDrugsPage",
    "Licence", "OpenTargetsHTTPClient", "TargetProfile", "TargetProfileInput", "association_statement",
    "banned_words", "banned_words_in_model_text", "blank_verified_quotes", "check_disease_id",
    "check_ensembl_gene_id", "checked_statement", "data_release", "disease_targets",
    "disease_targets_page", "known_drugs", "known_drugs_page",
    "make_get_disease_targets_tool", "make_get_known_drugs_tool", "make_get_target_profile_tool",
    "make_target_tools", "opentargets_http_client", "quoted", "rollup_note", "rollup_phrase",
    "safety_statement", "target_profile", "tractability_statement",
]
