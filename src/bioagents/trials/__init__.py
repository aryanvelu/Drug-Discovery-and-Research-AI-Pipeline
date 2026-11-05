"""Agent 14, round 1: the ClinicalTrials.gov API v2 data layer (contract 18.6).

**A registry record is not a result** (contract 18.0). This package returns the fields a sponsor entered in
a public registry, each carrying the snapshot's `dataTimestamp`, the licence (US government data,
`commercial_use_ok=True`) and evidence tier `database`. Nothing here returns or implies "failed",
"ineffective", "was safe" or "succeeded": `whyStopped` is copied verbatim and attributed, `TERMINATED` is
reported as a registry status, and `checked_statement` raises on a judgement word outside a quoted span.

Guards that exist because they stop a wrong answer, not for tidiness: an abbreviation is refused as a
condition (`query.cond=ALS` silently returns other diseases), `status` and `phase` are validated against the
values fetched live from `/studies/enums`, phase is read only from `designModule.phases` and the literal
`"NA"` is reported as "not applicable" rather than as a phase.

Not built here: the landscape counts and stop-reason classes (`trials/landscape.py`, contract 18.7), the
tool registrations (18.8) and agent 14's agentic layer (18.9).
"""
from __future__ import annotations

from bioagents.trials.ctgov import (
    ACCEPTED_CONDITION_ACRONYMS,
    BANNED_WORDS_RE,
    CONDITION_ABBREVIATIONS,
    COVERAGE_NOTE,
    CTGOV_BASE,
    CTGOV_HOST,
    CTGOV_HOSTS,
    CTGOV_LICENCE,
    CTGOV_MIN_INTERVAL_S,
    CTGOV_NOTES,
    CTGOV_SOURCE,
    DATABASE_TIER,
    DEFAULT_PAGE_SIZE,
    ENROLMENT_NOTE,
    ENUMS_URL,
    MAX_STUDIES,
    NOT_FOUND_NOTE,
    PAGE_SIZE_LIMIT,
    PARTIAL_LIST_NOTE,
    PHASE_NOTE,
    REGISTRY_NOTE,
    SEARCH_FIELDS,
    STUDIES_URL,
    STUDY_FIELDS,
    VERSION_URL,
    CtProvenance,
    CtVersion,
    Intervention,
    Licence,
    Outcome,
    SecondaryId,
    Study,
    StudyEnums,
    StudyPage,
    TrialsQueryError,
    banned_words,
    check_condition,
    check_intervention,
    check_max_studies,
    check_nct_id,
    check_phase,
    check_status,
    checked_statement,
    coverage_statement,
    ct_data_version,
    ctgov_http_client,
    enrolment_statement,
    get_study,
    get_study_page,
    parse_study,
    phase_statement,
    quoted,
    registry_status_statement,
    results_statement,
    search_studies,
    study_enums,
)

__all__ = [
    "ACCEPTED_CONDITION_ACRONYMS", "BANNED_WORDS_RE", "CONDITION_ABBREVIATIONS", "COVERAGE_NOTE",
    "CTGOV_BASE", "CTGOV_HOST", "CTGOV_HOSTS", "CTGOV_LICENCE", "CTGOV_MIN_INTERVAL_S", "CTGOV_NOTES",
    "CTGOV_SOURCE", "DATABASE_TIER", "DEFAULT_PAGE_SIZE", "ENROLMENT_NOTE", "ENUMS_URL", "MAX_STUDIES",
    "NOT_FOUND_NOTE",
    "PAGE_SIZE_LIMIT", "PARTIAL_LIST_NOTE", "PHASE_NOTE", "REGISTRY_NOTE", "SEARCH_FIELDS", "STUDIES_URL",
    "STUDY_FIELDS", "VERSION_URL", "CtProvenance", "CtVersion", "Intervention", "Licence", "Outcome",
    "SecondaryId", "Study", "StudyEnums", "StudyPage", "TrialsQueryError", "banned_words",
    "check_condition", "check_intervention", "check_max_studies", "check_nct_id", "check_phase",
    "check_status", "checked_statement", "coverage_statement", "ct_data_version", "ctgov_http_client",
    "enrolment_statement", "get_study", "get_study_page", "parse_study", "phase_statement", "quoted",
    "registry_status_statement", "results_statement", "search_studies", "study_enums",
]
