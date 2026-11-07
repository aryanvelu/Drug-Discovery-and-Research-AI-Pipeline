"""Agent 14: the ClinicalTrials.gov API v2 data layer and its counts (contract 18.6, 18.7).

**A registry record is not a result** (contract 18.0). This package returns the fields a sponsor entered in
a public registry, each carrying the snapshot's `dataTimestamp`, the licence (US government data,
`commercial_use_ok=True`) and evidence tier `database`. Nothing here returns or implies "failed",
"ineffective", "was safe" or "succeeded": `whyStopped` is copied verbatim and attributed, `TERMINATED` is
reported as a registry status, and `checked_statement` raises on a judgement word outside a quoted span.

Guards that exist because they stop a wrong answer, not for tidiness: an abbreviation is refused as a
condition (`query.cond=ALS` silently returns other diseases), `status` and `phase` are validated against the
values fetched live from `/studies/enums`, phase is read only from `designModule.phases` and the literal
`"NA"` is reported as "not applicable" rather than as a phase.

`trials/landscape.py` (contract 18.7) counts those records and classes their `whyStopped` texts by rule:
`unclear` is the default, a class is tier `computational_prediction` beside the `database`-tier text, every
count is taken over the de-duplicated list and every percentage states its denominator. Its names are
re-exported here.

The model-callable tools are in `trials.tools` (contract 18.8) and agent 14's loop is
`bioagents.agents.trials_analyst` (18.9); neither is imported here, so `import bioagents.trials` stays a
data-layer import.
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
from bioagents.trials.landscape import (
    AGGREGATE_TIER_CAVEAT,
    DEDUP_CAVEAT,
    ENROLMENT_CAVEAT,
    LANDSCAPE_CAVEATS,
    LANDSCAPE_TOOL_VERSION,
    NOT_ALL_REGISTERED_CAVEAT,
    PHASE_COUNT_CAVEAT,
    PREDICTION_TIER,
    RESULTS_ABSENT_CAVEAT,
    STOP_CLASS_CAVEAT,
    STOP_RULES,
    UNINFORMATIVE_RE,
    UNKNOWN_STATUS_CAVEAT,
    Count,
    Dedup,
    DuplicateGroup,
    Enrolment,
    Landscape,
    StopClassification,
    StopReason,
    TrialRecord,
    classify_why_stopped,
    deduplicate_by_secondary_ids,
    landscape_counts,
    landscape_numbers,
    normalise_secondary_id,
    stop_class_counts,
    stop_reason_statement,
    stop_reasons,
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
    # piece 7.7
    "AGGREGATE_TIER_CAVEAT", "DEDUP_CAVEAT", "ENROLMENT_CAVEAT", "LANDSCAPE_CAVEATS",
    "LANDSCAPE_TOOL_VERSION", "NOT_ALL_REGISTERED_CAVEAT", "PHASE_COUNT_CAVEAT", "PREDICTION_TIER",
    "RESULTS_ABSENT_CAVEAT", "STOP_CLASS_CAVEAT", "STOP_RULES", "UNINFORMATIVE_RE",
    "UNKNOWN_STATUS_CAVEAT", "Count", "Dedup", "DuplicateGroup", "Enrolment", "Landscape",
    "StopClassification", "StopReason", "TrialRecord", "classify_why_stopped",
    "deduplicate_by_secondary_ids", "landscape_counts", "landscape_numbers", "normalise_secondary_id",
    "stop_class_counts", "stop_reason_statement", "stop_reasons",
]
