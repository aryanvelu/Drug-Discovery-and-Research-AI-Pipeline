"""ClinicalTrials.gov API v2 client for agent 14 (contract 18.6, binding rules 18.0).

**A registry record is not a result.** Everything here returns fields that a sponsor typed into a public
registry, with the timestamp of the data snapshot they came from. Nothing in this module returns or implies
"failed", "ineffective", "was safe", "succeeded" or "worked": `whyStopped` is copied verbatim and
attributed, `TERMINATED` is reported as a registry status, and the wording check in `checked_statement`
makes the judgement words raise rather than be discouraged (contract 18.0).

Verified live on 2026-11-05 from this machine, against the running API rather than from memory:

* `GET /api/v2/version` -> `{"apiVersion": "2.0.5", "dataTimestamp": "2026-11-04T10:00:04"}`.
* `GET /api/v2/studies?query.cond=Alzheimer Disease&countTotal=true&pageSize=1&fields=NCTId,OverallStatus,
  Phase` -> `totalCount` 4336, a `studies` array whose objects nest as
  `protocolSection.identificationModule.nctId`, `protocolSection.statusModule.overallStatus` and
  `protocolSection.designModule.phases` (a **list**), plus a `nextPageToken`. `hasResults` is a **top-level**
  field of each study, not inside `protocolSection`.
* `phases` can be the literal `["NA"]` (2 of the first 2 Alzheimer hits, and 1,602 of the 4,336 under
  `filter.advanced=AREA[Phase]NA`). `NA` is the enum value whose `legacyValue` is "Not Applicable": it is a
  **recorded value, not missing data**, and `phase_statement` says so instead of reporting a phase.
* `GET /api/v2/studies/enums` -> a list of 41 enum blocks, each `{type, pieces, values: [{value,
  legacyValue}]}`. `Status` has 14 values (ACTIVE_NOT_RECRUITING ... UNKNOWN), `Phase` has 6 (NA,
  EARLY_PHASE1, PHASE1..PHASE4), `AgencyClass` 9, `StudyType` 3. Both `status` and `phase` are checked
  against these live values; a hand-written list would drift the moment the registry adds a value, and the
  API answers HTTP 400 `Invalid value in parameter 'overallStatus': 'NOPE'` for anything it does not know.
* `countTotal=true` is honoured on the **first page only**: page 2 of the same query came back with no
  `totalCount` at all, so the first page's total is the one carried in provenance.
* `pageSize` is silently capped: asking for 1001 returned 1000 rows. Our own cap is `max_studies` <= 1000
  (contract 18.6) and paging uses `pageToken`.
* `GET /api/v2/studies/NCT99999999` answers **HTTP 404 with a plain-text body**, which the shared client can
  only map to an error. `GET /api/v2/studies?filter.ids=NCT99999999&countTotal=true` instead answers HTTP
  200 with `totalCount` 0 and an empty list, so `get_study` goes through `filter.ids`: an NCT id the registry
  does not hold is an **absence** ("not in this registry"), never a failure (contract 18.1's rule, which
  applies to every data layer in this wave).
* `fields=NotAField` -> HTTP 400. All field names in `SEARCH_FIELDS` and `STUDY_FIELDS` were confirmed live.
* Multiple statuses work as `filter.overallStatus=TERMINATED|WITHDRAWN` (427 = 320 TERMINATED + 107
  WITHDRAWN, checked separately). A phase filter goes through `filter.advanced=AREA[Phase]PHASE3` (387 hits,
  identical to `aggFilters=phase:3`); because `phase` is validated against the live enum first, only an enum
  token can ever reach that expression.

Rate limit: the official limit is **unconfirmed**; a third-party document claims about 50 requests/minute
per IP. This client therefore spaces requests one second apart (`CTGOV_MIN_INTERVAL_S`), far below that
figure, and retries transient failures with the shared exponential backoff.

Licence: ClinicalTrials.gov is US government data, `commercial_use_ok=True`, evidence tier `database`.
"""
from __future__ import annotations

import logging
import random
import re
import time
from collections.abc import Callable, Mapping, Sequence
from datetime import datetime
from typing import Any, Literal
from weakref import WeakKeyDictionary

import httpx
from pydantic import BaseModel, ConfigDict, Field

from bioagents.genomics.cache import GenomicsHTTPClient, HttpCache
from bioagents.llm.retry import RetryPolicy
from bioagents.steplog.record import utcnow

logger = logging.getLogger(__name__)

Clock = Callable[[], datetime]

CTGOV_HOST = "clinicaltrials.gov"
CTGOV_BASE = f"https://{CTGOV_HOST}/api/v2"
CTGOV_HOSTS: frozenset[str] = frozenset({CTGOV_HOST})
VERSION_URL = f"{CTGOV_BASE}/version"
ENUMS_URL = f"{CTGOV_BASE}/studies/enums"
STUDIES_URL = f"{CTGOV_BASE}/studies"

CTGOV_SOURCE = "ClinicalTrials.gov API v2 (clinicaltrials.gov/api/v2)"

# The official rate limit is unconfirmed and a third-party doc claims ~50/min; one request per second stays
# far below it (contract 18.0). The shared client enforces this per host, across worker threads.
CTGOV_MIN_INTERVAL_S = 1.0

MAX_STUDIES = 1_000  # our own cap (contract 18.6)
PAGE_SIZE_LIMIT = 1_000  # the API's own cap, confirmed live (1001 asked, 1000 returned)
# One page is deliberately smaller than the cap, so a large read really goes through `pageToken` (the
# contract's paging requirement) instead of being one giant response that is never paged and never tested.
DEFAULT_PAGE_SIZE = 100
MAX_CONDITION_CHARS = 200
MAX_INTERVENTION_CHARS = 200

EvidenceTier = Literal["literature", "database", "computational_prediction"]
DATABASE_TIER: EvidenceTier = "database"

_NCT_ID_RE = re.compile(r"NCT\d{8}")
# Real condition and intervention names: letters, digits, spaces and the punctuation that occurs in disease
# and drug names. Everything else is refused, which also keeps Essie search syntax (`[`, `]`, `"`, `*`, `~`,
# `:`) out of a parameter the model supplies: the model searches, it does not write query expressions.
_FREE_TEXT_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9 \-'(),./+&]*$")


class TrialsQueryError(ValueError):
    """A condition, id, status or phase argument this layer refuses to send to the registry."""


# ------------------------------------------------------------------------------------------- the licence


class Licence(BaseModel):
    """Licence text and whether commercial use is allowed, for one data source."""

    model_config = ConfigDict(frozen=True)

    licence: str
    commercial_use_ok: bool


CTGOV_LICENCE = Licence(
    licence=(
        "ClinicalTrials.gov: US government data (NIH/National Library of Medicine), no copyright asserted "
        "on the registry records; NLM asks that the source and the data timestamp be stated"
    ),
    commercial_use_ok=True,
)


# ----------------------------------------------------------------------------------- notes (contract 18.0)

REGISTRY_NOTE = (
    "A registry record is what the sponsor entered, not a result. Fields here are copied from "
    "ClinicalTrials.gov and attributed to it. A status of TERMINATED or WITHDRAWN is a registry status; it "
    "says nothing about what a treatment did to anyone, and 'whyStopped' is the sponsor's own text."
)
COVERAGE_NOTE = (
    "Coverage: not all trials are registered, sponsors edit their own records, and results are often absent "
    "from a record even when the trial completed. About 9.4% of records carried an 'unknown' status in the "
    "2018 analysis of the registry. Every number here is as of the dataTimestamp of this snapshot."
)
ENROLMENT_NOTE = (
    "Enrolment is reported with its type: ESTIMATED is the number the sponsor planned, ACTUAL is the number "
    "recorded. The two are never added together or compared as if they were the same quantity."
)
PHASE_NOTE = (
    "Phase is read only from the structured field protocolSection.designModule.phases, never from a title. "
    "The value 'NA' is the registry's own enum for 'Not Applicable' (a study that is not a phased drug "
    "trial): it is a recorded value, not missing data, and is never reported as a phase."
)
NOT_FOUND_NOTE = (
    "Not found in this registry. ClinicalTrials.gov does not hold a record matching this query. That is not "
    "evidence that no such trial exists, not evidence that a drug was never tested, and not a result."
)
PARTIAL_LIST_NOTE = (
    "Only the first rows the registry returned for this query are shown, in the registry's own order. A "
    "record missing from this list was not looked at, not ruled out; totalCount gives the denominator."
)

#: Every page and study carries these, so a caller cannot report registry fields without the caveats.
CTGOV_NOTES: tuple[str, ...] = (REGISTRY_NOTE, COVERAGE_NOTE, PHASE_NOTE, ENROLMENT_NOTE)


# ----------------------------------------------------------------------------------- wording (contract 18.0)

# The judgement words that turn a registry field into a claim, plus the shared bans of contract 12.7/15.0.
# "terminated", "withdrawn" and "suspended" are NOT banned: they are the registry's own status values and
# have to be sayable.
BANNED_WORDS_RE = re.compile(
    # `efficac(y|ies)` belongs here: without it the real azeliragon whyStopped text ("Not due to safety
    # but due to a lack of efficacy at the 5 mg dose") was sayable in our own voice, unquoted, which is
    # precisely the readout-as-our-conclusion that 18.0 forbids. The enum id `efficacy_readout_recorded`
    # of 18.7 is unaffected: it is an identifier, never a statement.
    r"\b(fail(s|ed|ing|ure)?|ineffective|efficac(y|ies)|efficacious|effective|unsafe|harmless"
    r"|well[- ]tolerated"
    r"|succeed(s|ed|ing)?|success(ful)?|work(s|ed)|prov(e|es|ed|en|ing)|proof|validat\w*|confirm\w*"
    r"|establish\w*|caus(e|es|ed|al|ing)|safe|non-?toxic)\b",
    re.IGNORECASE,
)
_ATTRIBUTION_RE = re.compile(r"\b(ClinicalTrials\.gov|the registry|registry status)\b", re.IGNORECASE)
_QUOTED_SPAN_RE = re.compile(r"\"[^\"\n]*\"")


def quoted(value: Any) -> str:
    """A verbatim registry value wrapped in double quotes (its own quotes flattened), ready for a statement."""
    text = str(value).replace('"', "'")
    return f'"{text}"'


def banned_words(statement: str) -> list[str]:
    """Judgement words in a statement WE wrote, ignoring spans quoted from the registry.

    Double quotes are reserved for material copied verbatim out of a record: a `whyStopped` text, a title, a
    sponsor name. Those spans are the sponsor's words, not ours, so a `whyStopped` reading "Study failed to
    enrol" can be quoted without making every sentence about it raise. The exemption applies only to a
    statement that attributes itself to the registry, and only to text this code copied from a response.
    """
    stripped = statement
    if _ATTRIBUTION_RE.search(stripped):
        stripped = _QUOTED_SPAN_RE.sub(" ", stripped)
    return sorted({match.group(0).lower() for match in BANNED_WORDS_RE.finditer(stripped)})


def checked_statement(statement: str) -> str:
    """Return the statement unchanged, or raise ValueError when it judges a trial outside a quote."""
    found = banned_words(statement)
    if found:
        raise ValueError(f"generated statement uses banned wording {found}: {statement!r}")
    return statement


# ------------------------------------------------------------------------- the abbreviation guard (18.6)

#: Short forms that `query.cond` silently mis-resolves, mapped to the term to search instead. `query.cond=ALS`
#: is ambiguous (it matches anything containing the token, in any field the condition search covers), and the
#: registry answers with records about other diseases while looking like a successful search. This is a guard
#: against a wrong answer, not a style preference, so it refuses rather than rewrites: the caller has to say
#: which disease it means.
CONDITION_ABBREVIATIONS: dict[str, str] = {
    "AD": "Alzheimer Disease",
    "ALS": "Amyotrophic Lateral Sclerosis",
    "CBD": "Corticobasal Degeneration",
    "CJD": "Creutzfeldt-Jakob Disease",
    "CKD": "Chronic Kidney Disease",
    "COPD": "Chronic Obstructive Pulmonary Disease",
    "DLB": "Dementia With Lewy Bodies",
    "DM": "Diabetes Mellitus",
    "DMD": "Duchenne Muscular Dystrophy",
    "FTD": "Frontotemporal Dementia",
    "FTLD": "Frontotemporal Lobar Degeneration",
    "HD": "Huntington Disease",
    "IBD": "Inflammatory Bowel Disease",
    "MCI": "Mild Cognitive Impairment",
    "MND": "Motor Neuron Disease",
    "MS": "Multiple Sclerosis",
    "MSA": "Multiple System Atrophy",
    "NAFLD": "Non-alcoholic Fatty Liver Disease",
    "PD": "Parkinson Disease",
    "PSP": "Progressive Supranuclear Palsy",
    "RA": "Rheumatoid Arthritis",
    "SLE": "Systemic Lupus Erythematosus",
    "SMA": "Spinal Muscular Atrophy",
    "T1D": "Type 1 Diabetes",
    "T1DM": "Type 1 Diabetes Mellitus",
    "T2D": "Type 2 Diabetes",
    "T2DM": "Type 2 Diabetes Mellitus",
}

#: Acronyms that ARE the accepted full name of the disease, so there is no longer term to ask for.
ACCEPTED_CONDITION_ACRONYMS: frozenset[str] = frozenset({"AIDS", "COVID-19", "HIV", "MERS", "SARS"})

_SHORT_ALLCAPS_RE = re.compile(r"^[A-Z][A-Z0-9\-]{0,5}$")
_TOKEN_RE = re.compile(r"[A-Za-z0-9\-]+")


def check_condition(value: str) -> str:
    """A condition safe to send as `query.cond`; raises TrialsQueryError for an abbreviation or odd text.

    Refused: an empty or over-long string, characters that are not part of a disease name (which also keeps
    Essie search syntax out), any token listed in `CONDITION_ABBREVIATIONS`, and a whole condition that is one
    short all-caps token. The message names the full term to use, because the point of the refusal is that
    `query.cond=ALS` returns the wrong disease without anything looking wrong.
    """
    cleaned = " ".join(str(value or "").split())
    if not cleaned:
        raise TrialsQueryError("condition is empty; name the disease in full, e.g. 'Alzheimer Disease'")
    if len(cleaned) > MAX_CONDITION_CHARS:
        raise TrialsQueryError(f"condition is longer than {MAX_CONDITION_CHARS} characters")
    if not _FREE_TEXT_RE.fullmatch(cleaned):
        raise TrialsQueryError(
            f"condition {cleaned!r} contains characters that are not part of a disease name; send the disease "
            "name itself, not a search expression"
        )
    for token in _TOKEN_RE.findall(cleaned):
        upper = token.upper()
        if upper in ACCEPTED_CONDITION_ACRONYMS:
            continue
        full = CONDITION_ABBREVIATIONS.get(upper)
        if full is not None:
            raise TrialsQueryError(
                f"Refused: {token!r} is an abbreviation, and query.cond={token} is ambiguous - the registry "
                f"answers with records about other diseases while looking like a successful search. Ask again "
                f"with the full term {full!r}."
            )
    if _SHORT_ALLCAPS_RE.fullmatch(cleaned) and cleaned.upper() not in ACCEPTED_CONDITION_ACRONYMS:
        raise TrialsQueryError(
            f"Refused: {cleaned!r} looks like an abbreviation, and a short all-caps condition is ambiguous in "
            "ClinicalTrials.gov's condition search. Ask again with the disease spelled out in full."
        )
    return cleaned


def check_intervention(value: str) -> str:
    """An intervention safe to send as `query.intr`; raises TrialsQueryError for empty or odd text.

    No abbreviation check here: drug codes really are short and upper-case (BIIB122, LY3372689), and the
    ambiguity the condition guard exists for does not apply to them.
    """
    cleaned = " ".join(str(value or "").split())
    if not cleaned:
        raise TrialsQueryError("intervention is empty")
    if len(cleaned) > MAX_INTERVENTION_CHARS:
        raise TrialsQueryError(f"intervention is longer than {MAX_INTERVENTION_CHARS} characters")
    if not _FREE_TEXT_RE.fullmatch(cleaned):
        raise TrialsQueryError(
            f"intervention {cleaned!r} contains characters that are not part of a drug or procedure name"
        )
    return cleaned


def check_nct_id(value: str) -> str:
    """An NCT id matching `NCT\\d{8}`, upper-cased; raises TrialsQueryError for anything else."""
    cleaned = str(value or "").strip().upper()
    if not _NCT_ID_RE.fullmatch(cleaned):
        raise TrialsQueryError(f"not an NCT id: {value!r} (expected NCT followed by 8 digits, e.g. NCT05418673)")
    return cleaned


def check_max_studies(value: int) -> int:
    """`max_studies` as an int in 1..1000; raises TrialsQueryError outside that range (contract 18.6)."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise TrialsQueryError("max_studies must be an integer")
    if value < 1 or value > MAX_STUDIES:
        raise TrialsQueryError(f"max_studies must be between 1 and {MAX_STUDIES}")
    return value


# --------------------------------------------------------------------------------------- the HTTP client


def ctgov_http_client(
    cache: HttpCache | None = None,
    *,
    transport: httpx.BaseTransport | None = None,
    timeout_s: float = 60.0,
    retry: RetryPolicy = RetryPolicy(),
    min_interval_s: float = CTGOV_MIN_INTERVAL_S,
    sleep: Callable[[float], None] = time.sleep,
    clock: Callable[[], float] = time.monotonic,
    rng: Callable[[], float] = random.random,
) -> GenomicsHTTPClient:
    """The shared HTTP client restricted to clinicaltrials.gov, spaced one request per second.

    The model never supplies a URL: only this one host can be reached at all, and only over https.
    """
    return GenomicsHTTPClient(
        cache,
        transport=transport,
        timeout_s=timeout_s,
        retry=retry,
        min_interval_s=min_interval_s,
        allowed_hosts=CTGOV_HOSTS,
        sleep=sleep,
        clock=clock,
        rng=rng,
    )


def _get_object(
    http: GenomicsHTTPClient, url: str, params: Mapping[str, Any] | None = None, *, use_cache: bool = True
) -> dict[str, Any]:
    """One GET whose body must be a JSON object; anything else is an error, never an empty result."""
    payload = http.get_json(url, params, use_cache=use_cache)
    if not isinstance(payload, dict):
        raise ValueError(f"{CTGOV_HOST} returned a body that is not a JSON object")
    return payload


# --------------------------------------------------------------------------- version and the live enums


class CtVersion(BaseModel):
    """The API version and the timestamp of the data snapshot behind every field we quote."""

    model_config = ConfigDict(extra="forbid")

    api_version: str = Field(min_length=1, max_length=32)
    data_timestamp: str = Field(min_length=1, max_length=64)


class StudyEnums(BaseModel):
    """The allowed values the registry itself publishes at `/studies/enums`, fetched live, never hard-coded."""

    model_config = ConfigDict(extra="forbid")

    statuses: tuple[str, ...] = Field(min_length=1)
    phases: tuple[str, ...] = Field(min_length=1)
    agency_classes: tuple[str, ...] = ()
    study_types: tuple[str, ...] = ()
    #: enum value -> the registry's own human label ("NA" -> "Not Applicable"), for display without drift.
    labels: dict[str, str] = {}


# One fetch per client per run, as the contract's "cached per run" for the sibling version calls. Keyed
# weakly on the client, so a test that builds its own client gets its own answer and nothing leaks between
# runs or between tests.
_VERSION_BY_CLIENT: WeakKeyDictionary[GenomicsHTTPClient, CtVersion] = WeakKeyDictionary()
_ENUMS_BY_CLIENT: WeakKeyDictionary[GenomicsHTTPClient, StudyEnums] = WeakKeyDictionary()


def ct_data_version(http: GenomicsHTTPClient, *, refresh: bool = False) -> CtVersion:
    """The API version and `dataTimestamp` of the registry snapshot, read live and cached per client.

    Never served from the disk cache: the whole point of the timestamp is to say how old the data is.
    """
    if not refresh:
        cached = _VERSION_BY_CLIENT.get(http)
        if cached is not None:
            return cached
    payload = _get_object(http, VERSION_URL, use_cache=False)
    api_version = _text(payload.get("apiVersion"), limit=32)
    data_timestamp = _text(payload.get("dataTimestamp"), limit=64)
    if not api_version or not data_timestamp:
        # Every result has to carry the snapshot timestamp (contract 18.0), so a version response without
        # one is a failure rather than a result with unknown provenance.
        raise ValueError("ClinicalTrials.gov did not report its apiVersion and dataTimestamp")
    version = CtVersion(api_version=api_version, data_timestamp=data_timestamp)
    _VERSION_BY_CLIENT[http] = version
    logger.info("ClinicalTrials.gov API %s, data timestamp %s", version.api_version, version.data_timestamp)
    return version


def _enum_values(blocks: Any, enum_type: str) -> tuple[tuple[str, ...], dict[str, str]]:
    """The values and labels of one `/studies/enums` block, as (values, value -> legacyValue)."""
    for block in blocks if isinstance(blocks, list) else []:
        if not isinstance(block, dict) or block.get("type") != enum_type:
            continue
        values: list[str] = []
        labels: dict[str, str] = {}
        for entry in block.get("values") or []:
            if not isinstance(entry, dict):
                continue
            value = _text(entry.get("value"), limit=64)
            if not value:
                continue
            values.append(value)
            label = _text(entry.get("legacyValue"), limit=128)
            if label:
                labels[value] = label
        return tuple(values), labels
    return (), {}


def study_enums(http: GenomicsHTTPClient, *, refresh: bool = False) -> StudyEnums:
    """The registry's own allowed values for status, phase, sponsor class and study type, fetched live.

    Raises ValueError when `/studies/enums` does not report Status or Phase: falling back to a hand-written
    list is exactly the drift the contract forbids, so an unreadable enum response stops the query instead.
    """
    if not refresh:
        cached = _ENUMS_BY_CLIENT.get(http)
        if cached is not None:
            return cached
    payload = http.get_json(ENUMS_URL, use_cache=False)
    statuses, status_labels = _enum_values(payload, "Status")
    phases, phase_labels = _enum_values(payload, "Phase")
    agency_classes, agency_labels = _enum_values(payload, "AgencyClass")
    study_types, type_labels = _enum_values(payload, "StudyType")
    if not statuses or not phases:
        raise ValueError(
            "ClinicalTrials.gov /studies/enums did not report Status and Phase values; refusing to validate "
            "against a hard-coded list that may have drifted from the registry"
        )
    enums = StudyEnums(
        statuses=statuses,
        phases=phases,
        agency_classes=agency_classes,
        study_types=study_types,
        labels={**status_labels, **phase_labels, **agency_labels, **type_labels},
    )
    _ENUMS_BY_CLIENT[http] = enums
    return enums


def _as_tuple(value: str | Sequence[str] | None) -> tuple[str, ...]:
    """One value or a sequence of values as a tuple of stripped strings."""
    if value is None:
        return ()
    if isinstance(value, str):
        return (value.strip(),) if value.strip() else ()
    return tuple(str(item).strip() for item in value if str(item).strip())


def _squash(value: str) -> str:
    """Upper-case letters and digits only, so "Active, not recruiting" and ACTIVE_NOT_RECRUITING match."""
    return re.sub(r"[^A-Z0-9]", "", value.upper())


def _canonical(item: str, allowed: Sequence[str]) -> str | None:
    """The enum value `item` means: an exact match first, then a punctuation-insensitive one, else None."""
    exact = {value.upper(): value for value in allowed}
    if item.upper() in exact:
        return exact[item.upper()]
    squashed: dict[str, str] = {}
    for value in allowed:
        squashed.setdefault(_squash(value), value)
    return squashed.get(_squash(item))


def check_status(value: str | Sequence[str] | None, enums: StudyEnums) -> tuple[str, ...]:
    """Status values checked against the live enum; raises TrialsQueryError naming the allowed values."""
    out: list[str] = []
    for item in _as_tuple(value):
        canonical = _canonical(item, enums.statuses)
        if canonical is None:
            raise TrialsQueryError(
                f"not a ClinicalTrials.gov status: {item!r}. The registry's current values are "
                f"{', '.join(enums.statuses)}."
            )
        if canonical not in out:
            out.append(canonical)
    return tuple(out)


def check_phase(value: str | None, enums: StudyEnums) -> str | None:
    """One phase value checked against the live enum; raises TrialsQueryError naming the allowed values.

    `NA` is accepted because it is a value the registry really stores (1,602 of 4,336 Alzheimer records), and
    filtering for it is a legitimate question; it is never *reported* as a phase (see `phase_statement`).
    """
    items = _as_tuple(value)
    if not items:
        return None
    if len(items) > 1:
        raise TrialsQueryError("phase takes one value; ask once per phase")
    canonical = _canonical(items[0], enums.phases)
    if canonical is None:
        raise TrialsQueryError(
            f"not a ClinicalTrials.gov phase: {items[0]!r}. The registry's current values are "
            f"{', '.join(enums.phases)}."
        )
    return canonical


# ------------------------------------------------------------------------------------- the field lists

#: The compact field set for a search. Everything piece 7.7 counts (phase, status, sponsor class,
#: hasResults, enrolment type, secondary ids, whyStopped) is here, and nothing long is: `fields=` is how the
#: payload stays small (contract 18.6).
SEARCH_FIELDS: tuple[str, ...] = (
    "NCTId",
    "BriefTitle",
    "OverallStatus",
    "LastKnownStatus",
    "WhyStopped",
    "Phase",
    "StudyType",
    "EnrollmentCount",
    "EnrollmentType",
    "LeadSponsorName",
    "LeadSponsorClass",
    "Condition",
    "InterventionType",
    "InterventionName",
    "StartDate",
    "PrimaryCompletionDate",
    "CompletionDate",
    "ResultsFirstPostDate",
    "LastUpdatePostDate",
    "HasResults",
    "SecondaryId",
    "SecondaryIdType",
)

#: One study, with the structured outcome measures and the collaborators added. Outcome *descriptions* can
#: run to hundreds of words, so they are capped in `_outcomes` rather than left to the budget.
STUDY_FIELDS: tuple[str, ...] = SEARCH_FIELDS + (
    "OrgStudyId",
    "CollaboratorName",
    "CollaboratorClass",
    "DesignPrimaryPurpose",
    "DesignAllocation",
    "PrimaryOutcomeMeasure",
    "PrimaryOutcomeDescription",
    "PrimaryOutcomeTimeFrame",
    "SecondaryOutcomeMeasure",
    "SecondaryOutcomeTimeFrame",
    "StudyFirstPostDate",
)


# ------------------------------------------------------------------------------------------- the models


def _text(value: Any, *, limit: int = 2_000) -> str | None:
    """A registry string field, whitespace-collapsed and length-capped, or None when empty."""
    if value is None or isinstance(value, bool):
        return None
    collapsed = " ".join(str(value).split())
    return collapsed[:limit] or None


def _int_or_none(value: Any) -> int | None:
    """A registry integer field as an int, or None when absent or not a number."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return int(value)


def _str_tuple(value: Any, *, limit: int, item_limit: int = 200) -> tuple[str, ...]:
    """At most `limit` non-empty strings from a JSON list."""
    if not isinstance(value, list):
        return ()
    out: list[str] = []
    for item in value:
        text = _text(item, limit=item_limit)
        if text:
            out.append(text)
        if len(out) >= limit:
            break
    return tuple(out)


class Intervention(BaseModel):
    """One intervention as the record lists it: the registry's type enum and the sponsor's own name."""

    model_config = ConfigDict(extra="forbid")

    type: str = ""
    name: str = Field(min_length=1, max_length=400)


class Outcome(BaseModel):
    """One structured outcome measure, copied from the record and never summarised here."""

    model_config = ConfigDict(extra="forbid")

    measure: str = Field(min_length=1, max_length=600)
    description: str | None = Field(default=None, max_length=1_200)
    time_frame: str | None = Field(default=None, max_length=300)


class SecondaryId(BaseModel):
    """One secondary identifier (EudraCT, protocol number, ...), used to de-duplicate cross-registered trials."""

    model_config = ConfigDict(extra="forbid")

    id: str = Field(min_length=1, max_length=120)
    type: str | None = Field(default=None, max_length=64)


class Study(BaseModel):
    """One registry record's fields, with the snapshot it came from. Not a result (contract 18.0).

    `phases` holds the structured `designModule.phases` list exactly as the registry gives it, including the
    literal `"NA"`. It is never derived from the title, and `NA` is never reported as a phase: read
    `phase_not_applicable` and `declared_phases`, or use `phase_statement`.
    """

    model_config = ConfigDict(extra="forbid")

    nct_id: str = Field(min_length=11, max_length=11, pattern=r"^NCT\d{8}$")
    brief_title: str = ""
    overall_status: str = ""
    last_known_status: str | None = None
    why_stopped: str | None = Field(default=None, max_length=2_000)
    phases: tuple[str, ...] = ()
    study_type: str | None = None
    enrollment_count: int | None = None
    enrollment_type: str | None = None  # ESTIMATED (planned) or ACTUAL (recorded)
    lead_sponsor: str | None = Field(default=None, max_length=400)
    lead_sponsor_class: str | None = None
    collaborators: tuple[str, ...] = ()
    collaborator_classes: tuple[str, ...] = ()
    conditions: tuple[str, ...] = ()
    interventions: tuple[Intervention, ...] = ()
    primary_outcomes: tuple[Outcome, ...] = ()
    secondary_outcomes: tuple[Outcome, ...] = ()
    primary_purpose: str | None = None
    allocation: str | None = None
    org_study_id: str | None = Field(default=None, max_length=120)
    secondary_ids: tuple[SecondaryId, ...] = ()
    start_date: str | None = None
    primary_completion_date: str | None = None
    completion_date: str | None = None
    study_first_post_date: str | None = None
    results_first_post_date: str | None = None
    last_update_post_date: str | None = None
    has_results: bool = False
    #: The registry snapshot this record was read from; every result carries it (contract 18.0).
    data_timestamp: str = Field(min_length=1, max_length=64)
    api_version: str = Field(default="", max_length=32)

    @property
    def phase_not_applicable(self) -> bool:
        """True when the record's structured phase field is the registry's `NA` ("Not Applicable")."""
        return "NA" in self.phases

    @property
    def declared_phases(self) -> tuple[str, ...]:
        """The phases the record actually declares, with the `NA` placeholder removed."""
        return tuple(phase for phase in self.phases if phase != "NA")

    @property
    def status_is_unknown(self) -> bool:
        """True when the registry itself marks the status UNKNOWN (roughly 9.4% of records in 2018)."""
        return self.overall_status.upper() == "UNKNOWN"


class CtProvenance(BaseModel):
    """What was asked, what the registry said it holds, and under which snapshot and licence.

    `query` is the exact parameter set sent, so a human can see what was actually asked, and `total_count` is
    the registry's own `totalCount` for that query (contract 18.6). `total_count` is None only when the
    registry returned no total.
    """

    model_config = ConfigDict(extra="forbid")

    source: str = CTGOV_SOURCE
    url: str
    query: dict[str, str]
    total_count: int | None = None
    returned: int = Field(default=0, ge=0)
    truncated: bool = False
    pages_read: int = Field(default=0, ge=0)
    api_version: str = ""
    data_timestamp: str = Field(min_length=1, max_length=64)
    retrieved_at: str
    evidence_tier: EvidenceTier = DATABASE_TIER
    licence: str = CTGOV_LICENCE.licence
    commercial_use_ok: bool = CTGOV_LICENCE.commercial_use_ok
    notes: tuple[str, ...] = CTGOV_NOTES


class StudyPage(BaseModel):
    """The studies one query returned, with its provenance: the query sent and the registry's `totalCount`."""

    model_config = ConfigDict(extra="forbid")

    studies: tuple[Study, ...] = ()
    provenance: CtProvenance

    @property
    def total_count(self) -> int | None:
        """The registry's own count of matching records: the denominator for the shown rows."""
        return self.provenance.total_count

    @property
    def truncated(self) -> bool:
        """True when the registry holds more matching records than were read."""
        return self.provenance.truncated

    @property
    def found(self) -> bool:
        """True when the registry returned at least one record for this query."""
        return bool(self.studies)


# ------------------------------------------------------------------------------------------- parsing


def _module(study: Mapping[str, Any], name: str) -> dict[str, Any]:
    """One module of `protocolSection`, or an empty mapping when the response omits it."""
    section = study.get("protocolSection")
    block = section.get(name) if isinstance(section, dict) else None
    return block if isinstance(block, dict) else {}


def _date(block: Any) -> str | None:
    """The `date` of a registry date struct (`{"date": "2022-08-26", "type": "ACTUAL"}`), or None."""
    return _text(block.get("date"), limit=32) if isinstance(block, dict) else None


def _phases(design: Mapping[str, Any]) -> tuple[str, ...]:
    """The structured phase list, verbatim, including the literal `NA`; never parsed from a title."""
    return _str_tuple(design.get("phases"), limit=8, item_limit=32)


def _interventions(arms: Mapping[str, Any], limit: int = 25) -> tuple[Intervention, ...]:
    """The interventions a record lists, capped."""
    out: list[Intervention] = []
    for row in arms.get("interventions") or []:
        if not isinstance(row, dict):
            continue
        name = _text(row.get("name"), limit=400)
        if not name:
            continue
        out.append(Intervention(type=_text(row.get("type"), limit=64) or "", name=name))
        if len(out) >= limit:
            break
    return tuple(out)


def _outcomes(outcomes: Mapping[str, Any], key: str, *, limit: int = 10) -> tuple[Outcome, ...]:
    """Structured outcome measures under one key, capped in number and in description length.

    The fields are copied, not summarised: turning an endpoint into a conclusion is not this layer's job
    (contract 18.8 keeps that out of v1 entirely).
    """
    out: list[Outcome] = []
    for row in outcomes.get(key) or []:
        if not isinstance(row, dict):
            continue
        measure = _text(row.get("measure"), limit=600)
        if not measure:
            continue
        out.append(
            Outcome(
                measure=measure,
                description=_text(row.get("description"), limit=1_200),
                time_frame=_text(row.get("timeFrame"), limit=300),
            )
        )
        if len(out) >= limit:
            break
    return tuple(out)


def _secondary_ids(identification: Mapping[str, Any], limit: int = 15) -> tuple[SecondaryId, ...]:
    """The secondary identifiers, which piece 7.7 uses to de-duplicate cross-registered trials."""
    out: list[SecondaryId] = []
    for row in identification.get("secondaryIdInfos") or []:
        if not isinstance(row, dict):
            continue
        value = _text(row.get("id"), limit=120)
        if not value:
            continue
        out.append(SecondaryId(id=value, type=_text(row.get("type"), limit=64)))
        if len(out) >= limit:
            break
    return tuple(out)


def _parties(sponsors: Mapping[str, Any]) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """(collaborator names, collaborator sponsor classes) as the record lists them."""
    names: list[str] = []
    classes: list[str] = []
    for row in sponsors.get("collaborators") or []:
        if not isinstance(row, dict):
            continue
        name = _text(row.get("name"), limit=400)
        if name:
            names.append(name)
        agency = _text(row.get("class"), limit=64)
        if agency:
            classes.append(agency)
        if len(names) >= 25:
            break
    return tuple(names), tuple(classes)


def parse_study(raw: Mapping[str, Any], version: CtVersion) -> Study | None:
    """One `Study` from a raw registry record, or None when the record carries no usable NCT id.

    Every field is copied from the structured response. `hasResults` is read from the top level, where the
    API puts it, not from `protocolSection`.
    """
    identification = _module(raw, "identificationModule")
    nct_id = (_text(identification.get("nctId"), limit=16) or "").upper()
    if not _NCT_ID_RE.fullmatch(nct_id):
        logger.warning("skipped a ClinicalTrials.gov record with no usable NCT id")
        return None
    status = _module(raw, "statusModule")
    design = _module(raw, "designModule")
    sponsors = _module(raw, "sponsorCollaboratorsModule")
    arms = _module(raw, "armsInterventionsModule")
    outcomes = _module(raw, "outcomesModule")
    conditions = _module(raw, "conditionsModule")
    enrollment = design.get("enrollmentInfo")
    enrollment = enrollment if isinstance(enrollment, dict) else {}
    design_info = design.get("designInfo")
    design_info = design_info if isinstance(design_info, dict) else {}
    lead = sponsors.get("leadSponsor")
    lead = lead if isinstance(lead, dict) else {}
    org = identification.get("orgStudyIdInfo")
    org = org if isinstance(org, dict) else {}
    collaborators, collaborator_classes = _parties(sponsors)
    return Study(
        nct_id=nct_id,
        brief_title=_text(identification.get("briefTitle"), limit=1_000) or "",
        overall_status=_text(status.get("overallStatus"), limit=64) or "",
        last_known_status=_text(status.get("lastKnownStatus"), limit=64),
        why_stopped=_text(status.get("whyStopped"), limit=2_000),
        phases=_phases(design),
        study_type=_text(design.get("studyType"), limit=64),
        enrollment_count=_int_or_none(enrollment.get("count")),
        enrollment_type=_text(enrollment.get("type"), limit=32),
        lead_sponsor=_text(lead.get("name"), limit=400),
        lead_sponsor_class=_text(lead.get("class"), limit=64),
        collaborators=collaborators,
        collaborator_classes=collaborator_classes,
        conditions=_str_tuple(conditions.get("conditions"), limit=25, item_limit=300),
        interventions=_interventions(arms),
        primary_outcomes=_outcomes(outcomes, "primaryOutcomes"),
        secondary_outcomes=_outcomes(outcomes, "secondaryOutcomes"),
        primary_purpose=_text(design_info.get("primaryPurpose"), limit=64),
        allocation=_text(design_info.get("allocation"), limit=64),
        org_study_id=_text(org.get("id"), limit=120),
        secondary_ids=_secondary_ids(identification),
        start_date=_date(status.get("startDateStruct")),
        primary_completion_date=_date(status.get("primaryCompletionDateStruct")),
        completion_date=_date(status.get("completionDateStruct")),
        study_first_post_date=_date(status.get("studyFirstPostDateStruct")),
        results_first_post_date=_date(status.get("resultsFirstPostDateStruct")),
        last_update_post_date=_date(status.get("lastUpdatePostDateStruct")),
        has_results=bool(raw.get("hasResults")),
        data_timestamp=version.data_timestamp,
        api_version=version.api_version,
    )


# --------------------------------------------------------------------------------------- public reads


def _page_params(query: dict[str, str], *, page_size: int, token: str | None) -> dict[str, str]:
    """The parameters for one page: the base query plus the page size, and the token after the first page.

    `countTotal` is sent on the first page only, because the API honours it there only (checked live: page 2
    of the same query came back with no `totalCount`).
    """
    params = dict(query)
    params["pageSize"] = str(page_size)
    if token is None:
        params["countTotal"] = "true"
    else:
        params["pageToken"] = token
    return params


def _search(
    http: GenomicsHTTPClient,
    query: dict[str, str],
    *,
    max_studies: int,
    page_size: int = DEFAULT_PAGE_SIZE,
    now: Clock = utcnow,
    use_cache: bool = True,
) -> StudyPage:
    """Run one validated registry query, paging with `pageToken` until `max_studies` rows or the end.

    The first page's `totalCount` is the denominator that is kept in provenance; later pages do not carry one.
    """
    version = ct_data_version(http)
    rows_per_page = max(1, min(int(page_size), PAGE_SIZE_LIMIT))
    studies: list[Study] = []
    total: int | None = None
    token: str | None = None
    pages = 0
    more = False
    while len(studies) < max_studies:
        params = _page_params(query, page_size=min(rows_per_page, max_studies - len(studies)), token=token)
        payload = _get_object(http, STUDIES_URL, params, use_cache=use_cache)
        pages += 1
        if total is None:
            total = _int_or_none(payload.get("totalCount"))
        rows = payload.get("studies")
        for raw in rows if isinstance(rows, list) else []:
            if isinstance(raw, Mapping):
                study = parse_study(raw, version)
                if study is not None:
                    studies.append(study)
        token = _text(payload.get("nextPageToken"), limit=200)
        if not token:
            break
        if not isinstance(rows, list) or not rows:
            break  # a token with no rows would loop forever
        more = True
    # The registry hands out a `nextPageToken` even on the last page, so a token is not evidence that
    # anything was left behind: the total is. Only when the registry reported no total does the token decide.
    truncated = len(studies) < total if total is not None else bool(more and token)
    logger.info(
        "ClinicalTrials.gov: %d record(s) read of totalCount %s over %d page(s) for %s",
        len(studies), total, pages, query,
    )
    provenance = CtProvenance(
        url=STUDIES_URL,
        query=dict(query),
        total_count=total,
        returned=len(studies),
        truncated=truncated,
        pages_read=pages,
        api_version=version.api_version,
        data_timestamp=version.data_timestamp,
        retrieved_at=now().isoformat(),
        notes=CTGOV_NOTES + ((PARTIAL_LIST_NOTE,) if truncated else ()) + ((NOT_FOUND_NOTE,) if not studies else ()),
    )
    return StudyPage(studies=tuple(studies), provenance=provenance)


def search_studies(
    http: GenomicsHTTPClient,
    *,
    condition: str,
    intervention: str | None = None,
    status: str | Sequence[str] | None = None,
    phase: str | None = None,
    max_studies: int = MAX_STUDIES,
    now: Clock = utcnow,
) -> StudyPage:
    """Records ClinicalTrials.gov holds for a condition, with the query sent and its `totalCount`.

    `condition` must be the disease spelled out: an abbreviation is refused, because `query.cond=ALS` is
    ambiguous and silently answers with other diseases (`check_condition`). `status` and `phase` are checked
    against the values the registry publishes live at `/studies/enums`, never a list written here. An empty
    page means the registry holds no matching record: that is an answer, not a failure, and never evidence
    that a trial was not run. Raises `TrialsQueryError` for any argument this layer will not send.
    """
    query: dict[str, str] = {
        "query.cond": check_condition(condition),
        "fields": ",".join(SEARCH_FIELDS),
    }
    if intervention is not None:
        query["query.intr"] = check_intervention(intervention)
    if status is not None or phase is not None:
        enums = study_enums(http)
        statuses = check_status(status, enums)
        if statuses:
            query["filter.overallStatus"] = "|".join(statuses)
        wanted_phase = check_phase(phase, enums)
        if wanted_phase is not None:
            # The only value that can reach this Essie expression is an enum token from /studies/enums.
            query["filter.advanced"] = f"AREA[Phase]{wanted_phase}"
    return _search(http, query, max_studies=check_max_studies(max_studies), now=now)


def get_study_page(http: GenomicsHTTPClient, nct_id: str, *, now: Clock = utcnow) -> StudyPage:
    """One NCT id looked up through `filter.ids`, with provenance; an empty page means the registry has none.

    `/studies/{nct}` answers HTTP 404 with a plain-text body for an unknown id, which cannot be told apart
    from a real failure; `filter.ids` answers HTTP 200 with `totalCount` 0, which can.
    """
    query = {"filter.ids": check_nct_id(nct_id), "fields": ",".join(STUDY_FIELDS)}
    return _search(http, query, max_studies=1, now=now)


def get_study(http: GenomicsHTTPClient, nct_id: str, *, now: Clock = utcnow) -> Study | None:
    """One registry record in full, or None when ClinicalTrials.gov holds no record with that NCT id.

    None is an absence, not an error: the registry does not hold it. Raises `TrialsQueryError` when the id
    does not match `NCT\\d{8}`, so a malformed id never reaches the API.
    """
    page = get_study_page(http, nct_id, now=now)
    if not page.studies:
        logger.info("ClinicalTrials.gov holds no record for %s", nct_id)
        return None
    return page.studies[0]


# ----------------------------------------------------------------------- fixed-template statements (18.0)


def phase_statement(study: Study, enums: StudyEnums | None = None) -> str:
    """What the record's structured phase field says, with `NA` reported as "not applicable", not a phase.

    Labels come from the registry's own `legacyValue` when the live enums are supplied, so the display text
    cannot drift from the registry either.
    """
    labels = enums.labels if enums is not None else {}

    def label(value: str) -> str:
        return quoted(labels.get(value, value))

    declared = study.declared_phases
    if declared:
        listed = ", ".join(label(phase) for phase in declared)
        extra = (
            " The record also carries the placeholder 'NA'." if study.phase_not_applicable else ""
        )
        return checked_statement(
            f"ClinicalTrials.gov record {study.nct_id} declares {listed} in its structured phase field "
            f"(designModule.phases).{extra}"
        )
    if study.phase_not_applicable:
        return checked_statement(
            f"ClinicalTrials.gov record {study.nct_id} records phase 'NA' (the registry's value for "
            "'Not Applicable': the study is not a phased drug trial). That is a recorded value, not missing "
            "data, and it is not a phase."
        )
    return checked_statement(
        f"ClinicalTrials.gov record {study.nct_id} has no value in its structured phase field. The phase is "
        "unknown from this record; it is never read from the title."
    )


def registry_status_statement(study: Study) -> str:
    """The record's status and, when present, its verbatim `whyStopped` text - never a judgement.

    The wording is the contract's: "registry status TERMINATED; `whyStopped` text as recorded". The sponsor's
    text is quoted and attributed, so `checked_statement` exempts it while still refusing any judgement word
    this code might add around it.
    """
    parts = [f"ClinicalTrials.gov record {study.nct_id}: registry status {study.overall_status or 'not stated'}"]
    if study.last_known_status:
        parts.append(f"last known status {study.last_known_status}")
    if study.why_stopped:
        parts.append(f"whyStopped text as recorded: {quoted(study.why_stopped)}")
    else:
        parts.append("the record states no whyStopped text")
    sentence = "; ".join(parts) + "."
    return checked_statement(
        f"{sentence} This is what the sponsor entered in the registry, as of the snapshot dated "
        f"{study.data_timestamp}; it is not a statement about what the trial showed."
    )


def results_statement(study: Study) -> str:
    """Whether the record carries posted results, with the explicit non-conclusion for "no"."""
    if study.has_results:
        posted = f", first posted {study.results_first_post_date}" if study.results_first_post_date else ""
        return checked_statement(
            f"ClinicalTrials.gov record {study.nct_id} carries posted results{posted}. The posted tables are "
            "the sponsor's own submission."
        )
    return checked_statement(
        f"ClinicalTrials.gov record {study.nct_id} carries no posted results. Results are often absent from a "
        "record, including for trials that finished; the absence says nothing about what the trial found."
    )


def enrolment_statement(study: Study) -> str:
    """The enrolment number with its ESTIMATED/ACTUAL type, which is never dropped."""
    if study.enrollment_count is None:
        return checked_statement(
            f"ClinicalTrials.gov record {study.nct_id} states no enrolment number."
        )
    kind = (study.enrollment_type or "type not stated").upper()
    meaning = {
        "ESTIMATED": "the number the sponsor planned",
        "ACTUAL": "the number the sponsor recorded",
    }.get(kind, "the type is not stated in the record, so it is unknown whether this is planned or recorded")
    return checked_statement(
        f"ClinicalTrials.gov record {study.nct_id} states enrolment {study.enrollment_count} "
        f"({kind}: {meaning})."
    )


def coverage_statement(provenance: CtProvenance) -> str:
    """What was asked, what the registry said it holds, and the coverage caveat, in one sentence."""
    # The echoed query is quoted, not bare. "Heart Failure" is a legitimate chronic-disease query that
    # `check_condition` accepts, but the word "Failure" matches the `fail` stem, so the mandatory coverage
    # sentence used to raise and no coverage could be stated at all -- breaking 18.0's "coverage is stated,
    # always" for a query the guard had already allowed. Same shape as the gene FTO in 18.17 item 3.
    # Quoting marks these as values we are echoing, not words we are asserting, and the sentence already
    # attributes them to ClinicalTrials.gov. It also makes the wider `efficacy` stem above safe to add.
    asked = "; ".join(
        f"{key}={quoted(value)}" for key, value in sorted(provenance.query.items()) if key != "fields"
    )
    total = "not reported" if provenance.total_count is None else str(provenance.total_count)
    shown = f"{provenance.returned} record(s) read"
    tail = " (more match than were read)" if provenance.truncated else ""
    api = provenance.api_version or "version not reported"
    return checked_statement(
        f"Query sent to ClinicalTrials.gov: {asked}. The registry reported totalCount {total}; {shown}{tail}. "
        f"Snapshot dataTimestamp {provenance.data_timestamp} (API {api}). {COVERAGE_NOTE}"
    )
