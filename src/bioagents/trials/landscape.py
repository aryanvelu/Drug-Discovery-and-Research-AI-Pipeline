"""Agent 14, piece 7.7: counts and stop-reason classes over registry records (contract 18.7, 18.0).

Everything here is arithmetic and rules over the fields piece 7.6 copied out of ClinicalTrials.gov. Four
properties are load-bearing, and each one exists because the opposite has already gone wrong somewhere in
this project:

* **A registry record is not a result** (contract 18.0). No function here returns or implies that a trial
  "failed", was "ineffective", "was safe" or "worked": every generated sentence goes through
  `trials.ctgov.checked_statement`, which raises on those words outside a span quoted from the record.
  A terminated trial is reported as "registry status TERMINATED; whyStopped text as recorded: ...".
* **The stop class is assigned by rule in code, never by the model, and `unclear` is the default.**
  `classify_why_stopped` walks an ordered table of regular expressions and returns the first match with the
  name of the rule that matched; nothing matching is `unclear`. An uninformative text such as "Sponsor
  Decision" is `unclear` and names the rule that recognised it as uninformative, so the reader can tell
  "we have no information" from "no rule has been written for this". The raw `whyStopped` text is tier
  `database`; the class is tier `computational_prediction`, and it is never rendered as a verdict. A count
  of records (by phase, status or sponsor class) is tier `database`, because it is read off the curated
  records (contract 18.41); only the class we assign is ours.
* **The safety rules are negation-aware, and discount a safety word that names what was measured.** Three
  real texts make the point: azeliragon's "Not due to safety but due to a lack of efficacy at the 5 mg
  azeliragon dose.", NCT00667810's "... showed no clinical benefit. This decision was not based on any new
  safety concerns." and NCT03444870's "following results of a pre-planned analysis of the safety and
  efficacy of Gant ...". All three contain the word "safety" and none records a safety signal. A plain
  keyword match mislabelled the third one in testing, which is why every safety and death rule checks the
  words in front of its match and the stock "safety and efficacy" phrase.
* **Every count is computed over the de-duplicated list, once, and every percentage states its
  denominator.** `deduplicate_by_secondary_ids` runs first and `landscape_counts` counts nothing but its
  output, so the wave 6 denominator bug (a count reported before its list was trimmed) cannot recur here:
  there is no count taken before the trim. `percent_with_results` is over records whose registry status is
  COMPLETED only, and the denominator travels in the field beside it and in the sentence.

Phase counts can exceed the number of trials, because a record may declare more than one phase. That is
stated in `phase_statement` rather than being hidden by normalising it away.
"""
from __future__ import annotations

import logging
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from bioagents.trials.ctgov import (
    COVERAGE_NOTE,
    ENROLMENT_NOTE,
    PHASE_NOTE,
    REGISTRY_NOTE,
    CtProvenance,
    Study,
    checked_statement,
    quoted,
)

logger = logging.getLogger(__name__)

LANDSCAPE_TOOL_VERSION = "bioagents.trials.landscape/0.1"

DATABASE_TIER = "database"
PREDICTION_TIER = "computational_prediction"

#: The registry status that defines the denominator of `percent_with_results` (contract 18.7).
COMPLETED_STATUS = "COMPLETED"
#: The registry's own value for a record whose status it does not know (about 9.4% of records in 2018).
UNKNOWN_STATUS = "UNKNOWN"
#: The registry's structured phase placeholder, which is a recorded value and never reported as a phase.
PHASE_NOT_APPLICABLE = "NA"
_NOT_STATED = "NOT_STATED"

MAX_COUNT_ROWS = 24
MAX_DUPLICATE_GROUPS = 30


# ------------------------------------------------------------------------------- the caveats (18.7, 18.0)

DEDUP_CAVEAT = (
    "The same NCT id arriving more than once is counted once. Two registry records that share a secondary "
    "identifier (an EudraCT number, a protocol number, "
    "another registry's id) are counted as one trial. The status shown for such a trial is the one on the "
    "lowest NCT id, any record in the group carrying posted results makes the trial count as carrying "
    "them, and every merge is listed in duplicate_groups with the shared identifiers behind it. A trial "
    "cross-registered without a shared secondary id is still counted twice: this removes duplicates it can "
    "see, not all of them."
)
ENROLMENT_CAVEAT = ENROLMENT_NOTE + (
    " An enrolment number on a record may therefore be what the sponsor planned rather than what happened, "
    "and the two totals below are never added together."
)
UNKNOWN_STATUS_CAVEAT = (
    "About 9.4% of records carried an 'unknown' status in the 2018 analysis of the registry, and a record's "
    "status is only as current as the sponsor's last update, so a count by status is incomplete even where "
    "every row is filled in."
)
RESULTS_ABSENT_CAVEAT = (
    "Results are often absent from a registry record, including for trials that completed. A record "
    "without posted results says nothing about what the trial found, and the proportion below counts "
    "records, not findings."
)
NOT_ALL_REGISTERED_CAVEAT = (
    "Not all trials are registered, so these counts describe ClinicalTrials.gov records and not the set of "
    "trials that exist."
)
AGGREGATE_TIER_CAVEAT = (
    "Each field counted here is a database fact copied from a registry record, and a count of those "
    "records by phase, registry status or sponsor class is filed as a database fact too: it is read off "
    "the curated records, not inferred. A stop class is different: it is a label this agent's rules put "
    "on the sponsor's words, so it carries tier computational_prediction."
)
PHASE_COUNT_CAVEAT = (
    "Phase counts can add up to more than the number of trials, because one record may declare more than "
    "one phase (for example PHASE2 and PHASE3). " + PHASE_NOTE
)
STOP_CLASS_CAVEAT = (
    "A stop class is a label this agent's rules put on the sponsor's own words, tier "
    "computational_prediction. It is not a finding about a treatment or about anyone who took it, and the "
    "default is `unclear`: a text such as 'Sponsor Decision' tells us nothing about why a trial stopped."
)

#: Attached to every `Landscape` (contract 18.7). `data_timestamp` travels in its own field as well.
LANDSCAPE_CAVEATS: tuple[str, ...] = (
    REGISTRY_NOTE,
    COVERAGE_NOTE,
    NOT_ALL_REGISTERED_CAVEAT,
    RESULTS_ABSENT_CAVEAT,
    UNKNOWN_STATUS_CAVEAT,
    ENROLMENT_CAVEAT,
    PHASE_COUNT_CAVEAT,
    DEDUP_CAVEAT,
    AGGREGATE_TIER_CAVEAT,
)


# --------------------------------------------------------------------- the stop-reason rules (18.7, 18.0)

StopClass = Literal[
    "unclear",
    "administrative",
    "recruitment",
    "safety_signal_recorded",
    "efficacy_readout_recorded",
]

#: The default, and the only class an unrecognised text can get (contract 18.7).
DEFAULT_STOP_CLASS: StopClass = "unclear"

# A negator in the words immediately before a safety or death mention. Without this, the real azeliragon
# text "Not due to safety but due to a lack of efficacy at the 5 mg azeliragon dose." would be classed as a
# recorded safety signal, which is the opposite of what it says. The real NCT00667810 text ("... showed no
# clinical benefit. This decision was not based on any new safety concerns.") is the same trap.
_NEGATION_BEFORE_RE = re.compile(r"\b(not|no|non|never|without|unrelated|aside)\b[\w\s,'\"()-]{0,30}$", re.IGNORECASE)
# A safety word that names what was *looked at* rather than what was found. The real NCT03444870 text
# ("following results of a pre-planned analysis of the safety and efficacy of Gant ...") mentions safety
# only as half of the stock phrase for a trial's endpoints, and classing it as a recorded safety signal
# would be an overclaim of exactly the kind 18.0 forbids.
_NEUTRAL_BEFORE_RE = re.compile(
    r"\b(analys\w+|analyz\w+|assess\w+|review\w*|evaluat\w+|monitor\w+)\b[\w\s,'\"()-]{0,20}\bof\s+(the\s+)?$",
    re.IGNORECASE,
)
_SAFETY_AND_EFFICACY_RE = re.compile(
    r"safety\s+and\s+(efficac\w*|tolerabilit\w*|effectiveness)"
    r"|(efficac\w*|tolerabilit\w*|effectiveness)\s+and\s+safety",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class _Rule:
    """One classification rule: the class it assigns, its name, its pattern and whether negation voids it."""

    stop_class: StopClass
    rule: str
    pattern: re.Pattern[str]
    negation_sensitive: bool = False


# The rules, in the order they are tried; the first match wins and its name is recorded. The order is the
# decision: a text naming both a safety signal and an efficacy readout is reported as the safety one, and
# "enrollment futility" is recruitment rather than an efficacy readout, because it is the recruitment that
# was futile.
STOP_RULES: tuple[_Rule, ...] = (
    _Rule(
        "safety_signal_recorded",
        "safety_mention",
        re.compile(
            r"\b(safety|safety signal|adverse events?|adverse reactions?|adverse effects?|serious adverse"
            r"|saes?|toxicit(y|ies)|toxic|tolerabilit(y|ies)|intoleran\w*|side[- ]effects?"
            r"|hepatotoxic\w*|cardiotoxic\w*)\b",
            re.IGNORECASE,
        ),
        negation_sensitive=True,
    ),
    _Rule(
        "safety_signal_recorded",
        "death_or_harm_mention",
        re.compile(r"\b(deaths?|died|mortality|fatalit(y|ies)|harm to (participants|patients|subjects))\b", re.IGNORECASE),
        negation_sensitive=True,
    ),
    _Rule(
        "recruitment",
        "recruitment_futility",
        re.compile(
            r"\b(enroll?(ment|ing|ed|s)?|accrual|recruit\w*)\b[^.;]{0,40}\b(futilit\w*|futile)\b"
            r"|\b(futilit\w*|futile)\b[^.;]{0,40}\b(enroll?(ment|ing|ed|s)?|accrual|recruit\w*)\b",
            re.IGNORECASE,
        ),
    ),
    _Rule(
        "efficacy_readout_recorded",
        "efficacy_mention",
        re.compile(r"\b(efficac\w*|effectiveness|ineffective)\b", re.IGNORECASE),
    ),
    _Rule(
        "efficacy_readout_recorded",
        "futility_mention",
        re.compile(r"\b(futilit\w*|futile)\b", re.IGNORECASE),
    ),
    _Rule(
        "efficacy_readout_recorded",
        "endpoint_not_met",
        re.compile(
            r"\bdid not meet\b[^.;]{0,40}\b(primary|secondary|end[- ]?point|outcome)"
            r"|\b(primary|secondary)\b[^.;]{0,20}\b(end[- ]?point|outcome)\b[^.;]{0,20}\bnot (been )?met\b",
            re.IGNORECASE,
        ),
    ),
    _Rule(
        "efficacy_readout_recorded",
        "no_benefit_or_response",
        re.compile(
            r"\b(no|lack of|insufficient|absence of)\b[^.;]{0,30}"
            r"\b(benefit|response|activity|improvement|treatment effect)\b"
            r"|\bno (statistically )?significant difference\b",
            re.IGNORECASE,
        ),
    ),
    _Rule(
        "recruitment",
        "recruitment_mention",
        re.compile(
            # `enroll?(ment|ing|ed|s)?` on purpose: the bare verb ("failed to enroll a sufficient number")
            # is the commonest form in real whyStopped text and an earlier pattern that listed only the
            # inflected nouns missed it, leaving a plainly recruitment-related text as `unclear`.
            r"\b(recruit\w*|enroll?(ment|ing|ed|s)?|accrual|randomi[sz]ation rate"
            r"|no eligible (patients|participants|subjects)|screening failures?)\b",
            re.IGNORECASE,
        ),
    ),
    _Rule(
        "administrative",
        "funding",
        re.compile(r"\b(funding|funded|grant|budget|financial|financing|sponsorship withdrawn)\b", re.IGNORECASE),
    ),
    _Rule(
        "administrative",
        "investigator_or_staff",
        re.compile(
            r"\b(principal investigator|investigator|pi (left|departed|relocated)|staff|personnel"
            r"|co[- ]?investigator)\b",
            re.IGNORECASE,
        ),
    ),
    _Rule(
        "administrative",
        "supply_or_site",
        re.compile(
            r"\b(drug supply|study drug (was )?unavailable|manufactur\w*|supply chain|site closure"
            r"|site closed|closure of the site|logistic\w*|equipment|device malfunction)\b",
            re.IGNORECASE,
        ),
    ),
    _Rule(
        "administrative",
        "regulatory_or_ethics",
        re.compile(r"\b(irb|ethics committee|regulatory|fda hold|clinical hold|institutional review)\b", re.IGNORECASE),
    ),
    _Rule(
        "administrative",
        "pandemic",
        re.compile(r"\b(covid[- ]?19|covid|sars[- ]?cov[- ]?2|pandemic)\b", re.IGNORECASE),
    ),
    _Rule(
        "administrative",
        "protocol_replaced",
        re.compile(
            r"\b(replaced by (another|a new|a different)|superseded|duplicate (registration|record)"
            r"|protocol amendment|merged into (another|a) (study|protocol))\b",
            re.IGNORECASE,
        ),
    ),
)

# Texts that say nothing about why a trial stopped. They do NOT change the class -- it stays `unclear` --
# but they name the reason it is unclear, so "we were told nothing" reads differently from "no rule covers
# this text". Contract 18.7 names "Sponsor Decision" as the example that must never become a failure.
UNINFORMATIVE_RE = re.compile(
    r"\b(sponsor(?:'s)? decision|sponsor decision|business (decision|reasons?)|company decision"
    r"|strategic (decision|reasons?|review|realignment)|portfolio (decision|review|prioriti[sz]ation)"
    r"|administrative decision|management decision|internal decision|other|not specified|n/?a"
    r"|no reason (given|provided|stated)|terminated by (the )?sponsor|withdrawn by (the )?sponsor)\b",
    re.IGNORECASE,
)


class StopClassification(BaseModel):
    """The class one `whyStopped` text gets, the rule that assigned it, and the span that matched."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    stop_class: StopClass = DEFAULT_STOP_CLASS
    rule: str = "no_text"
    matched_phrase: str | None = Field(default=None, max_length=120)
    #: Safety or death words that were present but discounted -- negated ("not due to safety") or naming
    #: what the trial measured ("analysis of the safety and efficacy of X"). Kept so the reason a
    #: safety-looking text is not classed as a safety signal is visible rather than invisible.
    discounted_safety_phrases: tuple[str, ...] = ()
    evidence_tier: Literal["computational_prediction"] = PREDICTION_TIER


def _discounted(text: str, match: re.Match[str]) -> bool:
    """True when a safety or death word does not record a signal: negated, or naming what was measured."""
    before = text[: match.start()]
    if _NEGATION_BEFORE_RE.search(before) or _NEUTRAL_BEFORE_RE.search(before):
        return True
    return any(
        span.start() <= match.start() < span.end() for span in _SAFETY_AND_EFFICACY_RE.finditer(text)
    )


def classify_why_stopped(text: str | None) -> StopClassification:
    """Classify one `whyStopped` text by rule, in code; `unclear` is the default (contract 18.7).

    Never a judgement on the trial: the return value is a label over the sponsor's words, tier
    `computational_prediction`, and no caller renders it as a result.
    """
    cleaned = " ".join(str(text or "").split())
    if not cleaned:
        return StopClassification(stop_class=DEFAULT_STOP_CLASS, rule="no_text")
    discounted: list[str] = []
    for rule in STOP_RULES:
        for match in rule.pattern.finditer(cleaned):
            if rule.negation_sensitive and _discounted(cleaned, match):
                discounted.append(match.group(0).lower())
                continue
            return StopClassification(
                stop_class=rule.stop_class,
                rule=rule.rule,
                matched_phrase=match.group(0)[:120],
                discounted_safety_phrases=tuple(dict.fromkeys(discounted))[:8],
            )
    uninformative = UNINFORMATIVE_RE.search(cleaned)
    return StopClassification(
        stop_class=DEFAULT_STOP_CLASS,
        rule="uninformative_text" if uninformative else "no_rule_matched",
        matched_phrase=uninformative.group(0)[:120] if uninformative else None,
        discounted_safety_phrases=tuple(dict.fromkeys(discounted))[:8],
    )


class StopReason(BaseModel):
    """One record's stop information: the registry's own text (tier `database`) plus our class."""

    model_config = ConfigDict(extra="forbid")

    nct_id: str = Field(pattern=r"^NCT\d{8}$")
    overall_status: str = ""
    last_known_status: str | None = None
    #: Copied verbatim from the record. None when the record states none, which is common.
    why_stopped: str | None = Field(default=None, max_length=2_000)
    why_stopped_tier: Literal["database"] = DATABASE_TIER
    classification: StopClassification = StopClassification()
    stop_class_tier: Literal["computational_prediction"] = PREDICTION_TIER
    statement: str = ""
    data_timestamp: str = ""

    @property
    def stop_class(self) -> StopClass:
        """The class the rules assigned, for callers that do not need the rule that assigned it."""
        return self.classification.stop_class


def stop_reason_statement(study: Study, classification: StopClassification) -> str:
    """The sentence for one stop reason: registry status, the verbatim text, and the class as our label.

    The sponsor's text is quoted and attributed, so a `whyStopped` reading "Study failed to enrol" can be
    reported without the wording check refusing it, while any judgement word this code might add around it
    still raises. The class id is written in backticks: it is our identifier, not registry material.
    """
    parts = [
        f"ClinicalTrials.gov record {study.nct_id}: registry status "
        f"{study.overall_status or 'not stated'}"
    ]
    if study.last_known_status:
        parts.append(f"last known status {study.last_known_status}")
    if study.why_stopped:
        parts.append(f"whyStopped text as recorded: {quoted(study.why_stopped)}")
    else:
        parts.append("the record states no whyStopped text")
    sentence = "; ".join(parts) + "."
    rule_note = (
        f" The rule that assigned it is `{classification.rule}`"
        + (f", on the span {quoted(classification.matched_phrase)}" if classification.matched_phrase else "")
        + "."
    )
    discounted = (
        " Safety wording in the text is discounted there "
        f"({', '.join(quoted(phrase) for phrase in classification.discounted_safety_phrases)}): it is "
        "negated, or it names what the trial measured, so no safety signal is recorded."
        if classification.discounted_safety_phrases
        else ""
    )
    return checked_statement(
        f"{sentence} This agent's rule-based class for that text is `{classification.stop_class}` "
        f"(tier {PREDICTION_TIER}).{rule_note}{discounted} The class is a label over the sponsor's words as of "
        f"the snapshot dated {study.data_timestamp}; it is not a verdict on the treatment or on anyone who "
        "took it."
    )


def stop_reasons(studies: Sequence[Study], *, limit: int | None = None) -> list[StopReason]:
    """The stop information of every record that has any, with a class assigned by rule (contract 18.7).

    A record is included when it carries a `whyStopped` text or its registry status is one that implies a
    stop (TERMINATED, WITHDRAWN, SUSPENDED), so a terminated record with no text is reported as such
    instead of vanishing. These are per registry *record*, not per de-duplicated trial: the text belongs to
    the record the sponsor wrote it in.

    `limit` is None by default, so nothing is dropped here and a count taken over the result is a count of
    every stopped record. Trimming for an output budget belongs to the caller, beside the total it trimmed
    from -- a list capped before it is counted is the wave 6 denominator bug.
    """
    out: list[StopReason] = []
    for study in studies:
        status = (study.overall_status or "").upper()
        stopped_status = status in {"TERMINATED", "WITHDRAWN", "SUSPENDED"}
        if not study.why_stopped and not stopped_status:
            continue
        classification = classify_why_stopped(study.why_stopped)
        out.append(
            StopReason(
                nct_id=study.nct_id,
                overall_status=study.overall_status,
                last_known_status=study.last_known_status,
                why_stopped=study.why_stopped,
                classification=classification,
                statement=stop_reason_statement(study, classification),
                data_timestamp=study.data_timestamp,
            )
        )
        if limit is not None and len(out) >= limit:
            break
    return out


def stop_class_counts(reasons: Iterable[StopReason]) -> dict[StopClass, int]:
    """How many of these stop reasons fall in each class, with every class present (zeros included)."""
    counts: dict[StopClass, int] = {
        "unclear": 0,
        "administrative": 0,
        "recruitment": 0,
        "safety_signal_recorded": 0,
        "efficacy_readout_recorded": 0,
    }
    for reason in reasons:
        counts[reason.stop_class] = counts.get(reason.stop_class, 0) + 1
    return counts


# ----------------------------------------------------------------- de-duplication by secondary id (18.7)

#: Secondary-id values that identify nothing and must never merge two trials.
_ID_PLACEHOLDERS: frozenset[str] = frozenset(
    {"NA", "N/A", "NONE", "NOT APPLICABLE", "NOTAPPLICABLE", "PENDING", "TBD", "TBA", "UNKNOWN", "-", "--", "0"}
)
_MIN_ID_CHARS = 4


def normalise_secondary_id(value: str) -> str | None:
    """One secondary id in a comparable form, or None when it identifies nothing.

    Upper-cased with every non-alphanumeric character removed, so the same EudraCT number written
    "2015-000123-45", "2015 000123 45" and "2015000123-45" is one id. Keeping the punctuation was the
    first version and it missed exactly that case, which is the commonest way one trial reaches two
    registries. A short or placeholder value is dropped instead: merging two trials on the strength of
    "NA" or "001" would be worse than counting them twice.
    """
    cleaned = re.sub(r"[^A-Za-z0-9]", "", str(value or "")).upper()
    if not cleaned or cleaned in _ID_PLACEHOLDERS or len(cleaned) < _MIN_ID_CHARS:
        return None
    if not cleaned.strip("0"):  # "0000", "0-0": a run of zeros identifies nothing
        return None
    return cleaned


def _study_secondary_ids(study: Study) -> set[str]:
    """The comparable secondary ids of one record (its own NCT id is not one of them)."""
    ids: set[str] = set()
    for secondary in study.secondary_ids:
        normalised = normalise_secondary_id(secondary.id)
        if normalised and normalised != study.nct_id.upper():
            ids.add(normalised)
    return ids


class DuplicateGroup(BaseModel):
    """Two or more registry records that share a secondary id and are counted as one trial."""

    model_config = ConfigDict(extra="forbid")

    nct_ids: tuple[str, ...] = Field(min_length=2)
    shared_ids: tuple[str, ...] = ()
    representative: str = ""
    #: True when the merged records do not all carry the same registry status, so the merge hides a conflict.
    status_conflict: bool = False
    statuses: tuple[str, ...] = ()


class TrialRecord(BaseModel):
    """One trial as counted: a registry record, plus any record merged into it (contract 18.7)."""

    model_config = ConfigDict(extra="forbid")

    nct_id: str = Field(pattern=r"^NCT\d{8}$")
    overall_status: str = ""
    phases: tuple[str, ...] = ()
    sponsor_class: str = _NOT_STATED
    lead_sponsor: str | None = None
    has_results: bool = False
    enrollment_count: int | None = None
    enrollment_type: str | None = None
    #: Other NCT ids merged into this one; empty for a record that was not de-duplicated.
    merged_nct_ids: tuple[str, ...] = ()
    status_conflict: bool = False

    @property
    def is_completed(self) -> bool:
        """True when the registry status of the representative record is COMPLETED."""
        return (self.overall_status or "").upper() == COMPLETED_STATUS

    @property
    def status_is_unknown(self) -> bool:
        """True when the registry itself marks the status UNKNOWN."""
        return (self.overall_status or "").upper() == UNKNOWN_STATUS


class Dedup(BaseModel):
    """The de-duplicated records, the groups that were merged, and how many records went in."""

    model_config = ConfigDict(extra="forbid")

    records: tuple[TrialRecord, ...] = ()
    groups: tuple[DuplicateGroup, ...] = ()
    n_records_read: int = 0
    #: Both kinds of duplicate: repeated NCT ids plus records merged on a shared secondary identifier, so
    #: `n_records_read - n_duplicates_removed == len(records)` always holds.
    n_duplicates_removed: int = 0
    #: The subset that was the same NCT id arriving more than once.
    n_repeated_ids_removed: int = 0


class _Union:
    """Union-find over record indices, so a chain of shared ids merges into one trial."""

    def __init__(self, size: int) -> None:
        self._parent = list(range(size))

    def find(self, index: int) -> int:
        while self._parent[index] != index:
            self._parent[index] = self._parent[self._parent[index]]
            index = self._parent[index]
        return index

    def union(self, left: int, right: int) -> None:
        a, b = self.find(left), self.find(right)
        if a != b:
            self._parent[max(a, b)] = min(a, b)


def deduplicate_by_secondary_ids(studies: Sequence[Study]) -> Dedup:
    """Count cross-registered records once, grouping them by shared secondary identifiers (contract 18.7).

    The representative of a group is the lowest NCT id (the earliest registration), chosen because it does
    not depend on which record happens to carry results: picking the record *with* results would push
    `percent_with_results` up by construction. A group counts as carrying results when any of its records
    does, and a status disagreement inside a group is flagged rather than averaged away.

    Two kinds of duplicate are removed and BOTH are counted in `n_duplicates_removed`: the same NCT id
    arriving twice, and two NCT ids sharing a secondary identifier. Counting only the second kind left
    `n_records_read - n_duplicates_removed` not equal to the number of trials, which is a count that
    invites the reader to check it and find it wrong.
    """
    unique_studies: list[Study] = []
    seen: set[str] = set()
    for study in studies:  # the same NCT id twice in one page is a duplicate too
        if study.nct_id.upper() in seen:
            continue
        seen.add(study.nct_id.upper())
        unique_studies.append(study)
    repeated = len(studies) - len(unique_studies)

    union = _Union(len(unique_studies))
    by_id: dict[str, int] = {}
    id_sets = [_study_secondary_ids(study) for study in unique_studies]
    for index, ids in enumerate(id_sets):
        for secondary in sorted(ids):
            first = by_id.setdefault(secondary, index)
            if first != index:
                union.union(first, index)

    clusters: dict[int, list[int]] = {}
    for index in range(len(unique_studies)):
        clusters.setdefault(union.find(index), []).append(index)

    records: list[TrialRecord] = []
    groups: list[DuplicateGroup] = []
    removed = 0
    for members in sorted(clusters.values(), key=lambda rows: min(rows)):
        group_studies = sorted((unique_studies[index] for index in members), key=lambda s: s.nct_id)
        representative = group_studies[0]
        statuses = tuple(dict.fromkeys((study.overall_status or "").upper() for study in group_studies))
        conflict = len(statuses) > 1
        merged = tuple(study.nct_id for study in group_studies[1:])
        if merged:
            removed += len(merged)
            shared = sorted(set.intersection(*[_study_secondary_ids(study) for study in group_studies]) or set())
            if not shared:  # merged through a chain rather than one id all of them share
                shared = sorted({sid for study in group_studies for sid in _study_secondary_ids(study)})
            groups.append(
                DuplicateGroup(
                    nct_ids=tuple(study.nct_id for study in group_studies),
                    shared_ids=tuple(shared[:8]),
                    representative=representative.nct_id,
                    status_conflict=conflict,
                    statuses=statuses,
                )
            )
        records.append(
            TrialRecord(
                nct_id=representative.nct_id,
                overall_status=representative.overall_status,
                phases=representative.phases,
                sponsor_class=(representative.lead_sponsor_class or _NOT_STATED).upper(),
                lead_sponsor=representative.lead_sponsor,
                has_results=any(study.has_results for study in group_studies),
                enrollment_count=representative.enrollment_count,
                enrollment_type=representative.enrollment_type,
                merged_nct_ids=merged,
                status_conflict=conflict,
            )
        )
    if removed or repeated:
        logger.info(
            "de-duplicated %d ClinicalTrials.gov record(s) by shared secondary id and %d repeated NCT id(s)",
            removed, repeated,
        )
    return Dedup(
        records=tuple(records),
        groups=tuple(groups[:MAX_DUPLICATE_GROUPS]),
        n_records_read=len(studies),
        n_duplicates_removed=removed + repeated,
        n_repeated_ids_removed=repeated,
    )


# --------------------------------------------------------------------------------- the counts (18.7)


class Count(BaseModel):
    """One counted value: the registry's own key and how many trials carry it."""

    model_config = ConfigDict(extra="forbid")

    key: str = Field(min_length=1, max_length=64)
    n: int = Field(ge=0)


class Enrolment(BaseModel):
    """Enrolment counted by type, never across types (contract 18.7's estimated-versus-actual caveat)."""

    model_config = ConfigDict(extra="forbid")

    n_actual: int = Field(default=0, ge=0)
    n_estimated: int = Field(default=0, ge=0)
    n_type_not_stated: int = Field(default=0, ge=0)
    n_no_number: int = Field(default=0, ge=0)
    total_actual: int = Field(default=0, ge=0)
    total_estimated: int = Field(default=0, ge=0)


class Landscape(BaseModel):
    """What a set of registry records counts up to, with its caveats and every denominator stated."""

    model_config = ConfigDict(extra="forbid")

    n_records_read: int = Field(default=0, ge=0)
    n_trials: int = Field(default=0, ge=0)  # after de-duplication: the denominator for every count below
    #: Repeated NCT ids plus records merged on a shared secondary id, so the three numbers above add up.
    n_duplicates_removed: int = Field(default=0, ge=0)
    duplicate_groups: tuple[DuplicateGroup, ...] = ()
    by_phase: tuple[Count, ...] = ()
    by_status: tuple[Count, ...] = ()
    by_sponsor_class: tuple[Count, ...] = ()
    n_phase_not_applicable: int = Field(default=0, ge=0)
    n_phase_not_stated: int = Field(default=0, ge=0)
    n_unknown_status: int = Field(default=0, ge=0)
    n_completed: int = Field(default=0, ge=0)
    #: Among COMPLETED trials only -- the denominator of `percent_with_results` (contract 18.7).
    n_with_results: int = Field(default=0, ge=0)
    percent_with_results: float | None = None
    percent_with_results_denominator: int = Field(default=0, ge=0)
    #: Records carrying results whatever their status, with its own denominator (`n_trials`).
    n_with_results_any_status: int = Field(default=0, ge=0)
    enrolment: Enrolment = Enrolment()
    #: The registry's own `totalCount` for the query, when a provenance was supplied: the real denominator
    #: for how much of the registry these counts cover.
    registry_total_count: int | None = None
    truncated: bool = False
    statements: tuple[str, ...] = ()
    caveats: tuple[str, ...] = LANDSCAPE_CAVEATS
    data_timestamp: str = ""
    api_version: str = ""
    # Counts read off curated registry records are database facts (owner's ruling, contract 18.41).
    evidence_tier: Literal["database"] = DATABASE_TIER
    tool_version: str = LANDSCAPE_TOOL_VERSION


def _counts(values: Iterable[str], *, limit: int = MAX_COUNT_ROWS) -> tuple[Count, ...]:
    """Count the values, most frequent first, ties by key, capped."""
    tally: dict[str, int] = {}
    for value in values:
        key = (value or _NOT_STATED).strip().upper() or _NOT_STATED
        tally[key] = tally.get(key, 0) + 1
    ordered = sorted(tally.items(), key=lambda row: (-row[1], row[0]))
    return tuple(Count(key=key, n=n) for key, n in ordered[:limit])


def _phase_counts(records: Sequence[TrialRecord]) -> tuple[tuple[Count, ...], int, int]:
    """(counts by declared phase, records whose phase is the `NA` placeholder, records with no phase)."""
    declared: list[str] = []
    not_applicable = 0
    not_stated = 0
    for record in records:
        phases = [phase.upper() for phase in record.phases if phase]
        if PHASE_NOT_APPLICABLE in phases:
            not_applicable += 1
        real = [phase for phase in phases if phase != PHASE_NOT_APPLICABLE]
        if not phases:
            not_stated += 1
        declared.extend(real)
    return _counts(declared), not_applicable, not_stated


def _enrolment(records: Sequence[TrialRecord]) -> Enrolment:
    """Enrolment counted by ESTIMATED / ACTUAL / not stated, with the two totals kept apart."""
    actual = estimated = 0
    n_actual = n_estimated = n_not_stated = n_missing = 0
    for record in records:
        if record.enrollment_count is None:
            n_missing += 1
            continue
        kind = (record.enrollment_type or "").upper()
        if kind == "ACTUAL":
            n_actual += 1
            actual += max(0, record.enrollment_count)
        elif kind == "ESTIMATED":
            n_estimated += 1
            estimated += max(0, record.enrollment_count)
        else:
            n_not_stated += 1
    return Enrolment(
        n_actual=n_actual,
        n_estimated=n_estimated,
        n_type_not_stated=n_not_stated,
        n_no_number=n_missing,
        total_actual=actual,
        total_estimated=estimated,
    )


def _count_statement(dedup: Dedup, data_timestamp: str, provenance: CtProvenance | None) -> str:
    """How many records were read, how many distinct trials they are, and out of what registry total."""
    total = (
        f" ClinicalTrials.gov reported totalCount {provenance.total_count} for the query that produced them."
        if provenance is not None and provenance.total_count is not None
        else ""
    )
    more = (
        " More records match the query than were read, so these counts cover the rows read and not the "
        "whole result set."
        if provenance is not None and provenance.truncated
        else ""
    )
    return checked_statement(
        f"{dedup.n_records_read} ClinicalTrials.gov record(s) were read and count as "
        f"{len(dedup.records)} distinct trial(s) after merging {dedup.n_duplicates_removed} duplicate "
        f"record(s) ({dedup.n_repeated_ids_removed} the same NCT id more than once, the rest sharing a "
        f"secondary identifier). Every count below is over those "
        f"{len(dedup.records)} trial(s), as of the snapshot dated {data_timestamp or 'not reported'}."
        f"{total}{more}"
    )


def _results_statement(n_completed: int, n_with_results: int, percent: float | None) -> str:
    """The posted-results proportion with its denominator in the sentence (contract 18.7)."""
    if n_completed == 0:
        return checked_statement(
            "No record in this set carries registry status COMPLETED, so no proportion of completed trials "
            "with posted results is reported: a percentage without a denominator would be meaningless."
        )
    return checked_statement(
        f"{n_with_results} of the {n_completed} trial(s) whose registry status is COMPLETED carry posted "
        f"results ({percent}% of {n_completed} completed trial(s); the denominator is completed trials "
        "only, not every trial in this set). A record without posted results says nothing about what the "
        "trial found."
    )


def _unknown_status_statement(n_unknown: int, n_trials: int) -> str:
    """How many records the registry itself marks UNKNOWN, with the denominator."""
    return checked_statement(
        f"{n_unknown} of {n_trials} trial(s) carry the registry's own status {quoted(UNKNOWN_STATUS)}, "
        "which means ClinicalTrials.gov does not know the current status of that record. In the 2018 "
        "analysis of the registry about 9.4% of records were in that state."
    )


def _phase_statement(by_phase: Sequence[Count], not_applicable: int, not_stated: int, n_trials: int) -> str:
    """The phase counts, with the warning that they can exceed the number of trials."""
    listed = ", ".join(f"{count.key} {count.n}" for count in by_phase) or "none declared"
    return checked_statement(
        f"Phases declared in the structured field (designModule.phases) across {n_trials} trial(s): "
        f"{listed}. {not_applicable} record(s) carry the registry placeholder {quoted(PHASE_NOT_APPLICABLE)} "
        f"('Not Applicable': not a phased drug trial), and {not_stated} record(s) declare no phase at all. "
        "A record may declare more than one phase, so these counts can add up to more than the number of "
        "trials; phase is never read from a title."
    )


def _enrolment_statement(enrolment: Enrolment) -> str:
    """The enrolment totals, each with its own type, never added together."""
    return checked_statement(
        f"Enrolment as recorded: {enrolment.n_actual} trial(s) report an ACTUAL count totalling "
        f"{enrolment.total_actual} participant(s), {enrolment.n_estimated} report an ESTIMATED (planned) "
        f"count totalling {enrolment.total_estimated}, {enrolment.n_type_not_stated} give a number without "
        f"its type and {enrolment.n_no_number} give no number. The actual and estimated totals are "
        "reported apart and are never added: a planned number is not a number of participants."
    )


def landscape_counts(
    studies: Sequence[Study], *, provenance: CtProvenance | None = None
) -> Landscape:
    """Counts by phase, status and sponsor class over de-duplicated registry records (contract 18.7).

    De-duplication runs first and every count is taken from its output, so no number here describes a list
    that was later trimmed. `percent_with_results` is over trials whose registry status is COMPLETED only,
    and its denominator travels both in `percent_with_results_denominator` and in the sentence beside it.
    Passing the `CtProvenance` of the search adds the registry's own `totalCount`, which is the denominator
    for how much of the registry these counts cover.
    """
    dedup = deduplicate_by_secondary_ids(studies)
    records = dedup.records
    data_timestamp = next((study.data_timestamp for study in studies if study.data_timestamp), "")
    api_version = next((study.api_version for study in studies if study.api_version), "")
    if provenance is not None and provenance.data_timestamp:
        data_timestamp = provenance.data_timestamp
        api_version = provenance.api_version or api_version

    by_phase, not_applicable, not_stated = _phase_counts(records)
    by_status = _counts(record.overall_status for record in records)
    by_sponsor = _counts(record.sponsor_class for record in records)
    completed = [record for record in records if record.is_completed]
    with_results = [record for record in completed if record.has_results]
    denominator = len(completed)
    percent = round(100.0 * len(with_results) / denominator, 1) if denominator else None
    enrolment = _enrolment(records)
    n_unknown = sum(1 for record in records if record.status_is_unknown)

    statements = (
        _count_statement(dedup, data_timestamp, provenance),
        _results_statement(denominator, len(with_results), percent),
        _unknown_status_statement(n_unknown, len(records)),
        _phase_statement(by_phase, not_applicable, not_stated, len(records)),
        _enrolment_statement(enrolment),
    )
    return Landscape(
        n_records_read=dedup.n_records_read,
        n_trials=len(records),
        n_duplicates_removed=dedup.n_duplicates_removed,
        duplicate_groups=dedup.groups,
        by_phase=by_phase,
        by_status=by_status,
        by_sponsor_class=by_sponsor,
        n_phase_not_applicable=not_applicable,
        n_phase_not_stated=not_stated,
        n_unknown_status=n_unknown,
        n_completed=denominator,
        n_with_results=len(with_results),
        percent_with_results=percent,
        percent_with_results_denominator=denominator,
        n_with_results_any_status=sum(1 for record in records if record.has_results),
        enrolment=enrolment,
        registry_total_count=provenance.total_count if provenance is not None else None,
        truncated=bool(provenance.truncated) if provenance is not None else False,
        statements=statements,
        data_timestamp=data_timestamp,
        api_version=api_version,
    )


def landscape_numbers(landscape: Landscape) -> Mapping[str, float | int | None]:
    """The landscape's numbers by name, for a caller that has to check a sentence against them."""
    return {
        "n_records_read": landscape.n_records_read,
        "n_trials": landscape.n_trials,
        "n_duplicates_removed": landscape.n_duplicates_removed,
        "n_unknown_status": landscape.n_unknown_status,
        "n_completed": landscape.n_completed,
        "n_with_results": landscape.n_with_results,
        "percent_with_results": landscape.percent_with_results,
        "percent_with_results_denominator": landscape.percent_with_results_denominator,
        "n_with_results_any_status": landscape.n_with_results_any_status,
        "registry_total_count": landscape.registry_total_count,
    }
