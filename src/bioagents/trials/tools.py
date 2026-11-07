"""Model-callable ClinicalTrials.gov tools for agent 14 (contract 18.8, binding rules 18.0, 18.7).

`ct_data_version`, `ct_search_studies`, `ct_get_study`, `ct_landscape_counts`, `ct_stop_reasons` and
`ct_primary_endpoints`. What the model may pass is a disease name spelled out, a drug or intervention name,
registry status and phase tokens, an NCT id, a row count and a `search_id` this run produced. Never a URL,
a field list, an Essie query expression or a page token: the queries are built in `trials.ctgov` and every
argument is validated by the input model before the tool body runs (rule 4).

Four output rules are load-bearing here:

* **Coverage is stated, always** (contract 18.0). Every result carries the snapshot's `dataTimestamp` and
  the coverage sentence from `trials.ctgov.coverage_statement`, which quotes the echoed query values so a
  legitimate disease name containing a banned stem -- "Heart Failure" -- cannot make the mandatory
  sentence raise. That defect happened once (contract 18.21) and the quoting is what stops it recurring.
* **A registry record is not a result.** Every sentence these tools write goes through `checked_statement`,
  so "failed", "ineffective", "efficacy", "proved", "was safe" and "worked" raise unless they sit inside a
  span quoted verbatim from the record. A terminated record is reported as "registry status TERMINATED;
  whyStopped text as recorded: ...".
* **The stop class comes from `trials.landscape`'s rules, not from the model**, and `ct_primary_endpoints`
  returns the structured outcome-measure fields only: it does not summarise them with the model in v1
  (contract 18.8).
* **Counts are taken over this run's recorded search**, through `TrialsLedger`, so a landscape is always
  over rows the agent really read and a percentage always travels with the denominator it was computed on.

`status`, the message, the statements and the notes serialise first and long bodies are trimmed from the
least important end, so a refusal or a caveat can never be truncated away (see `.claude/skills/write-a-tool`).
Every result carries `evidence_tier`, `licence`, `commercial_use_ok`, the API version, the data timestamp
and provenance (source, tool version, the query actually sent, the registry's `totalCount`, timestamp).
Steps are logged against the run's own id (rule 6).
"""
from __future__ import annotations

import logging
import re
import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator
from pydantic_core import to_json

from bioagents.config import Settings
from bioagents.genomics.cache import GenomicsHTTPClient
from bioagents.llm.errors import LLMError
from bioagents.steplog.logger import StepLogger
from bioagents.steplog.record import utcnow
from bioagents.tools import Tool, ToolContext
from bioagents.tools.registry import MAX_CONTENT_CHARS
from bioagents.trials.ctgov import (
    COVERAGE_NOTE,
    CTGOV_HOST,
    CTGOV_LICENCE,
    CTGOV_NOTES,
    CTGOV_SOURCE,
    DATABASE_TIER,
    MAX_STUDIES,
    NOT_FOUND_NOTE,
    PARTIAL_LIST_NOTE,
    STUDIES_URL,
    CtProvenance,
    CtVersion,
    Licence,
    Outcome,
    Study,
    StudyPage,
    TrialsQueryError,
    checked_statement,
    coverage_statement,
    ct_data_version,
    enrolment_statement,
    get_study,
    phase_statement,
    quoted,
    registry_status_statement,
    results_statement,
    search_studies,
    study_enums,
)
from bioagents.trials.landscape import (
    LANDSCAPE_CAVEATS,
    LANDSCAPE_TOOL_VERSION,
    PREDICTION_TIER,
    STOP_CLASS_CAVEAT,
    Landscape,
    StopReason,
    landscape_counts,
    stop_class_counts,
    stop_reasons,
)

logger = logging.getLogger(__name__)

TOOL_VERSION = "bioagents.trials/0.1"
SOURCE = CTGOV_SOURCE
# The registry cuts content at MAX_CONTENT_CHARS, which would leave invalid JSON; stay inside this budget.
MAX_OUTPUT_CHARS = MAX_CONTENT_CHARS - 1_000

MAX_STUDY_ROWS_SHOWN = 40
MAX_STOP_ROWS_SHOWN = 30
MAX_OUTCOMES_SHOWN = 10
_MAX_TEXT = 300

#: The default row count named in `ct_search_studies`'s description. The field itself is required, so the
#: model always states what it asked for (contract 15.13's "required field, default stated in the
#: description"), and the cap is the contract's own `max_studies` <= 1000.
DEFAULT_MAX_STUDIES = 100

Clock = Callable[[], datetime]
LoggerFactory = Callable[[str], StepLogger]

# Serialised first: if anything is cut, it is never the status, the sentences or the caveats.
_HEAD_KEYS: tuple[str, ...] = (
    "status",
    "message",
    "error_type",
    "error_detail",
    "rejected_value",
    "statements",
    "notes",
    "evidence_tier",
    "licence",
    "commercial_use_ok",
    "api_version",
    "data_timestamp",
    "search_id",
    "query_sent",
    "total_count",
    "returned",
    "truncated",
    "pages_read",
    "nct_id",
    "n_trials",
    "n_records_read",
    "n_duplicates_removed",
    "n_completed",
    "n_with_results",
    "percent_with_results",
    "percent_with_results_denominator",
    "n_with_results_any_status",
    "n_unknown_status",
    "stop_class_counts",
    "studies_shown",
    "stop_reasons_total",
    "stop_reasons_shown",
    "provenance",
)
# The long bodies, in the order they are emptied: the counts and the stop reasons are the point of the
# tools that return them, so a plain list of studies goes first.
_TRIMMABLE_KEYS: tuple[str, ...] = (
    "duplicate_groups",
    "studies",
    "secondary_outcomes",
    "primary_outcomes",
    "by_sponsor_class",
    "by_phase",
    "by_status",
    "stop_reasons",
)
#: How many rows of each body survive the balancing phase before anything is emptied: a result showing no
#: stop reason, or no status count, at all would be read as "there are none".
_ROW_FLOOR: dict[str, int] = {
    "duplicate_groups": 0,
    "studies": 3,
    "secondary_outcomes": 0,
    "primary_outcomes": 2,
    "by_sponsor_class": 3,
    "by_phase": 3,
    "by_status": 3,
    "stop_reasons": 3,
}
#: The counter that must follow a trimmed body, so a shortened list never reports the full page size.
_SHOWN_KEY: dict[str, str] = {"studies": "studies_shown", "stop_reasons": "stop_reasons_shown"}
_FLAG_MARGIN_CHARS = 500


# ---------------------------------------------------------------- inputs (rule 4: checked before the body)


class DataVersionInput(BaseModel):
    """Arguments for ct_data_version: none. The snapshot is whatever the registry currently serves."""

    model_config = ConfigDict(extra="forbid", strict=True)


class SearchStudiesInput(BaseModel):
    """Arguments the model may pass to ct_search_studies; every field is required (contract 15.13)."""

    model_config = ConfigDict(extra="forbid", strict=True)

    condition: str = Field(
        min_length=1,
        max_length=200,
        description=(
            "The disease spelled out in full, e.g. 'Alzheimer Disease', 'Parkinson Disease', "
            "'Amyotrophic Lateral Sclerosis'. An abbreviation (AD, ALS, PD, HD, MS) is REFUSED: "
            "query.cond=ALS silently returns records about other diseases."
        ),
    )
    intervention: str = Field(
        max_length=200,
        description="Drug, biologic or procedure name, e.g. 'lecanemab' or 'BIIB122'. \"\" for any.",
    )
    status: str = Field(
        max_length=200,
        description=(
            "Registry status token(s) from /studies/enums, e.g. 'TERMINATED' or 'TERMINATED|WITHDRAWN' "
            "(separate several with | or ,). \"\" for any. Validated against the registry's live values."
        ),
    )
    phase: str = Field(
        max_length=32,
        description=(
            "One registry phase token from /studies/enums: NA, EARLY_PHASE1, PHASE1, PHASE2, PHASE3 or "
            "PHASE4. \"\" for any. Read from the structured field only, never from a title."
        ),
    )
    max_studies: int = Field(
        ge=1,
        le=MAX_STUDIES,
        description=f"How many records to read, 1 to {MAX_STUDIES}. Use {DEFAULT_MAX_STUDIES} unless you need more.",
    )

    @field_validator("condition")
    @classmethod
    def _not_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("must not be blank")
        return value


class NctIdInput(BaseModel):
    """One NCT id, for ct_get_study and ct_primary_endpoints."""

    model_config = ConfigDict(extra="forbid", strict=True)

    nct_id: str = Field(
        min_length=11,
        max_length=11,
        pattern=r"^NCT\d{8}$",
        description="A ClinicalTrials.gov registry id: NCT followed by exactly 8 digits, e.g. NCT02450006.",
    )


class SearchIdInput(BaseModel):
    """One search this run produced, for ct_landscape_counts and ct_stop_reasons."""

    model_config = ConfigDict(extra="forbid", strict=True)

    search_id: str = Field(
        min_length=2,
        max_length=4,
        pattern=r"^s[0-9]{1,3}$",
        description="The search_id ct_search_studies returned in this run, e.g. 's1'. Counts are over that search.",
    )


# ---------------------------------------------------------------- the ledger of this run's reads


class SearchRecord(BaseModel):
    """One `ct_search_studies` call of this run: what was asked and the records it returned."""

    model_config = ConfigDict(extra="forbid")

    search_id: str
    condition: str
    page: StudyPage

    @property
    def studies(self) -> tuple[Study, ...]:
        """The records the search read."""
        return self.page.studies

    @property
    def provenance(self) -> CtProvenance:
        """The query sent and the registry's own `totalCount` for it."""
        return self.page.provenance


class TrialsLedger:
    """Every registry read, landscape and stop-reason batch of a run, so a report can only use real rows.

    The agentic layer checks the model's sentences against what is in here: a number that is not in a
    recorded result is not reportable, and a landscape is always over records this run actually read.
    """

    def __init__(self) -> None:
        self._searches: dict[str, list[SearchRecord]] = {}
        self._studies: dict[str, dict[str, Study]] = {}
        self._landscapes: dict[str, list[Landscape]] = {}
        self._stop_reasons: dict[str, list[StopReason]] = {}
        self._versions: dict[str, list[CtVersion]] = {}
        self._lock = threading.Lock()  # tools run in worker threads

    def record_search(self, run_id: str, condition: str, page: StudyPage) -> SearchRecord:
        """Keep one search and give it the id the model uses to count over it."""
        with self._lock:
            searches = self._searches.setdefault(run_id, [])
            record = SearchRecord(search_id=f"s{len(searches) + 1}", condition=condition, page=page)
            searches.append(record)
            held = self._studies.setdefault(run_id, {})
            for study in page.studies:
                held.setdefault(study.nct_id, study)
            return record

    def searches(self, run_id: str) -> list[SearchRecord]:
        """The searches this run ran, oldest first."""
        with self._lock:
            return list(self._searches.get(run_id, []))

    def search(self, run_id: str, search_id: str) -> SearchRecord | None:
        """One recorded search by its id, or None when this run never ran it."""
        wanted = (search_id or "").strip().lower()
        for record in self.searches(run_id):
            if record.search_id == wanted:
                return record
        return None

    def record_study(self, run_id: str, study: Study) -> None:
        """Keep one full record, so an endpoint read does not have to ask the registry twice."""
        with self._lock:
            self._studies.setdefault(run_id, {})[study.nct_id] = study

    def study(self, run_id: str, nct_id: str) -> Study | None:
        """A record this run already read, or None."""
        with self._lock:
            return self._studies.get(run_id, {}).get((nct_id or "").strip().upper())

    def studies(self, run_id: str) -> list[Study]:
        """Every record this run read, in the order they were first seen."""
        with self._lock:
            return list(self._studies.get(run_id, {}).values())

    def record_landscape(self, run_id: str, landscape: Landscape) -> None:
        """Keep one computed landscape."""
        with self._lock:
            self._landscapes.setdefault(run_id, []).append(landscape)

    def landscapes(self, run_id: str) -> list[Landscape]:
        """The landscapes this run computed, oldest first."""
        with self._lock:
            return list(self._landscapes.get(run_id, []))

    def record_stop_reasons(self, run_id: str, reasons: list[StopReason]) -> None:
        """Keep the stop reasons of one call."""
        with self._lock:
            self._stop_reasons.setdefault(run_id, []).extend(reasons)

    def stop_reasons(self, run_id: str) -> list[StopReason]:
        """Every stop reason this run classified."""
        with self._lock:
            return list(self._stop_reasons.get(run_id, []))

    def record_version(self, run_id: str, version: CtVersion) -> None:
        """Keep the snapshot this run read."""
        with self._lock:
            self._versions.setdefault(run_id, []).append(version)

    def data_timestamp(self, run_id: str) -> str:
        """The snapshot `dataTimestamp` this run saw, from any read; "" when nothing was read."""
        with self._lock:
            versions = list(self._versions.get(run_id, []))
            searches = list(self._searches.get(run_id, []))
        for version in versions:
            if version.data_timestamp:
                return version.data_timestamp
        for record in searches:
            if record.provenance.data_timestamp:
                return record.provenance.data_timestamp
        return ""


# ---------------------------------------------------------------- output helpers


def _clip(text: Any, limit: int = _MAX_TEXT) -> str:
    """Shorten free text echoed back to the model (whitespace collapsed, ellipsis when cut)."""
    if text is None:
        return ""
    value = " ".join(str(text).split())
    return value if len(value) <= limit else value[: limit - 3] + "..."


def _clip_or_none(text: Any, limit: int = _MAX_TEXT) -> str | None:
    """As `_clip`, but a missing field stays absent instead of becoming the string "None"."""
    clipped = _clip(text, limit)
    return clipped or None


def _json_chars(value: Any) -> int:
    """Length of the JSON the registry will make of `value`."""
    return len(to_json(value, fallback=str, inf_nan_mode="null").decode("utf-8"))


def _ordered(payload: dict[str, Any]) -> dict[str, Any]:
    """Status, sentences and caveats first, then scalars, then the long bodies in trim order."""
    ordered: dict[str, Any] = {key: payload[key] for key in _HEAD_KEYS if key in payload}
    for key, value in payload.items():
        if key not in ordered and key not in _TRIMMABLE_KEYS:
            ordered[key] = value
    for key in reversed(_TRIMMABLE_KEYS):  # the body that matters most is written first
        if key in payload:
            ordered[key] = payload[key]
    return ordered


def _fit(payload: dict[str, Any]) -> dict[str, Any]:
    """Shrink a result into the output budget by dropping whole rows, keeping every body represented.

    Two phases, as in `targets.tools._fit`: shorten whichever body is currently longest but never below
    its floor, and only then empty bodies in trim order. Rows are dropped entire and the counts above
    stay complete, with the `*_shown` counters rewritten to the rows that really remain, so a cut list
    cannot look like a full one.
    """
    output = _ordered(payload)
    if _json_chars(output) <= MAX_OUTPUT_CHARS:
        return output
    limit = MAX_OUTPUT_CHARS - _FLAG_MARGIN_CHARS  # the flags added below must fit too
    omitted = dict.fromkeys(_TRIMMABLE_KEYS, 0)
    while _json_chars(output) > limit:
        shrinkable = [
            key
            for key in _TRIMMABLE_KEYS
            if isinstance(output.get(key), list) and len(output[key]) > _ROW_FLOOR.get(key, 0)
        ]
        if not shrinkable:
            break
        longest = max(shrinkable, key=lambda key: _json_chars(output[key]))
        output[longest] = output[longest][:-1]
        omitted[longest] += 1
    for key in _TRIMMABLE_KEYS:
        if _json_chars(output) <= limit:
            break
        rows = output.get(key)
        if isinstance(rows, list) and rows:
            omitted[key] += len(rows)
            output[key] = []
    for key, count in omitted.items():
        if count:
            output[f"{key}_truncated"] = True
            output[f"{key}_omitted"] = count
        counter = _SHOWN_KEY.get(key)
        if counter and counter in output and isinstance(output.get(key), list):
            output[counter] = len(output[key])
    if _json_chars(output) > MAX_OUTPUT_CHARS:
        logger.warning("a ClinicalTrials.gov tool result did not fit the output budget even after trimming")
        output["budget_note"] = "rows were dropped to fit the tool output limit; the counts above are complete"
    return output


def _study_row(study: Study, *, full: bool = False) -> dict[str, Any]:
    """One record as the model sees it: registry fields, clipped, with nothing inferred.

    The sponsor's free text (title, `whyStopped`, condition names) travels in body fields, which are data
    and are not word-checked: a title such as "Efficacy and Safety of X" is the sponsor's wording, not a
    sentence this code wrote.
    """
    row: dict[str, Any] = {
        "nct_id": study.nct_id,
        "brief_title": _clip(study.brief_title, 240),
        "overall_status": study.overall_status,
        "phases": list(study.phases),
        "phase_not_applicable": study.phase_not_applicable,
        "status_is_unknown": study.status_is_unknown,
        "has_results": study.has_results,
        "why_stopped_as_recorded": _clip_or_none(study.why_stopped, 400),
        "lead_sponsor": _clip_or_none(study.lead_sponsor, 160),
        "lead_sponsor_class": study.lead_sponsor_class,
        "enrollment_count": study.enrollment_count,
        "enrollment_type": study.enrollment_type,
        "study_type": study.study_type,
        "start_date": study.start_date,
        "completion_date": study.completion_date,
        "conditions": [_clip(name, 80) for name in study.conditions[:6]],
        "interventions": [
            {"type": item.type, "name": _clip(item.name, 120)} for item in study.interventions[:8]
        ],
    }
    if full:
        row.update(
            {
                "last_known_status": study.last_known_status,
                "primary_completion_date": study.primary_completion_date,
                "results_first_post_date": study.results_first_post_date,
                "last_update_post_date": study.last_update_post_date,
                "primary_purpose": study.primary_purpose,
                "allocation": study.allocation,
                "org_study_id": study.org_study_id,
                "secondary_ids": [
                    {"id": _clip(item.id, 80), "type": item.type} for item in study.secondary_ids[:10]
                ],
                "collaborators": [_clip(name, 120) for name in study.collaborators[:8]],
            }
        )
    return row


def _outcome_row(outcome: Outcome) -> dict[str, Any]:
    """One structured outcome measure, copied; never summarised (contract 18.8)."""
    return {
        "measure": _clip(outcome.measure, 400),
        "description": _clip_or_none(outcome.description, 600),
        "time_frame": _clip_or_none(outcome.time_frame, 200),
    }


def _stop_row(reason: StopReason) -> dict[str, Any]:
    """One stop reason: the registry's text with its tier, and our class with its rule and its tier."""
    return {
        "nct_id": reason.nct_id,
        "overall_status": reason.overall_status,
        "last_known_status": reason.last_known_status,
        "why_stopped_as_recorded": _clip_or_none(reason.why_stopped, 400),
        "why_stopped_tier": reason.why_stopped_tier,
        "stop_class": reason.classification.stop_class,
        "stop_class_rule": reason.classification.rule,
        "stop_class_matched_phrase": reason.classification.matched_phrase,
        "discounted_safety_phrases": list(reason.classification.discounted_safety_phrases),
        "stop_class_tier": reason.stop_class_tier,
        "statement": reason.statement,
    }


def _count_rows(counts: Any) -> list[dict[str, Any]]:
    """Count rows as plain objects."""
    return [{"key": count.key, "n": count.n} for count in counts]


# ---------------------------------------------------------------- shared support


class _Support:
    """The client, settings, step logging, the clock and the ledger shared by agent 14's six tools."""

    def __init__(
        self,
        http: GenomicsHTTPClient,
        *,
        ledger: TrialsLedger,
        settings: Settings | None,
        logger_factory: LoggerFactory | None,
        now: Clock,
    ) -> None:
        self.http = http
        self.ledger = ledger
        self.settings = settings
        self.logger_factory = logger_factory
        self.now = now
        self._loggers: dict[str, StepLogger] = {}
        self._lock = threading.Lock()

    def step_logger(self, ctx: ToolContext) -> StepLogger | None:
        """One StepLogger per run id, so every step is logged against its own run (rule 6)."""
        if self.logger_factory is None:
            return None
        with self._lock:
            existing = self._loggers.get(ctx.run_id)
            if existing is not None:
                return existing
        try:
            built = self.logger_factory(ctx.run_id)
        except Exception as exc:  # logging must never break a lookup
            logger.warning("could not build a step logger (%s)", type(exc).__name__)
            return None
        with self._lock:
            return self._loggers.setdefault(ctx.run_id, built)

    @contextmanager
    def timed(
        self, ctx: ToolContext, kind: Literal["tool", "guard"], name: str, inputs: dict[str, Any]
    ) -> Iterator[None]:
        """Time and log one internal step; works with or without a step logger."""
        step_logger = self.step_logger(ctx)
        if step_logger is None:
            yield
            return
        with step_logger.timed(kind, name, inputs):
            yield

    def log(self, ctx: ToolContext, name: str, inputs: dict[str, Any], **fields: Any) -> None:
        """Log one finished step (a guard decision or an outcome) against this run."""
        step_logger = self.step_logger(ctx)
        if step_logger is None:
            return
        try:
            step_logger.log("guard", name, inputs, **fields)
        except Exception as exc:  # a broken sink is never the lookup's problem
            logger.warning("step logging failed (%s)", type(exc).__name__)

    def provenance(
        self,
        parameters: dict[str, Any],
        *,
        tool_version: str = TOOL_VERSION,
        ct: CtProvenance | None = None,
    ) -> dict[str, Any]:
        """Source, tool version, the parameters, the query actually sent and the registry's totalCount."""
        out: dict[str, Any] = {
            "source": SOURCE,
            "endpoint": STUDIES_URL,
            "tool_version": tool_version,
            "parameters": parameters,
            "timestamp": self.now().isoformat(),
        }
        if ct is not None:
            # The query sent and the totalCount are both recorded so a human can see what was asked
            # (contract 18.6).
            out.update(
                {
                    "query_sent": dict(ct.query),
                    "total_count": ct.total_count,
                    "returned": ct.returned,
                    "truncated": ct.truncated,
                    "pages_read": ct.pages_read,
                    "api_version": ct.api_version,
                    "data_timestamp": ct.data_timestamp,
                    "retrieved_at": ct.retrieved_at,
                }
            )
        return out

    def result(
        self,
        status: str,
        message: str,
        *,
        provenance: dict[str, Any],
        statements: list[str] | None = None,
        notes: list[str] | None = None,
        body: dict[str, Any] | None = None,
        evidence_tier: str = DATABASE_TIER,
        licence: Licence = CTGOV_LICENCE,
        data_timestamp: str = "",
        api_version: str = "",
    ) -> dict[str, Any]:
        """One tool result in the fixed shape: status first, wording checked, fitted to the budget."""
        payload: dict[str, Any] = {
            "status": status,
            "message": checked_statement(_clip(message, 1_200)),
            "statements": [checked_statement(statement) for statement in statements or []],
            "notes": list(notes or CTGOV_NOTES),
            "evidence_tier": evidence_tier,
            "licence": licence.licence,
            "commercial_use_ok": licence.commercial_use_ok,
            "api_version": api_version,
            "data_timestamp": data_timestamp,
            "provenance": provenance,
        }
        payload.update(body or {})
        return _fit(payload)

    def refusal(
        self, exc: Exception, message: str, *, provenance: dict[str, Any], rejected: str = ""
    ) -> dict[str, Any]:
        """An argument this layer will not send, reported as a refusal with the reason as data.

        A refusal is not a "not found": nothing was asked of the registry, so the not-found note would be
        a false statement about what ClinicalTrials.gov holds.
        """
        # The rejected value and the exception text travel in body fields, which are not word-checked:
        # they are the model's text and the guard's own wording, not a sentence this code asserts.
        return self.result(
            "refused",
            message,
            provenance=provenance,
            notes=list(CTGOV_NOTES),
            body={
                "rejected_value": _clip(rejected, 200),
                "error_detail": _clip(exc, 300),
                "nothing_was_sent": True,
            },
        )

    def failure(self, exc: Exception, *, provenance: dict[str, Any], ctx: ToolContext, tool: str) -> dict[str, Any]:
        """A failed read reported as an error, never as "not found".

        The message is deliberately worded off the `fail` stem. `result` runs every message through
        `checked_statement`, whose ban covers `fail(s|ed|ing|ure)?`, so the obvious sentence ("the read
        failed") made this one code path raise `ValueError` and an HTTP error escaped every read tool as an
        exception instead of the error result 15.10 requires. The guard is right to ban the word in a
        sentence about a trial; it is our own wording that had to change (contract 18.21's lesson again).

        `NOT_FOUND_NOTE` is deliberately NOT attached (owner's decision 2026-11-06). It reads "the registry
        does not hold a record matching this query", which contradicts this result's own message: nothing
        was learned about what the registry holds. Contract 18.1 keeps an empty list and an error apart --
        an absence is `not_found`, never an error -- so the notes must not say both at once. While this path
        raised instead of returning, the contradiction was unreachable and nobody saw it.
        """
        logger.warning("%s did not complete (%s)", tool, type(exc).__name__)
        self.log(ctx, f"{tool}:error", {"error_type": type(exc).__name__}, error=_clip(exc, 400))
        return self.result(
            "error",
            "The ClinicalTrials.gov read did not complete. Nothing follows from this: it is an error, not an "
            "absence of records and not a result. See error_type and error_detail.",
            provenance=provenance,
            notes=list(CTGOV_NOTES),
            body={"error_type": type(exc).__name__, "error_detail": _clip(exc, 300)},
        )


def _status_tokens(value: str) -> list[str]:
    """The status tokens in one argument ("TERMINATED|WITHDRAWN" or "terminated, withdrawn")."""
    return [token for token in re.split(r"[|,;]", value or "") if token.strip()]


#: Used when `coverage_statement` cannot be written for a query. Coverage is unconditional (contract 18.0),
#: so it is stated in full rather than omitted.
COVERAGE_FALLBACK = (
    "Coverage could not be stated from this query's own values, so it is stated in full here instead. "
    + COVERAGE_NOTE
)


def _coverage(provenance: CtProvenance) -> str:
    """The coverage sentence for one query; never raises (contract 18.0, and the defect of 18.21 item 2).

    `coverage_statement` quotes the echoed query values precisely so that a legitimate disease name holding
    a banned stem -- "Heart Failure" -- cannot make the mandatory sentence raise. That bug happened once and
    cost a whole answer its coverage, so this wrapper exists as well: if the sentence cannot be written, the
    fixed note is used and the failure is logged. Coverage is never simply absent.
    """
    try:
        return coverage_statement(provenance)
    except ValueError:
        logger.warning("a coverage sentence could not be written for a ClinicalTrials.gov query")
        return COVERAGE_FALLBACK


# ---------------------------------------------------------------- ct_data_version


def make_ct_data_version_tool(support: _Support) -> Tool:
    """Build `ct_data_version`: the API version and the `dataTimestamp` every other answer is as of."""

    def run(args: BaseModel, ctx: ToolContext) -> dict[str, Any]:
        assert isinstance(args, DataVersionInput)
        provenance = support.provenance({})
        try:
            with support.timed(ctx, "tool", "ctgov_version", {}):
                version = ct_data_version(support.http)
        except (LLMError, ValueError, TypeError, OSError) as exc:
            return support.failure(exc, provenance=provenance, ctx=ctx, tool="ct_data_version")
        support.ledger.record_version(ctx.run_id, version)
        return support.result(
            "ok",
            f"ClinicalTrials.gov API {version.api_version}, data snapshot {version.data_timestamp}.",
            provenance=provenance,
            statements=[
                checked_statement(
                    f"Every ClinicalTrials.gov field in this run is as of the snapshot dataTimestamp "
                    f"{version.data_timestamp} (API {version.api_version}). {COVERAGE_NOTE}"
                )
            ],
            data_timestamp=version.data_timestamp,
            api_version=version.api_version,
        )

    return Tool(
        name="ct_data_version",
        description=(
            "The ClinicalTrials.gov API version and the dataTimestamp of the data snapshot behind every "
            "field this run quotes. Takes no arguments. State that timestamp in your report: a registry "
            "record is what a sponsor entered by that moment, it can change afterwards, and a count is "
            "only true of that snapshot."
        ),
        input_model=DataVersionInput,
        fn=run,
        timeout_s=60.0,
    )


# ---------------------------------------------------------------- ct_search_studies


def _search_statements(record: SearchRecord) -> list[str]:
    """The sentences every search answer carries: coverage first, then what the rows are and are not."""
    page = record.page
    statements = [_coverage(page.provenance)]  # mandatory (contract 18.0)
    if page.studies:
        statements.append(
            checked_statement(
                f"{len(page.studies)} ClinicalTrials.gov record(s) were read for this query and recorded as "
                f"search {quoted(record.search_id)}; count over them with ct_landscape_counts and read their "
                "stop texts with ct_stop_reasons. Each row is a registry record, not a result: the status, "
                "the phase, the enrolment and the whyStopped text are what the sponsor entered."
            )
        )
    else:
        statements.append(
            checked_statement(
                "ClinicalTrials.gov returned no record for this query. That is an answer about the registry "
                "and nothing else: it is not evidence that no such trial was run, and not a result."
            )
        )
    return statements


def make_ct_search_studies_tool(support: _Support) -> Tool:
    """Build `ct_search_studies`: the records the registry holds for a condition, recorded in the ledger."""

    def run(args: BaseModel, ctx: ToolContext) -> dict[str, Any]:
        assert isinstance(args, SearchStudiesInput)
        statuses = _status_tokens(args.status)
        parameters: dict[str, Any] = {
            "condition": _clip(args.condition, 200),
            "intervention": _clip(args.intervention, 200),
            "status": statuses,
            "phase": _clip(args.phase, 32),
            "max_studies": args.max_studies,
        }
        provenance = support.provenance(parameters)
        try:
            with support.timed(ctx, "tool", "ctgov_search", parameters):
                page = search_studies(
                    support.http,
                    condition=args.condition,
                    intervention=args.intervention.strip() or None,
                    status=statuses or None,
                    phase=args.phase.strip() or None,
                    max_studies=args.max_studies,
                    now=support.now,
                )
        except TrialsQueryError as exc:
            support.log(ctx, "ct_search_studies:refused", {"reason": type(exc).__name__})
            return support.refusal(
                exc,
                "That query was refused before anything was sent to ClinicalTrials.gov. See error_detail: "
                "name the disease in full rather than by abbreviation, and use the registry's own status "
                "and phase tokens.",
                provenance=provenance,
                rejected=args.condition,
            )
        except (LLMError, ValueError, TypeError, OSError) as exc:
            return support.failure(exc, provenance=provenance, ctx=ctx, tool="ct_search_studies")
        record = support.ledger.record_search(ctx.run_id, args.condition.strip(), page)
        ct = page.provenance
        rows = [_study_row(study) for study in page.studies[:MAX_STUDY_ROWS_SHOWN]]
        notes = [*CTGOV_NOTES, PARTIAL_LIST_NOTE] if ct.truncated else list(CTGOV_NOTES)
        if not page.studies:
            notes.append(NOT_FOUND_NOTE)
        support.log(
            ctx,
            "ct_search_studies:read",
            parameters,
            output={"search_id": record.search_id, "returned": ct.returned, "total_count": ct.total_count},
        )
        return support.result(
            "ok" if page.studies else "not_found",
            f"ClinicalTrials.gov holds {ct.total_count if ct.total_count is not None else 'an unreported number of'} "
            f"record(s) matching this query; {ct.returned} were read as search {quoted(record.search_id)}.",
            provenance=support.provenance(parameters, ct=ct),
            statements=_search_statements(record),
            notes=notes,
            body={
                "search_id": record.search_id,
                "query_sent": dict(ct.query),
                "total_count": ct.total_count,
                "returned": ct.returned,
                "truncated": ct.truncated,
                "pages_read": ct.pages_read,
                "studies_shown": len(rows),
                "studies": rows,
            },
            data_timestamp=ct.data_timestamp,
            api_version=ct.api_version,
        )

    return Tool(
        name="ct_search_studies",
        description=(
            "Search ClinicalTrials.gov for the records a condition (and optionally an intervention, a "
            "registry status and a phase) matches, and record them in this run as a search_id you can then "
            "count over. The condition must be the disease spelled out: an abbreviation such as ALS or AD "
            "is refused, because query.cond=ALS silently returns records about other diseases. Status and "
            "phase are validated against the values the registry publishes live, and phase is read only "
            "from the structured field. Every answer carries the snapshot dataTimestamp, the query actually "
            "sent and the registry's own totalCount. A registry record is what the sponsor entered, not a "
            "result; an empty answer means the registry holds no matching record, never that no such trial "
            "exists."
        ),
        input_model=SearchStudiesInput,
        fn=run,
        timeout_s=240.0,
    )


# ---------------------------------------------------------------- ct_get_study


def make_ct_get_study_tool(support: _Support) -> Tool:
    """Build `ct_get_study`: one registry record in full, with its own fixed-template sentences."""

    def run(args: BaseModel, ctx: ToolContext) -> dict[str, Any]:
        assert isinstance(args, NctIdInput)
        parameters = {"nct_id": args.nct_id}
        provenance = support.provenance(parameters)
        try:
            with support.timed(ctx, "tool", "ctgov_get_study", parameters):
                study = get_study(support.http, args.nct_id, now=support.now)
        except TrialsQueryError as exc:
            return support.refusal(
                exc,
                "That is not a ClinicalTrials.gov id. Send NCT followed by eight digits.",
                provenance=provenance,
                rejected=args.nct_id,
            )
        except (LLMError, ValueError, TypeError, OSError) as exc:
            return support.failure(exc, provenance=provenance, ctx=ctx, tool="ct_get_study")
        if study is None:
            return support.result(
                "not_found",
                f"ClinicalTrials.gov holds no record with the id {quoted(args.nct_id)}.",
                provenance=provenance,
                notes=[*CTGOV_NOTES, NOT_FOUND_NOTE],
                body={"nct_id": args.nct_id},
            )
        support.ledger.record_study(ctx.run_id, study)
        enums = None
        try:
            enums = study_enums(support.http)  # the registry's own labels, so display cannot drift
        except (LLMError, ValueError, TypeError, OSError) as exc:
            logger.info("the registry's enum labels were unavailable (%s)", type(exc).__name__)
        statements = [
            registry_status_statement(study),
            phase_statement(study, enums),
            results_statement(study),
            enrolment_statement(study),
            checked_statement(
                f"ClinicalTrials.gov record {study.nct_id} is as of the snapshot dataTimestamp "
                f"{study.data_timestamp}. {COVERAGE_NOTE}"
            ),
        ]
        return support.result(
            "ok",
            f"ClinicalTrials.gov record {study.nct_id} as the sponsor entered it.",
            provenance=provenance,
            statements=statements,
            body={"nct_id": study.nct_id, "study": _study_row(study, full=True)},
            data_timestamp=study.data_timestamp,
            api_version=study.api_version,
        )

    return Tool(
        name="ct_get_study",
        description=(
            "One ClinicalTrials.gov record in full by its NCT id: registry status, the verbatim whyStopped "
            "text if any, the structured phase field, sponsor and collaborators, enrolment with its "
            "ESTIMATED/ACTUAL type, dates, secondary identifiers and whether results are posted. Every "
            "field is what the sponsor entered, with the snapshot's dataTimestamp. An id the registry does "
            "not hold is an absence, not a failure and not a result."
        ),
        input_model=NctIdInput,
        fn=run,
        timeout_s=120.0,
    )


# ---------------------------------------------------------------- ct_landscape_counts


def _no_such_search(support: _Support, ctx: ToolContext, search_id: str, provenance: dict[str, Any]) -> dict[str, Any]:
    """What a counting tool returns when the run never produced that search_id."""
    known = [record.search_id for record in support.ledger.searches(ctx.run_id)]
    return support.result(
        "refused",
        "No search with that id ran in this run, so there is nothing to count. Run ct_search_studies "
        "first and use the search_id it returns.",
        provenance=provenance,
        notes=list(CTGOV_NOTES),  # a refusal is not a "not found": nothing was asked of the registry
        body={
            "rejected_value": _clip(search_id, 32),
            "searches_in_this_run": known,
            "nothing_was_sent": True,
        },
    )


def make_ct_landscape_counts_tool(support: _Support) -> Tool:
    """Build `ct_landscape_counts`: counts by phase, status and sponsor class over one recorded search."""

    def run(args: BaseModel, ctx: ToolContext) -> dict[str, Any]:
        assert isinstance(args, SearchIdInput)
        parameters = {"search_id": args.search_id}
        provenance = support.provenance(parameters, tool_version=LANDSCAPE_TOOL_VERSION)
        record = support.ledger.search(ctx.run_id, args.search_id)
        if record is None:
            return _no_such_search(support, ctx, args.search_id, provenance)
        if not record.studies:
            return support.result(
                "not_found",
                f"Search {quoted(record.search_id)} read no record, so there is nothing to count.",
                provenance=support.provenance(parameters, tool_version=LANDSCAPE_TOOL_VERSION, ct=record.provenance),
                statements=[_coverage(record.provenance)],
                notes=[*CTGOV_NOTES, NOT_FOUND_NOTE],
                body={"search_id": record.search_id, "n_trials": 0},
                data_timestamp=record.provenance.data_timestamp,
                api_version=record.provenance.api_version,
            )
        with support.timed(ctx, "tool", "ctgov_landscape", parameters):
            landscape = landscape_counts(record.studies, provenance=record.provenance)
        support.ledger.record_landscape(ctx.run_id, landscape)
        support.log(
            ctx,
            "ct_landscape_counts:computed",
            parameters,
            output={
                "n_trials": landscape.n_trials,
                "n_completed": landscape.n_completed,
                "n_with_results": landscape.n_with_results,
                "percent_with_results": landscape.percent_with_results,
                "percent_with_results_denominator": landscape.percent_with_results_denominator,
            },
        )
        return support.result(
            "ok",
            f"Counts over the {landscape.n_trials} distinct trial(s) of search {quoted(record.search_id)}, "
            f"as of the snapshot dated {landscape.data_timestamp}.",
            provenance=support.provenance(parameters, tool_version=LANDSCAPE_TOOL_VERSION, ct=record.provenance),
            statements=[_coverage(record.provenance), *landscape.statements],
            notes=[*CTGOV_NOTES, *LANDSCAPE_CAVEATS],
            # Counts read off curated registry records are database facts (owner's ruling, contract 18.41).
            evidence_tier=landscape.evidence_tier,
            body={
                "search_id": record.search_id,
                "query_sent": dict(record.provenance.query),
                "total_count": record.provenance.total_count,
                "n_records_read": landscape.n_records_read,
                "n_trials": landscape.n_trials,
                "n_duplicates_removed": landscape.n_duplicates_removed,
                "n_completed": landscape.n_completed,
                "n_with_results": landscape.n_with_results,
                "percent_with_results": landscape.percent_with_results,
                "percent_with_results_denominator": landscape.percent_with_results_denominator,
                "n_with_results_any_status": landscape.n_with_results_any_status,
                "n_unknown_status": landscape.n_unknown_status,
                "n_phase_not_applicable": landscape.n_phase_not_applicable,
                "n_phase_not_stated": landscape.n_phase_not_stated,
                "enrolment": landscape.enrolment.model_dump(),
                "by_status": _count_rows(landscape.by_status),
                "by_phase": _count_rows(landscape.by_phase),
                "by_sponsor_class": _count_rows(landscape.by_sponsor_class),
                "duplicate_groups": [group.model_dump() for group in landscape.duplicate_groups],
            },
            data_timestamp=landscape.data_timestamp,
            api_version=landscape.api_version,
        )

    return Tool(
        name="ct_landscape_counts",
        description=(
            "Count the records of one search of this run by phase, registry status and sponsor class, with "
            "the number carrying posted results, the number the registry marks UNKNOWN, enrolment split "
            "into ESTIMATED and ACTUAL, and cross-registered records merged by shared secondary id. "
            "percent_with_results is over trials whose registry status is COMPLETED only and always travels "
            "with its denominator: quote both. Phase counts can add up to more than the number of trials, "
            "because a record may declare two phases. The counts are read off the registry records, so they are "
            "tier database, and they describe the rows read from one snapshot, not the set of trials that "
            "exist."
        ),
        input_model=SearchIdInput,
        fn=run,
        timeout_s=60.0,
    )


# ---------------------------------------------------------------- ct_stop_reasons


def make_ct_stop_reasons_tool(support: _Support) -> Tool:
    """Build `ct_stop_reasons`: the verbatim `whyStopped` texts of one search, each with a rule-based class."""

    def run(args: BaseModel, ctx: ToolContext) -> dict[str, Any]:
        assert isinstance(args, SearchIdInput)
        parameters = {"search_id": args.search_id}
        provenance = support.provenance(parameters, tool_version=LANDSCAPE_TOOL_VERSION)
        record = support.ledger.search(ctx.run_id, args.search_id)
        if record is None:
            return _no_such_search(support, ctx, args.search_id, provenance)
        with support.timed(ctx, "tool", "ctgov_stop_reasons", parameters):
            reasons = stop_reasons(record.studies)
        support.ledger.record_stop_reasons(ctx.run_id, reasons)
        counts = stop_class_counts(reasons)
        ct = record.provenance
        full_provenance = support.provenance(parameters, tool_version=LANDSCAPE_TOOL_VERSION, ct=ct)
        if not reasons:
            return support.result(
                "not_found",
                f"No record of search {quoted(record.search_id)} carries a whyStopped text or a stopped "
                "registry status.",
                provenance=full_provenance,
                statements=[_coverage(ct)],
                notes=[*CTGOV_NOTES, NOT_FOUND_NOTE, STOP_CLASS_CAVEAT],
                body={"search_id": record.search_id, "stop_reasons_shown": 0, "stop_reasons": []},
                data_timestamp=ct.data_timestamp,
                api_version=ct.api_version,
            )
        rows = [_stop_row(reason) for reason in reasons[:MAX_STOP_ROWS_SHOWN]]
        # The counts and the sentence are over every stopped record; only the rows shown are capped, and
        # `stop_reasons_total` beside `stop_reasons_shown` says so (the wave 6 denominator rule).
        summary = checked_statement(
            f"{len(reasons)} record(s) of search {quoted(record.search_id)} carry a stopped registry status "
            f"or a whyStopped text. This agent's rules class them as: "
            + ", ".join(f"`{name}` {n}" for name, n in counts.items())
            + ". The number of records is a database-tier count; the class, and so each count by class, is a "
            "label over the sponsor's words (tier computational_prediction) and `unclear` is the default; "
            "the text itself is the database-tier field beside it."
        )
        support.log(
            ctx,
            "ct_stop_reasons:classified",
            parameters,
            output={"n_reasons": len(reasons), "classes": dict(counts)},
        )
        return support.result(
            "ok",
            f"whyStopped texts of search {quoted(record.search_id)}, each quoted verbatim with the class "
            "this agent's rules assign to it.",
            provenance=full_provenance,
            statements=[_coverage(ct), summary],
            notes=[*CTGOV_NOTES, STOP_CLASS_CAVEAT],
            # The result's headline content is the class, which is ours, so its tier stays a prediction.
            # The per-field tiers say which parts are database facts (contract 18.41): the registry text and
            # the number of stopped records are; a count by class is a count of our labels, so it is not.
            evidence_tier=PREDICTION_TIER,
            body={
                "search_id": record.search_id,
                "derived_from": DATABASE_TIER,
                "stop_class_counts": dict(counts),
                "stop_class_counts_tier": PREDICTION_TIER,
                "stop_reasons_total": len(reasons),
                "stop_reasons_total_tier": DATABASE_TIER,
                "stop_reasons_shown": len(rows),
                "stop_reasons": rows,
            },
            data_timestamp=ct.data_timestamp,
            api_version=ct.api_version,
        )

    return Tool(
        name="ct_stop_reasons",
        description=(
            "The verbatim whyStopped text of every record in one search of this run that stopped, each with "
            "a class assigned by rules in code: unclear, administrative, recruitment, safety_signal_recorded "
            "or efficacy_readout_recorded. The class is not yours to choose and not a verdict: it is a label "
            "over the sponsor's words, tier computational_prediction, and `unclear` is the default, so an "
            "uninformative text such as 'Sponsor Decision' stays unclear. A terminated trial is reported as "
            "'registry status TERMINATED; whyStopped text as recorded: ...'. Never write that a trial or a "
            "drug failed, was ineffective or was safe: the registry records what a sponsor typed, not what "
            "happened to anyone."
        ),
        input_model=SearchIdInput,
        fn=run,
        timeout_s=60.0,
    )


# ---------------------------------------------------------------- ct_primary_endpoints


def make_ct_primary_endpoints_tool(support: _Support) -> Tool:
    """Build `ct_primary_endpoints`: the structured outcome-measure fields of one record, copied only."""

    def run(args: BaseModel, ctx: ToolContext) -> dict[str, Any]:
        assert isinstance(args, NctIdInput)
        parameters = {"nct_id": args.nct_id}
        provenance = support.provenance(parameters)
        study = support.ledger.study(ctx.run_id, args.nct_id)  # already read in this run: do not ask twice
        if study is None or not (study.primary_outcomes or study.secondary_outcomes):
            try:
                with support.timed(ctx, "tool", "ctgov_get_study", parameters):
                    study = get_study(support.http, args.nct_id, now=support.now)
            except TrialsQueryError as exc:
                return support.refusal(
                    exc,
                    "That is not a ClinicalTrials.gov id. Send NCT followed by eight digits.",
                    provenance=provenance,
                    rejected=args.nct_id,
                )
            except (LLMError, ValueError, TypeError, OSError) as exc:
                return support.failure(exc, provenance=provenance, ctx=ctx, tool="ct_primary_endpoints")
            if study is not None:
                support.ledger.record_study(ctx.run_id, study)
        if study is None:
            return support.result(
                "not_found",
                f"ClinicalTrials.gov holds no record with the id {quoted(args.nct_id)}.",
                provenance=provenance,
                notes=[*CTGOV_NOTES, NOT_FOUND_NOTE],
                body={"nct_id": args.nct_id},
            )
        primary = [_outcome_row(outcome) for outcome in study.primary_outcomes[:MAX_OUTCOMES_SHOWN]]
        secondary = [_outcome_row(outcome) for outcome in study.secondary_outcomes[:MAX_OUTCOMES_SHOWN]]
        if not primary and not secondary:
            return support.result(
                "not_found",
                f"ClinicalTrials.gov record {study.nct_id} lists no structured outcome measure. That is a "
                "gap in the record, not an absence of endpoints in the trial.",
                provenance=provenance,
                statements=[
                    checked_statement(
                        f"ClinicalTrials.gov record {study.nct_id} carries no primary or secondary outcome "
                        f"measure in its structured outcome fields, as of the snapshot dated "
                        f"{study.data_timestamp}. {COVERAGE_NOTE}"
                    )
                ],
                notes=[*CTGOV_NOTES, NOT_FOUND_NOTE],
                body={"nct_id": study.nct_id, "primary_outcomes": [], "secondary_outcomes": []},
                data_timestamp=study.data_timestamp,
                api_version=study.api_version,
            )
        statement = checked_statement(
            f"ClinicalTrials.gov record {study.nct_id} registers {len(study.primary_outcomes)} primary and "
            f"{len(study.secondary_outcomes)} secondary outcome measure(s) in its structured outcome "
            f"fields, as of the snapshot dated {study.data_timestamp}. These are the measures the sponsor "
            "registered, copied word for word and not summarised here; a registered endpoint is not a "
            "reported outcome, and the record may carry no outcome data at all. "
            + COVERAGE_NOTE
        )
        return support.result(
            "ok",
            f"Registered outcome measures of ClinicalTrials.gov record {study.nct_id}, copied from the "
            "structured fields.",
            provenance=provenance,
            statements=[statement],
            notes=list(CTGOV_NOTES),
            body={
                "nct_id": study.nct_id,
                "overall_status": study.overall_status,
                "has_results": study.has_results,
                "n_primary_outcomes": len(study.primary_outcomes),
                "n_secondary_outcomes": len(study.secondary_outcomes),
                "primary_outcomes": primary,
                "secondary_outcomes": secondary,
            },
            data_timestamp=study.data_timestamp,
            api_version=study.api_version,
        )

    return Tool(
        name="ct_primary_endpoints",
        description=(
            "The outcome measures one ClinicalTrials.gov record registers, copied from the structured "
            "outcome fields: each measure, its description and its time frame, primary and secondary kept "
            "apart. Nothing is summarised, ranked or interpreted here. A registered endpoint is what the "
            "sponsor said would be measured; it is not a result, and a record with endpoints may carry no "
            "outcome data at all."
        ),
        input_model=NctIdInput,
        fn=run,
        timeout_s=120.0,
    )


# ---------------------------------------------------------------- factory


def make_trials_tools(
    http: GenomicsHTTPClient,
    *,
    ledger: TrialsLedger | None = None,
    settings: Settings | None = None,
    logger_factory: LoggerFactory | None = None,
    now: Clock = utcnow,
) -> tuple[list[Tool], TrialsLedger]:
    """Agent 14's six ClinicalTrials.gov tools and the ledger they record into (contract 18.8).

    `http` must be a client that may reach ClinicalTrials.gov -- build it with
    `trials.ctgov.ctgov_http_client`, which allows that host only and spaces requests one second apart. The
    ledger is returned so the agentic layer can check a report against the rows the tools really read; pass
    one in to share it across several tool sets. `settings` is accepted for the standard tool-factory
    signature and carried on the support object; no field of it is read yet, because wave 7 added no
    ClinicalTrials.gov setting -- the row cap is the contract's own `max_studies` <= 1000 and the rate limit
    lives in the client.
    """
    if not isinstance(http, GenomicsHTTPClient):
        raise TypeError("http must be a GenomicsHTTPClient (see trials.ctgov.ctgov_http_client)")
    allowed = getattr(http, "_allowed_hosts", None)
    if allowed is not None and CTGOV_HOST not in allowed:
        # A client whose allow-list excludes the registry does not fail loudly on the first call: it
        # refuses the URL deep inside the client, which reads like "the registry could not be read". The
        # wrong-client trap of contract 18.22, caught at build time instead.
        raise ValueError(
            f"http cannot reach {CTGOV_HOST}: build the client with trials.ctgov.ctgov_http_client"
        )
    run_ledger = ledger if ledger is not None else TrialsLedger()
    support = _Support(
        http, ledger=run_ledger, settings=settings, logger_factory=logger_factory, now=now
    )
    return (
        [
            make_ct_data_version_tool(support),
            make_ct_search_studies_tool(support),
            make_ct_get_study_tool(support),
            make_ct_landscape_counts_tool(support),
            make_ct_stop_reasons_tool(support),
            make_ct_primary_endpoints_tool(support),
        ],
        run_ledger,
    )
