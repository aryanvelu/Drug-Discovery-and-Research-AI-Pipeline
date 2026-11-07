"""Model-callable Open Targets tools for agent 12 (contract 16.4).

`get_target_profile`, `get_disease_targets` and `get_known_drugs`, all tier `database`.

What the model may pass: a gene term (symbol, previous symbol, alias, HGNC id or Ensembl gene id), a
disease id in Open Targets' form, and a row count. Never a URL, a path, a GraphQL query, a field list or
code: the queries are fixed strings in `opentargets.py` and gene identity always goes through
`genomics.ids.resolve_gene_identity` (HGNC first, so the GBA -> GBA1 rename cannot silently pick the wrong
gene). Arguments are validated by the input model before the tool body runs (rule 4).

Three output rules are load-bearing here:

* **No score without its breakdown.** Every association row carries `datatype_scores` and a statement that
  prints the breakdown; when `literature` or `genetic_literature` contributed, the row's own wording says
  those datatypes are text-mined co-mentions.
* **Tractability and safety liabilities are quoted and attributed to Open Targets**, never restated as our
  assessment, and an empty liability list is reported as "Open Targets records none", never as "safe".
* `status`, the reasons and the notes serialise first and long bodies are trimmed from the least important
  end, so a refusal or a caveat can never be truncated away (see `.claude/skills/write-a-tool`).

Every result carries `evidence_tier`, `licence`, `commercial_use_ok`, the Open Targets data release and
provenance (source, tool version, parameters, timestamp). Steps are logged against the run's own id
(rule 6).
"""
from __future__ import annotations

import logging
import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator
from pydantic_core import to_json

from bioagents.config import Settings
from bioagents.genomics.cache import GenomicsHTTPClient
from bioagents.genomics.ids import GeneIdentity, resolve_gene_identity
from bioagents.llm.errors import LLMError
from bioagents.steplog.logger import StepLogger
from bioagents.steplog.record import utcnow
from bioagents.targets.models import (
    CHEMBL_SHARE_ALIKE_NOTE,
    DATABASE_TIER,
    DISCLAIMER,
    NOT_FOUND_NOTE,
    OPEN_TARGETS_DRUGS_LICENCE,
    OPEN_TARGETS_LICENCE,
    PARTIAL_LIST_NOTE,
    SAFETY_NOTE,
    SCORE_NOTE,
    TEXT_MINED_NOTE,
    TRACTABILITY_NOTE,
    Association,
    Licence,
    TargetProfile,
    association_statement,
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
    MAX_PAGE_SIZE,
    OPENTARGETS_API_URL,
    OpenTargetsHTTPClient,
    check_disease_id,
    disease_targets_page,
    known_drugs_page,
    target_profile,
)
from bioagents.tools import Tool, ToolContext
from bioagents.tools.registry import MAX_CONTENT_CHARS

logger = logging.getLogger(__name__)

TOOL_VERSION = "bioagents.targets/0.1"
SOURCE = "Open Targets Platform GraphQL (api.platform.opentargets.org/api/v4/graphql)"
# The registry cuts content at MAX_CONTENT_CHARS, which would leave invalid JSON; stay inside this budget.
MAX_OUTPUT_CHARS = MAX_CONTENT_CHARS - 1_000

MAX_TRACTABILITY_SHOWN = 24
MAX_LIABILITIES_SHOWN = 20
MAX_STUDIES_SHOWN = 3
_MAX_TEXT = 300

# Serialised first: if anything is cut, it is never the status, the reasons or the caveats.
_HEAD_KEYS: tuple[str, ...] = (
    "status",
    "message",
    "error_type",
    "error_detail",
    "statements",
    "notes",
    "evidence_tier",
    "licence",
    "commercial_use_ok",
    "release",
    "disclaimer",
    "gene",
    "disease",
    "biotype",
    "associations_total",
    "associations_shown",
    "targets_total",
    "targets_shown",
    "known_drugs_count",
    "drug_rows_total",
    "drug_rows_shown",
    "safety_liabilities_count",
    "tractability_assessed",
    "provenance",
)
# The long bodies, in the order they are trimmed: tractability is a summary, associations are the point of
# the tool, and a safety liability is the last thing that may disappear.
_TRIMMABLE_KEYS: tuple[str, ...] = ("tractability", "drugs", "targets", "associations", "safety_liabilities")
# How many rows of each body survive the balancing phase of `_fit` before anything is emptied: a result
# that reports no association at all, or no liability at all, would be misread as "there are none".
_ROW_FLOOR: dict[str, int] = {
    "tractability": 0,
    "drugs": 3,
    "targets": 3,
    "associations": 3,
    "safety_liabilities": 3,
}
# The counter that must follow a trimmed body, so a shortened list never reports the full page size.
_SHOWN_KEY: dict[str, str] = {
    "associations": "associations_shown",
    "targets": "targets_shown",
    "drugs": "drug_rows_shown",
}
_FLAG_MARGIN_CHARS = 400  # room for the truncation flags and the budget note added after trimming

GENE_PATTERN = r"^[A-Za-z0-9][A-Za-z0-9._@:\-]{0,63}$"
DISEASE_ID_PATTERN = r"^[A-Za-z][A-Za-z0-9]{1,19}[_:][A-Za-z0-9]{1,24}$"

Clock = Callable[[], datetime]
LoggerFactory = Callable[[str], StepLogger]


# ---------------------------------------------------------------- inputs (rule 4: checked before the body)


class TargetProfileInput(BaseModel):
    """Arguments the model may pass to get_target_profile."""

    model_config = ConfigDict(extra="forbid", strict=True)

    gene: str = Field(
        min_length=1,
        max_length=64,
        pattern=GENE_PATTERN,
        description="Gene symbol, previous symbol, alias, HGNC id or Ensembl gene id (e.g. APOE, HGNC:613).",
    )
    max_associations: int = Field(
        default=DEFAULT_MAX_ASSOCIATIONS,
        ge=1,
        le=MAX_PAGE_SIZE,
        description="How many of the highest-scoring associated diseases to return.",
    )

    @field_validator("gene")
    @classmethod
    def _not_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("must not be blank")
        return value


class DiseaseTargetsInput(BaseModel):
    """Arguments the model may pass to get_disease_targets."""

    model_config = ConfigDict(extra="forbid", strict=True)

    disease_id: str = Field(
        min_length=3,
        max_length=48,
        pattern=DISEASE_ID_PATTERN,
        description="Disease id as Open Targets writes it, e.g. MONDO_0004975 (Alzheimer disease) or EFO_0000249.",
    )
    max_targets: int = Field(
        default=DEFAULT_MAX_TARGETS,
        ge=1,
        le=MAX_PAGE_SIZE,
        description="How many of the highest-scoring associated targets to return.",
    )


class KnownDrugsInput(BaseModel):
    """Arguments the model may pass to get_known_drugs."""

    model_config = ConfigDict(extra="forbid", strict=True)

    gene: str = Field(
        min_length=1, max_length=64, pattern=GENE_PATTERN, description="Gene symbol, HGNC id or Ensembl gene id."
    )
    max_rows: int = Field(
        default=DEFAULT_MAX_DRUG_ROWS, ge=1, le=200, description="How many drug or clinical-candidate rows to return."
    )

    @field_validator("gene")
    @classmethod
    def _not_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("must not be blank")
        return value


# ---------------------------------------------------------------- output helpers


def _clip(text: Any, limit: int = _MAX_TEXT) -> str:
    """Shorten free text echoed back to the model (whitespace collapsed, ellipsis when cut)."""
    if text is None:
        return ""
    value = " ".join(str(text).split())
    return value if len(value) <= limit else value[: limit - 3] + "..."


def _clip_or_none(text: Any, limit: int = _MAX_TEXT) -> str | None:
    """As `_clip`, but a missing or empty field stays absent instead of becoming the string "None"."""
    clipped = _clip(text, limit)
    return clipped or None


def _json_chars(value: Any) -> int:
    """Length of the JSON the registry will make of `value`."""
    return len(to_json(value, fallback=str, inf_nan_mode="null").decode("utf-8"))


def _ordered(payload: dict[str, Any]) -> dict[str, Any]:
    """Status and caveats first, then scalars, then the long bodies in trim order."""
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

    Two phases, because the first version of this dropped **all** 100 association rows while keeping 20
    verbose safety liabilities, which is exactly the failure the budget rule exists to stop:

    1. while the output is too long, shorten whichever body is currently the longest, but never below its
       floor of rows, so associations, liabilities and drugs all keep a few rows;
    2. only if that is not enough, empty the bodies in trim order (least important first).

    Rows are dropped entire: an association is never shown with its datatype breakdown trimmed off, and
    the counts and `*_omitted` numbers above stay complete, so a cut list cannot look complete.
    """
    output = _ordered(payload)
    if _json_chars(output) <= MAX_OUTPUT_CHARS:
        return output
    # Trim against a slightly tighter limit: the `*_truncated` and `*_omitted` flags are added afterwards
    # and must themselves fit, or a result would be "trimmed to fit" and then overflow again.
    limit = MAX_OUTPUT_CHARS - _FLAG_MARGIN_CHARS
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
        # Keep the "shown" counter equal to the rows actually in this output, so the model cannot read a
        # trimmed list as the full page; the totals beside it are untouched.
        counter = _SHOWN_KEY.get(key)
        if counter and counter in output and isinstance(output.get(key), list):
            output[counter] = len(output[key])
    if _json_chars(output) > MAX_OUTPUT_CHARS:
        logger.warning("an Open Targets tool result did not fit the output budget even after trimming")
        output["budget_note"] = "rows were dropped to fit the tool output limit; the counts above are complete"
    return output


def _association_view(association: Association, release: str, *, subject: str | None = None) -> dict[str, Any]:
    """One association as the model sees it: the score never travels without its breakdown."""
    return {
        "disease_id": association.disease_id,
        "disease_name": _clip(association.disease_name, 200),
        "target_id": association.target_id,
        "target_symbol": association.target_symbol,
        "score": association.score,
        "datatype_scores": association.breakdown(),
        "text_mined_datatypes": association.text_mined_datatypes,
        "statement": association_statement(association, release, subject=subject),
    }


def _tractability_view(profile: TargetProfile) -> list[dict[str, Any]]:
    """The tractability buckets Open Targets marks true, quoted with their modality."""
    rows = [
        {
            "modality": _clip(row.get("modality"), 16),
            "label_quoted_from_open_targets": _clip(row.get("label"), 80),
            "value": True,
        }
        for row in profile.tractability
        if row.get("value") is True
    ]
    return rows[:MAX_TRACTABILITY_SHOWN]


def _liability_view(row: dict[str, Any], release: str) -> dict[str, Any]:
    """One safety liability, quoted from Open Targets, with the long study text counted rather than echoed."""
    studies = [entry for entry in row.get("studies") or [] if isinstance(entry, dict)]
    effects = [entry for entry in row.get("effects") or [] if isinstance(entry, dict)]
    biosamples = [entry for entry in row.get("biosamples") or [] if isinstance(entry, dict)]
    return {
        "event_quoted_from_open_targets": _clip(row.get("event"), 200),
        "event_id": _clip_or_none(row.get("eventId"), 64),
        "datasource": _clip(row.get("datasource"), 64),
        "literature_pmid": _clip_or_none(row.get("literature"), 32),
        "url": _clip_or_none(row.get("url"), 300),
        "effects": [
            {"direction": _clip(effect.get("direction"), 40), "dosing": _clip(effect.get("dosing"), 40)}
            for effect in effects[:5]
        ],
        "biosamples_count": len(biosamples),
        "studies_shown": [
            {"name": _clip(entry.get("name"), 120), "type": _clip(entry.get("type"), 40)}
            for entry in studies[:MAX_STUDIES_SHOWN]
        ],
        "studies_total": len(studies),
        "attribution": f"quoted from Open Targets {release}; not this agent's assessment",
    }


class _Support:
    """Clients, settings, logging and the clock shared by the three Open Targets tools."""

    def __init__(
        self,
        http: OpenTargetsHTTPClient,
        identity_http: GenomicsHTTPClient,
        *,
        settings: Settings | None,
        logger_factory: LoggerFactory | None,
        now: Clock,
    ) -> None:
        self.http = http
        self.identity_http = identity_http
        self.settings = settings
        self.logger_factory = logger_factory
        self.now = now
        self._loggers: dict[str, StepLogger] = {}
        self._lock = threading.Lock()  # tools run in worker threads

    def settings_for(self, ctx: ToolContext) -> Settings:
        """Run settings first, then the factory's, then the defaults."""
        return ctx.settings or self.settings or Settings()

    def enable_indirect(self, ctx: ToolContext) -> bool:
        """Whether to roll up evidence from descendant diseases. Configured, never model-supplied."""
        return bool(self.settings_for(ctx).ot_enable_indirect)

    def max_associations(self, ctx: ToolContext, requested: int) -> int:
        """The association page size: the model's request, capped by the configured maximum (16.8)."""
        cap = int(self.settings_for(ctx).ot_max_associations)
        return max(1, min(int(requested), max(1, cap), MAX_PAGE_SIZE))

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

    def provenance(self, parameters: dict[str, Any], release: str | None) -> dict[str, Any]:
        """Source, tool version, parameters, timestamp and the Open Targets data release."""
        return {
            "source": SOURCE,
            "endpoint": OPENTARGETS_API_URL,
            "tool_version": TOOL_VERSION,
            "parameters": parameters,
            "timestamp": self.now().isoformat(),
            "release": release,
        }

    def result(
        self,
        status: str,
        message: str,
        *,
        licence: Licence,
        provenance: dict[str, Any],
        release: str | None = None,
        statements: list[str] | None = None,
        notes: list[str] | None = None,
        body: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """One tool result in the fixed shape: status first, wording checked, fitted to the budget."""
        payload: dict[str, Any] = {
            "status": status,
            "message": checked_statement(_clip(message, 1_200)),
            "statements": [checked_statement(statement) for statement in statements or []],
            "notes": [SCORE_NOTE, *(notes or [])],
            "evidence_tier": DATABASE_TIER,
            "licence": licence.licence,
            "commercial_use_ok": licence.commercial_use_ok,
            "release": release,
            "disclaimer": DISCLAIMER,
            "provenance": provenance,
        }
        payload.update(body or {})
        return _fit(payload)

    def failure(
        self, exc: Exception, *, licence: Licence, provenance: dict[str, Any], ctx: ToolContext, tool: str
    ) -> dict[str, Any]:
        """A failed lookup reported as a failure, never as "not found"."""
        logger.warning("%s failed (%s)", tool, type(exc).__name__)
        self.log(ctx, f"{tool}:error", {"error_type": type(exc).__name__}, error=_clip(exc, 400))
        # The exception's own text is data, not our wording: it travels in `error_detail`, which is not
        # word-checked, so an error type such as ValidationError cannot trip the banned-word guard and
        # turn a failed request into an exception of its own.
        return self.result(
            "error",
            "The Open Targets lookup failed. Nothing follows from this: it is a failed request, not an "
            "absence of data. See error_type and error_detail.",
            licence=licence,
            provenance=provenance,
            notes=[NOT_FOUND_NOTE],
            body={"error_type": type(exc).__name__, "error_detail": _clip(exc, 300)},
        )

    def identity(self, ctx: ToolContext, term: str) -> GeneIdentity | None:
        """Resolve a gene term through HGNC (genomics.ids), so a renamed symbol cannot pick a wrong gene."""
        with self.timed(ctx, "tool", "resolve_gene", {"gene": _clip(term, 64)}):
            return resolve_gene_identity(self.identity_http, term)


def _gene_view(identity: GeneIdentity, profile: TargetProfile | None = None) -> dict[str, Any]:
    """The gene's stable ids plus, when Open Targets answered, the symbol Open Targets itself uses."""
    view: dict[str, Any] = {
        "hgnc_id": identity.hgnc_id,
        "symbol": identity.symbol,
        "ensembl_id": identity.ensembl_id,
    }
    if profile is not None:
        view["opentargets_symbol"] = profile.symbol
        view["symbol_matches_hgnc"] = profile.symbol.upper() == identity.symbol.upper()
    return view


# ---------------------------------------------------------------- get_target_profile


def make_get_target_profile_tool(support: _Support) -> Tool:
    """Build `get_target_profile`: Open Targets' profile of one target, breakdowns and caveats included."""

    def run(args: BaseModel, ctx: ToolContext) -> dict[str, Any]:
        assert isinstance(args, TargetProfileInput)
        size = support.max_associations(ctx, args.max_associations)
        indirect = support.enable_indirect(ctx)
        parameters = {"gene": _clip(args.gene, 64), "max_associations": size, "enable_indirect": indirect}
        provenance = support.provenance(parameters, None)
        licence = OPEN_TARGETS_LICENCE
        try:
            identity = support.identity(ctx, args.gene)
        except (LLMError, ValueError) as exc:
            return support.failure(exc, licence=licence, provenance=provenance, ctx=ctx, tool="get_target_profile")
        if identity is None:
            return support.result(
                "not_found",
                f"{quoted(_clip(args.gene, 64))} was not resolved to a gene by HGNC, so Open Targets was "
                "not asked.",
                licence=licence,
                provenance=provenance,
                notes=[NOT_FOUND_NOTE],
            )
        provenance["parameters"]["hgnc_id"] = identity.hgnc_id
        if not identity.ensembl_id:
            support.log(ctx, "get_target_profile:no_ensembl_id", {"hgnc_id": identity.hgnc_id})
            return support.result(
                "refused",
                f"HGNC lists no Ensembl gene id for {quoted(identity.symbol)} ({identity.hgnc_id}), and Open Targets "
                "is keyed by Ensembl gene id, so nothing was looked up.",
                licence=licence,
                provenance=provenance,
                notes=[NOT_FOUND_NOTE],
                body={"gene": _gene_view(identity)},
            )
        provenance["parameters"]["ensembl_id"] = identity.ensembl_id
        try:
            with support.timed(
                ctx, "tool", "opentargets_target_profile", {"ensembl_id": identity.ensembl_id, "size": size}
            ):
                profile = target_profile(
                    support.http, identity.ensembl_id, max_associations=size, enable_indirect=indirect
                )
        except (LLMError, ValueError, TypeError) as exc:
            return support.failure(exc, licence=licence, provenance=provenance, ctx=ctx, tool="get_target_profile")
        if profile is None:
            return support.result(
                "not_found",
                f"Open Targets does not list {identity.ensembl_id} ({quoted(identity.symbol)}).",
                licence=licence,
                provenance=provenance,
                notes=[NOT_FOUND_NOTE],
                body={"gene": _gene_view(identity)},
            )
        release = profile.release
        provenance["release"] = release
        views = [_association_view(a, release, subject=profile.symbol) for a in profile.associations]
        statements = [
            checked_statement(
                f"Open Targets {release} lists {profile.associations_total} {rollup_phrase(indirect)} "
                f"disease(s) for {quoted(profile.symbol)} ({profile.ensembl_id}); the top {len(views)} by "
                "its own overall score were retrieved. Check associations_shown and associations_omitted: rows that "
                "did not fit the output limit were dropped, not excluded on their merits."
            ),
            tractability_statement(profile, release),
            safety_statement(profile, release),
        ]
        notes = [rollup_note(indirect), TRACTABILITY_NOTE, SAFETY_NOTE, PARTIAL_LIST_NOTE]
        if any(view["text_mined_datatypes"] for view in views):
            notes.insert(0, TEXT_MINED_NOTE)
        gene_view = _gene_view(identity, profile)
        if not gene_view["symbol_matches_hgnc"]:
            statements.append(
                checked_statement(
                    f"Open Targets calls this gene {quoted(profile.symbol)} where HGNC calls it "
                    f"{quoted(identity.symbol)} ({identity.hgnc_id}); both refer to {profile.ensembl_id}."
                )
            )
        return support.result(
            "ok",
            f"Open Targets {release} profile for {quoted(profile.symbol)}. Scores are aggregations of evidence of "
            "differing strength; read each datatype breakdown beside its overall score.",
            licence=licence,
            provenance=provenance,
            release=release,
            statements=statements,
            notes=notes,
            body={
                "gene": gene_view,
                "biotype": profile.biotype,
                "associations_total": profile.associations_total,
                "associations_shown": len(views),
                "known_drugs_count": profile.known_drugs_count,
                "safety_liabilities_count": len(profile.safety_liabilities),
                "tractability_assessed": len(profile.tractability),
                "associations": views,
                "tractability": _tractability_view(profile),
                "safety_liabilities": [
                    _liability_view(row, release) for row in profile.safety_liabilities[:MAX_LIABILITIES_SHOWN]
                ],
            },
        )

    return Tool(
        name="get_target_profile",
        description=(
            "Open Targets Platform profile of one human target: its highest-scoring associated "
            "diseases, each with the datatypeScores breakdown that produced the overall score, the "
            "tractability buckets Open Targets itself assesses, the safety liabilities it records, and how "
            "many drugs or clinical candidates it lists. An association score is an aggregation of evidence "
            "of differing strength, NOT causality; 'literature' and 'genetic_literature' are text-mined "
            "co-mentions, not demonstrated relationships. Tractability and liabilities are Open Targets' "
            "assessment, quoted. No liability on record does not mean the target is without risk, and a gene "
            "Open Targets does not list is not thereby 'not a target'. Whether evidence attached to "
            "descendant diseases in the ontology is rolled up is configuration, not something you choose, "
            "and every result names the mode it used: when it is rolled up, the score belongs to the "
            "parent term plus its subtypes and is not the direct score, so do not call it 'direct'."
        ),
        input_model=TargetProfileInput,
        fn=run,
        timeout_s=180.0,
    )


# ---------------------------------------------------------------- get_disease_targets


def make_get_disease_targets_tool(support: _Support) -> Tool:
    """Build `get_disease_targets`: the targets Open Targets associates with one disease, with breakdowns."""

    def run(args: BaseModel, ctx: ToolContext) -> dict[str, Any]:
        assert isinstance(args, DiseaseTargetsInput)
        size = support.max_associations(ctx, args.max_targets)
        licence = OPEN_TARGETS_LICENCE
        try:
            disease_id = check_disease_id(args.disease_id)
        except ValueError as exc:
            provenance = support.provenance({"disease_id": _clip(args.disease_id, 48)}, None)
            # The rejected value travels in a body field, not inside our sentence: it is the model's text.
            return support.result(
                "refused",
                "That is not a disease id Open Targets accepts. Use an ontology id such as MONDO_0004975 "
                "or EFO_0000249, not a disease name.",
                licence=licence,
                provenance=provenance,
                notes=[NOT_FOUND_NOTE],
                body={"rejected_value": _clip(args.disease_id, 48), "error_detail": _clip(exc, 200)},
            )
        indirect = support.enable_indirect(ctx)
        parameters = {"disease_id": disease_id, "max_targets": size, "enable_indirect": indirect}
        provenance = support.provenance(parameters, None)
        try:
            with support.timed(ctx, "tool", "opentargets_disease_targets", {"disease_id": disease_id, "size": size}):
                page = disease_targets_page(
                    support.http, disease_id, max_targets=size, enable_indirect=indirect
                )
        except (LLMError, ValueError, TypeError) as exc:
            return support.failure(exc, licence=licence, provenance=provenance, ctx=ctx, tool="get_disease_targets")
        name, total, release = page.disease_name, page.targets_total, page.release
        provenance["release"] = release
        if not page.associations:
            return support.result(
                "not_found",
                f"Open Targets {release} lists no {rollup_phrase(indirect)} target for {disease_id}"
                f"{' (' + quoted(_clip(name, 120)) + ')' if name else ''}.",
                licence=licence,
                provenance=provenance,
                release=release,
                notes=[NOT_FOUND_NOTE, rollup_note(indirect)],
                body={"disease": {"disease_id": disease_id, "name": _clip(name, 200)}, "targets_total": total},
            )
        views = [
            _association_view(association, release, subject=association.target_symbol or association.target_id)
            for association in page.associations
        ]
        notes = [rollup_note(indirect), PARTIAL_LIST_NOTE]
        if any(view["text_mined_datatypes"] for view in views):
            notes.insert(0, TEXT_MINED_NOTE)
        statements = [
            checked_statement(
                f"Open Targets {release} lists {total} {rollup_phrase(indirect)} target(s) for "
                f"{quoted(name or disease_id)} ({disease_id}); the top {len(views)} by its own overall "
                "score were retrieved. Check targets_shown and targets_omitted: rows that did not fit the "
                "output limit were dropped, not excluded on their merits."
            )
        ]
        return support.result(
            "ok",
            f"Open Targets {release}: targets associated with {quoted(name or disease_id)}. Each row shows the "
            "datatype breakdown behind its overall score; a ranking by that score is not a ranking of "
            "mechanism or of tractability.",
            licence=licence,
            provenance=provenance,
            release=release,
            statements=statements,
            notes=notes,
            body={
                "disease": {"disease_id": disease_id, "name": _clip(name, 200)},
                "targets_total": total,
                "targets_shown": len(views),
                "targets": views,
            },
        )

    return Tool(
        name="get_disease_targets",
        description=(
            "Targets Open Targets associates with one disease id (e.g. MONDO_0004975 for Alzheimer "
            "disease), highest overall score first, each with its datatypeScores breakdown and the total "
            "number of associated targets. The score aggregates evidence of differing strength and is NOT "
            "causality: 'literature' and 'genetic_literature' mean co-mention in papers. Whether evidence "
            "attached to descendant diseases in the ontology is rolled up is configuration, not something "
            "you choose, and every result names the mode it used; a rolled-up score is not the direct "
            "score, so do not call it 'direct'. An empty list means Open Targets lists nothing for that "
            "id, not that no target exists."
        ),
        input_model=DiseaseTargetsInput,
        fn=run,
        timeout_s=180.0,
    )


# ---------------------------------------------------------------- get_known_drugs


def make_get_known_drugs_tool(support: _Support) -> Tool:
    """Build `get_known_drugs`: drugs and clinical candidates Open Targets lists against a target."""

    def run(args: BaseModel, ctx: ToolContext) -> dict[str, Any]:
        assert isinstance(args, KnownDrugsInput)
        licence = OPEN_TARGETS_DRUGS_LICENCE
        parameters: dict[str, Any] = {"gene": _clip(args.gene, 64), "max_rows": args.max_rows}
        provenance = support.provenance(parameters, None)
        try:
            identity = support.identity(ctx, args.gene)
        except (LLMError, ValueError) as exc:
            return support.failure(exc, licence=licence, provenance=provenance, ctx=ctx, tool="get_known_drugs")
        if identity is None:
            return support.result(
                "not_found",
                f"{quoted(_clip(args.gene, 64))} was not resolved to a gene by HGNC, so Open Targets was "
                "not asked.",
                licence=licence,
                provenance=provenance,
                notes=[NOT_FOUND_NOTE],
            )
        provenance["parameters"]["hgnc_id"] = identity.hgnc_id
        if not identity.ensembl_id:
            return support.result(
                "refused",
                f"HGNC lists no Ensembl gene id for {quoted(identity.symbol)} ({identity.hgnc_id}), and Open "
                "Targets is keyed by Ensembl gene id, so nothing was looked up.",
                licence=licence,
                provenance=provenance,
                notes=[NOT_FOUND_NOTE],
                body={"gene": _gene_view(identity)},
            )
        provenance["parameters"]["ensembl_id"] = identity.ensembl_id
        try:
            with support.timed(
                ctx, "tool", "opentargets_known_drugs", {"ensembl_id": identity.ensembl_id, "max_rows": args.max_rows}
            ):
                page = known_drugs_page(support.http, identity.ensembl_id, max_rows=args.max_rows)
        except (LLMError, ValueError, TypeError) as exc:
            return support.failure(exc, licence=licence, provenance=provenance, ctx=ctx, tool="get_known_drugs")
        release, total, rows = page.release, page.rows_total, page.drugs
        provenance["release"] = release
        if not rows:
            missing = (
                f"Open Targets {release} does not list {identity.ensembl_id} at all."
                if not page.found
                else f"Open Targets {release} records no drug or clinical candidate against "
                f"{quoted(identity.symbol)} ({identity.ensembl_id})."
            )
            return support.result(
                "not_found",
                missing,
                licence=licence,
                provenance=provenance,
                release=release,
                notes=[NOT_FOUND_NOTE, CHEMBL_SHARE_ALIKE_NOTE],
                body={"gene": _gene_view(identity), "drug_rows_total": total, "drug_rows_shown": 0},
            )
        for row in rows:  # the release and the total are reported once, at the top
            row.pop("release", None)
            row.pop("rows_total", None)
        statements = [
            checked_statement(
                f"Open Targets {release} lists {total} drug or clinical-candidate row(s) against "
                f"{quoted(identity.symbol)} ({identity.ensembl_id}); {len(rows)} were retrieved (see "
                "drug_rows_shown and drugs_omitted). A listed drug means a drug or candidate is recorded "
                "against this target, with its highest clinical stage; it is not a statement about that "
                "drug's effect on any disease."
            )
        ]
        return support.result(
            "ok",
            f"Open Targets {release}: drugs and clinical candidates recorded against {quoted(identity.symbol)}.",
            licence=licence,
            provenance=provenance,
            release=release,
            statements=statements,
            notes=[CHEMBL_SHARE_ALIKE_NOTE, PARTIAL_LIST_NOTE],
            body={
                "gene": _gene_view(identity),
                "drug_rows_total": total,
                "drug_rows_shown": len(rows),
                "drugs": rows,
            },
        )

    return Tool(
        name="get_known_drugs",
        description=(
            "Drugs and clinical candidates Open Targets records against one target, with each one's ChEMBL "
            "id, type, highest clinical stage, mechanisms of action and the diseases it is linked to. The "
            "records come from ChEMBL (CC BY-SA 3.0) through Open Targets. A row says a molecule is recorded "
            "against this target at that clinical stage; it is not a statement of effect. An empty list "
            "means Open Targets records none, not that the target cannot be addressed."
        ),
        input_model=KnownDrugsInput,
        fn=run,
        timeout_s=180.0,
    )


# ---------------------------------------------------------------- factory


def make_target_tools(
    http: OpenTargetsHTTPClient,
    identity_http: GenomicsHTTPClient,
    *,
    settings: Settings | None = None,
    logger_factory: LoggerFactory | None = None,
    now: Clock = utcnow,
) -> list[Tool]:
    """The three Open Targets tools of piece 6.4, in the order an agent would normally use them.

    `http` must be the Open Targets client (its host allow-list holds that host only); `identity_http` is
    the shared genomics client, used for HGNC gene resolution.
    """
    if not isinstance(http, OpenTargetsHTTPClient):
        raise TypeError("http must be an OpenTargetsHTTPClient (see opentargets.opentargets_http_client)")
    if isinstance(identity_http, OpenTargetsHTTPClient):
        raise TypeError("identity_http must be the shared genomics client, which may reach HGNC")
    support = _Support(http, identity_http, settings=settings, logger_factory=logger_factory, now=now)
    return [
        make_get_target_profile_tool(support),
        make_get_disease_targets_tool(support),
        make_get_known_drugs_tool(support),
    ]
