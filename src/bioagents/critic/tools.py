"""Model-callable tools for agent 18's check layer (contract 19.2).

`check_retraction`, `recompute_p`, `grim_check`, `adjust_pvalues`, `tier_and_wording_audit`,
`check_independence` and `find_contradicting_evidence`. The model passes identifiers, numbers as printed,
enumerated choices and statement text; never a URL, a query expression or code. Every argument is checked
by its input model before the body runs (rule 4). Every field is required (contract 15.13): an empty string
or 0 stands for "not given", and the description says so.

Output rules (see `.claude/skills/write-a-tool`): `status` and the message serialise first, long lists are
trimmed by whole rows with a count of what was dropped, and floats are displayed at 4 significant figures
(contract 17.8) while `CriticRecord` keeps the full-precision results. Retraction status is evidence tier
`database`; every other result is `computational_prediction`. Steps are logged against the run's own id
(rule 6). `CriticRecord` notes which checks ran in each run, so agent 18's loop (piece 9.4) can enforce its
mandatory checklist from facts rather than from the model's say-so.
"""
from __future__ import annotations

import logging
import math
import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from datetime import datetime
from typing import Any, Literal

import psycopg
from psycopg import Connection
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator
from pydantic_core import to_json

from bioagents.config import DEFAULT_RETRIEVAL_MIN_SCORE, Settings
from bioagents.critic.audit import (
    AuditResult,
    AuditStatement,
    EvidenceItem,
    IndependenceResult,
    check_independence,
    tier_and_wording_audit,
)
from bioagents.critic.contradict import ContradictionSearch, find_contradicting_evidence
from bioagents.critic.retraction import DATABASE_TIER, RetractionChecker, RetractionResult
from bioagents.critic.stats_checks import (
    AdjustedPValues,
    AdjustMethod,
    GrimResult,
    PRecomputation,
    adjust_pvalues,
    grim_check,
    recompute_p,
)
from bioagents.llm.errors import LLMError
from bioagents.retrieval.embedder import Embedder
from bioagents.retrieval.session import RetrievalSession
from bioagents.steplog.logger import StepLogger
from bioagents.steplog.record import utcnow
from bioagents.tools import Tool, ToolContext
from bioagents.tools.registry import MAX_CONTENT_CHARS

logger = logging.getLogger(__name__)

TOOL_VERSION = "bioagents.critic/0.1"
PREDICTION_TIER = "computational_prediction"
MAX_OUTPUT_CHARS = MAX_CONTENT_CHARS - 1_000
DISPLAY_SIG_FIGS = 4
MAX_CANDIDATE_TEXT = 1_200
_CONTRADICT_TIMEOUT_S = 300.0  # four hybrid searches, each with a query embedding
_RETRACTION_TIMEOUT_S = 120.0  # two sources, each with retries and backoff

ConnFactory = Callable[[], Connection[Any]]
Clock = Callable[[], datetime]
LoggerFactory = Callable[[str], StepLogger]

_HEAD_KEYS = ("status", "message", "verdict", "error_type", "error_detail", "notes", "evidence_tier")
_TRIMMABLE_KEYS = ("candidates", "flags", "pairs", "adjusted_rows", "notices")


# ---------------------------------------------------------------- run record


class CriticRecord:
    """What each check returned in each run, at full precision (thread-safe, in memory)."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._retractions: dict[str, dict[str, RetractionResult]] = {}
        self._stats: dict[str, list[BaseModel]] = {}
        self._audits: dict[str, list[AuditResult]] = {}
        self._independence: dict[str, list[IndependenceResult]] = {}
        self._contradictions: dict[str, list[ContradictionSearch]] = {}

    def add_retraction(self, run_id: str, result: RetractionResult) -> None:
        """Remember a retraction result under its DOI and its PMID (whichever exist)."""
        with self._lock:
            by_id = self._retractions.setdefault(run_id, {})
            if result.doi:
                by_id[f"doi:{result.doi}"] = result
            if result.pmid:
                by_id[f"pmid:{result.pmid}"] = result

    def retraction(self, run_id: str, *, doi: str | None = None, pmid: str | None = None) -> RetractionResult | None:
        """The result recorded for this DOI or PMID in this run, or None if it was not checked."""
        with self._lock:
            by_id = self._retractions.get(run_id, {})
            return (by_id.get(f"doi:{doi}") if doi else None) or (by_id.get(f"pmid:{pmid}") if pmid else None)

    def retractions(self, run_id: str) -> list[RetractionResult]:
        """Every distinct retraction result of this run."""
        with self._lock:
            unique: dict[int, RetractionResult] = {id(r): r for r in self._retractions.get(run_id, {}).values()}
            return list(unique.values())

    def add_stat(self, run_id: str, result: BaseModel) -> None:
        """Remember a statistics check result."""
        with self._lock:
            self._stats.setdefault(run_id, []).append(result)

    def stats(self, run_id: str) -> list[BaseModel]:
        """Every statistics check result of this run."""
        with self._lock:
            return list(self._stats.get(run_id, []))

    def add_audit(self, run_id: str, result: AuditResult) -> None:
        """Remember a tier and wording audit."""
        with self._lock:
            self._audits.setdefault(run_id, []).append(result)

    def audits(self, run_id: str) -> list[AuditResult]:
        """Every tier and wording audit of this run."""
        with self._lock:
            return list(self._audits.get(run_id, []))

    def add_independence(self, run_id: str, result: IndependenceResult) -> None:
        """Remember an independence check."""
        with self._lock:
            self._independence.setdefault(run_id, []).append(result)

    def independence(self, run_id: str) -> list[IndependenceResult]:
        """Every independence check of this run."""
        with self._lock:
            return list(self._independence.get(run_id, []))

    def add_contradiction(self, run_id: str, result: ContradictionSearch) -> None:
        """Remember a contradicting-evidence search."""
        with self._lock:
            self._contradictions.setdefault(run_id, []).append(result)

    def contradictions(self, run_id: str) -> list[ContradictionSearch]:
        """Every contradicting-evidence search of this run."""
        with self._lock:
            return list(self._contradictions.get(run_id, []))


# ---------------------------------------------------------------- inputs (rule 4)


class CheckRetractionInput(BaseModel):
    """Arguments for check_retraction: a DOI, a PMID, or both; an empty string means not given."""

    model_config = ConfigDict(extra="forbid", strict=True)

    doi: str = Field(max_length=300, description="The paper's DOI, e.g. '10.1038/s41586-020-2308-7'. Empty string if unknown.")
    pmid: str = Field(max_length=20, description="The paper's PubMed ID, digits only. Empty string if unknown.")

    @model_validator(mode="after")
    def _one_given(self) -> CheckRetractionInput:
        if not self.doi.strip() and not self.pmid.strip():
            raise ValueError("give a DOI or a PMID (or both)")
        return self


class RecomputePInput(BaseModel):
    """Arguments for recompute_p: the test statistic and p exactly as the paper prints them."""

    model_config = ConfigDict(extra="forbid", strict=True)

    test: Literal["t", "F", "chi2", "z"] = Field(description="Which test statistic: t, F, chi2 or z.")
    statistic: float = Field(description="The statistic's value as printed, e.g. 2.20 for 't(28) = 2.20'.")
    statistic_decimals: int = Field(ge=0, le=8, description="Decimals the statistic was printed with (2 for '2.20').")
    df1: float = Field(ge=0, le=1e7, description="Degrees of freedom (numerator df for F). 0 for a z test.")
    df2: float = Field(ge=0, le=1e7, description="Denominator df, F test only. 0 for t, chi2 and z.")
    two_sided: bool = Field(description="true for a two-sided t or z test (the usual case). Ignored for F and chi2.")
    reported_p: str = Field(
        max_length=40,
        description="The p-value as printed, with its comparator: '0.030', '< .001', 'p = 3.2e-4'. Empty string if none.",
    )

    @model_validator(mode="after")
    def _df_fit_test(self) -> RecomputePInput:
        if self.test == "z" and self.df1 != 0:
            raise ValueError("a z test has no degrees of freedom: pass df1 = 0")
        if self.test != "z" and self.df1 <= 0:
            raise ValueError(f"a {self.test} test needs df1 > 0")
        if self.test == "F" and self.df2 <= 0:
            raise ValueError("an F test needs df2 > 0")
        if self.test != "F" and self.df2 != 0:
            raise ValueError("df2 applies to the F test only: pass 0")
        if not math.isfinite(self.statistic):
            raise ValueError("statistic must be a finite number")
        return self


class GrimInput(BaseModel):
    """Arguments for grim_check: a reported mean of integer data, its n and its printed decimals."""

    model_config = ConfigDict(extra="forbid", strict=True)

    mean: float = Field(description="The reported mean, as printed.")
    n: int = Field(ge=1, le=1_000_000, description="Number of participants (or units) behind the mean.")
    decimals: int = Field(ge=0, le=6, description="Decimals the mean was printed with (2 for '3.45').")
    items: int = Field(ge=1, le=1_000, description="Integer items per participant for a summed scale; 1 for a single item (usual).")

    @field_validator("mean")
    @classmethod
    def _finite(cls, value: float) -> float:
        if not math.isfinite(value):
            raise ValueError("mean must be a finite number")
        return value


class AdjustPValuesInput(BaseModel):
    """Arguments for adjust_pvalues: the family of p-values and a statsmodels method name."""

    model_config = ConfigDict(extra="forbid", strict=True)

    p_values: list[float] = Field(min_length=1, max_length=1_000, description="The p-values of one family of tests, each in [0, 1].")
    method: AdjustMethod = Field(description="statsmodels multipletests method; 'fdr_bh' (Benjamini-Hochberg) or 'holm' are usual.")
    alpha: float = Field(gt=0, lt=1, description="Family-wise error or FDR level; 0.05 is usual.")

    @field_validator("p_values")
    @classmethod
    def _in_range(cls, values: list[float]) -> list[float]:
        if any(not 0.0 <= value <= 1.0 for value in values):  # NaN fails this too
            raise ValueError("every p-value must lie in [0, 1]")
        return values


class StatementInput(BaseModel):
    """One statement for the tier and wording audit."""

    model_config = ConfigDict(extra="forbid", strict=True)

    text: str = Field(min_length=1, max_length=4_000, description="The statement exactly as written.")
    evidence_tier: Literal["literature", "database", "computational_prediction"] = Field(
        description="The tier the statement claims."
    )
    cited_tiers: list[Literal["literature", "database", "computational_prediction"]] = Field(
        max_length=50, description="Tiers of the evidence it cites; empty list if none."
    )


class AuditInput(BaseModel):
    """Arguments for tier_and_wording_audit."""

    model_config = ConfigDict(extra="forbid", strict=True)

    statements: list[StatementInput] = Field(min_length=1, max_length=50, description="Statements to audit, in report order.")


class EvidenceItemInput(BaseModel):
    """One piece of evidence for the independence check; empty lists where an identifier is unknown."""

    model_config = ConfigDict(extra="forbid", strict=True)

    label: str = Field(min_length=1, max_length=200, description="A short name for this evidence, e.g. the statement index and paper.")
    dois: list[str] = Field(max_length=20, description="DOIs of the papers behind it.")
    pmids: list[str] = Field(max_length=20, description="PubMed IDs behind it.")
    accessions: list[str] = Field(max_length=20, description="Dataset accessions, e.g. GSE IDs.")
    cohorts: list[str] = Field(max_length=20, description="Named cohorts, e.g. 'ROSMAP', 'UK Biobank'.")


class IndependenceInput(BaseModel):
    """Arguments for check_independence."""

    model_config = ConfigDict(extra="forbid", strict=True)

    items: list[EvidenceItemInput] = Field(min_length=2, max_length=50, description="The evidence items to compare pairwise.")


class ContradictInput(BaseModel):
    """Arguments for find_contradicting_evidence."""

    model_config = ConfigDict(extra="forbid", strict=True)

    claim_text: str = Field(min_length=1, max_length=500, description="The claim to search against, in plain words.")
    k: int = Field(ge=1, le=10, description="Passages per query (4 queries are run); 5 is usual.")

    @field_validator("claim_text")
    @classmethod
    def _not_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("must not be blank")
        return value


# ---------------------------------------------------------------- output helpers


def round_for_display(value: Any, sig_figs: int = DISPLAY_SIG_FIGS) -> Any:
    """A copy with every finite float at `sig_figs` significant figures; ints, bools and strings unchanged."""
    if isinstance(value, bool) or isinstance(value, int):
        return value
    if isinstance(value, float):
        return float(f"{value:.{sig_figs}g}") if math.isfinite(value) else value
    if isinstance(value, dict):
        return {key: round_for_display(item, sig_figs) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [round_for_display(item, sig_figs) for item in value]
    return value


def _json_chars(value: Any) -> int:
    """Length of the JSON the registry will make of `value`."""
    return len(to_json(value, fallback=str, inf_nan_mode="null").decode("utf-8"))


def _ordered(payload: dict[str, Any]) -> dict[str, Any]:
    """Status, message and notes first, scalars next, long lists last."""
    out = {key: payload[key] for key in _HEAD_KEYS if key in payload}
    for key, value in payload.items():
        if key not in out and key not in _TRIMMABLE_KEYS:
            out[key] = value
    for key in _TRIMMABLE_KEYS:
        if key in payload:
            out[key] = payload[key]
    return out


def _fit(payload: dict[str, Any]) -> dict[str, Any]:
    """Drop whole rows from the longest list until the result fits, and say how many were dropped."""
    output = _ordered(payload)
    omitted: dict[str, int] = {}
    while _json_chars(output) > MAX_OUTPUT_CHARS - 300:
        lists = [k for k in _TRIMMABLE_KEYS if isinstance(output.get(k), list) and output[k]]
        if not lists:
            break
        longest = max(lists, key=lambda k: _json_chars(output[k]))
        output[longest] = output[longest][:-1]
        omitted[longest] = omitted.get(longest, 0) + 1
    for key, count in omitted.items():
        output[f"{key}_omitted"] = count
    return output


def _clip(text: Any, limit: int) -> str:
    """Whitespace-collapsed text cut to `limit` characters with an ellipsis."""
    value = " ".join(str(text or "").split())
    return value if len(value) <= limit else value[: limit - 3] + "..."


# ---------------------------------------------------------------- shared support


class _Support:
    """Dependencies shared by the critic tools: checker, database, embedder, session, logging, record."""

    def __init__(
        self,
        *,
        checker: RetractionChecker,
        conn_factory: ConnFactory,
        embedder: Embedder,
        session: RetrievalSession,
        record: CriticRecord,
        settings: Settings | None,
        logger_factory: LoggerFactory | None,
        now: Clock,
    ) -> None:
        self.checker = checker
        self.conn_factory = conn_factory
        self.embedder = embedder
        self.session = session
        self.record = record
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
        except Exception as exc:  # logging must never break a check
            logger.warning("could not build a step logger (%s)", type(exc).__name__)
            return None
        with self._lock:
            return self._loggers.setdefault(ctx.run_id, built)

    @contextmanager
    def timed(self, ctx: ToolContext, name: str, inputs: dict[str, Any]) -> Iterator[Any]:
        """Time and log one internal step; yields the step handle (or None without a logger)."""
        step_logger = self.step_logger(ctx)
        if step_logger is None:
            yield None
            return
        with step_logger.timed("tool", name, inputs) as handle:
            yield handle

    def provenance(self, source: str, parameters: dict[str, Any], tool_version: str) -> dict[str, Any]:
        """Source, tool version, parameters and timestamp for one result."""
        return {
            "source": source,
            "tool_version": tool_version,
            "parameters": parameters,
            "timestamp": self.now().isoformat(),
        }

    def result(
        self, status: str, message: str, *, tier: str, provenance: dict[str, Any], body: dict[str, Any]
    ) -> dict[str, Any]:
        """One result: status and message first, floats at 4 significant figures, fitted to the budget."""
        payload = {"status": status, "message": message, "evidence_tier": tier}
        payload.update(round_for_display(body))
        payload["provenance"] = provenance
        return _fit(payload)

    def refusal(self, exc: Exception, *, tier: str, provenance: dict[str, Any]) -> dict[str, Any]:
        """Arguments the check cannot use: refused with the reason, nothing computed or sent."""
        return self.result(
            "refused", "The check did not run on these arguments; see error_detail.",
            tier=tier, provenance=provenance,
            body={"error_type": type(exc).__name__, "error_detail": _clip(exc, 300)},
        )

    def error(self, exc: Exception, *, tool: str, tier: str, provenance: dict[str, Any]) -> dict[str, Any]:
        """A check that did not complete: an error, never an empty or reassuring result."""
        logger.warning("%s did not complete (%s)", tool, type(exc).__name__)
        return self.result(
            "error", "The check did not complete. Nothing follows from this result; see error_type.",
            tier=tier, provenance=provenance,
            body={"error_type": type(exc).__name__, "error_detail": _clip(exc, 300)},
        )


@contextmanager
def _database(conn_factory: ConnFactory) -> Iterator[Connection[Any]]:
    """A connection for one tool call, closed afterwards; driver messages (which may name the DSN) stay out."""
    try:
        conn = conn_factory()
    except Exception as exc:
        logger.warning("database connection did not open: %s", type(exc).__name__)
        raise RuntimeError("database connection did not open") from None
    try:
        yield conn
    except psycopg.Error as exc:
        raise RuntimeError(f"database query did not complete ({type(exc).__name__})") from None
    finally:
        try:
            conn.close()
        except Exception:
            logger.warning("closing the database connection did not complete")


# ---------------------------------------------------------------- tools


def make_check_retraction_tool(support: _Support) -> Tool:
    """Build `check_retraction`: Crossref plus Europe PMC status of one cited paper (tier database)."""

    def run(args: BaseModel, ctx: ToolContext) -> dict[str, Any]:
        assert isinstance(args, CheckRetractionInput)
        params = {"doi": args.doi, "pmid": args.pmid}
        provenance = support.provenance("Crossref REST API; Europe PMC REST API", params, TOOL_VERSION)
        try:
            with support.timed(ctx, "check_retraction", params) as handle:
                result = support.checker.check(doi=args.doi, pmid=args.pmid)
                if handle is not None:
                    handle.set_output({"status": result.status, "doi": result.doi, "pmid": result.pmid})
        except ValueError as exc:
            return support.refusal(exc, tier=DATABASE_TIER, provenance=provenance)
        support.record.add_retraction(ctx.run_id, result)
        body = result.model_dump(exclude={"status", "message", "evidence_tier"})
        return support.result(result.status, result.message, tier=DATABASE_TIER, provenance=provenance, body=body)

    return Tool(
        name="check_retraction",
        description=(
            "Look up whether a cited paper has a retraction, expression of concern or correction recorded in "
            "Crossref (including Retraction Watch data) and Europe PMC. status is retracted, "
            "expression_of_concern, corrected, none_found or unknown. none_found means both sources hold the "
            "paper and list no notice; unknown means a source could not be read, and is not an absence of "
            "notices. Cite the sources named in cite_as. Evidence tier: database."
        ),
        input_model=CheckRetractionInput,
        fn=run,
        timeout_s=_RETRACTION_TIMEOUT_S,
    )


def make_recompute_p_tool(support: _Support) -> Tool:
    """Build `recompute_p`: p from a t, F, chi2 or z statistic, compared at the printed precision."""

    def run(args: BaseModel, ctx: ToolContext) -> dict[str, Any]:
        assert isinstance(args, RecomputePInput)
        params = args.model_dump()
        provenance = support.provenance("scipy.stats (computed here)", params, TOOL_VERSION)
        try:
            with support.timed(ctx, "recompute_p", params) as handle:
                result: PRecomputation = recompute_p(
                    args.test, args.statistic, None if args.test == "z" else args.df1,
                    args.df2 if args.test == "F" else None, args.two_sided,
                    reported_p=args.reported_p or None, statistic_decimals=args.statistic_decimals,
                )
                if handle is not None:
                    handle.set_output({"verdict": result.verdict, "p_value": result.p_value})
        except ValueError as exc:
            return support.refusal(exc, tier=PREDICTION_TIER, provenance=provenance)
        support.record.add_stat(ctx.run_id, result)
        return support.result(
            "ok", result.message, tier=PREDICTION_TIER, provenance=provenance,
            body=result.model_dump(exclude={"message", "evidence_tier"}),
        )

    return Tool(
        name="recompute_p",
        description=(
            "Recompute the p-value from a reported t, F, chi2 or z statistic and its degrees of freedom, and "
            "compare it with the reported p at the precision both were printed with. verdict is consistent, "
            "'possible inconsistency' or 'not checked' (no reported p). A possible inconsistency can come from "
            "a typo, a one-sided test or rounding; it is never evidence of misconduct. Evidence tier: "
            "computational_prediction."
        ),
        input_model=RecomputePInput,
        fn=run,
    )


def make_grim_check_tool(support: _Support) -> Tool:
    """Build `grim_check`: is a reported mean of integer data possible for its n."""

    def run(args: BaseModel, ctx: ToolContext) -> dict[str, Any]:
        assert isinstance(args, GrimInput)
        params = args.model_dump()
        provenance = support.provenance("GRIM test (computed here)", params, TOOL_VERSION)
        try:
            with support.timed(ctx, "grim_check", params) as handle:
                result: GrimResult = grim_check(args.mean, args.n, args.decimals, items=args.items)
                if handle is not None:
                    handle.set_output({"verdict": result.verdict})
        except ValueError as exc:
            return support.refusal(exc, tier=PREDICTION_TIER, provenance=provenance)
        support.record.add_stat(ctx.run_id, result)
        return support.result(
            "ok", result.message, tier=PREDICTION_TIER, provenance=provenance,
            body=result.model_dump(exclude={"message", "evidence_tier"}),
        )

    return Tool(
        name="grim_check",
        description=(
            "GRIM test: whether a reported mean of integer-valued data (counts, Likert items) can arise from "
            "n responses at the printed number of decimals. verdict is consistent, 'possible inconsistency' or "
            "'not informative' (n too large for the decimals). Only for integer data; a possible "
            "inconsistency is never evidence of misconduct. Evidence tier: computational_prediction."
        ),
        input_model=GrimInput,
        fn=run,
    )


def make_adjust_pvalues_tool(support: _Support) -> Tool:
    """Build `adjust_pvalues`: multiple-comparison adjustment by statsmodels."""

    def run(args: BaseModel, ctx: ToolContext) -> dict[str, Any]:
        assert isinstance(args, AdjustPValuesInput)
        params = {"n": len(args.p_values), "method": args.method, "alpha": args.alpha}
        provenance = support.provenance("statsmodels multipletests (computed here)", params, TOOL_VERSION)
        try:
            with support.timed(ctx, "adjust_pvalues", params) as handle:
                result: AdjustedPValues = adjust_pvalues(args.p_values, args.method, alpha=args.alpha)
                if handle is not None:
                    handle.set_output({"n_rejected": result.n_rejected})
        except ValueError as exc:
            return support.refusal(exc, tier=PREDICTION_TIER, provenance=provenance)
        support.record.add_stat(ctx.run_id, result)
        rows = [
            {"index": i, "p": p, "adjusted": adj, "reject": rej}
            for i, (p, adj, rej) in enumerate(zip(result.p_values, result.adjusted, result.reject, strict=True))
        ]
        message = (f"{result.n_rejected} of {len(rows)} p-values remain below alpha = {result.alpha} after "
                   f"{result.method} adjustment.")
        return support.result(
            "ok", message, tier=PREDICTION_TIER, provenance=provenance,
            body={"notes": result.notes, "method": result.method, "alpha": result.alpha,
                  "n_rejected": result.n_rejected, "n": len(rows), "adjusted_rows": rows},
        )

    return Tool(
        name="adjust_pvalues",
        description=(
            "Adjust a family of p-values for multiple comparisons with statsmodels multipletests (bonferroni, "
            "holm, fdr_bh and the other listed methods). Returns each adjusted p and whether it stays below "
            "alpha. Evidence tier: computational_prediction."
        ),
        input_model=AdjustPValuesInput,
        fn=run,
    )


def make_tier_and_wording_audit_tool(support: _Support) -> Tool:
    """Build `tier_and_wording_audit`: rule-based flags on statement wording and evidence tier."""

    def run(args: BaseModel, ctx: ToolContext) -> dict[str, Any]:
        assert isinstance(args, AuditInput)
        params = {"n_statements": len(args.statements)}
        provenance = support.provenance("word rules (computed here)", params, TOOL_VERSION)
        statements = [AuditStatement.model_validate(s.model_dump()) for s in args.statements]
        with support.timed(ctx, "tier_and_wording_audit", params) as handle:
            result = tier_and_wording_audit(statements)
            if handle is not None:
                handle.set_output({"flags": len(result.flags), "counts": result.counts})
        support.record.add_audit(ctx.run_id, result)
        message = (f"{len(result.flags)} flag(s) on {result.n_flagged_statements} of {result.n_statements} "
                   "statement(s). Flags mark wording to check, not verdicts.")
        return support.result(
            "ok", message, tier=PREDICTION_TIER, provenance=provenance,
            body=result.model_dump(exclude={"evidence_tier"}),
        )

    return Tool(
        name="tier_and_wording_audit",
        description=(
            "Rule-based audit of statements (no model): flags certainty wording (overclaim), causal wording, "
            "a computational_prediction not labelled 'predicted' or 'computed', and a prediction presented as "
            "observed fact (a literature or database statement citing computational_prediction evidence). "
            "Evidence tier: computational_prediction."
        ),
        input_model=AuditInput,
        fn=run,
    )


def make_check_independence_tool(support: _Support) -> Tool:
    """Build `check_independence`: pairs of evidence sharing an exact identifier."""

    def run(args: BaseModel, ctx: ToolContext) -> dict[str, Any]:
        assert isinstance(args, IndependenceInput)
        params = {"n_items": len(args.items)}
        provenance = support.provenance("identifier match (computed here)", params, TOOL_VERSION)
        items = [EvidenceItem.model_validate(i.model_dump()) for i in args.items]
        with support.timed(ctx, "check_independence", params) as handle:
            result = check_independence(items)
            if handle is not None:
                handle.set_output({"pairs": len(result.pairs)})
        support.record.add_independence(ctx.run_id, result)
        message = (f"{len(result.pairs)} pair(s) share an exact DOI, PMID, accession or cohort name; "
                   f"{result.n_independent_groups} independent group(s) among {result.n_items} item(s).")
        return support.result(
            "ok", message, tier=PREDICTION_TIER, provenance=provenance,
            body=result.model_dump(exclude={"evidence_tier"}),
        )

    return Tool(
        name="check_independence",
        description=(
            "Flag two pieces of evidence as not independent when they share an exact DOI, PMID, dataset "
            "accession or cohort name. Nothing else is inferred: items not flagged may still overlap under "
            "other names. Evidence tier: computational_prediction."
        ),
        input_model=IndependenceInput,
        fn=run,
    )


def _candidate_row(candidate: Any) -> dict[str, Any]:
    """One candidate as the model sees it, text clipped (the session keeps the full text)."""
    row = candidate.model_dump()
    row["text"] = _clip(row["text"], MAX_CANDIDATE_TEXT)
    return row


def make_find_contradicting_evidence_tool(support: _Support) -> Tool:
    """Build `find_contradicting_evidence`: opposing and null-result searches over the index, all tiers."""
    floor = support.settings.retrieval_min_score if support.settings is not None else DEFAULT_RETRIEVAL_MIN_SCORE

    def run(args: BaseModel, ctx: ToolContext) -> dict[str, Any]:
        assert isinstance(args, ContradictInput)
        params = {"claim_text": _clip(args.claim_text, 300), "k": args.k, "min_score": floor}
        provenance = support.provenance("hybrid search over the indexed corpus", params, TOOL_VERSION)
        try:
            with support.timed(ctx, "find_contradicting_evidence", params) as handle:
                with _database(support.conn_factory) as conn:
                    search = find_contradicting_evidence(
                        args.claim_text, conn=conn, embedder=support.embedder, k=args.k, min_score=floor
                    )
                if handle is not None:
                    handle.set_output({"status": search.status, "candidates": len(search.candidates),
                                       "n_documents_indexed": search.n_documents_indexed})
        except ValueError as exc:
            return support.refusal(exc, tier=PREDICTION_TIER, provenance=provenance)
        except (RuntimeError, OSError, LLMError) as exc:
            return support.error(exc, tool="find_contradicting_evidence", tier=PREDICTION_TIER, provenance=provenance)
        support.record.add_contradiction(ctx.run_id, search)
        body = search.model_dump(exclude={"status", "message", "evidence_tier", "candidates"})
        body["candidates"] = [_candidate_row(c) for c in search.candidates]
        output = support.result(search.status, search.message, tier=PREDICTION_TIER, provenance=provenance, body=body)
        shown = {row["chunk_id"] for row in output.get("candidates", [])}
        # Only candidates the model actually received become citable (full text kept in the session).
        support.session.record([chunk for chunk in search.retrieved if chunk.chunk_id in shown])
        return output

    return Tool(
        name="find_contradicting_evidence",
        description=(
            "Search the indexed corpus (all evidence tiers, tier given per passage) with opposing and "
            "null-result queries built from a claim, and return candidate passages that might contradict it. "
            "Judging each candidate's stance is your job; a counter-claim must cite a returned chunk_id with "
            "a verbatim quote. With nothing found the message reads 'no contradicting evidence found in the "
            "indexed corpus of N documents', which is about this index only, not about the literature."
        ),
        input_model=ContradictInput,
        fn=run,
        timeout_s=_CONTRADICT_TIMEOUT_S,
    )


# ---------------------------------------------------------------- factory


def make_critic_tools(
    *,
    checker: RetractionChecker,
    conn_factory: ConnFactory,
    embedder: Embedder,
    session: RetrievalSession,
    record: CriticRecord | None = None,
    settings: Settings | None = None,
    logger_factory: LoggerFactory | None = None,
    now: Clock = utcnow,
) -> tuple[list[Tool], CriticRecord]:
    """Agent 18's seven check tools and the record they write into (contract 19.2)."""
    if not isinstance(checker, RetractionChecker):
        raise TypeError("checker must be a RetractionChecker (see RetractionChecker.from_settings)")
    run_record = record if record is not None else CriticRecord()
    support = _Support(
        checker=checker, conn_factory=conn_factory, embedder=embedder, session=session, record=run_record,
        settings=settings, logger_factory=logger_factory, now=now,
    )
    tools = [
        make_check_retraction_tool(support),
        make_recompute_p_tool(support),
        make_grim_check_tool(support),
        make_adjust_pvalues_tool(support),
        make_tier_and_wording_audit_tool(support),
        make_check_independence_tool(support),
        make_find_contradicting_evidence_tool(support),
    ]
    return tools, run_record
