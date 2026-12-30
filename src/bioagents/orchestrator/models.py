"""Data models for agent 19's ledger and specialist adapters (contract 19.3)."""
from __future__ import annotations

import logging
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from bioagents.agents.claims import Citation, RecordCitation
from bioagents.config import ModelPrice

# The standard logging path every other module in this package uses; nothing new is introduced here.
logger = logging.getLogger(__name__)

LedgerKind = Literal["chunk_ref", "computation", "metadata", "critique"]
EvidenceTier = Literal["literature", "database", "computational_prediction"]

# The specialists that have an adapter. Names are the CLI subcommands (and the `runs.agent` values the CLI
# writes), except agent 2, whose CLI command `ask` runs the whole agents 1-4 pipeline rather than agent 2.
SpecialistName = Literal[
    "literature_qa",  # agent 2
    "genomics",       # agent 5
    "structure",      # agent 6
    "variant",        # agent 7
    "transcripts",    # agent 8
    "singlecell",     # agent 9
    "dock",           # agent 10, local Vina only
    "compound",       # agent 11
    "targets",        # agent 12
    "pathways",       # agent 13
    "trials",         # agent 14
    "design",         # agent 17 (no CLI subcommand yet; named for the one it would get)
    "critique",       # agent 18 (no CLI subcommand yet); agent 19 runs it on its own draft, never as a planned task
]

# Cache token rates as multiples of the input price (contract 19.10), from Anthropic's prompt-caching
# documentation (checked 2026-11-07). Reads: 0.1x on claude-haiku-5-5 and claude-sonnet-5-5, 0.05x on claude-opus-5-5, 0.025x on
# claude-fable-5-1, so 0.1 is exact or an upper bound for every priced model. 5-minute writes: 1.25x on all of
# them. The client sends only 5-minute writes (no 1-hour TTL, which bills writes at 2x).
# Claude Opus 5.6 and Claude Sonnet 5.6 read at the same $0.20 and $0.10 per MTok as the 5-5 pair (model docs
# checked 2026-12-29), so 0.1 stays an upper bound for them too. On a tiered price the multipliers apply to
# whichever tier the prompt size selects, which keeps a long Haiku prompt from being priced at the short rate.
CACHE_READ_INPUT_MULTIPLIER = 0.1
CACHE_WRITE_INPUT_MULTIPLIER = 1.25

CHUNK_REF_PATTERN = re.compile(r"^chunk:([1-9][0-9]*)$")
DOCUMENT_REF_PATTERN = re.compile(r"^document:([1-9][0-9]*)#(title|journal|pub_year|doi|pmid|pmcid)$")
TOOL_REF_PATTERN = re.compile(r"^tool:([a-z][a-z0-9_]{0,63})(?::.*)?$")
_PRODUCER_PATTERN = r"^[a-z][a-z0-9_]{0,63}$"
_SITE_PATTERN = r"^[A-Za-z0-9-]{6,16}:[A-Za-z][0-9]{1,6}(:.{1,200})?$"
_MAX_TEXT = 4000


def _has_text(value: str) -> bool:
    """False for empty, whitespace-only or punctuation-only text."""
    return any(ch.isalnum() for ch in value)


class NewLedgerEntry(BaseModel):
    """One entry to append: what is claimed, where it comes from, its tier and which agent produced it.

    `source_ref` formats (checked here, and again by `ledger.verify`):
    - `chunk_ref`: `chunk:<chunk id>`, with the verbatim `quote` (at most 40 words, checked at verify time);
    - `metadata` from a document record: `document:<document id>#<field>`, tier `literature`, with the
      record's value in `quote`;
    - `metadata` from a curated database, and `computation`: `tool:<tool name>[:<detail>]`, naming the tool
      whose result in this run the statement rests on;
    - `critique`: free-form (agent 18's adapter will define it).
    """

    model_config = ConfigDict(extra="forbid")

    kind: LedgerKind
    source_ref: str = Field(min_length=1, max_length=500)
    claim_text: str = Field(min_length=1, max_length=_MAX_TEXT)
    quote: str | None = Field(default=None, max_length=_MAX_TEXT)
    evidence_tier: EvidenceTier
    produced_by: str = Field(pattern=_PRODUCER_PATTERN)
    parent_ids: list[int] = Field(default=[], max_length=50)

    @field_validator("claim_text")
    @classmethod
    def _claim_has_text(cls, value: str) -> str:
        if not _has_text(value):
            raise ValueError("claim_text must contain text")
        return value

    @field_validator("parent_ids")
    @classmethod
    def _positive_ids(cls, value: list[int]) -> list[int]:
        if any(item < 1 for item in value):
            raise ValueError("parent_ids must be positive ledger ids")
        return value

    @model_validator(mode="after")
    def _kind_matches_source(self) -> NewLedgerEntry:
        """Rule 4 for ledger writes: each kind carries the evidence its tier needs, and nothing else."""
        if self.kind == "chunk_ref":
            if not CHUNK_REF_PATTERN.fullmatch(self.source_ref):
                raise ValueError("a chunk_ref source_ref must be chunk:<id>")
            if self.quote is None or not _has_text(self.quote):
                raise ValueError("a chunk_ref needs the verbatim quote")
        elif self.kind == "computation":
            if self.evidence_tier != "computational_prediction":
                raise ValueError("a computation is always computational_prediction")
            if not TOOL_REF_PATTERN.fullmatch(self.source_ref):
                raise ValueError("a computation source_ref must be tool:<name>[:<detail>]")
            if self.quote is not None:
                raise ValueError("a computation carries no quote")
        elif self.kind == "metadata":
            self._check_metadata()
        return self

    def _check_metadata(self) -> None:
        if self.evidence_tier == "literature":
            if not DOCUMENT_REF_PATTERN.fullmatch(self.source_ref):
                raise ValueError("a literature metadata source_ref must be document:<id>#<field>")
            if self.quote is None or not _has_text(self.quote):
                raise ValueError("a literature metadata entry needs the record's value in quote")
        elif self.evidence_tier == "database":
            if not TOOL_REF_PATTERN.fullmatch(self.source_ref):
                raise ValueError("a database metadata source_ref must be tool:<name>[:<detail>]")
            if self.quote is not None:
                raise ValueError("a database metadata entry carries no quote")
        else:
            raise ValueError("a computational_prediction is a computation, not metadata")


class LedgerEntry(BaseModel):
    """A stored ledger row, read back as it is (the write-time rules ran when it was appended)."""

    id: int
    run_id: str
    kind: LedgerKind
    source_ref: str
    claim_text: str
    quote: str | None
    evidence_tier: EvidenceTier
    produced_by: str
    verified: bool
    verification: str | None
    parent_ids: list[int]
    created_at: datetime


def _rates_for_prompt(price: object, prompt_tokens: int) -> tuple[float, float] | None:
    """The (input, output) USD-per-million rates a prompt of this size pays; None if `price` has no known shape.

    A flat `(input, output)` price pays the same rates at any prompt size. A tiered
    `(input, output, threshold_tokens, input_above, output_above)` price pays the upper pair once the prompt
    passes `threshold_tokens` (Claude Haiku 5.5: 100K tokens).

    Anything else -- a bare number, a string, a sequence of another length or one holding something that is
    not a number -- is treated as no price at all rather than raising: `ProfilingLLMClient` prices a call
    from inside `complete`, and the profiler must never break the run it is only watching.
    """
    if not isinstance(price, Sequence) or isinstance(price, (str, bytes, bytearray)):
        return None
    try:
        if len(price) == 2:
            return float(price[0]), float(price[1])
        if len(price) == 5:
            if prompt_tokens > float(price[2]):
                return float(price[3]), float(price[4])
            return float(price[0]), float(price[1])
    except (TypeError, ValueError):
        return None
    return None  # an unreadable price is no price: the caller fails closed


def call_cost_usd(model: str, usage: Mapping[str, int], prices: Mapping[str, ModelPrice]) -> float | None:
    """Estimated USD for one model's token usage at `prices` (USD per million tokens); None if the model has no price.

    A model may carry a tiered price, in which case the tier is chosen by the size of this call's prompt.
    """
    price = prices.get(model)
    if price is None:
        return None
    # The tier is chosen by the whole prompt the API saw, `input_tokens + cache_read_tokens +
    # cache_write_tokens`: the API reports `input_tokens` as the uncached remainder only, so a 150K-token
    # prompt served mostly from cache arrives as a small `input_tokens` beside large cache counts. Pricing
    # that as a short prompt would undercount a call Anthropic bills at the long-prompt rates.
    prompt_tokens = (usage.get("input_tokens", 0)
                     + usage.get("cache_read_tokens", 0)
                     + usage.get("cache_write_tokens", 0))
    rates = _rates_for_prompt(price, prompt_tokens)
    if rates is None:
        return None
    input_price, output_price = rates
    tokens_in = (usage.get("input_tokens", 0)
                 + CACHE_READ_INPUT_MULTIPLIER * usage.get("cache_read_tokens", 0)
                 + CACHE_WRITE_INPUT_MULTIPLIER * usage.get("cache_write_tokens", 0))
    cost = (tokens_in * input_price + usage.get("output_tokens", 0) * output_price) / 1_000_000
    return cost if math.isfinite(cost) and cost >= 0 else None


def estimate_cost(usage_by_model: Mapping[str, Mapping[str, int]],
                  prices: Mapping[str, ModelPrice]) -> float | None:
    """Estimated USD over every model's usage; None (unknown) when any model that was used has no price.

    Each entry is priced as **one** call: on a tiered price the tier is chosen by the prompt size in that
    entry, so a dict holding the *sum* of several calls of one model is priced as a single long prompt. Where
    the individual calls are known -- which is everywhere in this codebase: `Budget.after_call` prices each
    call as it happens, and both step-log callers go through `step_usage` below -- use those instead. Summing
    fifteen 10K-token Haiku calls into one 150K-token entry charges them all at the above-100K rates and
    overstates the report by 5x (ticket T12, defect A; ticket T15 removed the last caller that did it).

    Kept because a caller that genuinely holds only per-model totals has no better option, and because the
    tests pin its semantics. No production code calls it as of T15.
    """
    total = 0.0
    for model, usage in usage_by_model.items():
        cost = call_cost_usd(model, usage, prices)
        if cost is None:
            return None
        total += cost
    return total


_STEP_USAGE_KEYS = ("input_tokens", "output_tokens", "cache_read_tokens", "cache_write_tokens")


@dataclass(frozen=True)
class StepUsage:
    """What a run's `llm` steps used and what they cost, each call priced on its own prompt.

    `by_model` holds the per-model token totals (reporting only -- never priced as one call).
    `cost_usd` is the exact sum of the per-call costs, and is None -- never 0.0 -- when no model call was
    seen or when `unpriced_call` is set, so a caller that fails closed on an unknown cost still does.

    `unreadable_steps` counts the `llm` steps whose recorded usage could not be read at all -- no `meta`
    mapping, or no `meta["usage"]` mapping. Those steps contribute no tokens and no cost, so a run holding
    one *understates* what it spent; the count is here so a caller can see that happened instead of being
    handed a total that silently left calls out (ticket T21 finding 1). It is a **count of unreadable
    records, not of model calls**: `model_calls` deliberately still excludes them, because the tokens of a
    call that failed before the API answered are not known and must not be guessed at.
    """

    by_model: dict[str, dict[str, int]]
    model_calls: int
    unpriced_call: bool
    cost_usd: float | None
    # Last, with a default: the two existing callers (`api.runner.usage_from_steps`,
    # `orchestrator.adapters._with_usage`) construct nothing here and read the fields they already read,
    # so this is additive -- no caller and no test that builds a StepUsage has to change.
    unreadable_steps: int = 0


def _step_tokens(usage: Mapping[str, Any]) -> dict[str, int]:
    """The four token counts from one `llm` step's recorded usage; anything unreadable counts as 0."""
    counts: dict[str, int] = {}
    for key in _STEP_USAGE_KEYS:
        value = usage.get(key, 0)
        readable = isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)
        counts[key] = int(value) if readable else 0
    return counts


def _step_model(record: Any, meta: Mapping[str, Any]) -> str:
    """The model id an `llm` step names: its `meta["model"]`, else the step name the loop set to the model."""
    model = meta.get("model")
    if isinstance(model, str) and model:
        return model
    name = getattr(record, "name", "")
    return name if isinstance(name, str) and name else "unknown"


def step_usage(records: Sequence[Any], prices: Mapping[str, ModelPrice]) -> StepUsage:
    """Total the `llm` steps' token usage per model and price **each call on its own prompt**.

    The one implementation of that rule for step records: `api.runner.usage_from_steps` (a whole run) and
    `orchestrator.adapters._with_usage` (one specialist) both call this, so the tiering rule cannot be
    fixed in one of them and left wrong in the other (CLAUDE.md 18.19, 18.27, 18.34; ticket T15).

    Per-call pricing is the point. On a tiered price the tier comes from the size of one prompt, so
    pricing a model's *summed* tokens reads the wrong tier: fifteen genuinely base-tier 10K-token Haiku
    calls sum to 150K and bill at the above-100K rates, overstating the cost 5x. The per-call costs are
    added with `math.fsum` (exact, rounded once) so a long run does not drift.

    Records are read by attribute (`kind`, `meta`, `name`) rather than by type, because the API layer
    holds them as plain objects; a step with no readable `meta["usage"]` -- a call that failed before the
    API answered -- reports no tokens and is not counted as a priced call. It **is** counted in
    `unreadable_steps` and logged at warning level, because dropping it silently makes the run's cost
    understate itself with nothing to show that it did (ticket T21 finding 1). Only `llm` steps are
    counted: a `tool` or `retrieval` step carries no usage and was never a model call.
    """
    by_model: dict[str, dict[str, int]] = {}
    costs: list[float] = []
    unpriced = False
    calls = 0
    unreadable = 0
    for record in records:
        if getattr(record, "kind", None) != "llm":
            continue
        meta = getattr(record, "meta", None) or {}
        if not isinstance(meta, Mapping):
            unreadable += 1
            logger.warning("llm step %r has no readable meta mapping; its tokens are missing from the "
                           "run's usage", getattr(record, "name", "?"))
            continue
        usage = meta.get("usage")
        if not isinstance(usage, Mapping):
            unreadable += 1
            logger.warning("llm step %r records no usage mapping (meta[\"usage\"] is %s); its tokens are "
                           "missing from the run's usage", getattr(record, "name", "?"), type(usage).__name__)
            continue
        model = _step_model(record, meta)
        call_usage = _step_tokens(usage)
        bucket = by_model.setdefault(model, dict.fromkeys(_STEP_USAGE_KEYS, 0))
        for key, value in call_usage.items():
            bucket[key] += value
        cost = call_cost_usd(model, call_usage, prices)
        if cost is None:
            unpriced = True  # one unpriced model makes the whole cost unknown, never zero
        else:
            costs.append(cost)
        calls += 1
    total = None if (calls == 0 or unpriced) else math.fsum(costs)
    return StepUsage(by_model=by_model, model_calls=calls, unpriced_call=unpriced, cost_usd=total,
                     unreadable_steps=unreadable)


class AgentResult(BaseModel):
    """What one specialist call returns to the orchestrator (contract 19.3).

    `status` is the specialist's own status (`ok`, `answered`, `not_found`, `refused`, ...); a refusal is a
    normal result. `error` is set only when the adapter could not run the specialist or record its ledger
    entries, or when the specialist itself reported `error`. `steps` is the number of model calls the
    specialist made and `usage` their token counts per model id. `cost_usd` is an estimate from `usage` at
    `Settings.model_prices_usd_per_mtok` (prices from CLAUDE.md, check against current pricing); it is None when
    the specialist made no model call or used a model with no price. `verdict` and `blockers` are set by agent
    18's adapter only (its overall verdict and every blocker item), so agent 19 sees a blocker even if the
    critique's ledger entries could not be written. `review_items` (agent 18's adapter only, contract 19.13)
    holds every critique item as a dict: statement_index, statement (the reviewed text), check, severity,
    finding, required_fix, origin ("code" or "model").
    """

    agent: SpecialistName
    status: str
    summary: str
    ledger_ids: list[int] = []
    cost_usd: float | None = None
    steps: int = 0
    error: str | None = None
    usage: dict[str, dict[str, int]] = {}
    verdict: str | None = None
    blockers: list[str] = []
    review_items: list[dict[str, Any]] = []


class ReportStatement(BaseModel):
    """One statement of a report for agent 18 to critique: its text, its tier, its literature citations, and
    the database-tier ledger records it rests on (`records`, contract 19.13; never literature support)."""

    model_config = ConfigDict(extra="forbid")

    text: str = Field(min_length=1, max_length=1000)
    evidence_tier: EvidenceTier = "literature"
    citations: list[Citation] = Field(default=[], max_length=5)
    records: list[RecordCitation] = Field(default=[], max_length=5)

    @field_validator("text")
    @classmethod
    def _text_has_text(cls, value: str) -> str:
        if not _has_text(value):
            raise ValueError("text must contain text")
        return value


class SpecialistTask(BaseModel):
    """The arguments one specialist call takes, checked before anything runs (rule 4).

    `question` is the request text every specialist needs (agent 7's query, agent 11's request, agent 17's
    hypothesis, agent 18's claim when `statements` is empty or the report's scope note when it is not).
    The other fields apply to some agents only; `adapters.run_specialist` refuses a task that sets a field
    its agent does not take, or misses one it needs.
    """

    model_config = ConfigDict(extra="forbid")

    agent: SpecialistName
    question: str = Field(min_length=1, max_length=4000)
    gene: str | None = Field(default=None, min_length=1, max_length=64, pattern=r"^[A-Za-z0-9:._-]+$")
    hgnc_id: str | None = Field(default=None, pattern=r"^HGNC:[0-9]+$")
    uniprot_id: str | None = Field(default=None, pattern=r"^[A-Za-z0-9-]{6,16}$")
    sites: list[str] = Field(default=[], max_length=10)
    smiles: list[str] = Field(default=[], max_length=200)
    confirm_as: str | None = Field(default=None, min_length=1, max_length=120)
    statements: list[ReportStatement] = Field(default=[], max_length=25)  # agent 18's report mode

    @field_validator("question")
    @classmethod
    def _question_has_text(cls, value: str) -> str:
        if not _has_text(value):
            raise ValueError("question must contain text")
        return value

    @field_validator("sites")
    @classmethod
    def _site_shape(cls, value: list[str]) -> list[str]:
        for site in value:
            if not re.fullmatch(_SITE_PATTERN, site):
                raise ValueError(f"site {site!r} must be ACCESSION:W123 or ACCESSION:W123:frame")
        return value

    @field_validator("smiles")
    @classmethod
    def _smiles_shape(cls, value: list[str]) -> list[str]:
        for item in value:
            if not item.strip() or len(item) > 500 or any(ch.isspace() for ch in item):
                raise ValueError("each SMILES must be one non-empty token of at most 500 characters")
        return value

    @model_validator(mode="after")
    def _fields_fit_agent(self) -> SpecialistTask:
        allowed = _TASK_FIELDS[self.agent]
        for name in ("gene", "hgnc_id", "uniprot_id", "confirm_as"):
            if getattr(self, name) is not None and name not in allowed:
                raise ValueError(f"{self.agent} does not take {name}")
        for name in ("sites", "smiles", "statements"):
            if getattr(self, name) and name not in allowed:
                raise ValueError(f"{self.agent} does not take {name}")
        if self.agent in _GENE_REQUIRED and self.gene is None:
            raise ValueError(f"{self.agent} needs gene")
        return self


# Which optional fields each specialist's entry point takes (mirrors the CLI subcommands' arguments).
_TASK_FIELDS: dict[str, frozenset[str]] = {
    "literature_qa": frozenset({"hgnc_id"}),  # passed as answer_question's gene_id (the search scope)
    "genomics": frozenset({"gene", "confirm_as"}),
    "structure": frozenset({"hgnc_id", "sites"}),
    "variant": frozenset(),
    "transcripts": frozenset({"gene"}),
    "singlecell": frozenset(),
    "dock": frozenset({"hgnc_id", "uniprot_id", "smiles"}),
    "compound": frozenset({"hgnc_id", "uniprot_id"}),
    "targets": frozenset(),
    "pathways": frozenset(),
    "trials": frozenset(),
    "design": frozenset({"gene"}),  # the hypothesis is `question`; the gene is optional and passed as given
    "critique": frozenset({"statements"}),
}
_GENE_REQUIRED = frozenset({"genomics", "transcripts"})
