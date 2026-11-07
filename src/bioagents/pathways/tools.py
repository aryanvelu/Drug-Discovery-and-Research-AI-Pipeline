"""Model-callable pathway and network tools for agent 13 (contract 18.4).

Six tools: `reactome_pathways_for_gene`, `string_resolve`, `string_neighbours`,
`reactome_overrepresentation`, `string_enrichment` and `network_metrics`.

What the model may pass: gene terms (symbol, previous symbol, alias, HGNC id or Ensembl gene id), a score
threshold, a row count. Never a URL, a path, a species, a STRING version or a category: the hosts are fixed
and version-pinned in pieces 7.1 and 7.2, the species is 9606 everywhere, and STRING's category allow-list
lives in piece 7.3. Every argument is validated by its pydantic model before the tool body runs (rule 4),
and again by the data layer's own `check_*` functions.

Five rules are load-bearing here:

* **Identifier resolution comes first** (18.0). Gene terms go through `genomics.ids.resolve_gene_identity`
  (HGNC is the authority, so the GBA/GBA1 rename cannot pick the wrong gene) and then, for STRING, through
  `/get_string_ids`. If more than 10% of a submitted list fails to map, the tool **refuses and names** the
  items rather than analysing a list that quietly shrank.
* **A membership is not a mechanism, and an enrichment is not a membership.** Reactome memberships are tier
  `database`; enrichment and `network_metrics` are tier `computational_prediction`. Every statement these
  tools emit goes through `enrich.checked_statement`, so a banned word in generated wording raises here
  rather than reaching a report.
* **No combined score without its channels.** Every STRING edge is reported with all seven channel scores,
  its dominant channel and its `text_mining_driven` flag; there is no path through this module that prints
  the combined score alone.
* **Absence is not failure** (18.0, and the inversion this project already shipped once). A Reactome gene
  with no pathway, a STRING query with no edge above the threshold and an enrichment with no allow-listed
  term are all `status="not_found"` with a real sentence. An HTTP or transport failure is `status="error"`
  and says a request failed.
* **KEGG never arrives.** The allow-list is applied in `enrich.string_enrichment`; this layer additionally
  reports what was dropped, so a reader can see that categories were removed.

Every result carries `evidence_tier`, `licence`, `commercial_use_ok`, the source version (Reactome release
or STRING version), a retrieval timestamp and provenance (source, tool version, parameters). Results are
fitted to the per-tool output budget of 15.13 with `status`, the reasons and the caveats serialised first,
so a refusal or a caveat can never be the part that is truncated away. Steps are logged against the run's
own id (rule 6).

The `PathwayLedger` records what each call returned, per run: the agentic layer (7.5) may only report a
membership, a term or a metric that is in the ledger, and `network_metrics` measures exactly the edges this
run retrieved rather than a graph the model describes.
"""
from __future__ import annotations

import logging
import threading
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator
from pydantic_core import to_json

from bioagents.config import Settings
from bioagents.genomics.cache import GenomicsHTTPClient
from bioagents.genomics.ids import GeneIdentity, resolve_gene_identity
from bioagents.llm.errors import LLMError
from bioagents.pathways.enrich import (
    ALLOWED_STRING_CATEGORIES,
    DEFAULT_MAX_TERMS,
    DISCLAIMER,
    ENRICHMENT_NOTE,
    FDR_NOTE,
    HUMAN_ONLY_NOTE,
    MEMBERSHIP_VS_ENRICHMENT_NOTE,
    MIN_LIST_SIZE,
    PREDICTION_TIER,
    BackgroundNotSupported,
    BackgroundRequired,
    Enrichment,
    EnrichmentRefused,
    NetworkMetrics,
    ReactomeAnalysisHTTPClient,
    checked_statement,
    enrichment_statement,
    network_metrics,
    quoted,
    reactome_overrepresentation,
    string_enrichment,
)
from bioagents.pathways.reactome import (
    DATABASE_TIER,
    NOT_FOUND_NOTE,
    REACTOME_COMMERCIAL_USE_OK,
    REACTOME_LICENCE,
    REACTOME_SOURCE,
    RELEASE_NOTE,
    Pathway,
    membership_statement,
    uniprot_pathways,
)
from bioagents.pathways.string_db import (
    ATTRIBUTION,
    CHANNEL_LABELS,
    DEFAULT_LIMIT,
    DEFAULT_REQUIRED_SCORE,
    HUB_BIAS_NOTE,
    MAX_LIMIT,
    MAX_REQUIRED_SCORE,
    SCORE_NOTE,
    STRING_LICENCE,
    STRING_SOURCE,
    STRING_VERSION,
    TEXT_MINING_NOTE,
    Edge,
    IdMapping,
    StringHTTPClient,
    StringIdentifierNotFound,
    UnmappedIdentifiers,
    edge_statement,
    interaction_partners,
    resolve_string_ids,
)
from bioagents.steplog.logger import StepLogger
from bioagents.steplog.record import utcnow
from bioagents.tools import Tool, ToolContext
from bioagents.tools.registry import MAX_CONTENT_CHARS

logger = logging.getLogger(__name__)

TOOL_VERSION = "bioagents.pathways/0.1"
# The registry cuts content at MAX_CONTENT_CHARS, which would leave invalid JSON; stay inside this budget.
MAX_OUTPUT_CHARS = MAX_CONTENT_CHARS - 1_000

GENE_PATTERN = r"^[A-Za-z0-9][A-Za-z0-9._@:\-]{0,63}$"
MAX_GENES_PER_CALL = 100
MAX_STATEMENTS_SHOWN = 8
MAX_PATHWAYS_SHOWN = 40
MAX_EDGES_SHOWN = 50
MAX_UNMAPPED_FRACTION = 0.1  # contract 18.0
_MAX_TEXT = 300

# Serialised first: if anything is cut, it is never the status, the reasons or the caveats.
_HEAD_KEYS: tuple[str, ...] = (
    "status",
    "message",
    "error_type",
    "error_detail",
    "reasons",
    "statements",
    "notes",
    "evidence_tier",
    "licence",
    "commercial_use_ok",
    "attribution",
    "source_version",
    "reactome_release",
    "string_version",
    "disclaimer",
    "gene",
    "genes_submitted",
    "genes_unmapped",
    "n_genes_unmapped",
    "renamed_by_string",
    "background_size",
    "fdr_threshold",
    "n_significant",
    "terms_total",
    "terms_shown",
    "dropped_categories",
    "analysis_token",
    "analysis_url",
    "pathways_total",
    "pathways_shown",
    "counts",
    "edges_total",
    "edges_shown",
    "required_score",
    "limit",
    "n_nodes",
    "n_edges",
    "nodes_shown",
    "required_scores",
    "provenance",
)
# The long bodies, in the order they are emptied (least important first).
_TRIMMABLE_KEYS: tuple[str, ...] = ("mapped", "pathways", "nodes", "terms", "edges")
_ROW_FLOOR: dict[str, int] = {"mapped": 0, "pathways": 3, "nodes": 3, "terms": 3, "edges": 3}
_SHOWN_KEY: dict[str, str] = {
    "pathways": "pathways_shown",
    "terms": "terms_shown",
    "edges": "edges_shown",
    "nodes": "nodes_shown",
}
_FLAG_MARGIN_CHARS = 400

Clock = Callable[[], datetime]
LoggerFactory = Callable[[str], StepLogger]


# ------------------------------------------------------------------ what one run retrieved (the ledger)


class MembershipRecord(BaseModel):
    """One Reactome membership this run read, with the gene identity it was read for; `database` tier."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    hgnc_id: str = Field(pattern=r"^HGNC:[0-9]+$")
    symbol: str = Field(min_length=1, max_length=64)
    uniprot_accession: str = Field(min_length=1, max_length=16)
    pathway: Pathway
    reactome_release: str = Field(min_length=1, max_length=32)
    statement: str = Field(min_length=1)


class PathwayLedger:
    """Everything the pathway tools returned in a run, so a report can only name what the code retrieved."""

    def __init__(self) -> None:
        self._memberships: dict[str, list[MembershipRecord]] = {}
        self._enrichments: dict[str, list[Enrichment]] = {}
        self._edges: dict[str, list[Edge]] = {}
        self._scores: dict[str, list[int]] = {}
        self._metrics: dict[str, list[NetworkMetrics]] = {}
        self._lock = threading.Lock()  # tools run in worker threads

    def record_memberships(self, run_id: str, records: Sequence[MembershipRecord]) -> None:
        """Keep the memberships one `reactome_pathways_for_gene` call read."""
        with self._lock:
            self._memberships.setdefault(run_id, []).extend(records)

    def record_enrichment(self, run_id: str, enrichment: Enrichment) -> None:
        """Keep one enrichment result against the run that produced it."""
        with self._lock:
            self._enrichments.setdefault(run_id, []).append(enrichment)

    def record_edges(self, run_id: str, edges: Sequence[Edge], required_score: int) -> None:
        """Keep the edges one STRING call returned, and the threshold it used."""
        with self._lock:
            self._edges.setdefault(run_id, []).extend(edges)
            self._scores.setdefault(run_id, []).append(int(required_score))

    def record_metrics(self, run_id: str, metrics: NetworkMetrics) -> None:
        """Keep one `network_metrics` result against the run that produced it."""
        with self._lock:
            self._metrics.setdefault(run_id, []).append(metrics)

    def memberships(self, run_id: str) -> list[MembershipRecord]:
        """The memberships this run read, oldest first."""
        with self._lock:
            return list(self._memberships.get(run_id, []))

    def enrichments(self, run_id: str) -> list[Enrichment]:
        """The enrichment results this run produced, oldest first."""
        with self._lock:
            return list(self._enrichments.get(run_id, []))

    def edges(self, run_id: str) -> list[Edge]:
        """Every STRING edge this run retrieved, in the order the calls returned them."""
        with self._lock:
            return list(self._edges.get(run_id, []))

    def required_scores(self, run_id: str) -> list[int]:
        """The score thresholds the STRING calls of this run used (degree depends on them)."""
        with self._lock:
            return list(self._scores.get(run_id, []))

    def metrics(self, run_id: str) -> list[NetworkMetrics]:
        """The network metrics this run computed, oldest first."""
        with self._lock:
            return list(self._metrics.get(run_id, []))


# ---------------------------------------------------------- inputs (rule 4: checked before the body)


class GeneInput(BaseModel):
    """Arguments the model may pass to reactome_pathways_for_gene."""

    model_config = ConfigDict(extra="forbid", strict=True)

    gene: str = Field(
        min_length=1,
        max_length=64,
        pattern=GENE_PATTERN,
        description="Gene symbol, previous symbol, alias, HGNC id or Ensembl gene id (e.g. APP, HGNC:620).",
    )

    @field_validator("gene")
    @classmethod
    def _not_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("must not be blank")
        return value


class GeneListInput(BaseModel):
    """Arguments the model may pass to string_resolve."""

    model_config = ConfigDict(extra="forbid", strict=True)

    genes: list[str] = Field(
        min_length=1,
        max_length=MAX_GENES_PER_CALL,
        description="Gene symbols or ids, one per entry. Resolved through HGNC and then through STRING.",
    )


class NeighboursInput(BaseModel):
    """Arguments the model may pass to string_neighbours."""

    model_config = ConfigDict(extra="forbid", strict=True)

    genes: list[str] = Field(
        min_length=1,
        max_length=20,
        description="Gene symbols or ids whose STRING partners you want. Resolved before the query.",
    )
    # Required rather than defaulted, with the value to use stated in the description: contract 15.13 caps
    # the optional parameters across all strict tools in one request, and the shared citation models spend
    # most of that budget.
    required_score: int = Field(
        ge=0,
        le=MAX_REQUIRED_SCORE,
        description=f"STRING's combined-score threshold on its 0-1000 scale. Use "
        f"{DEFAULT_REQUIRED_SCORE} (high confidence) unless you have a reason to go lower.",
    )
    limit: int = Field(
        ge=1,
        le=MAX_LIMIT,
        description=f"How many partners per submitted protein to return (at most {MAX_LIMIT}). Use "
        f"{DEFAULT_LIMIT} unless you need more.",
    )


class ReactomeEnrichmentInput(BaseModel):
    """Arguments the model may pass to reactome_overrepresentation."""

    model_config = ConfigDict(extra="forbid", strict=True)

    genes: list[str] = Field(
        min_length=MIN_LIST_SIZE,
        max_length=MAX_GENES_PER_CALL,
        description="At least three gene symbols or ids. Fewer than ten carries a 'too small' caveat.",
    )
    genes_from_differential_expression: bool = Field(
        description="True when this list came out of a statistical test (e.g. agent 5's differential "
        "expression). Such a list needs a background, which Reactome cannot take, so the call is refused "
        "and you should use string_enrichment with a background instead.",
    )


class StringEnrichmentInput(BaseModel):
    """Arguments the model may pass to string_enrichment."""

    model_config = ConfigDict(extra="forbid", strict=True)

    genes: list[str] = Field(
        min_length=MIN_LIST_SIZE,
        max_length=MAX_GENES_PER_CALL,
        description="At least three gene symbols or ids. Fewer than ten carries a 'too small' caveat.",
    )
    background_genes: list[str] = Field(
        max_length=MAX_GENES_PER_CALL,
        description="The genes the analysis could have returned (e.g. every gene that passed the expression "
        "filter). Pass an empty list only when the gene list did not come from a statistical test.",
    )
    genes_from_differential_expression: bool = Field(
        description="True when this list came out of a statistical test. Then background_genes is required: "
        "testing such a list against the whole genome inflates every term.",
    )


class NetworkMetricsInput(BaseModel):
    """Arguments the model may pass to network_metrics."""

    model_config = ConfigDict(extra="forbid", strict=True)

    top_n: int = Field(
        ge=1,
        le=50,
        description="How many proteins to report, highest degree first, out of the network already "
        "retrieved. Use 10 unless you need more.",
    )


# ---------------------------------------------------------------------------------- output helpers


def _clip(text: Any, limit: int = _MAX_TEXT) -> str:
    """Shorten free text echoed back to the model (whitespace collapsed, ellipsis when cut)."""
    if text is None:
        return ""
    value = " ".join(str(text).split())
    return value if len(value) <= limit else value[: limit - 3] + "..."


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

    Two phases, as in `targets/tools.py`: first shorten whichever body is currently longest but never below
    its floor, then empty bodies in trim order. Rows are dropped entire - an edge is never shown with its
    channel scores trimmed off - and the `*_shown` counters follow the rows that remain so a cut list can
    never be read as the full answer.
    """
    output = _ordered(payload)
    if _json_chars(output) <= MAX_OUTPUT_CHARS:
        return output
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
        counter = _SHOWN_KEY.get(key)
        if counter and counter in output and isinstance(output.get(key), list):
            output[counter] = len(output[key])
    if _json_chars(output) > MAX_OUTPUT_CHARS:
        logger.warning("a pathway tool result did not fit the output budget even after trimming")
        output["budget_note"] = "rows were dropped to fit the tool output limit; the counts above are complete"
    return output


def _gene_view(identity: GeneIdentity, accession: str | None = None) -> dict[str, Any]:
    """The gene's stable ids, and which UniProt accession Reactome was asked about."""
    view: dict[str, Any] = {
        "hgnc_id": identity.hgnc_id,
        "symbol": identity.symbol,
        "ensembl_id": identity.ensembl_id,
        "uniprot_ids_in_hgnc": list(identity.uniprot_ids[:5]),
    }
    if accession is not None:
        view["uniprot_accession_queried"] = accession
    return view


def _pathway_view(pathway: Pathway, *, statement: str | None = None) -> dict[str, Any]:
    """One Reactome membership as the model sees it: the flags travel with the row, never stripped."""
    view: dict[str, Any] = {
        "st_id": pathway.st_id,
        "st_id_version": pathway.st_id_version,
        "name": _clip(pathway.display_name, 200),
        "is_inferred": pathway.is_inferred,
        "is_in_disease": pathway.is_in_disease,
        "species": pathway.species_name,
        "reactome_release": pathway.reactome_release,
        "evidence_tier": DATABASE_TIER,
    }
    if statement is not None:
        view["statement"] = statement
    return view


def _edge_view(edge: Edge) -> dict[str, Any]:
    """One STRING edge: the combined score only ever beside all seven channels and the text-mining label."""
    return {
        "protein_a": edge.preferred_name_a,
        "protein_b": edge.preferred_name_b,
        "string_id_a": edge.string_id_a,
        "string_id_b": edge.string_id_b,
        "combined_score": edge.score,
        "channel_scores": edge.channels,
        "channel_meanings": {name: CHANNEL_LABELS[name] for name in edge.channels},
        "dominant_channel": edge.dominant_channel,
        "text_mining_driven": edge.text_mining_driven,
        "has_experimental_channel": edge.has_experimental_channel,
        "string_version": edge.string_version,
        "evidence_tier": DATABASE_TIER,
        "statement": edge_statement(edge),
    }


def _term_view(enrichment: Enrichment, index: int) -> dict[str, Any]:
    """One enriched term as the model sees it: FDR beside p, with its own statement."""
    term = enrichment.terms[index]
    return {
        "term_id": term.term_id,
        "name": _clip(term.name, 200),
        "category": term.category,
        "p_value": term.p_value,
        "fdr": term.fdr,
        "significant_at_threshold": term.significant(enrichment.fdr_threshold),
        "genes_found": term.genes_found,
        "genes_in_term": term.genes_in_term,
        "genes": list(term.genes),
        "in_disease": term.in_disease,
        "source_version": term.source_version,
        "evidence_tier": PREDICTION_TIER,
        "statement": enrichment_statement(term, fdr_threshold=enrichment.fdr_threshold),
    }


def _mapping_view(mapping: IdMapping) -> dict[str, Any]:
    """What STRING made of a submitted list: every input that mapped, every one that did not, and renames."""
    return {
        "mapped": [
            {
                "submitted": entry.query_item,
                "string_id": entry.string_id,
                "string_preferred_name": entry.preferred_name,
                "renamed_by_string": entry.renamed,
                "annotation": _clip(entry.annotation, 200),
            }
            for entry in mapping.mapped
        ],
        "genes_unmapped": list(mapping.unmapped),
        "n_genes_unmapped": len(mapping.unmapped),
        "renamed_by_string": [
            f"{entry.query_item} -> {entry.preferred_name}" for entry in mapping.renamed
        ],
    }


# ------------------------------------------------------------------------------------ shared support


class _Support:
    """Clients, settings, logging, the ledger and the clock shared by the six pathway tools."""

    def __init__(
        self,
        reactome_http: ReactomeAnalysisHTTPClient,
        string_http: StringHTTPClient,
        identity_http: GenomicsHTTPClient,
        ledger: PathwayLedger,
        *,
        settings: Settings | None,
        logger_factory: LoggerFactory | None,
        now: Clock,
    ) -> None:
        self.reactome_http = reactome_http
        self.string_http = string_http
        self.identity_http = identity_http
        self.ledger = ledger
        # Kept for symmetry with the other tool factories and for the CLI's wiring. No pathway tool reads
        # configuration today: contract 18 adds no `Settings` field for this piece, and the thresholds that
        # matter (required_score, the FDR cut, the category allow-list) are arguments or module constants.
        # Adding a setting is a contract change, not a build-time decision.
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

    def provenance(self, source: str, parameters: dict[str, Any], version: str | None) -> dict[str, Any]:
        """Source, tool version, parameters, timestamp and the source's own version."""
        return {
            "source": source,
            "tool_version": TOOL_VERSION,
            "parameters": parameters,
            "timestamp": self.now().isoformat(),
            "source_version": version,
        }

    def result(
        self,
        status: str,
        message: str,
        *,
        source: str,
        provenance: dict[str, Any],
        tier: str,
        licence: str,
        commercial_use_ok: bool,
        version: str | None = None,
        reasons: Sequence[str] | None = None,
        statements: Sequence[str] | None = None,
        notes: Sequence[str] | None = None,
        body: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """One tool result in the fixed shape: status first, wording checked, fitted to the budget."""
        payload: dict[str, Any] = {
            "status": status,
            "message": checked_statement(_clip(message, 1_200)),
            "reasons": [_clip(reason, 800) for reason in reasons or []],
            "statements": [checked_statement(statement) for statement in statements or []],
            "notes": [*(notes or []), HUMAN_ONLY_NOTE],
            "evidence_tier": tier,
            "licence": licence,
            "commercial_use_ok": commercial_use_ok,
            "source_version": version,
            "disclaimer": DISCLAIMER,
            "provenance": provenance,
        }
        payload.update(body or {})
        return _fit(payload)

    def failure(
        self,
        exc: Exception,
        *,
        tool: str,
        source: str,
        provenance: dict[str, Any],
        tier: str,
        licence: str,
        commercial_use_ok: bool,
        ctx: ToolContext,
    ) -> dict[str, Any]:
        """A failed lookup reported as a failure, never as "not found" (18.0's absence/failure rule)."""
        logger.warning("%s failed (%s)", tool, type(exc).__name__)
        self.log(ctx, f"{tool}:error", {"error_type": type(exc).__name__}, error=_clip(exc, 400))
        # The exception's own text is data, not our wording: it travels in `error_detail`, which is not
        # word-checked, so an error message cannot trip the banned-word guard and raise inside a failure.
        return self.result(
            "error",
            "The request failed. Nothing follows from this: it is a failed request, not an absence of "
            "data. See error_type and error_detail.",
            source=source,
            provenance=provenance,
            tier=tier,
            licence=licence,
            commercial_use_ok=commercial_use_ok,
            reasons=[NOT_FOUND_NOTE],
            body={"error_type": type(exc).__name__, "error_detail": _clip(exc, 300)},
        )

    def refusal(
        self,
        exc: EnrichmentRefused,
        *,
        tool: str,
        source: str,
        provenance: dict[str, Any],
        licence: str,
        commercial_use_ok: bool,
        ctx: ToolContext,
        tier: str = PREDICTION_TIER,
    ) -> dict[str, Any]:
        """A guard refusal: the analysis was not run, and the reason names what to change."""
        logger.info("%s refused (%s)", tool, type(exc).__name__)
        self.log(ctx, f"{tool}:refused", {"reason": type(exc).__name__}, error=_clip(exc, 400))
        unmapped = list(getattr(exc, "unmapped", []) or [])
        return self.result(
            "refused",
            "The analysis was not run, because running it would produce a misleading number. See "
            "error_detail for what to change.",
            source=source,
            provenance=provenance,
            tier=tier,
            licence=licence,
            commercial_use_ok=commercial_use_ok,
            reasons=[ENRICHMENT_NOTE, FDR_NOTE],
            body={
                "error_type": type(exc).__name__,
                "error_detail": _clip(exc, 800),
                "genes_unmapped": unmapped,
                "n_genes_unmapped": len(unmapped),
            },
        )

    def identity(self, ctx: ToolContext, term: str) -> GeneIdentity | None:
        """Resolve one gene term through HGNC, so a renamed symbol cannot pick the wrong gene (18.0)."""
        with self.timed(ctx, "tool", "resolve_gene", {"gene": _clip(term, 64)}):
            return resolve_gene_identity(self.identity_http, term)

    def resolve_all(
        self, ctx: ToolContext, terms: Sequence[str]
    ) -> tuple[list[GeneIdentity], list[str]]:
        """(the identities HGNC resolved, the terms it did not), in the order they were submitted."""
        identities: list[GeneIdentity] = []
        unresolved: list[str] = []
        for term in terms:
            try:
                identity = self.identity(ctx, term)
            except (LLMError, ValueError) as exc:
                logger.warning("HGNC lookup failed for a submitted gene (%s)", type(exc).__name__)
                identity = None
            if identity is None:
                unresolved.append(term)
            else:
                identities.append(identity)
        return identities, unresolved

    def unmapped_refusal(
        self, *, submitted: Sequence[str], unresolved: Sequence[str], where: str
    ) -> str | None:
        """The refusal sentence when too much of a list failed to map, or None when it is within 10%."""
        if not unresolved:
            return None
        fraction = len(unresolved) / max(1, len(submitted))
        if fraction <= MAX_UNMAPPED_FRACTION:
            return None
        return (
            f"Refused: {where} could not map {len(unresolved)} of {len(submitted)} submitted identifiers "
            f"({100.0 * fraction:.0f}%, above the {100.0 * MAX_UNMAPPED_FRACTION:.0f}% limit): "
            f"{', '.join(unresolved[:20])}. Correct or drop them and ask again; nothing was analysed, "
            "because an answer about a list that quietly shrank is not an answer about the list you asked "
            "about."
        )


# ------------------------------------------------------------------- reactome_pathways_for_gene


def make_reactome_pathways_tool(support: _Support) -> Tool:
    """Build `reactome_pathways_for_gene`: the curated pathways Reactome lists for one gene; `database`."""

    def run(args: BaseModel, ctx: ToolContext) -> dict[str, Any]:
        assert isinstance(args, GeneInput)
        parameters: dict[str, Any] = {"gene": _clip(args.gene, 64)}
        provenance = support.provenance(REACTOME_SOURCE, parameters, None)
        fixed = {
            "source": REACTOME_SOURCE,
            "provenance": provenance,
            "tier": DATABASE_TIER,
            "licence": REACTOME_LICENCE,
            "commercial_use_ok": REACTOME_COMMERCIAL_USE_OK,
        }
        try:
            identity = support.identity(ctx, args.gene)
        except (LLMError, ValueError) as exc:
            return support.failure(exc, tool="reactome_pathways_for_gene", ctx=ctx, **fixed)
        if identity is None:
            return support.result(
                "not_found",
                f"{quoted(_clip(args.gene, 64))} was not resolved to a gene by HGNC, so Reactome was not "
                "asked.",
                reasons=[NOT_FOUND_NOTE],
                **fixed,
            )
        parameters["hgnc_id"] = identity.hgnc_id
        if not identity.uniprot_ids:
            return support.result(
                "refused",
                f"HGNC lists no UniProt accession for {quoted(identity.symbol)} ({identity.hgnc_id}), and "
                "Reactome's pathway mapping is keyed by protein accession, so nothing was looked up. A gene "
                "with no protein product has no entry here; that is not a statement about the gene.",
                reasons=[NOT_FOUND_NOTE],
                body={"gene": _gene_view(identity)},
                **fixed,
            )
        accession = identity.uniprot_ids[0]
        parameters["uniprot_accession"] = accession
        try:
            with support.timed(ctx, "tool", "reactome_uniprot_pathways", {"accession": accession}):
                lookup = uniprot_pathways(support.reactome_http, accession)
        except (LLMError, ValueError, TypeError) as exc:
            return support.failure(exc, tool="reactome_pathways_for_gene", ctx=ctx, **fixed)
        release = lookup.reactome_release
        provenance["source_version"] = release
        notes = [*lookup.notes, RELEASE_NOTE, MEMBERSHIP_VS_ENRICHMENT_NOTE]
        if len(identity.uniprot_ids) > 1:
            notes.append(
                f"HGNC lists {len(identity.uniprot_ids)} UniProt accessions for this gene "
                f"({', '.join(identity.uniprot_ids[:5])}); {accession} was the one queried."
            )
        if lookup.status == "not_found":
            return support.result(
                "not_found",
                f"Reactome v{release} lists no pathway for {quoted(identity.symbol)} (UniProt {accession}).",
                version=release,
                reasons=lookup.reasons,
                notes=notes,
                body={"gene": _gene_view(identity, accession), "pathways_total": 0, "pathways_shown": 0},
                **fixed,
            )
        records = [
            MembershipRecord(
                hgnc_id=identity.hgnc_id,
                symbol=identity.symbol,
                uniprot_accession=accession,
                pathway=pathway,
                reactome_release=release,
                statement=checked_statement(membership_statement(accession, pathway)),
            )
            for pathway in lookup.pathways
        ]
        support.ledger.record_memberships(ctx.run_id, records)
        # Only the first rows carry their full sentence: the membership caveat is in `notes` for every row,
        # and repeating it forty times would spend the output budget on text the model already has.
        rows = [
            _pathway_view(
                record.pathway, statement=record.statement if index < MAX_STATEMENTS_SHOWN else None
            )
            for index, record in enumerate(records[:MAX_PATHWAYS_SHOWN])
        ]
        return support.result(
            "ok",
            f"Reactome v{release} lists {len(records)} pathway(s) with UniProt {accession} "
            f"({quoted(identity.symbol)}) as a participant. A membership says the protein takes part in the "
            "event Reactome curated; it is not a mechanism and not a claim about disease.",
            version=release,
            statements=[record.statement for record in records[:MAX_STATEMENTS_SHOWN]],
            notes=notes,
            body={
                "gene": _gene_view(identity, accession),
                "pathways_total": len(records),
                "pathways_shown": len(rows),
                "counts": lookup.counts,
                "pathways": rows,
            },
            **fixed,
        )

    return Tool(
        name="reactome_pathways_for_gene",
        description=(
            "Curated Reactome pathways that list one human gene's protein as a participant, with the "
            "Reactome release, each pathway's stable id and its is_inferred and is_in_disease flags. This "
            "is a DATABASE fact about membership: Reactome lists the protein in the event. It is NOT a "
            "mechanism - do not write that the gene drives, acts through, mediates or is required for the "
            "pathway - and is_in_disease is how Reactome annotates the event, not a statement that the gene "
            "causes a disease. An is_inferred pathway was inferred electronically and is weaker evidence "
            "than a curated one. No pathway listed means Reactome lists none, not that the protein has no "
            "pathway role."
        ),
        input_model=GeneInput,
        fn=run,
        timeout_s=180.0,
    )


# -------------------------------------------------------------------------------- string_resolve


def _string_fixed() -> dict[str, Any]:
    """The licence, tier and source fields every STRING result carries (CC BY 4.0, attribution required)."""
    return {
        "source": STRING_SOURCE,
        "tier": DATABASE_TIER,
        "licence": STRING_LICENCE.licence,
        "commercial_use_ok": STRING_LICENCE.commercial_use_ok,
    }


def _resolve_to_string_ids(
    support: _Support, ctx: ToolContext, terms: Sequence[str]
) -> tuple[list[GeneIdentity], IdMapping | None, str | None]:
    """HGNC identities, then STRING's own mapping; the third value is a refusal sentence or None.

    Both steps are needed (18.0): HGNC is the authority on what a symbol means, and STRING's
    `/get_string_ids` is the only way to learn which proteins STRING will actually accept.
    """
    identities, unresolved = support.resolve_all(ctx, terms)
    refusal = support.unmapped_refusal(submitted=terms, unresolved=unresolved, where="HGNC")
    if refusal is not None:
        return identities, None, refusal
    if not identities:
        return identities, None, (
            "Refused: HGNC resolved none of the submitted identifiers, so STRING was not asked."
        )
    symbols = [identity.symbol for identity in identities]
    with support.timed(ctx, "tool", "string_get_string_ids", {"n_genes": len(symbols)}):
        mapping = resolve_string_ids(
            support.string_http, symbols, max_unmapped_fraction=MAX_UNMAPPED_FRACTION
        )
    return identities, mapping, None


def make_string_resolve_tool(support: _Support) -> Tool:
    """Build `string_resolve`: gene terms to STRING protein ids, naming every input that did not map."""

    def run(args: BaseModel, ctx: ToolContext) -> dict[str, Any]:
        assert isinstance(args, GeneListInput)
        parameters: dict[str, Any] = {"n_genes": len(args.genes)}
        provenance = support.provenance(STRING_SOURCE, parameters, STRING_VERSION)
        fixed = {**_string_fixed(), "provenance": provenance}
        try:
            identities, mapping, refusal = _resolve_to_string_ids(support, ctx, args.genes)
        except UnmappedIdentifiers as exc:
            return support.result(
                "refused",
                "STRING does not recognise enough of these identifiers to analyse the list. See "
                "error_detail.",
                version=STRING_VERSION,
                reasons=[str(exc)],
                body={
                    "error_type": type(exc).__name__,
                    "error_detail": _clip(exc, 800),
                    "genes_unmapped": list(exc.mapping.unmapped),
                    "n_genes_unmapped": len(exc.mapping.unmapped),
                },
                **fixed,
            )
        except (LLMError, ValueError, TypeError) as exc:
            return support.failure(exc, tool="string_resolve", ctx=ctx, **fixed)
        if refusal is not None or mapping is None:
            return support.result(
                "refused",
                "The submitted identifiers could not be resolved, so nothing was analysed.",
                version=STRING_VERSION,
                reasons=[refusal or "no identifier resolved"],
                body={"genes_submitted": [_clip(gene, 64) for gene in args.genes]},
                **fixed,
            )
        view = _mapping_view(mapping)
        statements = [
            checked_statement(
                f"STRING v{STRING_VERSION} resolves {entry.query_item} to {entry.string_id}, which it calls "
                f"{quoted(entry.preferred_name)}."
            )
            for entry in mapping.renamed[:MAX_STATEMENTS_SHOWN]
        ]
        return support.result(
            "ok",
            f"STRING v{STRING_VERSION} mapped {len(mapping.mapped)} of {len(args.genes)} submitted "
            "identifier(s) to protein ids. Use these ids for the network and enrichment tools.",
            version=STRING_VERSION,
            statements=statements,
            notes=[ATTRIBUTION, SCORE_NOTE],
            body={
                "genes_submitted": [identity.symbol for identity in identities],
                "hgnc_ids": [identity.hgnc_id for identity in identities],
                **view,
            },
            **fixed,
        )

    return Tool(
        name="string_resolve",
        description=(
            "Resolve gene symbols or ids to STRING v12.5 protein ids, through HGNC first and then STRING's "
            "own /get_string_ids. Returns the id and the name STRING prefers for each input, every input "
            "that did NOT map, and every case where STRING's preferred name differs from the symbol "
            "submitted (GBA1 resolves to GBA, for example). If more than 10% of the list fails to map the "
            "call is refused and names the items: a result about a list that quietly shrank is not a result "
            "about the list you asked for."
        ),
        input_model=GeneListInput,
        fn=run,
        timeout_s=180.0,
    )


# ------------------------------------------------------------------------------ string_neighbours


def make_string_neighbours_tool(support: _Support) -> Tool:
    """Build `string_neighbours`: STRING's highest-scoring partners, each with all seven channel scores."""

    def run(args: BaseModel, ctx: ToolContext) -> dict[str, Any]:
        assert isinstance(args, NeighboursInput)
        parameters: dict[str, Any] = {
            "n_genes": len(args.genes),
            "required_score": args.required_score,
            "limit": args.limit,
        }
        provenance = support.provenance(STRING_SOURCE, parameters, STRING_VERSION)
        fixed = {**_string_fixed(), "provenance": provenance}
        try:
            identities, mapping, refusal = _resolve_to_string_ids(support, ctx, args.genes)
        except UnmappedIdentifiers as exc:
            return support.result(
                "refused",
                "STRING does not recognise enough of these identifiers to query the network.",
                version=STRING_VERSION,
                reasons=[str(exc)],
                body={
                    "error_type": type(exc).__name__,
                    "genes_unmapped": list(exc.mapping.unmapped),
                    "n_genes_unmapped": len(exc.mapping.unmapped),
                },
                **fixed,
            )
        except (LLMError, ValueError, TypeError) as exc:
            return support.failure(exc, tool="string_neighbours", ctx=ctx, **fixed)
        if refusal is not None or mapping is None:
            return support.result(
                "refused",
                "The submitted identifiers could not be resolved, so STRING was not queried.",
                version=STRING_VERSION,
                reasons=[refusal or "no identifier resolved"],
                **fixed,
            )
        try:
            with support.timed(
                ctx,
                "tool",
                "string_interaction_partners",
                {"n_ids": len(mapping.string_ids), "required_score": args.required_score},
            ):
                edges = interaction_partners(
                    support.string_http,
                    mapping.string_ids,
                    required_score=args.required_score,
                    limit=args.limit,
                )
        except StringIdentifierNotFound as exc:
            return support.result(
                "not_found",
                f"STRING v{STRING_VERSION} does not know these protein ids, so it lists no partner for "
                "them. That is an absence in STRING, not evidence that the proteins have no partners.",
                version=STRING_VERSION,
                reasons=[_clip(exc, 400), NOT_FOUND_NOTE],
                **fixed,
            )
        except (LLMError, ValueError, TypeError) as exc:
            return support.failure(exc, tool="string_neighbours", ctx=ctx, **fixed)
        support.ledger.record_edges(ctx.run_id, edges, args.required_score)
        queried = {identity.symbol.upper() for identity in identities}
        mined = [edge for edge in edges if edge.text_mining_driven]
        experimental = [edge for edge in edges if edge.has_experimental_channel]
        notes = [SCORE_NOTE, HUB_BIAS_NOTE, ATTRIBUTION]
        if mined:
            notes.insert(1, TEXT_MINING_NOTE)
        if not edges:
            return support.result(
                "not_found",
                f"STRING v{STRING_VERSION} lists no partner at or above combined score "
                f"{args.required_score} for {', '.join(sorted(queried)) or 'these proteins'}. That is an "
                "absence at this threshold, not evidence that no partner exists; a lower threshold returns "
                "weaker associations.",
                version=STRING_VERSION,
                reasons=[NOT_FOUND_NOTE],
                notes=notes,
                body={
                    "genes_submitted": sorted(queried),
                    "required_score": args.required_score,
                    "limit": args.limit,
                    "edges_total": 0,
                    "edges_shown": 0,
                },
                **fixed,
            )
        rows = [_edge_view(edge) for edge in edges[:MAX_EDGES_SHOWN]]
        return support.result(
            "ok",
            f"STRING v{STRING_VERSION} lists {len(edges)} association(s) at combined score "
            f"{args.required_score} or above for {', '.join(sorted(queried))}. A combined score is a "
            "confidence that a functional association exists; it is not a probability of physical binding "
            f"and not evidence of a direct interaction. {len(mined)} of these edges are carried by text "
            f"mining (co-mention in papers) and {len(experimental)} have an experimental channel above zero.",
            version=STRING_VERSION,
            statements=[edge_statement(edge) for edge in edges[:MAX_STATEMENTS_SHOWN]],
            notes=notes,
            body={
                "genes_submitted": sorted(queried),
                "required_score": args.required_score,
                "limit": args.limit,
                "edges_total": len(edges),
                "edges_shown": len(rows),
                "n_text_mining_driven": len(mined),
                "n_with_experimental_channel": len(experimental),
                "edges": rows,
            },
            **fixed,
        )

    return Tool(
        name="string_neighbours",
        description=(
            "STRING v12.5 interaction partners of one or more human proteins, each edge reported with ALL "
            "seven channel scores (neighbourhood, fusion, co-occurrence, co-expression, experiments, "
            "databases, text mining), its dominant channel and whether it is text-mining driven. A combined "
            "score is a confidence that a functional association exists: it is NOT a probability of "
            "physical binding and NOT evidence of a direct interaction, and an edge carried by text mining "
            "only means papers mention both proteins together. Never report the combined score without the "
            "channels. STRING has hub and literature bias, so a well-studied protein has more and higher "
            "edges. No edge at a threshold is an absence at that threshold, not proof of no partner."
        ),
        input_model=NeighboursInput,
        fn=run,
        timeout_s=180.0,
    )


# ------------------------------------------------------------------- reactome_overrepresentation


def _enrichment_body(enrichment: Enrichment) -> dict[str, Any]:
    """The shared body of an enrichment result: the counts first, the terms last."""
    return {
        "genes_submitted": list(enrichment.genes_submitted),
        "genes_unmapped": list(enrichment.genes_unmapped),
        "n_genes_unmapped": enrichment.n_genes_unmapped,
        "background_size": enrichment.background_size,
        "fdr_threshold": enrichment.fdr_threshold,
        "n_significant": enrichment.n_significant,
        "terms_total": enrichment.terms_total,
        "terms_shown": len(enrichment.terms),
        "dropped_categories": enrichment.dropped_categories,
        "analysis_token": enrichment.analysis_token,
        "analysis_url": enrichment.analysis_url,
        "terms": [_term_view(enrichment, index) for index in range(len(enrichment.terms))],
    }


def make_reactome_overrepresentation_tool(support: _Support) -> Tool:
    """Build `reactome_overrepresentation`: Reactome's analysis of one gene list, FDR beside every p."""

    def run(args: BaseModel, ctx: ToolContext) -> dict[str, Any]:
        assert isinstance(args, ReactomeEnrichmentInput)
        parameters: dict[str, Any] = {
            "n_genes": len(args.genes),
            "from_differential_expression": args.genes_from_differential_expression,
        }
        provenance = support.provenance("Reactome AnalysisService", parameters, None)
        fixed = {
            "source": "Reactome AnalysisService",
            "provenance": provenance,
            "licence": REACTOME_LICENCE,
            "commercial_use_ok": REACTOME_COMMERCIAL_USE_OK,
        }
        if args.genes_from_differential_expression:
            # Refused before any request: Reactome's AnalysisService cannot take a background, so there is
            # no version of this call that would be honest about a differential-expression list (18.3).
            return support.refusal(
                BackgroundNotSupported(
                    "Refused: this gene list came out of a statistical test, so it needs a background - the "
                    "genes the test could have returned. Reactome's AnalysisService takes no background "
                    "list, so nothing was asked. Use string_enrichment with background_genes instead."
                ),
                tool="reactome_overrepresentation",
                ctx=ctx,
                **fixed,
            )
        try:
            identities, unresolved = support.resolve_all(ctx, args.genes)
        except (LLMError, ValueError) as exc:
            return support.failure(exc, tool="reactome_overrepresentation", ctx=ctx, tier=PREDICTION_TIER, **fixed)
        refusal = support.unmapped_refusal(submitted=args.genes, unresolved=unresolved, where="HGNC")
        if refusal is not None or len(identities) < MIN_LIST_SIZE:
            return support.result(
                "refused",
                "The gene list was not analysed. See error_detail for what to change.",
                tier=PREDICTION_TIER,
                reasons=[
                    refusal
                    or (
                        f"Refused: HGNC resolved only {len(identities)} of {len(args.genes)} identifiers, "
                        f"fewer than the {MIN_LIST_SIZE} an over-representation analysis needs."
                    )
                ],
                body={"genes_unmapped": unresolved, "n_genes_unmapped": len(unresolved)},
                **fixed,
            )
        symbols = [identity.symbol for identity in identities]
        try:
            with support.timed(ctx, "tool", "reactome_overrepresentation", {"n_genes": len(symbols)}):
                enrichment = reactome_overrepresentation(
                    support.reactome_http,
                    symbols,
                    from_differential_expression=args.genes_from_differential_expression,
                    max_terms=DEFAULT_MAX_TERMS,
                )
        except EnrichmentRefused as exc:
            return support.refusal(exc, tool="reactome_overrepresentation", ctx=ctx, **fixed)
        except (LLMError, ValueError, TypeError) as exc:
            return support.failure(exc, tool="reactome_overrepresentation", ctx=ctx, tier=PREDICTION_TIER, **fixed)
        support.ledger.record_enrichment(ctx.run_id, enrichment)
        provenance["source_version"] = enrichment.source_version
        message = (
            f"Reactome's AnalysisService (release {enrichment.source_version}) reports "
            f"{enrichment.terms_total} pathway(s) for this list of {len(symbols)} gene(s); the "
            f"{len(enrichment.terms)} with the lowest FDR were retrieved and {enrichment.n_significant} of "
            f"those are at FDR {enrichment.fdr_threshold:g} or below. Every term is a statistic over the "
            "list that was submitted, not a curated fact about any of its genes."
            if enrichment.status == "ok"
            else (
                f"Reactome's AnalysisService (release {enrichment.source_version}) reports no pathway at "
                f"FDR {enrichment.fdr_threshold:g} or below for this list."
            )
        )
        return support.result(
            enrichment.status,
            message,
            tier=PREDICTION_TIER,
            version=enrichment.source_version,
            reasons=enrichment.reasons,
            statements=enrichment.statements,
            notes=enrichment.caveats,
            body=_enrichment_body(enrichment),
            **fixed,
        )

    return Tool(
        name="reactome_overrepresentation",
        description=(
            "Reactome's over-representation analysis for a gene list: which curated pathways the list "
            "overlaps more than the reference set, each with its FDR next to its raw p-value and the "
            "analysis token a human can use to re-open it on Reactome's site. This is a COMPUTATIONAL "
            "PREDICTION over the list you submitted, not a curated fact and not a mechanism: never write "
            "that the genes drive, mediate or are required for a pathway. A pathway is never called "
            "enriched on a raw p-value - always report the FDR. At least 3 genes are required and fewer "
            "than 10 is flagged as too small to be reliable. Reactome's service cannot take a background "
            "gene list, so a list that came out of a statistical test is REFUSED here: use "
            "string_enrichment with background_genes instead."
        ),
        input_model=ReactomeEnrichmentInput,
        fn=run,
        timeout_s=300.0,
    )


# ------------------------------------------------------------------------------ string_enrichment


def make_string_enrichment_tool(support: _Support) -> Tool:
    """Build `string_enrichment`: STRING's functional enrichment, allow-listed to five categories."""

    def run(args: BaseModel, ctx: ToolContext) -> dict[str, Any]:
        assert isinstance(args, StringEnrichmentInput)
        parameters: dict[str, Any] = {
            "n_genes": len(args.genes),
            "n_background": len(args.background_genes),
            "from_differential_expression": args.genes_from_differential_expression,
            "allowed_categories": list(ALLOWED_STRING_CATEGORIES),
        }
        provenance = support.provenance(STRING_SOURCE, parameters, STRING_VERSION)
        fixed = {**_string_fixed(), "provenance": provenance}
        enrich_fixed = {**fixed, "tier": PREDICTION_TIER}
        if args.genes_from_differential_expression and not args.background_genes:
            # Refused before any request (18.3): a differential-expression list measured against STRING's
            # whole annotated genome inflates every term, so there is nothing worth fetching.
            return support.refusal(
                BackgroundRequired(
                    "Refused: this gene list came out of a statistical test and no background_genes were "
                    "given, so STRING would compare it against its whole annotated genome and inflate every "
                    "term. Supply the genes the test could have returned and ask again."
                ),
                tool="string_enrichment",
                ctx=ctx,
                **enrich_fixed,
            )
        try:
            _, mapping, refusal = _resolve_to_string_ids(support, ctx, args.genes)
            background_ids: list[str] = []
            if args.background_genes:
                _, background_mapping, background_refusal = _resolve_to_string_ids(
                    support, ctx, args.background_genes
                )
                if background_refusal is not None or background_mapping is None:
                    return support.result(
                        "refused",
                        "The background gene list could not be resolved, so nothing was analysed: an "
                        "analysis against a background that lost most of its genes is worse than none.",
                        version=STRING_VERSION,
                        reasons=[background_refusal or "no background identifier resolved"],
                        **enrich_fixed,
                    )
                background_ids = background_mapping.string_ids
        except UnmappedIdentifiers as exc:
            return support.result(
                "refused",
                "STRING does not recognise enough of these identifiers to run an enrichment.",
                version=STRING_VERSION,
                reasons=[str(exc)],
                body={
                    "error_type": type(exc).__name__,
                    "genes_unmapped": list(exc.mapping.unmapped),
                    "n_genes_unmapped": len(exc.mapping.unmapped),
                },
                **enrich_fixed,
            )
        except (LLMError, ValueError, TypeError) as exc:
            return support.failure(exc, tool="string_enrichment", ctx=ctx, **enrich_fixed)
        if refusal is not None or mapping is None:
            return support.result(
                "refused",
                "The submitted identifiers could not be resolved, so STRING was not asked.",
                version=STRING_VERSION,
                reasons=[refusal or "no identifier resolved"],
                **enrich_fixed,
            )
        try:
            with support.timed(
                ctx,
                "tool",
                "string_enrichment",
                {"n_ids": len(mapping.string_ids), "n_background": len(background_ids)},
            ):
                enrichment = string_enrichment(
                    support.string_http,
                    mapping.string_ids,
                    background=background_ids or None,
                    from_differential_expression=args.genes_from_differential_expression,
                    max_terms=DEFAULT_MAX_TERMS,
                )
        except EnrichmentRefused as exc:
            return support.refusal(exc, tool="string_enrichment", ctx=ctx, **enrich_fixed)
        except (LLMError, ValueError, TypeError) as exc:
            return support.failure(exc, tool="string_enrichment", ctx=ctx, **enrich_fixed)
        support.ledger.record_enrichment(ctx.run_id, enrichment)
        dropped = sum(enrichment.dropped_categories.values())
        message = (
            f"STRING v{STRING_VERSION} reports {enrichment.n_significant} term(s) at FDR "
            f"{enrichment.fdr_threshold:g} or below in the allowed categories "
            f"({', '.join(ALLOWED_STRING_CATEGORIES)}) for this list of "
            f"{len(enrichment.genes_submitted)} protein(s); {dropped} row(s) in other categories were "
            "dropped. Every term is a statistic over the list that was submitted."
            if enrichment.status == "ok"
            else (
                f"STRING v{STRING_VERSION} reports no term in the allowed categories at FDR "
                f"{enrichment.fdr_threshold:g} or below for this list; {dropped} row(s) in other categories "
                "were dropped."
            )
        )
        return support.result(
            enrichment.status,
            message,
            version=STRING_VERSION,
            reasons=enrichment.reasons,
            statements=enrichment.statements,
            notes=[*enrichment.caveats, ATTRIBUTION],
            body=_enrichment_body(enrichment),
            **enrich_fixed,
        )

    return Tool(
        name="string_enrichment",
        description=(
            "STRING v12.5 functional enrichment for a gene list, restricted to GO Process, GO Function, GO "
            "Component, Reactome (RCTM) and WikiPathways. Every other category STRING answers with - "
            "including KEGG, which this project never uses - is dropped and counted in dropped_categories. "
            "Each term carries its FDR next to its raw p-value; a term is never called enriched on a raw "
            "p-value. This is a COMPUTATIONAL PREDICTION over the list submitted, not a mechanism. At least "
            "3 genes are required and fewer than 10 is flagged as too small to be reliable. If the list "
            "came out of a statistical test, background_genes is REQUIRED: testing a differential-"
            "expression list against the whole genome inflates every term."
        ),
        input_model=StringEnrichmentInput,
        fn=run,
        timeout_s=300.0,
    )


# -------------------------------------------------------------------------------- network_metrics


def make_network_metrics_tool(support: _Support) -> Tool:
    """Build `network_metrics`: degree, weighted degree and clustering over the edges this run retrieved."""

    def run(args: BaseModel, ctx: ToolContext) -> dict[str, Any]:
        assert isinstance(args, NetworkMetricsInput)
        edges = support.ledger.edges(ctx.run_id)
        scores = support.ledger.required_scores(ctx.run_id)
        parameters: dict[str, Any] = {
            "top_n": args.top_n,
            "n_edges_retrieved": len(edges),
            "required_scores": sorted(set(scores)),
        }
        provenance = support.provenance(STRING_SOURCE, parameters, STRING_VERSION)
        fixed = {
            **_string_fixed(),
            "provenance": provenance,
            "tier": PREDICTION_TIER,  # our arithmetic over STRING's edges, not a STRING number
        }
        try:
            with support.timed(ctx, "tool", "network_metrics", {"n_edges": len(edges)}):
                metrics = network_metrics(edges, top_n=args.top_n, required_scores=scores)
        except (ValueError, TypeError) as exc:
            return support.failure(exc, tool="network_metrics", ctx=ctx, **fixed)
        support.ledger.record_metrics(ctx.run_id, metrics)
        if metrics.status == "not_found":
            return support.result(
                "not_found",
                "No STRING edge has been retrieved in this run, so there is no network to measure. Run "
                "string_neighbours first.",
                version=STRING_VERSION,
                reasons=metrics.reasons,
                notes=metrics.caveats,
                body={"n_nodes": 0, "n_edges": 0, "nodes_shown": 0},
                **fixed,
            )
        top = metrics.nodes[0]
        statements = [
            checked_statement(
                f"In the STRING v{metrics.string_version} subgraph this run retrieved "
                f"({metrics.n_edges} edge(s) over {metrics.n_nodes} protein(s), thresholds "
                f"{list(metrics.required_scores)}), {quoted(top.name)} has the highest degree: "
                f"{top.degree} partner(s), weighted degree {top.weighted_degree:g}, local clustering "
                f"{top.local_clustering:g}. Degree here is a property of what was retrieved, and STRING has "
                "hub and literature bias, so a high degree may reflect how well studied a protein is "
                "rather than its biology."
            )
        ]
        return support.result(
            "ok",
            f"Degree, weighted degree and local clustering over the {metrics.n_edges} STRING edge(s) this "
            f"run retrieved, for {metrics.n_nodes} protein(s). These numbers are this agent's arithmetic "
            "over the retrieved subgraph, not STRING's own values, and they change with the score "
            "threshold and with every further query.",
            version=metrics.string_version,
            statements=statements,
            notes=metrics.caveats,
            body={
                "n_nodes": metrics.n_nodes,
                "n_edges": metrics.n_edges,
                "nodes_shown": metrics.nodes_shown,
                "required_scores": list(metrics.required_scores),
                "nodes": [row.model_dump() for row in metrics.nodes],
            },
            **fixed,
        )

    return Tool(
        name="network_metrics",
        description=(
            "Degree, weighted degree and local clustering computed by this agent over the STRING edges "
            "already retrieved in this run (run string_neighbours first). These are COMPUTATIONAL "
            "PREDICTIONS about the retrieved subgraph, not STRING numbers and not properties of the "
            "proteins: a different score threshold or one more query changes every value. STRING has hub "
            "and literature bias, so a high degree may reflect how well studied a gene is rather than its "
            "biology, and a hub is never 'the key protein' in a pathway."
        ),
        input_model=NetworkMetricsInput,
        fn=run,
        timeout_s=60.0,
    )


# ------------------------------------------------------------------------------------------ factory


def make_pathway_tools(
    reactome_http: ReactomeAnalysisHTTPClient,
    string_http: StringHTTPClient,
    identity_http: GenomicsHTTPClient,
    *,
    ledger: PathwayLedger | None = None,
    settings: Settings | None = None,
    logger_factory: LoggerFactory | None = None,
    now: Clock = utcnow,
) -> tuple[list[Tool], PathwayLedger]:
    """The six pathway tools of piece 7.4, plus the ledger recording what they returned in each run.

    `reactome_http` must be Reactome's own client (its allow-list holds that host only, and it must be the
    analysis subclass so the enrichment POST exists); `string_http` must be the version-pinned STRING
    client; `identity_http` is the shared genomics client, used for HGNC resolution. Mixing them up is
    refused here rather than discovered as a wrong-host error inside a tool.
    """
    if not isinstance(reactome_http, ReactomeAnalysisHTTPClient):
        raise TypeError("reactome_http must be a ReactomeAnalysisHTTPClient (see reactome_analysis_client)")
    if not isinstance(string_http, StringHTTPClient):
        raise TypeError("string_http must be a StringHTTPClient (see string_db.string_http_client)")
    if isinstance(identity_http, (StringHTTPClient, ReactomeAnalysisHTTPClient)):
        raise TypeError("identity_http must be the shared genomics client, which may reach HGNC")
    book = ledger if ledger is not None else PathwayLedger()
    support = _Support(
        reactome_http,
        string_http,
        identity_http,
        book,
        settings=settings,
        logger_factory=logger_factory,
        now=now,
    )
    return (
        [
            make_reactome_pathways_tool(support),
            make_string_resolve_tool(support),
            make_string_neighbours_tool(support),
            make_reactome_overrepresentation_tool(support),
            make_string_enrichment_tool(support),
            make_network_metrics_tool(support),
        ],
        book,
    )


PATHWAY_TOOL_NAMES: tuple[str, ...] = (
    "reactome_pathways_for_gene",
    "string_resolve",
    "string_neighbours",
    "reactome_overrepresentation",
    "string_enrichment",
    "network_metrics",
)
# Which tier a statement about each tool's result may claim: a membership and an edge are database facts, a
# statistic computed over a list we chose is a prediction (contract 18.0).
TOOL_TIERS: dict[str, str] = {
    "reactome_pathways_for_gene": DATABASE_TIER,
    "string_resolve": DATABASE_TIER,
    "string_neighbours": DATABASE_TIER,
    "reactome_overrepresentation": PREDICTION_TIER,
    "string_enrichment": PREDICTION_TIER,
    "network_metrics": PREDICTION_TIER,
}
