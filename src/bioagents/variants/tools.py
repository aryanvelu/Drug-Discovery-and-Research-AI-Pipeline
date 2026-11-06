"""Model-callable variant tools for agent 7 (contracts 15.1 and 15.2).

`normalise_variant` (database), `get_clinvar_record` (database), `get_population_frequency` (database),
`get_vep_annotation` (database for the consequence, computational_prediction for the scores) and
`get_dbsnp_history` (database). Piece 5.2 adds `summarise_evidence` (the code-written evidence summary of
`evidence.py`) and `link_variant_to_structure` (hands the UniProt position and wild-type residue to agent 6's
numbering guard and structure search; measures nothing). Expected errors are results, never bare exceptions.

The model passes variant text, an optional gene, an enumerated numbering and rsIDs only: never a URL, a
path or code. Every variant tool normalises first and **refuses** a variant the normalisers disagree on,
naming both readings; legacy protein names must pass the residue-numbering guard before anything is looked
up. Every result carries `evidence_tier`, `licence`, `commercial_use_ok` and provenance (source, tool
version, parameters, timestamp, data release). Status and refusal reasons serialise first and the output
is fitted to the registry budget, so a refusal can never be truncated away.

Statements are written from fixed templates and checked against the banned-word list (contract 15.0);
database labels such as ClinVar's classification appear only as attributed verbatim quotes.
"""
from __future__ import annotations

import logging
import re
import threading
import time
from collections import OrderedDict
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator
from pydantic_core import to_json

from bioagents.config import Settings
from bioagents.genomics.cache import GenomicsHTTPClient
from bioagents.llm.errors import LLMError
from bioagents.steplog import StepLogger
from bioagents.structure.numbering import NumberingCheck
from bioagents.structure.sources import StructureHit, StructureHttp, find_structures
from bioagents.tools import Tool, ToolContext
from bioagents.tools.registry import MAX_CONTENT_CHARS
from bioagents.variants.clinvar import LIMITED_REVIEW_LABEL, clinvar_lookup, is_limited_review
from bioagents.variants.dbsnp import dbsnp_history
from bioagents.variants.evidence import VariantEvidence, summarise_evidence
from bioagents.variants.gnomad import GNOMAD_RELEASE, GnomadHTTPClient, population_frequency
from bioagents.variants.models import (
    DISCLAIMER,
    ClinVarRecord,
    Licence,
    NormalisedVariant,
    NotQueryable,
    PopulationFrequency,
    VariantQuery,
    VariantRefusal,
    VepAnnotation,
    checked_statement,
    combined_licence,
    require_agreement,
)
from bioagents.variants.normalise import (
    SERVICE_CLINGEN,
    SERVICE_MUTALYZER,
    SERVICE_VV,
    LegacyFrame,
    LegacyNormalisedVariant,
    ProteinSite,
    normalise_variant,
    protein_site,
)
from bioagents.variants.vep import ensembl_release, vep_lookup

logger = logging.getLogger(__name__)

TOOL_VERSION = "bioagents.variants/0.1"
DATABASE = "database"
PREDICTION = "computational_prediction"
# The registry cuts content at MAX_CONTENT_CHARS, which would leave invalid JSON; stay inside this budget.
MAX_OUTPUT_CHARS = MAX_CONTENT_CHARS - 1_000
_MAX_TEXT = 300
_MAX_LISTED = 20
_MEMO_SIZE = 256
# Head-first keys: if anything has to go, it is never these.
_HEAD_KEYS = ("status", "message", "candidate_frames", "statements", "evidence_tier", "licence",
              "commercial_use_ok", "disclaimer")

Now = Callable[[], datetime]

_VARIANT_TEXT_PATTERN = r"^[\w .:()\[\]>*+\-=/?;,ε]+$"
_GENE_PATTERN = r"^[A-Za-z0-9][A-Za-z0-9._@:\-]{0,63}$"
# A URL scheme prefix. Not a generic "letters then colon" rule: ENST00000346798.8:c.2149G>A and chr21:...
# have that shape and are legitimate variant text.
_URL_SCHEME_RE = re.compile(r"(?i)^(?:https?|s?ftp|file|data|javascript|mailto|gopher|ldap|smb|ssh)\s*:")

SOURCE_LICENCE_KEYS = {SERVICE_CLINGEN: "clingen", SERVICE_VV: "variantvalidator", SERVICE_MUTALYZER: "mutalyzer"}


def _utcnow() -> datetime:
    """Current UTC time (injectable so tests can fix the timestamp)."""
    return datetime.now(UTC)


# ----------------------------------------------------------------------------- inputs


class VariantInput(BaseModel):
    """Arguments the model may pass to any variant tool."""

    model_config = ConfigDict(extra="forbid", strict=True)

    variant: str = Field(
        min_length=1, max_length=200, pattern=_VARIANT_TEXT_PATTERN,
        description=(
            "The variant: versioned HGVS (NM_000484.4:c.2149G>A, NC_000021.9:g.25891784C>T), an rsID "
            "(rs63750264), a GRCh38 position (21-25891784-C-T) or a legacy protein name (N370S)."
        ),
    )
    gene: str | None = Field(
        default=None, min_length=1, max_length=64, pattern=_GENE_PATTERN,
        description="Gene symbol or HGNC id. Required for numbering='legacy_protein'.",
    )
    numbering: Literal["hgvs", "legacy_protein", "rsid", "genomic"] = Field(
        default="hgvs",
        description=(
            "How the variant is written. 'legacy_protein' (e.g. GBA1 N370S, MAPT P301L) is checked against "
            "UniProt canonical numbering first and stops on a mismatch."
        ),
    )

    @model_validator(mode="after")
    def _consistent(self) -> VariantInput:
        """Reject blank text and legacy names without a gene before anything runs."""
        if not self.variant.strip():
            raise ValueError("variant must not be blank")
        if "//" in self.variant or _URL_SCHEME_RE.match(self.variant.strip()):
            raise ValueError("variant must be a variant description, never a URL or a path")
        if self.numbering == "legacy_protein" and not self.gene:
            raise ValueError("numbering='legacy_protein' needs gene")
        if self.numbering == "rsid" and not self.variant.strip().lower().startswith("rs"):
            raise ValueError("numbering='rsid' needs an rsID such as rs63750264")
        return self

    def query(self) -> VariantQuery:
        """The equivalent VariantQuery."""
        return VariantQuery(text=self.variant.strip(), gene=self.gene, numbering=self.numbering)


class RsidInput(BaseModel):
    """Arguments for get_dbsnp_history."""

    model_config = ConfigDict(extra="forbid", strict=True)

    rsid: str = Field(min_length=3, max_length=16, pattern=r"^rs[1-9][0-9]{0,11}$", description="e.g. rs63750264")


# ----------------------------------------------------------------------------- output helpers


def _clip(text: Any, limit: int = _MAX_TEXT) -> str:
    """Shorten free text echoed back to the model."""
    value = " ".join(str(text).split())
    return value if len(value) <= limit else value[: limit - 3] + "..."


def _capped(items: list[Any], limit: int = _MAX_LISTED) -> list[Any]:
    """The first `limit` items, each long string clipped."""
    return [_clip(i) if isinstance(i, str) else i for i in items[:limit]]


def _json_chars(value: Any) -> int:
    """Length of the JSON the registry will make of `value`."""
    return len(to_json(value, fallback=str, inf_nan_mode="null").decode("utf-8"))


def _quote_label(label: str) -> str:
    """A database label made safe to sit inside our double-quoted attribution."""
    return _clip(label, 200).replace('"', "'")


def _fit(output: dict[str, Any]) -> dict[str, Any]:
    """Head keys first, then the rest; long lists and blocks shrink from the end until the JSON fits."""
    ordered = {k: output[k] for k in _HEAD_KEYS if k in output}
    ordered.update({k: v for k, v in output.items() if k not in ordered})
    for key in reversed([k for k in ordered if k not in _HEAD_KEYS]):
        if _json_chars(ordered) <= MAX_OUTPUT_CHARS:
            return ordered
        value = ordered[key]
        if isinstance(value, list):
            while value and _json_chars(ordered) > MAX_OUTPUT_CHARS:
                value.pop()
                ordered[f"{key}_truncated"] = True
        elif isinstance(value, (dict, str)) and key != "provenance":
            ordered[key] = "dropped to fit the tool output budget"
    if _json_chars(ordered) > MAX_OUTPUT_CHARS:
        logger.warning("a variant tool result did not fit the budget even after trimming")
        ordered["statements"] = _capped(ordered.get("statements", []), 5)
        ordered["candidate_frames"] = _capped(ordered.get("candidate_frames", []), 5)
    return ordered


class _Support:
    """Clients, settings and a small memo of normalisations shared by the variant tools."""

    def __init__(
        self,
        http: GenomicsHTTPClient,
        gnomad_http: GnomadHTTPClient,
        settings: Settings,
        structure_http: StructureHttp | None,
        now: Now,
    ) -> None:
        self.http = http
        self.gnomad_http = gnomad_http
        self.settings = settings
        self.structure_http = structure_http
        self.now = now
        self._memo: OrderedDict[tuple[str, str | None, str], NormalisedVariant | None] = OrderedDict()
        self._lock = threading.Lock()

    def normalise(self, args: VariantInput) -> NormalisedVariant | None:
        """Normalise once per (text, gene, numbering); refusals are raised, never memoised."""
        key = (args.variant.strip(), args.gene, args.numbering)
        with self._lock:
            if key in self._memo:
                cached = self._memo[key]
                return cached.model_copy(deep=True) if cached is not None else None
        variant = normalise_variant(self.http, args.query(), structure_http=self.structure_http)
        with self._lock:
            self._memo[key] = variant.model_copy(deep=True) if variant is not None else None
            while len(self._memo) > _MEMO_SIZE:
                self._memo.popitem(last=False)
        return variant

    def provenance(self, source: str, parameters: dict[str, Any], release: str | None) -> dict[str, Any]:
        """Source, tool version, parameters, timestamp and data release."""
        return {
            "source": source,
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
        tier: str,
        licence: Licence,
        provenance: dict[str, Any],
        statements: list[str] | None = None,
        body: dict[str, Any] | None = None,
        candidate_frames: list[str] | None = None,
    ) -> dict[str, Any]:
        """One tool result in the fixed shape, wording checked, fitted to the budget."""
        output: dict[str, Any] = {"status": status, "message": _clip(message, 1_500)}
        if candidate_frames:
            output["candidate_frames"] = _capped(candidate_frames, 12)
        output["statements"] = [checked_statement(s) for s in statements or []]
        output.update(
            evidence_tier=tier,
            licence=licence.licence,
            commercial_use_ok=licence.commercial_use_ok,
            disclaimer=DISCLAIMER,
            provenance=provenance,
        )
        output.update(body or {})
        return _fit(output)

    def refusal(self, exc: VariantRefusal, *, tier: str, licence: Licence, provenance: dict[str, Any]) -> dict[str, Any]:
        """A refusal result: the reason first, candidate frames when the numbering guard stopped it."""
        status = "refused" if exc.status in {"disagree", "not_queryable"} else exc.status
        return self.result(
            status, exc.message, tier=tier, licence=licence, provenance=provenance,
            candidate_frames=exc.candidate_frames, body={"refusal_kind": exc.status, "may_continue": False},
        )

    def error(self, exc: Exception, *, tier: str, licence: Licence, provenance: dict[str, Any]) -> dict[str, Any]:
        """A failed lookup reported as such (never as "not found")."""
        logger.warning("variant tool failed (%s)", type(exc).__name__)
        return self.result(
            "error",
            f"The lookup failed ({type(exc).__name__}: {_clip(exc, 400)}). Nothing can be concluded from this.",
            tier=tier, licence=licence, provenance=provenance,
        )

    def normalised(
        self, args: VariantInput, *, tier: str, licence: Licence, provenance: dict[str, Any]
    ) -> tuple[NormalisedVariant | None, dict[str, Any] | None]:
        """(variant, None) when it may be used downstream, else (None, the result to return)."""
        try:
            variant = self.normalise(args)
            if variant is None:
                return None, self.result(
                    "not_found",
                    "The variant could not be resolved (not in dbSNP, gene not in HGNC, or no registered "
                    "allele for that protein change). Not found here says nothing about the variant itself.",
                    tier=tier, licence=licence, provenance=provenance,
                )
            require_agreement(variant)
            return variant, None
        except VariantRefusal as exc:
            return None, self.refusal(exc, tier=tier, licence=licence, provenance=provenance)
        except (LLMError, ValueError) as exc:
            return None, self.error(exc, tier=tier, licence=licence, provenance=provenance)


def _parameters(args: VariantInput) -> dict[str, Any]:
    """The tool arguments, as recorded in provenance."""
    return {"variant": _clip(args.variant, 200), "gene": args.gene, "numbering": args.numbering}


ToolFn = Callable[[BaseModel, ToolContext], dict[str, Any]]


def _guarded(
    support: _Support, run: ToolFn, *, tier: str, licence_of: Callable[[BaseModel], Licence], source: str
) -> ToolFn:
    """`run`, but an expected error that escapes it (a refusal, a failed lookup, a statement failing the
    wording check) becomes this tool's own `status: "error"` / refusal result instead of a bare exception
    string from the registry. Anything else is a bug and still propagates."""

    def guarded(args: BaseModel, ctx: ToolContext) -> dict[str, Any]:
        try:
            return run(args, ctx)
        except (VariantRefusal, LLMError, ValueError) as exc:
            parameters = _parameters(args) if isinstance(args, VariantInput) else args.model_dump()
            provenance = support.provenance(source, parameters, None)
            if isinstance(exc, VariantRefusal):
                return support.refusal(exc, tier=tier, licence=licence_of(args), provenance=provenance)
            return support.error(exc, tier=tier, licence=licence_of(args), provenance=provenance)

    return guarded


def _variant_view(variant: NormalisedVariant) -> dict[str, Any]:
    """What the model sees of a normalised variant (with the numbering frame for a legacy protein name)."""
    view: dict[str, Any] = {
        "agreement": variant.agreement,
        "hgvs_g": variant.hgvs_g,
        "hgvs_c": variant.hgvs_c,
        "hgvs_p": variant.hgvs_p,
        "transcript": variant.transcript,
        "build": "GRCh38",
        "clingen_ca_id": variant.clingen_ca_id,
        "gene_hgnc_id": variant.gene_hgnc_id,
        "gnomad_id": variant.gnomad_id,
        "rsids": _capped(variant.rsids),
        "clinvar_variation_ids": _capped(variant.clinvar_variation_ids),
        "services": variant.services,
        "warnings": _capped(variant.warnings),
    }
    if isinstance(variant, LegacyNormalisedVariant):
        view["numbering_frame"] = _frame_view(variant.numbering_frame)
    return view


def _frame_view(frame: LegacyFrame) -> dict[str, Any]:
    """The numbering convention a legacy name was read in (contract 17.7), compact for the model."""
    return {
        "kind": frame.frame,
        "convention": frame.convention,
        "frame_id": frame.frame_id,
        "offset": frame.offset,
        "source": _clip(frame.source, 300),
        "legacy_name": frame.legacy_name,
        "mane_protein": frame.mane_protein,
        "mane_position": frame.mane_position,
        "canonical_id": frame.canonical_id,
        "canonical_position": frame.canonical_position,
        "uniprot_sequence_version": frame.sequence_version,
        "uniprot_release": frame.release,
        "statement": frame.statement,
    }


def _normalise_licence(args: VariantInput, services: list[str] | None = None) -> Licence:
    """Licences of the normalisers and lookups this numbering uses."""
    keys = [SOURCE_LICENCE_KEYS[s] for s in services or [SERVICE_CLINGEN, SERVICE_VV] if s in SOURCE_LICENCE_KEYS]
    if args.numbering == "rsid":
        keys.append("dbsnp")
    if args.numbering == "legacy_protein":
        keys += ["ensembl", "uniprot"]
    return combined_licence(*dict.fromkeys(keys))


# ----------------------------------------------------------------------------- normalise_variant


def make_normalise_variant_tool(support: _Support) -> Tool:
    """Build `normalise_variant`: one GRCh38 allele read by two services, or a refusal."""

    def run(args: BaseModel, ctx: ToolContext) -> dict[str, Any]:
        assert isinstance(args, VariantInput)
        licence = _normalise_licence(args)
        provenance = support.provenance(
            f"{SERVICE_CLINGEN} + {SERVICE_VV} (tie-break {SERVICE_MUTALYZER})", _parameters(args), "GRCh38"
        )
        try:
            variant = support.normalise(args)
        except VariantRefusal as exc:
            return support.refusal(exc, tier=DATABASE, licence=licence, provenance=provenance)
        except (LLMError, ValueError) as exc:
            return support.error(exc, tier=DATABASE, licence=licence, provenance=provenance)
        if variant is None:
            return support.result(
                "not_found",
                "The variant could not be resolved (not in dbSNP, gene not in HGNC, or no registered allele "
                "for that protein change). Not found here says nothing about the variant itself.",
                tier=DATABASE, licence=licence, provenance=provenance,
            )
        licence = _normalise_licence(args, variant.services)
        if variant.agreement == "disagree":
            readings = " ".join(w for w in variant.warnings if w.startswith("disagreement:"))
            return support.result(
                "refused",
                f"Refused: the normalisers read different alleles. {readings} No other tool will use this variant.",
                tier=DATABASE, licence=licence, provenance=provenance,
                body={"refusal_kind": "disagree", "may_continue": False, "variant": _variant_view(variant)},
            )
        # Name exactly the services that agreed (after a tie-break: the winner and Mutalyzer).
        if variant.agreement == "single_source":
            statements = [
                f"{' and '.join(variant.services)} read this as {variant.hgvs_g} on GRCh38 (single source: not "
                "cross-checked by a second service)."
            ]
        else:
            names = " and ".join(variant.services)
            statements = [f"{names} read this as {variant.hgvs_g} on GRCh38 (agreement: {variant.agreement})."]
        if variant.hgvs_c:
            protein = f", protein {variant.hgvs_p}" if variant.hgvs_p else ""
            statements.append(f"MANE Select: {variant.hgvs_c}{protein}.")
        if isinstance(variant, LegacyNormalisedVariant):
            statements.append(f"Numbering: {variant.numbering_frame.statement}.")
        if variant.agreement == "single_source":
            statements.append("Only one normaliser answered, so this reading is not cross-checked.")
        return support.result(
            "ok", "Normalised.", tier=DATABASE, licence=licence, provenance=provenance,
            statements=statements, body={"may_continue": True, "variant": _variant_view(variant)},
        )

    return Tool(
        name="normalise_variant",
        description=(
            "Normalise a human variant to one GRCh38 allele, checked by two services (ClinGen Allele Registry "
            "and VariantValidator, Mutalyzer as tie-break), with the MANE Select transcript, ClinGen CA id, "
            "rsIDs, gnomAD id and ClinVar ids. If the services disagree the result is refused and names both "
            "readings. Legacy protein names (N370S, P301L) need gene and numbering='legacy_protein' and stop "
            "with candidate numbering frames when UniProt canonical has a different residue there. Repeat "
            "expansions, APOE e2/e3/e4 haplotypes, structural and mitochondrial variants are unsupported."
        ),
        input_model=VariantInput,
        fn=_guarded(
            support, run, tier=DATABASE, licence_of=_normalise_licence,  # type: ignore[arg-type]
            source=f"{SERVICE_CLINGEN} + {SERVICE_VV} (tie-break {SERVICE_MUTALYZER})",
        ),
        timeout_s=180.0,
    )


# ----------------------------------------------------------------------------- get_clinvar_record


def _clinvar_statement(record: ClinVarRecord) -> str:
    """The fixed template quoting one ClinVar record."""
    stars = f"{record.stars} star{'s' if record.stars != 1 else ''}"
    text = (
        f'ClinVar: "{_quote_label(record.classification)}". '
        f'ClinVar review status: "{_quote_label(record.review_status)}" ({stars}). '
        f"Quoted from {record.release}, record {record.accession}; not a classification made by this agent."
    )
    if is_limited_review(record):
        text += f" {LIMITED_REVIEW_LABEL.capitalize()} (0-1 stars): not a settled classification."
    if record.conflicting:
        text += " ClinVar reports conflicting submissions for this record."
    return text


def _clinvar_view(record: ClinVarRecord) -> dict[str, Any]:
    """What the model sees of one ClinVar record."""
    return {
        "statement": checked_statement(_clinvar_statement(record)),
        "review_label": LIMITED_REVIEW_LABEL if is_limited_review(record) else None,
        "variation_id": record.variation_id,
        "accession": record.accession,
        "title": _clip(record.title, 200),
        "classification": record.classification,
        "review_status": record.review_status,
        "stars": record.stars,
        "conflicting": record.conflicting,
        "conditions": _capped(record.conditions, 10),
        "condition_count": len(record.conditions),
        "last_evaluated": record.last_evaluated,
        "submission_count": record.submitter_count,
    }


def make_get_clinvar_record_tool(support: _Support) -> Tool:
    """Build `get_clinvar_record`: ClinVar's germline classification, quoted with stars and release."""

    def run(args: BaseModel, ctx: ToolContext) -> dict[str, Any]:
        assert isinstance(args, VariantInput)
        licence = combined_licence("clinvar")
        provenance = support.provenance("NCBI ClinVar (E-utilities esearch/esummary/einfo)", _parameters(args), None)
        variant, refused = support.normalised(args, tier=DATABASE, licence=licence, provenance=provenance)
        if variant is None:
            return refused or {}
        try:
            records, release, skipped = clinvar_lookup(support.http, variant)
        except VariantRefusal as exc:
            return support.refusal(exc, tier=DATABASE, licence=licence, provenance=provenance)
        except (LLMError, ValueError) as exc:  # includes an unknown review status: never guessed
            return support.error(exc, tier=DATABASE, licence=licence, provenance=provenance)
        provenance["release"] = release
        provenance["parameters"]["hgvs_g"] = variant.hgvs_g
        body = {"variant_hgvs_g": variant.hgvs_g, "skipped_records": skipped}
        if not records:
            return support.result(
                "not_found",
                "No ClinVar germline record was found for this allele. Absence from ClinVar is not evidence "
                "either way.",
                tier=DATABASE, licence=licence, provenance=provenance, body=body,
                statements=[f"No germline record for {variant.hgvs_g} in {release}."],
            )
        views = sorted((_clinvar_view(r) for r in records), key=lambda v: -v["stars"])
        return support.result(
            "ok",
            f"{len(records)} ClinVar record(s). Classifications are ClinVar's, quoted; 0-1 star records are "
            "limited review.",
            tier=DATABASE, licence=licence, provenance=provenance,
            statements=[v["statement"] for v in views[:5]], body={**body, "records": views},
        )

    return Tool(
        name="get_clinvar_record",
        description=(
            "ClinVar germline records for a variant: ClinVar's own classification quoted verbatim, its review "
            "status and stars (0-1 stars = limited review), conflicts, conditions and the ClinVar release. "
            "The agent never assigns its own classification. Refuses a variant the normalisers disagree on."
        ),
        input_model=VariantInput,
        fn=_guarded(
            support, run, tier=DATABASE, licence_of=lambda _args: combined_licence("clinvar"),
            source="NCBI ClinVar (E-utilities esearch/esummary/einfo)",
        ),
        timeout_s=180.0,
    )


# ----------------------------------------------------------------------------- get_population_frequency

_GNOMAD_CONTEXT = (
    "Frequency is context, never grounds for exclusion: gnomAD is not a disease-free control set."
)


def _counts_statement(label: str, counts: Any) -> str:
    """One sequencing set's counts with the Wilson interval."""
    low, high = counts.af_ci95
    return (
        f"gnomAD r4 {label}: AC {counts.ac:,} / AN {counts.an:,}, AF {counts.af:.3g} "
        f"(Wilson 95% CI {low:.3g} to {high:.3g})."
    )


def _frequency_statements(freq: PopulationFrequency, common_af: float) -> list[str]:
    """Template statements for an observed variant."""
    statements = []
    if freq.exome is not None:
        statements.append(_counts_statement("exomes", freq.exome))
    if freq.genome is not None:
        statements.append(_counts_statement("genomes", freq.genome))
    if freq.faf95_max is not None:
        side = "above" if freq.faf95_max > common_af else "at or below"
        statements.append(
            f"gnomAD r4 filtering allele frequency (95%, highest group) {freq.faf95_max:.3g}, {side} the "
            f"{common_af:g} common-variant threshold set in Settings."
        )
    if freq.filters:
        statements.append(f"gnomAD quality filters on this site: {', '.join(freq.filters[:6])}.")
    statements.append(_GNOMAD_CONTEXT)
    return statements


def make_get_population_frequency_tool(support: _Support) -> Tool:
    """Build `get_population_frequency`: gnomAD r4 counts with Wilson intervals, never an exclusion."""

    def run(args: BaseModel, ctx: ToolContext) -> dict[str, Any]:
        assert isinstance(args, VariantInput)
        licence = combined_licence("gnomad")
        provenance = support.provenance("gnomAD GraphQL API (dataset gnomad_r4)", _parameters(args), GNOMAD_RELEASE)
        variant, refused = support.normalised(args, tier=DATABASE, licence=licence, provenance=provenance)
        if variant is None:
            return refused or {}
        provenance["parameters"]["gnomad_id"] = variant.gnomad_id
        try:
            freq = population_frequency(support.gnomad_http, variant)
        except VariantRefusal as exc:
            return support.refusal(exc, tier=DATABASE, licence=licence, provenance=provenance)
        except (LLMError, ValueError) as exc:
            return support.error(exc, tier=DATABASE, licence=licence, provenance=provenance)
        if freq is None:
            return support.result(
                "not_found",
                "Not observed in gnomAD r4.",
                tier=DATABASE, licence=licence, provenance=provenance,
                statements=[
                    f"{variant.gnomad_id} is not observed in gnomAD r4. Not observed is not the same as harmless, "
                    "and not the same as absent from the population.",
                    _GNOMAD_CONTEXT,
                ],
                body={"observed": False, "gnomad_id": variant.gnomad_id},
            )
        common_af = support.settings.variant_common_af
        body = {
            "observed": True,
            "gnomad_id": freq.gnomad_id,
            "dataset": freq.dataset,
            "exome": freq.exome.model_dump() if freq.exome else None,
            "genome": freq.genome.model_dump() if freq.genome else None,
            "faf95_max": freq.faf95_max,
            "common_af_threshold": common_af,
            "filters": _capped(freq.filters),
            "warnings": _capped(freq.warnings, 5),
            "ancestry": [a.model_dump() for a in freq.ancestry],
        }
        return support.result(
            "ok", "Observed in gnomAD r4.", tier=DATABASE, licence=licence, provenance=provenance,
            statements=_frequency_statements(freq, common_af), body=body,
        )

    return Tool(
        name="get_population_frequency",
        description=(
            "gnomAD r4 allele counts for a variant (exomes and genomes, Wilson 95% intervals, filtering allele "
            "frequency, ancestry groups). Frequency is context, never grounds for excluding a variant; "
            "'not observed in gnomAD r4' is never evidence that a variant is harmless. gnomAD allows about one "
            "request per 6.5 s, so calls queue. Refuses a variant the normalisers disagree on."
        ),
        input_model=VariantInput,
        fn=_guarded(
            support, run, tier=DATABASE, licence_of=lambda _args: combined_licence("gnomad"),
            source="gnomAD GraphQL API (dataset gnomad_r4)",
        ),
        timeout_s=300.0,
    )


# ----------------------------------------------------------------------------- get_vep_annotation


def _band(value: float, cutoffs: tuple[float, ...]) -> float | None:
    """The highest cutoff the value reaches, or None below all of them."""
    reached = [c for c in sorted(cutoffs) if value >= c]
    return reached[-1] if reached else None


def _protein_change(hgvs_p: str | None) -> str | None:
    """The p. part of a protein HGVS without the prediction parentheses ("p.(Val717Ile)" -> "p.Val717Ile")."""
    if not hgvs_p or ":" not in hgvs_p:
        return None
    return hgvs_p.split(":", 1)[1].replace("(", "").replace(")", "")


def _score_blocks(annotation: VepAnnotation, settings: Settings) -> tuple[dict[str, Any], list[str], list[str]]:
    """Predictor blocks (each with tier and licence), their statements, and the licence keys used."""
    blocks: dict[str, Any] = {}
    statements: list[str] = []
    keys: list[str] = []
    if annotation.alphamissense is not None:
        label = _quote_label(annotation.alphamissense_class or "no class given")
        text = (
            f'AlphaMissense: "{label}" (score {annotation.alphamissense:.4g}). A computational prediction, '
            "never evidence on its own."
        )
        blocks["alphamissense"] = {"score": annotation.alphamissense, "class": annotation.alphamissense_class,
                                   "statement": text, "evidence_tier": PREDICTION, **_licence_fields("alphamissense")}
        statements.append(text)
        keys.append("alphamissense")
    elif "missense_variant" not in annotation.consequence_terms:
        statements.append("AlphaMissense not applied: it covers missense substitutions only.")
    if annotation.cadd_phred is not None:
        low, high = settings.variant_cadd_phred_cutoffs
        reached = _band(annotation.cadd_phred, (low, high))
        where = f"at or above the {reached:g} cutoff" if reached is not None else f"below the {low:g} cutoff"
        text = (
            f"CADD PHRED {annotation.cadd_phred:.3g}, {where} (PHRED {low:g} = top {100 * 10 ** (-low / 10):.3g}% "
            f"and {high:g} = top {100 * 10 ** (-high / 10):.3g}% of possible substitutions). A computational prediction."
        )
        blocks["cadd"] = {"phred": annotation.cadd_phred, "statement": text, "evidence_tier": PREDICTION,
                          **_licence_fields("cadd")}
        statements.append(text)
        keys.append("cadd")
    if annotation.spliceai:
        deltas = [v for k, v in annotation.spliceai.items() if k.startswith("DS_")]
        if deltas:
            top = max(deltas)
            reached = _band(top, settings.variant_spliceai_cutoffs)
            cutoffs = "/".join(f"{c:g}" for c in settings.variant_spliceai_cutoffs)
            where = f"at or above the {reached:g} cutoff" if reached is not None else "below every cutoff"
            text = f"SpliceAI highest delta score {top:.2f}, {where} ({cutoffs}). A computational prediction."
            statements.append(text)
        else:
            text = "SpliceAI returned no delta scores."
        blocks["spliceai"] = {"scores": annotation.spliceai, "statement": text, "evidence_tier": PREDICTION,
                              **_licence_fields("spliceai")}
        keys.append("spliceai")
    return blocks, statements, keys


def _licence_fields(key: str) -> dict[str, Any]:
    """`licence` and `commercial_use_ok` of one source, for a block."""
    licence = combined_licence(key)
    return {"licence": licence.licence, "commercial_use_ok": licence.commercial_use_ok}


def make_get_vep_annotation_tool(support: _Support) -> Tool:
    """Build `get_vep_annotation`: VEP's MANE Select consequence plus AlphaMissense, CADD and SpliceAI."""

    def run(args: BaseModel, ctx: ToolContext) -> dict[str, Any]:
        assert isinstance(args, VariantInput)
        licence = combined_licence("ensembl", "alphamissense", "cadd", "spliceai")
        provenance = support.provenance("Ensembl VEP REST", _parameters(args), None)
        variant, refused = support.normalised(args, tier=PREDICTION, licence=licence, provenance=provenance)
        if variant is None:
            return refused or {}
        try:
            annotation, details = vep_lookup(support.http, variant)
        except VariantRefusal as exc:
            return support.refusal(exc, tier=PREDICTION, licence=licence, provenance=provenance)
        except (LLMError, ValueError) as exc:
            return support.error(exc, tier=PREDICTION, licence=licence, provenance=provenance)
        provenance["release"] = ensembl_release(support.http)
        provenance["parameters"]["hgvs_g"] = variant.hgvs_g
        if annotation is None:
            return support.result(
                "not_found", "VEP returned no annotation for this allele.", tier=PREDICTION,
                licence=licence, provenance=provenance,
            )
        kind = details.get("transcript_kind", "none")
        # The chosen transcript's own terms only: the most severe consequence may be on another transcript.
        terms = ", ".join(annotation.consequence_terms) or "none given"
        statements = [
            f"VEP consequence on {annotation.transcript or 'no transcript'} ({kind}): {terms}"
            f"{'; protein change ' + annotation.hgvs_p if annotation.hgvs_p else ''}."
        ]
        if kind == "mane_select_unmatched":
            statements += [_clip(w, 500) for w in details.get("warnings") or []]
        elif kind != "mane_select":
            statements.append("No MANE Select transcript consequence was returned; this is not the MANE reading.")
        expected, found = _protein_change(variant.hgvs_p), _protein_change(annotation.hgvs_p)
        round_trip = None if not (expected and found) else expected == found
        if round_trip is False:
            statements.append(
                f"VEP's protein change {found} differs from the normaliser's {expected}; check before using either."
            )
        blocks, score_statements, keys = _score_blocks(annotation, support.settings)
        licence = combined_licence("ensembl", *keys)
        consequence = {
            "most_severe_across_all_transcripts": annotation.most_severe_consequence,
            "transcript": annotation.transcript,
            "transcript_kind": kind,
            "mane_select_refseq": details.get("mane_select_refseq"),
            "consequence_terms": annotation.consequence_terms,
            "hgvs_p": annotation.hgvs_p,
            "impact": details.get("impact"),
            "protein_round_trip_matches": round_trip,
            "other_transcripts": max(0, int(details.get("transcript_consequence_count", 0)) - 1),
            "evidence_tier": DATABASE,
            **_licence_fields("ensembl"),
        }
        return support.result(
            "ok", "Consequence is Ensembl annotation; scores are computational predictions.",
            tier=PREDICTION, licence=licence, provenance=provenance,
            statements=statements + score_statements, body={"consequence": consequence, "scores": blocks},
        )

    return Tool(
        name="get_vep_annotation",
        description=(
            "Ensembl VEP for a variant: the consequence on the MANE Select transcript (database) and predictor "
            "scores (computational predictions): AlphaMissense (missense only), CADD and SpliceAI, each with "
            "its licence and commercial-use flag. Scores are never evidence on their own. Refuses a variant "
            "the normalisers disagree on."
        ),
        input_model=VariantInput,
        fn=_guarded(
            support, run, tier=PREDICTION,
            licence_of=lambda _args: combined_licence("ensembl", "alphamissense", "cadd", "spliceai"),
            source="Ensembl VEP REST",
        ),
        timeout_s=180.0,
    )


# ----------------------------------------------------------------------------- get_dbsnp_history


def make_get_dbsnp_history_tool(support: _Support) -> Tool:
    """Build `get_dbsnp_history`: an rsID's merges, withdrawal, build and GRCh38 alleles."""

    def run(args: BaseModel, ctx: ToolContext) -> dict[str, Any]:
        assert isinstance(args, RsidInput)
        licence = combined_licence("dbsnp")
        provenance = support.provenance("NCBI Variation Services (dbSNP)", {"rsid": args.rsid}, None)
        try:
            history = dbsnp_history(support.http, args.rsid)
        except (LLMError, ValueError) as exc:
            return support.error(exc, tier=DATABASE, licence=licence, provenance=provenance)
        if not history.get("found"):
            return support.result(
                "not_found", f"dbSNP has no record {args.rsid}. Not found here says nothing about the variant.",
                tier=DATABASE, licence=licence, provenance=provenance,
            )
        provenance["release"] = f"dbSNP build {history.get('dbsnp_build')}"
        alleles = history.get("grch38_alleles") or []
        statements = [f"dbSNP: {args.rsid} lists {len(alleles)} non-reference allele(s) on GRCh38."]
        if history.get("merged"):
            statements.append(f"dbSNP merged {args.rsid} into {history.get('current_rsid')}.")
        if history.get("withdrawn"):
            statements.append(f"dbSNP marks {args.rsid} as withdrawn.")
        if len(alleles) > 1:
            statements.append("An rsID with several alleles does not name one variant; use the HGVS of the allele meant.")
        return support.result(
            "ok", "dbSNP record found.", tier=DATABASE, licence=licence, provenance=provenance,
            statements=statements, body={"history": history},
        )

    return Tool(
        name="get_dbsnp_history",
        description=(
            "dbSNP history for an rsID: whether it was merged or withdrawn, creation and update dates, the build, "
            "its GRCh38 alleles (an rsID can name several) and how many PMIDs cite it."
        ),
        input_model=RsidInput,
        fn=_guarded(
            support, run, tier=DATABASE, licence_of=lambda _args: combined_licence("dbsnp"),
            source="NCBI Variation Services (dbSNP)",
        ),
        timeout_s=60.0,
    )


# ----------------------------------------------------------------------------- summarise_evidence (piece 5.2)

LoggerFactory = Callable[[str], StepLogger]
_PREDICTOR_LICENCE_KEYS = {"AlphaMissense": "alphamissense", "CADD": "cadd", "SpliceAI": "spliceai"}
SUMMARISE_EVIDENCE_TIMEOUT_S = 420.0  # three lookups, one of them behind gnomAD's 6.5 s spacing
DEADLINE_MARGIN_S = 2.0  # stop recording a little before the registry stops waiting
_EVIDENCE_SOURCE = "ClinVar + gnomAD r4 + Ensembl VEP, summarised in code (bioagents.variants.evidence)"


def _lookup_error(exc: Exception) -> str:
    """A failed lookup in a few words, for a gap statement."""
    return f"{type(exc).__name__}: {_clip(getattr(exc, 'message', exc), 200)}"


def _evidence_licence(evidence: VariantEvidence) -> Licence:
    """Licences of every source the summary drew on: normalisers, ClinVar, gnomAD, Ensembl and predictors."""
    keys = [SOURCE_LICENCE_KEYS[s] for s in evidence.variant.services if s in SOURCE_LICENCE_KEYS]
    keys += ["clinvar", "gnomad", "ensembl"]
    keys += [_PREDICTOR_LICENCE_KEYS[i.source] for i in evidence.items if i.source in _PREDICTOR_LICENCE_KEYS]
    return combined_licence(*dict.fromkeys(keys))


def _gather_evidence(support: _Support, variant: NormalisedVariant) -> tuple[VariantEvidence, str]:
    """Look the variant up in ClinVar, gnomAD and VEP, then summarise; a failed lookup becomes a gap."""
    errors: dict[str, str] = {}
    records: list[ClinVarRecord] = []
    clinvar_rel: str | None = None
    try:
        records, clinvar_rel, _skipped = clinvar_lookup(support.http, variant)
    except (VariantRefusal, LLMError, ValueError) as exc:
        errors["clinvar"] = _lookup_error(exc)
    frequency: PopulationFrequency | None = None
    try:
        frequency = population_frequency(support.gnomad_http, variant)
    except (VariantRefusal, LLMError, ValueError) as exc:  # NotQueryable here is "not asked", never "not observed"
        errors["gnomad"] = _lookup_error(exc)
    vep: VepAnnotation | None = None
    try:
        vep, _details = vep_lookup(support.http, variant)
    except (VariantRefusal, LLMError, ValueError) as exc:
        errors["vep"] = _lookup_error(exc)
    release: str | None = None
    if vep is not None:
        try:
            release = ensembl_release(support.http)
        except (LLMError, ValueError) as exc:
            logger.info("Ensembl release not read (%s)", type(exc).__name__)
    evidence = summarise_evidence(
        variant, records, frequency, vep, settings=support.settings, lookup_errors=errors, vep_release=release
    )
    releases = f"ClinVar: {clinvar_rel or 'not read'}; gnomAD: {GNOMAD_RELEASE}; Ensembl: {release or 'not read'}"
    return evidence, releases


def make_summarise_evidence_tool(
    support: _Support, sink: list[VariantEvidence] | None = None, *, monotonic: Callable[[], float] = time.monotonic
) -> Tool:
    """Build `summarise_evidence`: ClinVar, gnomAD and VEP in fixed templates, ACMG codes only suggested.

    Each successful summary is appended to `sink` (when given) so the agentic layer can build dossier findings
    from code-written statements rather than from anything the model wrote. A summary finished after the tool's
    deadline is never appended: the registry has already told the model the call timed out.
    """
    lock = threading.Lock()

    def run(args: BaseModel, ctx: ToolContext) -> dict[str, Any]:
        assert isinstance(args, VariantInput)
        deadline = monotonic() + SUMMARISE_EVIDENCE_TIMEOUT_S - DEADLINE_MARGIN_S
        licence = combined_licence("clinvar", "gnomad", "ensembl")
        provenance = support.provenance(_EVIDENCE_SOURCE, _parameters(args), None)
        variant, refused = support.normalised(args, tier=DATABASE, licence=licence, provenance=provenance)
        if variant is None:
            return refused or {}
        evidence, releases = _gather_evidence(support, variant)
        if sink is not None:
            if monotonic() > deadline:
                logger.warning("summarise_evidence finished after its deadline; summary not recorded")
            else:
                with lock:
                    sink.append(evidence)
        provenance["release"] = releases
        provenance["parameters"]["hgvs_g"] = variant.hgvs_g
        has_prediction = any(i.tier == PREDICTION for i in evidence.items)
        body = {
            "acmg_code_suggestions": evidence.acmg_code_suggestions,
            "conflicts": evidence.conflicts,
            "gaps": evidence.gaps,
            "variant": _variant_view(variant),
            "items": [item.model_dump() for item in evidence.items],
        }
        return support.result(
            "ok",
            "Evidence summary written by code from fixed templates. ACMG codes are suggestions only (marked ?), "
            "never a classification; ClinVar's classification is quoted, not ours.",
            tier=PREDICTION if has_prediction else DATABASE, licence=_evidence_licence(evidence),
            provenance=provenance, statements=[item.statement for item in evidence.items], body=body,
        )

    return Tool(
        name="summarise_evidence",
        description=(
            "Summarise the database evidence for one variant in fixed, code-written statements: the normalised "
            "allele, ClinVar classification quoted with stars and release, gnomAD r4 frequency, the VEP "
            "consequence, and predictor scores marked as computational predictions. Lists ACMG code suggestions "
            "(each ending in '?', with its reason; never a classification), conflicts and gaps. Call this before "
            "submit_report. Refuses a variant the normalisers disagree on."
        ),
        input_model=VariantInput,
        fn=_guarded(
            support, run, tier=DATABASE, licence_of=lambda _args: combined_licence("clinvar", "gnomad", "ensembl"),
            source=_EVIDENCE_SOURCE,
        ),
        timeout_s=SUMMARISE_EVIDENCE_TIMEOUT_S,
    )


# ----------------------------------------------------------------------------- link_variant_to_structure (5.2)


class LinkStructureInput(VariantInput):
    """Arguments for link_variant_to_structure: the variant plus how many structures to list."""

    include_predicted: bool = Field(default=True, description="Also list AlphaFold DB predicted models.")
    max_structures: int = Field(default=5, ge=1, le=10, description="Most structures to list.")


_LINK_SOURCE = (
    "HGNC + UniProt REST + Ensembl MANE (numbering); RCSB PDB Search/Data API + AlphaFold DB API (structures)"
)


def _structure_view(hit: StructureHit) -> dict[str, Any]:
    """What the model sees of one structure (no file is fetched and nothing is measured here)."""
    return {
        "kind": hit.kind,
        "identifier": hit.identifier,
        "method": _clip(hit.method, 100) if hit.method else None,
        "resolution_a": hit.resolution_a,
        "chains": hit.chains[:20],
        "title": _clip(hit.title, 160),
        "version": hit.version,
        "is_prediction": hit.kind == "predicted",
        "evidence_tier": PREDICTION if hit.kind == "predicted" else DATABASE,
    }


def _check_view(check: NumberingCheck) -> dict[str, Any]:
    """The fields of one numbering check the model and the step log see."""
    return {
        "ok": check.ok, "reason": check.reason, "expected": check.expected,
        "found": check.found, "isoform_used": check.isoform_used,
    }


def _site_view(site: ProteinSite) -> dict[str, Any]:
    """What the model sees of the checked UniProt site: both frames named, and how one maps to the other.

    `uniprot_id` and `position` stay at the top level and are always the canonical frame (the handoff frame).
    """
    isoform = None
    if site.isoform_id is not None:
        isoform = {
            "uniprot_id": site.isoform_id,
            "position": site.isoform_position,
            "numbering_check": _check_view(site.isoform_check) if site.isoform_check else None,
            "note": "the MANE Select protein; hgvs_p is numbered on it",
        }
    mane = {
        "protein": site.mane_protein,
        "position": site.mane_position,
        "numbering_check": _check_view(site.mane_check) if site.mane_check else None,
        "note": "hgvs_p is numbered on this protein",
    }
    other = [{"uniprot_id": iso, "position": pos} for iso, pos in sorted(site.isoform_positions.items())]
    return {
        "uniprot_id": site.uniprot_id,
        "position": site.position,
        "wild_type": site.wild_type,
        "frame": "UniProt canonical",
        "hgvs_p": site.hgvs_p,
        "mane_protein": site.mane_protein,
        "sequence_version": site.sequence_version,
        "release": site.release,
        "numbering_check": _check_view(site.check),
        "canonical": {"uniprot_id": site.uniprot_id, "position": site.position},
        "isoform": isoform,
        "mane": mane,
        "mapping": {
            "method": site.mapping, "detail": _clip(site.mapping_detail, 400),
            "note": (
                "identical sequences, same numbering" if site.mapping == "mane_identical_to_canonical"
                else "exact local sequence match; not a claim that the frames share an exon"
            ),
        },
        "other_isoform_positions": other[:_MAX_LISTED],
    }


def _guard_output(site: ProteinSite) -> dict[str, Any]:
    """What the guard step records for a passed check: the canonical check, plus the isoform frame if used."""
    output = _check_view(site.check)
    if site.mapping != "mane_identical_to_canonical":
        output.update(
            canonical_position=site.position, mane_position=site.mane_position, mapping=site.mapping,
            isoform_id=site.isoform_id, isoform_position=site.isoform_position,
            isoform_check=_check_view(site.isoform_check) if site.isoform_check else None,
            mane_check=_check_view(site.mane_check) if site.mane_check else None,
            isoform_positions=dict(sorted(site.isoform_positions.items())[:_MAX_LISTED]),
        )
    return output


def _log_guard(logger_factory: LoggerFactory | None, ctx: ToolContext, inputs: dict[str, Any], output: Any) -> None:
    """Record the numbering guard as a `guard` step on the run's own logger (contract 15.10)."""
    if logger_factory is None:
        return
    logger_factory(ctx.run_id).log(kind="guard", name="check_residue_numbering", inputs=inputs, output=output)


def _structure_statements(site: ProteinSite, hits: list[StructureHit] | None, error: str | None) -> list[str]:
    """Template statements for a checked site and the structures found for it."""
    wt = site.wild_type
    canonical = (
        f"{wt}{site.position} in canonical UniProt {site.uniprot_id} (sequence version {site.sequence_version}, "
        f"release {site.release})"
    )
    mapping_line = (
        f"Mapping: {_clip(site.mapping_detail, 300)}. The frames correspond by an exact local sequence match; "
        "this does not say they share an exon. Structures and AlphaFold DB use canonical numbering, so canonical "
        f"position {site.position} is handed over."
    )
    if site.mapping == "mane_identical_to_canonical":
        statements = [
            f"UniProt {site.uniprot_id} (sequence version {site.sequence_version}, release {site.release}) has "
            f"{wt} at position {site.position}, matching {site.hgvs_p}; the MANE Select protein "
            f"{site.mane_protein} is identical to UniProt canonical, so the position is in UniProt numbering. "
            "Numbering check: ok."
        ]
    elif site.isoform_id is not None:
        statements = [
            f"{wt}{site.isoform_position} in isoform {site.isoform_id} (the MANE Select protein "
            f"{site.mane_protein}, on which {site.hgvs_p} is numbered) corresponds to {canonical}. Numbering "
            "check: ok in both frames.",
            mapping_line,
        ]
    else:
        statements = [
            f"{wt}{site.mane_position} in the MANE Select protein {site.mane_protein} (on which {site.hgvs_p} is "
            f"numbered; identical to no UniProt isoform) corresponds to {canonical}. Numbering check: ok in both "
            "frames.",
            mapping_line,
        ]
    if site.isoform_positions:
        listed = sorted(site.isoform_positions.items())[:10]
        more = len(site.isoform_positions) - len(listed)
        statements.append(
            "The same window occurs exactly once, with the same residue, in UniProt "
            + ", ".join(f"isoform {iso} at {wt}{pos}" for iso, pos in listed)
            + (f" and {more} more" if more > 0 else "")
            + " (exact local sequence match, not a shared-exon claim)."
        )
    if hits is None:
        statements.append(f"The structure search failed ({error}); nothing is concluded about available structures.")
        return statements
    experimental = sum(1 for h in hits if h.kind == "experimental")
    predicted = len(hits) - experimental
    statements.append(
        f"{experimental} experimental PDB entr{'y' if experimental == 1 else 'ies'} and {predicted} AlphaFold DB "
        f"model{'' if predicted == 1 else 's'} listed for agent 6 to measure. Nothing was measured here."
    )
    if not hits:
        statements.append("No structure was found; that is not the same as none existing.")
    if predicted:
        statements.append(
            "AlphaFold DB models are computational predictions; a predicted wild-type versus mutant difference "
            "is never evidence."
        )
    return statements


def make_link_variant_to_structure_tool(support: _Support, *, logger_factory: LoggerFactory | None = None) -> Tool:
    """Build `link_variant_to_structure`: hand the UniProt position and wild-type residue to agent 6's numbering
    guard and structure search. It measures nothing."""

    def run(args: BaseModel, ctx: ToolContext) -> dict[str, Any]:
        assert isinstance(args, LinkStructureInput)
        licence = combined_licence("uniprot", "ensembl", "pdb", "alphafold_db")
        parameters = {**_parameters(args), "include_predicted": args.include_predicted,
                      "max_structures": args.max_structures}
        provenance = support.provenance(_LINK_SOURCE, parameters, None)
        variant, refused = support.normalised(args, tier=DATABASE, licence=licence, provenance=provenance)
        if variant is None:
            return refused or {}
        if support.structure_http is None:
            return support.result(
                "error", "No UniProt or structure access is configured for this run; nothing was linked.",
                tier=DATABASE, licence=licence, provenance=provenance,
            )
        guard_inputs = {"hgvs_g": variant.hgvs_g, "hgvs_p": variant.hgvs_p, "gene_hgnc_id": variant.gene_hgnc_id}
        try:
            site = protein_site(support.http, support.structure_http, variant)
        except NotQueryable as exc:
            _log_guard(logger_factory, ctx, guard_inputs, {"ok": False, "reason": "not_queryable"})
            return support.result(
                "not_found", exc.message, tier=DATABASE, licence=licence, provenance=provenance,
                body={"may_continue": False, "measured": False},
            )
        except VariantRefusal as exc:
            _log_guard(logger_factory, ctx, guard_inputs, {"ok": False, "reason": exc.status})
            return support.refusal(exc, tier=DATABASE, licence=licence, provenance=provenance)
        except (LLMError, ValueError) as exc:
            return support.error(exc, tier=DATABASE, licence=licence, provenance=provenance)
        _log_guard(logger_factory, ctx, guard_inputs, _guard_output(site))
        provenance["release"] = f"UniProt {site.release}"
        provenance["parameters"].update(
            uniprot_id=site.uniprot_id, sequence_version=site.sequence_version, isoform_id=site.isoform_id,
        )
        hits: list[StructureHit] | None
        error: str | None = None
        try:
            hits = find_structures(
                support.structure_http, site.uniprot_id,
                include_predicted=args.include_predicted, max_results=args.max_structures,
            )
        except (LLMError, ValueError) as exc:
            hits, error = None, _lookup_error(exc)
        predicted = hits is None or any(h.kind == "predicted" for h in hits)
        keys = ["uniprot", "ensembl", "pdb"] + (["alphafold_db"] if predicted else [])
        body = {
            "may_continue": True,
            "measured": False,
            "site": _site_view(site),
            "handoff": {
                "check_residue_numbering": {
                    "uniprot_id": site.uniprot_id, "wild_type": site.wild_type, "position": site.position,
                },
                "find_structures": {
                    "uniprot_id": site.uniprot_id, "include_predicted": args.include_predicted,
                    "max_results": args.max_structures,
                },
            },
            "structures_error": error,
            "structures": [_structure_view(h) for h in hits or []],
        }
        statements = _structure_statements(site, hits, error)
        if isinstance(variant, LegacyNormalisedVariant):
            # Contract 17.7: the frame the legacy name was read in travels next to the handoff, never inside it,
            # so the handoff holds only canonical numbering.
            body["numbering_frame"] = _frame_view(variant.numbering_frame)
            statements.append(f"Numbering: {variant.numbering_frame.statement}.")
        return support.result(
            "ok", "Numbering checked; structures listed for agent 6. This tool measures nothing.",
            tier=DATABASE, licence=combined_licence(*keys), provenance=provenance,
            statements=statements, body=body,
        )

    return Tool(
        name="link_variant_to_structure",
        description=(
            "Hand a variant's protein position to agent 6: carries the MANE Select protein change over to UniProt "
            "canonical numbering (directly when the MANE protein is identical to canonical; otherwise through the "
            "one UniProt isoform identical to the MANE protein, or from the MANE protein itself when none is, by an "
            "exact, unique flanking-window match; other isoforms' positions are listed by the same rule), runs "
            "the residue numbering check in each frame, and lists experimental PDB entries then AlphaFold DB "
            "models for the canonical position. It measures nothing. On a numbering mismatch or an ambiguous "
            "mapping it stops with candidate frames. Refuses a variant the normalisers disagree on."
        ),
        input_model=LinkStructureInput,
        fn=_guarded(
            support, run, tier=DATABASE,
            licence_of=lambda _args: combined_licence("uniprot", "ensembl", "pdb", "alphafold_db"),
            source=_LINK_SOURCE,
        ),
        timeout_s=240.0,
    )


# ----------------------------------------------------------------------------- factories


def _make_support(
    http: GenomicsHTTPClient, gnomad_http: GnomadHTTPClient, settings: Settings,
    structure_http: StructureHttp | None, now: Now,
) -> _Support:
    """Check the gnomAD client's spacing and build the shared support object."""
    if not isinstance(gnomad_http, GnomadHTTPClient):
        raise TypeError("gnomad_http must be a GnomadHTTPClient (see gnomad.gnomad_http_client)")
    if gnomad_http.min_interval_s < settings.gnomad_min_interval_s:
        raise ValueError(
            f"gnomAD client spacing {gnomad_http.min_interval_s}s is below Settings.gnomad_min_interval_s "
            f"({settings.gnomad_min_interval_s}s)"
        )
    return _Support(http, gnomad_http, settings, structure_http, now)


def _round_one_tools(support: _Support) -> list[Tool]:
    """15.1's five tools on one shared support object."""
    return [
        make_normalise_variant_tool(support),
        make_get_clinvar_record_tool(support),
        make_get_population_frequency_tool(support),
        make_get_vep_annotation_tool(support),
        make_get_dbsnp_history_tool(support),
    ]


def make_variant_tools(
    http: GenomicsHTTPClient,
    gnomad_http: GnomadHTTPClient,
    *,
    settings: Settings,
    structure_http: StructureHttp | None = None,
    now: Now = _utcnow,
) -> list[Tool]:
    """The five variant tools of piece 5.1, sharing one normalisation memo."""
    return _round_one_tools(_make_support(http, gnomad_http, settings, structure_http, now))


def make_variant_interpreter_tools(
    http: GenomicsHTTPClient,
    gnomad_http: GnomadHTTPClient,
    *,
    settings: Settings,
    structure_http: StructureHttp | None = None,
    evidence_sink: list[VariantEvidence] | None = None,
    logger_factory: LoggerFactory | None = None,
    now: Now = _utcnow,
) -> list[Tool]:
    """Agent 7's seven variant tools (15.1's five plus summarise_evidence and link_variant_to_structure),
    sharing one normalisation memo. `logger_factory(run_id)` must return the run's own StepLogger (15.10)."""
    support = _make_support(http, gnomad_http, settings, structure_http, now)
    return [
        *_round_one_tools(support),
        make_summarise_evidence_tool(support, evidence_sink),
        make_link_variant_to_structure_tool(support, logger_factory=logger_factory),
    ]

