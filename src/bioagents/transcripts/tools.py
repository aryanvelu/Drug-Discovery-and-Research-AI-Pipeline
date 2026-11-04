"""Model-callable transcript tools (contract 15.3): `list_transcripts`, `get_transcript_regions`,
`transcript_sequence_stats`, `find_orfs`.

The model passes an HGNC id (`HGNC:4177`) or an Ensembl transcript id (`ENST00000368373` or `.8`) and
enumerated options, never a URL, a path or code. An HGNC id is resolved through `genomics.ids` (HGNC first)
and defaults to the gene's MANE Select transcript; other transcripts are listed by `list_transcripts`.

Output rules (see `.claude/skills/write-a-tool`):

* `status` and the reason serialise first, so a cut can never hide a refusal.
* Sequences are never dumped whole: lengths plus short previews of each end.
* Lists are fitted to the registry budget after provenance and notes are in place, with a `_truncated` flag.
* Tiers: sequence facts `database`; percentiles, z-scores, CAI, ENC, Kozak scores and ORFs are
  `computational_prediction` with `derived_from = "database"`. ORFs are "candidate" ORFs.
* "Not found in this source" is never worded as absence, and our own statements pass a banned-word check.
"""
from __future__ import annotations

import logging
import re
import threading
from collections import Counter
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator
from pydantic_core import to_json

from bioagents.config import Settings
from bioagents.genomics.cache import GenomicsHTTPClient
from bioagents.genomics.ids import GeneIdentity, resolve_gene_identity
from bioagents.llm.errors import LLMError
from bioagents.steplog.logger import StepLogger
from bioagents.steplog.record import utcnow
from bioagents.tools import Tool, ToolContext
from bioagents.tools.registry import MAX_CONTENT_CHARS
from bioagents.transcripts.background import build_background
from bioagents.transcripts.mane import (
    GTF_FILE,
    MANE_VERSION,
    RNA_FASTA_FILE,
    SUMMARY_FILE,
    ManeRecord,
    fetch_summary,
    fetch_versions,
    mane_select_for_gene,
    records_by_transcript,
)
from bioagents.transcripts.models import (
    COMBINED_LICENCE,
    COMMERCIAL_USE_OK,
    DATABASE_TIER,
    DERIVED_FROM,
    ENST_PATTERN,
    HGNC_ID_PATTERN,
    PREDICTION_TIER,
    Background,
    TranscriptError,
    TranscriptNotFoundError,
    TranscriptRegions,
    TranslationMismatchError,
    split_transcript_id,
)
from bioagents.transcripts.regions import gene_model_version, list_transcripts, transcript_regions
from bioagents.transcripts.seqstats import MAD_CONSISTENCY, find_orfs, flag_features, sequence_stats

logger = logging.getLogger(__name__)

TOOL_VERSION = "bioagents.transcripts/0.1"
MAX_OUTPUT_CHARS = MAX_CONTENT_CHARS - 1_000
NT_PREVIEW = 30
AA_PREVIEW = 20
DEFAULT_MIN_AA = 10
MAX_ORFS_SHOWN = 200
ENSEMBL_SOURCE = "Ensembl REST (rest.ensembl.org)"
MANE_SOURCE = f"NCBI MANE v{MANE_VERSION} (ftp.ncbi.nlm.nih.gov)"

# Contract 12.7 regex plus the wave-5 additions (15.0); applied to every statement we generate.
BANNED_WORDS = re.compile(
    r"\b(prov(e|es|ed|en|ing)|proof|validat\w*|confirm\w*|establish\w*|pathogenic|benign|causal|causes|"
    r"regulates|damaging)\b",
    re.IGNORECASE,
)

NOT_FOUND_NOTE = (
    "Not found in this source. That means this source does not list it, not that the gene or transcript "
    "does not exist."
)
SEQUENCE_NOTE = (
    "Sequences are not returned whole: lengths, positions and short previews of each end only. Sequence "
    "facts come from Ensembl and MANE (tier database)."
)
STATS_NOTE = (
    "Our own computation (tier computational_prediction, derived from database sequences), compared with the "
    "human MANE Select background. A percentile outside the flag range means unusual relative to other human "
    "coding transcripts; it says nothing about function on its own."
)
ORF_NOTE = (
    "Candidate ORFs predicted from sequence alone (tier computational_prediction). A candidate ORF is not "
    "evidence that it is translated. Coordinates are 1-based and inclusive on the transcript cDNA; `end` is "
    "the last base of the stop codon."
)
CODON_NOTE = (
    "CAI is relative to the human MANE coding background (codon weights from all MANE Select CDS), not to "
    "a highly-expressed reference set; CAI computed this way tracks GC3, so read the two together. ENC is "
    "Wright's effective number of codons (20 = one codon per amino acid, 61 = all codons used equally)."
)
METHODS = {
    "percentile": "empirical mid-rank percentile in the MANE Select background",
    "robust_z": f"(value - median) / ({MAD_CONSISTENCY} x MAD); omitted where the MAD is 0",
    "kozak_score": "log2-odds PWM over positions -6..+5 from background annotated starts vs background base frequency",
    "uorf_count": "ATG-initiated ORFs starting in the 5' UTR, excluding in-frame extensions of the CDS",
    "uatg_count": "ATG trinucleotides inside the 5' UTR, any frame",
    "gc3": "G or C at third codon positions, terminal stop excluded",
}

Clock = Callable[[], datetime]
LoggerFactory = Callable[[str], StepLogger]


# ---------------------------------------------------------------- inputs (rule 4)


class ListTranscriptsInput(BaseModel):
    """Arguments the model may pass to list_transcripts."""

    model_config = ConfigDict(extra="forbid", strict=True)

    hgnc_id: str = Field(pattern=HGNC_ID_PATTERN, description="HGNC gene id, e.g. HGNC:4177 (from resolve_gene).")


class TranscriptTarget(BaseModel):
    """A gene (its MANE Select transcript is used) or one Ensembl transcript: exactly one of the two."""

    model_config = ConfigDict(extra="forbid", strict=True)

    hgnc_id: str | None = Field(
        default=None, pattern=HGNC_ID_PATTERN, description="HGNC gene id; its MANE Select transcript is used."
    )
    transcript_id: str | None = Field(
        default=None,
        pattern=ENST_PATTERN,
        description="Ensembl transcript id, e.g. ENST00000368373 or ENST00000368373.8.",
    )

    @model_validator(mode="after")
    def _exactly_one(self) -> TranscriptTarget:
        if (self.hgnc_id is None) == (self.transcript_id is None):
            raise ValueError("give exactly one of hgnc_id or transcript_id")
        return self


class FindOrfsInput(TranscriptTarget):
    """Arguments the model may pass to find_orfs."""

    min_aa: int = Field(default=DEFAULT_MIN_AA, ge=1, le=5_000, description="Minimum ORF length in codons.")
    start_codons: list[Literal["ATG", "CTG", "GTG", "TTG", "ACG"]] = Field(
        default_factory=lambda: ["ATG"], min_length=1, max_length=5, description="Start codons to scan for."
    )
    region: Literal["all", "utr5", "cds", "utr3", "overlapping"] = Field(
        default="all", description="Only return ORFs in this region."
    )
    max_orfs: int = Field(default=50, ge=1, le=MAX_ORFS_SHOWN, description="At most this many ORFs are listed.")


# ---------------------------------------------------------------- shared helpers


def check_wording(*texts: str) -> None:
    """Raise if any statement we generated contains a banned word (contract 12.7 and 15.0)."""
    for text in texts:
        match = BANNED_WORDS.search(text or "")
        if match:
            raise ValueError(f"generated statement contains the banned word {match.group(0)!r}")


def _json_chars(value: Any) -> int:
    """Length of the JSON the registry will make of `value`."""
    return len(to_json(value, fallback=str, inf_nan_mode="null").decode("utf-8"))


def _fit(output: dict[str, Any], key: str, items: list[Any]) -> dict[str, Any]:
    """Put as many `items` under `key` as the budget allows, flagging `<key>_truncated` when some are cut."""
    kept: list[Any] = []
    for item in items:
        if _json_chars({**output, key: [*kept, item]}) > MAX_OUTPUT_CHARS:
            output[f"{key}_truncated"] = True
            output[f"{key}_omitted"] = len(items) - len(kept)
            break
        kept.append(item)
    output[key] = kept
    return output


def _preview(seq: str | None, n: int) -> dict[str, Any]:
    """Length and the first and last `n` letters of a sequence, never the whole thing."""
    text = seq or ""
    if len(text) <= 2 * n:
        return {"length": len(text), "start": text[:n], "end": text[n:] if len(text) > n else ""}
    return {"length": len(text), "start": text[:n], "end": text[-n:]}


def _status_output(status: str, message: str, **extra: Any) -> dict[str, Any]:
    """An output dict whose first keys are the status and its reason."""
    check_wording(message)
    return {"status": status, "message": message, **extra}


MAX_ERROR_DETAIL = 300


def _error_output(exc: Exception, **extra: Any) -> dict[str, Any]:
    """A failed lookup (HTTP failure or malformed upstream answer) as status "error", never as "not_found"."""
    logger.warning("transcript lookup failed (%s)", type(exc).__name__)
    detail = " ".join(str(exc).split())[:MAX_ERROR_DETAIL]
    if BANNED_WORDS.search(detail):  # the error path itself must never raise on wording
        detail = "details withheld"
    return _status_output(
        "error",
        f"The lookup failed ({type(exc).__name__}: {detail}). Nothing can be concluded from this about the "
        "gene or transcript.",
        **extra,
    )


class _Context:
    """What every transcript tool shares: clients, the background, settings, logging and the clock."""

    def __init__(
        self,
        http: GenomicsHTTPClient,
        identity_http: GenomicsHTTPClient,
        background_dir: Path,
        *,
        settings: Settings | None,
        logger_factory: LoggerFactory | None,
        now: Clock,
    ) -> None:
        self.http = http
        self.identity_http = identity_http
        self.background_dir = Path(background_dir)
        self.settings = settings
        self.logger_factory = logger_factory
        self.now = now
        self._background: Background | None = None
        self._background_lock = threading.Lock()  # tools run in worker threads; build the background once
        self._loggers: dict[str, StepLogger] = {}
        self._loggers_lock = threading.Lock()  # concurrent first calls of one run must not ask the factory twice

    def settings_for(self, ctx: ToolContext) -> Settings:
        """Run settings first, then the factory's, then the defaults."""
        return ctx.settings or self.settings or Settings()

    def step_logger(self, ctx: ToolContext) -> StepLogger | None:
        """The run's StepLogger from `logger_factory`, asked once per run id and remembered (rule 6).

        The factory must return the run's EXISTING logger (the one the agent loop writes to): a second
        StepLogger for the same run restarts step_index at 0 and collides on (run_id, step_index) in
        PostgresSink, so those steps are lost.
        """
        if self.logger_factory is None:
            return None
        with self._loggers_lock:
            existing = self._loggers.get(ctx.run_id)
            if existing is None:
                try:
                    existing = self.logger_factory(ctx.run_id)
                except Exception as exc:  # logging must never break a tool
                    logger.warning("could not build a step logger (%s)", type(exc).__name__)
                    return None
                self._loggers[ctx.run_id] = existing
            return existing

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

    def background(self, ctx: ToolContext) -> Background:
        """The MANE Select background, built or loaded once and then reused."""
        with self._background_lock:
            if self._background is None:
                with self.timed(ctx, "tool", "build_background", {"mane_version": MANE_VERSION}):
                    self._background = build_background(self.http, self.background_dir)
            return self._background

    def provenance(self, source: str, parameters: dict[str, Any], gene_model_version: str | None) -> dict[str, Any]:
        """Source, tool version, parameters, timestamp and data release of one result."""
        return {
            "source": source,
            "tool_version": TOOL_VERSION,
            "parameters": parameters,
            "timestamp": self.now().isoformat(),
            "data_release": gene_model_version,
        }

    def resolve_gene(self, hgnc_id: str) -> GeneIdentity | None:
        """The gene behind an HGNC id, through genomics.ids (HGNC first); None if HGNC does not list it."""
        identity = resolve_gene_identity(self.identity_http, hgnc_id)
        if identity is not None and identity.hgnc_id != hgnc_id:
            raise TranscriptError(f"HGNC resolved {hgnc_id} to {identity.hgnc_id}; refusing to use a different gene")
        return identity

    def mane_rows(self) -> list[ManeRecord]:
        """The MANE v1.5 summary rows (cached by the HTTP client)."""
        return fetch_summary(self.http)


def _mane_view(rows: list[ManeRecord], transcript_id: str) -> dict[str, Any]:
    """MANE status of one versioned transcript id (tier database); a version MANE does not name is not MANE."""
    stable, version = split_transcript_id(transcript_id)
    row = records_by_transcript(rows).get(stable)
    if row is None:
        return {"mane_status": None, "refseq_match": None}
    if row.transcript_version != version:
        return {
            "mane_status": None,
            "refseq_match": None,
            "mane_note": f"MANE v{MANE_VERSION} names {row.ensembl_nuc}, a different version of this transcript",
        }
    return {"mane_status": row.status, "refseq_match": row.refseq_nuc}


def _target_transcript(context: _Context, args: TranscriptTarget) -> tuple[str | None, dict[str, Any] | None]:
    """The transcript id to analyse, or (None, a not_found/refused output) when there is none."""
    if args.transcript_id is not None:
        return args.transcript_id, None
    assert args.hgnc_id is not None
    try:
        identity = context.resolve_gene(args.hgnc_id)
    except TranscriptError as exc:  # HGNC answered for a different gene
        return None, _status_output("refused", str(exc))
    except (LLMError, ValueError) as exc:  # HGNC unreachable or answered with something unreadable
        return None, _error_output(exc)
    if identity is None:
        return None, _status_output("not_found", f"HGNC does not list {args.hgnc_id}. {NOT_FOUND_NOTE}")
    try:
        rows = context.mane_rows()
    except (LLMError, ValueError) as exc:  # MANE summary unreachable or not the verified layout
        return None, _error_output(exc)
    try:
        row = mane_select_for_gene(rows, identity.hgnc_id)
    except ValueError as exc:  # more than one MANE Select row for the gene
        return None, _status_output("refused", str(exc))
    if row is None:
        return None, _status_output(
            "not_found",
            f"MANE v{MANE_VERSION} has no MANE Select transcript for {identity.symbol} ({identity.hgnc_id}). "
            f"{NOT_FOUND_NOTE} Call list_transcripts and pass a transcript_id instead.",
        )
    if identity.ensembl_id and row.ensembl_gene.split(".", 1)[0] != identity.ensembl_id.split(".", 1)[0]:
        return None, _status_output(
            "refused",
            f"HGNC gives Ensembl gene {identity.ensembl_id} but MANE names {row.ensembl_gene} for {identity.hgnc_id}; "
            "the two sources disagree, so no default transcript is chosen.",
        )
    return row.ensembl_nuc, None


def _regions_or_refusal(
    context: _Context, ctx: ToolContext, transcript_id: str
) -> tuple[TranscriptRegions | None, dict[str, Any] | None]:
    """Regions of a transcript, or a not_found/refused output carrying the reason first."""
    try:
        fetch_versions(context.http)  # raises ValueError when the MANE README is not the pinned release
    except ValueError as exc:
        return None, _status_output("refused", str(exc), transcript_id=transcript_id)
    except LLMError as exc:
        return None, _error_output(exc, transcript_id=transcript_id)
    try:
        with context.timed(ctx, "tool", "transcript_regions", {"transcript_id": transcript_id}):
            regions = transcript_regions(context.http, transcript_id)
    except TranscriptNotFoundError as exc:
        return None, _status_output("not_found", f"{exc} {NOT_FOUND_NOTE}", transcript_id=transcript_id)
    except TranslationMismatchError as exc:
        step_logger = context.step_logger(ctx)
        if step_logger is not None:
            step_logger.log("guard", "translation_guard", {"transcript_id": transcript_id}, error=str(exc))
        return None, _status_output("refused", str(exc), transcript_id=transcript_id, refusal="translation_mismatch")
    except TranscriptError as exc:
        return None, _status_output("refused", str(exc), transcript_id=transcript_id)
    except (LLMError, ValueError) as exc:  # Ensembl unreachable or answered with something unreadable
        return None, _error_output(exc, transcript_id=transcript_id)
    return regions, None


def _common_tail(output: dict[str, Any], tier: str, provenance: dict[str, Any]) -> dict[str, Any]:
    """Tier, licence and provenance, appended after the status and the body's summary fields."""
    output["evidence_tier"] = tier
    if tier == PREDICTION_TIER:
        output["derived_from"] = DERIVED_FROM
    output["licence"] = COMBINED_LICENCE
    output["commercial_use_ok"] = COMMERCIAL_USE_OK
    output["provenance"] = provenance
    return output


# ---------------------------------------------------------------- list_transcripts


def make_list_transcripts_tool(context: _Context) -> Tool:
    """Build `list_transcripts`: every Ensembl transcript of a gene, MANE Select first (tier database)."""

    def run(args: BaseModel, ctx: ToolContext) -> dict[str, Any]:
        assert isinstance(args, ListTranscriptsInput)
        try:
            identity = context.resolve_gene(args.hgnc_id)
        except TranscriptError as exc:  # HGNC answered for a different gene
            identity, refusal = None, _status_output("refused", str(exc))
        except (LLMError, ValueError) as exc:  # HGNC unreachable or answered with something unreadable
            identity, refusal = None, _error_output(exc)
        else:
            refusal = _status_output("not_found", f"HGNC does not list {args.hgnc_id}. {NOT_FOUND_NOTE}")
        if identity is None:
            version = _best_effort_version(context)
            refusal["gene_model_version"] = version
            provenance = context.provenance("HGNC", {"hgnc_id": args.hgnc_id}, version)
            return _common_tail(refusal, DATABASE_TIER, provenance)
        try:
            # The live release first, so the cached gene lookup and the reported version share one release.
            version = _gene_model_version(context)
            with context.timed(ctx, "tool", "ensembl_lookup_gene", {"ensembl_id": identity.ensembl_id}):
                transcripts = list_transcripts(context.http, identity)
        except (TranscriptError, ValueError, LLMError) as exc:  # no Ensembl gene id, MANE README not v1.5, HTTP
            version = _best_effort_version(context)
            if isinstance(exc, LLMError):
                output = _error_output(exc, gene_model_version=version)
            else:
                output = _status_output("refused", str(exc), gene_model_version=version)
            provenance = context.provenance(
                f"{ENSEMBL_SOURCE}; {MANE_SOURCE}",
                {"hgnc_id": args.hgnc_id, "ensembl_gene_id": identity.ensembl_id},
                version,
            )
            return _common_tail(output, DATABASE_TIER, provenance)
        provenance = context.provenance(
            f"{ENSEMBL_SOURCE}; {MANE_SOURCE}",
            {"hgnc_id": args.hgnc_id, "ensembl_gene_id": identity.ensembl_id},
            version,
        )
        if not transcripts:
            message = f"Ensembl does not list transcripts for {identity.ensembl_id}. {NOT_FOUND_NOTE}"
            return _common_tail(_status_output("not_found", message), DATABASE_TIER, provenance)
        mane = next((t for t in transcripts if t.is_mane_select), None)
        biotypes = Counter(t.biotype for t in transcripts)
        output = _status_output(
            "ok",
            f"{len(transcripts)} Ensembl transcripts for {identity.symbol}; "
            + (f"MANE Select is {mane.transcript_id}.{mane.version}." if mane else
               f"none matches a MANE v{MANE_VERSION} Select transcript version."),
            hgnc_id=identity.hgnc_id,
            symbol=identity.symbol,
            ensembl_gene_id=identity.ensembl_id,
            n_transcripts=len(transcripts),
            mane_select=f"{mane.transcript_id}.{mane.version}" if mane else None,
            biotypes=dict(biotypes.most_common()),
            gene_model_version=version,
            note="The default transcript for the other transcript tools is MANE Select. " + SEQUENCE_NOTE,
        )
        _common_tail(output, DATABASE_TIER, provenance)
        return _fit(output, "transcripts", [t.model_dump() for t in transcripts])

    return Tool(
        name="list_transcripts",
        description=(
            "List every Ensembl transcript of a gene (by HGNC id) with version, biotype, MANE Select status "
            "(from MANE v1.5), Ensembl canonical flag, RefSeq match, cDNA and CDS length and protein id. MANE "
            "Select is listed first and is the default for the other transcript tools."
        ),
        input_model=ListTranscriptsInput,
        fn=run,
        timeout_s=300.0,
    )


def _gene_model_version(context: _Context) -> str:
    """The gene-model version string (Ensembl release and MANE version)."""
    return gene_model_version(context.http)


def _best_effort_version(context: _Context) -> str:
    """The gene-model version for a refusal; an explicit "unknown" when the lookup itself fails."""
    try:
        return _gene_model_version(context)
    except (ValueError, LLMError) as exc:  # wrong MANE README, no Ensembl release, or an HTTP failure
        logger.warning("gene model version lookup failed (%s)", type(exc).__name__)
        return UNKNOWN_VERSION


UNKNOWN_VERSION = "unknown (lookup failed)"


# ---------------------------------------------------------------- get_transcript_regions


def _target_parameters(args: TranscriptTarget) -> dict[str, Any]:
    """The target fields the model passed, for provenance."""
    return {"hgnc_id": args.hgnc_id, "transcript_id": args.transcript_id}


def _refusal_with_tail(
    context: _Context, output: dict[str, Any], args: TranscriptTarget, tier: str
) -> dict[str, Any]:
    """A not_found/refused/error output with the gene model version, tier, licence and provenance attached."""
    version = _best_effort_version(context)
    output["gene_model_version"] = version
    provenance = context.provenance(f"{ENSEMBL_SOURCE}; {MANE_SOURCE}", _target_parameters(args), version)
    return _common_tail(output, tier, provenance)


def make_get_transcript_regions_tool(context: _Context) -> Tool:
    """Build `get_transcript_regions`: 5' UTR, CDS and 3' UTR lengths and previews, after the translation guard."""

    def run(args: BaseModel, ctx: ToolContext) -> dict[str, Any]:
        assert isinstance(args, TranscriptTarget)
        transcript_id, refusal = _target_transcript(context, args)
        if refusal is not None or transcript_id is None:
            return _refusal_with_tail(context, refusal or {}, args, DATABASE_TIER)
        regions, refusal = _regions_or_refusal(context, ctx, transcript_id)
        if regions is None:
            return _refusal_with_tail(context, refusal or {}, args, DATABASE_TIER)
        check_wording(*regions.checks)
        try:
            mane_view = _mane_view(context.mane_rows(), regions.transcript_id)
        except (LLMError, ValueError) as exc:  # MANE summary unreachable or not the verified layout
            return _refusal_with_tail(
                context, _error_output(exc, transcript_id=regions.transcript_id), args, DATABASE_TIER
            )
        cds_start = len(regions.utr5) + 1
        output = _status_output(
            "ok",
            f"Regions of {regions.transcript_id}; the translation check passed.",
            transcript_id=regions.transcript_id,
            **mane_view,
            lengths={
                "cdna_nt": len(regions.utr5) + len(regions.cds) + len(regions.utr3),
                "utr5_nt": len(regions.utr5),
                "cds_nt": len(regions.cds),
                "utr3_nt": len(regions.utr3),
                "protein_aa": len(regions.protein or ""),
            },
            cds_position={
                "start": cds_start,
                "end": cds_start + len(regions.cds) - 1,
                "coordinates": "1-based, inclusive, on the cDNA",
            },
            checks=regions.checks,
            gene_model_version=regions.gene_model_version,
            previews={
                "utr5": _preview(regions.utr5, NT_PREVIEW),
                "cds": _preview(regions.cds, NT_PREVIEW),
                "utr3": _preview(regions.utr3, NT_PREVIEW),
                "protein": _preview(regions.protein, AA_PREVIEW),
            },
            note=SEQUENCE_NOTE,
        )
        provenance = context.provenance(
            f"{ENSEMBL_SOURCE}; {MANE_SOURCE}", _target_parameters(args), regions.gene_model_version
        )
        return _common_tail(output, DATABASE_TIER, provenance)

    return Tool(
        name="get_transcript_regions",
        description=(
            "Split one transcript (an HGNC id gives its MANE Select transcript, or pass an Ensembl transcript "
            "id) into 5' UTR, CDS and 3' UTR: lengths, CDS position and short previews, never whole sequences. "
            "The CDS is translated in code and must equal Ensembl's protein, otherwise the request is refused."
        ),
        input_model=TranscriptTarget,
        fn=run,
        timeout_s=300.0,
    )


# ---------------------------------------------------------------- transcript_sequence_stats


def _background_provenance(background: Background) -> dict[str, Any]:
    """Which MANE files the background came from, by name and SHA-256."""
    return {
        "mane_version": background.mane_version,
        "files": {name: background.source_files.get(name) for name in (SUMMARY_FILE, RNA_FASTA_FILE, GTF_FILE)},
        "n_transcripts": background.n_transcripts,
        "excluded": background.exclusions,
    }


def make_transcript_sequence_stats_tool(context: _Context) -> Tool:
    """Build `transcript_sequence_stats`: UTR/CDS composition, CAI, ENC, Kozak and uORFs vs the MANE background."""

    def run(args: BaseModel, ctx: ToolContext) -> dict[str, Any]:
        assert isinstance(args, TranscriptTarget)
        transcript_id, refusal = _target_transcript(context, args)
        if refusal is not None or transcript_id is None:
            return _refusal_with_tail(context, refusal or {}, args, PREDICTION_TIER)
        regions, refusal = _regions_or_refusal(context, ctx, transcript_id)
        if regions is None:
            return _refusal_with_tail(context, refusal or {}, args, PREDICTION_TIER)
        try:
            background = context.background(ctx)
        except (LLMError, ValueError) as exc:  # MANE files unreachable or the background could not be built
            return _refusal_with_tail(
                context, _error_output(exc, transcript_id=regions.transcript_id), args, PREDICTION_TIER
            )
        settings = context.settings_for(ctx)
        with context.timed(ctx, "tool", "sequence_stats", {"transcript_id": regions.transcript_id}):
            stats = sequence_stats(regions, background)
        flags = flag_features(stats, settings.background_flag_percentiles)
        check_wording(*flags)
        low, high = settings.background_flag_percentiles
        output = _status_output(
            "ok",
            f"Sequence statistics of {stats.transcript_id} against the MANE Select background; "
            f"{len(flags)} feature(s) outside the {low:g}th-{high:g}th percentile range.",
            transcript_id=stats.transcript_id,
            flags=flags,
            flag_percentiles=[low, high],
            sequence_facts={  # tier database: read straight off the Ensembl sequences
                "utr5_len": stats.utr5_len,
                "utr3_len": stats.utr3_len,
                "cds_len": len(regions.cds),
                "utr5_gc": stats.utr5_gc,
                "utr3_gc": stats.utr3_gc,
                "cds_gc": stats.cds_gc,
                "tier": DATABASE_TIER,
            },
            codon_usage={"cai": stats.cai, "gc3": stats.gc3, "enc": stats.enc, "note": CODON_NOTE},
            translation_start={
                "kozak_score": stats.kozak_score,
                "uorf_count": stats.uorf_count,
                "uatg_count": stats.uatg_count,
            },
            percentiles=stats.percentiles,
            robust_z=stats.robust_z,
            background=stats.background,
            methods=METHODS,
            gene_model_version=regions.gene_model_version,
            note=STATS_NOTE,
        )
        provenance = context.provenance(
            f"{ENSEMBL_SOURCE}; {MANE_SOURCE}", _target_parameters(args), regions.gene_model_version
        )
        provenance["background"] = _background_provenance(background)
        return _common_tail(output, PREDICTION_TIER, provenance)

    return Tool(
        name="transcript_sequence_stats",
        description=(
            "Sequence statistics of one transcript (HGNC id -> MANE Select, or an Ensembl transcript id): UTR "
            "lengths and GC, CDS GC, GC3, CAI, ENC, Kozak score, uORF and uATG counts, each with its percentile "
            "and robust z-score in the human MANE Select background and a flag outside the 5th-95th percentile. "
            "These are our computations (computational_prediction), not database facts."
        ),
        input_model=TranscriptTarget,
        fn=run,
        timeout_s=600.0,  # the first call may build the MANE background (about 30 MB download, ~20 s build)
    )


# ---------------------------------------------------------------- find_orfs


def make_find_orfs_tool(context: _Context) -> Tool:
    """Build `find_orfs`: candidate ORFs on a transcript's cDNA, labelled by region, with Kozak scores."""

    def run(args: BaseModel, ctx: ToolContext) -> dict[str, Any]:
        assert isinstance(args, FindOrfsInput)
        transcript_id, refusal = _target_transcript(context, args)
        if refusal is not None or transcript_id is None:
            return _refusal_with_tail(context, refusal or {}, args, PREDICTION_TIER)
        regions, refusal = _regions_or_refusal(context, ctx, transcript_id)
        if regions is None:
            return _refusal_with_tail(context, refusal or {}, args, PREDICTION_TIER)
        try:
            background = context.background(ctx)
        except (LLMError, ValueError) as exc:  # MANE files unreachable or the background could not be built
            return _refusal_with_tail(
                context, _error_output(exc, transcript_id=regions.transcript_id), args, PREDICTION_TIER
            )
        cdna = regions.utr5 + regions.cds + regions.utr3
        bounds = (len(regions.utr5), len(regions.utr5) + len(regions.cds))
        with context.timed(ctx, "tool", "find_orfs", {"transcript_id": regions.transcript_id, "min_aa": args.min_aa}):
            orfs = find_orfs(
                cdna, min_aa=args.min_aa, starts=tuple(args.start_codons), cds_bounds=bounds,
                kozak_pwm=background.kozak_pwm,
            )
        by_region = Counter(orf.region for orf in orfs)
        selected = [orf for orf in orfs if args.region == "all" or orf.region == args.region]
        output = _status_output(
            "ok",
            f"{len(orfs)} candidate ORF(s) of at least {args.min_aa} codons on {regions.transcript_id}; "
            f"{len(selected)} in the requested region.",
            transcript_id=regions.transcript_id,
            n_candidate_orfs=len(orfs),
            counts_by_region={key: by_region.get(key, 0) for key in ("utr5", "overlapping", "cds", "utr3")},
            n_in_requested_region=len(selected),
            cds_position={"start": bounds[0] + 1, "end": bounds[1]},
            gene_model_version=regions.gene_model_version,
            note=ORF_NOTE,
        )
        provenance = context.provenance(
            f"{ENSEMBL_SOURCE}; {MANE_SOURCE}",
            {**_target_parameters(args), "min_aa": args.min_aa, "start_codons": list(args.start_codons),
             "region": args.region, "max_orfs": args.max_orfs},
            regions.gene_model_version,
        )
        provenance["background"] = _background_provenance(background)
        _common_tail(output, PREDICTION_TIER, provenance)
        views = [
            {**orf.model_dump(), "annotated_cds": orf.start == bounds[0] + 1 and orf.end == bounds[1]}
            for orf in selected[: args.max_orfs]
        ]
        if len(selected) > args.max_orfs:
            output["orfs_beyond_max_orfs"] = len(selected) - args.max_orfs
        return _fit(output, "orfs", views)

    return Tool(
        name="find_orfs",
        description=(
            "Find candidate open reading frames on one transcript's cDNA (HGNC id -> MANE Select, or an Ensembl "
            "transcript id), longest ORF per stop codon, labelled utr5 / cds / utr3 / overlapping, with a Kozak "
            "score from the MANE background. Candidates are sequence predictions, not evidence of translation."
        ),
        input_model=FindOrfsInput,
        fn=run,
        timeout_s=600.0,
    )


# ---------------------------------------------------------------- assembly


def make_transcript_tools(
    http: GenomicsHTTPClient,
    identity_http: GenomicsHTTPClient,
    background_dir: Path,
    *,
    settings: Settings | None = None,
    logger_factory: LoggerFactory | None = None,
    now: Clock = utcnow,
) -> list[Tool]:
    """All four transcript tools, sharing one context and one lazily built background.

    `http` must be a client limited to this piece's hosts (`ensembl.make_transcripts_client`);
    `identity_http` is a client that can reach HGNC (for example the genomics client), used only to resolve
    an HGNC id through `genomics.ids.resolve_gene_identity`.

    `logger_factory(run_id)` MUST return that run's existing StepLogger (the one the agent loop logs to),
    never a new one: a second logger for the same run restarts step_index at 0, collides on
    (run_id, step_index) in PostgresSink and its steps are dropped. It is called at most once per run id.
    """
    context = _Context(
        http, identity_http, background_dir, settings=settings, logger_factory=logger_factory, now=now
    )
    return [
        make_list_transcripts_tool(context),
        make_get_transcript_regions_tool(context),
        make_transcript_sequence_stats_tool(context),
        make_find_orfs_tool(context),
    ]
