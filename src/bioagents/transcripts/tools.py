"""Model-callable transcript tools. Contract 15.3: `list_transcripts`, `get_transcript_regions`,
`transcript_sequence_stats`, `find_orfs`. Contract 15.4 (piece 5.4): `fold_rna_region`, `mirna_seed_enrichment`,
`mirna_clip_interactions`, `isoform_usage_gtex`.

Licences (owner's decision 2026-11-03, every output carries `licence` and `commercial_use_ok`): ViennaRNA
"custom licence, research use; no redistribution for a fee" -> False; ENCORI and TargetScan terms not verified
-> False; miRBase public domain -> True; GTEx open access with attribution -> True; Ensembl/MANE -> True.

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
import zipfile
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
from bioagents.genomics.ids import GeneIdentity, gtex_gencode_id, resolve_gene_identity
from bioagents.llm.errors import LLMError
from bioagents.steplog.logger import StepLogger
from bioagents.steplog.record import utcnow
from bioagents.tools import Tool, ToolContext
from bioagents.tools.registry import MAX_CONTENT_CHARS
from bioagents.transcripts.background import build_background
from bioagents.transcripts.mane import (
    GTF_FILE,
    MANE_VERSION,
    PROTEIN_FASTA_FILE,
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
from bioagents.transcripts.fold import (
    VIENNA_COMMERCIAL_USE_OK,
    VIENNA_LICENCE,
    FoldWindowTooLongError,
    fold_region,
)
from bioagents.transcripts.isoforms import GTEX_COMMERCIAL_USE_OK, GTEX_LICENCE, IsoformUsage, isoform_usage
from bioagents.transcripts.mirna import (
    CLIP_NOTE,
    ENCORI_CITATION,
    ENCORI_COMMERCIAL_USE_OK,
    ENCORI_HOST,
    ENCORI_LICENCE,
    MIRBASE_COMMERCIAL_USE_OK,
    MIRBASE_LICENCE,
    MIRBASE_RELEASE,
    SEED_STATEMENT,
    TARGETSCAN_LICENCE,
    EncoriResult,
    MirbaseRelease,
    SeedEnrichmentResult,
    SeedFamilyEnrichment,
    TargetScanColumn,
    attach_targetscan,
    encori_interactions,
    load_mirbase,
    make_mirna_client,
    seed_enrichment,
    targetscan_column,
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

    # Required (contract 15.13: fewer optional parameters for strict tools); the usual value is in each description.
    min_aa: int = Field(ge=1, le=5_000, description=f"Minimum ORF length in codons; use {DEFAULT_MIN_AA} by default.")
    start_codons: list[Literal["ATG", "CTG", "GTG", "TTG", "ACG"]] = Field(
        min_length=1, max_length=5, description='Start codons to scan for; use ["ATG"] by default.'
    )
    region: Literal["all", "utr5", "cds", "utr3", "overlapping"] = Field(
        description='Only return ORFs in this region; use "all" by default.'
    )
    max_orfs: int = Field(ge=1, le=MAX_ORFS_SHOWN, description="At most this many ORFs are listed; use 50 by default.")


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


WITHHELD = "details withheld"


def _status_output(status: str, message: str = "", *, detail: str | None = None, **extra: Any) -> dict[str, Any]:
    """An output dict whose first keys are the status and its reason.

    `message` is our own text and must pass the wording check. `detail` is external text (an exception message
    that may quote an upstream body, e.g. the MANE README) placed before it; a detail containing a banned word
    becomes "details withheld" instead of raising, so a refusal stays a result (contract 15.10).
    """
    check_wording(message)
    if detail is not None:
        shown = WITHHELD if BANNED_WORDS.search(detail) else detail
        message = f"{shown} {message}".strip()
    return {"status": status, "message": message, **extra}


def _ext(value: Any) -> str:
    """Upstream text (an HGNC symbol, an Ensembl or GTEx id) for one of our messages: "details withheld" when it
    holds a banned word, so the message's own wording check cannot raise on text we did not write (contract
    15.10, 16.10). Our template text around it is still checked strictly by `_status_output`."""
    text = str(value)
    return WITHHELD if BANNED_WORDS.search(text) else text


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
        mirna_http: GenomicsHTTPClient | None = None,
    ) -> None:
        self.http = http
        self.identity_http = identity_http
        self.mirna_http = mirna_http
        self.background_dir = Path(background_dir)
        self.settings = settings
        self.logger_factory = logger_factory
        self.now = now
        self._background: Background | None = None
        self._background_lock = threading.Lock()  # tools run in worker threads; build the background once
        self._mirbase: MirbaseRelease | None = None
        self._mirbase_lock = threading.Lock()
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

    def mirbase(self, ctx: ToolContext) -> MirbaseRelease:
        """miRBase 23.1 human mature miRNAs, loaded (or downloaded once) and then reused."""
        if self.mirna_http is None:
            raise ValueError("no miRNA HTTP client is configured for this run")
        with self._mirbase_lock:
            if self._mirbase is None:
                with self.timed(ctx, "tool", "load_mirbase", {"release": MIRBASE_RELEASE}):
                    self._mirbase = load_mirbase(self.mirna_http, self.background_dir)
            return self._mirbase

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
        return None, _status_output("refused", detail=str(exc))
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
        return None, _status_output("refused", detail=str(exc))
    if row is None:
        return None, _status_output(
            "not_found",
            f"MANE v{MANE_VERSION} has no MANE Select transcript for {_ext(identity.symbol)} ({_ext(identity.hgnc_id)}). "
            f"{NOT_FOUND_NOTE} Call list_transcripts and pass a transcript_id instead.",
        )
    if identity.ensembl_id and row.ensembl_gene.split(".", 1)[0] != identity.ensembl_id.split(".", 1)[0]:
        return None, _status_output(
            "refused",
            f"HGNC gives Ensembl gene {_ext(identity.ensembl_id)} but MANE names {_ext(row.ensembl_gene)} for "
            f"{_ext(identity.hgnc_id)}; "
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
        return None, _status_output("refused", detail=str(exc), transcript_id=transcript_id)
    except LLMError as exc:
        return None, _error_output(exc, transcript_id=transcript_id)
    try:
        with context.timed(ctx, "tool", "transcript_regions", {"transcript_id": transcript_id}):
            regions = transcript_regions(context.http, transcript_id)
    except TranscriptNotFoundError as exc:
        return None, _status_output("not_found", NOT_FOUND_NOTE, detail=str(exc), transcript_id=transcript_id)
    except TranslationMismatchError as exc:
        step_logger = context.step_logger(ctx)
        if step_logger is not None:
            step_logger.log("guard", "translation_guard", {"transcript_id": transcript_id}, error=str(exc))
        return None, _status_output("refused", detail=str(exc), transcript_id=transcript_id, refusal="translation_mismatch")
    except TranscriptError as exc:
        return None, _status_output("refused", detail=str(exc), transcript_id=transcript_id)
    except (LLMError, ValueError) as exc:  # Ensembl unreachable or answered with something unreadable
        return None, _error_output(exc, transcript_id=transcript_id)
    return regions, None


def _common_tail(
    output: dict[str, Any],
    tier: str,
    provenance: dict[str, Any],
    *,
    licence: str = COMBINED_LICENCE,
    commercial_use_ok: bool = COMMERCIAL_USE_OK,
) -> dict[str, Any]:
    """Tier, licence and provenance, appended after the status and the body's summary fields."""
    output["evidence_tier"] = tier
    if tier == PREDICTION_TIER:
        output["derived_from"] = DERIVED_FROM
    output["licence"] = licence
    output["commercial_use_ok"] = commercial_use_ok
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
            identity, refusal = None, _status_output("refused", detail=str(exc))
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
                output = _status_output("refused", detail=str(exc), gene_model_version=version)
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
            message = f"Ensembl does not list transcripts for {_ext(identity.ensembl_id)}. {NOT_FOUND_NOTE}"
            return _common_tail(_status_output("not_found", message), DATABASE_TIER, provenance)
        mane = next((t for t in transcripts if t.is_mane_select), None)
        biotypes = Counter(t.biotype for t in transcripts)
        output = _status_output(
            "ok",
            f"{len(transcripts)} Ensembl transcripts for {_ext(identity.symbol)}; "
            + (f"MANE Select is {_ext(f'{mane.transcript_id}.{mane.version}')}." if mane else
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
    context: _Context,
    output: dict[str, Any],
    args: TranscriptTarget,
    tier: str,
    *,
    licence: str = COMBINED_LICENCE,
    commercial_use_ok: bool = COMMERCIAL_USE_OK,
) -> dict[str, Any]:
    """A not_found/refused/error output with the gene model version, tier, licence and provenance attached."""
    version = _best_effort_version(context)
    output["gene_model_version"] = version
    provenance = context.provenance(f"{ENSEMBL_SOURCE}; {MANE_SOURCE}", _target_parameters(args), version)
    return _common_tail(output, tier, provenance, licence=licence, commercial_use_ok=commercial_use_ok)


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
            **_recoding_view(regions),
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
    names = (SUMMARY_FILE, RNA_FASTA_FILE, GTF_FILE, PROTEIN_FASTA_FILE)
    return {
        "mane_version": background.mane_version,
        "files": {name: background.source_files.get(name) for name in names},
        "n_transcripts": background.n_transcripts,
        "n_selenoproteins": background.n_selenoproteins,
        "excluded": background.exclusions,
        "notes": background.notes,
    }


SEC_NOTE = (
    "Selenoprotein: TGA codons where Ensembl's protein has U are read as selenocysteine and left out of the "
    "CAI, ENC and GC3 statistics (contract 15.9)."
)
NON_ATG_NOTE = (
    "Non-ATG start: the first codon is a near-cognate start (one base from ATG) and Ensembl's protein starts "
    "with M, so it is accepted as the initiator (contract 15.9). Kozak and uORF statistics assume ATG contexts."
)


def _recoding_view(regions: TranscriptRegions) -> dict[str, Any]:
    """The selenocysteine and non-ATG start flags of a transcript, with notes only when they apply."""
    view: dict[str, Any] = {"selenoprotein": regions.selenoprotein, "non_atg_start": regions.non_atg_start}
    if regions.selenoprotein:
        view["sec_residues"] = [index + 1 for index in regions.sec_codons]
        view["sec_note"] = SEC_NOTE
    if regions.non_atg_start:
        view["start_codon"] = regions.cds[:3]
        view["non_atg_note"] = NON_ATG_NOTE
    return view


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
            **_recoding_view(regions),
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


# ---------------------------------------------------------------- round 2 (piece 5.4): inputs


class FoldInput(TranscriptTarget):
    """Arguments the model may pass to fold_rna_region."""

    region: Literal["utr5", "cds", "utr3", "cdna"] = Field(
        description='Region of the transcript to fold; use "utr5" by default.'
    )
    start: int | None = Field(default=None, ge=1, le=200_000, description="Window start, 1-based within the region.")
    end: int | None = Field(default=None, ge=1, le=200_000, description="Window end, 1-based inclusive within the region.")

    @model_validator(mode="after")
    def _window(self) -> FoldInput:
        if (self.start is None) != (self.end is None):
            raise ValueError("give both start and end, or neither")
        if self.start is not None and self.end is not None and self.end < self.start:
            raise ValueError("end must be >= start")
        return self


class SeedEnrichmentInput(TranscriptTarget):
    """Arguments the model may pass to mirna_seed_enrichment."""

    max_rows: int = Field(ge=1, le=100, description="How many of the lowest-p seed families to list; use 25 by default.")


class ClipInteractionsInput(BaseModel):
    """Arguments the model may pass to mirna_clip_interactions."""

    model_config = ConfigDict(extra="forbid", strict=True)

    hgnc_id: str = Field(pattern=HGNC_ID_PATTERN, description="HGNC gene id, e.g. HGNC:620.")
    clip_min_experiments: int = Field(ge=1, le=50, description="Minimum CLIP experiments per site; use 1 by default.")
    max_rows: int = Field(ge=1, le=200, description="How many miRNAs to list; use 50 by default.")


class IsoformUsageInput(BaseModel):
    """Arguments the model may pass to isoform_usage_gtex."""

    model_config = ConfigDict(extra="forbid", strict=True)

    hgnc_id: str = Field(pattern=HGNC_ID_PATTERN, description="HGNC gene id, e.g. HGNC:620.")
    dataset_id: Literal["gtex_v8", "gtex_v10", "gtex_v11"] = Field(
        description='GTEx release; use "gtex_v10" by default.'
    )
    max_isoforms: int = Field(ge=1, le=100, description="How many isoforms to list; use 30 by default.")


FOLD_LICENCE = f"{VIENNA_LICENCE}; {COMBINED_LICENCE}"
SEED_LICENCE = f"{MIRBASE_LICENCE}; {COMBINED_LICENCE}"
CLIP_LICENCE = f"{ENCORI_LICENCE}; {MIRBASE_LICENCE}"
FOLD_NOTE = (
    "Predicted structure only (ViennaRNA, our computation, tier computational_prediction): not an observed "
    "structure. Compare with probing or structural data in the literature before relying on it."
)
SEED_NOTE = (
    "Predicted seed matches counted in code (8mer, 7mer-m8, 7mer-A1; each site once at its best type) per seed "
    "family (miRNAs sharing nt 2-8), tested against dinucleotide-preserving shuffles of the same 3' UTR. A site "
    "is a sequence match, not evidence of binding or of any effect on the transcript. One cluster of sites can "
    "make seed families offset by one base also appear enriched (an 8mer site contains the neighbouring families' "
    "7mer sites), so overlapping families should be read as one signal, not as independent findings."
)
SEED_MEMBERS_SHOWN = 5  # family members named per row; the rest are counted

ISOFORM_NOTE = (
    "Descriptive only: GTEx publishes medians, so no p-value is computed. Fractions are ratios of tissue medians, "
    "not medians of per-donor ratios."
)
ISOFORM_STATS_NOTE = (
    "tau (Yanai 2005, on log2(TPM+1)) and Shannon entropy (bits, on TPM) per isoform across tissues are our "
    "computation (tier computational_prediction, derived from database)."
)


def _gene_or_output(context: _Context, hgnc_id: str) -> tuple[GeneIdentity | None, dict[str, Any] | None]:
    """The gene behind an HGNC id, or (None, a refused/error/not_found output with the status first)."""
    try:
        identity = context.resolve_gene(hgnc_id)
    except TranscriptError as exc:  # HGNC answered for a different gene
        return None, _status_output("refused", detail=str(exc))
    except (LLMError, ValueError) as exc:  # HGNC unreachable or answered with something unreadable
        return None, _error_output(exc)
    if identity is None:
        return None, _status_output("not_found", f"HGNC does not list {hgnc_id}. {NOT_FOUND_NOTE}")
    return identity, None


def _region_window(regions: TranscriptRegions, args: FoldInput) -> tuple[str | None, dict[str, Any] | None]:
    """The sequence window to fold, or (None, a refusal) when it runs off the region."""
    seq = {"utr5": regions.utr5, "cds": regions.cds, "utr3": regions.utr3,
           "cdna": regions.utr5 + regions.cds + regions.utr3}[args.region]
    if args.start is None or args.end is None:
        return seq, None
    if args.end > len(seq):
        return None, _status_output(
            "refused", f"the window ends at {args.end} but the {args.region} of {regions.transcript_id} is {len(seq)} nt",
            transcript_id=regions.transcript_id,
        )
    return seq[args.start - 1 : args.end], None


# ---------------------------------------------------------------- fold_rna_region


def make_fold_tool(context: _Context) -> Tool:
    """Build `fold_rna_region`: ViennaRNA MFE and ensemble energy plus a seeded dinucleotide-shuffle test."""

    def run(args: BaseModel, ctx: ToolContext) -> dict[str, Any]:
        assert isinstance(args, FoldInput)
        tail = {"licence": FOLD_LICENCE, "commercial_use_ok": VIENNA_COMMERCIAL_USE_OK}
        transcript_id, refusal = _target_transcript(context, args)
        if refusal is not None or transcript_id is None:
            return _refusal_with_tail(context, refusal or {}, args, PREDICTION_TIER, **tail)
        regions, refusal = _regions_or_refusal(context, ctx, transcript_id)
        if regions is None:
            return _refusal_with_tail(context, refusal or {}, args, PREDICTION_TIER, **tail)
        window, refusal = _region_window(regions, args)
        if window is None:
            return _refusal_with_tail(context, refusal or {}, args, PREDICTION_TIER, **tail)
        settings = context.settings_for(ctx)
        try:
            with context.timed(ctx, "tool", "fold_region", {"transcript_id": regions.transcript_id,
                                                            "region": args.region, "length_nt": len(window)}):
                result = fold_region(window, args.region, window_max=settings.fold_window_max_nt,
                                     n_shuffles=settings.fold_shuffles, seed=settings.random_seed)
        except FoldWindowTooLongError as exc:
            output = _status_output("refused", detail=str(exc), transcript_id=regions.transcript_id, refusal="window_too_long",
                                    window_max_nt=settings.fold_window_max_nt)
            return _refusal_with_tail(context, output, args, PREDICTION_TIER, **tail)
        except TranscriptError as exc:
            output = _status_output("refused", detail=str(exc), transcript_id=regions.transcript_id)
            return _refusal_with_tail(context, output, args, PREDICTION_TIER, **tail)
        output = _status_output(
            "ok",
            result.statement,
            transcript_id=regions.transcript_id,
            region=args.region,
            window={"start": args.start or 1, "end": args.end or len(window), "length_nt": result.length_nt,
                    "coordinates": "1-based, inclusive, within the region"},
            prediction={"mfe_kcal_mol": result.mfe_kcal_mol,
                        "ensemble_free_energy_kcal_mol": result.ensemble_free_energy_kcal_mol,
                        "dot_bracket": result.dot_bracket},
            shuffle_test={
                "method": result.shuffle_method, "n_shuffles": result.n_shuffles, "seed": result.seed,
                "shuffled_mean_mfe": result.shuffled_mean_mfe, "shuffled_sd_mfe": result.shuffled_sd_mfe,
                "z_score": result.z_score, "k_as_or_more_stable": result.k_as_or_more_stable,
                "empirical_p": result.empirical_p, "pct_shuffles_less_stable": result.pct_shuffles_less_stable,
                "p_definition": "(k + 1) / (N + 1); z = (MFE - shuffled mean) / shuffled sd",
            },
            gene_model_version=regions.gene_model_version,
            note=FOLD_NOTE,
        )
        provenance = context.provenance(
            f"{ENSEMBL_SOURCE}; ViennaRNA {result.vienna_version}",
            {**_target_parameters(args), "region": args.region, "start": args.start, "end": args.end,
             "n_shuffles": result.n_shuffles, "seed": result.seed, "temperature_c": result.temperature_c,
             "window_max_nt": settings.fold_window_max_nt},
            regions.gene_model_version,
        )
        return _common_tail(output, PREDICTION_TIER, provenance, **tail)

    return Tool(
        name="fold_rna_region",
        description=(
            "Predict the secondary structure of a transcript region or window (HGNC id -> MANE Select, or an "
            "Ensembl transcript id): ViennaRNA MFE, ensemble free energy and dot-bracket, plus a seeded test "
            "against dinucleotide-preserving shuffles (z-score, empirical p). Windows longer than the cap "
            "(800 nt by default) are refused, never truncated: pass start and end to choose a window."
        ),
        input_model=FoldInput,
        fn=run,
        timeout_s=600.0,  # 200 shuffles of an 800 nt window take about 2 minutes
    )


# ---------------------------------------------------------------- mirna_seed_enrichment


def _targetscan(context: _Context, transcript_id: str) -> TargetScanColumn:
    """The TargetScan column when the owner's file is in the cache; unavailable (with the reason) otherwise."""
    try:
        return targetscan_column(context.background_dir, transcript_id)
    except (OSError, ValueError, zipfile.BadZipFile) as exc:
        return TargetScanColumn(available=False, reason=f"TargetScan file unreadable ({type(exc).__name__})")


def make_seed_enrichment_tool(context: _Context) -> Tool:
    """Build `mirna_seed_enrichment`: seed matches of every miRBase 23.1 human miRNA vs shuffled 3' UTRs."""

    def run(args: BaseModel, ctx: ToolContext) -> dict[str, Any]:
        assert isinstance(args, SeedEnrichmentInput)
        transcript_id, refusal = _target_transcript(context, args)
        if refusal is not None or transcript_id is None:
            return _refusal_with_tail(context, refusal or {}, args, PREDICTION_TIER, licence=SEED_LICENCE)
        regions, refusal = _regions_or_refusal(context, ctx, transcript_id)
        if regions is None:
            return _refusal_with_tail(context, refusal or {}, args, PREDICTION_TIER, licence=SEED_LICENCE)
        try:
            mirbase = context.mirbase(ctx)
        except (LLMError, ValueError, OSError) as exc:  # miRBase unreachable, not release 23.1, or cache unwritable
            output = _error_output(exc, transcript_id=regions.transcript_id)
            return _refusal_with_tail(context, output, args, PREDICTION_TIER, licence=SEED_LICENCE)
        settings = context.settings_for(ctx)
        try:
            with context.timed(ctx, "tool", "seed_enrichment", {"transcript_id": regions.transcript_id,
                                                                "utr3_nt": len(regions.utr3)}):
                result = seed_enrichment(regions.utr3, mirbase.human, n_shuffles=settings.mirna_shuffles,
                                         seed=settings.random_seed, fdr=settings.mirna_fdr,
                                         mirbase_release=mirbase.release)
        except TranscriptError as exc:  # no usable 3' UTR
            output = _status_output("refused", detail=str(exc), transcript_id=regions.transcript_id)
            return _refusal_with_tail(context, output, args, PREDICTION_TIER, licence=SEED_LICENCE)
        column = _targetscan(context, regions.transcript_id)
        attach_targetscan(result, column)
        return _seed_output(context, args, regions, mirbase, result, column)

    return Tool(
        name="mirna_seed_enrichment",
        description=(
            "Count predicted seed matches (8mer, 7mer-m8, 7mer-A1) of every miRBase 23.1 human mature miRNA, "
            "grouped into seed families (shared nt 2-8), in a transcript's 3' UTR (HGNC id -> MANE Select, or an "
            "Ensembl transcript id) and test each family against dinucleotide-preserving shuffles: observed, "
            "expected, fold, model-based p (Poisson or negative binomial fitted to the shuffles), empirical p and "
            "Benjamini-Hochberg q. Only q below the FDR is called enriched. Predictions, not evidence of binding."
        ),
        input_model=SeedEnrichmentInput,
        fn=run,
        timeout_s=600.0,
    )


def _seed_output(
    context: _Context, args: SeedEnrichmentInput, regions: TranscriptRegions, mirbase: MirbaseRelease,
    result: SeedEnrichmentResult, column: TargetScanColumn,
) -> dict[str, Any]:
    """The seed-enrichment result: counts and the p-value note first, then the enriched and lowest-p families."""
    enriched = [row for row in result.results if row.enriched]
    message = (
        f"{result.n_families_tested} of {result.n_families} seed families ({result.n_mirnas} miRNAs) had at least "
        f"one site and were tested on the {result.utr3_len} nt 3' UTR of {regions.transcript_id}; {len(enriched)} "
        f"with BH q < {result.fdr:g} ({SEED_STATEMENT})."
    )
    if not enriched:
        message += " None passed; that is not evidence that no miRNA binds this transcript."
    licence = SEED_LICENCE + (f"; {TARGETSCAN_LICENCE}" if column.available else "")
    output = _status_output(
        "ok", message,
        transcript_id=regions.transcript_id,
        utr3_len=result.utr3_len,
        n_mirnas=result.n_mirnas,
        n_families=result.n_families,
        n_families_tested=result.n_families_tested,
        n_enriched=len(enriched),
        fdr=result.fdr,
        n_shuffles=result.n_shuffles,
        seed=result.seed,
        p_note=(
            f"p_model is {result.p_method}, from {result.n_shuffles} shuffles; q_bh is Benjamini-Hochberg over "
            f"p_model across the {result.n_families_tested} tested families. p_model extrapolates the fitted "
            f"distribution beyond the shuffles, so it is only as good as that fit; p_empirical = (k + 1)/"
            f"({result.n_shuffles} + 1) beside it cannot go below {result.mean_floor:.2g}. Rule for no site in any "
            f"shuffle: {result.mean_floor_rule}."
        ),
        targetscan={k: v for k, v in column.model_dump().items() if k != "by_mirna"},
        note=SEED_NOTE,
        gene_model_version=regions.gene_model_version,
    )
    provenance = context.provenance(
        f"{ENSEMBL_SOURCE}; miRBase {mirbase.release} mature.fa",
        {**_target_parameters(args), "n_shuffles": result.n_shuffles, "seed": result.seed, "fdr": result.fdr,
         "method": "seed families; Poisson or negative binomial fitted to shuffle counts; BH across families",
         "mirbase_sha256": mirbase.sha256},
        regions.gene_model_version,
    )
    _common_tail(output, PREDICTION_TIER, provenance, licence=licence,
                 commercial_use_ok=MIRBASE_COMMERCIAL_USE_OK and not column.available)
    rows = [_family_row(row) for row in result.results]
    _fit(output, "enriched", [row for row in rows if row["enriched"]])
    return _fit(output, "lowest_p", rows[: args.max_rows])


def _family_row(row: SeedFamilyEnrichment) -> dict[str, Any]:
    """One family as output: the first few member names and a count of the rest, never the whole list."""
    out = row.model_dump(exclude_none=True)
    out["members"] = row.members[:SEED_MEMBERS_SHOWN]
    out["members_not_shown"] = max(0, row.n_members - SEED_MEMBERS_SHOWN)
    if row.targetscan is not None:
        out["targetscan"] = dict(list(row.targetscan.items())[:SEED_MEMBERS_SHOWN])
    return out


# ---------------------------------------------------------------- mirna_clip_interactions


def _clip_by_mirna(result: EncoriResult) -> list[dict[str, Any]]:
    """ENCORI sites grouped per miRNA, most-supported first, with up to three site coordinates each."""
    groups: dict[str, dict[str, Any]] = {}
    for site in result.interactions:
        entry = groups.setdefault(site.encori_mirna_name, {
            "encori_name": site.encori_mirna_name, "mirbase_name": site.mirbase_name, "mapped": site.mapped,
            "n_sites": 0, "max_clip_experiments": 0, "sites_with_degradome": 0, "sites": [],
        })
        entry["n_sites"] += 1
        entry["max_clip_experiments"] = max(entry["max_clip_experiments"], site.clip_exp_num or 0)
        entry["sites_with_degradome"] += int(bool(site.degra_exp_num))
        if len(entry["sites"]) < 3:
            entry["sites"].append(f"{site.chromosome}:{site.narrow_start}-{site.narrow_end}({site.strand})")
    return sorted(groups.values(), key=lambda g: (-g["max_clip_experiments"], -g["n_sites"], g["encori_name"]))


def make_clip_interactions_tool(context: _Context) -> Tool:
    """Build `mirna_clip_interactions`: ENCORI CLIP-supported miRNA sites of a gene (tier database)."""

    def run(args: BaseModel, ctx: ToolContext) -> dict[str, Any]:
        assert isinstance(args, ClipInteractionsInput)
        params = {"hgnc_id": args.hgnc_id, "clip_min_experiments": args.clip_min_experiments}
        identity, refusal = _gene_or_output(context, args.hgnc_id)
        if identity is None:
            return _common_tail(refusal or {}, DATABASE_TIER, context.provenance("HGNC; ENCORI", params, None),
                                licence=CLIP_LICENCE, commercial_use_ok=ENCORI_COMMERCIAL_USE_OK)
        if not identity.ensembl_id:  # without it ENCORI rows of other genes could not be filtered out
            output = _status_output("refused", f"HGNC lists no Ensembl gene id for {_ext(identity.hgnc_id)}")
            return _common_tail(output, DATABASE_TIER, context.provenance("HGNC; ENCORI", params, None),
                                licence=CLIP_LICENCE, commercial_use_ok=ENCORI_COMMERCIAL_USE_OK)
        try:
            mirbase = context.mirbase(ctx)
            with context.timed(ctx, "tool", "encori_interactions", {**params, "symbol": identity.symbol}):
                result = encori_interactions(context.mirna_http, identity, mirbase,  # type: ignore[arg-type]
                                             clip_exp_num=args.clip_min_experiments)
        except (LLMError, ValueError, OSError) as exc:  # ENCORI or miRBase unreachable or not the verified format
            return _common_tail(_error_output(exc), DATABASE_TIER, context.provenance("ENCORI", params, None),
                                licence=CLIP_LICENCE, commercial_use_ok=ENCORI_COMMERCIAL_USE_OK)
        provenance = context.provenance(
            f"ENCORI miRNATarget API ({ENCORI_HOST}); miRBase {mirbase.release} names",
            {**params, "symbol_queried": result.symbol_queried, "symbols_tried": result.symbols_tried,
             "mirbase_sha256": mirbase.sha256}, f"ENCORI (accessed {context.now().date().isoformat()})",
        )
        tail = {"licence": CLIP_LICENCE, "commercial_use_ok": ENCORI_COMMERCIAL_USE_OK}
        if not result.found:
            message = (
                f"ENCORI lists no CLIP-supported site for {_ext(identity.symbol)} with at least "
                f"{args.clip_min_experiments} CLIP experiment(s) (symbols tried: "
                f"{_ext(', '.join(result.symbols_tried)) if result.symbols_tried else 'none'}). {NOT_FOUND_NOTE}"
            )
            output = _status_output("not_found", message, other_gene_rows=result.other_gene_rows)
            return _common_tail(output, DATABASE_TIER, provenance, **tail)
        groups = _clip_by_mirna(result)
        output = _status_output(
            "ok",
            f"ENCORI lists {len(result.interactions)} CLIP-supported site(s) for {len(groups)} miRNA(s) on "
            f"{_ext(identity.symbol)} (queried as {_ext(result.symbol_queried)}). {CLIP_NOTE}",
            hgnc_id=identity.hgnc_id, symbol=identity.symbol, symbol_queried=result.symbol_queried,
            n_sites=len(result.interactions), n_mirnas=len(groups), other_gene_rows=result.other_gene_rows,
            n_unmapped=len(result.unmapped_names), unmapped_names=result.unmapped_names[:200],
            unmapped_beyond_200=max(0, len(result.unmapped_names) - 200),
            renamed_to_mirbase=result.renamed, mirbase_release=mirbase.release, note=CLIP_NOTE,
            citation=ENCORI_CITATION,
        )
        _common_tail(output, DATABASE_TIER, provenance, **tail)
        return _fit(output, "mirnas", groups[: args.max_rows])

    return Tool(
        name="mirna_clip_interactions",
        description=(
            "List ENCORI CLIP-supported miRNA binding sites of a gene (by HGNC id), grouped per miRNA with miRBase "
            "23.1 names; unmapped names are listed. A CLIP-supported interaction is not shown to regulate the gene."
        ),
        input_model=ClipInteractionsInput,
        fn=run,
        timeout_s=300.0,
    )


# ---------------------------------------------------------------- isoform_usage_gtex


def _mane_in_gtex(context: _Context, identity: GeneIdentity, usage: IsoformUsage) -> dict[str, Any]:
    """The gene's MANE Select transcript and the GTEx transcript with the same stable id (versions may differ)."""
    try:
        row = mane_select_for_gene(context.mane_rows(), identity.hgnc_id)
    except (LLMError, ValueError) as exc:
        return {"mane_select": None, "note": f"MANE lookup failed ({type(exc).__name__})"}
    if row is None:
        return {"mane_select": None, "note": f"MANE v{MANE_VERSION} has no MANE Select transcript for this gene"}
    match = next((t for t in usage.transcripts if t.split(".", 1)[0] == row.stable_transcript_id), None)
    view: dict[str, Any] = {"mane_select": row.ensembl_nuc, "gtex_transcript": match}
    if match is not None and match != row.ensembl_nuc:
        view["note"] = "GTEx annotates a different version of the MANE transcript (older GENCODE release)."
    return view


def _isoform_message(identity: GeneIdentity, usage: IsoformUsage) -> str:
    """The summary sentence of an isoform-usage result, including the brain switch."""
    message = (
        f"GTEx {_ext(usage.dataset_id)} lists {len(usage.transcripts)} isoform(s) of {_ext(identity.symbol)} in "
        f"{len(usage.tissues)} tissues (medians from healthy post-mortem donors; descriptive, no p-values)."
    )
    switch = usage.brain_switch
    if switch is not None and switch.switch is not None:
        message += (
            f" The dominant isoform {'differs' if switch.switch else 'is the same'} between brain "
            f"({_ext(switch.brain_dominant)}, {switch.brain_tissues_with_it}/{switch.brain_tissues_with_dominant} "
            f"tissues) and other tissues ({_ext(switch.other_dominant)}, {switch.other_tissues_with_it}/"
            f"{switch.other_tissues_with_dominant})."
        )
    return message


def make_isoform_usage_tool(context: _Context) -> Tool:
    """Build `isoform_usage_gtex`: isoform fractions, dominant isoform per tissue, tau, entropy, brain switch."""

    def run(args: BaseModel, ctx: ToolContext) -> dict[str, Any]:
        assert isinstance(args, IsoformUsageInput)
        params = {"hgnc_id": args.hgnc_id, "dataset_id": args.dataset_id}
        tail = {"licence": GTEX_LICENCE, "commercial_use_ok": GTEX_COMMERCIAL_USE_OK}
        identity, refusal = _gene_or_output(context, args.hgnc_id)
        if identity is None:
            return _common_tail(refusal or {}, DATABASE_TIER, context.provenance("HGNC", params, None), **tail)
        provenance = context.provenance(f"GTEx Portal API v2 ({args.dataset_id})", params, args.dataset_id)
        if not identity.ensembl_id:
            output = _status_output("refused", f"HGNC lists no Ensembl gene id for {_ext(identity.hgnc_id)}")
            return _common_tail(output, DATABASE_TIER, provenance, **tail)
        try:
            with context.timed(ctx, "tool", "gtex_isoform_usage", params):
                gencode_id = gtex_gencode_id(context.http, identity.ensembl_id, args.dataset_id)
                usage = isoform_usage(context.http, gencode_id, args.dataset_id) if gencode_id else None
        except (LLMError, ValueError) as exc:  # GTEx unreachable or answered with something unreadable
            return _common_tail(_error_output(exc), DATABASE_TIER, provenance, **tail)
        if usage is None or not usage.found:
            output = _status_output(
                "not_found",
                f"GTEx {args.dataset_id} lists no transcript medians for {_ext(identity.symbol)}. {NOT_FOUND_NOTE}",
            )
            return _common_tail(output, DATABASE_TIER, provenance, **tail)
        provenance["parameters"]["gencode_id"] = usage.gencode_id
        output = _status_output(
            "ok", _isoform_message(identity, usage),
            hgnc_id=identity.hgnc_id, symbol=identity.symbol, gtex_symbol=usage.gtex_symbol,
            dataset_id=usage.dataset_id, gencode_version=usage.gencode_version, gencode_id=usage.gencode_id,
            n_isoforms=len(usage.transcripts), n_tissues=len(usage.tissues), missing_cells=usage.missing_cells,
            mane=_mane_in_gtex(context, identity, usage),
            brain_switch=usage.brain_switch.model_dump() if usage.brain_switch else None,
            donors=usage.donors, note=ISOFORM_NOTE, statistics_note=ISOFORM_STATS_NOTE,
            attribution=usage.attribution,
        )
        _common_tail(output, DATABASE_TIER, provenance, **tail)
        dominant = [{"tissue": v.tissue, "brain": v.brain, "dominant": v.dominant,
                     "dominant_fraction": v.dominant_fraction, "total_median_tpm": v.total_median_tpm,
                     **({"tied": v.tied} if v.tied else {})} for v in usage.per_tissue]
        _fit(output, "dominant_by_tissue", dominant)
        isoforms = [{**item.model_dump(), "statistics_tier": PREDICTION_TIER} for item in usage.per_isoform]
        return _fit(output, "isoforms", isoforms[: args.max_isoforms])

    return Tool(
        name="isoform_usage_gtex",
        description=(
            "Isoform usage of a gene (by HGNC id) across GTEx tissues from median transcript TPM: the dominant "
            "isoform per tissue with its fraction, tau and Shannon entropy per isoform, and whether the dominant "
            "isoform differs between brain and other tissues. Healthy post-mortem donors; descriptive, no p-values."
        ),
        input_model=IsoformUsageInput,
        fn=run,
        timeout_s=300.0,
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
    mirna_http: GenomicsHTTPClient | None = None,
) -> list[Tool]:
    """All transcript tools (round 1 and round 2), sharing one context and one lazily built background.

    `http` must be a client limited to this piece's hosts (`ensembl.make_transcripts_client`);
    `identity_http` is a client that can reach HGNC (for example the genomics client), used only to resolve
    an HGNC id through `genomics.ids.resolve_gene_identity`. `mirna_http` reaches ENCORI and miRBase
    (`mirna.make_mirna_client`, built here when not given; no request is made until a miRNA tool runs).
    miRBase and an owner-placed TargetScan file are cached under `background_dir`.

    `logger_factory(run_id)` MUST return that run's existing StepLogger (the one the agent loop logs to),
    never a new one: a second logger for the same run restarts step_index at 0, collides on
    (run_id, step_index) in PostgresSink and its steps are dropped. It is called at most once per run id.
    """
    context = _Context(
        http, identity_http, background_dir, settings=settings, logger_factory=logger_factory, now=now,
        mirna_http=mirna_http if mirna_http is not None else make_mirna_client(),
    )
    return [
        make_list_transcripts_tool(context),
        make_get_transcript_regions_tool(context),
        make_transcript_sequence_stats_tool(context),
        make_find_orfs_tool(context),
        make_fold_tool(context),
        make_seed_enrichment_tool(context),
        make_clip_interactions_tool(context),
        make_isoform_usage_tool(context),
    ]
