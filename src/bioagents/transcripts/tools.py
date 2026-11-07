"""Model-callable transcript tools. Contract 15.3: `list_transcripts`, `get_transcript_regions`,
`transcript_sequence_stats`, `find_orfs`. Contract 15.4 (piece 5.4): `fold_rna_region`, `mirna_seed_enrichment`,
`mirna_clip_interactions`, `isoform_usage_gtex`. Contract 17.3 (piece 5.9): `tissue_expression_ranking`,
`map_variant_to_isoforms`.

Licences (owner's decision 2026-11-03, every output carries `licence` and `commercial_use_ok`): ViennaRNA
"custom licence, research use; no redistribution for a fee" -> False; ENCORI and TargetScan terms not verified
-> False; miRBase public domain -> True; GTEx open access with attribution -> True; Ensembl/MANE -> True.
`map_variant_to_isoforms` adds the normalisers' licences from agent 7's table (`variants.models.LICENCES`:
ClinGen, VariantValidator and Mutalyzer terms not verified -> False), so its results are not commercial-use ok.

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
from bioagents.genomics.gtex import DONOR_NOTE as GTEX_DONOR_NOTE
from bioagents.genomics.gtex import median_gene_expression
from bioagents.genomics.ids import GeneIdentity, gtex_dataset_gencode_version, gtex_gencode_id, resolve_gene_identity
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
    ENSEMBL_LICENCE,
    DERIVED_FROM,
    ENST_PATTERN,
    HGNC_ID_PATTERN,
    PREDICTION_TIER,
    Background,
    Transcript,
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
from bioagents.transcripts.regions import (
    gene_model_version,
    list_transcripts,
    list_transcripts_with_gene,
    transcript_regions,
)
from bioagents.transcripts.seqstats import MAD_CONSISTENCY, find_orfs, flag_features, sequence_stats
from bioagents.transcripts.tissues import RANKING_METHOD, TissueRanking, rank_tissues
from bioagents.transcripts.variant_isoforms import (
    VEP_ALL_TRANSCRIPTS_OPTIONS,
    ExonModel,
    IsoformHit,
    VariantIsoformMap,
    ensembl_exon_models,
    exon_models_identical,
    gtex_exon_models,
    map_variant,
    vep_all_transcripts,
    versions_differ,
)
from bioagents.variants.models import (
    Licence,
    NormalisedVariant,
    VariantQuery,
    VariantRefusal,
    combined_licence,
    require_agreement,
)
from bioagents.variants.normalise import (
    SERVICE_CLINGEN,
    SERVICE_MUTALYZER,
    SERVICE_VV,
    normalise_variant,
    variant_http_client,
)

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
        description=(
            "Ensembl transcript id, e.g. ENST00000368373 or ENST00000368373.8. Give the current Ensembl version "
            "(list_transcripts, or ensembl_current_id in GTEx results) or the unversioned id; an older version, such "
            "as a GTEx one, is refused."
        ),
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
        variant_http: GenomicsHTTPClient | None = None,
        structure_http: Any | None = None,
    ) -> None:
        self.http = http
        self.identity_http = identity_http
        self.mirna_http = mirna_http
        self._variant_http = variant_http
        self._variant_http_lock = threading.Lock()
        # agent 6's StructureHttp (UniProt), needed only for legacy protein names; typed Any because this piece
        # may not import bioagents.structure (contract 17.3 import list).
        self.structure_http = structure_http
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

    def variant_http(self) -> GenomicsHTTPClient:
        """Agent 7's normaliser client (its own host allow-list), built on first use when none was given."""
        with self._variant_http_lock:
            if self._variant_http is None:
                self._variant_http = variant_http_client(self.settings or Settings())
            return self._variant_http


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
            "The CDS is translated in code and must equal Ensembl's protein, otherwise the request is refused. A "
            "transcript version other than the one Ensembl serves now (e.g. a GTEx version) is refused: pass the "
            "current version or the unversioned id."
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


VERSION_NOTE = (
    "GTEx annotates isoforms with the GENCODE release of its dataset, so its transcript versions are often older "
    "than the live Ensembl release; ensembl_current_id is the same stable id at the version Ensembl serves now "
    "(null when the current release no longer lists it). Sequences may differ between versions. Pass "
    "ensembl_current_id, or the unversioned id, to the other transcript tools; an older version is refused there. "
    "protein_length_aa is Ensembl's translation length of that current version (null for non-coding or when the "
    "current release no longer lists it); GTEx's older version may encode a different length. The length can be "
    "compared with the lengths behind literature isoform names, but no tool assigns such a name."
)


def _current_ensembl_ids(
    context: _Context, ctx: ToolContext, identity: GeneIdentity
) -> tuple[dict[str, Transcript] | None, str]:
    """Stable id -> the gene's current Ensembl transcript, or (None, why it is unavailable)."""
    try:
        version = _gene_model_version(context)  # points the release-keyed cache at the live release first
        with context.timed(ctx, "tool", "ensembl_lookup_gene", {"ensembl_id": identity.ensembl_id}):
            transcripts = list_transcripts(context.http, identity)
    except (TranscriptError, LLMError, ValueError) as exc:
        logger.warning("current Ensembl transcript ids unavailable (%s)", type(exc).__name__)
        return None, f"current Ensembl ids unavailable ({type(exc).__name__}); GTEx ids are shown as GTEx gives them"
    return {t.transcript_id: t for t in transcripts}, version


def _current_transcript(current: dict[str, Transcript] | None, gtex_id: str | None) -> Transcript | None:
    """The current Ensembl transcript with a GTEx isoform's stable id (None when unknown or no longer listed)."""
    if current is None or not gtex_id:
        return None
    return current.get(gtex_id.split(".", 1)[0])


def _current_id(current: dict[str, Transcript] | None, gtex_id: str | None) -> str | None:
    """The current Ensembl id for a GTEx isoform id (None when unknown or no longer listed)."""
    transcript = _current_transcript(current, gtex_id)
    return f"{transcript.transcript_id}.{transcript.version}" if transcript is not None else None


def _protein_length(current: dict[str, Transcript] | None, gtex_id: str | None) -> int | None:
    """Ensembl's translation length of the current version of a GTEx isoform (None: non-coding or not listed)."""
    transcript = _current_transcript(current, gtex_id)
    return transcript.protein_length_aa if transcript is not None else None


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
        current, current_status = _current_ensembl_ids(context, ctx, identity)
        output = _status_output(
            "ok", _isoform_message(identity, usage),
            hgnc_id=identity.hgnc_id, symbol=identity.symbol, gtex_symbol=usage.gtex_symbol,
            dataset_id=usage.dataset_id, gencode_version=usage.gencode_version, gencode_id=usage.gencode_id,
            n_isoforms=len(usage.transcripts), n_tissues=len(usage.tissues), missing_cells=usage.missing_cells,
            mane=_mane_in_gtex(context, identity, usage),
            brain_switch=usage.brain_switch.model_dump() if usage.brain_switch else None,
            donors=usage.donors, note=ISOFORM_NOTE, statistics_note=ISOFORM_STATS_NOTE,
            version_note=VERSION_NOTE,
            ensembl_ids=({"status": "ok", "gene_model_version": current_status} if current is not None
                         else {"status": "error", "message": current_status}),
            attribution=usage.attribution,
        )
        _common_tail(output, DATABASE_TIER, provenance, **tail)
        dominant = [{"tissue": v.tissue, "brain": v.brain, "dominant": v.dominant,
                     "dominant_ensembl_current_id": _current_id(current, v.dominant),
                     "dominant_fraction": v.dominant_fraction, "total_median_tpm": v.total_median_tpm,
                     **({"tied": v.tied} if v.tied else {})} for v in usage.per_tissue]
        _fit(output, "dominant_by_tissue", dominant)
        isoforms = [{**item.model_dump(), "ensembl_current_id": _current_id(current, item.transcript_id),
                     "protein_length_aa": _protein_length(current, item.transcript_id),
                     "statistics_tier": PREDICTION_TIER} for item in usage.per_isoform]
        return _fit(output, "isoforms", isoforms[: args.max_isoforms])

    return Tool(
        name="isoform_usage_gtex",
        description=(
            "Isoform usage of a gene (by HGNC id) across GTEx tissues from median transcript TPM: the dominant "
            "isoform per tissue with its fraction, tau and Shannon entropy per isoform, and whether the dominant "
            "isoform differs between brain and other tissues. Healthy post-mortem donors; descriptive, no p-values. "
            "GTEx isoform versions are older than Ensembl's: each isoform also carries ensembl_current_id, the id "
            "to pass to the other transcript tools, and protein_length_aa (Ensembl translation length of that "
            "current version, null if non-coding or unknown) for relating an isoform to literature names by length."
        ),
        input_model=IsoformUsageInput,
        fn=run,
        timeout_s=300.0,
    )


# ---------------------------------------------------------------- piece 5.9 (contract 17.3): inputs

GtexDataset = Literal["gtex_v8", "gtex_v10", "gtex_v11"]
# Same allowed characters as agent 7's VariantInput (variants/tools.py, not importable here); the normaliser
# re-checks the text itself.
_VARIANT_TEXT_PATTERN = r"^[\w .:()\[\]>*+\-=/?;,ε]+$"
_URL_SCHEME_RE = re.compile(r"(?i)^(?:https?|s?ftp|file|data|javascript|mailto|gopher|ldap|smb|ssh)\s*:")


class TissueRankingInput(BaseModel):
    """Arguments the model may pass to tissue_expression_ranking (all required: contract 15.13)."""

    model_config = ConfigDict(extra="forbid", strict=True)

    hgnc_id: str = Field(pattern=HGNC_ID_PATTERN, description="HGNC gene id, e.g. HGNC:620.")
    dataset_id: GtexDataset = Field(description='GTEx release; use "gtex_v10" by default.')


class MapVariantInput(BaseModel):
    """Arguments the model may pass to map_variant_to_isoforms (all required: contract 15.13)."""

    model_config = ConfigDict(extra="forbid", strict=True)

    variant: str = Field(
        min_length=1, max_length=200, pattern=_VARIANT_TEXT_PATTERN,
        description=(
            "The variant: versioned HGVS (NM_005910.6:c.902C>T, NC_000021.9:g.25891784C>T), an rsID, a GRCh38 "
            "position (21-25891784-C-T) or a legacy protein name (P301L, with numbering legacy_protein)."
        ),
    )
    hgnc_id: str = Field(
        pattern=HGNC_ID_PATTERN,
        description="HGNC id of the gene whose isoforms are mapped, e.g. HGNC:6893; the variant must lie in it.",
    )
    numbering: Literal["hgvs", "legacy_protein", "rsid", "genomic"] = Field(
        description=(
            'How the variant is written; use "hgvs" by default. "legacy_protein" names (P301L, N370S) are checked '
            "against UniProt canonical numbering first and stop on a mismatch."
        ),
    )
    dataset_id: GtexDataset = Field(description='GTEx release for isoform usage; use "gtex_v10" by default.')
    max_isoforms: int = Field(ge=1, le=200, description="At most this many transcripts are listed; use 100 by default.")

    @model_validator(mode="after")
    def _consistent(self) -> MapVariantInput:
        if not self.variant.strip():
            raise ValueError("variant must not be blank")
        if "//" in self.variant or _URL_SCHEME_RE.match(self.variant.strip()):
            raise ValueError("variant must be a variant description, never a URL or a path")
        if self.numbering == "rsid" and not self.variant.strip().lower().startswith("rs"):
            raise ValueError("numbering='rsid' needs an rsID such as rs63750264")
        return self


# ---------------------------------------------------------------- tissue_expression_ranking

RANKING_NOTE = (
    "Descriptive only: GTEx publishes medians from healthy post-mortem donors, so no p-value is computed and "
    "nothing here is evidence about a disease. A median of 0 TPM is what GTEx reports for that tissue, not a "
    "statement that the gene is absent there."
)
RANKING_FIELD_TIERS = {
    "median_tpm": DATABASE_TIER,
    "dominant_isoform": DATABASE_TIER,
    "dominant_fraction": DATABASE_TIER,
    "rank": PREDICTION_TIER,
    "fraction_of_top": PREDICTION_TIER,
    "ranking_statistics": PREDICTION_TIER,
}


def _symbol_note(identity: GeneIdentity, gtex_symbol: str) -> str | None:
    """A note when GTEx names the gene differently from HGNC (the GBA vs GBA1 trap)."""
    if gtex_symbol and gtex_symbol.upper() != identity.symbol.upper():
        return (
            f"GTEx calls this gene {_ext(gtex_symbol)}; the HGNC approved symbol is {_ext(identity.symbol)}. The "
            "lookup used the Ensembl gene id, so the name difference does not affect the values."
        )
    return None


def _gtex_isoforms_or_status(
    context: _Context, ctx: ToolContext, gencode_id: str, dataset_id: str
) -> tuple[IsoformUsage | None, dict[str, Any]]:
    """15.4's isoform usage, or None with a status block; a failure here never hides the gene-level result."""
    try:
        with context.timed(ctx, "tool", "gtex_isoform_usage", {"gencode_id": gencode_id, "dataset_id": dataset_id}):
            usage = isoform_usage(context.http, gencode_id, dataset_id)
    except (LLMError, ValueError) as exc:  # GTEx unreachable or an unreadable answer
        logger.warning("GTEx isoform usage failed (%s)", type(exc).__name__)
        detail = " ".join(str(exc).split())[:MAX_ERROR_DETAIL]
        return None, {"status": "error", "message": f"GTEx isoform lookup failed ({type(exc).__name__}: "
                                                    f"{_ext(detail)}); nothing is concluded about isoforms."}
    if not usage.found:
        return usage, {"status": "not_found", "message": f"GTEx {dataset_id} lists no transcript medians for "
                                                         f"{gencode_id}. {NOT_FOUND_NOTE}"}
    return usage, {"status": "ok", "n_isoforms": len(usage.transcripts), "n_tissues": len(usage.tissues)}


def _gtex_gene(
    context: _Context, ctx: ToolContext, identity: GeneIdentity, dataset_id: str
) -> tuple[str | None, dict[str, Any] | None]:
    """The dataset's versioned GENCODE id of the gene, or (None, a not_found/error output)."""
    try:
        with context.timed(ctx, "tool", "gtex_gencode_id", {"ensembl_id": identity.ensembl_id, "dataset_id": dataset_id}):
            gencode_id = gtex_gencode_id(context.http, identity.ensembl_id, dataset_id)
    except (LLMError, ValueError) as exc:
        return None, _error_output(exc)
    if gencode_id is None:
        return None, _status_output(
            "not_found",
            f"GTEx {dataset_id} (GENCODE {gtex_dataset_gencode_version(dataset_id)}) does not list "
            f"{_ext(identity.ensembl_id)} ({_ext(identity.symbol)}). {NOT_FOUND_NOTE}",
        )
    return gencode_id, None


def _ranking_message(identity: GeneIdentity, ranking: TissueRanking) -> str:
    """The summary sentence: the highest tissue and the best-ranked brain tissue."""
    top = ranking.tissues[0]
    message = (
        f"GTEx {_ext(ranking.dataset_id)} lists a median expression of {_ext(identity.symbol)} for "
        f"{len(ranking.tissues)} tissues (healthy post-mortem donors; descriptive, no p-values). Highest median: "
        f"{_ext(top.tissue)} ({top.median_tpm:.4g} TPM)."  # 4 significant figures, as every displayed float
    )
    if ranking.brain_ranks:
        tissue, rank = min(ranking.brain_ranks.items(), key=lambda kv: (kv[1], kv[0]))
        message += (
            f" Best-ranked brain tissue: {_ext(tissue)}, computed rank {rank} of {len(ranking.tissues)}; "
            f"{len(ranking.brain_ranks)} brain tissues listed."
        )
    return message


def _ranked_row(row: Any, current: dict[str, Transcript] | None) -> dict[str, Any]:
    """One ranked tissue as output, with the dominant isoform's current Ensembl id, that current version's protein
    length, and whether GTEx's version differs from it (None: no current transcript or no version; no empty tie
    list)."""
    out = row.model_dump()
    current_id = _current_id(current, row.dominant_isoform)
    out["dominant_ensembl_current_id"] = current_id
    out["dominant_protein_length_aa"] = _protein_length(current, row.dominant_isoform)
    out["dominant_version_differs"] = versions_differ(current_id, row.dominant_isoform) if current_id else None
    if not out.get("dominant_tied"):
        out.pop("dominant_tied", None)
    return out


def make_tissue_ranking_tool(context: _Context) -> Tool:
    """Build `tissue_expression_ranking`: GTEx tissues ranked by median gene TPM, with each dominant isoform."""

    def run(args: BaseModel, ctx: ToolContext) -> dict[str, Any]:
        assert isinstance(args, TissueRankingInput)
        params: dict[str, Any] = {"hgnc_id": args.hgnc_id, "dataset_id": args.dataset_id}
        tail = {"licence": GTEX_LICENCE, "commercial_use_ok": GTEX_COMMERCIAL_USE_OK}
        identity, refusal = _gene_or_output(context, args.hgnc_id)
        if identity is None:
            return _common_tail(refusal or {}, DATABASE_TIER, context.provenance("HGNC", params, None), **tail)
        provenance = context.provenance(f"GTEx Portal API v2 ({args.dataset_id})", params, args.dataset_id)
        if not identity.ensembl_id:
            output = _status_output("refused", f"HGNC lists no Ensembl gene id for {_ext(identity.hgnc_id)}")
            return _common_tail(output, DATABASE_TIER, provenance, **tail)
        gencode_id, refusal = _gtex_gene(context, ctx, identity, args.dataset_id)
        if gencode_id is None:
            return _common_tail(refusal or {}, DATABASE_TIER, provenance, **tail)
        provenance["parameters"]["gencode_id"] = gencode_id
        try:
            with context.timed(ctx, "tool", "gtex_median_gene_expression", {"gencode_id": gencode_id}):
                expression = median_gene_expression(context.http, gencode_id, dataset_id=args.dataset_id)
        except (LLMError, ValueError) as exc:
            return _common_tail(_error_output(exc), DATABASE_TIER, provenance, **tail)
        if not expression.found:
            output = _status_output(
                "not_found", f"GTEx {args.dataset_id} lists no median for {_ext(gencode_id)}. {NOT_FOUND_NOTE}"
            )
            return _common_tail(output, DATABASE_TIER, provenance, **tail)
        usage, isoform_status = _gtex_isoforms_or_status(context, ctx, gencode_id, args.dataset_id)
        ranking = rank_tissues(expression, usage)
        current, current_status = (_current_ensembl_ids(context, ctx, identity) if ranking.isoforms_found
                                   else (None, "no GTEx isoform data, so no ids to map"))
        note = _symbol_note(identity, ranking.gtex_symbol)
        output = _status_output(
            "ok", _ranking_message(identity, ranking),
            hgnc_id=identity.hgnc_id, symbol=identity.symbol, gtex_symbol=ranking.gtex_symbol,
            **({"symbol_note": note} if note else {}),
            dataset_id=ranking.dataset_id, gencode_version=ranking.gencode_version, gencode_id=ranking.gencode_id,
            n_tissues=len(ranking.tissues), unit="TPM (GTEx median per tissue)",
            donors=GTEX_DONOR_NOTE, note=RANKING_NOTE, field_tiers=RANKING_FIELD_TIERS,
            ranking_statistics={
                "tau": ranking.tau, "brain_ranks": ranking.brain_ranks, "method": RANKING_METHOD,
                "tier": PREDICTION_TIER, "derived_from": DERIVED_FROM,
            },
            dominant_isoforms={**isoform_status, "source": "GTEx median transcript TPM (contract 15.4)",
                               "tissues_without_isoform_data": ranking.tissues_without_isoform_data[:20],
                               "ensembl_ids": ({"status": "ok", "gene_model_version": current_status}
                                               if current is not None else {"status": "unavailable",
                                                                            "message": current_status}),
                               "version_note": VERSION_NOTE},
            attribution=expression.attribution,
        )
        _common_tail(output, DATABASE_TIER, provenance, **tail)
        return _fit(output, "tissues", [_ranked_row(row, current) for row in ranking.tissues])

    return Tool(
        name="tissue_expression_ranking",
        description=(
            "Rank GTEx tissues by a gene's median expression (gene-level median TPM, by HGNC id), highest first, "
            "with the dominant isoform per tissue from GTEx transcript medians, its current Ensembl id and "
            "dominant_protein_length_aa (translation length of the current Ensembl version, null if non-coding or "
            "unknown) for relating it to literature names by length; dominant_version_differs true means GTEx "
            "measured an older version, which may encode a different length. Medians are database facts; ranks, fraction of the top tissue and tau are "
            "computed. Healthy post-mortem donors; descriptive, no p-values."
        ),
        input_model=TissueRankingInput,
        fn=run,
        timeout_s=300.0,
    )


# ---------------------------------------------------------------- map_variant_to_isoforms

_SERVICE_LICENCE_KEYS = {SERVICE_CLINGEN: "clingen", SERVICE_VV: "variantvalidator", SERVICE_MUTALYZER: "mutalyzer"}
# Round 1's Ensembl licence (models.ENSEMBL_LICENCE), which also covers VEP on the same REST server.
ENSEMBL_VEP_LICENCE = f"{ENSEMBL_LICENCE}, including VEP REST"
MAP_SOURCE = (
    f"{SERVICE_CLINGEN} + {SERVICE_VV} (tie-break {SERVICE_MUTALYZER}); Ensembl VEP REST, all transcripts; "
    f"{ENSEMBL_SOURCE} gene lookup; GTEx Portal API v2"
)
HIT_DEFINITION = (
    "hit = the variant falls in an exon of the transcript (VEP gives an exon number) or at its canonical splice "
    "donor/acceptor site; intron, upstream, downstream and 'outside' (not reported by VEP: the variant does not "
    "fall in that transcript) are not hits."
)
MAP_NOTE = (
    "Consequences are Ensembl VEP's reading of the gene model: 'falls in' says where the variant lies and 'is "
    "predicted to change' what VEP predicts for the protein; neither is a statement about disease. Predictor "
    "scores (AlphaMissense, CADD, SpliceAI) are not requested here; use agent 7's tools."
)
TISSUE_USE_NOTE = (
    "GTEx isoform fractions are ratios of tissue medians, healthy post-mortem donors (descriptive, no p-values). A "
    "tissue 'mainly uses' its dominant isoform (a GTEx fact). hit_fraction, not_hit_fraction, unmatched_fraction: "
    "our sums of fractions (computational_prediction). Unmatched: no transcript with that stable id in the current "
    "Ensembl release. version_differs: GTEx measured another version; exon_model_identical true: GTEx's exon model "
    "of it equals the current one (chromosome, strand, every exon start/end); variant_exon_identical true: the "
    "variant lies in an exon identical in both, or outside every exon of both. Either way dominant_hit is stated; "
    "otherwise it is null. Coding consequences use the current model only. protein_length_aa: Ensembl length of the current "
    "version (null: non-coding or unknown); no tool assigns literature isoform names."
)
MAP_FIELD_TIERS = {
    "isoforms": DATABASE_TIER,
    "tissue_summary": DATABASE_TIER,
    "tissue_usage.dominant": DATABASE_TIER,
    "tissue_usage.dominant_fraction": DATABASE_TIER,
    "tissue_usage.hit_fraction": PREDICTION_TIER,
    "tissue_usage.not_hit_fraction": PREDICTION_TIER,
    "tissue_usage.unmatched_fraction": PREDICTION_TIER,
}
MAX_LISTED = 20
MAX_TRANSCRIPTS_HIT = 60  # transcripts_hit is cut here, and transcripts_hit_truncated says so


def _map_licence(args: MapVariantInput, services: list[str] | None = None) -> Licence:
    """Normalisers (agent 7's licence table) + Ensembl/VEP (round 1's) + GTEx; commercial only if all allow."""
    keys = [_SERVICE_LICENCE_KEYS[s] for s in services or [SERVICE_CLINGEN, SERVICE_VV] if s in _SERVICE_LICENCE_KEYS]
    if args.numbering == "rsid":
        keys.append("dbsnp")
    if args.numbering == "legacy_protein":
        keys.append("uniprot")
    normalisers = combined_licence(*dict.fromkeys(keys))
    return Licence(
        licence=f"{normalisers.licence}; {ENSEMBL_VEP_LICENCE}; {GTEX_LICENCE}",
        commercial_use_ok=normalisers.commercial_use_ok and COMMERCIAL_USE_OK and GTEX_COMMERCIAL_USE_OK,
    )


def _clip_text(value: Any, limit: int = 300) -> str:
    """External text shortened before it is echoed."""
    text = " ".join(str(value).split())
    return text if len(text) <= limit else text[: limit - 3] + "..."


def _variant_refusal_output(exc: VariantRefusal) -> dict[str, Any]:
    """A normaliser refusal as this tool's result: the reason first, candidate frames when the guard stopped it."""
    status = "refused" if exc.status in {"disagree", "not_queryable"} else exc.status
    output = _status_output(status, detail=_clip_text(exc.message, 1_200), refusal_kind=exc.status)
    if exc.candidate_frames:
        output["candidate_frames"] = [_clip_text(f) for f in exc.candidate_frames[:12]]
    return output


def _normalised_view(variant: NormalisedVariant) -> dict[str, Any]:
    """What the model sees of the normalised variant."""
    return {
        "hgvs_g": variant.hgvs_g, "hgvs_c": variant.hgvs_c, "hgvs_p": variant.hgvs_p, "transcript": variant.transcript,
        "build": "GRCh38", "agreement": variant.agreement, "services": variant.services,
        "clingen_ca_id": variant.clingen_ca_id, "gene_hgnc_id": variant.gene_hgnc_id,
        "warnings": [_clip_text(w) for w in variant.warnings[:10]],
    }


def _normalise_for_map(
    context: _Context, ctx: ToolContext, args: MapVariantInput
) -> tuple[NormalisedVariant | None, dict[str, Any] | None]:
    """Agent 7's two-service normaliser; (None, a refusal/not_found/error output) when it cannot be used."""
    try:
        query = VariantQuery(text=args.variant.strip(), gene=args.hgnc_id, numbering=args.numbering)
        with context.timed(ctx, "tool", "normalise_variant", {"variant": args.variant, "numbering": args.numbering}):
            variant = normalise_variant(context.variant_http(), query, structure_http=context.structure_http)
        if variant is not None:
            require_agreement(variant)  # a disagreement is refused with both readings
    except VariantRefusal as exc:
        return None, _variant_refusal_output(exc)
    except (LLMError, ValueError) as exc:
        return None, _error_output(exc)
    if variant is None:
        return None, _status_output(
            "not_found",
            "The variant could not be resolved (not in dbSNP, gene not in HGNC, or no registered allele for that "
            "protein change). Not found here says nothing about the variant itself.",
        )
    return variant, None


def _isoform_row(hit: IsoformHit) -> dict[str, Any]:
    """One transcript row as output, compact so a 50-transcript gene fits the budget.

    False flags, empty lists and the transcript/protein prefix of the HGVS (the row already names the transcript)
    are dropped; rows the variant does not fall in keep only id, biotype, location and the GTEx id.
    """
    out: dict[str, Any] = {"transcript_id": hit.transcript_id, "hit": hit.hit, "location": hit.location,
                           "biotype": hit.biotype}
    if hit.is_mane_select:
        out["mane_select"] = True
    out["protein_length_aa"] = hit.protein_length_aa
    if hit.hit:
        # Positions are inside hgvsc/hgvsp; "changed" is implied by an hgvsp that does not end in "=".
        out.update(consequence_terms=hit.consequence_terms, exon=hit.exon, intron=hit.intron,
                   hgvsc=_short_hgvs(hit.hgvsc), hgvsp=_short_hgvs(hit.hgvsp),
                   protein_change="unchanged" if hit.protein_change == "unchanged" else None)
    elif hit.intron:
        out["intron"] = hit.intron
    if hit.gtex_transcript_id:
        out["gtex_transcript_id"] = hit.gtex_transcript_id
        if hit.version_differs:
            out["version_differs"] = True
            if hit.exon_model_identical:  # a difference or no comparison is summarised in gtex_exon_models
                out["exon_model_identical"] = True
            elif hit.variant_exon_identical:
                out["variant_exon_identical"] = True  # what differs is named once, in tissue_version_note
    out = {k: v for k, v in out.items() if v is not None and v != []}
    if "protein_length_aa" not in out:
        out["protein_length_aa"] = None  # stated explicitly: null means non-coding or unknown (contract 17.8)
    return out


def _short_hgvs(hgvs: str | None) -> str | None:
    """`ENST...:c.902C>T` -> `c.902C>T` (the row already names the transcript and its protein)."""
    return hgvs.split(":", 1)[-1] if hgvs else None


def _isoform_line(hit: IsoformHit) -> str:
    """A transcript GTEx does not list, as one short line: id, location and, for a hit, exon and HGVS.

    Rows GTEx lists normally go to `_isoform_row`; one that lands here past max_isoforms names a version change.
    """
    parts = [hit.transcript_id, hit.location, hit.biotype]
    if hit.protein_length_aa is not None:
        parts.append(f"{hit.protein_length_aa} aa")
    if hit.hit:
        parts += [f"exon {hit.exon}" if hit.exon else "", _short_hgvs(hit.hgvsc) or "", _short_hgvs(hit.hgvsp) or ""]
    elif hit.intron:
        parts.append(f"intron {hit.intron}")
    if hit.version_differs:
        same = (" (exon model identical)" if hit.exon_model_identical else
                " (variant exon identical)" if hit.variant_exon_identical else "")
        parts.append(f"(GTEx version {hit.gtex_transcript_id} differs{same})")
    return " ".join(p for p in parts if p)


def _row_priority(hit: IsoformHit) -> tuple[bool, bool, bool, str]:
    """MANE Select first, then hits, then the rest (applied within GTEx-listed rows and within the other lines)."""
    return (not hit.is_mane_select, not hit.hit, hit.location == "outside", hit.transcript_id)


def _tissue_row(use: Any) -> dict[str, Any]:
    """One tissue of the join, compact (the brain flag is in the GTEx tissue id; a zero unmatched share is dropped).

    The version flags appear only when set; the per-tissue note is stated once as `tissue_version_note` instead,
    so all 54 GTEx tissues still fit the budget.
    """
    out = {"tissue": use.tissue, "dominant": use.dominant, "dominant_hit": use.dominant_hit,
           "dominant_fraction": use.dominant_fraction, "hit_fraction": use.hit_fraction,
           "not_hit_fraction": use.not_hit_fraction, "total_median_tpm": use.total_median_tpm}
    if use.unmatched_fraction:
        out["unmatched_fraction"] = use.unmatched_fraction
    # The dominant isoform's protein length is on its row in `isoforms`; repeating it per tissue would push rows
    # out of the output budget.
    if use.dominant_version_differs:
        out["dominant_version_differs"] = True
        if use.dominant_exon_model_identical:  # only when set; a difference is stated once in tissue_version_note
            out["dominant_exon_model_identical"] = True
    return out


def _listed(ids: list[str]) -> str:
    """Distinct ids, sorted, at most MAX_LISTED of them."""
    measured = sorted(set(ids))
    return ", ".join(measured[:MAX_LISTED]) + (", ..." if len(measured) > MAX_LISTED else "")


def _tissue_version_note(mapping: VariantIsoformMap) -> str | None:
    """One plain statement for every tissue whose dominant isoform's versions differ (or cannot be compared)."""
    bridged = [t for t in mapping.tissues if t.dominant_version_differs and t.dominant_exon_model_identical]
    at_variant = [t for t in mapping.tissues if t.dominant_version_differs and not t.dominant_exon_model_identical
                  and t.dominant_variant_exon_identical]
    differ = [t for t in mapping.tissues if t.dominant_version_differs and t.dominant_hit is None]
    unknown = [t for t in mapping.tissues if t.note and not t.dominant_version_differs]
    parts: list[str] = []
    if bridged:
        parts.append(
            f"In {len(bridged)} tissues GTEx measured an older version of the dominant isoform "
            f"({_listed([str(t.dominant) for t in bridged])}) whose exon model is identical to Ensembl's current one, "
            "so dominant_hit is stated there."
        )
    if at_variant:
        by_gtex = {r.gtex_transcript_id: r for r in mapping.isoforms if r.gtex_transcript_id}
        dominants = sorted({str(t.dominant) for t in at_variant})[:MAX_LISTED]
        what = "; ".join(f"{d}: {by_gtex[d].exon_model_difference or 'not identical'}" for d in dominants if d in by_gtex)
        parts.append(
            f"In {len(at_variant)} tissues GTEx measured an older version of the dominant isoform whose exon model "
            f"differs ({what}), but the variant lies in an identical exon of both models (or outside every exon of "
            "both), so dominant_hit is stated there; coding consequences come from the current model only."
        )
    if differ:
        compared = [t for t in differ if t.dominant_exon_model_identical is False]
        if not compared:  # nothing was compared: the 17.3 sentence, unchanged
            why = "The exon model may differ"
        elif len(compared) == len(differ) and all(t.dominant_variant_exon_identical is False for t in differ):
            why = "GTEx's exon model of that version differs from the current one at the variant"
        else:
            why = "The exon model differs or could not be compared (see gtex_exon_models)"
        parts.append(
            f"The versions differ for the dominant isoform in {len(differ)} tissues: GTEx measured "
            f"{_listed([str(t.dominant) for t in differ])}, a different version from the one Ensembl serves now. "
            f"{why}, so dominant_hit is null there and whether the variant falls in the isoform GTEx measured is "
            "not stated."
        )
    if unknown:
        parts.append(f"In {len(unknown)} tissues the dominant isoform's versions cannot be compared, so dominant_hit "
                     "is null there.")
    return " ".join(parts) or None


def _tissue_summary(mapping: VariantIsoformMap) -> dict[str, Any]:
    """Which tissues' dominant isoform the variant falls in, does not fall in, or cannot be matched.

    The first four groups partition the tissues. `dominant_version_differs` is a subset of `dominant_unmatched`:
    the dominant isoform has a current Ensembl transcript, but GTEx measured a different version of it whose exon
    model is not shown identical. `dominant_exon_model_identical` is a subset of `dominant_hit` + `dominant_not_hit`:
    the versions differ but GTEx's exon model of its version equals Ensembl's current one (contract 17.8).
    `dominant_variant_exon_identical` is likewise a subset: the full models differ but agree at the variant.
    """
    groups: dict[str, list[str]] = {"dominant_hit": [], "dominant_not_hit": [], "dominant_unmatched": [],
                                    "no_dominant": [], "dominant_version_differs": [],
                                    "dominant_exon_model_identical": [], "dominant_variant_exon_identical": []}
    for use in mapping.tissues:
        if use.dominant is None:
            groups["no_dominant"].append(use.tissue)
        elif use.dominant_hit is None:
            groups["dominant_unmatched"].append(use.tissue)
            if use.dominant_version_differs:
                groups["dominant_version_differs"].append(use.tissue)
        else:
            groups["dominant_hit" if use.dominant_hit else "dominant_not_hit"].append(use.tissue)
            if use.dominant_version_differs and use.dominant_exon_model_identical:
                groups["dominant_exon_model_identical"].append(use.tissue)
            elif use.dominant_version_differs and use.dominant_variant_exon_identical:
                groups["dominant_variant_exon_identical"].append(use.tissue)
    counts = {f"n_tissues_{key}": len(names) for key, names in groups.items()}
    # Names are listed for the smaller groups; a group of more than MAX_LISTED is counted (tissue_usage has each).
    return counts | {f"tissues_{key}": names for key, names in groups.items() if len(names) <= MAX_LISTED
                     and (names or key not in _OPTIONAL_GROUPS)}


_OPTIONAL_GROUPS = frozenset({"dominant_exon_model_identical", "dominant_variant_exon_identical"})


def _map_message(identity: GeneIdentity, variant: NormalisedVariant, mapping: VariantIsoformMap,
                 summary: dict[str, Any], dataset_id: str, gtex_ok: bool) -> str:
    """The summary sentence of a mapping result."""
    hits = [r for r in mapping.isoforms if r.hit]
    changed = [r for r in hits if r.protein_change == "changed"]
    message = (
        f"{_ext(variant.hgvs_g)} falls in {len(hits)} of {len(mapping.isoforms)} Ensembl transcripts of "
        f"{_ext(identity.symbol)} (exon or canonical splice site); VEP predicts a protein change in "
        f"{len(changed)} of them."
    )
    if gtex_ok and mapping.tissues:
        message += (
            f" In GTEx {_ext(dataset_id)} (healthy post-mortem donors, descriptive), the dominant isoform is one the "
            f"variant falls in for {summary['n_tissues_dominant_hit']} of {len(mapping.tissues)} tissues and one it "
            f"does not fall in for {summary['n_tissues_dominant_not_hit']}."
        )
        if summary["n_tissues_dominant_exon_model_identical"]:
            message += (
                f" For {summary['n_tissues_dominant_exon_model_identical']} of those tissues GTEx measured an older "
                "version of the dominant isoform whose exon model is identical to the current one, so whether the "
                "variant falls in it is stated; coding consequences are from the current Ensembl model."
            )
        if summary["n_tissues_dominant_variant_exon_identical"]:
            message += (
                f" For {summary['n_tissues_dominant_variant_exon_identical']} of them GTEx measured an older version "
                "whose exon model differs elsewhere but is identical at the variant."
            )
        if summary["n_tissues_dominant_version_differs"]:
            message += (
                f" For {summary['n_tissues_dominant_version_differs']} tissues the versions differ between the "
                "dominant isoform GTEx measured and the one Ensembl serves now, so no hit is stated for them."
            )
    return message


def _gtex_usage_for_map(
    context: _Context, ctx: ToolContext, identity: GeneIdentity, dataset_id: str
) -> tuple[IsoformUsage | None, dict[str, Any]]:
    """GTEx isoform usage of the gene, or None with a status block (the isoform mapping still stands)."""
    gencode_id, refusal = _gtex_gene(context, ctx, identity, dataset_id)
    if gencode_id is None:
        block = refusal or {}
        return None, {"status": block.get("status", "error"), "message": block.get("message", "")}
    usage, status = _gtex_isoforms_or_status(context, ctx, gencode_id, dataset_id)
    return usage, {**status, "gencode_id": gencode_id}


def _ensembl_reads(
    context: _Context, ctx: ToolContext, identity: GeneIdentity, variant: NormalisedVariant
) -> tuple[str, dict[str, Any] | None, list[Transcript], dict[str, Any] | None]:
    """(gene model version, VEP's all-transcript answer, the gene's Ensembl transcripts, the raw gene record);
    raises on failure."""
    version = _gene_model_version(context)  # also points the release-keyed cache at the live release
    with context.timed(ctx, "tool", "vep_all_transcripts", {"hgvs_g": variant.hgvs_g}):
        vep = vep_all_transcripts(context.http, variant.hgvs_g)
    with context.timed(ctx, "tool", "ensembl_lookup_gene", {"ensembl_id": identity.ensembl_id}):
        transcripts, gene = list_transcripts_with_gene(context.http, identity)
    return version, vep, transcripts, gene


ExonModels = dict[str, ExonModel]


def _needs_exon_models(usage: IsoformUsage | None, transcripts: list[Transcript]) -> list[str]:
    """GTEx isoforms whose version differs from the current Ensembl one (only these need GTEx's exon model)."""
    if usage is None or not usage.found:
        return []
    current = {t.transcript_id: t.version for t in transcripts}
    differ: list[str] = []
    for gtex_id in usage.transcripts:
        stable, _, version = gtex_id.partition(".")
        if stable in current and version and version != str(current[stable]):
            differ.append(gtex_id)
    return differ


_ENSEMBL_RELEASE_RE = re.compile(r"Ensembl release (\d+)")


def _model_labels(gene_model_version: str, dataset_id: str) -> tuple[str, str]:
    """("GTEx v39", "Ensembl 116"): how the two exon models are named in a stated difference."""
    match = _ENSEMBL_RELEASE_RE.search(gene_model_version or "")
    return (f"GTEx {gtex_dataset_gencode_version(dataset_id)}",
            f"Ensembl {match.group(1)}" if match else "Ensembl now")


def _count_variant_exon_matches(exon_status: dict[str, Any], mapping: VariantIsoformMap) -> None:
    """Add to an `ok` exon-model status how many version-changed isoforms agree with the current model at the
    variant even though their full models differ (coordinator's amendment of 17.8)."""
    if exon_status.get("status") != "ok":
        return
    changed = [r for r in mapping.isoforms if r.version_differs and r.exon_model_identical is False]
    matched = [r.gtex_transcript_id for r in changed if r.variant_exon_identical]
    exon_status["message"] += (f" At the variant, {len(matched)} of the {len(changed)} that differ agree (same exon "
                               "containing it, or outside every exon of both).")


def _exon_models_for_map(
    context: _Context, ctx: ToolContext, gene: dict[str, Any] | None, usage: IsoformUsage | None,
    transcripts: list[Transcript], gencode_id: str | None, dataset_id: str,
) -> tuple[ExonModels | None, ExonModels | None, dict[str, Any]]:
    """(current Ensembl exon models, GTEx's exon models, a status block), contract 17.8. Fetched once per gene
    and only when a GTEx isoform's version differs; any failure leaves both comparisons unmade (no hit bridged)."""
    differ = _needs_exon_models(usage, transcripts)
    if not differ:
        return None, None, {"status": "not_needed",
                            "message": "No GTEx isoform version differs from the current Ensembl one."}
    if not gencode_id:
        return None, None, {"status": "unavailable",
                            "message": "No GTEx gene id, so GTEx's exon models were not read; no hit is stated "
                                       "across a version change."}
    gencode_version = gtex_dataset_gencode_version(dataset_id)
    try:
        with context.timed(ctx, "tool", "gtex_exon_models", {"gencode_id": gencode_id, "gencode_version": gencode_version}):
            gtex = gtex_exon_models(context.http, gencode_id, dataset_id)
    except (LLMError, ValueError) as exc:  # GTEx unreachable or an unreadable answer
        logger.warning("GTEx exon models unavailable (%s)", type(exc).__name__)
        detail = _ext(" ".join(str(exc).split())[:MAX_ERROR_DETAIL])
        return None, None, {"status": "error",
                            "message": f"GTEx's exon models could not be read ({type(exc).__name__}: {detail}); no "
                                       "hit is stated across a version change."}
    if not gtex:
        return None, None, {"status": "not_found",
                            "message": f"GTEx lists no exons for {_ext(gencode_id)} in GENCODE {gencode_version}; "
                                       "no hit is stated across a version change."}
    current = ensembl_exon_models(gene)
    versions = {t.transcript_id: f"{t.transcript_id}.{t.version}" for t in transcripts}
    outcome = {g: exon_models_identical(versions[g.split(".", 1)[0]], g, current, gtex) for g in differ}
    identical = [g for g, same in outcome.items() if same]
    different = [g for g, same in outcome.items() if same is False]
    return current, gtex, {
        "status": "ok",
        "message": f"GTEx {gencode_version} exon models of {len(identical) + len(different)} of {len(differ)} "
                   f"version-changed isoforms compared with Ensembl's current ones: {len(identical)} identical, "
                   f"{len(different)} different.",
        **({"identical": identical[:MAX_LISTED]} if identical else {}),
    }


def _map_ok_output(
    identity: GeneIdentity, variant: NormalisedVariant, mapping: VariantIsoformMap, gtex_status: dict[str, Any],
    args: MapVariantInput, version: str, exon_status: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """The status-first body of a successful mapping (rows are fitted afterwards)."""
    summary = _tissue_summary(mapping)
    gtex_ok = gtex_status.get("status") == "ok"
    hits = [r for r in mapping.isoforms if r.hit]
    return _status_output(
        "ok", _map_message(identity, variant, mapping, summary, args.dataset_id, gtex_ok),
        hgnc_id=identity.hgnc_id, symbol=identity.symbol, hgvs_g=variant.hgvs_g,
        variant=_normalised_view(variant),
        n_transcripts=len(mapping.isoforms), n_hit=len(hits),
        n_protein_changed=sum(1 for r in hits if r.protein_change == "changed"),
        transcripts_hit=[r.transcript_id for r in hits][:MAX_TRANSCRIPTS_HIT],
        transcripts_hit_truncated=len(hits) > MAX_TRANSCRIPTS_HIT,
        vep_most_severe=mapping.vep_most_severe, gene_model_version=version,
        hit_definition=HIT_DEFINITION, note=MAP_NOTE,
        tissue_summary=summary if gtex_ok else {},
        gtex={**gtex_status, "dataset_id": args.dataset_id, "donors": GTEX_DONOR_NOTE,
              "unmatched_isoforms": mapping.gtex_unmatched_isoforms[:MAX_LISTED],
              "n_unmatched_isoforms": len(mapping.gtex_unmatched_isoforms)},
        tissue_usage_note=TISSUE_USE_NOTE,
        tissue_version_note=_tissue_version_note(mapping) if gtex_ok else None,
        gtex_exon_models=exon_status if gtex_ok else None,
        other_genes_at_position=mapping.other_genes[:MAX_LISTED],
        n_other_genes_at_position=len(mapping.other_genes),
        vep_only_transcripts=mapping.vep_only_transcripts[:MAX_LISTED],
        n_vep_only_transcripts=len(mapping.vep_only_transcripts),
        field_tiers=MAP_FIELD_TIERS,
    )


def make_map_variant_tool(context: _Context) -> Tool:
    """Build `map_variant_to_isoforms`: where a variant falls in every transcript of its gene, joined with GTEx."""

    def run(args: BaseModel, ctx: ToolContext) -> dict[str, Any]:
        assert isinstance(args, MapVariantInput)
        params: dict[str, Any] = {"variant": _clip_text(args.variant, 200), "hgnc_id": args.hgnc_id,
                                  "numbering": args.numbering, "dataset_id": args.dataset_id,
                                  "max_isoforms": args.max_isoforms, "vep_options": VEP_ALL_TRANSCRIPTS_OPTIONS}
        licence = _map_licence(args)

        def finish(output: dict[str, Any], version: str | None) -> dict[str, Any]:
            return _common_tail(output, DATABASE_TIER, context.provenance(MAP_SOURCE, params, version),
                                licence=licence.licence, commercial_use_ok=licence.commercial_use_ok)

        identity, refusal = _gene_or_output(context, args.hgnc_id)
        if identity is None:
            return finish(refusal or {}, None)
        if not identity.ensembl_id:
            return finish(_status_output("refused", f"HGNC lists no Ensembl gene id for {_ext(identity.hgnc_id)}"), None)
        variant, refusal = _normalise_for_map(context, ctx, args)
        if variant is None:
            return finish(refusal or {}, None)
        licence = _map_licence(args, variant.services)
        view = _normalised_view(variant)
        if variant.gene_hgnc_id is not None and variant.gene_hgnc_id != identity.hgnc_id:
            return finish(_status_output(
                "refused",
                f"The normalised allele {_ext(variant.hgvs_g)} lies in {_ext(variant.gene_hgnc_id)}, not in "
                f"{_ext(identity.symbol)} ({_ext(identity.hgnc_id)}); its isoforms are not mapped.", variant=view,
            ), None)
        try:
            version, vep, transcripts, gene = _ensembl_reads(context, ctx, identity, variant)
        except (TranscriptError, LLMError, ValueError) as exc:  # Ensembl unreachable, HTML instead of JSON, ...
            return finish(_error_output(exc, variant=view), None)
        if vep is None or not transcripts:
            what = f"VEP returned no result for {_ext(variant.hgvs_g)}" if vep is None else (
                f"Ensembl lists no transcripts for {_ext(identity.ensembl_id)}")
            return finish(_status_output("not_found", f"{what}. {NOT_FOUND_NOTE}", variant=view), version)
        if vep.get("assembly_name") not in (None, "GRCh38"):
            return finish(_status_output(
                "refused", f"VEP answered on assembly {_ext(vep.get('assembly_name'))}, not GRCh38.", variant=view,
            ), version)
        usage, gtex_status = _gtex_usage_for_map(context, ctx, identity, args.dataset_id)
        params["gencode_id"] = gtex_status.get("gencode_id")
        current_exons, gtex_exons, exon_status = _exon_models_for_map(
            context, ctx, gene, usage, transcripts, gtex_status.get("gencode_id"), args.dataset_id)
        mapping = map_variant(vep, transcripts, identity.ensembl_id, usage, current_exons=current_exons,
                              gtex_exons=gtex_exons, labels=_model_labels(version, args.dataset_id))
        _count_variant_exon_matches(exon_status, mapping)
        output = finish(_map_ok_output(identity, variant, mapping, gtex_status, args, version, exon_status), version)
        # Budget order: the tissue join first, then full rows for the MANE Select and every GTEx-listed transcript
        # (the rows the join rests on, hit or not), then every other transcript as one short line.
        usage_rows = sorted((_tissue_row(t) for t in mapping.tissues),
                            key=lambda t: (-(t["hit_fraction"] or 0.0), t["tissue"]))
        _fit(output, "tissue_usage", usage_rows)
        ordered = sorted(mapping.isoforms, key=_row_priority)
        main = [r for r in ordered if r.gtex_transcript_id or r.is_mane_select][: args.max_isoforms]
        rest = [r for r in ordered if r not in main]
        if len(rest) + len(main) > args.max_isoforms:
            output["isoforms_beyond_max_isoforms"] = max(0, len(rest) + len(main) - args.max_isoforms)
        _fit(output, "isoforms", [_isoform_row(r) for r in main])
        return _fit(output, "other_transcripts", [_isoform_line(r) for r in rest[: max(0, args.max_isoforms - len(main))]])

    return Tool(
        name="map_variant_to_isoforms",
        description=(
            "Map one variant (normalised by agent 7's two-service normaliser; disagreements refused) onto every "
            "Ensembl transcript of its gene with VEP: per isoform whether the variant falls in it, the consequence "
            "terms, exon/intron/UTR position and any predicted protein change; joined with GTEx isoform usage to "
            "show which tissues mainly use the isoforms it falls in and which mainly use isoforms it does not. "
            "Each transcript carries protein_length_aa (Ensembl translation length, null if non-coding or unknown) for "
            "relating it to literature isoform names by length; when GTEx measured an older version, "
            "exon_model_identical / variant_exon_identical say whether GTEx's exon model equals the current one, "
            "in full or at the variant. No predictor scores "
            "(agent 7's job)."
        ),
        input_model=MapVariantInput,
        fn=run,
        timeout_s=480.0,  # normalisation (up to three services), VEP, a ~30 s gene lookup and two GTEx reads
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
    variant_http: GenomicsHTTPClient | None = None,
    structure_http: Any | None = None,
) -> list[Tool]:
    """All transcript tools (round 1 and round 2), sharing one context and one lazily built background.

    `http` must be a client limited to this piece's hosts (`ensembl.make_transcripts_client`);
    `identity_http` is a client that can reach HGNC (for example the genomics client), used only to resolve
    an HGNC id through `genomics.ids.resolve_gene_identity`. `mirna_http` reaches ENCORI and miRBase
    (`mirna.make_mirna_client`, built here when not given; no request is made until a miRNA tool runs).
    miRBase and an owner-placed TargetScan file are cached under `background_dir`.

    `variant_http` is agent 7's normaliser client (`variants.normalise.variant_http_client`, built on first use of
    `map_variant_to_isoforms` when not given); `structure_http` is agent 6's UniProt client, needed only for legacy
    protein names (without it the normaliser refuses them, never guesses).

    `logger_factory(run_id)` MUST return that run's existing StepLogger (the one the agent loop logs to),
    never a new one: a second logger for the same run restarts step_index at 0, collides on
    (run_id, step_index) in PostgresSink and its steps are dropped. It is called at most once per run id.
    """
    context = _Context(
        http, identity_http, background_dir, settings=settings, logger_factory=logger_factory, now=now,
        mirna_http=mirna_http if mirna_http is not None else make_mirna_client(),
        variant_http=variant_http, structure_http=structure_http,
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
        make_tissue_ranking_tool(context),
        make_map_variant_tool(context),
    ]
