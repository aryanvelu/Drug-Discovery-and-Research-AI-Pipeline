"""Agent 5's statistics: QC, differential expression, correlation and combination (contract 13.2).

Everything here is deterministic code. The model picks a menu item and a few whitelisted settings; it never
supplies a URL, a path, a formula or code, and it can never confirm a group split.

The guards below are not advice to the model, they are enforced:

* **Confirmation gate.** Every statistics entry point takes a `GroupProposal` and refuses unless it is
  `confirmed` by a human and its `proposal_hash` and `data_hash` still match the metadata and the samples it
  is handed (`groups.reasons_not_usable` re-derives both). `confirm_proposal` lives in 13.1 and is wrapped by
  no tool.
* **Hard floor of 3 samples per group** (`groups.MIN_SAMPLES_PER_GROUP`); below 6 is "exploratory,
  underpowered"; the Mann-Whitney rank test needs 8 per group; from 20 per group the rank test is run
  alongside DESeq2, because DESeq2/edgeR inflate false positives in large cohorts (PMID 35292087).
* **Fixed contrast order.** Condition values are recoded to the tokens `case` and `control` and the contrast
  is always `["condition", "case", "control"]`, so a positive log2 fold change always means "higher in the
  case group".
* **Genomic inflation** lambda above 1.2 is flagged.
* **Cell composition.** Brain results carry the four marker ratios (RBFOX3 neurons, GFAP astrocytes, MBP
  oligodendrocytes, AIF1 microglia) with the wording "may reflect cell composition": neuron loss mimics
  differential expression.
* **Sex labels** are checked against XIST and Y-chromosome genes; a mismatch is reported, never corrected.
* **Outliers** are flagged and kept. Nothing is dropped silently.
* **Batch correction is display only** (`batch_centred_for_display`): its output is never used by a test.

Thresholds come from `research/02-genomics-mrna-singlecell.md` and are this project's proposals, not
published standards. Library facts checked against the installed versions on 2026-11-03: PyDESeq2 0.5.4
takes `counts` as samples x genes with a formulaic `design`, runs `DeseqDataSet.deseq2()` and
`DeseqStats(dds, contrast=[factor, test, reference]).summary()` filling `results_df`
(`baseMean, log2FoldChange, lfcSE, stat, pvalue, padj`); `statsmodels.stats.multitest.multipletests(
method="fdr_bh")` gives BH FDR.
"""
from __future__ import annotations

import gzip
import hashlib
import io
import json
import logging
import math
import re
import warnings
from collections.abc import Callable, Mapping, Sequence
from typing import Any, Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field
from scipy import stats as sp_stats
from statsmodels.stats.multitest import multipletests

from bioagents.genomics.cache import GenomicsHTTPClient, sha256_hex
from bioagents.genomics.gdc import FILES_URL, check_project_id, gdc_status
from bioagents.genomics.geo import (
    SEX_FIELD_HINTS,
    SampleRecord,
    SeriesDetail,
    SeriesSummary,
    check_accession,
    ncbi_counts_url,
    sample_fields,
    value_combinations,
)
from bioagents.genomics.groups import (
    MIN_SAMPLES_PER_GROUP,
    UNDERPOWERED_BELOW,
    GroupProposal,
    GroupRule,
    metadata_hash,
    propose_groups,
    reasons_not_usable,
)
from bioagents.genomics.ids import GeneIdentity

logger = logging.getLogger(__name__)

# --------------------------------------------------------------------------- thresholds (our proposals)

RANK_TEST_MIN_PER_GROUP = 8  # Mann-Whitney below this is not interpretable
RANK_ALONGSIDE_FROM = 20  # from here DESeq2 runs with the rank test beside it (PMID 35292087)
LAMBDA_FLAG = 1.2  # genomic inflation above this is flagged
MIN_CORRELATION_SAMPLES = 8
MIN_GENES_FOR_LAMBDA = 100  # lambda from a handful of genes means nothing
MIN_GENE_TOTAL_COUNT = 10  # a gene with fewer reads in total across all samples is not tested
MIN_GENES_TESTED = 10
OUTLIER_MADS = 3.0  # flagged, never dropped
MIN_TCGA_NORMALS = 5
MAX_GENES_REPORTED = 40
MAX_SAMPLES_REPORTED = 200
CORRELATION_SUBSAMPLE_ROWS = 5_000  # rows used for the sample-to-sample correlation in QC
COOKS_QUANTILE = 0.99  # DESeq2's Cook's-distance cutoff quantile

EVIDENCE_TIER = "computational_prediction"
DERIVED_FROM = "database"
TIER_NOTE = (
    "This number was computed by this pipeline from public data, so its evidence tier is "
    "computational_prediction derived from database sources. It is our own re-analysis: never present it as "
    "an established fact or as the source study's published result."
)
COMPOSITION_NOTE = (
    "Cell-type marker levels are reported beside every brain result because neuron loss mimics differential "
    "expression: a shift in these markers means the gene-level difference may reflect cell composition "
    "rather than regulation inside a cell type."
)
NOT_MEASURED_NOTE = (
    "A gene that is absent from the matrix - or, on a matrix keyed by NCBI GeneIDs, one whose GeneID could "
    "not be resolved - is not_measured in this dataset: that is a property of the "
    "platform or pipeline, never evidence that the gene is unexpressed or unchanged."
)
CONFIRMATION_FIX = (
    "Statistics run only on a group split that a human confirmed outside the agent, for exactly this "
    "metadata and these samples. Inspect the series, propose a split, and ask a human to confirm it. No tool "
    "can confirm one."
)

# Cell-composition markers for brain tissue (contract 13.2).
BRAIN_MARKERS: dict[str, str] = {
    "RBFOX3": "neurons (NeuN)",
    "GFAP": "astrocytes",
    "MBP": "oligodendrocytes / myelin",
    "AIF1": "microglia (Iba1)",
}
XIST_SYMBOL = "XIST"
# Y-chromosome genes with reliable expression in bulk tissue (our list, verified only as HGNC symbols).
Y_GENE_SYMBOLS: tuple[str, ...] = ("RPS4Y1", "DDX3Y", "EIF1AY", "KDM5D", "UTY", "USP9Y", "ZFY", "NLGN4Y")
SEX_MARKER_MIN_CPM = 1.0  # below this in both XIST and the Y genes the call is "uncertain"

BRAIN_TISSUE_HINTS: tuple[str, ...] = (
    "brain", "cortex", "cortical", "hippocamp", "nigra", "cerebell", "striat", "putamen", "caudate",
    "amygdala", "neuron", "glia", "spinal", "frontal", "temporal", "entorhinal", "prefrontal", "cns",
    "substantia", "white matter", "grey matter", "gray matter",
)

TCGA_TUMOUR_SAMPLE_TYPE = "Primary Tumor"
TCGA_NORMAL_SAMPLE_TYPE = "Solid Tissue Normal"
TCGA_SAMPLE_TYPE_FIELD = "sample_type"
TCGA_DEFAULT_PER_GROUP = 10  # each GDC STAR-counts file is ~4 MB; this is a laptop
TCGA_MAX_PER_GROUP = 20
GDC_DATA_URL = "https://api.gdc.cancer.gov/data"
GDC_COUNTS_COLUMN = "unstranded"
GDC_GENE_MODEL = "GENCODE v36 (GDC STAR - Counts)"

RowIdType = Literal["symbol", "ensembl", "entrez", "unknown"]
Scale = Literal["counts", "log", "linear", "unknown"]
GeneResolver = Callable[[str], GeneIdentity | None]

_ENSEMBL_RE = re.compile(r"^ENSG[0-9]{6,}(\.[0-9]+)?$", re.IGNORECASE)
_SAFE_NAME_RE = re.compile(r"[^0-9a-zA-Z]+")


# --------------------------------------------------------------------------- refusals


class StatisticsRefused(Exception):
    """A statistics tool refused to run; `reasons` says why and nothing was computed."""

    def __init__(self, reasons: Sequence[str], *, what_to_do: str = CONFIRMATION_FIX, dataset_id: str = "") -> None:
        self.reasons = [str(reason) for reason in reasons] or ["refused without a reason given"]
        self.what_to_do = what_to_do
        self.dataset_id = dataset_id
        super().__init__("; ".join(self.reasons))

    def as_dict(self) -> dict[str, Any]:
        """The refusal as tool output, with the status first so a truncated result still shows it."""
        return {
            "status": "refused",
            "computed": False,
            "refusal_reasons": self.reasons,
            "what_to_do": self.what_to_do,
            "dataset_id": self.dataset_id,
        }


def _refuse(*reasons: str, what_to_do: str = CONFIRMATION_FIX, dataset_id: str = "") -> None:
    """Raise StatisticsRefused with these reasons (used wherever a guard trips)."""
    raise StatisticsRefused(reasons, what_to_do=what_to_do, dataset_id=dataset_id)


# --------------------------------------------------------------------------- data models


class ComputedResult(BaseModel):
    """Shared tier fields: anything we compute is a computational_prediction derived from database sources."""

    evidence_tier: Literal["computational_prediction"] = EVIDENCE_TIER
    derived_from: Literal["database"] = DERIVED_FROM
    source_datasets: list[str] = Field(default_factory=list)
    tier_note: str = TIER_NOTE


class ExpressionMatrix(BaseModel):
    """A genes-by-samples expression matrix with where it came from and what scale it is on."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    dataset_id: str
    source: str
    frame: Any = Field(repr=False, exclude=True)  # pandas.DataFrame: rows = genes, columns = samples
    row_id_type: RowIdType = "unknown"
    scale: Scale = "unknown"
    data_hash: str = ""
    row_symbols: dict[str, str] = Field(default_factory=dict, repr=False)
    gene_model: str = ""
    notes: list[str] = Field(default_factory=list)

    @property
    def sample_ids(self) -> list[str]:
        """Column names, i.e. the sample identifiers this matrix carries."""
        return [str(column) for column in self.frame.columns]

    @property
    def n_rows(self) -> int:
        """How many genes (rows) the matrix holds."""
        return int(self.frame.shape[0])


class GroupAssignment(BaseModel):
    """Which samples are cases and which are controls, and where that split was confirmed."""

    case_label: str
    control_label: str
    samples: list[str]  # cases first, then controls: the order every test uses
    n_case: int
    covariates: dict[str, list[str]] = Field(default_factory=dict)  # field -> one value per sample
    origin: str = ""
    proposal_id: str = ""
    proposal_hash: str = ""
    data_hash: str = ""
    dataset_id: str = ""

    @property
    def case_samples(self) -> list[str]:
        """The case samples, in order."""
        return self.samples[: self.n_case]

    @property
    def control_samples(self) -> list[str]:
        """The control samples, in order."""
        return self.samples[self.n_case :]

    @property
    def n_control(self) -> int:
        """How many control samples."""
        return len(self.samples) - self.n_case

    @property
    def conditions(self) -> list[str]:
        """The fixed condition tokens, one per sample: `case` for cases, `control` for controls."""
        return ["case"] * self.n_case + ["control"] * self.n_control


class SampleQC(BaseModel):
    """One sample's quality numbers, with any flag it earned (flagged, never dropped)."""

    sample: str
    group: str
    library_size: float
    detected_rows: int
    correlation_to_median: float | None = None
    flags: list[str] = Field(default_factory=list)


class MarkerRatio(BaseModel):
    """A cell-type marker's level in each group: the composition check behind every brain result."""

    symbol: str
    cell_type: str
    row_id: str
    case_median: float
    control_median: float
    log2_ratio: float | None = None
    case_share: float | None = None
    control_share: float | None = None


class SexCheck(BaseModel):
    """What the metadata says about a sample's sex and what XIST and the Y genes say."""

    sample: str
    reported: str
    inferred: Literal["female", "male", "uncertain"]
    xist_level: float
    y_level: float
    agrees: bool | None = None


class BatchDisplay(BaseModel):
    """A display-only batch comparison. Never an input to a statistical test (contract 13.2)."""

    field: str
    levels: dict[str, int]
    pc1_variance_before: float | None = None
    pc1_variance_after: float | None = None
    display_only: bool = True
    note: str = (
        "Batch centring here is for display and QC only. It never feeds a test: a design confounded with "
        "batch is refused, not corrected."
    )


class QCReport(ComputedResult):
    """What the data looks like before any test: sizes, outliers, markers, sex check, batch display."""

    status: Literal["ok"] = "ok"
    computed: bool = True
    dataset_id: str
    case_label: str
    control_label: str
    n_case: int
    n_control: int
    scale: Scale
    row_id_type: RowIdType
    rows: int
    integer_counts: bool
    brain_tissue: bool = False
    composition_note: str = ""
    library_size_median: float = 0.0
    detected_rows_median: float = 0.0
    outliers: list[str] = Field(default_factory=list)
    samples: list[SampleQC] = Field(default_factory=list)
    markers: list[MarkerRatio] = Field(default_factory=list)
    markers_available: bool = False
    sex_checks: list[SexCheck] = Field(default_factory=list)
    sex_mismatches: list[str] = Field(default_factory=list)
    batch_display: BatchDisplay | None = None
    warnings: list[str] = Field(default_factory=list)


class GeneResult(BaseModel):
    """One gene's test result; `measured=False` means the dataset does not carry the gene at all."""

    symbol: str
    row_id: str = ""
    measured: bool = True
    base_mean: float | None = None
    log2_fold_change: float | None = None
    lfc_se: float | None = None
    statistic: float | None = None
    p_value: float | None = None
    fdr: float | None = None
    case_median: float | None = None
    control_median: float | None = None
    significant: bool = False
    flags: list[str] = Field(default_factory=list)


class RankSummary(BaseModel):
    """The Mann-Whitney run that accompanies DESeq2 in a large cohort."""

    method: Literal["mann_whitney"] = "mann_whitney"
    genes_tested: int
    significant_genes: int
    genes: list[GeneResult] = Field(default_factory=list)
    agreement: str = ""
    note: str = (
        "In cohorts of 20+ per group DESeq2 and edgeR can report more false positives than a rank test "
        "(PMID 35292087), so the rank test is reported beside the Wald test. Disagreement is a reason to "
        "doubt the parametric result, not to pick the smaller p-value."
    )


class DEResult(ComputedResult):
    """A differential-expression result for one dataset, with every guard it passed or flagged."""

    status: Literal["ok"] = "ok"
    computed: bool = True
    method: Literal["pydeseq2_wald", "mann_whitney"]
    dataset_id: str
    contrast: str
    case_label: str
    control_label: str
    n_case: int
    n_control: int
    genes_tested: int
    significant_genes: int
    alpha: float
    genes: list[GeneResult] = Field(default_factory=list)
    top_genes: list[GeneResult] = Field(default_factory=list)
    lambda_inflation: float | None = None
    lambda_flagged: bool = False
    rank_test: RankSummary | None = None
    covariates_used: list[str] = Field(default_factory=list)
    covariates_skipped: list[str] = Field(default_factory=list)
    outliers_flagged: list[str] = Field(default_factory=list)
    qc: QCReport | None = None
    warnings: list[str] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)


class CorrelationResult(ComputedResult):
    """A correlation between a gene and a second gene or a numeric sample field."""

    status: Literal["ok"] = "ok"
    computed: bool = True
    dataset_id: str
    method: Literal["spearman", "pearson"]
    left: str
    right: str
    n: int
    coefficient: float | None = None
    p_value: float | None = None
    group_scope: str = ""
    warnings: list[str] = Field(default_factory=list)
    note: str = (
        "A correlation is not a causal or mechanistic claim, and it is not corrected for age, sex, RIN, PMI "
        "or cell composition unless those were modelled elsewhere."
    )


class CombinedResult(ComputedResult):
    """Several datasets' effects for one gene, always beside the number of datasets tried."""

    status: Literal["ok"] = "ok"
    computed: bool = True
    gene: str
    datasets_tried: int
    datasets_with_result: int
    datasets_significant: int
    direction_agreement: str
    combined_z: float | None = None
    combined_p: float | None = None
    effects: list[dict[str, Any]] = Field(default_factory=list)
    caveats: list[str] = Field(default_factory=list)


# --------------------------------------------------------------------------- matrices


def detect_scale(frame: pd.DataFrame) -> Scale:
    """Guess what scale a matrix is on, so counts-only methods cannot be fed normalised data."""
    values = frame.to_numpy(dtype=float, copy=False)
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return "unknown"
    maximum = float(np.max(finite))
    minimum = float(np.min(finite))
    integral = bool(np.all(np.mod(finite, 1.0) == 0.0))
    if integral and minimum >= 0:
        return "counts"  # whole non-negative numbers: read counts (log2 intensities are not integral)
    if minimum < 0 or maximum <= 32:
        return "log"  # log2 intensities or log ratios (negative values, or a small ceiling)
    return "linear"  # TPM, FPKM or normalised intensities


def is_integer_counts(frame: pd.DataFrame) -> bool:
    """True only when every value is a finite, non-negative whole number (PyDESeq2's requirement)."""
    values = frame.to_numpy(dtype=float, copy=False)
    if not np.all(np.isfinite(values)):
        return False
    return bool(np.all(values >= 0) and np.all(np.mod(values, 1.0) == 0.0))


def detect_row_id_type(row_ids: Sequence[str]) -> RowIdType:
    """Whether the matrix rows are gene symbols, Ensembl gene ids or NCBI GeneIDs."""
    sample = [str(row_id).strip() for row_id in row_ids[:200] if str(row_id).strip()]
    if not sample:
        return "unknown"
    if sum(1 for row_id in sample if _ENSEMBL_RE.match(row_id)) > len(sample) / 2:
        return "ensembl"
    if sum(1 for row_id in sample if row_id.isdigit()) > len(sample) / 2:
        return "entrez"
    if sum(1 for row_id in sample if re.fullmatch(r"[A-Za-z0-9._@\-]{1,32}", row_id)) > len(sample) / 2:
        return "symbol"
    return "unknown"


def matrix_from_frame(
    frame: pd.DataFrame,
    *,
    dataset_id: str,
    source: str,
    data_hash: str = "",
    row_symbols: Mapping[str, str] | None = None,
    gene_model: str = "",
    notes: Sequence[str] = (),
) -> ExpressionMatrix:
    """Clean a genes-by-samples table into an ExpressionMatrix (numeric, de-duplicated, scale detected)."""
    if not isinstance(frame, pd.DataFrame):
        raise ValueError("frame must be a pandas DataFrame of genes (rows) by samples (columns)")
    clean = frame.copy()
    clean.index = pd.Index([str(value).strip() for value in clean.index], name="row_id")
    clean.columns = pd.Index([str(value).strip() for value in clean.columns])
    extra_notes = list(notes)
    numeric = clean.apply(pd.to_numeric, errors="coerce")
    dropped_columns = [str(name) for name in numeric.columns[numeric.isna().all(axis=0)]]
    if dropped_columns:
        numeric = numeric.drop(columns=dropped_columns)
        extra_notes.append(
            f"{len(dropped_columns)} non-numeric column(s) were dropped: {', '.join(dropped_columns[:5])}"
        )
    duplicated_rows = int(numeric.index.duplicated().sum())
    if duplicated_rows:
        numeric = numeric[~numeric.index.duplicated(keep="first")]
        extra_notes.append(f"{duplicated_rows} duplicated row id(s) were kept once (first occurrence)")
    duplicated_cols = int(numeric.columns.duplicated().sum())
    if duplicated_cols:
        numeric = numeric.loc[:, ~numeric.columns.duplicated(keep="first")]
        extra_notes.append(f"{duplicated_cols} duplicated sample column(s) were kept once (first occurrence)")
    missing = int(numeric.isna().to_numpy().sum())
    if missing:
        extra_notes.append(f"{missing} missing value(s) are kept as NaN and never imputed")
    if numeric.empty:
        raise ValueError("the expression matrix has no numeric data")
    return ExpressionMatrix(
        dataset_id=dataset_id,
        source=source,
        frame=numeric,
        row_id_type=detect_row_id_type(list(numeric.index)),
        scale=detect_scale(numeric),
        data_hash=data_hash,
        row_symbols={str(k): str(v) for k, v in (row_symbols or {}).items()},
        gene_model=gene_model,
        notes=extra_notes,
    )


def load_ncbi_counts(http: GenomicsHTTPClient, accession: str) -> ExpressionMatrix:
    """Download the NCBI-generated raw counts matrix of a GEO series (the only RNA-seq input we accept).

    NCBI builds these from the raw reads with one uniform pipeline, so they are counts rather than the
    submitter's normalised values; GEO warns they may not match the publication's own numbers. A series
    without such a matrix is refused rather than analysed from submitter-processed data.
    """
    acc = check_accession(accession)
    raw = http.get_bytes(ncbi_counts_url(acc), accept="application/octet-stream")
    if raw[:2] != b"\x1f\x8b":
        _refuse(
            f"NCBI returned no gzip counts matrix for {acc}: this series has no uniform NCBI counts file",
            what_to_do=(
                "Use a human RNA-seq series for which NCBI publishes counts (inspect_geo_series reports "
                "has_ncbi_counts). Array series and submitter-processed matrices are not supported in this "
                "version."
            ),
            dataset_id=acc,
        )
    try:
        text = gzip.decompress(raw)
    except OSError as exc:
        raise ValueError(f"the NCBI counts file for {acc} could not be decompressed ({type(exc).__name__})") from None
    frame = pd.read_csv(io.BytesIO(text), sep="\t", index_col=0, dtype=str)
    return matrix_from_frame(
        frame,
        dataset_id=acc,
        source=f"NCBI-generated RNA-seq counts for {acc} (GEO, GRCh38.p13)",
        data_hash=sha256_hex(raw),
        gene_model="GRCh38.p13 NCBI annotation (GEO rnaseq_counts)",
        notes=[
            "NCBI's own counts pipeline, not the submitter's processed values; GEO notes they may differ "
            "from the numbers in the paper.",
        ],
    )


# --------------------------------------------------------------------------- GDC (TCGA) inputs


class GdcCountsFile(BaseModel):
    """One open GDC STAR-counts file and the sample it belongs to."""

    file_id: str
    sample_id: str
    case_id: str
    sample_type: str


def _walk_values(payload: Any, key: str) -> list[Any]:
    """Every value stored under `key` anywhere inside nested dicts and lists (GDC nests deeply)."""
    found: list[Any] = []
    if isinstance(payload, dict):
        for name, value in payload.items():
            if name == key:
                found.append(value)
            found.extend(_walk_values(value, key))
    elif isinstance(payload, list):
        for item in payload:
            found.extend(_walk_values(item, key))
    return found


def _first_string(payload: Any, key: str) -> str:
    """The first string value under `key`, or "" when the response does not carry one."""
    for value in _walk_values(payload, key):
        if isinstance(value, str) and value.strip():
            return value.strip()
    return ""


def _only_string(payload: Any, key: str) -> str:
    """The single string value under `key`, or "" when the response carries none or several.

    Fails closed on purpose: a GDC file hit that lists two sample types or two sample ids cannot be assigned
    to one sample with certainty, and mislabelling a tumour as a normal would invert the whole comparison.
    """
    values = {value.strip() for value in _walk_values(payload, key) if isinstance(value, str) and value.strip()}
    return values.pop() if len(values) == 1 else ""


def gdc_star_counts_files(
    http: GenomicsHTTPClient,
    project_id: str,
    *,
    sample_types: Sequence[str] = (TCGA_TUMOUR_SAMPLE_TYPE, TCGA_NORMAL_SAMPLE_TYPE),
    per_group: int = TCGA_DEFAULT_PER_GROUP,
) -> list[GdcCountsFile]:
    """List open STAR-counts files of a GDC project: one sample per patient, the two groups donor-disjoint.

    Three rules, all in code:

    * Each file is about 4 MB and this runs on a laptop, so at most `per_group` samples per group are taken,
      and the cap is set here, never by the model.
    * One sample per patient. A patient who contributed a normal sample is excluded from the tumour group,
      because paired samples are not independent observations and v1 has no paired or mixed model. The
      comparison is therefore between different patients, and the result says so.
    * The order is fixed (sample type, then sample id, then file id) before the cap, so the same call always
      picks the same samples and the manifest hash is stable.
    """
    project = check_project_id(project_id)
    if not 1 <= per_group <= TCGA_MAX_PER_GROUP:
        raise ValueError(f"per_group must be an int in 1..{TCGA_MAX_PER_GROUP}")
    wanted = [str(kind) for kind in sample_types if str(kind).strip()]
    filters = {
        "op": "and",
        "content": [
            {"op": "in", "content": {"field": "cases.project.project_id", "value": [project]}},
            {"op": "in", "content": {"field": "data_type", "value": ["Gene Expression Quantification"]}},
            {"op": "in", "content": {"field": "analysis.workflow_type", "value": ["STAR - Counts"]}},
            {"op": "in", "content": {"field": "access", "value": ["open"]}},
            {"op": "in", "content": {"field": "cases.samples.sample_type", "value": wanted}},
        ],
    }
    payload = http.get_json(
        FILES_URL,
        {
            "filters": json.dumps(filters, separators=(",", ":")),
            "fields": "file_id,cases.case_id,cases.samples.sample_id,cases.samples.submitter_id,"
            "cases.samples.sample_type",
            "size": per_group * 20,
            "sort": "file_id:asc",
            "format": "JSON",
        },
    )
    hits = payload.get("data", {}).get("hits") if isinstance(payload, dict) else None
    entries: list[GdcCountsFile] = []
    ambiguous = 0
    for hit in hits if isinstance(hits, list) else []:
        if not isinstance(hit, dict):
            continue
        file_id = _first_string(hit, "file_id")
        sample_type = _only_string(hit, "sample_type")
        sample_id = _only_string(hit, "submitter_id") or _only_string(hit, "sample_id")
        case_id = _only_string(hit, "case_id")
        if not file_id or not sample_id or sample_type not in wanted:
            ambiguous += 1
            continue
        entries.append(
            GdcCountsFile(file_id=file_id, sample_id=sample_id, case_id=case_id or sample_id, sample_type=sample_type)
        )
    if ambiguous:
        logger.info("%d GDC file hit(s) had no single sample type or sample id and were skipped", ambiguous)
    entries.sort(key=lambda entry: (entry.sample_type, entry.sample_id, entry.file_id))
    # The control group is chosen first (normals are the scarce half), then the case group is taken from the
    # patients who are not already in it, so no patient appears in both groups.
    control_kind = wanted[-1] if len(wanted) > 1 else ""
    chosen: list[GdcCountsFile] = []
    used_cases: set[str] = set()
    for kind in sorted({entry.sample_type for entry in entries}, key=lambda k: k != control_kind):
        taken = 0
        for entry in entries:
            if entry.sample_type != kind or taken >= per_group:
                continue
            if entry.case_id in used_cases:
                continue  # one sample per patient, in one group only
            used_cases.add(entry.case_id)
            chosen.append(entry)
            taken += 1
    chosen.sort(key=lambda entry: (entry.sample_type, entry.sample_id, entry.file_id))
    return chosen


def manifest_hash(entries: Sequence[GdcCountsFile]) -> str:
    """Stable hash of a GDC file manifest: the `data_hash` a TCGA split is confirmed against."""
    payload = [
        {"file_id": e.file_id, "sample_id": e.sample_id, "case_id": e.case_id, "sample_type": e.sample_type}
        for e in entries
    ]
    text = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def gdc_series_detail(
    http: GenomicsHTTPClient, project_id: str, *, per_group: int = TCGA_DEFAULT_PER_GROUP
) -> SeriesDetail:
    """Describe a GDC project as a series of samples, so the 13.1 group guards apply to TCGA too.

    The GDC curates `sample_type`, so the tumour/normal labels are not a guess from messy text. The split
    still goes through `propose_groups` and human confirmation, because TCGA's traps (several samples per
    case, too few normals) are exactly the ones those guards catch.
    """
    project = check_project_id(project_id)
    entries = gdc_star_counts_files(http, project, per_group=per_group)
    release = str(gdc_status(http).get("data_release") or "")
    samples = [
        SampleRecord(
            gsm=entry.sample_id,
            title=f"{entry.sample_type} ({entry.sample_id})",
            characteristics=[
                f"{TCGA_SAMPLE_TYPE_FIELD}: {entry.sample_type}",
                f"case_id: {entry.case_id}",
                f"file_id: {entry.file_id}",
            ],
            platform_id=None,
            raw={"source_name": entry.sample_type},
        )
        for entry in entries
    ]
    counts = {kind: sum(1 for e in entries if e.sample_type == kind) for kind in {e.sample_type for e in entries}}
    warnings_out = [
        "tumour versus adjacent normal is not disease versus healthy control: both tissues come from a "
        "cancer patient, and this is a comparison, not evidence about a neurodegenerative disease",
        f"only the first {per_group} open STAR-counts file(s) per sample type are used, chosen in a fixed "
        "order; this is a laptop-sized subset of the cohort, not the whole project",
        "one sample per patient, and no patient is in both groups: the comparison is between different "
        "patients, not paired tumour/normal, because v1 has no paired or mixed model",
        f"GDC data release {release or 'unknown'}; gene model {GDC_GENE_MODEL}",
    ]
    if counts.get(TCGA_NORMAL_SAMPLE_TYPE, 0) < MIN_TCGA_NORMALS:
        warnings_out.append(
            f"this project has {counts.get(TCGA_NORMAL_SAMPLE_TYPE, 0)} usable normal sample(s) here; fewer "
            f"than {MIN_TCGA_NORMALS} normals make a tumour/normal comparison unreliable"
        )
    return SeriesDetail(
        summary=SeriesSummary(
            accession=project,
            title=f"GDC project {project} (open STAR - Counts expression files)",
            summary=f"GDC data release {release or 'unknown'}; sample types present: "
            + ", ".join(f"{kind} x{count}" for kind, count in sorted(counts.items())),
            taxon="Homo sapiens (9606)",
            gdstype="Expression profiling by high throughput sequencing",
            n_samples=len(samples),
            pmids=[],
            supp_types=["STAR - Counts"],
            platform_ids=[],
        ),
        samples=samples,
        value_combinations=value_combinations(samples),
        has_ncbi_counts=False,
        warnings=warnings_out,
        data_hash=manifest_hash(entries),
    )


def tcga_group_rules() -> tuple[GroupRule, GroupRule]:
    """The fixed tumour-versus-normal rules: the GDC's own curated `sample_type` values."""
    return (
        GroupRule(label=TCGA_TUMOUR_SAMPLE_TYPE, field=TCGA_SAMPLE_TYPE_FIELD, equals=[TCGA_TUMOUR_SAMPLE_TYPE]),
        GroupRule(label=TCGA_NORMAL_SAMPLE_TYPE, field=TCGA_SAMPLE_TYPE_FIELD, equals=[TCGA_NORMAL_SAMPLE_TYPE]),
    )


def propose_tcga_groups(
    http: GenomicsHTTPClient, project_id: str, *, per_group: int = TCGA_DEFAULT_PER_GROUP
) -> tuple[GroupProposal, SeriesDetail]:
    """Build the tumour-versus-normal proposal for a GDC project. HUMAN-FACING: it is never a tool.

    The caller (UI or CLI) shows the proposal, a human calls `groups.confirm_proposal`, and only then can
    `tcga_tumor_vs_normal` run. `per_group` must be the same value the tool uses, or the manifest hash moves
    and the confirmed split is refused.
    """
    detail = gdc_series_detail(http, project_id, per_group=per_group)
    case, control = tcga_group_rules()
    return propose_groups(detail, case, control), detail


def load_gdc_counts(http: GenomicsHTTPClient, entries: Sequence[GdcCountsFile]) -> ExpressionMatrix:
    """Download one STAR-counts file per sample and build the counts matrix (unstranded column)."""
    if not entries:
        raise ValueError("no GDC counts files were given")
    columns: dict[str, pd.Series] = {}
    symbols: dict[str, str] = {}
    digests: list[str] = []
    for entry in entries:
        raw = http.get_bytes(f"{GDC_DATA_URL}/{entry.file_id}", accept="text/tab-separated-values")
        digests.append(sha256_hex(raw))
        series, file_symbols = _parse_star_counts(raw, entry.file_id)
        columns[entry.sample_id] = series
        symbols.update(file_symbols)
    frame = pd.DataFrame(columns)
    return matrix_from_frame(
        frame,
        dataset_id="",  # the caller names the dataset (the GDC project id), not one of its files
        source="GDC open STAR - Counts files (api.gdc.cancer.gov)",
        data_hash=hashlib.sha256("".join(sorted(digests)).encode("utf-8")).hexdigest(),
        row_symbols=symbols,
        gene_model=GDC_GENE_MODEL,
        notes=[f"{len(entries)} GDC STAR-counts file(s), unstranded column, one per sample"],
    )


def _parse_star_counts(raw: bytes, file_id: str) -> tuple[pd.Series, dict[str, str]]:
    """One GDC STAR-counts TSV as a gene-id series, dropping the four `N_*` summary rows."""
    text = gzip.decompress(raw) if raw[:2] == b"\x1f\x8b" else raw
    frame = pd.read_csv(io.BytesIO(text), sep="\t", comment="#", dtype=str)
    if "gene_id" not in frame.columns or GDC_COUNTS_COLUMN not in frame.columns:
        raise ValueError(
            f"GDC file {file_id} does not look like a STAR - Counts TSV "
            f"(columns seen: {', '.join(map(str, frame.columns[:6]))})"
        )
    frame = frame[~frame["gene_id"].astype(str).str.startswith("N_")]
    frame = frame.set_index(frame["gene_id"].astype(str).str.split(".").str[0])
    counts = pd.to_numeric(frame[GDC_COUNTS_COLUMN], errors="coerce")
    counts = counts[~counts.index.duplicated(keep="first")]
    symbols: dict[str, str] = {}
    if "gene_name" in frame.columns:
        names = frame["gene_name"].astype(str)
        names = names[~names.index.duplicated(keep="first")]
        symbols = {str(index): str(value) for index, value in names.items() if value and value != "nan"}
    return counts, symbols


# --------------------------------------------------------------------------- the confirmation gate


def assignment_from_proposal(
    proposal: GroupProposal,
    detail: SeriesDetail,
    *,
    available_samples: Sequence[str],
    origin: str = "",
) -> GroupAssignment:
    """Turn a CONFIRMED group proposal into a sample assignment, or refuse and compute nothing.

    This is the gate every statistics entry point goes through. It refuses when the proposal is not
    confirmed by a human, when its blocks were not resolved, when the metadata or the selected samples moved
    (`data_hash` / `proposal_hash`), when the data does not carry every confirmed sample, or when a group is
    below the hard floor of three samples.
    """
    if not isinstance(proposal, GroupProposal):
        _refuse("no group proposal was given")
    if not isinstance(detail, SeriesDetail):
        _refuse("no series metadata was given to check the proposal against")
    if proposal.status != "confirmed":  # stated first and on its own: this is the gate the model cannot pass
        _refuse(f"the group split is {proposal.status}, not confirmed by a human", dataset_id=proposal.accession)
    reasons = list(reasons_not_usable(proposal, detail))
    if reasons:
        raise StatisticsRefused(reasons, dataset_id=proposal.accession)
    if proposal.data_hash != metadata_hash(detail):  # belt and braces: the gate never rests on one check
        _refuse(
            "the metadata changed since the split was confirmed (data_hash mismatch)",
            dataset_id=proposal.accession,
        )
    case_samples = _selected(detail, proposal.case)
    control_samples = _selected(detail, proposal.control)
    present = {str(sample) for sample in available_samples}
    missing = [sample for sample in case_samples + control_samples if sample not in present]
    if missing:
        _refuse(
            f"{len(missing)} confirmed sample(s) are not in the data matrix "
            f"({', '.join(missing[:5])}{' ...' if len(missing) > 5 else ''})",
            what_to_do=(
                "The data file does not carry every sample a human confirmed, so these are not the groups "
                "that were approved. Propose a split restricted to the samples the matrix actually has and "
                "have it confirmed."
            ),
            dataset_id=proposal.accession,
        )
    for role, group in (("case", case_samples), ("control", control_samples)):
        if len(group) < MIN_SAMPLES_PER_GROUP:
            _refuse(
                f"the {role} group has {len(group)} sample(s) in this data; the hard floor is "
                f"{MIN_SAMPLES_PER_GROUP}",
                what_to_do="Nothing is computed below the floor. Find a larger dataset.",
                dataset_id=proposal.accession,
            )
    samples = case_samples + control_samples
    return GroupAssignment(
        case_label=proposal.case.label,
        control_label=proposal.control.label,
        samples=samples,
        n_case=len(case_samples),
        covariates=_covariate_values(detail, proposal.covariates, samples),
        origin=origin or f"group proposal {proposal.proposal_id} confirmed by {proposal.confirmed_by or 'unknown'}",
        proposal_id=proposal.proposal_id,
        proposal_hash=proposal.proposal_hash,
        data_hash=proposal.data_hash,
        dataset_id=proposal.accession,
    )


def _selected(detail: SeriesDetail, rule: GroupRule) -> list[str]:
    """Sample ids a rule selects, in metadata order (the same matching `propose_groups` used)."""
    wanted = set(rule.equals)
    return [sample.gsm for sample in detail.samples if sample_fields(sample).get(rule.field) in wanted]


def _covariate_values(
    detail: SeriesDetail, covariates: Sequence[str], samples: Sequence[str]
) -> dict[str, list[str]]:
    """Each confirmed covariate's verbatim value per selected sample ("" when the sample does not report it)."""
    by_gsm = {sample.gsm: sample_fields(sample) for sample in detail.samples}
    out: dict[str, list[str]] = {}
    for field in covariates:
        out[field] = [by_gsm.get(sample, {}).get(field, "") for sample in samples]
    # The sex field is always carried, even when it was not requested: the XIST/Y check needs it.
    for field in sorted({f for fields in by_gsm.values() for f in fields}):
        if field not in out and any(hint in field for hint in SEX_FIELD_HINTS):
            out[field] = [by_gsm.get(sample, {}).get(field, "") for sample in samples]
    return out


# --------------------------------------------------------------------------- gene rows


def _row_lookup(matrix: ExpressionMatrix) -> dict[str, str]:
    """Upper-cased row id (and unversioned Ensembl id, and any row symbol) -> row id."""
    lookup: dict[str, str] = {}
    for row_id in matrix.frame.index:
        text = str(row_id)
        lookup.setdefault(text.upper(), text)
        if _ENSEMBL_RE.match(text):
            lookup.setdefault(text.split(".")[0].upper(), text)
    for row_id, symbol in matrix.row_symbols.items():
        if symbol:
            lookup.setdefault(str(symbol).upper(), str(row_id))
    return lookup


def find_row(matrix: ExpressionMatrix, symbol: str, identity: GeneIdentity | None = None) -> str | None:
    """The matrix row for a gene: the symbol, then its stable ids, previous symbols, aliases, NCBI GeneID."""
    return _find_row(_row_lookup(matrix), symbol, identity)


def _find_row(lookup: Mapping[str, str], symbol: str, identity: GeneIdentity | None = None) -> str | None:
    """`find_row` against a lookup built once, so a batch of genes does not rebuild it per gene."""
    candidates = [symbol]
    if identity is not None:
        candidates.extend([identity.symbol, identity.hgnc_id, identity.ensembl_id])
        candidates.extend(identity.prev_symbols)
        candidates.extend(identity.aliases)
        # The NCBI GeneID is what GEO's uniform counts matrices are keyed by (contract 13.5: the header
        # column is `GeneID`). It is tried last, so a symbol or Ensembl match always wins, and a gene whose
        # Entrez id HGNC does not give stays unmatched - not_measured, never "not expressed".
        if identity.entrez_id:
            candidates.append(identity.entrez_id)
    for candidate in candidates:
        text = str(candidate or "").strip().upper()
        if text and text in lookup:
            return lookup[text]
    return None


def resolve_rows(
    matrix: ExpressionMatrix, symbols: Sequence[str], resolver: GeneResolver | None = None
) -> tuple[dict[str, str], list[str]]:
    """Map gene symbols onto matrix rows; returns (symbol -> row id, symbols the matrix does not carry).

    `resolver` (HGNC) is consulted only for a symbol that does not match a row directly, so a matrix keyed by
    symbols needs no network call at all.
    """
    lookup = _row_lookup(matrix)
    found: dict[str, str] = {}
    missing: list[str] = []
    for symbol in symbols:
        name = str(symbol).strip()
        if not name:
            continue
        row = _find_row(lookup, name)
        if row is None and resolver is not None:
            try:
                identity = resolver(name)
            except Exception as exc:  # a failed lookup must not become "the gene is absent"
                logger.info("gene resolution failed for %s (%s)", name, type(exc).__name__)
                identity = None
            if identity is not None:
                row = _find_row(lookup, name, identity)
        if row is None:
            missing.append(name)
        else:
            found[name] = row
    return found, missing


# --------------------------------------------------------------------------- scales and helpers


def _linear_values(matrix: ExpressionMatrix, samples: Sequence[str]) -> pd.DataFrame:
    """The selected samples on a comparable linear scale: counts -> CPM, log -> 2**x, linear kept as is."""
    frame = matrix.frame.loc[:, list(samples)].astype(float)
    if matrix.scale == "counts":
        totals = frame.sum(axis=0)
        totals = totals.where(totals > 0, other=np.nan)
        return frame.div(totals, axis=1) * 1e6
    if matrix.scale == "log":
        return np.power(2.0, frame)
    return frame


def _nanmedian(values: np.ndarray) -> float:
    """Median of the finite values, or NaN when there are none (no "empty slice" warning)."""
    finite = values[np.isfinite(values)]
    return float(np.median(finite)) if finite.size else float("nan")


def _mad(values: np.ndarray) -> float:
    """Median absolute deviation, scaled to be comparable with a standard deviation."""
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return 0.0
    return float(np.median(np.abs(finite - np.median(finite))) * 1.4826)


def _safe_float(value: Any) -> float | None:
    """A float that is safe to serialise (NaN and infinity become None)."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _safe_name(text: str, fallback: str) -> str:
    """A formula-safe identifier built from a metadata field name."""
    cleaned = _SAFE_NAME_RE.sub("_", str(text)).strip("_").lower()
    return cleaned if cleaned and not cleaned[0].isdigit() else fallback


def genomic_inflation(p_values: Sequence[float]) -> float | None:
    """Lambda: median chi-square of the p-values over its null expectation; None when too few genes."""
    values = np.asarray([p for p in p_values if p is not None], dtype=float)
    values = values[np.isfinite(values) & (values > 0) & (values <= 1)]
    if values.size < MIN_GENES_FOR_LAMBDA:
        return None
    chi2 = sp_stats.chi2.isf(values, df=1)
    null_median = float(sp_stats.chi2.isf(0.5, df=1))
    if null_median <= 0:
        return None
    return float(np.median(chi2) / null_median)


def batch_centred_for_display(
    matrix: ExpressionMatrix, samples: Sequence[str], batch: Sequence[str], field: str
) -> tuple[pd.DataFrame, BatchDisplay]:
    """Centre each batch's genes on its own mean FOR DISPLAY ONLY, and report what that changed.

    The returned frame is never used by a test in this module. A design that is confounded with batch is
    refused in 13.1, not rescued here.
    """
    frame = np.log2(_linear_values(matrix, samples) + 1.0)
    labels = pd.Series([str(value) for value in batch], index=list(samples))
    levels = {level: int(count) for level, count in labels.value_counts().items()}
    centred = frame.copy()
    for level in levels:
        columns = [sample for sample in samples if labels[sample] == level]
        if len(columns) < 2:
            continue
        block = centred.loc[:, columns]
        centred.loc[:, columns] = block.sub(block.mean(axis=1), axis=0).add(frame.mean(axis=1), axis=0)
    return centred, BatchDisplay(
        field=field,
        levels=levels,
        pc1_variance_before=_pc1_variance(frame),
        pc1_variance_after=_pc1_variance(centred),
    )


def _pc1_variance(frame: pd.DataFrame) -> float | None:
    """Share of variance on the first principal component of the samples (a one-number batch summary)."""
    values = frame.to_numpy(dtype=float)
    values = values[np.all(np.isfinite(values), axis=1)]
    if values.shape[0] < 2 or values.shape[1] < 2:
        return None
    centred = values - values.mean(axis=1, keepdims=True)
    try:
        singular = np.linalg.svd(centred, compute_uv=False)
    except np.linalg.LinAlgError:
        return None
    total = float(np.sum(singular**2))
    if total <= 0:
        return None
    return float(singular[0] ** 2 / total)


# --------------------------------------------------------------------------- QC


def is_brain_tissue(*texts: str) -> bool:
    """Whether the dataset describes brain or CNS tissue (decides the cell-composition wording)."""
    haystack = " ".join(str(text or "").lower() for text in texts)
    return any(hint in haystack for hint in BRAIN_TISSUE_HINTS)


def run_qc(
    matrix: ExpressionMatrix,
    assignment: GroupAssignment,
    *,
    resolver: GeneResolver | None = None,
    tissue_text: str = "",
    outlier_mads: float = OUTLIER_MADS,
    batch_field: str = "",
) -> QCReport:
    """Quality control before any test: sizes, outliers, cell-type markers, sex labels, batch display.

    Nothing is removed and nothing is imputed: every problem is reported so a human (or the model's
    reasoning, with these numbers in front of it) can decide whether the dataset is usable.
    """
    samples = assignment.samples
    frame = matrix.frame.loc[:, samples].astype(float)
    linear = _linear_values(matrix, samples)
    library_sizes = frame.sum(axis=0)
    detected = (frame > 0).sum(axis=0)
    correlations = _correlation_to_median(frame)
    warnings_out: list[str] = list(matrix.notes)

    size_values = library_sizes.to_numpy(dtype=float)
    detected_values = detected.to_numpy(dtype=float)
    size_cut = _mad(size_values) * outlier_mads
    detected_cut = _mad(detected_values) * outlier_mads
    correlation_values = np.asarray([correlations.get(sample, np.nan) for sample in samples], dtype=float)
    correlation_cut = _mad(correlation_values) * outlier_mads
    size_median = _nanmedian(size_values)
    detected_median = _nanmedian(detected_values)
    correlation_median = _nanmedian(correlation_values)

    reports: list[SampleQC] = []
    outliers: list[str] = []
    for index, sample in enumerate(samples):
        flags: list[str] = []
        if size_cut > 0 and abs(size_values[index] - size_median) > size_cut:
            flags.append(f"library size is more than {outlier_mads:g} MADs from the median")
        if detected_cut > 0 and abs(detected_values[index] - detected_median) > detected_cut:
            flags.append(f"detected gene count is more than {outlier_mads:g} MADs from the median")
        value = correlation_values[index]
        if (
            correlation_cut > 0
            and math.isfinite(value)
            and math.isfinite(correlation_median)
            and value < correlation_median - correlation_cut
        ):
            flags.append("correlates poorly with the median sample profile")
        reports.append(
            SampleQC(
                sample=sample,
                group=assignment.case_label if index < assignment.n_case else assignment.control_label,
                library_size=float(size_values[index]),
                detected_rows=int(detected_values[index]),
                correlation_to_median=_safe_float(value),
                flags=flags,
            )
        )
        if flags:
            outliers.append(sample)
    if outliers:
        warnings_out.append(
            f"{len(outliers)} sample(s) are flagged as possible outliers and were KEPT in the analysis: "
            f"{', '.join(outliers[:10])}. Nothing is dropped silently; removing a sample needs a human "
            "decision and a new confirmed split."
        )

    markers, marker_warnings = _marker_ratios(matrix, linear, assignment, resolver)
    sex_checks, sex_mismatches = _sex_checks(matrix, linear, assignment, resolver)
    warnings_out.extend(marker_warnings)
    if sex_mismatches:
        warnings_out.append(
            f"{len(sex_mismatches)} sample(s) have a reported sex that XIST and the Y genes disagree with: "
            f"{', '.join(sex_mismatches[:10])}. Reported labels are never corrected here."
        )
    if min(assignment.n_case, assignment.n_control) < UNDERPOWERED_BELOW:
        warnings_out.append(
            f"fewer than {UNDERPOWERED_BELOW} samples in a group: exploratory and underpowered, so absence "
            "of a difference means nothing"
        )

    batch_display = None
    if batch_field and batch_field in assignment.covariates:
        values = assignment.covariates[batch_field]
        if len({value for value in values if value}) > 1:
            _, batch_display = batch_centred_for_display(matrix, samples, values, batch_field)

    brain = is_brain_tissue(tissue_text, matrix.source, assignment.case_label, assignment.control_label)
    if brain and not markers:
        # The composition caveat still applies when the numbers are missing: say so rather than go quiet.
        warnings_out.append(
            "no cell-composition marker could be measured in this brain dataset, so a gene-level difference "
            "may reflect cell composition and that cannot be ruled out here"
        )
    return QCReport(
        dataset_id=matrix.dataset_id or assignment.dataset_id,
        case_label=assignment.case_label,
        control_label=assignment.control_label,
        n_case=assignment.n_case,
        n_control=assignment.n_control,
        scale=matrix.scale,
        row_id_type=matrix.row_id_type,
        rows=matrix.n_rows,
        integer_counts=is_integer_counts(frame),
        brain_tissue=brain,
        composition_note=COMPOSITION_NOTE if brain else "",
        library_size_median=size_median,
        detected_rows_median=detected_median,
        outliers=outliers,
        samples=reports[:MAX_SAMPLES_REPORTED],
        markers=markers,
        markers_available=bool(markers),
        sex_checks=sex_checks[:MAX_SAMPLES_REPORTED],
        sex_mismatches=sex_mismatches,
        batch_display=batch_display,
        warnings=warnings_out,
        source_datasets=[matrix.dataset_id or assignment.dataset_id],
    )


def _correlation_to_median(frame: pd.DataFrame) -> dict[str, float]:
    """Spearman correlation of each sample with the median profile, on a row subsample for speed."""
    values = frame.to_numpy(dtype=float)
    if values.shape[0] > CORRELATION_SUBSAMPLE_ROWS:
        step = max(1, values.shape[0] // CORRELATION_SUBSAMPLE_ROWS)
        values = values[::step]
    keep = np.all(np.isfinite(values), axis=1)
    values = values[keep]
    out: dict[str, float] = {}
    if values.shape[0] < 10 or values.shape[1] < 2:
        return out
    reference = np.median(values, axis=1)
    reference_ranks = sp_stats.rankdata(reference)
    for index, sample in enumerate(frame.columns):
        column = sp_stats.rankdata(values[:, index])
        if np.std(column) == 0 or np.std(reference_ranks) == 0:
            continue
        out[str(sample)] = float(np.corrcoef(column, reference_ranks)[0, 1])
    return out


def _marker_ratios(
    matrix: ExpressionMatrix,
    linear: pd.DataFrame,
    assignment: GroupAssignment,
    resolver: GeneResolver | None,
) -> tuple[list[MarkerRatio], list[str]]:
    """The four brain cell-type markers' levels per group, with the composition caveat."""
    rows, missing = resolve_rows(matrix, list(BRAIN_MARKERS), resolver)
    warnings_out: list[str] = []
    if missing:
        warnings_out.append(
            f"cell-composition marker(s) {', '.join(missing)} are not in this matrix"
            + (
                " (its rows are NCBI GeneIDs, and no Entrez id could be resolved for these markers), so the "
                "composition check is incomplete"
                if matrix.row_id_type == "entrez"
                else ", so the composition check is incomplete"
            )
        )
    case = assignment.case_samples
    control = assignment.control_samples
    case_totals: dict[str, float] = {}
    control_totals: dict[str, float] = {}
    for symbol, row in rows.items():
        case_totals[symbol] = _nanmedian(linear.loc[row, case].to_numpy(dtype=float))
        control_totals[symbol] = _nanmedian(linear.loc[row, control].to_numpy(dtype=float))
    case_sum = sum(value for value in case_totals.values() if math.isfinite(value))
    control_sum = sum(value for value in control_totals.values() if math.isfinite(value))
    markers: list[MarkerRatio] = []
    for symbol, cell_type in BRAIN_MARKERS.items():
        if symbol not in rows:
            continue
        case_value = case_totals[symbol]
        control_value = control_totals[symbol]
        markers.append(
            MarkerRatio(
                symbol=symbol,
                cell_type=cell_type,
                row_id=rows[symbol],
                case_median=_safe_float(case_value) or 0.0,
                control_median=_safe_float(control_value) or 0.0,
                log2_ratio=_safe_float(math.log2((case_value + 1.0) / (control_value + 1.0)))
                if math.isfinite(case_value) and math.isfinite(control_value)
                else None,
                case_share=_safe_float(case_value / case_sum) if case_sum > 0 else None,
                control_share=_safe_float(control_value / control_sum) if control_sum > 0 else None,
            )
        )
    return markers, warnings_out


def _normalise_sex(label: str) -> str:
    """A reported sex label reduced to female/male/unknown without guessing."""
    text = str(label or "").strip().lower()
    if text in ("f", "female", "woman", "w"):
        return "female"
    if text in ("m", "male", "man"):
        return "male"
    return "unknown"


def _sex_checks(
    matrix: ExpressionMatrix,
    linear: pd.DataFrame,
    assignment: GroupAssignment,
    resolver: GeneResolver | None,
) -> tuple[list[SexCheck], list[str]]:
    """Compare each sample's reported sex with XIST and Y-gene expression; report, never correct."""
    xist_rows, _ = resolve_rows(matrix, [XIST_SYMBOL], resolver)
    y_rows, _ = resolve_rows(matrix, list(Y_GENE_SYMBOLS), resolver)
    if XIST_SYMBOL not in xist_rows or not y_rows:
        return [], []
    reported_field = next(
        (field for field in assignment.covariates if any(hint in field for hint in SEX_FIELD_HINTS)), ""
    )
    reported = assignment.covariates.get(reported_field, [""] * len(assignment.samples))
    xist = linear.loc[xist_rows[XIST_SYMBOL]].astype(float)
    y_unique = list(dict.fromkeys(y_rows.values()))  # two Y symbols can land on the same row
    y_total = linear.loc[y_unique].astype(float).sum(axis=0)
    checks: list[SexCheck] = []
    mismatches: list[str] = []
    for index, sample in enumerate(assignment.samples):
        xist_level = float(xist.get(sample, np.nan))
        y_level = float(y_total.get(sample, np.nan))
        inferred: Literal["female", "male", "uncertain"] = "uncertain"
        if math.isfinite(xist_level) and math.isfinite(y_level):
            if y_level >= SEX_MARKER_MIN_CPM and y_level > xist_level * 2:
                inferred = "male"
            elif xist_level >= SEX_MARKER_MIN_CPM and xist_level > y_level * 2:
                inferred = "female"
        label = _normalise_sex(reported[index] if index < len(reported) else "")
        agrees: bool | None = None
        if label != "unknown" and inferred != "uncertain":
            agrees = label == inferred
            if not agrees:
                mismatches.append(f"{sample} (reported {label}, markers say {inferred})")
        checks.append(
            SexCheck(
                sample=sample,
                reported=label,
                inferred=inferred,
                xist_level=_safe_float(xist_level) or 0.0,
                y_level=_safe_float(y_level) or 0.0,
                agrees=agrees,
            )
        )
    return checks, mismatches


# --------------------------------------------------------------------------- differential expression


def de_rnaseq_counts(
    matrix: ExpressionMatrix,
    assignment: GroupAssignment,
    *,
    genes: Sequence[str] = (),
    resolver: GeneResolver | None = None,
    alpha: float = 0.05,
    qc: QCReport | None = None,
    top_n: int = 10,
    min_gene_total: int = MIN_GENE_TOTAL_COUNT,
) -> DEResult:
    """DESeq2 (PyDESeq2 Wald) on integer counts, with the rank test beside it in a large cohort.

    Refuses non-integer data, a group below the floor of three, and a gene set it cannot test. The contrast
    is always case versus control, so a positive log2 fold change means higher in the case group.
    """
    if not 0 < alpha < 1:
        raise ValueError("alpha must be between 0 and 1")
    counts = matrix.frame.loc[:, assignment.samples].astype(float)
    if not is_integer_counts(counts):
        _refuse(
            f"this matrix is not integer counts (detected scale: {matrix.scale}); PyDESeq2 models raw counts "
            "only",
            what_to_do=(
                "Use the NCBI-generated counts matrix for an RNA-seq series, or run de_rank_test, which works "
                "on normalised values."
            ),
            dataset_id=matrix.dataset_id,
        )
    _check_floor(assignment, matrix.dataset_id)
    kept = counts.loc[counts.sum(axis=1) >= min_gene_total]
    dropped = int(counts.shape[0] - kept.shape[0])
    if kept.shape[0] < MIN_GENES_TESTED:
        _refuse(
            f"only {kept.shape[0]} gene(s) reach {min_gene_total} total reads in these samples; there is "
            "nothing to test",
            what_to_do="Check that the matrix and the samples belong together, then try another dataset.",
            dataset_id=matrix.dataset_id,
        )

    design, used, skipped = _design_frame(assignment)
    formula = "~" + " + ".join(["condition", *used])
    caught: list[str] = []
    with warnings.catch_warnings(record=True) as captured:
        warnings.simplefilter("always")
        from pydeseq2.dds import DeseqDataSet  # imported here: importing pydeseq2 is slow and not always needed
        from pydeseq2.ds import DeseqStats

        try:
            dds = DeseqDataSet(
                counts=kept.transpose(),  # PyDESeq2 wants samples as rows
                metadata=design,
                design=formula,
                refit_cooks=True,
                quiet=True,
            )
            dds.deseq2()
            statistics = DeseqStats(dds, contrast=["condition", "case", "control"], alpha=alpha, quiet=True)
            statistics.summary()
        except StatisticsRefused:
            raise
        except Exception as exc:  # a failed fit is reported as a refusal, never as a half-result
            logger.warning("PyDESeq2 could not fit %s (%s)", matrix.dataset_id, type(exc).__name__)
            _refuse(
                f"DESeq2 could not fit this dataset ({type(exc).__name__}: {str(exc)[:200]})",
                what_to_do=(
                    "The design or the counts are not usable for DESeq2. Check the QC report, and consider "
                    "de_rank_test, which makes no model assumptions."
                ),
                dataset_id=matrix.dataset_id,
            )
        caught = sorted({str(item.message)[:200] for item in captured if _relevant_warning(item)})
    table = statistics.results_df

    rows, missing = resolve_rows(matrix, genes, resolver)
    medians = _group_medians(_linear_values(matrix, assignment.samples), assignment)
    reported = [
        _gene_result(symbol, rows[symbol], table, medians, alpha) for symbol in rows if rows[symbol] in table.index
    ]
    reported.extend(
        GeneResult(symbol=symbol, row_id=rows[symbol], measured=True, flags=["not tested: filtered as low-count"])
        for symbol in rows
        if rows[symbol] not in table.index
    )
    reported.extend(
        GeneResult(symbol=symbol, measured=False, flags=["not_measured in this dataset"]) for symbol in missing
    )
    significant = table["padj"].le(alpha).sum()
    ordered = table.dropna(subset=["padj"]).sort_values("padj").head(max(0, min(top_n, MAX_GENES_REPORTED)))
    top = [_gene_result(_row_symbol(matrix, row), row, table, medians, alpha) for row in ordered.index]

    lambda_value = genomic_inflation(table["pvalue"].tolist())
    notes: list[str] = [
        f"{dropped} gene(s) with fewer than {min_gene_total} total reads were not tested (independent of the "
        "groups)",
        "PyDESeq2 ran with the DESeq2 defaults: Cook's-distance outlier counts are refitted or their gene's "
        "FDR withheld by the method itself. The samples we flagged are listed and were all kept.",
        NOT_MEASURED_NOTE,
        TIER_NOTE,
    ]
    warnings_out = list(caught)
    without_fdr = int(table["padj"].isna().sum())
    if without_fdr:
        warnings_out.append(
            f"{without_fdr} gene(s) have no FDR: DESeq2 withheld it (independent filtering or a Cook's "
            "outlier), which is not the same as 'not different'"
        )
    if lambda_value is None:
        warnings_out.append(
            f"genomic inflation was not computed: fewer than {MIN_GENES_FOR_LAMBDA} genes carry a p-value"
        )
    elif lambda_value > LAMBDA_FLAG:
        warnings_out.append(
            f"genomic inflation lambda = {lambda_value:.2f} is above {LAMBDA_FLAG}: the p-values are inflated, "
            "which usually means an unmodelled batch, composition or population difference. Treat the FDR as "
            "optimistic."
        )

    rank = None
    if min(assignment.n_case, assignment.n_control) >= RANK_ALONGSIDE_FROM:
        rank = _rank_alongside(matrix, assignment, rows, alpha, reported)

    return DEResult(
        method="pydeseq2_wald",
        dataset_id=matrix.dataset_id or assignment.dataset_id,
        contrast=(
            f"condition: {assignment.case_label} (case) versus {assignment.control_label} (control); "
            "a positive log2 fold change means higher in the case group"
        ),
        case_label=assignment.case_label,
        control_label=assignment.control_label,
        n_case=assignment.n_case,
        n_control=assignment.n_control,
        genes_tested=int(table.shape[0]),
        significant_genes=int(significant),
        alpha=alpha,
        genes=reported[:MAX_GENES_REPORTED],
        top_genes=top,
        lambda_inflation=_safe_float(lambda_value),
        lambda_flagged=bool(lambda_value is not None and lambda_value > LAMBDA_FLAG),
        rank_test=rank,
        covariates_used=used,
        covariates_skipped=skipped,
        outliers_flagged=list(qc.outliers) if qc is not None else [],
        qc=qc,
        warnings=warnings_out,
        notes=notes,
        source_datasets=[matrix.dataset_id or assignment.dataset_id],
    )


def _relevant_warning(item: warnings.WarningMessage) -> bool:
    """Keep library warnings that say something about the fit; drop unrelated deprecation noise."""
    text = str(item.message).lower()
    if "deprecat" in text and "pydeseq2" not in str(item.filename).lower():
        return False
    return True


def _check_floor(assignment: GroupAssignment, dataset_id: str) -> None:
    """Refuse anything below the hard floor of three samples per group."""
    for role, count in (("case", assignment.n_case), ("control", assignment.n_control)):
        if count < MIN_SAMPLES_PER_GROUP:
            _refuse(
                f"the {role} group has {count} sample(s); the hard floor is {MIN_SAMPLES_PER_GROUP}",
                what_to_do="Nothing is computed below the floor.",
                dataset_id=dataset_id,
            )


def _design_frame(assignment: GroupAssignment) -> tuple[pd.DataFrame, list[str], list[str]]:
    """The PyDESeq2 metadata frame, plus which covariates are usable and why the others were skipped.

    Condition values are recoded to the tokens `case` and `control`: the contrast order is then fixed and a
    metadata label with a quote or a space cannot break the design formula.
    """
    data: dict[str, list[str]] = {"condition": assignment.conditions}
    used: list[str] = []
    skipped: list[str] = []
    total = len(assignment.samples)
    for index, (field, values) in enumerate(sorted(assignment.covariates.items())):
        name = f"cov_{_safe_name(field, str(index))}"
        if any(not value for value in values):
            skipped.append(f"{field}: not reported for every sample (never imputed)")
            continue
        levels = sorted(set(values))
        if len(levels) < 2:
            skipped.append(f"{field}: one value for every sample, so it cannot be modelled")
            continue
        if len(levels) > 5 or len(levels) > total / 3:
            skipped.append(f"{field}: {len(levels)} distinct values (continuous or an identifier), not modelled here")
            continue
        tokens = {level: f"l{position}" for position, level in enumerate(levels)}
        by_condition = {
            level: {
                assignment.conditions[position]
                for position, value in enumerate(values)
                if value == level
            }
            for level in levels
        }
        if any(len(groups) < 2 for groups in by_condition.values()):
            skipped.append(f"{field}: at least one of its values sits in only one group, so the design would not fit")
            continue
        if min(values.count(level) for level in levels) < 2:
            skipped.append(f"{field}: a value occurs on only one sample")
            continue
        data[name] = [tokens[value] for value in values]
        used.append(name)
    frame = pd.DataFrame(data, index=list(assignment.samples))
    return frame, used, skipped


def _row_symbol(matrix: ExpressionMatrix, row_id: str) -> str:
    """The symbol to show for a row (the matrix's own symbol column when it has one)."""
    return matrix.row_symbols.get(str(row_id), str(row_id))


def _group_medians(linear: pd.DataFrame, assignment: GroupAssignment) -> dict[str, tuple[float, float]]:
    """Median level per row in each group, on the comparable linear scale."""
    case = linear.loc[:, assignment.case_samples].median(axis=1)
    control = linear.loc[:, assignment.control_samples].median(axis=1)
    return {str(row): (float(case[row]), float(control[row])) for row in linear.index}


def _gene_result(
    symbol: str,
    row_id: str,
    table: pd.DataFrame,
    medians: Mapping[str, tuple[float, float]],
    alpha: float,
) -> GeneResult:
    """One row of a PyDESeq2 results table as a GeneResult."""
    row = table.loc[row_id]
    fdr = _safe_float(row.get("padj"))
    case_median, control_median = medians.get(str(row_id), (float("nan"), float("nan")))
    return GeneResult(
        symbol=symbol or str(row_id),
        row_id=str(row_id),
        measured=True,
        base_mean=_safe_float(row.get("baseMean")),
        log2_fold_change=_safe_float(row.get("log2FoldChange")),
        lfc_se=_safe_float(row.get("lfcSE")),
        statistic=_safe_float(row.get("stat")),
        p_value=_safe_float(row.get("pvalue")),
        fdr=fdr,
        case_median=_safe_float(case_median),
        control_median=_safe_float(control_median),
        significant=bool(fdr is not None and fdr <= alpha),
        flags=[] if fdr is not None else ["no FDR: DESeq2 withheld it for this gene"],
    )


def _mann_whitney_table(
    linear: pd.DataFrame, assignment: GroupAssignment, *, log_scale: bool
) -> pd.DataFrame:
    """Two-sided Mann-Whitney per row with BH FDR; rows with no variation are left untested."""
    case = linear.loc[:, assignment.case_samples].to_numpy(dtype=float)
    control = linear.loc[:, assignment.control_samples].to_numpy(dtype=float)
    rows = list(linear.index)
    statistics: list[float] = []
    p_values: list[float] = []
    effects: list[float] = []
    case_medians: list[float] = []
    control_medians: list[float] = []
    for index in range(len(rows)):
        left = case[index][np.isfinite(case[index])]
        right = control[index][np.isfinite(control[index])]
        case_median = float(np.median(left)) if left.size else float("nan")
        control_median = float(np.median(right)) if right.size else float("nan")
        case_medians.append(case_median)
        control_medians.append(control_median)
        if left.size < MIN_SAMPLES_PER_GROUP or right.size < MIN_SAMPLES_PER_GROUP or (
            np.all(left == left[0]) and np.all(right == right[0]) and left[0] == right[0]
        ):
            statistics.append(float("nan"))
            p_values.append(float("nan"))
            effects.append(float("nan"))
            continue
        result = sp_stats.mannwhitneyu(left, right, alternative="two-sided")
        statistics.append(float(result.statistic))
        p_values.append(float(result.pvalue))
        if log_scale:
            effects.append(case_median - control_median)
        else:
            effects.append(float(math.log2((case_median + 1.0) / (control_median + 1.0))))
    table = pd.DataFrame(
        {
            "stat": statistics,
            "pvalue": p_values,
            "log2FoldChange": effects,
            "case_median": case_medians,
            "control_median": control_medians,
        },
        index=pd.Index(rows),
    )
    tested = table["pvalue"].notna()
    table["padj"] = np.nan
    if int(tested.sum()):
        table.loc[tested, "padj"] = multipletests(table.loc[tested, "pvalue"].to_numpy(), method="fdr_bh")[1]
    return table


def de_rank_test(
    matrix: ExpressionMatrix,
    assignment: GroupAssignment,
    *,
    genes: Sequence[str] = (),
    resolver: GeneResolver | None = None,
    alpha: float = 0.05,
    qc: QCReport | None = None,
    top_n: int = 10,
    min_per_group: int = RANK_TEST_MIN_PER_GROUP,
) -> DEResult:
    """Mann-Whitney rank test per gene: no distribution assumed, but it needs at least 8 samples a group."""
    if not 0 < alpha < 1:
        raise ValueError("alpha must be between 0 and 1")
    _check_floor(assignment, matrix.dataset_id)
    if min(assignment.n_case, assignment.n_control) < min_per_group:
        _refuse(
            f"the rank test needs at least {min_per_group} samples per group; this split has "
            f"{assignment.n_case} case(s) and {assignment.n_control} control(s)",
            what_to_do=(
                "A Mann-Whitney test on fewer samples cannot reach a meaningful p-value. Use a larger "
                "dataset, or report the per-group values descriptively without a test."
            ),
            dataset_id=matrix.dataset_id,
        )
    linear = _linear_values(matrix, assignment.samples)
    table = _mann_whitney_table(linear, assignment, log_scale=matrix.scale == "log")
    rows, missing = resolve_rows(matrix, genes, resolver)
    medians = _group_medians(linear, assignment)
    reported = [_rank_gene_result(symbol, rows[symbol], table, medians, alpha) for symbol in rows]
    reported.extend(
        GeneResult(symbol=symbol, measured=False, flags=["not_measured in this dataset"]) for symbol in missing
    )
    ordered = table.dropna(subset=["padj"]).sort_values("padj").head(max(0, min(top_n, MAX_GENES_REPORTED)))
    top = [_rank_gene_result(_row_symbol(matrix, row), row, table, medians, alpha) for row in ordered.index]
    tested = int(table["pvalue"].notna().sum())
    lambda_value = genomic_inflation(table["pvalue"].tolist())
    warnings_out = list(matrix.notes)
    if lambda_value is not None and lambda_value > LAMBDA_FLAG:
        warnings_out.append(
            f"genomic inflation lambda = {lambda_value:.2f} is above {LAMBDA_FLAG}: an unmodelled batch, "
            "composition or population difference is the usual cause"
        )
    return DEResult(
        method="mann_whitney",
        dataset_id=matrix.dataset_id or assignment.dataset_id,
        contrast=(
            f"{assignment.case_label} (case) versus {assignment.control_label} (control); a positive effect "
            "means higher in the case group"
        ),
        case_label=assignment.case_label,
        control_label=assignment.control_label,
        n_case=assignment.n_case,
        n_control=assignment.n_control,
        genes_tested=tested,
        significant_genes=int(table["padj"].le(alpha).sum()),
        alpha=alpha,
        genes=reported[:MAX_GENES_REPORTED],
        top_genes=top,
        lambda_inflation=_safe_float(lambda_value),
        lambda_flagged=bool(lambda_value is not None and lambda_value > LAMBDA_FLAG),
        covariates_used=[],
        covariates_skipped=[
            f"{field}: a rank test models no covariates, so it is reported only" for field in assignment.covariates
        ],
        outliers_flagged=list(qc.outliers) if qc is not None else [],
        qc=qc,
        warnings=warnings_out,
        notes=[
            "Mann-Whitney compares ranks, so it does not assume a distribution and no covariate is adjusted "
            "for. A difference it finds can still be driven by age, sex, batch or cell composition.",
            NOT_MEASURED_NOTE,
            TIER_NOTE,
        ],
        source_datasets=[matrix.dataset_id or assignment.dataset_id],
    )


def _rank_gene_result(
    symbol: str,
    row_id: str,
    table: pd.DataFrame,
    medians: Mapping[str, tuple[float, float]],
    alpha: float,
) -> GeneResult:
    """One row of a Mann-Whitney table as a GeneResult."""
    if row_id not in table.index:
        return GeneResult(symbol=symbol, row_id=str(row_id), measured=False, flags=["not_measured in this dataset"])
    row = table.loc[row_id]
    fdr = _safe_float(row.get("padj"))
    case_median, control_median = medians.get(str(row_id), (float("nan"), float("nan")))
    flags = [] if row.get("pvalue") == row.get("pvalue") else ["not tested: no variation or too few values"]
    return GeneResult(
        symbol=symbol or str(row_id),
        row_id=str(row_id),
        measured=True,
        log2_fold_change=_safe_float(row.get("log2FoldChange")),
        statistic=_safe_float(row.get("stat")),
        p_value=_safe_float(row.get("pvalue")),
        fdr=fdr,
        case_median=_safe_float(case_median),
        control_median=_safe_float(control_median),
        significant=bool(fdr is not None and fdr <= alpha),
        flags=flags,
    )


def _rank_alongside(
    matrix: ExpressionMatrix,
    assignment: GroupAssignment,
    rows: Mapping[str, str],
    alpha: float,
    wald_genes: Sequence[GeneResult],
) -> RankSummary:
    """The rank test run beside DESeq2 in a cohort of 20+ per group, and whether the two agree."""
    linear = _linear_values(matrix, assignment.samples)
    table = _mann_whitney_table(linear, assignment, log_scale=matrix.scale == "log")
    medians = _group_medians(linear, assignment)
    genes = [_rank_gene_result(symbol, row, table, medians, alpha) for symbol, row in rows.items()]
    by_symbol = {gene.symbol: gene for gene in genes}
    agree: list[str] = []
    for wald in wald_genes:
        other = by_symbol.get(wald.symbol)
        if other is None or wald.fdr is None or other.fdr is None:
            continue
        if wald.significant == other.significant:
            verdict = "significant" if wald.significant else "not significant"
            agree.append(f"{wald.symbol}: both tests agree ({verdict})")
        else:
            agree.append(
                f"{wald.symbol}: the Wald test says "
                f"{'significant' if wald.significant else 'not significant'} and the rank test says "
                f"{'significant' if other.significant else 'not significant'}; the weaker verdict is the safe one"
            )
    return RankSummary(
        genes_tested=int(table["pvalue"].notna().sum()),
        significant_genes=int(table["padj"].le(alpha).sum()),
        genes=genes[:MAX_GENES_REPORTED],
        agreement="; ".join(agree[:MAX_GENES_REPORTED]),
    )


# --------------------------------------------------------------------------- correlation


def correlate(
    matrix: ExpressionMatrix,
    assignment: GroupAssignment,
    *,
    gene_a: str,
    gene_b: str = "",
    sample_field: str = "",
    resolver: GeneResolver | None = None,
    method: Literal["spearman", "pearson"] = "spearman",
    min_n: int = MIN_CORRELATION_SAMPLES,
) -> CorrelationResult:
    """Correlate one gene with another gene or with a numeric sample field, across the confirmed samples."""
    if bool(gene_b) == bool(sample_field):
        raise ValueError("give either gene_b or sample_field, not both and not neither")
    if method not in ("spearman", "pearson"):
        raise ValueError("method must be 'spearman' or 'pearson'")
    linear = _linear_values(matrix, assignment.samples)
    values = np.log2(linear + 1.0) if matrix.scale != "log" else linear
    rows, missing = resolve_rows(matrix, [gene_a, gene_b] if gene_b else [gene_a], resolver)
    if missing:
        _refuse(
            f"{', '.join(missing)} is not in this dataset (not_measured)",
            what_to_do=NOT_MEASURED_NOTE,
            dataset_id=matrix.dataset_id,
        )
    left = values.loc[rows[gene_a]].to_numpy(dtype=float)
    warnings_out: list[str] = []
    if gene_b:
        right = values.loc[rows[gene_b]].to_numpy(dtype=float)
        right_label = f"{gene_b} (log2 expression)"
    else:
        raw = assignment.covariates.get(sample_field)
        if raw is None:
            _refuse(
                f"{sample_field!r} is not a covariate of the confirmed split",
                what_to_do=(
                    "Only fields the confirmed proposal carries can be correlated, so a human has seen them. "
                    "Add the field to the proposal's covariates and have the split confirmed again."
                ),
                dataset_id=matrix.dataset_id,
            )
        right = np.asarray([_numeric_or_nan(value) for value in raw], dtype=float)
        if not np.any(np.isfinite(right)):
            _refuse(
                f"the field {sample_field!r} holds no numeric values in these samples",
                what_to_do="Correlation needs a numeric field such as age, RIN or PMI.",
                dataset_id=matrix.dataset_id,
            )
        unusable = int(np.sum(~np.isfinite(right)))
        if unusable:
            warnings_out.append(f"{unusable} sample(s) have no numeric {sample_field!r} and were left out")
        right_label = f"{sample_field} (sample metadata)"
    usable = np.isfinite(left) & np.isfinite(right)
    n = int(np.sum(usable))
    if n < min_n:
        _refuse(
            f"only {n} sample(s) have both values; at least {min_n} are needed for a correlation",
            what_to_do="A correlation on a handful of samples is noise. Use a larger dataset.",
            dataset_id=matrix.dataset_id,
        )
    if n < UNDERPOWERED_BELOW * 3:
        warnings_out.append(f"{n} samples: exploratory, a single outlier can drive this coefficient")
    if method == "spearman":
        outcome = sp_stats.spearmanr(left[usable], right[usable])
        coefficient, p_value = float(outcome.statistic), float(outcome.pvalue)
    else:
        outcome = sp_stats.pearsonr(left[usable], right[usable])
        coefficient, p_value = float(outcome.statistic), float(outcome.pvalue)
    return CorrelationResult(
        dataset_id=matrix.dataset_id or assignment.dataset_id,
        method=method,
        left=f"{gene_a} (log2 expression)",
        right=right_label,
        n=n,
        coefficient=_safe_float(coefficient),
        p_value=_safe_float(p_value),
        group_scope=(
            f"{assignment.n_case} {assignment.case_label} and {assignment.n_control} "
            f"{assignment.control_label} samples pooled"
        ),
        warnings=warnings_out,
        source_datasets=[matrix.dataset_id or assignment.dataset_id],
    )


def _numeric_or_nan(value: str) -> float:
    """The first number in a metadata string (GEO writes "age: 72 years"), or NaN when there is none."""
    match = re.search(r"-?[0-9]+(?:\.[0-9]+)?", str(value or ""))
    return float(match.group(0)) if match else float("nan")


# --------------------------------------------------------------------------- combining datasets


def combine_results(
    gene: str,
    effects: Sequence[Mapping[str, Any]],
    *,
    datasets_tried: int,
    alpha: float = 0.05,
) -> CombinedResult:
    """Put one gene's effects from several datasets side by side, always with the denominator.

    This is not a meta-analysis of independent replications: the datasets differ in tissue, platform and
    pipeline, and a confound they share repeats rather than cancels. The combined Z is a summary of
    direction agreement, nothing stronger, and the number of datasets TRIED is reported next to it.
    """
    usable = [effect for effect in effects if effect.get("measured", True)]
    directions = [str(effect.get("direction") or "none") for effect in usable]
    ups = directions.count("up")
    downs = directions.count("down")
    significant = sum(1 for effect in usable if bool(effect.get("significant")))
    if ups and downs:
        agreement = f"mixed: {ups} dataset(s) up, {downs} down"
    elif ups:
        agreement = f"all {ups} measured dataset(s) point up (higher in the case group)"
    elif downs:
        agreement = f"all {downs} measured dataset(s) point down (lower in the case group)"
    else:
        agreement = "no dataset shows a direction"

    z_values: list[float] = []
    weights: list[float] = []
    for effect in usable:
        p_value = _safe_float(effect.get("p_value"))
        direction = str(effect.get("direction") or "none")
        n = float(effect.get("n_case") or 0) + float(effect.get("n_control") or 0)
        if p_value is None or not 0 < p_value <= 1 or direction == "none" or n <= 0:
            continue
        sign = 1.0 if direction == "up" else -1.0
        z_values.append(sign * float(sp_stats.norm.isf(min(max(p_value / 2, 1e-300), 0.5))))
        weights.append(math.sqrt(n))
    combined_z: float | None = None
    combined_p: float | None = None
    if len(z_values) >= 2:
        total = math.sqrt(sum(weight**2 for weight in weights))
        if total > 0:
            combined_z = float(sum(w * z for w, z in zip(weights, z_values, strict=True)) / total)
            combined_p = float(2 * sp_stats.norm.sf(abs(combined_z)))

    # The denominator can never be smaller than the number of datasets actually shown. Compute it once,
    # here, so the sentence a model quotes and the structured field can never disagree.
    tried = max(datasets_tried, len({str(effect.get("dataset_id") or "") for effect in usable}))

    caveats = [
        f"{tried} dataset(s) were tried, {len(usable)} measured the gene and {significant} called it "
        f"significant at FDR <= {alpha}. Read any claim against that denominator.",
        "These datasets are not independent replications: they differ in tissue, platform, pipeline and "
        "cohort, and a shared confound (age, post-mortem interval, cell composition) repeats across them.",
        "The combined Z weights each dataset by the square root of its sample size and summarises direction "
        "agreement only. It is not a published meta-analysis and must not be reported as one.",
        TIER_NOTE,
    ]
    if ups and downs:
        caveats.append("The directions disagree, so there is no consistent effect to report.")
    if len(usable) < 2:
        caveats.append("Fewer than two datasets measured this gene, so nothing was combined.")
    return CombinedResult(
        gene=gene,
        datasets_tried=tried,
        datasets_with_result=len(usable),
        datasets_significant=significant,
        direction_agreement=agreement,
        combined_z=combined_z,
        combined_p=combined_p,
        effects=[dict(effect) for effect in effects],
        caveats=caveats,
        source_datasets=sorted({str(effect.get("dataset_id") or "") for effect in effects if effect.get("dataset_id")}),
    )


def direction_of(
    log2_fold_change: float | None, fdr: float | None, alpha: float = 0.05
) -> Literal["up", "down", "none"]:
    """Which way a gene moved, only when the change is significant and has a sign."""
    if log2_fold_change is None or fdr is None or fdr > alpha or log2_fold_change == 0:
        return "none"
    return "up" if log2_fold_change > 0 else "down"
