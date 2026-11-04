"""Builders for the agent-5 statistics tests (contract 13, 13.1, 13.2, 13.3, 13.4).

Everything here is small and synthetic: a few hundred rows by a few dozen columns, generated from a fixed
seed, so every number in a test is reproducible and nothing is downloaded. The matrices deliberately carry
the rows the guards look for - the four brain markers (RBFOX3, GFAP, MBP, AIF1), XIST and the eight
Y-chromosome genes - because a matrix without them silently skips the composition and sex checks.

The GEO series built here is the clean case on purpose: `propose_groups` must return it with no blocks, so
that a test can confirm it and then attack the confirmation gate itself rather than tripping over 13.1.
"""
from __future__ import annotations

import gzip
import io
from collections.abc import Mapping, Sequence
from typing import Any

import httpx
import numpy as np
import pandas as pd

from bioagents.genomics.geo import SampleRecord
from bioagents.genomics.groups import GroupProposal, GroupRule, confirm_proposal, propose_groups
from bioagents.genomics.stats import (
    BRAIN_MARKERS,
    XIST_SYMBOL,
    Y_GENE_SYMBOLS,
    ExpressionMatrix,
    GroupAssignment,
    matrix_from_frame,
)
from tests.genomics.helpers import Router, soft_series, text_response

CASE_LABEL = "Alzheimer's disease"
CONTROL_LABEL = "normal"
ACCESSION = "GSE100001"
BRAIN_TITLE = "Postmortem hippocampus expression"
PLAIN_TITLE = "Whole blood leukocyte expression"
PLAIN_SOURCE = "whole blood"

FILLER_GENES: tuple[str, ...] = tuple(f"ABC{index:04d}" for index in range(120))
MARKER_GENES: tuple[str, ...] = tuple(BRAIN_MARKERS)
SEX_GENES: tuple[str, ...] = (XIST_SYMBOL, *Y_GENE_SYMBOLS)
NAMED_GENES: tuple[str, ...] = ("APOE", "TREM2", "MAPT")
ROW_IDS: tuple[str, ...] = (*FILLER_GENES, *MARKER_GENES, *SEX_GENES, *NAMED_GENES)

CONFIRMED_BY = "a human reviewer"


# --------------------------------------------------------------------------- samples and metadata


def case_gsm(index: int) -> str:
    return f"GSM30{index:04d}"


def control_gsm(index: int) -> str:
    return f"GSM40{index:04d}"


def sex_of(gsm: str, index: int, reported: Mapping[str, str] | None = None) -> str:
    """Reported sex label: alternating F/M unless the caller overrides this sample."""
    override = (reported or {}).get(gsm)
    return override if override is not None else ("F" if index % 2 == 0 else "M")


def series_samples(
    *,
    n_case: int = 8,
    n_control: int = 8,
    region: str = "hippocampus",
    reported_sex: Mapping[str, str] | None = None,
) -> list[SampleRecord]:
    """A clean case/control series: one sample per donor, one platform, diagnosis/region/age/sex reported."""
    samples: list[SampleRecord] = []
    for index in range(n_case):
        gsm = case_gsm(index)
        samples.append(
            SampleRecord(
                gsm=gsm,
                title=f"case {index}",
                characteristics=[
                    f"diagnosis: {CASE_LABEL}",
                    f"brain region: {region}",
                    f"age: {70 + index}",
                    f"sex: {sex_of(gsm, index, reported_sex)}",
                ],
                platform_id="GPL11154",
                raw={"source_name": region},
            )
        )
    for index in range(n_control):
        gsm = control_gsm(index)
        samples.append(
            SampleRecord(
                gsm=gsm,
                title=f"control {index}",
                characteristics=[
                    f"diagnosis: {CONTROL_LABEL}",
                    f"brain region: {region}",
                    f"age: {68 + index}",
                    f"sex: {sex_of(gsm, index, reported_sex)}",
                ],
                platform_id="GPL11154",
                raw={"source_name": region},
            )
        )
    return samples


def series_soft(
    *,
    n_case: int = 8,
    n_control: int = 8,
    accession: str = ACCESSION,
    title: str = BRAIN_TITLE,
    region: str = "hippocampus",
    reported_sex: Mapping[str, str] | None = None,
) -> str:
    """The same series as SOFT text, so `inspect_geo_series` produces it with its own `data_hash`."""
    blocks: list[dict[str, Any]] = []
    for sample in series_samples(
        n_case=n_case, n_control=n_control, region=region, reported_sex=reported_sex
    ):
        blocks.append(
            {
                "gsm": sample.gsm,
                "title": sample.title,
                "characteristics": list(sample.characteristics),
                "source_name": sample.raw.get("source_name"),
                "platform_id": sample.platform_id,
            }
        )
    return soft_series(
        accession,
        title=title,
        summary="RNA-seq of postmortem tissue, one sample per donor.",
        series_type="Expression profiling by high throughput sequencing",
        platform_ids=("GPL11154",),
        samples=blocks,
    )


def case_rule(label: str = "case") -> GroupRule:
    return GroupRule(label=label, field="diagnosis", equals=[CASE_LABEL])


def control_rule(label: str = "control") -> GroupRule:
    return GroupRule(label=label, field="diagnosis", equals=[CONTROL_LABEL])


def confirmed(
    detail: Any,
    *,
    covariates: Sequence[str] = ("age", "sex"),
    case_label: str = "case",
    control_label: str = "control",
) -> GroupProposal:
    """A proposal for this series, checked by code and then confirmed the way a human would."""
    proposal = propose_groups(detail, case_rule(case_label), control_rule(control_label), covariates)
    assert proposal.blocks == [], proposal.blocks  # the fixture must be a clean split, not a blocked one
    return confirm_proposal(proposal, confirmed_by=CONFIRMED_BY)


# --------------------------------------------------------------------------- matrices


def _base_level(gene: str, sex: str) -> float:
    """The level a row sits at before noise: XIST and the Y genes encode the sample's biological sex."""
    if gene == XIST_SYMBOL:
        return 400.0 if sex == "female" else 2.0
    if gene in Y_GENE_SYMBOLS:
        return 2.0 if sex == "female" else 150.0
    if gene in MARKER_GENES:
        return 300.0
    return 200.0


def expression_frame(
    samples: Sequence[str],
    *,
    sexes: Mapping[str, str] | None = None,
    case_samples: Sequence[str] = (),
    signal_genes: Sequence[str] = (),
    signal_log2: float = 0.0,
    all_genes_up_in_cases: float = 0.0,
    library_scale: Mapping[str, float] | None = None,
    marker_log2_shift: Mapping[str, float] | None = None,
    rows: Sequence[str] = ROW_IDS,
    seed: int = 7,
    integer: bool = True,
) -> pd.DataFrame:
    """A genes-by-samples table with the knobs each guard needs, from a fixed seed."""
    rng = np.random.default_rng(seed)
    sex_map = dict(sexes or {})
    cases = set(case_samples)
    scales = dict(library_scale or {})
    marker_shift = dict(marker_log2_shift or {})
    columns: dict[str, Any] = {}
    for sample in samples:
        sex = sex_map.get(sample, "female")
        values: list[float] = []
        for gene in rows:
            level = _base_level(gene, sex)
            if gene in signal_genes and sample in cases:
                level *= 2.0**signal_log2
            if gene in marker_shift and sample in cases:
                level *= 2.0 ** marker_shift[gene]
            if all_genes_up_in_cases and sample in cases:
                level *= 2.0**all_genes_up_in_cases
            noise = 1.0 + 0.08 * float(rng.standard_normal())
            values.append(max(level * noise, 0.5) * scales.get(sample, 1.0))
        array = np.asarray(values, dtype=float)
        columns[sample] = np.rint(array).astype(np.int64) if integer else array + 0.5
    return pd.DataFrame(columns, index=pd.Index(list(rows), name="GeneID"))


def counts_matrix(
    samples: Sequence[str],
    *,
    dataset_id: str = ACCESSION,
    source: str = "NCBI-generated RNA-seq counts (test fixture)",
    **kwargs: Any,
) -> ExpressionMatrix:
    """An integer-counts ExpressionMatrix (what `de_rnaseq_counts` is allowed to see)."""
    return matrix_from_frame(
        expression_frame(samples, **kwargs), dataset_id=dataset_id, source=source
    )


def linear_matrix(
    samples: Sequence[str],
    *,
    dataset_id: str = ACCESSION,
    source: str = "submitter-normalised TPM (test fixture)",
    **kwargs: Any,
) -> ExpressionMatrix:
    """A non-integer, TPM-like matrix: fine for the rank test, refused by `de_rnaseq_counts`."""
    kwargs.setdefault("integer", False)
    return matrix_from_frame(
        expression_frame(samples, **kwargs), dataset_id=dataset_id, source=source
    )


def sex_map_for(samples: Sequence[str], biological: Mapping[str, str] | None = None) -> dict[str, str]:
    """Biological sex per sample, alternating female/male to match the reported labels of `series_samples`."""
    out: dict[str, str] = {}
    for sample in samples:
        index = int(sample[-4:])
        out[sample] = "female" if index % 2 == 0 else "male"
    out.update(biological or {})
    return out


def assignment(
    *,
    n_case: int = 8,
    n_control: int = 8,
    case_label: str = "case",
    control_label: str = "control",
    covariates: Mapping[str, Sequence[str]] | None = None,
) -> GroupAssignment:
    """A GroupAssignment built directly, for the guards that sit below the confirmation gate."""
    cases = [case_gsm(index) for index in range(n_case)]
    controls = [control_gsm(index) for index in range(n_control)]
    samples = cases + controls
    covariate_values = {
        field: list(values) for field, values in (covariates or {}).items()
    }
    return GroupAssignment(
        case_label=case_label,
        control_label=control_label,
        samples=samples,
        n_case=n_case,
        covariates=covariate_values,
        origin="built directly in a test",
        proposal_id="test-proposal",
        proposal_hash="p-hash",
        data_hash="d-hash",
        dataset_id=ACCESSION,
    )


def reported_sex_covariate(samples: Sequence[str], reported: Mapping[str, str] | None = None) -> list[str]:
    """The `sex` covariate column the GEO metadata would carry for these samples."""
    values: list[str] = []
    for sample in samples:
        index = int(sample[-4:])
        values.append(sex_of(sample, index, reported))
    return values


# --------------------------------------------------------------------------- HTTP routes


def counts_tsv_gz(frame: pd.DataFrame) -> bytes:
    """The NCBI-generated counts matrix as the gzipped TSV `load_ncbi_counts` expects."""
    buffer = io.StringIO()
    frame.to_csv(buffer, sep="\t")
    return gzip.compress(buffer.getvalue().encode("utf-8"))


def geo_stats_router(
    soft_text: str,
    counts: bytes | None,
    *,
    extra: Mapping[str, Any] | None = None,
) -> Router:
    """Serves the SOFT text, the HEAD counts check and the gzipped counts file for one series."""

    def download(request: httpx.Request) -> httpx.Response:
        if counts is None:
            return httpx.Response(404)
        if request.method == "HEAD":
            return httpx.Response(200)
        return httpx.Response(200, content=counts, headers={"content-type": "application/octet-stream"})

    routes: dict[str, Any] = {
        "www.ncbi.nlm.nih.gov/geo/query/acc.cgi": text_response(soft_text),
        "www.ncbi.nlm.nih.gov/geo/download": download,
    }
    routes.update(extra or {})
    return Router(routes)
