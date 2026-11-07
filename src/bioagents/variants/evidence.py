"""Agent 7's evidence summary: pure code, fixed templates, no LLM (contract 15.2).

Every statement is written from a fixed template and passes the banned-word check (15.0). ClinVar's
classification is quoted and attributed, never assigned here. ACMG codes are only *suggested*, each with a
question mark and its reason; there is never a final classification. Conflicts are listed by code:
ClinVar's own conflicting flag, a ClinVar "Pathogenic"-type label on a variant whose gnomAD filtering allele
frequency is above `Settings.variant_common_af`, and predictors pointing in opposite directions under the
`Settings` cutoffs. A source that was not observed, not queried or failed is a gap, never "benign".
"""
from __future__ import annotations

import logging
import re
from collections.abc import Mapping, Sequence
from typing import Any, Literal

from pydantic import BaseModel

from bioagents.config import Settings
from bioagents.variants.clinvar import LIMITED_REVIEW_LABEL, is_limited_review
from bioagents.variants.models import (
    DISCLAIMER,
    ClinVarRecord,
    EvidenceTier,
    NormalisedVariant,
    PopulationFrequency,
    VepAnnotation,
    checked_statement,
    combined_licence,
    masked_foreign,
    require_agreement,
)

logger = logging.getLogger(__name__)

EVIDENCE_TOOL_VERSION = "bioagents.variants.evidence/0.1"

# Item sources. Only the first three are dossier facts (15.2: ClinVar, gnomAD frequency, VEP consequence).
SOURCE_CLINVAR = "ClinVar"
SOURCE_GNOMAD = "gnomAD"
SOURCE_VEP_CONSEQUENCE = "Ensembl VEP consequence"
SOURCE_NORMALISATION = "normalisation"
SOURCE_ALPHAMISSENSE = "AlphaMissense"
SOURCE_CADD = "CADD"
SOURCE_SPLICEAI = "SpliceAI"
DOSSIER_SOURCES = frozenset({SOURCE_CLINVAR, SOURCE_GNOMAD, SOURCE_VEP_CONSEQUENCE})

# Lookup names accepted in `lookup_errors`.
LOOKUPS = ("clinvar", "gnomad", "vep")

_CLINVAR_PATHOGENIC_RE = re.compile(r"\bpathogenic\b", re.IGNORECASE)  # "Pathogenic", "Likely pathogenic"
# AlphaMissense classes as VEP and the AFDB CSV write them.
_AM_HIGH = frozenset({"likely_pathogenic", "lpath"})
_AM_LOW = frozenset({"likely_benign", "lben"})
_SUGGESTION_NOTE = "A suggestion for a curator to weigh, not a classification."

Signal = Literal["high", "low", "middle"]


class EvidenceItem(BaseModel):
    """One templated statement, with its source, tier, the value it reports, and that source's licence."""

    source: str
    tier: EvidenceTier
    statement: str
    value: Any
    licence: str
    commercial_use_ok: bool


class VariantEvidence(BaseModel):
    """Everything agent 7 knows about one variant, in templated statements; never a classification."""

    variant: NormalisedVariant
    clinvar: list[ClinVarRecord]
    frequency: PopulationFrequency | None
    vep: VepAnnotation | None
    items: list[EvidenceItem]
    acmg_code_suggestions: list[str]
    conflicts: list[str]
    gaps: list[str]
    disclaimer: str


# ----------------------------------------------------------------------------- wording helpers


def _quoted(label: str) -> str:
    """A database label made safe to sit inside our double-quoted attribution."""
    text = " ".join(str(label).split()).replace('"', "'")
    return text if len(text) <= 200 else text[:197] + "..."


def variant_label(variant: NormalisedVariant) -> str:
    """The variant named in every statement: MANE c. (and p.) when known, always the GRCh38 g."""
    parts = [variant.hgvs_c] if variant.hgvs_c else []
    if variant.hgvs_p:
        parts.append(variant.hgvs_p)
    parts.append(f"{variant.hgvs_g} (GRCh38)")
    return parts[0] if len(parts) == 1 else f"{parts[0]} ({'; '.join(parts[1:])})"


def _item(source: str, tier: EvidenceTier, statement: str, value: Any, *licence_keys: str) -> EvidenceItem:
    """An evidence item whose statement has passed the banned-word check."""
    licence = combined_licence(*licence_keys)
    return EvidenceItem(
        source=source, tier=tier, statement=checked_statement(statement), value=value,
        licence=licence.licence, commercial_use_ok=licence.commercial_use_ok,
    )


def _stars(record: ClinVarRecord) -> str:
    return f"{record.stars} star{'' if record.stars == 1 else 's'}"


# ----------------------------------------------------------------------------- templates


def _normalisation_item(variant: NormalisedVariant) -> EvidenceItem:
    """Which services read the allele, and how they agreed."""
    names = " and ".join(variant.services) or "no named service"
    text = f"{names} read this variant as {variant.hgvs_g} on GRCh38 (agreement: {variant.agreement})."
    if variant.hgvs_c:
        text += f" MANE Select: {variant.hgvs_c}" + (f", protein {variant.hgvs_p}." if variant.hgvs_p else ".")
    keys = [k for s, k in (("ClinGen Allele Registry", "clingen"), ("VariantValidator", "variantvalidator"),
                           ("Mutalyzer", "mutalyzer")) if s in variant.services]
    value = {"hgvs_g": variant.hgvs_g, "hgvs_c": variant.hgvs_c, "hgvs_p": variant.hgvs_p,
             "agreement": variant.agreement, "services": list(variant.services)}
    return _item(SOURCE_NORMALISATION, "database", text, value, *(keys or ["clingen"]))


def clinvar_record_statement(record: ClinVarRecord) -> str:
    """The one fixed template quoting a ClinVar record with its stars and release (shared with `tools.py`, 17.8)."""
    text = (
        f'ClinVar classification: "{_quoted(record.classification)}"; '
        f'ClinVar review status: "{_quoted(record.review_status)}" ({_stars(record)}); record '
        f"{record.accession}, {record.release}. Quoted from ClinVar, not a classification made by this agent."
    )
    if is_limited_review(record):
        text += f" {LIMITED_REVIEW_LABEL.capitalize()} (0-1 stars): not a settled classification."
    if record.conflicting:
        text += " ClinVar reports conflicting submissions for this record."
    return text


def clinvar_statement(variant: NormalisedVariant, record: ClinVarRecord) -> str:
    """The ClinVar template prefixed with the variant it is about."""
    return f"{variant_label(variant)}: {clinvar_record_statement(record)}"


def _clinvar_item(variant: NormalisedVariant, record: ClinVarRecord) -> EvidenceItem:
    value = {
        "variation_id": record.variation_id, "accession": record.accession,
        "classification": record.classification, "review_status": record.review_status,
        "stars": record.stars, "limited_review": is_limited_review(record), "conflicting": record.conflicting,
        "conditions": record.conditions[:10], "last_evaluated": record.last_evaluated, "release": record.release,
    }
    return _item(SOURCE_CLINVAR, "database", clinvar_statement(variant, record), value, "clinvar")


def _counts_text(label: str, counts: Any) -> str:
    low, high = counts.af_ci95
    return (
        f"{label} AC {counts.ac:,} / AN {counts.an:,}, AF {counts.af:.3g} (Wilson 95% CI {low:.3g} to {high:.3g})"
    )


def frequency_statement(variant: NormalisedVariant, freq: PopulationFrequency, common_af: float) -> str:
    """The fixed template for an observed gnomAD frequency, with its release."""
    sets = [_counts_text(name, block) for name, block in (("exomes", freq.exome), ("genomes", freq.genome)) if block]
    text = f"{variant_label(variant)}: {freq.release}, variant {freq.gnomad_id}: "
    text += "; ".join(sets) if sets else "observed, with no allele counts returned"
    text += "."
    if freq.faf95_max is not None:
        side = "above" if freq.faf95_max > common_af else "at or below"
        text += (
            f" Filtering allele frequency (95%, highest group) {freq.faf95_max:.3g}, {side} the {common_af:g} "
            "threshold set in Settings."
        )
    if freq.filters:
        text += f" gnomAD quality filters on this site: {', '.join(freq.filters[:6])}."
    return text + " Frequency is context, not grounds for exclusion: gnomAD is not a disease-free control set."


def _frequency_item(variant: NormalisedVariant, freq: PopulationFrequency, common_af: float) -> EvidenceItem:
    value = {
        "gnomad_id": freq.gnomad_id, "dataset": freq.dataset, "release": freq.release,
        "exome": freq.exome.model_dump() if freq.exome else None,
        "genome": freq.genome.model_dump() if freq.genome else None,
        "faf95_max": freq.faf95_max, "common_af_threshold": common_af, "filters": freq.filters[:10],
    }
    return _item(SOURCE_GNOMAD, "database", frequency_statement(variant, freq, common_af), value, "gnomad")


def consequence_statement(variant: NormalisedVariant, vep: VepAnnotation, release: str | None) -> str:
    """The fixed template for VEP's consequence on the chosen transcript, with the Ensembl release."""
    terms = ", ".join(vep.consequence_terms) or "none given"
    where = vep.transcript or "no transcript (intergenic)"
    protein = f"; protein change {vep.hgvs_p}" if vep.hgvs_p else ""
    return (
        f"{variant_label(variant)}: Ensembl VEP consequence on {where}: {terms}{protein} "
        f"(Ensembl release {release or 'not stated'})."
    )


def _consequence_item(variant: NormalisedVariant, vep: VepAnnotation, release: str | None) -> EvidenceItem:
    value = {
        "transcript": vep.transcript, "consequence_terms": vep.consequence_terms, "hgvs_p": vep.hgvs_p,
        "most_severe_across_all_transcripts": vep.most_severe_consequence, "ensembl_release": release,
    }
    return _item(SOURCE_VEP_CONSEQUENCE, "database", consequence_statement(variant, vep, release), value, "ensembl")


# ----------------------------------------------------------------------------- predictors


def _band_text(value: float, low: float, high: float) -> str:
    if value >= high:
        return f"at or above the {high:g} cutoff"
    if value < low:
        return f"below the {low:g} cutoff"
    return f"between the {low:g} and {high:g} cutoffs"


def _predictor_items(
    variant: NormalisedVariant, vep: VepAnnotation, settings: Settings,
) -> tuple[list[EvidenceItem], dict[str, Signal]]:
    """Prediction items and each predictor's direction under the Settings cutoffs.

    SpliceAI only ever counts as "high": a low splice score says nothing about a missense effect, so it
    cannot oppose a missense predictor.
    """
    items: list[EvidenceItem] = []
    signals: dict[str, Signal] = {}
    if vep.alphamissense is not None:
        label = vep.alphamissense_class or "no class given"
        items.append(_item(
            SOURCE_ALPHAMISSENSE, "computational_prediction",
            f'{variant_label(variant)}: AlphaMissense class: "{_quoted(label)}" (score {vep.alphamissense:.4g}). A computational '
            "prediction, never evidence on its own.",
            {"score": vep.alphamissense, "class": vep.alphamissense_class}, "alphamissense",
        ))
        lowered = label.lower()
        signals[SOURCE_ALPHAMISSENSE] = "high" if lowered in _AM_HIGH else "low" if lowered in _AM_LOW else "middle"
    if vep.cadd_phred is not None:
        low, high = settings.variant_cadd_phred_cutoffs
        items.append(_item(
            SOURCE_CADD, "computational_prediction",
            f"{variant_label(variant)}: CADD PHRED {vep.cadd_phred:.3g}, {_band_text(vep.cadd_phred, low, high)} set in Settings. A "
            "computational prediction.",
            {"phred": vep.cadd_phred, "cutoffs": [low, high]}, "cadd",
        ))
        signals[SOURCE_CADD] = "high" if vep.cadd_phred >= high else "low" if vep.cadd_phred < low else "middle"
    deltas = [v for k, v in (vep.spliceai or {}).items() if k.startswith("DS_")]
    if deltas:
        cutoffs = sorted(settings.variant_spliceai_cutoffs)
        top = max(deltas)
        reached = [c for c in cutoffs if top >= c]
        where = f"at or above the {reached[-1]:g} cutoff" if reached else f"below the lowest cutoff {cutoffs[0]:g}"
        items.append(_item(
            SOURCE_SPLICEAI, "computational_prediction",
            f"{variant_label(variant)}: SpliceAI highest delta score {top:.2f}, {where} ({'/'.join(f'{c:g}' for c in cutoffs)} set in "
            "Settings). A computational prediction.",
            {"scores": dict(vep.spliceai or {}), "max_delta": top, "cutoffs": cutoffs}, "spliceai",
        ))
        if reached:
            signals[SOURCE_SPLICEAI] = "high"
    return items, signals


def _signal_text(name: str, vep: VepAnnotation) -> str:
    if name == SOURCE_ALPHAMISSENSE:
        return f'AlphaMissense class: "{_quoted(vep.alphamissense_class or "")}"'
    if name == SOURCE_CADD:
        return f"CADD PHRED {vep.cadd_phred:.3g}"
    deltas = [v for k, v in (vep.spliceai or {}).items() if k.startswith("DS_")]
    return f"SpliceAI highest delta {max(deltas):.2f}"


def _listed(names: Sequence[str], vep: VepAnnotation) -> str:
    return ", ".join(_signal_text(n, vep) for n in names)


def _reach(names: Sequence[str]) -> str:
    return "reaches its high cutoff" if len(names) == 1 else "reach their high cutoffs"


def _fall(names: Sequence[str]) -> str:
    return "falls below its low cutoff" if len(names) == 1 else "fall below their low cutoffs"


def _predictor_findings(
    vep: VepAnnotation, signals: Mapping[str, Signal]
) -> tuple[list[str], list[str]]:
    """(ACMG suggestions, conflicts) from the predictors' directions."""
    high = [n for n, s in signals.items() if s == "high"]
    low = [n for n, s in signals.items() if s == "low"]
    if high and low:
        conflict = f"Predictors disagree: {_listed(high, vep)} {_reach(high)} while {_listed(low, vep)} {_fall(low)}."
        return [], [conflict]
    if high:
        return [
            f"PP3? {_listed(high, vep)} {_reach(high)} and no predictor is below its low cutoff (concordant "
            f"computational predictions). {_SUGGESTION_NOTE}"
        ], []
    splice_scored = any(k.startswith("DS_") for k in (vep.spliceai or {}))
    if low and splice_scored and SOURCE_SPLICEAI not in signals:  # SpliceAI scored and below its lowest cutoff
        return [
            f"BP4? {_listed(low, vep)} {_fall(low)}, no predictor reaches its high cutoff, and SpliceAI is below "
            f"its lowest cutoff. {_SUGGESTION_NOTE}"
        ], []
    return [], []


# ----------------------------------------------------------------------------- the summary


def _clinvar_part(
    variant: NormalisedVariant, clinvar: Sequence[ClinVarRecord], error: str | None
) -> tuple[list[EvidenceItem], list[str], list[str]]:
    """(items, conflicts, gaps) from the ClinVar records."""
    if error is not None:
        return [], [], [f"ClinVar lookup failed ({masked_foreign(error)}); nothing is concluded from ClinVar."]
    if not clinvar:
        return [], [], ["No ClinVar germline record was found for this allele; absence from ClinVar is not evidence either way."]
    ordered = sorted(clinvar, key=lambda r: -r.stars)
    items = [_clinvar_item(variant, r) for r in ordered]
    conflicts = [f"ClinVar reports conflicting submissions for record {r.accession}." for r in ordered if r.conflicting]
    gaps = [
        f"ClinVar record {r.accession} has limited review ({_stars(r)}): not a settled classification."
        for r in ordered if is_limited_review(r)
    ]
    return items, conflicts, gaps


def _frequency_part(
    variant: NormalisedVariant, clinvar: Sequence[ClinVarRecord], freq: PopulationFrequency | None,
    error: str | None, common_af: float,
) -> tuple[list[EvidenceItem], list[str], list[str], list[str]]:
    """(items, suggestions, conflicts, gaps) from gnomAD."""
    if error is not None:
        return [], [], [], [f"gnomAD lookup failed or was not possible ({masked_foreign(error)}); frequency is unknown, not low."]
    if freq is None:
        if not variant.gnomad_id:
            return [], [], [], ["No gnomAD-style id, so gnomAD was not asked; frequency is unknown, not low."]
        suggestion = (
            f"PM2_supporting? {variant.gnomad_id} is not observed in gnomAD r4. Not observed is not the same as "
            f"harmless, and not the same as absent from the population; disease-specific rules apply. {_SUGGESTION_NOTE}"
        )
        gap = f"{variant.gnomad_id} is not observed in gnomAD r4; that is context only, never a reason to dismiss it."
        return [], [suggestion], [], [gap]
    items = [_frequency_item(variant, freq, common_af)]
    suggestions: list[str] = []
    conflicts: list[str] = []
    gaps = [f"gnomAD warning: {masked_foreign(w)}" for w in freq.warnings[:3]]  # data plus a warning stays a success
    if freq.faf95_max is not None and freq.faf95_max > common_af:
        suggestions.append(
            f"BS1? gnomAD r4 filtering allele frequency {freq.faf95_max:.3g} is above the {common_af:g} threshold "
            "set in Settings; whether that is too common depends on the disease's prevalence and penetrance. "
            f"{_SUGGESTION_NOTE}"
        )
        for record in clinvar:
            if _CLINVAR_PATHOGENIC_RE.search(record.classification):
                conflicts.append(
                    f'ClinVar record {record.accession} is quoted as ClinVar: "{_quoted(record.classification)}", '
                    f"but the gnomAD r4 filtering allele frequency {freq.faf95_max:.3g} is above the {common_af:g} "
                    "threshold set in Settings."
                )
    elif freq.faf95_max is None:
        gaps.append("gnomAD returned no filtering allele frequency, so the common-variant check was not made.")
    return items, suggestions, conflicts, gaps


def _vep_part(
    variant: NormalisedVariant, vep: VepAnnotation | None, error: str | None, release: str | None,
    settings: Settings,
) -> tuple[list[EvidenceItem], list[str], list[str], list[str]]:
    """(items, suggestions, conflicts, gaps) from VEP and its predictor scores."""
    if error is not None:
        return [], [], [], [f"VEP lookup failed ({masked_foreign(error)}); no consequence or predictor scores are available."]
    if vep is None:
        return [], [], [], ["VEP returned no annotation for this allele; no consequence or predictor scores."]
    items = [_consequence_item(variant, vep, release)]
    gaps: list[str] = []
    if "missense_variant" not in vep.consequence_terms:
        gaps.append("AlphaMissense not applied: it covers missense substitutions only.")
    elif vep.alphamissense is None:
        gaps.append("No AlphaMissense score was returned for this missense change (not scored is not low).")
    if vep.cadd_phred is None:
        gaps.append("No CADD score was returned.")
    if not vep.spliceai:
        gaps.append("No SpliceAI score was returned.")
    predictor_items, signals = _predictor_items(variant, vep, settings)
    suggestions, conflicts = _predictor_findings(vep, signals)
    return items + predictor_items, suggestions, conflicts, gaps


def summarise_evidence(
    variant: NormalisedVariant,
    clinvar: Sequence[ClinVarRecord],
    frequency: PopulationFrequency | None,
    vep: VepAnnotation | None,
    *,
    settings: Settings,
    lookup_errors: Mapping[str, str] | None = None,
    vep_release: str | None = None,
) -> VariantEvidence:
    """Turn one variant's ClinVar, gnomAD and VEP data into templated statements; never a classification.

    `lookup_errors` names lookups ("clinvar", "gnomad", "vep") that failed, so a failure is reported as a
    gap and is never mistaken for "not observed" (which alone may suggest PM2_supporting?). `vep_release`
    is the Ensembl release quoted in the consequence statement. Refuses a `disagree` variant.
    """
    require_agreement(variant)
    errors = dict(lookup_errors or {})
    unknown = set(errors) - set(LOOKUPS)
    if unknown:
        raise ValueError(f"unknown lookup names in lookup_errors: {sorted(unknown)}")
    common_af = settings.variant_common_af

    items = [_normalisation_item(variant)]
    suggestions: list[str] = []
    conflicts: list[str] = []
    gaps: list[str] = []
    if variant.agreement == "single_source":
        gaps.append("Only one normaliser answered, so the allele reading is not cross-checked.")

    cv_items, cv_conflicts, cv_gaps = _clinvar_part(variant, clinvar, errors.get("clinvar"))
    fq_items, fq_suggestions, fq_conflicts, fq_gaps = _frequency_part(
        variant, clinvar, frequency, errors.get("gnomad"), common_af
    )
    vp_items, vp_suggestions, vp_conflicts, vp_gaps = _vep_part(
        variant, vep, errors.get("vep"), vep_release, settings
    )
    items += cv_items + fq_items + vp_items
    suggestions += fq_suggestions + vp_suggestions
    conflicts += cv_conflicts + fq_conflicts + vp_conflicts
    gaps += cv_gaps + fq_gaps + vp_gaps
    gaps.append(
        "Functional, segregation and case-control evidence is not assessed by this summary; it must come from "
        "cited literature."
    )
    return VariantEvidence(
        variant=variant,
        clinvar=list(clinvar),
        frequency=frequency if errors.get("gnomad") is None else None,
        vep=vep if errors.get("vep") is None else None,
        items=items,
        acmg_code_suggestions=[checked_statement(s) for s in suggestions],
        conflicts=[checked_statement(c) for c in conflicts],
        gaps=[checked_statement(g) for g in gaps],
        disclaimer=DISCLAIMER,
    )


def dossier_items(evidence: VariantEvidence) -> list[EvidenceItem]:
    """The database-tier template facts that may become dossier findings (no predictor scores)."""
    return [i for i in evidence.items if i.tier == "database" and i.source in DOSSIER_SOURCES]
