"""A static, versioned controls checklist for exactly four assays (contract 19.1, piece 9.1).

The four assays are microglia phagocytosis, iPSC-neuron viability, qPCR and ELISA. Each entry lists
positive, negative, vehicle, technical and normalisation controls, with blinding and randomisation notes.
The content was curated by the coordinator on 2026-11-07 and needs domain review: it is a starting
checklist for a proposal, not a protocol. Any other assay is refused rather than improvised.
"""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel

COMPUTATIONAL_TIER = "computational_prediction"
CONTROLS_VERSION = "2026-11-07.1"
CURATION_NOTE = "curated by the coordinator 2026-11-07, needs domain review"
AssayName = Literal["microglia_phagocytosis", "ipsc_neuron_viability", "qpcr", "elisa"]
ASSAYS: tuple[str, ...] = ("microglia_phagocytosis", "ipsc_neuron_viability", "qpcr", "elisa")

_BIOLOGICAL_UNIT = (
    "The biological unit is an independent donor line or an independent differentiation, not a well: wells "
    "from one differentiation are technical replicates and are averaged before testing."
)


class ControlsChecklist(BaseModel):
    """Controls and design notes for one assay, with its version and curation status."""

    assay: AssayName
    version: str = CONTROLS_VERSION
    curation: str = CURATION_NOTE
    positive: list[str]
    negative: list[str]
    vehicle: list[str]
    technical: list[str]
    normalisation: list[str]
    blinding: list[str]
    randomisation: list[str]
    notes: list[str]
    evidence_tier: Literal["computational_prediction"] = COMPUTATIONAL_TIER


_CHECKLISTS: dict[str, dict[str, list[str]]] = {
    "microglia_phagocytosis": {
        "positive": [
            "Untreated microglia given the labelled substrate (e.g. pHrodo-labelled beads, synaptosomes or "
            "amyloid-beta), to set the uptake signal of the reference condition.",
            "If the hypothesis is an increase, a stimulus known to raise uptake in this cell system, chosen "
            "from the literature index with its citation.",
        ],
        "negative": [
            "Cytochalasin D pre-treatment (blocks actin-dependent uptake), to separate internalised from bound substrate.",
            "Uptake at 4 degrees C, which stops internalisation while surface binding continues.",
            "Wells with substrate and no cells (background fluorescence).",
            "Cells with no substrate (autofluorescence).",
        ],
        "vehicle": [
            "Vehicle at the same final concentration as every treated well (e.g. matched DMSO percentage).",
        ],
        "technical": [
            "At least three wells per condition per biological unit.",
            "A pilot time course so the read time falls in the linear range of uptake, before saturation.",
            "pHrodo signal rises in the acidic phagolysosome; keep the imaging or plate-reader settings fixed "
            "across plates.",
        ],
        "normalisation": [
            "Signal per cell: count nuclei (e.g. Hoechst) in the same wells and divide the uptake signal by cell number.",
            "Express treatments relative to the vehicle wells of the same plate.",
        ],
        "blinding": [
            "Image analysis runs with fixed, pre-set parameters (thresholds, regions) before conditions are unblinded.",
            "The analyst sees coded plate positions, not condition names.",
        ],
        "randomisation": [
            "Assign conditions to wells with plate_layout (seeded), blocking by condition, edge wells empty.",
            "Randomise the order in which plates are imaged.",
        ],
        "notes": [_BIOLOGICAL_UNIT],
    },
    "ipsc_neuron_viability": {
        "positive": [
            "A cell-death control such as staurosporine at a concentration chosen from the literature index.",
            "For release assays (e.g. LDH), a maximum-release control lysed with the kit's lysis buffer.",
        ],
        "negative": [
            "Untreated neurons from the same differentiation.",
            "Medium-only wells with no cells (assay background).",
        ],
        "vehicle": [
            "Vehicle at the same final concentration as every treated well (e.g. matched DMSO percentage).",
        ],
        "technical": [
            "At least three wells per condition per differentiation.",
            "A cell-number titration to check the readout is linear at the seeding density used.",
            "ATP or metabolic readouts measure metabolic activity, not cell number: pair them with a second "
            "readout (LDH release, live/dead imaging, or neurite measures).",
        ],
        "normalisation": [
            "Scale each plate between vehicle (100%) and the cell-death or lysis control (0%).",
            "Report raw values beside the scaled ones.",
        ],
        "blinding": [
            "Readout and any image analysis are done on coded plates with pre-set analysis parameters.",
        ],
        "randomisation": [
            "Assign conditions to wells with plate_layout (seeded), blocking by condition, edge wells empty.",
            "For genetic comparisons, use isogenic control lines and spread lines across plates.",
        ],
        "notes": [_BIOLOGICAL_UNIT],
    },
    "qpcr": {
        "positive": [
            "A sample or cDNA known to express the target, and a standard curve (serial dilution) for each assay.",
        ],
        "negative": [
            "No-template control (NTC) for every primer pair on every plate.",
            "No-reverse-transcriptase control (-RT) for every sample or a representative subset, to detect genomic DNA.",
        ],
        "vehicle": [
            "RNA from vehicle-treated samples processed alongside treated samples.",
        ],
        "technical": [
            "Technical triplicate wells per sample; average them before testing.",
            "Amplification efficiency from the standard curve, expected near 90-110%.",
            "For SYBR chemistry, a melt curve to check a single product.",
            "RNA quality (e.g. RIN) and equal RNA input recorded for every sample.",
            "Follow the MIQE guidelines (Bustin et al. 2009) for what to report.",
        ],
        "normalisation": [
            "At least two reference genes, checked to be stable under these conditions (e.g. geNorm or NormFinder).",
            "Delta-delta-Cq assumes near-equal efficiencies; otherwise use an efficiency-corrected model (Pfaffl).",
        ],
        "blinding": [
            "Samples are coded before RNA extraction; Cq calling thresholds are set before unblinding.",
        ],
        "randomisation": [
            "Spread samples from every condition across plates and plate positions; run each sample's target "
            "and reference genes on the same plate.",
        ],
        "notes": [
            "n is the number of independent biological samples; technical wells are averaged.",
        ],
    },
    "elisa": {
        "positive": [
            "The kit standard curve, as a serial dilution on every plate.",
            "A spiked sample (spike-and-recovery), with recovery expected near 80-120%.",
        ],
        "negative": [
            "Blank wells (diluent only) and the zero standard.",
        ],
        "vehicle": [
            "Samples from vehicle-treated cells or animals collected and processed alongside treated samples.",
        ],
        "technical": [
            "Duplicate or triplicate wells per sample, with the coefficient of variation recorded (often < 15-20%).",
            "Dilution linearity for the sample matrix; every sample read inside the standard-curve range, never "
            "extrapolated.",
            "A shared calibrator sample on every plate when more than one plate is used.",
        ],
        "normalisation": [
            "Fit the standard curve with a 4- or 5-parameter logistic model.",
            "Normalise lysates to total protein (e.g. BCA); normalise conditioned medium to cell number or protein.",
        ],
        "blinding": [
            "Samples are coded before the assay; curve-fitting settings are fixed before unblinding.",
        ],
        "randomisation": [
            "Spread samples from every condition across plates and plate positions; avoid running conditions "
            "in separate plates or columns.",
        ],
        "notes": [
            "n is the number of independent biological samples; technical wells are averaged.",
        ],
    },
}


def controls_checklist(assay: AssayName) -> ControlsChecklist:
    """The curated controls checklist for one of the four supported assays; any other assay raises."""
    if assay not in _CHECKLISTS:
        raise ValueError(f"no curated checklist for {str(assay)[:60]!r}; supported assays: {', '.join(ASSAYS)}")
    entry = _CHECKLISTS[assay]
    return ControlsChecklist(assay=assay, **{key: list(value) for key, value in entry.items()})
