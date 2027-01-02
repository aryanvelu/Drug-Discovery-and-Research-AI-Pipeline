"""One sample result per chart builder, and the builders themselves, enumerated from the package.

`BUILDERS` is read off `bioagents.viz.__all__` rather than written out, so a seventh builder added
later is covered by every enumerated test the day it is added, and `test_every_builder_has_a_sample`
fails until a sample for it exists. That is the lesson of docs/BENCHMARKS.md section 6: a green run
over a hand-written list says nothing about the code that list forgot.

Every sample carries, deliberately:

* at least one row that **must not be plotted** (withheld, unmeasured, or an ordering the source
  itself calls meaningless), named in `forbidden`;
* at least one row that **must** be plotted, named in `plotted` -- the accepted twin, because a
  builder that excluded everything would pass every honesty assertion and draw nothing;
* the evidence tier and a fragment of the data source the caption has to carry.

The payloads are plain mappings, which is one of the two documented inputs for every builder (a
report model or "one of the dict views a report already carries"), so no agent has to be run to get
one. Field names and values follow the agents' own models.
"""
from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

import bioagents.viz as viz
from bioagents.viz import ChartSpec

#: Every public chart builder of the package, keyed by name. `no_data_spec` is the shared "nothing to
#: draw" helper rather than an agent's chart, and is tested in its own right.
BUILDERS: dict[str, Callable[..., ChartSpec]] = {
    name: getattr(viz, name)
    for name in viz.__all__
    if name.endswith("_spec") and name != "no_data_spec"
}

# A label whose row must never reach a series. Short and distinctive, so it can also be looked for in
# rendered SVG text (tick labels are clipped to 20 characters).
WITHHELD_GENE = "FDRWITHHELD"
ABSENT_GENE = "ABSENTGENE"
EMPTY_CELL_TYPE = "ZZ nothing measured"
UNSCORED_COMPOUND = "ZZZZZZZZZZZZZZ-UHFFFAOYSA-N"
NO_FDR_TERM = "ZZ term with no FDR"
NO_COUNTS_TERM = "ZZ term with no counts"
BROKEN_PHASE_ROW = "ZZ unreadable count"
NO_MEDIAN_TISSUE = "ZZnomedian"
NO_POSITION_VARIANT = "ZZc.123+4A>G outside the coding sequence"
NO_CLINVAR_VARIANT = "p.Gly99Val"
UNCOUNTED_MEASUREMENT = "model 2 A:R176 - A:ZZuncounted"
NO_YEAR_DOCUMENT = "ZZ document with no publication year"

ASPIRIN_INCHIKEY = "BSYNRYMUTXBXSQ-UHFFFAOYSA-N"
DONEPEZIL_INCHIKEY = "ADEBPBSSDYVVLD-UHFFFAOYSA-N"


@dataclass(frozen=True)
class Sample:
    """One builder's input, and what honesty requires of the spec it produces."""

    payload: Mapping[str, Any]
    tier: str
    source_fragment: str
    #: Labels that must appear among the plotted points (the accepted twin).
    plotted: tuple[str, ...]
    #: `(series name or None for any series, point label)` pairs that must NOT be plotted.
    forbidden: tuple[tuple[str | None, str], ...]
    kwargs: Mapping[str, Any] = field(default_factory=dict)

    def spec(self, name: str, **overrides: Any) -> ChartSpec:
        return BUILDERS[name](self.payload, **{**self.kwargs, **overrides})


# ------------------------------------------------------------------------------ the payloads


def de_result(**overrides: Any) -> dict[str, Any]:
    """A differential-expression result shaped like `genomics.stats.DEResult`'s dict view."""
    data: dict[str, Any] = {
        "dataset_id": "GSE5281",
        "method": "DESeq2",
        "contrast": "Alzheimer disease vs control",
        "alpha": 0.05,
        "evidence_tier": "computational_prediction",
        "status": "ok",
        "genes": [
            {"symbol": "APOE", "log2_fold_change": 1.42, "p_value": 2.0e-7, "fdr": 1.1e-5,
             "significant": True, "measured": True},
            {"symbol": "TREM2", "log2_fold_change": 0.18, "p_value": 0.41, "fdr": 0.62,
             "significant": False, "measured": True},
            {"symbol": WITHHELD_GENE, "log2_fold_change": 0.93, "p_value": 0.004, "fdr": None,
             "significant": False, "measured": True,
             "flags": ["DESeq2 withheld the FDR for this gene (independent filtering)"]},
            {"symbol": ABSENT_GENE, "measured": False},
        ],
    }
    data.update(overrides)
    return data


def cell_type_result(**overrides: Any) -> dict[str, Any]:
    """One entry of `SingleCellReport.results` for `gene_by_celltype`."""
    data: dict[str, Any] = {
        "dataset_id": "SEA-AD-MTG-v1",
        "title": "SEA-AD middle temporal gyrus",
        "evidence_tier": "database",
        "licence": "CC BY 4.0 (non-commercial use only)",
        "summary": {
            "rows": [
                {"gene": "APOE", "cell_type": "Astrocyte", "n_cells": 1_204, "n_donors": 4,
                 "frac_expressing": 0.81, "mean_log_norm": 2.5,
                 "per_donor_mean_log_norm": {"D1": 2.4, "D2": 2.6, "D3": 2.5, "D4": 2.5}},
                {"gene": "APOE", "cell_type": "Microglia", "n_cells": 311, "n_donors": 1,
                 "frac_expressing": 0.52, "mean_log_norm": 1.1,
                 "per_donor_mean_log_norm": {"D1": 1.1}},
                {"gene": "APOE", "cell_type": EMPTY_CELL_TYPE, "n_cells": 8, "n_donors": 2,
                 "frac_expressing": None, "mean_log_norm": None},
            ]
        },
    }
    data.update(overrides)
    return data


def docking_report(**overrides: Any) -> dict[str, Any]:
    """A `DockingReport` dict view with two single docks, one of which has no score."""
    data: dict[str, Any] = {
        "evidence_tier": "computational_prediction",
        "scores": [
            {"inchikey": ASPIRIN_INCHIKEY, "receptor": "7XYZ", "score_kcal_mol": -9.2,
             "vina_version": "AutoDock Vina 1.2.5", "role": "ligand",
             "evidence_tier": "computational_prediction",
             "note": "A Vina score is a scoring-function estimate, not a measured affinity."},
            {"inchikey": DONEPEZIL_INCHIKEY, "receptor": "7XYZ", "score_kcal_mol": -7.4,
             "vina_version": "AutoDock Vina 1.2.5", "role": "ligand",
             "evidence_tier": "computational_prediction"},
            {"inchikey": UNSCORED_COMPOUND, "receptor": "7XYZ", "score_kcal_mol": None,
             "vina_version": "AutoDock Vina 1.2.5", "evidence_tier": "computational_prediction"},
        ],
        "screens": [],
    }
    data.update(overrides)
    return data


def screen_report(*, meaningful: bool) -> dict[str, Any]:
    """A `DockingReport` whose only scores come from a screen, meaningful or not."""
    return {
        "evidence_tier": "computational_prediction",
        "scores": [],
        "screens": [
            {
                "receptor": "7XYZ",
                "evidence_tier": "computational_prediction",
                "rankings_meaningful": meaningful,
                "wording": "Scores rank compounds against this receptor and box only.",
                "caveats": ["The redock control is what makes an ordering worth reading."],
                "ranked": [
                    {"inchikey": ASPIRIN_INCHIKEY, "score_kcal_mol": -9.2,
                     "vina_version": "AutoDock Vina 1.2.5"},
                    {"inchikey": DONEPEZIL_INCHIKEY, "score_kcal_mol": -7.4,
                     "vina_version": "AutoDock Vina 1.2.5"},
                ],
            }
        ],
    }


def target_ranking(**overrides: Any) -> dict[str, Any]:
    """A `targets.rank.TargetRanking` dict view.

    APOE's `genetic_association` component is `present: false` with `weighted: 0.0`, which is exactly
    what agent 12 produces for a datatype Open Targets lists no evidence for (`rank.py` docstring:
    "stays in the ranking with that component at 0.0, `present: false`").
    """
    data: dict[str, Any] = {
        "disease_name": "Alzheimer disease",
        "disease_id": "MONDO_0004975",
        "release": "26.09",
        "evidence_tier": "computational_prediction",
        "derived_from": "database",
        "weights_calibrated": False,
        "rows": [
            {"rank": 1, "target_symbol": "APP", "target_id": "ENSG00000142192",
             "priority_score": 0.42,
             "components": [
                 {"name": "genetic_association", "weighted": 0.28, "present": True, "text_mined": False},
                 {"name": "literature", "weighted": 0.14, "present": True, "text_mined": True},
             ]},
            {"rank": 2, "target_symbol": "APOE", "target_id": "ENSG00000130203",
             "priority_score": 0.12,
             "components": [
                 {"name": "genetic_association", "weighted": 0.0, "present": False, "text_mined": False},
                 {"name": "literature", "weighted": 0.12, "present": True, "text_mined": True},
             ]},
        ],
    }
    data.update(overrides)
    return data


def enrichment(**overrides: Any) -> dict[str, Any]:
    """A `pathways.enrich.Enrichment` dict view with one term above the threshold and two unusable."""
    data: dict[str, Any] = {
        "source": "Reactome",
        "source_version": "91",
        "evidence_tier": "database",
        "fdr_threshold": 0.05,
        "licence": "Reactome is CC BY 4.0.",
        "terms": [
            {"term_id": "R-HSA-977225", "name": "Amyloid fiber formation", "p_value": 1.0e-6,
             "fdr": 0.0012, "genes_found": 5, "genes_in_term": 20},
            {"term_id": "R-HSA-109582", "name": "Haemostasis", "p_value": 0.2, "fdr": 0.31,
             "genes_found": 3, "genes_in_term": 30},
            {"term_id": "R-HSA-000001", "name": NO_FDR_TERM, "p_value": 0.01, "fdr": None,
             "genes_found": 4, "genes_in_term": 10},
            {"term_id": "R-HSA-000002", "name": NO_COUNTS_TERM, "p_value": 0.01, "fdr": 0.01,
             "genes_found": 0, "genes_in_term": 0},
        ],
    }
    data.update(overrides)
    return data


def landscape(**overrides: Any) -> dict[str, Any]:
    """A `trials.landscape.Landscape` dict view."""
    data: dict[str, Any] = {
        "evidence_tier": "database",
        "data_timestamp": "2026-11-06T09:12:00Z",
        "api_version": "2.0.0",
        "n_trials": 42,
        "registry_total_count": 57,
        "by_phase": [
            {"key": "PHASE2", "n": 10},
            {"key": "PHASE3", "n": 4},
            {"key": BROKEN_PHASE_ROW, "n": None},
        ],
        "by_status": [{"key": "RECRUITING", "n": 12}, {"key": "COMPLETED", "n": 30}],
        "by_sponsor_class": [{"key": "INDUSTRY", "n": 22}, {"key": "OTHER", "n": 20}],
        "n_phase_not_applicable": 3,
        "n_phase_not_stated": 2,
        "caveats": ["A record may declare more than one phase."],
    }
    data.update(overrides)
    return data


def gtex_expression(**overrides: Any) -> dict[str, Any]:
    """A `genomics.gtex.GtexExpression` dict view, one tissue of which has no median."""
    data: dict[str, Any] = {
        "dataset_id": "gtex_v10",
        "gencode_version": "v39",
        "gencode_id": "ENSG00000130203.10",
        "gtex_symbol": "APOE",
        "found": True,
        "evidence_tier": "database",
        "donors": (
            "GTEx samples come from healthy post-mortem donors: this is baseline expression and is "
            "never evidence about a disease."
        ),
        "attribution": "Data source: GTEx Portal (https://gtexportal.org). No endorsement implied.",
        "tissues": [
            {"tissue_site_detail_id": "Liver", "median": 2118.0, "unit": "TPM"},
            {"tissue_site_detail_id": "Brain Cortex", "median": 312.4, "unit": "TPM"},
            {"tissue_site_detail_id": NO_MEDIAN_TISSUE, "median": None, "unit": "TPM"},
        ],
    }
    data.update(overrides)
    return data


def variant_evidence_report(**overrides: Any) -> dict[str, Any]:
    """Agent 7 evidence records for four alleles: two ClinVar lollipops and two rows that cannot be one."""
    data: dict[str, Any] = {
        "gene": "APOE",
        "transcript": "NM_000041.4",
        "evidence_tier": "database",
        "disclaimer": (
            "Evidence summary only. ClinVar's classification is quoted, never assigned here."
        ),
        "evidence": [
            {
                "variant": {"hgvs_p": "NP_000032.1:p.Arg176Cys",
                            "hgvs_c": "NM_000041.4:c.526C>T",
                            "hgvs_g": "NC_000019.10:g.44908822C>T"},
                "clinvar": [{"variation_id": "17860", "classification": "Pathogenic",
                             "review_status": "criteria provided, multiple submitters, no conflicts",
                             "stars": 2, "conflicting": False, "release": "2026-10"}],
            },
            {
                "variant": {"hgvs_p": "NP_000032.1:p.Cys130Arg",
                            "hgvs_c": "NM_000041.4:c.388T>C",
                            "hgvs_g": "NC_000019.10:g.44908684T>C"},
                "clinvar": [{"variation_id": "441269", "classification": "Benign",
                             "review_status": "criteria provided, conflicting classifications",
                             "stars": 1, "conflicting": True, "release": "2026-10"}],
            },
            {
                # An intronic allele: real, classified, and with no residue to sit above.
                "variant": {"hgvs_p": None, "hgvs_c": NO_POSITION_VARIANT,
                            "hgvs_g": "NC_000019.10:g.44906000A>G"},
                "clinvar": [{"variation_id": "999001", "classification": "Likely benign",
                             "review_status": "criteria provided, single submitter",
                             "stars": 1, "conflicting": False, "release": "2026-10"}],
            },
            {
                # A gap: ClinVar lists nothing for this allele, which is never a benign call.
                "variant": {"hgvs_p": f"NP_000032.1:{NO_CLINVAR_VARIANT}",
                            "hgvs_c": "NM_000041.4:c.296G>T",
                            "hgvs_g": "NC_000019.10:g.44908592G>T"},
                "clinvar": [],
            },
        ],
    }
    data.update(overrides)
    return data


def structure_evaluation(**overrides: Any) -> dict[str, Any]:
    """Agent 6's `ClaimEvaluation` dict view plus the `StructureHit` it measured, one measurement
    of which the confidence gate did not count."""
    data: dict[str, Any] = {
        "evidence_tier": "computational_prediction",
        "structure_identifier": "AF-P02649-F1",
        "structure_kind": "predicted",
        "geometry_status": "ok",
        "wording": "The measured distance is consistent with the paper's claim.",
        "warnings": [],
        "structure": {
            "kind": "predicted",
            "identifier": "AF-P02649-F1",
            "method": "AlphaFold prediction",
            "resolution_a": None,
            "chains": [],
            "title": "AlphaFold DB predicted model of Apolipoprotein E",
            "url": "https://alphafold.ebi.ac.uk/files/AF-P02649-F1-model_v4.cif",
            "file_format": "mmcif",
            "version": "4",
        },
        "structure_confidence": {
            "metric": "pLDDT",
            "plddt_available": True,
            "pae_available": True,
            "iptm_available": False,
            "pae_a": 3.2,
            "iptm": None,
            "min_value": 78.4,
            "max_value": 94.1,
            "method": "AlphaFold prediction",
            "resolution_a": None,
            "notes": ["pLDDT is a per-residue confidence, not an error bar on a distance."],
        },
        "measurements": [
            {"model_num": 1, "label_a": "A:R176", "label_b": "A:C130", "chain_a": "A", "chain_b": "A",
             "same_chain": True, "atom_a": "CZ", "atom_b": "SG", "distance_a": 12.4,
             "confidence_metric": "pLDDT", "confidence_a": 94.1, "confidence_b": 88.2,
             "pae_a": 3.2, "counts": True, "excluded_because": []},
            {"model_num": 1, "label_a": "A:R176", "label_b": "A:G99", "chain_a": "A", "chain_b": "A",
             "same_chain": True, "atom_a": "CZ", "atom_b": "CA", "distance_a": 21.8,
             "confidence_metric": "pLDDT", "confidence_a": 94.1, "confidence_b": 79.0,
             "pae_a": 5.1, "counts": True, "excluded_because": []},
            {"model_num": 2, "label_a": "A:R176", "label_b": "A:ZZuncounted", "chain_a": "A",
             "chain_b": "A", "same_chain": True, "atom_a": "CZ", "atom_b": "CA", "distance_a": 9.1,
             "confidence_metric": "pLDDT", "confidence_a": 94.1, "confidence_b": 41.2,
             "pae_a": 18.7, "counts": False,
             "excluded_because": ["the pLDDT of one residue is below the confidence gate"]},
        ],
    }
    data.update(overrides)
    return data


def retrieved_documents(**overrides: Any) -> dict[str, Any]:
    """Retrieved chunks as `retrieval.search.RetrievedChunk` dict views, one with no year."""
    data: dict[str, Any] = {
        "evidence_tier": "literature",
        "source": "the project's literature index (PubMed and PMC, 2020 onwards)",
        "chunks": [
            {"document_id": 11, "pub_year": 2021, "title": "APOE4 and reactive astrocytes"},
            # The same document again: one paper contributes many chunks and must count once.
            {"document_id": 11, "pub_year": 2021, "title": "APOE4 and reactive astrocytes"},
            {"document_id": 12, "pub_year": 2023, "title": "TREM2 signalling in microglia"},
            {"document_id": 13, "pub_year": None, "title": NO_YEAR_DOCUMENT},
        ],
    }
    data.update(overrides)
    return data


# -------------------------------------------------------------------- one sample per builder


SAMPLES: dict[str, Sample] = {
    "volcano_spec": Sample(
        payload=de_result(),
        tier="computational_prediction",
        source_fragment="GSE5281",
        plotted=("APOE", "TREM2"),
        forbidden=((None, WITHHELD_GENE), (None, ABSENT_GENE)),
    ),
    "cell_type_expression_spec": Sample(
        payload=cell_type_result(),
        tier="database",
        source_fragment="SEA-AD-MTG-v1",
        plotted=("Astrocyte", "Microglia"),
        forbidden=((None, EMPTY_CELL_TYPE),),
    ),
    "docking_score_spec": Sample(
        payload=docking_report(),
        tier="computational_prediction",
        source_fragment="7XYZ",
        plotted=(ASPIRIN_INCHIKEY, DONEPEZIL_INCHIKEY),
        forbidden=((None, UNSCORED_COMPOUND),),
    ),
    "target_evidence_spec": Sample(
        payload=target_ranking(),
        tier="computational_prediction",
        source_fragment="Open Targets 26.09",
        plotted=("APP",),
        # The component Open Targets lists no evidence for: excluded, so it must contribute no
        # segment to its own datatype's series.
        forbidden=(("genetic_association", "APOE"),),
    ),
    "pathway_enrichment_spec": Sample(
        payload=enrichment(),
        tier="database",
        source_fragment="Reactome",
        plotted=("Amyloid fiber formation", "Haemostasis"),
        forbidden=((None, NO_FDR_TERM), (None, NO_COUNTS_TERM)),
    ),
    "trials_landscape_spec": Sample(
        payload=landscape(),
        tier="database",
        source_fragment="ClinicalTrials.gov",
        plotted=("PHASE2", "PHASE3"),
        forbidden=((None, BROKEN_PHASE_ROW),),
    ),
    "gtex_tissue_expression_spec": Sample(
        payload=gtex_expression(),
        tier="database",
        source_fragment="gtex_v10",
        plotted=("Liver", "Brain Cortex"),
        forbidden=((None, NO_MEDIAN_TISSUE),),
    ),
    "variant_lollipop_spec": Sample(
        payload=variant_evidence_report(),
        tier="database",
        source_fragment="ClinVar",
        plotted=("p.Arg176Cys", "p.Cys130Arg"),
        forbidden=((None, NO_POSITION_VARIANT), (None, NO_CLINVAR_VARIANT)),
    ),
    "structure_view_spec": Sample(
        payload=structure_evaluation(),
        tier="computational_prediction",
        source_fragment="AF-P02649-F1",
        plotted=("model 1 A:R176 - A:C130",),
        forbidden=((None, UNCOUNTED_MEASUREMENT),),
    ),
    "publication_year_spec": Sample(
        payload=retrieved_documents(),
        tier="literature",
        source_fragment="literature index",
        plotted=("2021", "2023"),
        forbidden=((None, NO_YEAR_DOCUMENT),),
    ),
}


# ------------------------------------------------------------------------------- spec readers


def plotted_labels(spec: ChartSpec) -> set[str]:
    """Every label that will be drawn as a point or a bar."""
    return {point.label for series in spec.series for point in series.points}


def plotted_pairs(spec: ChartSpec) -> set[tuple[str, str]]:
    """Every `(series name, point label)` that will be drawn."""
    return {(series.name, point.label) for series in spec.series for point in series.points}


def excluded_labels(spec: ChartSpec) -> set[str]:
    return {point.label for point in spec.excluded}
