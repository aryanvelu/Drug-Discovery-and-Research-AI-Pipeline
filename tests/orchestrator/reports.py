"""Minimal valid instances of the eleven specialists' real report models, and the ledger entries each must give.

`EXPECTED[agent]` lists (kind, evidence_tier, source_ref, quote) in the order the adapter must append them.
"""
from __future__ import annotations

from typing import Any

from bioagents.agents.claims import Citation, Claim, Finding, Provenance

RUN = "11111111-2222-4333-8444-555555555555"
INCHIKEY = "BSYNRYMUTXBXSQ-UHFFFAOYSA-N"
HGVS = "NC_000006.12:g.41161514C>T"
HANDLE = "sch_0123456789abcdef"

QUOTE = Citation(kind="quote", chunk_id=5, quote="TREM2 variants increase risk")
META = Citation(kind="metadata", document_id=7, field="pub_year", value="2022")
CLAIM = Claim(statement="TREM2 variants raise Alzheimer risk.", citations=[QUOTE, META])

LIT_EXPECTED = [
    ("chunk_ref", "literature", "chunk:5", "TREM2 variants increase risk"),
    ("metadata", "literature", "document:7#pub_year", "2022"),
]


def finding(agent: str, *, kind: str = "other", payload: dict[str, Any] | None = None,
            tier: str = "database") -> Finding:
    return Finding(hgnc_id="HGNC:17761", kind=kind, evidence_tier=tier, statement=f"A {agent} finding.",
                   payload=payload or {}, source_agent=agent, run_id=RUN,
                   provenance=Provenance(source="test", tool_version="0", timestamp="2026-11-07T00:00:00Z"))


def literature_qa(status: str = "answered", **kw: Any) -> Any:
    from bioagents.agents.literature_qa import QAOutput

    return QAOutput(status=status, claims=[CLAIM], **kw)


def genomics(status: str = "ok", **kw: Any) -> Any:
    from bioagents.agents.genomic_analyst import GenomicReport, ToolStatement

    return GenomicReport(status=status, claims=[CLAIM], results=[
        ToolStatement(tool="gtex_expression", target="HGNC:17761", statement="Median TPM is 12.", evidence_tier="database"),
        ToolStatement(tool="de_rank_test", target="GSE5281", statement="log2FC is 0.8.",
                      evidence_tier="computational_prediction"),
    ], **kw)


def structure(status: str = "ok", **kw: Any) -> Any:
    from bioagents.agents.structure_validator import StructureReport, ToolStatement, VerdictRecord

    return StructureReport(status=status, claims=[CLAIM], results=[
        ToolStatement(tool="find_structures", statement="2 experimental structures cover N409.",
                      evidence_tier="database"),
    ], verdicts=[
        VerdictRecord(verdict="consistent_with", confidence="high",
                      wording="The measured distance is consistent with the paper's claim.",
                      structure_kind="experimental", structure_identifier="2V3D"),
    ], **kw)


def variant(status: str = "ok", **kw: Any) -> Any:
    from bioagents.agents.variant_interpreter import VariantReport
    from bioagents.variants.evidence import EvidenceItem, VariantEvidence
    from bioagents.variants.models import NormalisedVariant

    normalised = NormalisedVariant(clingen_ca_id=None, hgvs_g=HGVS, hgvs_c=None, hgvs_p=None, transcript=None,
                                   gene_hgnc_id="HGNC:17761", rsids=[], gnomad_id=None, clinvar_variation_ids=[],
                                   agreement="single_source", services=[], warnings=[])

    def item(source: str, tier: str) -> EvidenceItem:
        return EvidenceItem(source=source, tier=tier, statement=f"{source} says something.", value=None,
                            licence="test", commercial_use_ok=False)

    evidence = VariantEvidence(variant=normalised, clinvar=[], frequency=None, vep=None,
                               items=[item("ClinVar", "database"), item("AlphaMissense", "computational_prediction"),
                                      item("paper", "literature")],
                               acmg_code_suggestions=[], conflicts=[], gaps=[], disclaimer="d")
    defaults = {"message": "", "findings": []}
    defaults.update(kw)
    return VariantReport(status=status, evidence=evidence, claims=[CLAIM], **defaults)


def transcripts(status: str = "ok", **kw: Any) -> Any:
    from bioagents.agents.transcript_analyst import ToolStatement, TranscriptReport

    return TranscriptReport(status=status, claims=[CLAIM], results=[
        ToolStatement(tool="list_transcripts", target="HGNC:17761", statement="4 transcripts.",
                      evidence_tier="database"),
        ToolStatement(tool="fold_rna_region", target="ENST00000373113", statement="MFE is -30.2.",
                      evidence_tier="computational_prediction"),
    ], **kw)


def singlecell(status: str = "ok", **kw: Any) -> Any:
    from bioagents.agents.singlecell_analyst import CellTypeClaim, SingleCellReport

    return SingleCellReport(status=status, claims=[CLAIM], cell_type_claims=[
        CellTypeClaim(statement="TREM2 is expressed in 61% of microglia.", gene="TREM2", cell_type="microglia",
                      handle_id=HANDLE, source_tool="gene_by_celltype", citations=[QUOTE]),
    ], **kw)


def dock(status: str = "ok", **kw: Any) -> Any:
    from bioagents.agents.docking_agent import DockingReport, ScoreClaim

    return DockingReport(status=status, claims=[CLAIM], score_claims=[
        ScoreClaim(statement="The predicted score is -7.1 kcal/mol.", inchikey=INCHIKEY, receptor="2V3D",
                   source_tool="dock_compound"),
    ], **kw)


def compound(status: str = "ok", **kw: Any) -> Any:
    from bioagents.agents.medchem import CompoundClaim, MedchemReport

    return MedchemReport(status=status, claims=[CLAIM], results=[
        {"tool": "target_bioactivity", "evidence_tier": "database"},
        {"tool": "compute_properties", "evidence_tier": "computational_prediction"},
        {"tool": "resolve_compound", "evidence_tier": "database"},
        {"tool": "resolve_compound", "evidence_tier": "computational_prediction"},
    ], compound_claims=[
        CompoundClaim(statement="ChEMBL lists 12 activities.", source_tool="target_bioactivity",
                      target_chembl_id="CHEMBL1937"),
        CompoundClaim(statement="TPSA is 63.6.", source_tool="compute_properties", inchikey=INCHIKEY),
        CompoundClaim(statement="It resolves to aspirin.", source_tool="resolve_compound", inchikey=INCHIKEY,
                      citations=[QUOTE]),
        CompoundClaim(statement="CNS MPO is 4.1.", source_tool="cns_mpo_approx", inchikey=INCHIKEY),
    ], **kw)


def targets(status: str = "ok", **kw: Any) -> Any:
    from bioagents.agents.target_prioritiser import TargetAssessment, TargetPrioritisationReport

    return TargetPrioritisationReport(status=status, claims=[CLAIM], assessments=[
        TargetAssessment(target="TREM2", disease_id="MONDO_0004975", statement="Genetic evidence dominates.",
                         citations=[META]),
    ], **kw)


def pathways(status: str = "ok", **kw: Any) -> Any:
    from bioagents.agents.pathway_analyst import PathwayAnalysisReport, PathwayStatement

    return PathwayAnalysisReport(status=status, claims=[CLAIM], pathway_statements=[
        PathwayStatement(statement="Listed in R-HSA-6798695.", source_tool="reactome_pathways_for_gene",
                         reference_id="R-HSA-6798695", evidence_tier="database"),
        PathwayStatement(statement="Enriched, FDR 0.01.", source_tool="string_enrichment", reference_id="GO:0006955",
                         evidence_tier="computational_prediction", citations=[QUOTE]),
    ], **kw)


def trials(status: str = "ok", **kw: Any) -> Any:
    from bioagents.agents.trials_analyst import RegistryStatement, TrialsReport

    return TrialsReport(status=status, claims=[CLAIM], statements=[
        RegistryStatement(tool="ct_landscape_counts", nct_id="", statement="12 trials are recruiting.",
                          evidence_tier="database"),
        RegistryStatement(tool="ct_stop_reasons", nct_id="NCT02450006", statement="Classed as administrative.",
                          evidence_tier="computational_prediction"),
    ], **kw)


BUILDERS = {
    "literature_qa": literature_qa, "genomics": genomics, "structure": structure, "variant": variant,
    "transcripts": transcripts, "singlecell": singlecell, "dock": dock, "compound": compound, "targets": targets,
    "pathways": pathways, "trials": trials,
}

PRED = "computational_prediction"
EXPECTED: dict[str, list[tuple[str, str, str, str | None]]] = {
    "literature_qa": LIT_EXPECTED,
    "genomics": LIT_EXPECTED + [
        ("metadata", "database", "tool:gtex_expression:HGNC:17761", None),
        ("computation", PRED, "tool:de_rank_test:GSE5281", None),
    ],
    "structure": LIT_EXPECTED + [
        ("metadata", "database", "tool:find_structures", None),
        ("computation", PRED, "tool:evaluate_claim:experimental:2V3D", None),
    ],
    "variant": LIT_EXPECTED + [
        ("metadata", "database", f"tool:summarise_evidence:{HGVS}:ClinVar", None),
        ("computation", PRED, f"tool:summarise_evidence:{HGVS}:AlphaMissense", None),
        # the literature-tier evidence item has no tool tier and is not ledgered
    ],
    "transcripts": LIT_EXPECTED + [
        ("metadata", "database", "tool:list_transcripts:HGNC:17761", None),
        ("computation", PRED, "tool:fold_rna_region:ENST00000373113", None),
    ],
    "singlecell": LIT_EXPECTED + [
        ("computation", PRED, f"tool:gene_by_celltype:{HANDLE}:TREM2:microglia", None),
        ("chunk_ref", "literature", "chunk:5", "TREM2 variants increase risk"),
    ],
    "dock": LIT_EXPECTED + [
        ("computation", PRED, f"tool:dock_compound:2V3D:{INCHIKEY}", None),
    ],
    "compound": LIT_EXPECTED + [
        ("metadata", "database", "tool:target_bioactivity:CHEMBL1937", None),
        ("computation", PRED, f"tool:compute_properties:{INCHIKEY}", None),
        ("computation", PRED, f"tool:resolve_compound:{INCHIKEY}", None),   # mixed tiers -> prediction
        ("chunk_ref", "literature", "chunk:5", "TREM2 variants increase risk"),
        ("computation", PRED, f"tool:cns_mpo_approx:{INCHIKEY}", None),     # no recorded tier -> prediction
    ],
    "targets": LIT_EXPECTED + [
        ("computation", PRED, "tool:rank_targets:TREM2:MONDO_0004975", None),
        ("metadata", "literature", "document:7#pub_year", "2022"),
    ],
    "pathways": LIT_EXPECTED + [
        ("metadata", "database", "tool:reactome_pathways_for_gene:R-HSA-6798695", None),
        ("computation", PRED, "tool:string_enrichment:GO:0006955", None),
        ("chunk_ref", "literature", "chunk:5", "TREM2 variants increase risk"),
    ],
    "trials": LIT_EXPECTED + [
        ("metadata", "database", "tool:ct_landscape_counts", None),
        ("computation", PRED, "tool:ct_stop_reasons:NCT02450006", None),
    ],
}

ENTRY_POINTS = {
    "literature_qa": ("bioagents.agents.literature_qa", "answer_question"),
    "genomics": ("bioagents.agents.genomic_analyst", "analyse_genomics"),
    "structure": ("bioagents.agents.structure_validator", "validate_structural_claim"),
    "variant": ("bioagents.agents.variant_interpreter", "interpret_variant"),
    "transcripts": ("bioagents.agents.transcript_analyst", "analyse_transcripts"),
    "singlecell": ("bioagents.agents.singlecell_analyst", "analyse_single_cell"),
    "dock": ("bioagents.agents.docking_agent", "run_docking_screen"),
    "compound": ("bioagents.agents.medchem", "analyse_compound"),
    "targets": ("bioagents.agents.target_prioritiser", "prioritise_targets"),
    "pathways": ("bioagents.agents.pathway_analyst", "analyse_pathways"),
    "trials": ("bioagents.agents.trials_analyst", "analyse_trials"),
}

# The smallest valid task per agent.
TASKS: dict[str, dict[str, Any]] = {agent: {"agent": agent, "question": "What is known?"} for agent in BUILDERS}
TASKS["genomics"]["gene"] = "TREM2"
TASKS["transcripts"]["gene"] = "TREM2"
