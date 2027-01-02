"""Build the web UI's demo-mode fixtures from this repo's own test samples.

The Vercel deployment of `web/` is a **$0 demo**: no Postgres, no local embedding model, no Anthropic
spend. For it to be worth showing, it has to serve something real, and the one thing that can be made
real with no backend at all is the chart layer -- `src/bioagents/viz/` turns an agent's numbers into a
`ChartSpec` with pure functions, no network, no database and no model call.

So this script calls the **actual** chart builders over the **actual** sample payloads in
`tests/viz/samples.py` and writes the resulting specs, wrapped in the API's own envelope shape, to
`web/demo/*.json`. For those samples nothing is hand-written: every coordinate, every caption, every
excluded row and every reason comes out of `bioagents.viz`. The eight agents that build no chart have
no such payload to generate, so their samples ARE written by hand and validated against each agent's
own result model -- `NOTICE` and `PROVENANCE` below say so, and so must anything that describes these
files.

**What these fixtures are, stated once here and again in the UI itself.** They are *sample outputs*:
fixture-derived examples of the real pipeline's output shape. They are **not** recordings of live
agent runs. No agent ran to produce them, no model was called, and the numbers in them are the
numbers `tests/viz/samples.py` uses to test the builders. The notice this module writes into every
file says exactly that, and `web/lib/demo.ts` repeats it on every page of the demo. A portfolio piece
that overstates what it is, is worse than one that is modest and exact.

Three consequences of generating rather than writing them:

* **The honesty invariants come along for free.** A row the builders put in `ChartSpec.excluded` --
  a gene whose FDR DESeq2 withheld, a cell type with no measurement, a screen whose redock control
  did not pass -- is excluded in the shipped fixture too, with its reason. `web/tests/demo-mode.test.ts`
  re-checks that in the committed JSON, in both directions.
* **`usage` is null, not zero.** No model was called, so there is no token count and no cost. Zeros
  would claim the run was free; null is what the UI already renders as "no cost reported".
* **The agent list is the real one.** `agents.json` is built from `bioagents.api.schemas`'
  `REQUEST_MODELS` and `AGENT_DESCRIPTIONS`, so the demo's forms are generated from the same JSON
  schemas a live deployment would publish, and no agent name is hand-typed into the UI.

Run it from the repository root:

    PYTHONPATH=src:. python -m bioagents.bench.demo_fixtures

`tests/` has to be importable, which is why `.` is on the path: the samples are test data on purpose
(they are what the builders are tested against), and copying them into `src/` would create a second
copy to keep in step. The script imports nothing from `tests/` at module import time, so neither the
API nor any agent gains a dependency on the test tree.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from bioagents.viz import ChartSpec

#: Repeated in every generated file and, in the same words, on every page of the demo UI.
#: `web/lib/demo.ts` holds the copy a visitor reads; this is the copy a reader of the JSON sees.
NOTICE: str = (
    "Sample output. These are fixture-derived examples of the real pipeline's output shape, not "
    "results of a live run. The samples that carry a figure were produced by calling this "
    "repository's own chart builders (src/bioagents/viz/) over its own test sample data "
    "(tests/viz/samples.py); the agents that produce no figure have samples written by hand and "
    "validated against each agent's own result model. No agent ran, no model was called and no "
    "database was read."
)

#: How to regenerate, written into the files so nobody has to guess.
COMMAND: str = "PYTHONPATH=src:. python -m bioagents.bench.demo_fixtures"

#: Where the samples come from, named in the files for the same reason.
PROVENANCE: str = (
    "figures: tests/viz/samples.py + src/bioagents/viz builders; the chart-less agents' samples: "
    "hand-written, validated against each agent's own result model; "
    "no network, no database, no model call"
)


def _api_version() -> str:
    """The envelope version a live deployment stamps, read from the API rather than retyped."""
    from bioagents.api.schemas import API_VERSION

    return str(API_VERSION)


# --------------------------------------------------------------------------------- the agent list


def build_agents() -> list[dict[str, Any]]:
    """`GET /v1/agents`'s `result.agents`, built from the API's own request models.

    `available` is true for every agent here and `unavailable_reason` is null, which is the one place
    this fixture differs from a live listing: availability depends on a deployment's configuration
    (an NCBI contact address, a Vina binary) and there is no deployment behind a demo. The forms the
    UI builds are the real ones, generated from the same `model_json_schema()` a live API publishes.
    """
    from bioagents.api.schemas import AGENT_DESCRIPTIONS, REQUEST_MODELS

    agents: list[dict[str, Any]] = []
    for name, model in REQUEST_MODELS.items():
        agents.append(
            {
                "name": name,
                "description": AGENT_DESCRIPTIONS[name],
                "path": f"/v1/agents/{name}/run",
                "input_schema": model.model_json_schema(),
                "available": True,
                "unavailable_reason": None,
            }
        )
    return agents


# ------------------------------------------------------------------------------------- one run


def _claim(statement: str, *, tier: str, source: str, refs: Sequence[int] = (1,)) -> dict[str, Any]:
    """One verified claim, cited to the sample's own source record rather than to a publication.

    The citation is `kind: "record"` -- a database-record citation -- because that is what these
    numbers actually are: rows in this repository's test fixtures, traceable to a named source. A
    quote citation would have to quote a paper, and inventing one would be fabricating a citation.
    """
    return {
        "statement": statement,
        "ref_numbers": list(refs),
        "evidence_tier": tier,
        "citations": [
            {
                "kind": "record",
                "source_ref": source,
                "claim_text": statement,
                "evidence_tier": tier,
            }
        ],
    }


def _dropped(reason: str) -> dict[str, Any]:
    """The sample's one dropped claim.

    Every demo run carries one, because dropped claims are not an error log in this platform -- they
    are a result, and the UI shows them in full under the kept claims. A demo with none would hide
    the most characteristic thing the pipeline does.
    """
    return {
        "claim": {
            "statement": (
                "An example of a claim the pipeline discarded; it is part of the sample, not a finding."
            ),
            "ref_numbers": [],
            "evidence_tier": "literature",
        },
        "reason": reason,
    }


def _reference(number: int, text: str) -> dict[str, Any]:
    """A numbered reference with no DOI and no URL asserted.

    These samples cite data sources, not papers. A formatted reference string is never parsed into a
    DOI anywhere in this project, and a DOI invented for a demo would be a fabricated citation, so
    the record says what it is and links to nothing.
    """
    return {"number": number, "text": text, "url": None, "doi": None}


def _envelope(
    *,
    run_id: str,
    agent: str,
    status: str,
    result: Mapping[str, Any],
    api_version: str,
) -> dict[str, Any]:
    """One `RunEnvelope`, in the shape `src/bioagents/api/schemas.py` defines.

    `usage` is null on purpose: no model was called, so there are no tokens and no cost. The UI
    already renders a null usage as "this run reported no cost", which is true here; zeros would say
    the run was free, which is a different and false statement.
    """
    return {
        "api_version": api_version,
        "status": status,
        "result": {"agent": agent, "sample_output": NOTICE, **result},
        "usage": None,
        "run_id": run_id,
    }


# ------------------------------------------------------------------------------- the demo runs


def _spec(builder: Callable[..., ChartSpec], payload: Any, **kwargs: Any) -> dict[str, Any]:
    """Call one real builder and return its spec as the JSON the UI reads."""
    return builder(payload, **kwargs).model_dump(mode="json")


def build_runs(api_version: str) -> dict[str, dict[str, Any]]:
    """One recorded-shape run per chart builder, keyed by the run id its permalink uses.

    The six builders are enumerated from `tests.viz.samples.BUILDERS` rather than listed, so a
    seventh builder added later shows up as a missing entry here instead of silently going undemoed:
    `_check_every_builder_is_demoed` raises if one has no run.
    """
    from tests.viz import samples as s

    runs: dict[str, dict[str, Any]] = {}

    # --- agent 5, differential expression: a volcano plot -------------------------------------
    volcano = _spec(s.viz.volcano_spec, s.de_result())
    runs["demo-genomics-volcano"] = _envelope(
        run_id="demo-genomics-volcano",
        agent="genomics",
        status="ok",
        api_version=api_version,
        result={
            "question": "Is APOE differentially expressed in Alzheimer's disease in GSE5281?",
            "differential_expression": s.de_result(),
            "charts": [volcano],
            "claims": [
                _claim(
                    "In this sample result, APOE has a log2 fold change of 1.42 at an FDR of 1.1e-05 "
                    "in the Alzheimer disease vs control contrast of GSE5281.",
                    tier="computational_prediction",
                    source="GSE5281 (DESeq2), tests/viz/samples.py",
                ),
                _claim(
                    "In the same sample result TREM2 is not significant: log2 fold change 0.18, FDR "
                    "0.62, above the alpha of 0.05 the result declares.",
                    tier="computational_prediction",
                    source="GSE5281 (DESeq2), tests/viz/samples.py",
                ),
            ],
            "dropped_claims": [
                _dropped(
                    "The gene whose FDR DESeq2 withheld was excluded from the plot, so no claim about "
                    "its significance can be made: an unmeasured value is not a non-significant one."
                )
            ],
            "references": [
                _reference(
                    1,
                    "GSE5281 differential-expression sample (method DESeq2, alpha 0.05), as held in "
                    "tests/viz/samples.py. A test fixture, not a publication: no DOI is asserted.",
                )
            ],
        },
    )

    # --- agent 9, single cell: a bar per author cell type --------------------------------------
    celltype = _spec(s.viz.cell_type_expression_spec, s.cell_type_result(), gene="APOE")
    runs["demo-singlecell-celltypes"] = _envelope(
        run_id="demo-singlecell-celltypes",
        agent="singlecell",
        status="ok",
        api_version=api_version,
        result={
            "question": "Which cell types express APOE in the middle temporal gyrus?",
            "results": [s.cell_type_result()],
            "charts": [celltype],
            "claims": [
                _claim(
                    "In this sample result APOE's mean log-normalised expression is 2.5 in astrocytes "
                    "across 4 donors and 1.1 in microglia from a single donor.",
                    tier="database",
                    source="SEA-AD-MTG-v1, tests/viz/samples.py",
                ),
                _claim(
                    "The microglia bar carries no error bar, because one donor supports no spread; "
                    "the chart says so rather than drawing a fabricated one.",
                    tier="database",
                    source="SEA-AD-MTG-v1, tests/viz/samples.py",
                ),
            ],
            "dropped_claims": [
                _dropped(
                    "The cell type with no measured expression carries no number, so a claim about its "
                    "level has nothing to cite."
                )
            ],
            "references": [
                _reference(
                    1,
                    "SEA-AD middle temporal gyrus sample rows (CC BY 4.0, non-commercial use only), as "
                    "held in tests/viz/samples.py. A test fixture, not a publication.",
                )
            ],
        },
    )

    # --- agent 10, docking: a horizontal bar per compound --------------------------------------
    docking = _spec(s.viz.docking_score_spec, s.docking_report())
    runs["demo-dock-scores"] = _envelope(
        run_id="demo-dock-scores",
        agent="dock",
        status="ok",
        api_version=api_version,
        result={
            "question": "How do two reference compounds score against receptor 7XYZ?",
            "docking": s.docking_report(),
            "charts": [docking],
            "claims": [
                _claim(
                    "In this sample result AutoDock Vina 1.2.5 scores the first compound at "
                    "-9.2 kcal/mol and the second at -7.4 kcal/mol against receptor 7XYZ.",
                    tier="computational_prediction",
                    source="AutoDock Vina 1.2.5 on 7XYZ, tests/viz/samples.py",
                ),
                _claim(
                    "A Vina score is a scoring-function estimate and is consistent with, not evidence "
                    "of, a measured binding affinity.",
                    tier="computational_prediction",
                    source="AutoDock Vina 1.2.5 on 7XYZ, tests/viz/samples.py",
                ),
            ],
            "dropped_claims": [
                _dropped(
                    "The compound the engine returned no score for cannot be ranked, so it is listed "
                    "beside the chart rather than drawn at the bottom of it."
                )
            ],
            "references": [
                _reference(
                    1,
                    "Docking sample scores (AutoDock Vina 1.2.5, receptor 7XYZ) as held in "
                    "tests/viz/samples.py. A test fixture, not a publication.",
                )
            ],
        },
    )

    # --- agent 12, target prioritisation: a stacked bar per target -----------------------------
    targets = _spec(s.viz.target_evidence_spec, s.target_ranking())
    runs["demo-targets-evidence"] = _envelope(
        run_id="demo-targets-evidence",
        agent="targets",
        status="ok",
        api_version=api_version,
        result={
            "question": "How does the evidence behind APP and APOE break down for Alzheimer disease?",
            "ranking": s.target_ranking(),
            "charts": [targets],
            "claims": [
                _claim(
                    "In this sample ranking APP scores 0.42, of which 0.28 comes from genetic "
                    "association and 0.14 from text-mined literature.",
                    tier="computational_prediction",
                    source="Open Targets 26.09 sample, tests/viz/samples.py",
                ),
                _claim(
                    "The weights behind this ordering are UNCALIBRATED placeholders, so the order of "
                    "targets is not a validated priority list. The caption says so on the chart.",
                    tier="computational_prediction",
                    source="Open Targets 26.09 sample, tests/viz/samples.py",
                ),
            ],
            "dropped_claims": [
                _dropped(
                    "The datatype Open Targets lists no evidence for contributes no segment, so it "
                    "supports no claim either way."
                )
            ],
            "references": [
                _reference(
                    1,
                    "Open Targets release 26.09 ranking sample for MONDO_0004975, as held in "
                    "tests/viz/samples.py. A test fixture, not a publication.",
                )
            ],
        },
    )

    # --- agent 13, pathways: a dot plot of over-represented terms ------------------------------
    pathways = _spec(s.viz.pathway_enrichment_spec, s.enrichment())
    runs["demo-pathways-enrichment"] = _envelope(
        run_id="demo-pathways-enrichment",
        agent="pathways",
        status="ok",
        api_version=api_version,
        result={
            "question": "Which Reactome pathways are over-represented in this gene list?",
            "enrichment": s.enrichment(),
            "charts": [pathways],
            "claims": [
                _claim(
                    "In this sample enrichment, amyloid fiber formation covers 5 of its 20 genes at an "
                    "FDR of 0.0012, below the result's own threshold of 0.05.",
                    tier="database",
                    source="Reactome 91 sample, tests/viz/samples.py",
                ),
                _claim(
                    "Haemostasis is above the threshold at an FDR of 0.31 and is drawn in its own "
                    "series with its own marker, not dropped from the plot.",
                    tier="database",
                    source="Reactome 91 sample, tests/viz/samples.py",
                ),
            ],
            "dropped_claims": [
                _dropped(
                    "A term with no FDR and a term with no gene counts cannot be placed on either axis, "
                    "so neither supports a claim about enrichment."
                )
            ],
            "references": [
                _reference(
                    1,
                    "Reactome release 91 enrichment sample (Reactome is CC BY 4.0), as held in "
                    "tests/viz/samples.py. A test fixture, not a publication.",
                )
            ],
        },
    )

    # --- agent 14, trials: counts by phase and by status ---------------------------------------
    by_phase = _spec(s.viz.trials_landscape_spec, s.landscape(), by="phase")
    by_status = _spec(s.viz.trials_landscape_spec, s.landscape(), by="status")
    runs["demo-trials-landscape"] = _envelope(
        run_id="demo-trials-landscape",
        agent="trials",
        status="ok",
        api_version=api_version,
        result={
            "question": "What does the registry landscape look like for this condition?",
            "landscape": s.landscape(),
            "charts": [by_phase, by_status],
            "claims": [
                _claim(
                    "In this sample landscape 10 registry records declare phase 2 and 4 declare "
                    "phase 3, out of 42 records read from a registry total of 57.",
                    tier="database",
                    source="ClinicalTrials.gov API 2.0.0 sample, tests/viz/samples.py",
                ),
                _claim(
                    "These are registry records, not results: a record may declare more than one "
                    "phase, which is why the phase counts need not sum to the record count.",
                    tier="database",
                    source="ClinicalTrials.gov API 2.0.0 sample, tests/viz/samples.py",
                ),
            ],
            "dropped_claims": [
                _dropped(
                    "One phase row carried an unreadable count, so it is excluded with that reason "
                    "rather than plotted as a zero."
                )
            ],
            "references": [
                _reference(
                    1,
                    "ClinicalTrials.gov landscape sample (API 2.0.0, data timestamp 2026-11-06), as "
                    "held in tests/viz/samples.py. A test fixture, not a publication.",
                )
            ],
        },
    )

    # =====================================================================================
    # The eight agents with no chart builder. A fixture for each, so every agent in the
    # catalogue has a worked example rather than "no sample here".
    #
    # Each case is chosen to exercise the guard that agent is supposed to enforce, not its
    # happy path: a researcher opening the demo should see what a refusal looks like, since
    # a refusal is the output that distinguishes this pipeline from a chatbot. Two of the
    # eight end in a block (`structure`, `critique`), one drops a claim (`ask`), and one
    # stops on budget (`report`). That ratio is deliberate.
    #
    # Every report below is built by constructing the agent's own result model and dumping
    # it, exactly as `_spec` calls the real chart builders. That catches a renamed field, a
    # wrong type and a value outside a Literal -- it caught nine such errors while this was
    # written, including a tool name that does not exist. It does NOT check that the values
    # MEAN what a live run would mean by them: a shape-valid payload can still describe a
    # state the pipeline never produces, so each fixture below is also checked against the
    # guard it depicts. `charts_excluded` carries the runner's own wording for
    # that agent, imported from `_NO_CHART_REASON` so the two cannot drift apart.
    # =====================================================================================

    from bioagents.api.runner import _NO_CHART_REASON

    def _chartless(agent: str) -> dict[str, Any]:
        """The chart fields a chart-less agent's run carries: the runner's own recorded reason.

        `charts` is absent rather than `[]`, which is what `AgentRunner._charts` returns for
        these agents -- an empty list would say "a chart was built and it was empty".
        """
        return {"charts_excluded": _NO_CHART_REASON[agent]}

    # --- agent 2, literature Q&A: a claim dropped for a quote that is not verbatim -----------
    from bioagents.agents.claims import (
        Citation,
        CitedAnswer,
        Claim,
        DroppedClaim,
        Reference,
        VerifiedClaim,
    )
    from bioagents.agents.pipeline import PipelineResult

    ask_answer = CitedAnswer(
        run_id="demo-ask-trem2",
        question="Does the TREM2 R47H variant increase Alzheimer's disease risk, and by how much?",
        status="answered",
        claims=[
            VerifiedClaim(
                statement=(
                    "In this sample answer, the R47H variant of TREM2 is reported as associated with "
                    "increased Alzheimer's disease risk."
                ),
                ref_numbers=[1],
                citation_ids=[25],
                gene_ids=["HGNC:17761"],
                document_ids=[53],
            ),
            VerifiedClaim(
                statement=(
                    "The association is reported for carriers of the minor allele; this sample does not "
                    "state an effect size, because no retrieved chunk carried one verbatim."
                ),
                ref_numbers=[1],
                citation_ids=[25],
                gene_ids=["HGNC:17761"],
                document_ids=[53],
            ),
        ],
        dropped=[
            DroppedClaim(
                claim=Claim(
                    statement=(
                        "The R47H variant confers an odds ratio of 4.5 for late-onset Alzheimer's disease."
                    ),
                    citations=[Citation(kind="quote", chunk_id=25, quote="increase risk")],
                ),
                reason=(
                    "The quote offered for the odds ratio was not verbatim in the chunk it cited, so the "
                    "claim was dropped rather than reported. This is the citation guard refusing a number "
                    "the sources do not support in those words -- the question asked 'by how much', and the "
                    "honest answer in this sample is that the retrieved text does not say."
                ),
            )
        ],
        references=[
            Reference(
                number=1,
                document_id=53,
                text=(
                    "Sample literature record held in this repository's test fixtures, standing in for a "
                    "PubMed abstract on TREM2 variants. A fixture, not a publication."
                ),
            )
        ],
    )
    runs["demo-ask-trem2"] = _envelope(
        run_id="demo-ask-trem2",
        agent="ask",
        status="ok",
        api_version=api_version,
        result={
            **PipelineResult(
                run_id="demo-ask-trem2",
                question=ask_answer.question,
                answer=ask_answer,
                status="ok",
            ).model_dump(mode="json"),
            **_chartless("ask"),
        },
    )

    # --- agent 7, variant interpretation: ClinVar's label is quoted, never ours --------------
    from bioagents.agents.variant_interpreter import VariantReport
    from bioagents.variants.evidence import EvidenceItem, VariantEvidence
    from bioagents.variants.models import ClinVarRecord, NormalisedVariant

    gba1_variant = NormalisedVariant(
        clingen_ca_id=None,
        hgvs_g="NC_000001.11:g.155235252T>C",
        hgvs_c="NM_000157.4:c.1226A>G",
        hgvs_p="NP_000148.2:p.Asn409Ser",
        transcript="NM_000157.4",
        gene_hgnc_id="HGNC:4177",
        rsids=["rs76763715"],
        gnomad_id=None,
        clinvar_variation_ids=["4288"],
        agreement="single_source",
        services=["sample fixture"],
        warnings=[
            "This sample records one normaliser only; a live run reconciles several and reports "
            "disagreement between them."
        ],
    )
    variant_evidence = VariantEvidence(
        variant=gba1_variant,
        clinvar=[
            ClinVarRecord(
                variation_id="4288",
                accession="VCV000004288",
                title="NM_000157.4(GBA1):c.1226A>G (p.Asn409Ser)",
                classification="Pathogenic",
                review_status="criteria provided, multiple submitters, no conflicts",
                stars=2,
                conflicting=False,
                conditions=["Gaucher disease"],
                last_evaluated=None,
                submitter_count=None,
                # Left empty rather than carrying an invented ClinVar release string: a fabricated
                # release date would be a database fact this sample did not read.
                release="",
            )
        ],
        frequency=None,
        vep=None,
        items=[
            EvidenceItem(
                source="ClinVar",
                tier="database",
                # The attributed-quote form `ClinVar classification: "..."` is the ONE span exempt
                # from this package's banned-word check (variants/models.py `_ATTRIBUTED_QUOTE_RE`).
                # Describing the rule in prose would have used the banned words themselves, which the
                # live agent cannot emit -- so the rule is demonstrated instead of described.
                statement=(
                    'ClinVar classification: "Pathogenic" -- quoted verbatim and attributed to the '
                    "submitting database. This pipeline reports the database's own label and never "
                    "substitutes a label of its own, and never applies ACMG codes as a verdict."
                ),
                value=None,
                licence="public domain (NCBI)",
                commercial_use_ok=True,
            ),
            EvidenceItem(
                source="gnomAD",
                tier="database",
                statement=(
                    "Population frequency is withheld in this sample rather than estimated, because no "
                    "frequency record was retrieved for it."
                ),
                value=None,
                licence="sample fixture",
                commercial_use_ok=False,
            ),
        ],
        acmg_code_suggestions=[],
        conflicts=[
            "This sample carries no conflicting submission; a live run lists each submitter's "
            "classification separately when they disagree, and does not resolve the disagreement."
        ],
        gaps=[
            "No effect size, penetrance or age-of-onset figure is reported, because none was retrieved.",
        ],
        disclaimer=(
            "An evidence summary only. Classifications belong to the submitting databases and are quoted, "
            "not reinterpreted. Research use only; not for clinical decisions."
        ),
    )
    runs["demo-variant-gba1"] = _envelope(
        run_id="demo-variant-gba1",
        agent="variant",
        status="ok",
        api_version=api_version,
        result={
            # The request's own question, echoed as the six chart fixtures already do:
            # `VariantReport` has no `question` field, so without this a card has no title.
            "question": (
                "What evidence is recorded for GBA1 p.Asn409Ser, and how is it classified?"
            ),
            **VariantReport(
                status="ok",
                evidence=variant_evidence,
                # No claims: a `Claim` needs a citation that survives the shared citation check,
                # and a pub_year metadata citation is evidence for a publication year and nothing
                # else -- `metadata_only_reason` drops any metadata-only claim whose statement does
                # not state that field alone. An empty list is what this run honestly produces; the
                # evidence items above carry the content.
                claims=[],
                findings=[],
                message="",
            ).model_dump(mode="json"),
            **_chartless("variant"),
        },
    )

    # --- agent 8, transcripts: database counts are filed, statistics are not ----------------
    from bioagents.agents.transcript_analyst import ToolStatement as TranscriptStatement
    from bioagents.agents.transcript_analyst import TranscriptReport

    runs["demo-transcripts-mapt"] = _envelope(
        run_id="demo-transcripts-mapt",
        agent="transcripts",
        status="ok",
        api_version=api_version,
        result={
            "question": (
                "Which MAPT transcripts are annotated, and what are the MANE UTR lengths?"
            ),
            **TranscriptReport(
                status="ok",
                hgnc_id="HGNC:6893",
                results=[
                    TranscriptStatement(
                        tool="list_transcripts",
                        target="HGNC:6893",
                        statement=(
                            "In this sample result the transcript list holds 9 entries -- a fixture "
                            "value, not a reading of Ensembl. What the tier records is the KIND of "
                            "fact this is: a count taken straight from database records, which is "
                            "what agent 8 files to the gene dossier as a database fact."
                        ),
                        evidence_tier="database",
                    ),
                    TranscriptStatement(
                        tool="get_transcript_regions",
                        target="ENST00000262410",
                        statement=(
                            "In this sample result the MANE Select 5' UTR is 142 nt and the 3' UTR is "
                            "4,138 nt. These are fixture values standing in for lengths read from the "
                            "record; a length read from a record is a database fact, which is why the "
                            "tier says so."
                        ),
                        evidence_tier="database",
                    ),
                    TranscriptStatement(
                        tool="fold_rna_region",
                        target="ENST00000262410",
                        statement=(
                            "The folded 5' UTR window has a minimum free energy of -30.2 kcal/mol. This is "
                            "our own computation, so it is returned here but NOT written to the gene "
                            "dossier -- only database-tier facts are."
                        ),
                        evidence_tier="computational_prediction",
                    ),
                ],
                # No claims, for the reason given in the variant fixture above: a pub_year citation
                # cannot carry a biological statement past the shared citation check. The tool
                # statements above carry the content, each with its own evidence tier.
                claims=[],
                literature_status="searched",
            ).model_dump(mode="json"),
            **_chartless("transcripts"),
        },
    )

    # --- agent 6, structure: the residue-numbering guard STOPS the run ----------------------
    # The contract requires this check before any distance is measured: if the paper's wild-type
    # residue is not that residue at that position in the reference sequence, the run stops. This
    # is the most important fixture of the eight -- it is the difference between a pipeline that
    # checks a claim and one that measures a distance on the wrong protein and reports it.
    #
    # The case is GBA1 legacy "N370S", which is one of the three mismatches this repository has
    # actually verified against live UniProt (see the docstring of bioagents.structure.numbering:
    # P04062 carries a 39-residue signal peptide, so UniProt 370 is F and the residue the paper
    # means is N409). Using a verified mismatch matters: an invented one would state a false fact
    # about a real reference sequence, in a record tiered `database`, on a page a researcher reads.
    # The record's fields are shaped as `check_residue_numbering` really returns them -- a short
    # `reason` code, `expected`/`found` as letter+position, and candidate frames as the sentences
    # `_candidate_frames` writes -- rather than as prose in the wrong fields.
    from bioagents.agents.structure_validator import ClaimSite, NumberingRecord, StructureReport

    runs["demo-structure-numbering-stop"] = _envelope(
        run_id="demo-structure-numbering-stop",
        agent="structure",
        status="refused",
        api_version=api_version,
        result={
            **StructureReport(
                status="refused",
                question=(
                    "A paper reports the GBA1 N370S substitution. Before measuring anything, is that "
                    "residue N at position 370 of the reference sequence?"
                ),
                sites=[
                    ClaimSite(
                        uniprot_id="P04062",
                        wild_type="N",
                        position=370,
                        numbering_frame="as given in the paper",
                    )
                ],
                numbering_checks=[
                    NumberingRecord(
                        uniprot_id="P04062",
                        wild_type="N",
                        position=370,
                        numbering_frame="as given in the paper",
                        ok=False,
                        reason="mismatch",
                        expected="N370",
                        found="F370",
                        candidate_frames=[
                            "as given, against the sequence we hold (536 aa): position 370 is F, "
                            "not N",
                            "mature-protein numbering (add the 39-residue signal peptide): "
                            "position 409 is N",
                        ],
                        isoform_used="P04062",
                        checked="before_measurement",
                    )
                ],
                verdicts=[],
                warnings=[
                    "No structural verdict is reported, because the numbering check did not pass. "
                    "After a mismatch every structure lookup and every measurement is refused, and "
                    "only a refused report can be submitted.",
                    "The candidate frames above are what the run offers instead of a measurement: "
                    "the paper's own numbering statement has to be cited before it can continue.",
                ],
                message=(
                    "Refused before measuring: the residue named in the claim is not that residue at "
                    "that position in the reference sequence. Legacy numbering is the usual cause -- "
                    "here the signal peptide accounts for the offset -- and a distance measured in the "
                    "wrong frame would describe a different residue from the one the paper is about."
                ),
                literature_searched=True,
            ).model_dump(mode="json"),
            **_chartless("structure"),
        },
    )

    # --- agent 11, medchem: properties reported without a single overclaiming word ----------
    from bioagents.agents.medchem import MedchemReport

    runs["demo-compound-lrrk2-cns"] = _envelope(
        run_id="demo-compound-lrrk2-cns",
        agent="compound",
        status="ok",
        api_version=api_version,
        result={
            "question": (
                "What are the computed CNS-relevant properties of this LRRK2 inhibitor?"
            ),
            **MedchemReport(
                status="ok",
                run_id="demo-compound-lrrk2-cns",
                # No claims, same reason. The tool results below carry the numbers and their tiers.
                claims=[],
                # One tool result, so the sample actually carries the numbers its question asks about.
                # `results` is `list[dict]` on this model, shaped as a ToolOutcome dump.
                results=[
                    {
                        "tool": "compute_properties",
                        "status": "ok",
                        "inchikey": "BSYNRYMUTXBXSQ-UHFFFAOYSA-N",
                        "release": "",
                        "result": {
                            "molecular_weight": 180.16,
                            "tpsa": 63.6,
                            "clogp": 1.19,
                            "hbd": 1,
                            "hba": 3,
                            "rotatable_bonds": 2,
                            "note": (
                                "Fixture values for a placeholder structure, standing in for "
                                "descriptors computed from a public record. Calculated descriptors, "
                                "not measurements."
                            ),
                        },
                    }
                ],
                notes=[
                    "Every number here is a calculated descriptor, never an observed result: no "
                    "measured brain-to-plasma ratio was retrieved, so none is reported.",
                    "The wording guard on this agent refuses promotional language, so this report states "
                    "measured ranges and their sources instead of characterising the molecule.",
                ],
                findings=[],
            ).model_dump(mode="json"),
            **_chartless("compound"),
        },
    )

    # --- agent 17, experiment designer: every number ties back to a calculation -------------
    from bioagents.agents.experiment_designer import (
        ASSUMED_LABEL,
        AssayChoice,
        ExperimentDesignReport,
        PlannedControl,
        ProposedEffectSize,
        ProposedPlan,
        ResultStatement,
    )

    design_plan = ProposedPlan(
        hypothesis=(
            "Reducing TREM2 expression in iPSC-derived microglia lowers phagocytic uptake of "
            "fluorescently labelled substrate relative to a non-targeting control."
        ),
        design="Two-arm comparison, knockdown versus non-targeting control, run in three independent batches.",
        assays=[AssayChoice(assay="microglia_phagocytosis", other_reason="")],
        n_biological=6,
        n_technical=3,
        sample_size_result_id="ss001",
        sample_size_tool="two_sample_power",
        # Deliberately the ASSUMED branch, not the literature one. A literature basis would need a
        # retrieved quote containing the number itself, and inventing "a standardised mean difference
        # of 0.45" as a published figure is exactly the kind of sentence a reader would carry away as
        # a real citable finding. An assumed effect size is the honest option here, and it shows more
        # of what this agent is for: the assumption is labelled, and the sensitivity row below says
        # what the sample size does if the assumption is wrong.
        effect_size=ProposedEffectSize(
            basis="assumed",
            value=0.45,
            label=ASSUMED_LABEL,
            statement=(
                f"The effect size is {ASSUMED_LABEL}: no retrieved source supplied one, so the "
                "calculation uses an assumed value and the sensitivity row records what happens if "
                "it is optimistic."
            ),
            effect_size_result_id="es001",
        ),
        sensitivity=[
            {
                "result_id": "ss002",
                "note": (
                    "At a smaller assumed effect the same calculation returns a larger n; both runs are "
                    "recorded so the proposal's sensitivity to the assumption is visible."
                ),
            }
        ],
        controls=[
            PlannedControl(
                assay="microglia_phagocytosis",
                category="negative",
                text="Non-targeting guide, same transduction and selection as the knockdown arm.",
                checklist_result_id="cc001",
            ),
            PlannedControl(
                assay="microglia_phagocytosis",
                category="assay",
                text="Cytochalasin-treated wells to establish the uptake floor for this plate.",
                checklist_result_id="cc001",
            ),
        ],
        randomisation="Well positions assigned by the plate-layout tool, not by hand.",
        blinding="Image analysis performed on relabelled files, with the key held outside the analysis.",
        plate_layout_result_id="pl001",
        analysis_plan=(
            "Linear mixed model with batch as a random effect, fixed before any data is collected."
        ),
        assumptions=[
            "The effect size is assumed rather than sourced, so the sample size rests on that "
            "assumption; the sensitivity row is the check on it.",
            "Power is calculated for the biological replicate count, treating technical replicates as "
            "repeated measures rather than independent samples.",
        ],
        statements=[
            ResultStatement(
                result_ref="ss001",
                statement=(
                    "n = 6 biological replicates per arm comes from this power calculation at the quoted "
                    "effect size; it is not a rule of thumb."
                ),
            ),
            ResultStatement(
                result_ref="es001",
                statement=(
                    f"The 0.45 standardised mean difference is {ASSUMED_LABEL}, not a published "
                    "figure; ss002 records the sample size at a smaller assumed effect."
                ),
            ),
            ResultStatement(
                result_ref="pl001",
                statement="The well assignment is the plate-layout tool's output for this arm count.",
            ),
        ],
        literature_status="found",
    )
    runs["demo-design-trem2-phagocytosis"] = _envelope(
        run_id="demo-design-trem2-phagocytosis",
        agent="design",
        status="ok",
        api_version=api_version,
        result={
            **ExperimentDesignReport(
                status="ok",
                question=(
                    "Design an experiment to test whether TREM2 knockdown reduces phagocytosis in "
                    "iPSC-derived microglia."
                ),
                gene="HGNC:17761",
                plan=design_plan,
                caveats=[
                    "This is a proposal, not a protocol: nothing here has been run, and every number is "
                    "the output of a calculation recorded alongside it.",
                ],
                literature_searched=True,
            ).model_dump(mode="json"),
            **_chartless("design"),
        },
    )

    # --- agent 18, hypothesis critic: a retracted citation BLOCKS ---------------------------
    # The headline guard of this agent. A claim resting on a retracted paper is not softened or
    # footnoted -- the critique returns `blocked`, and the report that cited it cannot proceed.
    from bioagents.agents.hypothesis_critic import (
        CitedDocument,
        CritiqueItem,
        CritiqueResult,
        StatementFacts,
        TargetStatement,
    )

    runs["demo-critique-retracted"] = _envelope(
        run_id="demo-critique-retracted",
        agent="critique",
        status="ok",
        api_version=api_version,
        result={
            "question": (
                "Does the evidence support the proposed mechanism for this gene?"
            ),
            **CritiqueResult(
                status="ok",
                verdict="blocked",
                # "report", not "claim": `parse_target` builds a claim-mode statement from a bare
                # string with no citations, so a claim-mode critique that cites documents cannot
                # occur in a live run.
                mode="report",
                run_id="demo-critique-retracted",
                statements=[
                    TargetStatement(
                        text=(
                            "The proposed mechanism is supported by a reported association between the "
                            "gene and disease progression."
                        ),
                        evidence_tier="computational_prediction",
                        citations=[Citation(kind="quote", chunk_id=25, quote="increase risk")],
                    )
                ],
                items=[
                    CritiqueItem(
                        statement_index=0,
                        check="retraction",
                        severity="blocker",
                        finding=(
                            "One cited source is recorded as retracted. A retracted paper cannot support a "
                            "claim, so this critique returns 'blocked' rather than lowering confidence: the "
                            "statement must be re-sourced or withdrawn."
                        ),
                        required_fix=(
                            "Remove the retracted citation and re-source the statement, or withdraw the "
                            "statement. The retraction check runs against Crossref and Europe PMC on every "
                            "cited work, so a retracted source cannot be carried forward by editing wording."
                        ),
                        origin="code",
                    ),
                    CritiqueItem(
                        statement_index=0,
                        check="tier_and_wording",
                        severity="major",
                        finding=(
                            "With the retracted source set aside, the remaining support for this statement "
                            "is a computational prediction, which cannot carry a claim phrased as an "
                            "observed association."
                        ),
                        required_fix="Rephrase as a prediction, or cite a literature-tier source.",
                        # Code writes only `retraction` and `citation` items; a tier/wording item
                        # is the model's own reading, so its origin is "model".
                        origin="model",
                    ),
                ],
                checks=[
                    StatementFacts(
                        index=0,
                        # The retraction lives on the cited DOCUMENT, which is where `code_blockers`
                        # reads it (`doc.retraction_status == "retracted"`). It is deliberately NOT
                        # in `citation_failures`: a retraction is not a failure of the citation
                        # check, and putting it there would record the one fact this fixture exists
                        # to show in a field no consumer reads for it.
                        documents=[
                            CitedDocument(
                                document_id=53,
                                doi="10.0000/sample.retracted",
                                retraction_status="retracted",
                                cite_as=["Crossref", "Europe PMC"],
                            )
                        ],
                        citation_failures=[],
                        missing_numbers=[],
                        cited_tiers=["computational_prediction"],
                    )
                ],
                # No evidence_tier= argument: CritiqueResult defaults to the prediction tier,
                # because a critique is the model's own judgement. Overriding it to "literature"
                # would present a prediction as published evidence -- the exact thing this
                # fixture exists to show the pipeline refusing.
                writes_dossier_findings=False,
                message=(
                    "Blocked: a cited source is retracted. In this sample the critic refuses the statement "
                    "outright rather than reporting it with a caveat."
                ),
            ).model_dump(mode="json"),
            **_chartless("critique"),
        },
    )

    # --- agent 19, report writer: traced sentences and an honest budget stop ----------------
    from bioagents.agents.orchestrator import OrchestratorReport

    runs["demo-report-apoe"] = _envelope(
        run_id="demo-report-apoe",
        agent="report",
        status="budget_stopped",
        api_version=api_version,
        result={
            **OrchestratorReport(
                run_id="demo-report-apoe",
                question="What is known about APOE in Alzheimer's disease?",
                status="budget_stopped",
                route="orchestrated",
                finalised=False,
                ledger_ids=[1, 2, 3, 4],
                cost_usd=0.41,
                # The stop narrative belongs in `budget_stop_reason`, which is the field `_Run.report()`
                # fills from `self.budget.stop_reason`. `cost_note` is left at its default on purpose:
                # a live run never writes a budget story there, so putting one there would teach a
                # reader to look in the wrong place.
                budget_stop_reason=(
                    "The next call's projected cost would have crossed the $1 cap, so the budget guard "
                    "refused it. The guard declines a call it cannot afford rather than finishing the "
                    "report and billing past the ceiling."
                ),
                not_completed=[
                    "The critic's review pass did not run, so no sentence in this report has been "
                    "challenged by agent 18.",
                ],
                steps_used=27,
                # Zero, and `specialist_results` is empty, because this sample records the STOP and
                # not the specialists' own output. Their output is not missing from the gallery: the
                # other thirteen samples here are exactly those specialist runs.
                specialist_calls=0,
                # No markdown_path: `report_path` names a file only once one is written, and nothing
                # ran here. A path would imply a file a reader could open.
                message=(
                    "Partial report, reported as partial. A finalised report carries a [L<id>] marker on "
                    "every traced sentence, tying it to an entry in the evidence ledger (migration 0007); "
                    "this run was stopped before finalising, so it is marked unfinalised rather than "
                    "presented as complete, and the ledger ids above are the entries it had opened."
                ),
            ).model_dump(mode="json"),
            **_chartless("report"),
        },
    )

    _check_every_builder_is_demoed(runs)
    _check_every_agent_is_demoed(runs)
    return runs


def _check_every_agent_is_demoed(runs: Mapping[str, Mapping[str, Any]]) -> None:
    """Fail loudly when an agent the API publishes has no demo run at all.

    The agents are read off `REQUEST_MODELS`, the same mapping the API builds its catalogue from,
    so a fifteenth agent added later shows up here as a missing fixture rather than as "no sample
    here" on a deployed page. This is the enumeration CLAUDE.md asks for in place of a hand-written
    list: the six chart builders already have `_check_every_builder_is_demoed`, and this is its
    counterpart for the agents that have no chart.
    """
    from bioagents.api.runner import REQUEST_MODELS

    demoed = {
        str(envelope.get("result", {}).get("agent", ""))
        for envelope in runs.values()
        if isinstance(envelope.get("result"), Mapping)
    }
    missing = sorted(set(REQUEST_MODELS) - demoed)
    if missing:
        raise SystemExit(
            "every agent the API publishes needs a demo run, and these have none: "
            + ", ".join(missing)
            + ". Add one to build_runs() in this file."
        )


def _check_every_builder_is_demoed(runs: Mapping[str, Mapping[str, Any]]) -> None:
    """Fail loudly when a chart builder has no demo run, rather than quietly shipping five of six.

    The builders are read off `bioagents.viz.__all__` by `tests.viz.samples`, so this is an
    enumeration and not a second hand-written list: the lesson of CLAUDE.md is that a green run over a
    hand-written list says nothing about what the list forgot. The match is by title, since a spec
    does not record which function made it.
    """
    from tests.viz import samples as s

    titles: set[str] = set()
    for envelope in runs.values():
        result = envelope.get("result", {})
        charts = result.get("charts", []) if isinstance(result, Mapping) else []
        for chart in charts:
            if isinstance(chart, Mapping):
                titles.add(str(chart.get("title", "")))

    missing: list[str] = []
    for name, sample in s.SAMPLES.items():
        expected = sample.spec(name).title
        if expected not in titles:
            missing.append(f"{name} (expected a chart titled {expected!r})")
    if missing:
        raise SystemExit(
            "every chart builder needs a demo run, and these have none: "
            + "; ".join(sorted(missing))
            + ". Add one to build_runs() in this file."
        )


# --------------------------------------------------------------------------- employer-facing labels

#: `tests/viz/samples.py` names its excluded rows with deliberately unnatural strings -- `FDRWITHHELD`,
#: `ZZ nothing measured` -- and its own comment says why: they are "short and distinctive, so [they] can
#: also be looked for in rendered SVG text". They are **leak sentinels**: the honesty tests search for
#: them in rendered output to prove an excluded row never reached a series. Renaming them at the source
#: would buy prettier demo pages by blunting the test that protects the invariant, so they stay.
#:
#: They do, however, reach the page. Two of them render as visible body text in the demo's excluded-rows
#: list, which is the part of the demo most worth showing -- the pipeline declining to plot what it could
#: not measure, and saying why. The behaviour is right; only the wording is wrong. So the sentinels are
#: swapped for readable equivalents **here, on the way out**, and nowhere else.
#:
#: Each replacement must describe the same thing the sentinel described. This map may make a label
#: readable; it may not make an excluded row look measured, or a withheld number look reported.
DISPLAY_NAMES: dict[str, str] = {
    "ZZZZZZZZZZZZZZ-UHFFFAOYSA-N": "Sample compound, not scored",
    "ZZ term with no counts": "Pathway term with no gene counts",
    "ZZ term with no FDR": "Pathway term with no FDR",
    "ZZ unreadable count": "Trial phase with an unreadable count",
    "ZZ nothing measured": "Cell type with no measurements",
    "FDRWITHHELD": "Sample gene B",
    "ABSENTGENE": "Sample gene C",
}

#: Sample constants that are shown to the reader unchanged, each with the reason it is not a sentinel.
#: An exemption list is a place defects hide, so this one is short, explicit and checked: every
#: upper-case string constant in `tests.viz.samples` must appear either here or in `DISPLAY_NAMES`.
LITERAL_SAMPLE_LABELS: dict[str, str] = {
    "ASPIRIN_INCHIKEY": "a real InChIKey for a real compound; it is an identifier, not a placeholder",
    "DONEPEZIL_INCHIKEY": "likewise -- donepezil is a real CNS drug and the key is its real one",
}


def _check_every_sample_label_is_classified() -> None:
    """Fail when `samples.py` grows a label this module has never been told about.

    Enumerated from the module rather than hand-listed, for the reason CLAUDE.md gives: a green run
    over a hand-written list says nothing about what the list forgot. A new sentinel added to
    `samples.py` must be either renamed for display or explicitly declared literal -- it cannot
    default into the demo unnoticed.
    """
    from tests.viz import samples as s

    unclassified: list[str] = []
    for name in dir(s):
        if not name.isupper():
            continue
        value = getattr(s, name)
        if not isinstance(value, str):
            continue
        if value in DISPLAY_NAMES or name in LITERAL_SAMPLE_LABELS:
            continue
        unclassified.append(f"{name} = {value!r}")
    if unclassified:
        raise SystemExit(
            "tests/viz/samples.py has label constants this module does not classify: "
            + "; ".join(sorted(unclassified))
            + ". Add each to DISPLAY_NAMES (if it is a sentinel that would read badly on the page) "
            "or to LITERAL_SAMPLE_LABELS (if it is a real identifier), in "
            "src/bioagents/bench/demo_fixtures.py."
        )


def _relabel(value: Any) -> Any:
    """Replace every sentinel with its readable form, everywhere in the structure.

    Substring replacement, not whole-string: the builders embed these labels in sentences, so the
    excluded-row reason reads "no FDR was reported for this term -- ZZ term with no FDR". Longest
    first, so no replacement can eat the prefix of another.
    """
    if isinstance(value, str):
        text = value
        for sentinel in sorted(DISPLAY_NAMES, key=len, reverse=True):
            if sentinel in text:
                text = text.replace(sentinel, DISPLAY_NAMES[sentinel])
        return text
    if isinstance(value, Mapping):
        return {key: _relabel(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_relabel(item) for item in value]
    return value


def _check_no_sentinel_survives(text: str, path: Path) -> None:
    """Refuse to ship a fixture that still contains a sentinel.

    Without this the map rots in silence: a builder starts emitting a label in a field `_relabel`
    does not reach, or a sentinel is spelled differently, and the demo quietly shows `ZZ ...` again.
    The check reads the serialised bytes, so it cannot be fooled by where in the structure the
    string sits.
    """
    found = sorted({sentinel for sentinel in DISPLAY_NAMES if sentinel in text})
    if found:
        raise SystemExit(
            f"{path} still contains test sentinels after relabelling: "
            + ", ".join(repr(sentinel) for sentinel in found)
            + ". _relabel() did not reach them -- fix the traversal, do not rename them in "
            "tests/viz/samples.py, where they are deliberate leak detectors."
        )


# ------------------------------------------------------------------------------------- writing


def _write(path: Path, payload: Mapping[str, Any]) -> int:
    """Write one fixture file, newline-terminated and stably ordered, and return its byte size."""
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(_relabel(payload), indent=2, sort_keys=False, ensure_ascii=False) + "\n"
    _check_no_sentinel_survives(text, path)
    path.write_text(text, encoding="utf-8")
    return len(text.encode("utf-8"))


def main(argv: Sequence[str] | None = None) -> int:
    """Write `agents.json` and `runs.json` into the output directory and report what was written."""
    parser = argparse.ArgumentParser(
        prog="python -m bioagents.bench.demo_fixtures",
        description="Generate the web UI's demo-mode fixtures from this repo's own chart builders.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("web/demo"),
        help="directory the JSON files are written to (default: web/demo)",
    )
    args = parser.parse_args(argv)

    _check_every_sample_label_is_classified()
    api_version = _api_version()
    agents = build_agents()
    runs = build_runs(api_version)

    header = {"notice": NOTICE, "generated_by": COMMAND, "generated_from": PROVENANCE}
    agents_bytes = _write(
        args.out / "agents.json",
        {**header, "api_version": api_version, "agents": agents},
    )
    runs_bytes = _write(args.out / "runs.json", {**header, "runs": runs})

    # `charts` is absent on a run whose agent has no chart builder, which is most of them now:
    # those carry `charts_excluded` instead. Counting with `.get` keeps the summary honest rather
    # than crashing on the agents that correctly have no figure.
    chart_count = sum(len(envelope["result"].get("charts", ())) for envelope in runs.values())
    chartless = sum(1 for e in runs.values() if "charts_excluded" in e["result"])
    print(f"wrote {args.out / 'agents.json'}: {len(agents)} agents, {agents_bytes} bytes")
    print(
        f"wrote {args.out / 'runs.json'}: {len(runs)} runs, {chart_count} charts, "
        f"{chartless} with a recorded reason for having none, {runs_bytes} bytes"
    )
    print("these are sample outputs built from test fixtures, not recordings of live agent runs")
    return 0


if __name__ == "__main__":  # pragma: no cover - exercised by running the script
    sys.exit(main())
