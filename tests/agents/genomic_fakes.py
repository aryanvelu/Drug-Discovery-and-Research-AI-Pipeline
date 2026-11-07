"""Offline doubles for agent 5's agentic layer (`agents/genomic_analyst.py`, contract 18.13).

Nothing here touches the network, a database, a real model or a real key. The edges are:

* `FakeLLMClient` for the model (scripted; every request recorded) -- from `tests.agents.wave6_fakes`;
* `FakeConnectionFactory` from `tests.retrieval.helpers` for Postgres;
* `GenomicsStubs` for the six piece-13.1 tools (HGNC, GEO, GTEx, GDC) and `StatsStubs` for the seven
  piece-13.2 statistics tools, both built on the **real** pydantic input models, so every argument the
  model passes is validated by exactly the code the live tools use (rule 4). Only the bodies are canned.
* `ad_detail()` is a hand-built `SeriesDetail` whose group split is clean, and `PROPOSAL` is the real
  `propose_groups` output for it, so the confirmation gate is exercised against a genuine proposal id
  and a genuine `proposal_hash`.

The statistics bodies are stubbed on purpose: `tests/genomics/` already drives the real DESeq2, rank-test
and GDC paths. What is under test here is the layer above them -- the confirmation gate, the number and
citation checks, the tiers, the findings and the loop.
"""
from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

from bioagents.agents import genomic_analyst as ga
from bioagents.genomics import tools as gt
from bioagents.genomics.geo import SeriesDetail
from bioagents.genomics.groups import GroupRule, propose_groups
from bioagents.genomics.ids import GeneIdentity
from bioagents.genomics.ledger import GeneEffect
from bioagents.genomics.stats import COMPOSITION_NOTE, TIER_NOTE
from bioagents.tools import Tool
from tests.genomics.helpers import make_detail, sample_record

# --------------------------------------------------------------------------------- the subject gene

APOE = GeneIdentity(
    hgnc_id="HGNC:613",
    symbol="APOE",
    ensembl_id="ENSG00000130203",
    prev_symbols=[],
    aliases=["AD2"],
    uniprot_ids=["P02649"],
    entrez_id="348",
)
ACCESSION = "GSE48350"
GDC_PROJECT = "TCGA-GBM"

CASE_VALUE = "Alzheimer's disease"
CONTROL_VALUE = "normal"
CASE_RULE = GroupRule(label="Alzheimer", field="diagnosis", equals=[CASE_VALUE])
CONTROL_RULE = GroupRule(label="control", field="diagnosis", equals=[CONTROL_VALUE])


def ad_detail(*, n_case: int = 6, n_control: int = 6, accession: str = ACCESSION) -> SeriesDetail:
    """A GEO series whose metadata supports one clean 6-vs-6 split: one sample per donor, one platform."""
    samples = []
    for index in range(n_case):
        samples.append(
            sample_record(
                f"GSM10{index:04d}",
                characteristics=[
                    f"diagnosis: {CASE_VALUE}", f"donor: case{index}", "age: 78", "sex: F",
                    "rin: 7.1", "pmi: 5",
                ],
            )
        )
    for index in range(n_control):
        samples.append(
            sample_record(
                f"GSM20{index:04d}",
                characteristics=[
                    f"diagnosis: {CONTROL_VALUE}", f"donor: ctrl{index}", "age: 78", "sex: F",
                    "rin: 7.1", "pmi: 5",
                ],
            )
        )
    return make_detail(samples, accession=accession)


DETAIL = ad_detail()
PROPOSAL = propose_groups(DETAIL, CASE_RULE, CONTROL_RULE)
PID = PROPOSAL.proposal_id


# --------------------------------------------------------------------------------- canned tool bodies


def provenance(source: str = "test fixture") -> dict[str, Any]:
    return {
        "source": source,
        "tool_version": gt.TOOL_VERSION,
        "parameters": {"fixture": True},
        "timestamp": "2026-11-06T00:00:00+00:00",
    }


RESOLVE_GENE_OUTPUT: dict[str, Any] = {
    "found": True,
    "hgnc_id": APOE.hgnc_id,
    "symbol": APOE.symbol,
    "ensembl_id": APOE.ensembl_id,
    "uniprot_ids": list(APOE.uniprot_ids),
    "entrez_id": APOE.entrez_id,
    "prev_symbols": [],
    "aliases": list(APOE.aliases),
    "source_symbols": {"gtex": "APOE", "gdc": "APOE", "geo": "APOE"},
    "search_terms": ["APOE", "AD2"],
    "evidence_tier": gt.EVIDENCE_TIER,
    "provenance": provenance("rest.genenames.org (HGNC)"),
}

SEARCH_GEO_OUTPUT: dict[str, Any] = {
    "query": "APOE Alzheimer hippocampus",
    "returned": 1,
    "series": [
        {
            "accession": ACCESSION,
            "title": "Aging and Alzheimer brain regions",
            "summary": "Post-mortem hippocampus.",
            "n_samples": 12,
            "gdstype": "Expression profiling by high throughput sequencing",
        }
    ],
    "note": gt.GEO_SEARCH_NOTE,
    "evidence_tier": gt.EVIDENCE_TIER,
    "provenance": provenance("NCBI GEO (E-utilities db=gds)"),
}

GTEX_OUTPUT: dict[str, Any] = {
    "found": True,
    "hgnc_id": APOE.hgnc_id,
    "symbol": "APOE",
    "gtex_symbol": "APOE",
    "dataset_id": "gtex_v10",
    "gencode_id": "ENSG00000130203.12",
    "donors": "GTEx donors are healthy post-mortem donors.",
    "tissues": [
        {"tissue_site_detail_id": "Brain_Cortex", "median": 56.3, "unit": "TPM", "gencodeId": "ENSG00000130203.12"},
        {"tissue_site_detail_id": "Liver", "median": 9.41, "unit": "TPM", "gencodeId": "ENSG00000130203.12"},
    ],
    "evidence_tier": gt.EVIDENCE_TIER,
    "provenance": provenance("GTEx Portal API v2"),
}

GDC_OUTPUT: dict[str, Any] = {
    "project_id": GDC_PROJECT,
    "cases": 617,
    "open_star_counts_files": 391,
    "data_release": "46.0",
    "gdc_symbol": "APOE",
    "facets": {"samples.sample_type": {"Primary Tumor": 592, "Solid Tissue Normal": 25}},
    "note": gt.GDC_SCOPE_NOTE,
    "evidence_tier": gt.EVIDENCE_TIER,
    "provenance": provenance("GDC API (api.gdc.cancer.gov)"),
}


def qc_output(*, brain: bool = False, integer_counts: bool = True, n_case: int = 6, n_control: int = 6,
              dataset_id: str = ACCESSION) -> dict[str, Any]:
    return {
        "status": "ok",
        "computed": True,
        "dataset_id": dataset_id,
        "proposal_id": PID,
        "n_case": n_case,
        "n_control": n_control,
        "integer_counts": integer_counts,
        "scale": "counts",
        "row_id_type": "entrez",
        "rows": 39376,
        "brain_tissue": brain,
        "library_size_median": 24_310_000,
        "detected_rows_median": 18_204,
        "outliers": [],
        "sex_mismatches": [],
        "markers_available": brain,
        "warnings": [],
        "evidence_tier": gt.STATS_TIER,
        "derived_from": "database",
        "note": TIER_NOTE,
        "provenance": provenance("NCBI GEO uniform counts"),
    }


def de_output(
    *,
    tool: str = "de_rnaseq_counts",
    brain: bool = False,
    measured: bool = True,
    log2fc: float = 0.62,
    fdr: float = 0.0123,
    dataset_id: str = ACCESSION,
    datasets_tried: int = 1,
) -> dict[str, Any]:
    """One differential-expression result: APOE measured, plus a second gene so cross-gene leaks are visible."""
    output: dict[str, Any] = {
        "status": "ok",
        "computed": True,
        "method": "DESeq2 (PyDESeq2 Wald)",
        "dataset_id": dataset_id,
        "proposal_id": PID,
        "contrast": "condition: case vs control",
        "case_label": "Alzheimer",
        "control_label": "control",
        "n_case": 6,
        "n_control": 6,
        "genes_tested": 17_432,
        "significant_genes": 884,
        "alpha": 0.05,
        "lambda_inflation": 1.07,
        "lambda_flagged": False,
        "brain_tissue": brain,
        "outliers": [],
        "sex_mismatches": [],
        "evidence_tier": gt.STATS_TIER,
        "derived_from": "database",
        "datasets_tried": datasets_tried,
        "note": gt.STATS_NOTE,
        "genes": [
            {
                "symbol": "APOE", "row_id": "348", "measured": measured,
                "log2_fold_change": log2fc, "p_value": 0.000417, "fdr": fdr, "significant": True,
            },
            {
                "symbol": "MAPT", "row_id": "4137", "measured": True,
                "log2_fold_change": 3.33, "p_value": 0.00099, "fdr": 0.0444, "significant": True,
            },
        ],
        "provenance": provenance("NCBI GEO uniform counts"),
    }
    if brain:
        output["composition_note"] = COMPOSITION_NOTE
        output["qc"] = {"dataset_id": dataset_id, "brain_tissue": True, "integer_counts": True}
        output["markers"] = [
            {"symbol": "RBFOX3", "role": "neurons (NeuN)", "case_mean": 41.2, "control_mean": 77.9},
        ]
    if tool == "tcga_tumor_vs_normal":
        output["method"] = "DESeq2 (PyDESeq2 Wald), tumour vs adjacent normal"
        output["scope_note"] = gt.GDC_SCOPE_NOTE
    return output


CORRELATE_OUTPUT: dict[str, Any] = {
    "status": "ok",
    "computed": True,
    "method": "spearman",
    "dataset_id": ACCESSION,
    "proposal_id": PID,
    "gene_a": "APOE",
    "gene_b": "",
    "sample_field": "age",
    "coefficient": 0.41,
    "p_value": 0.038,
    "n": 12,
    "warnings": [],
    "evidence_tier": gt.STATS_TIER,
    "derived_from": "database",
    "note": gt.STATS_NOTE,
    "provenance": provenance("NCBI GEO uniform counts"),
}

COMBINE_OUTPUT: dict[str, Any] = {
    "status": "ok",
    "computed": True,
    "gene": "APOE",
    "dataset_id": ACCESSION,
    "datasets_tried": 1,
    "datasets_with_result": 1,
    "direction_agreement": "up in 1 of 1",
    "effects": [
        {"dataset_id": ACCESSION, "gene": "APOE", "method": "DESeq2 (PyDESeq2 Wald)",
         "log2_fold_change": 0.62, "fdr": 0.0123, "direction": "up", "significant": True, "measured": True},
    ],
    "evidence_tier": gt.STATS_TIER,
    "derived_from": "database",
    "note": gt.STATS_NOTE,
    "provenance": provenance("analysis ledger of this run"),
}


# --------------------------------------------------------------------------------- the stubbed tool sets


def _tool(name: str, model: type, run: Any, *, timeout_s: float = 60.0) -> Tool:
    return Tool(
        name=name,
        description=f"Offline stub for {name}; the real input model validates every argument.",
        input_model=model,
        fn=run,
        timeout_s=timeout_s,
    )


class GenomicsStubs:
    """The six piece-13.1 tools with canned bodies, real input models and a real `propose_groups`."""

    def __init__(self, detail: SeriesDetail | None = None, payloads: dict[str, Any] | None = None) -> None:
        self.detail = detail if detail is not None else DETAIL
        self.payloads: dict[str, Any] = {
            "resolve_gene": RESOLVE_GENE_OUTPUT,
            "search_geo_series": SEARCH_GEO_OUTPUT,
            "gtex_expression": GTEX_OUTPUT,
            "gdc_cohort_summary": GDC_OUTPUT,
        }
        self.payloads.update(payloads or {})
        self.calls: list[tuple[str, dict[str, Any]]] = []

    # `make_genomics_tools(http, cache_dir, *, dossier_conn_factory=..., now=...)`
    def factory(self, _http: Any, _cache_dir: Any, **_kw: Any) -> list[Tool]:
        return [
            _tool("resolve_gene", gt.ResolveGeneInput, self._canned("resolve_gene")),
            _tool("search_geo_series", gt.SearchGeoSeriesInput, self._canned("search_geo_series")),
            _tool("inspect_geo_series", gt.InspectGeoSeriesInput, self._inspect),
            _tool("propose_groups", gt.ProposeGroupsInput, self._propose),
            _tool("gtex_expression", gt.GtexExpressionInput, self._canned("gtex_expression")),
            _tool("gdc_cohort_summary", gt.GdcCohortSummaryInput, self._canned("gdc_cohort_summary")),
        ]

    def _canned(self, name: str) -> Any:
        def run(args: Any, _ctx: Any) -> dict[str, Any]:
            self.calls.append((name, args.model_dump()))
            return copy.deepcopy(self.payloads[name])

        return run

    def _inspect(self, args: Any, _ctx: Any) -> dict[str, Any]:
        self.calls.append(("inspect_geo_series", args.model_dump()))
        detail = self.detail
        return {
            "accession": detail.summary.accession,
            "summary": detail.summary.model_dump(),
            "n_samples_parsed": len(detail.samples),
            "has_ncbi_counts": True,
            "data_hash": detail.data_hash,
            "warnings": list(detail.warnings),
            "fields": {"diagnosis": {"distinct": 2, "values": {CASE_VALUE: 6, CONTROL_VALUE: 6}}},
            "value_combinations": list(detail.value_combinations),
            "evidence_tier": gt.EVIDENCE_TIER,
            "provenance": provenance("NCBI GEO (acc.cgi SOFT text view)"),
        }

    def _propose(self, args: Any, _ctx: Any) -> dict[str, Any]:
        """The real `propose_groups`, over the detail `ga.inspect_geo_series` is patched to return."""
        self.calls.append(("propose_groups", args.model_dump()))
        detail = ga.inspect_geo_series(None, args.accession.upper(), Path("."))
        proposal = propose_groups(
            detail,
            GroupRule(label=args.case_label, field=args.case_field, equals=list(args.case_values)),
            GroupRule(label=args.control_label, field=args.control_field, equals=list(args.control_values)),
            list(args.covariates),
        )
        assert proposal.status == "proposed"  # no tool may ever hand back a confirmed split
        output = proposal.model_dump()
        output = {"status": output.pop("status"), "blocks": output.pop("blocks"), **output}
        output["note"] = gt.PROPOSAL_NOTE
        output["evidence_tier"] = gt.EVIDENCE_TIER
        output["provenance"] = provenance("NCBI GEO sample metadata (group proposal computed locally)")
        return output


STATS_MODELS: dict[str, type] = {
    "run_qc": gt.RunQcInput,
    "de_rnaseq_counts": gt.DifferentialExpressionInput,
    "de_rank_test": gt.DifferentialExpressionInput,
    "correlate": gt.CorrelateInput,
    "tcga_tumor_vs_normal": gt.DifferentialExpressionInput,
    "combine_results": gt.CombineResultsInput,
    "show_ledger": gt.ShowLedgerInput,
}


class StatsStubs:
    """The seven piece-13.2 tools with canned bodies; `show_ledger` reads the run's real ledger.

    `calls` records only the tools whose BODY ran, so a test can tell "the gate refused before the tool"
    from "the tool ran and refused itself".
    """

    def __init__(self, payloads: dict[str, Any] | None = None) -> None:
        self.payloads: dict[str, Any] = {
            "run_qc": qc_output(),
            "de_rnaseq_counts": de_output(),
            "de_rank_test": de_output(tool="de_rank_test"),
            "correlate": CORRELATE_OUTPUT,
            "tcga_tumor_vs_normal": de_output(tool="tcga_tumor_vs_normal", dataset_id=GDC_PROJECT),
            "combine_results": COMBINE_OUTPUT,
        }
        self.payloads.update(payloads or {})
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self.ledger: Any = None
        self.proposals: Any = None

    @property
    def names(self) -> list[str]:
        return [name for name, _ in self.calls]

    # `make_statistics_tools(http, cache_dir, proposals, *, ledger=..., ...)`
    def factory(self, _http: Any, _cache_dir: Any, proposals: Any, **kw: Any) -> list[Tool]:
        self.proposals = proposals
        self.ledger = kw.get("ledger")
        return [_tool(name, model, self._body(name)) for name, model in STATS_MODELS.items()]

    def _body(self, name: str) -> Any:
        def run(args: Any, ctx: Any) -> dict[str, Any]:
            self.calls.append((name, args.model_dump()))
            if name == "show_ledger":
                return self._ledger_payload(ctx)
            payload = copy.deepcopy(self.payloads[name])
            if name in ga.DE_TOOLS:
                self._record(ctx, name, payload)
            return payload

        return run

    def _record(self, ctx: Any, name: str, payload: dict[str, Any]) -> None:
        if self.ledger is None:
            return
        dataset = str(payload.get("dataset_id") or "")
        self.ledger.record(ctx.run_id, "dataset_considered", name, dataset,
                           outcome=f"split {PID} confirmed by a human")
        effects = [
            GeneEffect(
                dataset_id=dataset, gene=str(row["symbol"]), method=str(payload.get("method") or ""),
                n_case=int(payload.get("n_case") or 0), n_control=int(payload.get("n_control") or 0),
                log2_fold_change=row.get("log2_fold_change"), p_value=row.get("p_value"),
                fdr=row.get("fdr"), significant=bool(row.get("significant")),
                measured=bool(row.get("measured")),
            )
            for row in payload.get("genes") or []
        ]
        self.ledger.record(ctx.run_id, "result", name, dataset, outcome="computed", effects=effects)

    def _ledger_payload(self, ctx: Any) -> dict[str, Any]:
        if self.ledger is None:
            return {"status": "empty", "computed": False, "datasets_tried": 0}
        payload = self.ledger.summary(ctx.run_id).model_dump()
        payload.update({
            "status": "ok", "computed": True, "evidence_tier": gt.STATS_TIER,
            "derived_from": "database", "note": TIER_NOTE,
            "provenance": provenance("analysis ledger of this run"),
        })
        return payload
