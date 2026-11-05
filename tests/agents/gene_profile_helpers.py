"""Stubs and builders for the gene profile tests (piece 5.10, contract 17.4).

`World` holds what each stubbed tool returns (a dict, an exception to raise, or a callable taking the validated
arguments) and records every call that reached a tool body. `install(monkeypatch, world)` replaces the tool
factories that `gene_profile._Gatherer` calls, so every step still runs through a real `ToolRegistry` (argument
validation, timeout, exception capture) and a real `StepLogger`, but no HTTP client is ever touched.

The stub tools log one inner step through the `logger_factory` they were given, so a test can see whether the
run's single StepLogger really reached the tools (contract 15.10).

No network, no database, no API key, no real LLM.
"""
from __future__ import annotations

import copy
import itertools
import time
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from bioagents.agents import gene_profile as gp
from bioagents.config import Settings
from bioagents.genomics.ids import GeneIdentity
from bioagents.llm.types import ToolCall
from bioagents.retrieval.embedder import FakeEmbedder
from bioagents.retrieval.session import RetrievalSession
from bioagents.retrieval.tools import VectorSearchInput
from bioagents.steplog import MemorySink, StepLogger
from bioagents.tools import Tool, ToolContext, ToolRegistry
from bioagents.variants.evidence import VariantEvidence, summarise_evidence
from bioagents.variants.models import (
    AlleleCounts,
    ClinVarRecord,
    NormalisedVariant,
    PopulationFrequency,
    VepAnnotation,
)
from tests.retrieval.helpers import FakeConnectionFactory, make_chunk, make_row

APOE = GeneIdentity(hgnc_id="HGNC:613", symbol="APOE", ensembl_id="ENSG00000130203")
HGNC = APOE.hgnc_id
TS = "2026-11-05T10:00:00+00:00"

# Variant 1: written as an rsID; ClinVar quotes "Pathogenic"; AlphaMissense "likely_pathogenic".
V1 = "rs7412"
G1 = "NC_000019.10:g.44908822C>T"
C1 = "NM_000041.4:c.526C>T"
P1 = "NP_000032.1:p.Arg176Cys"
# Variant 2: written as HGVS c.; ClinVar quotes "risk factor"; AlphaMissense "ambiguous".
V2 = "NM_000041.4:c.388T>C"
G2 = "NC_000019.10:g.44908684T>C"
C2 = "NM_000041.4:c.388T>C"
P2 = "NP_000032.1:p.Cys130Arg"
# An allele of another gene (MAPT), used to check findings are never filed under APOE.
G_OTHER = "NC_000017.11:g.46010389C>T"

CHUNK_TEXT = "APOE is highly expressed in astrocytes and microglia in the human cortex."
QUOTE = "APOE is highly expressed in astrocytes and microglia"

SECRET_KEY = "sk-ant-api03-GENEPROFILE-SECRET-0123456789"
SECRET_OPENAI = "sk-proj-GENEPROFILE-OPENAI-SECRET"
SECRET_PASSWORD = "hunter2-gene-profile"


# ============================================================================== tool outputs


def atlas_rows() -> list[dict[str, Any]]:
    """Six CELLxGENE cell-type rows (only the top five become findings)."""
    rows = [
        ("UBERON:0000955", "brain", "CL:0000127", "astrocyte", 0.8123, 0.85, 8123, 10000),
        ("UBERON:0000955", "brain", "CL:0000129", "microglial cell", 0.6457, 0.66, 2583, 4000),
        ("UBERON:0002107", "liver", "CL:0000182", "hepatocyte", 0.5912, 0.6, 5912, 10000),
        ("UBERON:0000955", "brain", "CL:0000128", "oligodendrocyte", 0.3301, 0.34, 990, 2999),
        ("UBERON:0002048", "lung", "CL:0000235", "macrophage", 0.2789, 0.29, 558, 2001),
        ("UBERON:0000178", "blood", "CL:0000576", "monocyte", 0.1555, 0.16, 311, 2000),
    ]
    return [
        {"tissue_id": t, "tissue_label": tl, "cell_type_id": c, "cell_type_label": cl, "frac_expressing": f,
         "api_pc": pc, "denominator_mismatch": False, "n_expressing": n, "n_cells": total}
        for t, tl, c, cl, f, pc, n, total in rows
    ]


def atlas_ok(rows: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    return {
        "status": "ok", "message": "", "evidence_tier": "database",
        "licence": "CELLxGENE Gene Expression aggregated values (no licence stated)", "commercial_use_ok": False,
        "provenance": {"source": "CELLxGENE Gene Expression (wmg/v2)", "tool_version": "bioagents.singlecell/0.2",
                       "parameters": {"gene": HGNC, "top_n": 37}, "timestamp": TS, "snapshot_id": "1730851200"},
        "snapshot_id": "1730851200",
        "top_cell_types": atlas_rows() if rows is None else rows,
        "top_tissues": [{"tissue_label": "brain", "frac_expressing": 0.4567},
                        {"tissue_label": "liver", "frac_expressing": 0.3921},
                        {"tissue_label": "lung", "frac_expressing": 0.1234}],
    }


def gtex_rows() -> list[dict[str, Any]]:
    """Six GTEx tissues (only the top five become findings)."""
    rows = [
        ("Liver", 3015.42, 1, 1.0, "ENST00000252486", 0.91),
        ("Adrenal Gland", 1250.7, 2, 0.4148, "ENST00000252486", 0.88),
        ("Brain - Spinal cord", 812.33, 3, 0.2694, "ENST00000446996", 0.62),
        ("Brain - Cortex", 510.81, 4, 0.1694, "ENST00000252486", 0.71),
        ("Pituitary", 389.6, 5, 0.1292, "ENST00000252486", 0.69),
        ("Lung", 210.25, 6, 0.0697, "ENST00000252486", 0.77),
    ]
    return [{"tissue": t, "median_tpm": m, "rank": r, "fraction_of_top": f, "dominant_isoform": iso,
             "dominant_fraction": df} for t, m, r, f, iso, df in rows]


def gtex_ok(rows: list[dict[str, Any]] | None = None, **ranking: Any) -> dict[str, Any]:
    stats = {"tau": 0.87, "brain_ranks": {"Brain - Cortex": 4, "Brain - Spinal cord": 3},
             "log2_brain_vs_top": -1.25, **ranking}
    return {
        "status": "ok", "message": "", "evidence_tier": "database",
        "licence": "GTEx Portal open-access terms", "commercial_use_ok": True,
        "provenance": {"source": "GTEx Portal API v2", "tool_version": "bioagents.transcripts/0.3",
                       "parameters": {"hgnc_id": HGNC}, "timestamp": TS, "release": "v10"},
        "dataset_id": "gtex_v10", "gencode_id": "ENSG00000130203.10", "gtex_symbol": "APOE", "n_tissues": 54,
        "tissues": gtex_rows() if rows is None else rows,
        "ranking_statistics": stats,
    }


def isoform_ok(hgvs_g: str = G1, hgvs_c: str | None = C1, hgvs_p: str | None = P1, *, n_hit: int = 3,
               n_transcripts: int = 7, n_protein_changed: int = 2, hit_fraction: float = 0.4286) -> dict[str, Any]:
    return {
        "status": "ok", "message": "", "evidence_tier": "database",
        "licence": "Ensembl REST / VEP terms (not verified)", "commercial_use_ok": False,
        "provenance": {"source": "Ensembl VEP + GTEx", "tool_version": "bioagents.transcripts/0.3",
                       "parameters": {"variant": hgvs_g}, "timestamp": TS},
        "variant": {"hgvs_g": hgvs_g, "hgvs_c": hgvs_c, "hgvs_p": hgvs_p},
        "hgvs_g": hgvs_g, "n_hit": n_hit, "n_transcripts": n_transcripts, "n_protein_changed": n_protein_changed,
        "hit_fraction": hit_fraction, "not_hit_fraction": round(1 - hit_fraction, 4),
        "tissue_summary": {"n_tissues_dominant_hit": 30, "n_tissues_dominant_not_hit": 20,
                           "n_tissues_dominant_unmatched": 3, "n_tissues_no_dominant": 1},
    }


# ============================================================================== agent 7 evidence (real templates)


def normalised(hgvs_g: str = G1, hgvs_c: str | None = C1, hgvs_p: str | None = P1, *, gene: str | None = HGNC,
               gnomad_id: str | None = "19-44908822-C-T") -> NormalisedVariant:
    return NormalisedVariant(
        clingen_ca_id=None, hgvs_g=hgvs_g, hgvs_c=hgvs_c, hgvs_p=hgvs_p, transcript="NM_000041.4",
        gene_hgnc_id=gene, rsids=["rs7412"], gnomad_id=gnomad_id, clinvar_variation_ids=["17864"],
        agreement="agree", services=["ClinGen Allele Registry", "VariantValidator"], warnings=[],
    )


def make_evidence(
    hgvs_g: str = G1, hgvs_c: str | None = C1, hgvs_p: str | None = P1, *, gene: str | None = HGNC,
    classification: str = "Pathogenic", accession: str = "VCV000017864", am_class: str | None = "likely_pathogenic",
    am_score: float | None = 0.9876, cadd: float | None = 28.4, ac: int = 12, an: int = 1_000_000,
    af: float = 1.2e-05, observed: bool = True, lookup_errors: dict[str, str] | None = None,
) -> VariantEvidence:
    """A real agent 7 summary (fixed templates in variants.evidence) for one allele."""
    variant = normalised(hgvs_g, hgvs_c, hgvs_p, gene=gene)
    record = ClinVarRecord(
        variation_id="17864", accession=accession, title=f"{hgvs_c or hgvs_g}", classification=classification,
        review_status="criteria provided, single submitter", stars=1, conflicting=False,
        conditions=["Alzheimer disease"], last_evaluated=None, submitter_count=3, release="ClinVar 2026-10",
    )
    frequency = PopulationFrequency(
        gnomad_id="19-44908822-C-T", dataset="gnomad_r4",
        exome=AlleleCounts(ac=ac, an=an, af=af, af_ci95=(af * 0.5, af * 1.8), homozygotes=0),
        genome=None, faf95_max=af * 0.6, ancestry=[], filters=[], release="gnomAD v4.1",
    ) if observed else None
    vep = VepAnnotation(
        most_severe_consequence="missense_variant", transcript="ENST00000252486.9",
        consequence_terms=["missense_variant"], hgvs_p=hgvs_p, alphamissense=am_score, alphamissense_class=am_class,
        cadd_phred=cadd, spliceai={"DS_AG": 0.01, "DS_AL": 0.0, "DS_DG": 0.02, "DS_DL": 0.0},
    )
    return summarise_evidence(variant, [record], frequency, vep, settings=Settings(), lookup_errors=lookup_errors,
                              vep_release="113")


def evidence_v2() -> VariantEvidence:
    return make_evidence(G2, C2, P2, classification="risk factor", accession="VCV000000441",
                         am_class="ambiguous", am_score=0.4321, cadd=15.5, ac=7, an=152_000, af=4.605e-05)


def evidence_output(evidence: VariantEvidence | None = None, *, hgvs_g: str | None = None,
                    status: str = "ok", message: str = "") -> dict[str, Any]:
    """What the summarise_evidence tool returns: status first, the normalised variant, tier, licence, provenance."""
    variant = evidence.variant if evidence is not None else None
    g = hgvs_g if hgvs_g is not None else (variant.hgvs_g if variant else G1)
    return {
        "status": status, "message": message, "evidence_tier": "database",
        "licence": "ClinVar public data; gnomAD CC0; Ensembl terms (not verified)", "commercial_use_ok": False,
        "provenance": {"source": "agent 7 summarise_evidence", "tool_version": "bioagents.variants/0.2",
                       "parameters": {"hgvs_g": g}, "timestamp": TS},
        "variant": {"hgvs_g": g, "hgvs_c": variant.hgvs_c if variant else None,
                    "hgvs_p": variant.hgvs_p if variant else None},
    }


# ============================================================================== stubbed tool inputs


class AtlasIn(BaseModel):
    model_config = ConfigDict(extra="forbid")
    gene: str = Field(min_length=1, max_length=64)
    top_n: int = Field(ge=1, le=50)


class RankingIn(BaseModel):
    model_config = ConfigDict(extra="forbid")
    hgnc_id: str = Field(pattern=r"^HGNC:\d+$")
    dataset_id: Literal["gtex_v8", "gtex_v10", "gtex_v11"]


class EvidenceIn(BaseModel):
    model_config = ConfigDict(extra="forbid")
    variant: str = Field(min_length=1, max_length=200)  # agent 7's VariantQuery.text limit
    gene: str | None = Field(default=None, min_length=1, max_length=64)
    numbering: Literal["hgvs", "legacy_protein", "rsid", "genomic"]


class IsoformsIn(BaseModel):
    model_config = ConfigDict(extra="forbid")
    variant: str = Field(min_length=1, max_length=200)
    hgnc_id: str = Field(pattern=r"^HGNC:\d+$")
    numbering: Literal["hgvs", "legacy_protein", "rsid", "genomic"]
    dataset_id: Literal["gtex_v8", "gtex_v10", "gtex_v11"]
    max_isoforms: int = Field(ge=1, le=200)


class CompareIn(BaseModel):
    model_config = ConfigDict(extra="forbid")
    dataset_ids: list[str] = Field(min_length=2, max_length=8)
    genes: list[str] = Field(min_length=1, max_length=20)
    case_label: str
    control_label: str


class DecoyIn(BaseModel):
    model_config = ConfigDict(extra="forbid")
    x: int = 0


# ============================================================================== the world


Spec = Any  # dict | list | BaseException | Callable[[BaseModel], Any]


class World:
    """What every stubbed step returns, and a record of what reached each tool body."""

    def __init__(self) -> None:
        self.identity: GeneIdentity | BaseException | None = APOE
        self.identity_terms: list[str] = []
        self.atlas: Spec = atlas_ok()
        self.gtex: Spec = gtex_ok()
        self.gtex_timeout_s: float | None = None
        self.evidence: dict[str, Spec] = {
            V1: ([make_evidence()], evidence_output(make_evidence())),
            V2: ([evidence_v2()], evidence_output(evidence_v2())),
        }
        self.isoforms: dict[str, Spec] = {V1: isoform_ok(), V2: isoform_ok(G2, C2, P2, n_hit=5, n_protein_changed=4,
                                                                           hit_fraction=0.7143)}
        self.search: Spec = [make_chunk(1, text=CHUNK_TEXT)]
        self.compare: Spec = {"status": "ok", "message": "", "evidence_tier": "database", "expression": []}
        self.catalogue: Spec = []
        self.sea_ad_selection: tuple[list[Any], str] = (
            [SimpleNamespace(dataset_id="11111111-1111-4111-8111-111111111111"),
             SimpleNamespace(dataset_id="22222222-2222-4222-8222-222222222222")], "")
        self.variant_tools_error: BaseException | None = None
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self.catalogue_calls = 0
        self.logger_factories: list[tuple[str, Callable[[str], Any]]] = []
        self.registered_decoys = ("find_mirna_sites", "normalise_variant")

    # ---------------------------------------------------------------- helpers

    def names_called(self) -> list[str]:
        return [name for name, _ in self.calls]

    def args_of(self, name: str) -> list[dict[str, Any]]:
        return [args for n, args in self.calls if n == name]

    def _factory(self, label: str) -> Callable[[str], Any] | None:
        found = [f for name, f in self.logger_factories if name == label]
        return found[-1] if found else None


def _resolve(spec: Spec, args: BaseModel) -> Any:
    value = spec(args) if callable(spec) and not isinstance(spec, BaseException) else spec
    if isinstance(value, BaseException):
        raise value
    return copy.deepcopy(value)


def _stub(world: World, name: str, model: type[BaseModel], spec_for: Callable[[BaseModel], Spec],
          factory_label: str, *, timeout_s: float = 30.0,
          after: Callable[[BaseModel, Any], Any] | None = None) -> Tool:
    def fn(args: BaseModel, ctx: ToolContext) -> Any:
        world.calls.append((name, args.model_dump()))
        factory = world._factory(factory_label)
        if factory is not None:  # the tool logs one inner step through the logger it was given (15.10)
            factory(ctx.run_id).log("tool", f"inner_{name}", {"run_id_seen": ctx.run_id})
        value = _resolve(spec_for(args), args)
        return after(args, value) if after is not None else value

    return Tool(name=name, description=f"stub {name}", input_model=model, fn=fn, timeout_s=timeout_s)


def install(monkeypatch: Any, world: World) -> None:
    """Replace every tool factory and HTTP-backed helper the gene profile run uses."""

    def resolve(http: Any, term: str, **_: Any) -> GeneIdentity | None:
        world.identity_terms.append(term)
        if isinstance(world.identity, BaseException):
            raise world.identity
        return world.identity

    class FakeSupport:
        def __init__(self, identity_http: Any, cxg_http: Any, cache_dir: Path, settings: Settings, *,
                     logger_factory: Callable[[str], Any] | None = None, atlas_http: Any = None) -> None:
            world.logger_factories.append(("singlecell", logger_factory))

    def atlas_tool(support: Any) -> Tool:
        return _stub(world, "expression_across_body", AtlasIn, lambda a: world.atlas, "singlecell")

    def compare_tool(support: Any) -> Tool:
        return _stub(world, "compare_cell_types", CompareIn, lambda a: world.compare, "singlecell")

    def transcript_tools(transcripts_http: Any, identity_http: Any, cache_dir: Path, *, settings: Settings,
                         logger_factory: Callable[[str], Any] | None = None, **_: Any) -> list[Tool]:
        world.logger_factories.append(("transcripts", logger_factory))
        ranking = _stub(world, "tissue_expression_ranking", RankingIn, lambda a: world.gtex, "transcripts",
                        timeout_s=world.gtex_timeout_s or 30.0)
        isoforms = _stub(world, "map_variant_to_isoforms", IsoformsIn,
                         lambda a: world.isoforms.get(a.variant, {"status": "error", "message": "no stub"}),
                         "transcripts")
        decoy = _stub(world, "find_mirna_sites", DecoyIn, lambda a: {"status": "ok"}, "transcripts")
        return [decoy, ranking, isoforms]

    def variant_tools(variant_http: Any, gnomad_http: Any, *, settings: Settings, structure_http: Any = None,
                      evidence_sink: list[VariantEvidence] | None = None,
                      logger_factory: Callable[[str], Any] | None = None, **_: Any) -> list[Tool]:
        if world.variant_tools_error is not None:
            raise world.variant_tools_error
        world.logger_factories.append(("variants", logger_factory))

        def spec(args: BaseModel) -> Spec:
            return world.evidence.get(args.variant, {"status": "error", "message": "no stub evidence"})

        def after(args: BaseModel, value: Any) -> Any:
            if isinstance(value, tuple):  # (evidences recorded in the sink, tool output)
                evidences, output = value
                if evidence_sink is not None:
                    evidence_sink.extend(evidences)
                return output
            return value

        summary = _stub(world, "summarise_evidence", EvidenceIn, spec, "variants", after=after)
        decoy = _stub(world, "normalise_variant", DecoyIn, lambda a: {"status": "ok"}, "variants")
        return [decoy, summary]

    def vector_search_tool(conn_factory: Any, embedder: Any, session: RetrievalSession, *_: Any,
                           **__: Any) -> Tool:
        def after(args: BaseModel, value: Any) -> Any:
            session.record(value)
            return [{"chunk_id": c.chunk_id, "title": c.title, "text": c.text} for c in value]

        return _stub(world, "vector_search", VectorSearchInput, lambda a: world.search, "none", after=after)

    def catalogue(http: Any) -> Any:
        world.catalogue_calls += 1
        if isinstance(world.catalogue, BaseException):
            raise world.catalogue
        return world.catalogue

    monkeypatch.setattr(gp, "resolve_gene_identity", resolve)
    monkeypatch.setattr(gp, "SingleCellSupport", FakeSupport)
    monkeypatch.setattr(gp, "make_expression_across_body_tool", atlas_tool)
    monkeypatch.setattr(gp, "make_compare_cell_types_tool", compare_tool)
    monkeypatch.setattr(gp, "make_transcript_tools", transcript_tools)
    monkeypatch.setattr(gp, "make_variant_interpreter_tools", variant_tools)
    monkeypatch.setattr(gp, "make_vector_search_tool", vector_search_tool)
    monkeypatch.setattr(gp, "catalogue_records", catalogue)
    monkeypatch.setattr(gp, "select_sea_ad_datasets", lambda records, settings: world.sea_ad_selection)


def clients(*, cxg: bool = True) -> gp.ProfileClients:
    """Placeholder clients: every step that would use them is stubbed, so they are never called."""
    return gp.ProfileClients(identity_http=object(), transcripts_http=object(), variant_http=object(),
                             gnomad_http=object(), structure_http=None, atlas_http=object(),
                             cxg_http=object() if cxg else None)


def document_responder(sql: str, params: Any) -> list[dict[str, Any]]:
    """Answers agent 3's document lookup for document 101 (the document of chunk 1)."""
    if "FROM documents" in sql and params and params[0] == 101:
        row = make_row(1, text=CHUNK_TEXT)
        return [{"id": 101, "source": "pubmed", "title": row["title"], "authors": ["Doe J"],
                 "journal": row["journal"], "pub_year": 2023, "doi": row["doi"], "pmid": row["pmid"],
                 "pmcid": None}]
    return []


class Run(SimpleNamespace):
    """The outcome of one build_gene_profile call and everything needed to inspect it."""


def run_profile(monkeypatch: Any, tmp_path: Path, world: World | None = None, *, variants: Any = (V1, V2),
                llm: Any = None, include_sea_ad: bool = False, gene: str = "APOE", cxg: bool = True,
                conn_factory: Any = None, settings: Settings | None = None) -> Run:
    world = world or World()
    install(monkeypatch, world)
    sink = MemorySink()
    logger = StepLogger("run-gene-profile", [sink])
    session = RetrievalSession()
    factory = conn_factory if conn_factory is not None else FakeConnectionFactory(document_responder)
    profile = gp.build_gene_profile(
        llm, factory, FakeEmbedder(), clients(cxg=cxg), gene, variants,
        settings=settings or Settings(), session=session, cache_dir=tmp_path / "cache",
        include_sea_ad=include_sea_ad, logger=logger,
    )
    return Run(profile=profile, world=world, sink=sink, logger=logger, session=session, conn_factory=factory)


# ============================================================================== narrative helpers

_ids = itertools.count(1)


def call(name: str, **arguments: Any) -> ToolCall:
    return ToolCall(id=f"toolu_{next(_ids):04d}", name=name, input=arguments)


def stmt(section: str, target: str, statement: str, tier: str = "database") -> dict[str, Any]:
    return {"section": section, "target": target, "statement": statement, "evidence_tier": tier}


def quote_claim(statement: str = "A paper reports APOE expression in astrocytes and microglia.",
                chunk_id: int = 1, quote: str = QUOTE) -> dict[str, Any]:
    return {"statement": statement, "citations": [{"kind": "quote", "chunk_id": chunk_id, "quote": quote}]}


def submit_args(statements: list[dict[str, Any]] | None = None, claims: list[dict[str, Any]] | None = None,
                status: str = "ok", message: str = "") -> dict[str, Any]:
    return {"status": status, "message": message, "statements": statements or [], "claims": claims or []}


def submit(run: Run, statements: list[dict[str, Any]] | None = None, claims: list[dict[str, Any]] | None = None,
           *, status: str = "ok", message: str = "", conn_factory: Any = None,
           sink: list[Any] | None = None) -> Any:
    """Call the real submit_report tool through a real registry; returns the ToolResult."""
    registry = ToolRegistry()
    registry.register(gp.make_submit_report_tool(
        run.profile, run.session, conn_factory if conn_factory is not None else run.conn_factory,
        sink if sink is not None else []))
    return registry.execute("submit_report", submit_args(statements, claims, status, message),
                            ToolContext(run_id="r"))


def failures_of(run: Run, *statements: dict[str, Any], **kw: Any) -> list[str]:
    """The submit_report failures for these statements ([] means accepted)."""
    result = submit(run, list(statements), **kw)
    assert result.ok, result.content
    data = result.data
    assert data["accepted"] is (not data["failures"])
    return data["failures"]


def sleep_then(value: Any, seconds: float) -> Callable[[BaseModel], Any]:
    def run(args: BaseModel) -> Any:
        time.sleep(seconds)
        return value
    return run
