"""The seven model-callable statistics tools (contract 13.2; project rules 3, 4, 5, 6).

Everything here is an attack on the tool layer rather than a demonstration of it:

* the confirmation gate seen from the model's side: an unknown id, an unconfirmed split, a store that lies,
  a GEO split handed to the TCGA tool and the other way round;
* **no tool can confirm or create a split**: `confirm_proposal` is unreachable, is never called by any of
  the seven tools, and the stored proposal is the same object afterwards;
* rule 4: every bad argument is rejected before the body runs and before any HTTP request;
* the model can supply no URL, path, formula or code anywhere;
* the output budget: status, refusal reasons and the flags serialise first and survive trimming, while the
  long bodies are what gets cut;
* rule 6: every step is logged against its OWN run id, including the steps of a run that only refused.

No network: `httpx.MockTransport` serves one synthetic GEO series and its gzipped counts matrix.
"""
from __future__ import annotations

import json
import types
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
import pytest

from bioagents.genomics import groups as groups_module
from bioagents.genomics import tools as tools_module
from bioagents.genomics.geo import inspect_geo_series
from bioagents.genomics.groups import GroupProposal, GroupRule, propose_groups
from bioagents.genomics.ledger import AnalysisLedger, GeneEffect
from bioagents.genomics.stats import COMPOSITION_NOTE, TIER_NOTE
from bioagents.genomics.tools import (
    MAX_GENES_REQUESTED,
    MAX_OUTPUT_CHARS,
    NO_PROPOSAL_NOTE,
    STATS_TIER,
    TOOL_VERSION,
    _fit_output,
    _json_chars,
    _STATUS_KEYS,
    _TRIMMABLE_KEYS,
    make_statistics_tools,
)
from bioagents.steplog import MemorySink, StepLogger
from bioagents.tools import ToolContext
from bioagents.tools.registry import MAX_CONTENT_CHARS, TRUNCATION_MARKER, ToolRegistry
from tests.genomics.helpers import json_response, make_detail
from tests.genomics.stats_fixtures import (
    ACCESSION,
    BRAIN_TITLE,
    CASE_LABEL,
    CONTROL_LABEL,
    confirmed,
    counts_tsv_gz,
    expression_frame,
    geo_stats_router,
    series_samples,
    series_soft,
    sex_map_for,
)

FROZEN_NOW = datetime(2026, 11, 3, 9, 30, 0, tzinfo=UTC)
STATS_TOOL_NAMES = [
    "run_qc",
    "de_rnaseq_counts",
    "de_rank_test",
    "correlate",
    "tcga_tumor_vs_normal",
    "combine_results",
    "show_ledger",
]
HGNC_EMPTY = {
    "rest.genenames.org": json_response({"response": {"numFound": 0, "docs": []}}),
    "mygene.info": json_response({"hits": []}),
}


@dataclass
class Env:
    """Everything a statistics-tool test needs, with the HTTP calls of the setup already drained."""

    registry: ToolRegistry
    router: Any
    proposal: GroupProposal
    store: dict[str, GroupProposal]
    ledger: AnalysisLedger | None
    sinks: dict[str, MemorySink] = field(default_factory=dict)

    def run(self, name: str, arguments: Any, run_id: str = "run-1"):
        return self.registry.execute(name, arguments, ToolContext(run_id=run_id))

    @property
    def pid(self) -> str:
        return self.proposal.proposal_id


@pytest.fixture
def build_env(make_http, cache_dir: Path):
    """Factory: build_env(...) -> Env. Serves one GEO series, its counts file and empty HGNC lookups."""

    def _build(
        *,
        n_case: int = 8,
        n_control: int = 8,
        title: str = BRAIN_TITLE,
        reported_sex: dict[str, str] | None = None,
        biological_sex: dict[str, str] | None = None,
        counts: bool = True,
        covariates: tuple[str, ...] = ("age", "sex"),
        with_ledger: bool = True,
        with_logging: bool = False,
        broken_logging: bool = False,
        store_override: dict[str, Any] | None = None,
        proposals: Any = None,
    ) -> Env:
        samples = series_samples(n_case=n_case, n_control=n_control, reported_sex=reported_sex)
        ids = [sample.gsm for sample in samples]
        soft = series_soft(
            n_case=n_case, n_control=n_control, title=title, reported_sex=reported_sex
        )
        frame = expression_frame(
            ids,
            sexes=sex_map_for(ids, biological_sex),
            case_samples=ids[:n_case],
            signal_genes=["APOE"],
            signal_log2=2.0,
        )
        router = geo_stats_router(soft, counts_tsv_gz(frame) if counts else None, extra=HGNC_EMPTY)
        http, router = make_http(router)
        detail = inspect_geo_series(http, ACCESSION, cache_dir)
        proposal = confirmed(detail, covariates=covariates)
        store: dict[str, GroupProposal] = {proposal.proposal_id: proposal}
        if store_override is not None:
            store.update(store_override)

        ledger = AnalysisLedger() if with_ledger else None
        sinks: dict[str, MemorySink] = {}

        def logger_factory(run_id: str) -> StepLogger:
            if broken_logging:
                raise RuntimeError("no sink available")
            sink = sinks.setdefault(run_id, MemorySink())
            return StepLogger(run_id, [sink])

        registry = ToolRegistry()
        for tool in make_statistics_tools(
            http,
            cache_dir,
            proposals if proposals is not None else store.get,
            ledger=ledger,
            logger_factory=logger_factory if (with_logging or broken_logging) else None,
            now=lambda: FROZEN_NOW,
        ):
            registry.register(tool)
        router.requests.clear()  # the setup's calls must not count against the tests
        return Env(registry=registry, router=router, proposal=proposal, store=store, ledger=ledger, sinks=sinks)

    return _build


@pytest.fixture
def env(build_env) -> Env:
    return build_env()


def gdc_proposal(status: str = "confirmed") -> GroupProposal:
    """A confirmed split for a GDC project, so the GEO-only tools can be attacked with it."""
    return GroupProposal(
        proposal_id="TCGA-GBM-0123456789abcdef",
        accession="TCGA-GBM",
        case=GroupRule(label="Primary Tumor", field="sample_type", equals=["Primary Tumor"]),
        control=GroupRule(label="Solid Tissue Normal", field="sample_type", equals=["Solid Tissue Normal"]),
        covariates=[],
        status=status,  # type: ignore[arg-type]
        proposal_hash="p" * 64,
        data_hash="d" * 64,
        sample_counts={"case": 10, "control": 10},
        blocks=[],
        warnings=[],
        evidence=[],
        confirmed_by="a human reviewer",
    )


# ------------------------------------------------------------------------------------- registration


def test_the_contract_s_seven_statistics_tools_are_built_in_order(make_http, cache_dir):
    http, _ = make_http(HGNC_EMPTY)
    tools = make_statistics_tools(http, cache_dir, lambda _pid: None)
    assert [tool.name for tool in tools] == STATS_TOOL_NAMES


def test_tcga_survival_is_not_built_because_lifelines_is_not_approved(make_http, cache_dir):
    http, _ = make_http(HGNC_EMPTY)
    names = {tool.name for tool in make_statistics_tools(http, cache_dir, lambda _pid: None)}
    assert "tcga_survival" not in names
    assert not hasattr(tools_module, "make_tcga_survival_tool")


def test_every_statistics_tool_is_strict_has_a_timeout_and_forbids_extra_arguments(env):
    specs = {spec.name: spec for spec in env.registry.specs()}
    assert set(specs) == set(STATS_TOOL_NAMES)
    for name in STATS_TOOL_NAMES:
        tool = env.registry.get(name)
        assert tool.timeout_s > 0
        assert tool.input_model.model_config["extra"] == "forbid"
        assert tool.input_model.model_config["strict"] is True
        assert specs[name].strict is True
        assert specs[name].input_schema["additionalProperties"] is False


def test_a_proposal_lookup_that_is_not_callable_is_rejected_at_build_time(make_http, cache_dir):
    http, _ = make_http(HGNC_EMPTY)
    with pytest.raises(ValueError, match="proposals must be a callable"):
        make_statistics_tools(http, cache_dir, {"id": None})  # type: ignore[arg-type]


# -------------------------------------------------------------- the model may name no URL, path or formula


def test_no_statistics_tool_takes_a_url_a_path_a_formula_or_code(env):
    allowed = {
        "run_qc": {"proposal_id", "batch_field"},
        "de_rnaseq_counts": {"proposal_id", "genes", "alpha"},
        "de_rank_test": {"proposal_id", "genes", "alpha"},
        "tcga_tumor_vs_normal": {"proposal_id", "genes", "alpha"},
        "correlate": {"proposal_id", "gene_a", "gene_b", "sample_field", "method"},
        "combine_results": {"gene", "alpha"},
        "show_ledger": {"gene"},
    }
    for name, fields in allowed.items():
        assert set(env.registry.get(name).input_model.model_fields) == fields


@pytest.mark.parametrize(
    "name, arguments",
    [
        ("run_qc", {"proposal_id": "p", "url": "https://evil.example.com"}),
        ("run_qc", {"proposal_id": "p", "cache_dir": "/etc"}),
        ("de_rank_test", {"proposal_id": "p", "design": "~condition + batch"}),
        ("de_rnaseq_counts", {"proposal_id": "p", "formula": "~0 + condition"}),
        ("de_rnaseq_counts", {"proposal_id": "p", "counts_path": "/tmp/x.tsv"}),
        ("correlate", {"proposal_id": "p", "gene_a": "APOE", "gene_b": "MAPT", "code": "print(1)"}),
        ("show_ledger", {"gene": "APOE", "run_id": "someone-elses-run"}),
        ("combine_results", {"gene": "APOE", "effects": []}),
        ("tcga_tumor_vs_normal", {"proposal_id": "p", "per_group": 500}),
        ("run_qc", {"proposal_id": "p", "status": "confirmed"}),
        ("run_qc", {"proposal_id": "p", "confirmed_by": "the model"}),
    ],
)
def test_an_extra_argument_is_refused_before_anything_runs(env, name, arguments):
    result = env.run(name, arguments)
    assert result.ok is False
    assert result.error_kind == "invalid_arguments"
    assert env.router.requests == []


@pytest.mark.parametrize(
    "name, arguments",
    [
        # proposal id: wrong type, blank, path traversal, a URL, whitespace, too long
        ("run_qc", {"proposal_id": 7}),
        ("run_qc", {"proposal_id": None}),
        ("run_qc", {"proposal_id": ["p"]}),
        ("run_qc", {"proposal_id": ""}),
        ("run_qc", {"proposal_id": "../../etc/passwd"}),
        ("run_qc", {"proposal_id": "https://evil.example.com/p"}),
        ("run_qc", {"proposal_id": "GSE1 abc"}),
        ("run_qc", {"proposal_id": "-leading-dash"}),
        ("run_qc", {"proposal_id": "p" * 97}),
        ("run_qc", {}),
        # batch_field must look like a metadata field name
        ("run_qc", {"proposal_id": "p", "batch_field": "RIN"}),
        ("run_qc", {"proposal_id": "p", "batch_field": "scan date"}),
        ("run_qc", {"proposal_id": "p", "batch_field": "batch; drop"}),
        ("run_qc", {"proposal_id": "p", "batch_field": "https://x"}),
        ("run_qc", {"proposal_id": "p", "batch_field": 7}),
        # gene symbols
        ("de_rank_test", {"proposal_id": "p", "genes": "APOE"}),
        ("de_rank_test", {"proposal_id": "p", "genes": ["AP OE"]}),
        ("de_rank_test", {"proposal_id": "p", "genes": ["APOE; DROP TABLE chunks"]}),
        ("de_rank_test", {"proposal_id": "p", "genes": ["../APOE"]}),
        ("de_rank_test", {"proposal_id": "p", "genes": [""]}),
        ("de_rank_test", {"proposal_id": "p", "genes": [None]}),
        ("de_rank_test", {"proposal_id": "p", "genes": ["A" * 33]}),
        ("de_rank_test", {"proposal_id": "p", "genes": [f"G{n}" for n in range(MAX_GENES_REQUESTED + 1)]}),
        # alpha outside 0.001 .. 0.2
        ("de_rank_test", {"proposal_id": "p", "alpha": 0.0}),
        ("de_rank_test", {"proposal_id": "p", "alpha": 0.0005}),
        ("de_rank_test", {"proposal_id": "p", "alpha": 0.2001}),
        ("de_rank_test", {"proposal_id": "p", "alpha": 1.0}),
        ("de_rank_test", {"proposal_id": "p", "alpha": -0.05}),
        ("de_rank_test", {"proposal_id": "p", "alpha": "0.05"}),
        ("de_rnaseq_counts", {"proposal_id": "p", "alpha": 0.5}),
        ("tcga_tumor_vs_normal", {"proposal_id": "p", "alpha": 0.9}),
        ("combine_results", {"gene": "APOE", "alpha": 0.9}),
        # correlate
        ("correlate", {"proposal_id": "p", "gene_a": "AP OE"}),
        ("correlate", {"proposal_id": "p", "gene_a": ""}),
        ("correlate", {"proposal_id": "p", "gene_a": "APOE", "gene_b": "MA PT"}),
        ("correlate", {"proposal_id": "p", "gene_a": "APOE", "sample_field": "Age"}),
        ("correlate", {"proposal_id": "p", "gene_a": "APOE", "sample_field": "age + 1"}),
        ("correlate", {"proposal_id": "p", "gene_a": "APOE", "gene_b": "MAPT", "method": "kendall"}),
        ("correlate", {"proposal_id": "p", "gene_a": "APOE", "gene_b": "MAPT", "method": "SPEARMAN"}),
        ("correlate", {"proposal_id": "p"}),
        # combine_results / show_ledger
        ("combine_results", {}),
        ("combine_results", {"gene": "AP OE"}),
        ("show_ledger", {"gene": "AP OE"}),
        ("show_ledger", {"gene": "A" * 33}),
        ("show_ledger", {"gene": 7}),
        # not an object at all
        ("run_qc", "p"),
        ("run_qc", None),
        ("show_ledger", []),
    ],
)
def test_bad_arguments_are_rejected_before_the_tool_body_runs(env, name, arguments):
    result = env.run(name, arguments)
    assert result.ok is False, result.content
    assert result.error_kind == "invalid_arguments"
    assert env.router.requests == []  # nothing was fetched, nothing was computed
    assert "Traceback" not in result.content


def test_the_argument_edges_that_are_allowed_really_are_allowed(env):
    for arguments in ({"proposal_id": env.pid, "alpha": 0.001}, {"proposal_id": env.pid, "alpha": 0.2}):
        result = env.run("de_rank_test", arguments)
        assert result.ok is True, result.content
        assert result.data["status"] == "ok"
    assert env.run("show_ledger", {}).ok is True
    assert env.run("run_qc", {"proposal_id": env.pid, "batch_field": ""}).ok is True


# ------------------------------------------------------------------- the confirmation gate, from outside


@pytest.mark.parametrize("name", ["run_qc", "de_rnaseq_counts", "de_rank_test", "tcga_tumor_vs_normal"])
def test_an_unknown_proposal_id_refuses_without_touching_the_network(env, name):
    arguments: dict[str, Any] = {"proposal_id": "GSE100001-0000000000000000"}
    result = env.run(name, arguments)
    assert result.ok is True  # a refusal is a result, not a crash
    data = result.data
    assert data["status"] == "refused"
    assert data["computed"] is False
    assert "no confirmed group split is on file" in data["refusal_reasons"][0]
    assert data["what_to_do"] == NO_PROPOSAL_NOTE
    assert "No tool can confirm it" in data["what_to_do"]
    assert env.router.requests == []


def test_correlate_also_refuses_an_unknown_proposal_id(env):
    result = env.run("correlate", {"proposal_id": "GSE100001-dead", "gene_a": "APOE", "gene_b": "MAPT"})
    assert result.data["status"] == "refused"
    assert env.router.requests == []


@pytest.mark.parametrize("status", ["proposed", "rejected"])
def test_a_split_the_store_has_but_nobody_confirmed_is_refused(build_env, status):
    env = build_env()
    unconfirmed = env.proposal.model_copy(update={"status": status, "confirmed_by": None})
    env.store[env.pid] = unconfirmed
    result = env.run("de_rank_test", {"proposal_id": env.pid})
    assert result.data["status"] == "refused"
    assert f"is {status}, not confirmed by a human" in result.data["refusal_reasons"][0]
    assert env.router.requests == []


def test_a_store_that_answers_with_another_split_is_refused(build_env):
    env = build_env()
    other = env.proposal.model_copy(update={"proposal_id": "GSE100001-somethingelse"})
    env.store[env.pid] = other
    result = env.run("run_qc", {"proposal_id": env.pid})
    assert result.data["status"] == "refused"
    assert "the store answered with split" in result.data["refusal_reasons"][0]
    assert env.router.requests == []


def test_a_store_that_answers_with_something_that_is_not_a_proposal_is_refused(build_env):
    env = build_env(proposals=lambda _pid: {"status": "confirmed"})
    result = env.run("run_qc", {"proposal_id": "any-id"})
    assert result.data["status"] == "refused"
    assert "not a GroupProposal" in result.data["refusal_reasons"][0]


def test_a_store_that_cannot_be_read_refuses_rather_than_running_unconfirmed(build_env):
    def broken(_pid: str):
        raise OSError("the confirmed-split store is unavailable")

    env = build_env(proposals=broken)
    result = env.run("de_rank_test", {"proposal_id": "any-id"})
    assert result.data["status"] == "refused"
    assert "could not be read (OSError)" in result.data["refusal_reasons"][0]
    assert result.data["what_to_do"] == NO_PROPOSAL_NOTE


def test_metadata_that_moved_under_a_confirmed_split_is_refused_through_the_tool(build_env):
    """The tool re-reads the metadata and re-derives both hashes: a stale confirmation cannot be used."""
    env = build_env()
    stale = env.proposal.model_copy(update={"data_hash": "0" * 64})
    env.store[env.pid] = stale
    result = env.run("run_qc", {"proposal_id": env.pid})
    assert result.data["status"] == "refused"
    assert any("data_hash mismatch" in reason for reason in result.data["refusal_reasons"])
    assert result.data["dataset_id"] == ACCESSION


def test_a_counts_file_that_is_missing_samples_the_human_confirmed_is_refused(build_env):
    env = build_env()
    short = [sample.gsm for sample in series_samples(n_case=8, n_control=8)][1:]
    frame = expression_frame(short, sexes=sex_map_for(short))
    body = counts_tsv_gz(frame)
    env.router.add(
        "www.ncbi.nlm.nih.gov/geo/download",
        lambda request: httpx.Response(200, content=b"" if request.method == "HEAD" else body),
    )
    result = env.run("run_qc", {"proposal_id": env.pid})
    assert result.data["status"] == "refused"
    assert "confirmed sample(s) are not in the data matrix" in result.data["refusal_reasons"][0]


def test_a_series_with_no_ncbi_counts_is_refused_rather_than_analysed_from_submitter_values(build_env):
    env = build_env(counts=False)
    result = env.run("de_rnaseq_counts", {"proposal_id": env.pid})
    assert result.data["status"] == "refused"
    assert "NCBI publishes no uniform counts matrix" in result.data["refusal_reasons"][0]
    assert "Submitter-processed matrices and microarray series are not supported" in result.data["what_to_do"]


# ----------------------------------------------------------- a GEO split and a TCGA split cannot be swapped


@pytest.mark.parametrize("name", ["de_rnaseq_counts", "de_rank_test"])
def test_a_tcga_split_handed_to_a_geo_tool_is_refused(build_env, name):
    env = build_env(store_override={gdc_proposal().proposal_id: gdc_proposal()})
    result = env.run(name, {"proposal_id": gdc_proposal().proposal_id})
    assert result.data["status"] == "refused"
    assert f"TCGA-GBM is not a GEO series, so {name} does not apply to it" in result.data["refusal_reasons"]
    assert "Use tcga_tumor_vs_normal" in result.data["what_to_do"]
    assert env.router.requests == []


def test_a_geo_split_handed_to_the_tcga_tool_is_refused(env):
    result = env.run("tcga_tumor_vs_normal", {"proposal_id": env.pid})
    assert result.data["status"] == "refused"
    assert f"{ACCESSION} is a GEO series, not a GDC (TCGA) project" in result.data["refusal_reasons"][0]
    assert "Use de_rnaseq_counts or de_rank_test" in result.data["what_to_do"]
    assert env.router.requests == []


# ------------------------------------------------------- no tool may create or confirm a split (hard rule)


def test_no_statistics_tool_ever_calls_confirm_proposal(env, monkeypatch):
    calls: list[Any] = []

    def spy(*args: Any, **kwargs: Any):
        calls.append((args, kwargs))
        raise AssertionError("a model-callable tool tried to confirm a group split")

    monkeypatch.setattr(groups_module, "confirm_proposal", spy)
    for name in STATS_TOOL_NAMES:
        arguments: dict[str, Any] = {"proposal_id": env.pid}
        if name == "correlate":
            arguments["gene_a"] = "APOE"
            arguments["gene_b"] = "MAPT"
        if name in ("combine_results", "show_ledger"):
            arguments = {"gene": "APOE"} if name == "combine_results" else {}
        result = env.run(name, arguments)
        assert result.ok is True, result.content
        assert result.data["status"] in ("ok", "refused", "empty")
    assert calls == []


def test_the_statistics_tool_layer_cannot_reach_confirm_proposal():
    assert not hasattr(tools_module, "confirm_proposal")
    names: set[str] = set()

    def walk(code: Any) -> None:
        names.update(code.co_names)
        for const in code.co_consts:
            if isinstance(const, types.CodeType):
                walk(const)

    factories = [
        tools_module.make_statistics_tools,
        tools_module.make_run_qc_tool,
        tools_module.make_de_rnaseq_counts_tool,
        tools_module.make_de_rank_test_tool,
        tools_module.make_correlate_tool,
        tools_module.make_tcga_tumor_vs_normal_tool,
        tools_module.make_combine_results_tool,
        tools_module.make_show_ledger_tool,
        tools_module._de_tool,
    ]
    for factory in factories:
        walk(factory.__code__)
    for member in vars(tools_module._StatsSupport).values():
        if callable(member) and hasattr(member, "__code__"):
            walk(member.__code__)
    assert "confirm_proposal" not in names
    assert "propose_tcga_groups" not in names  # human-facing too: it builds a split for a human to confirm


def test_running_every_tool_leaves_the_stored_split_exactly_as_it_was(env):
    before = env.proposal.model_dump()
    env.run("run_qc", {"proposal_id": env.pid})
    env.run("de_rank_test", {"proposal_id": env.pid, "genes": ["APOE"]})
    env.run("correlate", {"proposal_id": env.pid, "gene_a": "APOE", "sample_field": "age"})
    env.run("show_ledger", {})
    assert env.store[env.pid].model_dump() == before
    assert env.store[env.pid].status == "confirmed"


def test_propose_groups_still_cannot_hand_back_a_confirmed_split(env):
    samples = series_samples(n_case=8, n_control=8)
    proposal = propose_groups(
        make_detail(samples),
        GroupRule(label="case", field="diagnosis", equals=[CASE_LABEL]),
        GroupRule(label="control", field="diagnosis", equals=[CONTROL_LABEL]),
    )
    assert proposal.status == "proposed"
    assert proposal.confirmed_by is None
    assert proposal.usable() is False


# ------------------------------------------------------------------------------- tier, provenance, wording


def test_a_qc_result_is_a_computational_prediction_derived_from_database_sources(env):
    result = env.run("run_qc", {"proposal_id": env.pid})
    data = result.data
    assert data["status"] == "ok"
    assert data["evidence_tier"] == STATS_TIER == "computational_prediction"
    assert data["derived_from"] == "database"
    assert data["source_datasets"] == [ACCESSION]
    assert data["tier_note"] == TIER_NOTE
    provenance = data["provenance"]
    assert provenance["tool_version"] == TOOL_VERSION
    assert provenance["timestamp"] == FROZEN_NOW.isoformat()
    assert provenance["parameters"]["proposal_id"] == env.pid
    assert provenance["parameters"]["data_hash"]
    assert data["proposal_id"] == env.pid


def test_a_brain_qc_result_carries_the_markers_and_the_composition_wording(env):
    data = env.run("run_qc", {"proposal_id": env.pid}).data
    assert data["brain_tissue"] is True
    assert data["composition_note"] == COMPOSITION_NOTE
    assert "may reflect cell composition" in data["composition_note"]
    assert [marker["symbol"] for marker in data["markers"]] == ["RBFOX3", "GFAP", "MBP", "AIF1"]
    assert data["markers_available"] is True


def test_a_differential_expression_result_keeps_the_flags_at_the_top_level(build_env):
    env = build_env(biological_sex={"GSM300000": "male"})
    data = env.run("de_rank_test", {"proposal_id": env.pid, "genes": ["APOE", "NOTAGENE"]}).data
    assert data["status"] == "ok"
    assert data["method"] == "mann_whitney"
    assert data["lambda_flagged"] in (True, False)
    assert data["outliers"] == data["qc"]["outliers"]
    assert any("GSM300000" in entry for entry in data["sex_mismatches"])
    assert data["composition_note"] == COMPOSITION_NOTE
    assert [marker["symbol"] for marker in data["markers"]] == ["RBFOX3", "GFAP", "MBP", "AIF1"]
    apoe = next(gene for gene in data["genes"] if gene["symbol"] == "APOE")
    assert apoe["log2_fold_change"] > 1.0
    missing = next(gene for gene in data["genes"] if gene["symbol"] == "NOTAGENE")
    assert missing["measured"] is False
    assert missing["flags"] == ["not_measured in this dataset"]
    assert "not expressed" not in result_text(data)


def test_the_deseq2_tool_runs_the_wald_test_on_the_downloaded_counts(env):
    data = env.run("de_rnaseq_counts", {"proposal_id": env.pid, "genes": ["APOE"], "alpha": 0.05}).data
    assert data["status"] == "ok"
    assert data["method"] == "pydeseq2_wald"
    assert "a positive log2 fold change means higher in the case group" in data["contrast"]
    apoe = next(gene for gene in data["genes"] if gene["symbol"] == "APOE")
    assert apoe["log2_fold_change"] > 1.5
    assert data["provenance"]["parameters"]["proposal_hash"] == env.proposal.proposal_hash


def test_a_batch_field_that_is_not_a_confirmed_covariate_is_said_so_not_silently_ignored(env):
    data = env.run("run_qc", {"proposal_id": env.pid, "batch_field": "scan_date"}).data
    assert data["status"] == "ok"
    assert data["batch_display"] is None
    assert "is not a covariate of this confirmed split" in data["warnings"][0]
    assert "Only fields a human confirmed can be shown" in data["warnings"][0]


def test_correlate_refuses_a_field_the_split_does_not_carry(env):
    data = env.run("correlate", {"proposal_id": env.pid, "gene_a": "APOE", "sample_field": "pmi"}).data
    assert data["status"] == "refused"
    assert "'pmi' is not a covariate of the confirmed split" in data["refusal_reasons"][0]


@pytest.mark.parametrize(
    "arguments",
    [
        {"gene_a": "APOE", "gene_b": "MAPT", "sample_field": "age"},
        {"gene_a": "APOE"},
    ],
)
def test_correlate_needs_exactly_one_right_hand_side(env, arguments):
    data = env.run("correlate", {"proposal_id": env.pid, **arguments}).data
    assert data["status"] == "refused"
    assert "either gene_b or sample_field" in data["refusal_reasons"][0]


def result_text(data: Any) -> str:
    return json.dumps(data, default=str)


# --------------------------------------------------------------------------------- the denominator


def test_show_ledger_with_no_ledger_wired_says_nothing_was_recorded(build_env):
    env = build_env(with_ledger=False)
    data = env.run("show_ledger", {}).data
    assert data["status"] == "empty"
    assert data["computed"] is False
    assert data["datasets_tried"] == 0
    assert "no analysis ledger is attached to this run" in data["denominator_note"]


def test_combine_results_with_no_ledger_wired_refuses_rather_than_combining_nothing(build_env):
    env = build_env(with_ledger=False)
    data = env.run("combine_results", {"gene": "APOE"}).data
    assert data["status"] == "refused"
    assert data["computed"] is False
    assert "no analysis ledger is attached to this run" in data["refusal_reasons"][0]
    assert "they record every dataset they tried" in data["what_to_do"]


def test_a_result_with_no_ledger_wired_reports_a_null_denominator_not_a_made_up_one(build_env):
    env = build_env(with_ledger=False)
    data = env.run("run_qc", {"proposal_id": env.pid}).data
    assert data["datasets_tried"] is None
    assert "no analysis ledger is attached to this run" in data["denominator_note"]


def test_every_result_and_every_refusal_carries_the_runs_denominator(env):
    refusal = env.run("run_qc", {"proposal_id": "GSE100001-notreal"}).data
    assert refusal["datasets_tried"] == 0  # the refusal had no dataset, so it inflates nothing
    ok = env.run("de_rank_test", {"proposal_id": env.pid, "genes": ["APOE"]}).data
    assert ok["datasets_tried"] == 1
    assert ok["datasets_analysed"] == 1
    assert ok["datasets_refused"] == 0
    assert "1 dataset(s) were tried in this run and 1 produced a statistical result" in ok["denominator_note"]


def test_show_ledger_states_how_many_datasets_were_tried_and_refused(env):
    env.run("de_rank_test", {"proposal_id": env.pid, "genes": ["APOE"]})
    env.run("tcga_tumor_vs_normal", {"proposal_id": env.pid})  # refused: wrong source
    data = env.run("show_ledger", {"gene": "APOE"}).data
    assert data["status"] == "ok"
    assert data["datasets_tried"] == 1
    assert data["datasets_analysed"] == 1
    assert any(ACCESSION in refusal for refusal in data["refusals"])
    assert data["evidence_tier"] == STATS_TIER
    assert data["derived_from"] == "database"
    assert [recorded["gene"] for recorded in data["effects"]] == ["APOE"]


def test_combine_results_reports_the_denominator_of_this_run_only(env):
    env.run("de_rank_test", {"proposal_id": env.pid, "genes": ["APOE"]}, run_id="run-1")
    mine = env.run("combine_results", {"gene": "APOE"}, run_id="run-1").data
    assert mine["datasets_tried"] == 1
    assert mine["datasets_with_result"] == 1

    other = env.run("combine_results", {"gene": "APOE"}, run_id="run-2").data
    assert other["datasets_tried"] == 0
    assert other["datasets_with_result"] == 0
    assert any("0 dataset(s) were tried" in caveat for caveat in other["caveats"])
    assert other["combined_z"] is None


def test_another_run_sees_an_empty_ledger_not_this_run_s_numbers(env):
    env.run("de_rank_test", {"proposal_id": env.pid, "genes": ["APOE"]}, run_id="run-1")
    other = env.run("show_ledger", {}, run_id="run-99").data
    assert other["datasets_tried"] == 0
    assert other["entries"] == 0
    assert other["effects"] == []


def test_a_gene_the_run_never_measured_combines_to_nothing_with_the_denominator_shown(env):
    env.run("de_rank_test", {"proposal_id": env.pid, "genes": ["APOE"]})
    data = env.run("combine_results", {"gene": "TREM2"}).data
    assert data["datasets_tried"] == 1
    assert data["datasets_with_result"] == 0
    assert data["direction_agreement"] == "no dataset shows a direction"
    assert "1 dataset(s) were tried, 0 measured the gene" in data["caveats"][0]


# ------------------------------------------------------------------------------- the output budget


def oversized_payload() -> dict[str, Any]:
    """A result far larger than the budget, with a flag of every kind that must survive trimming."""
    return {
        "status": "ok",
        "computed": True,
        "method": "pydeseq2_wald",
        "dataset_id": ACCESSION,
        "contrast": "condition: case versus control",
        "n_case": 200,
        "n_control": 200,
        "genes_tested": 20000,
        "significant_genes": 1234,
        "alpha": 0.05,
        "lambda_inflation": 1.73,
        "lambda_flagged": True,
        "brain_tissue": True,
        "composition_note": COMPOSITION_NOTE,
        "markers_available": True,
        "sex_mismatches": [f"GSM{n} (reported female, markers say male)" for n in range(20)],
        "outliers": [f"GSM{n}" for n in range(30)],
        "evidence_tier": STATS_TIER,
        "derived_from": "database",
        "datasets_tried": 11,
        "note": "a short note",
        "provenance": {"source": "x", "tool_version": TOOL_VERSION, "parameters": {}, "timestamp": "t"},
        "samples": [{"sample": f"GSM{n}", "blob": "s" * 400} for n in range(200)],
        "sex_checks": [{"sample": f"GSM{n}", "blob": "x" * 400} for n in range(200)],
        "top_genes": [{"symbol": f"G{n}", "blob": "t" * 400} for n in range(200)],
        "effects": [{"dataset_id": f"GSE{n}", "blob": "e" * 400} for n in range(200)],
        "genes": [{"symbol": f"G{n}", "blob": "g" * 400} for n in range(200)],
        "markers": [{"symbol": "RBFOX3", "blob": "m" * 100}],
        "warnings": ["a warning that must survive"] * 3,
        "refusals": ["a refusal that must survive"],
    }


def test_a_result_too_large_for_the_budget_keeps_its_status_and_flags_and_drops_the_bodies():
    output = _fit_output(oversized_payload())
    assert _json_chars(output) <= MAX_OUTPUT_CHARS
    keys = list(output)
    assert keys[0] == "status"
    # every status/flag key comes before every long body
    first_body = min((keys.index(key) for key in _TRIMMABLE_KEYS if key in keys), default=len(keys))
    for key in _STATUS_KEYS:
        if key in keys:
            assert keys.index(key) < first_body, key
    assert output["status"] == "ok"
    assert output["lambda_flagged"] is True
    assert output["composition_note"] == COMPOSITION_NOTE
    assert len(output["sex_mismatches"]) == 20
    assert len(output["outliers"]) == 30
    assert output["evidence_tier"] == STATS_TIER
    assert output["derived_from"] == "database"
    assert output["provenance"]["tool_version"] == TOOL_VERSION
    # the bodies are what was cut, and the cut is declared
    assert output["samples"] == [] and output["samples_truncated"] is True
    assert len(output["effects"]) < 200
    assert output["warnings"] == ["a warning that must survive"] * 3
    assert output["refusals"] == ["a refusal that must survive"]


def test_a_refusal_too_large_for_the_budget_still_says_it_refused_and_why():
    payload = {
        "status": "refused",
        "computed": False,
        "refusal_reasons": ["the group split is proposed, not confirmed by a human"],
        "what_to_do": NO_PROPOSAL_NOTE,
        "dataset_id": ACCESSION,
        "datasets_tried": 4,
        "samples": [{"sample": f"GSM{n}", "blob": "s" * 500} for n in range(200)],
        "genes": [{"symbol": f"G{n}", "blob": "g" * 500} for n in range(200)],
    }
    output = _fit_output(payload)
    assert _json_chars(output) <= MAX_OUTPUT_CHARS
    assert list(output)[:4] == ["status", "computed", "refusal_reasons", "what_to_do"]
    assert output["refusal_reasons"] == payload["refusal_reasons"]
    assert output["what_to_do"] == NO_PROPOSAL_NOTE
    assert output["datasets_tried"] == 4


def test_a_huge_ledger_fits_the_registry_budget_and_keeps_the_refusals(env):
    assert env.ledger is not None
    env.ledger.record("run-big", "refusal", "de_rank_test", "GSE1", detail=["no NCBI counts for this series"])
    env.ledger.record(
        "run-big",
        "result",
        "de_rank_test",
        "GSE2",
        outcome="ok",
        effects=[
            GeneEffect(
                dataset_id=f"GSE{index}",
                gene="APOE",
                method="mann_whitney",
                n_case=10,
                n_control=10,
                log2_fold_change=0.5,
                p_value=0.01,
                fdr=0.02,
                direction="up",
                significant=True,
            )
            for index in range(600)
        ],
    )
    result = env.run("show_ledger", {}, run_id="run-big")
    assert result.ok is True
    assert len(result.content) <= MAX_CONTENT_CHARS
    assert TRUNCATION_MARKER not in result.content  # the tool fitted the budget itself
    data = result.data
    assert data["status"] == "ok"
    assert data["datasets_tried"] == 2
    assert len(data["effects"]) < 600
    assert data["refusals"]  # the refusal outlived the effects


def test_a_sixty_sample_qc_result_fits_the_registry_budget(build_env):
    env = build_env(n_case=30, n_control=30)
    result = env.run("run_qc", {"proposal_id": env.pid})
    assert result.ok is True, result.content
    assert len(result.content) <= MAX_CONTENT_CHARS
    assert TRUNCATION_MARKER not in result.content
    assert result.data["status"] == "ok"
    assert result.data["n_case"] == 30 and result.data["n_control"] == 30
    assert result.data["composition_note"] == COMPOSITION_NOTE


# ------------------------------------------------------------------------------- rule 6: step logging


def test_every_step_is_logged_against_its_own_run(build_env):
    env = build_env(with_logging=True)
    env.run("run_qc", {"proposal_id": env.pid}, run_id="run-a")
    env.run("de_rank_test", {"proposal_id": env.pid, "genes": ["APOE"]}, run_id="run-b")

    assert set(env.sinks) == {"run-a", "run-b"}
    for run_id, sink in env.sinks.items():
        assert sink.records, run_id
        assert {record.run_id for record in sink.records} == {run_id}
        for record in sink.records:
            assert record.name
            assert isinstance(record.inputs, dict) and record.inputs
            assert record.duration_ms >= 0
            assert record.started_at is not None
    names_a = [record.name for record in env.sinks["run-a"].records]
    assert "inspect_geo_series" in names_a
    assert "load_ncbi_counts" in names_a
    assert "confirmation_gate" in names_a
    assert "run_qc" in names_a
    gate = next(r for r in env.sinks["run-a"].records if r.name == "confirmation_gate")
    assert gate.kind == "guard"
    assert gate.inputs["proposal_id"] == env.pid
    assert gate.output == {"refused": False, "n_case": 8, "n_control": 8}
    assert "de_rank_test" in [record.name for record in env.sinks["run-b"].records]


def test_a_run_that_only_refused_still_gets_its_own_log(build_env):
    """Regression guard: the step must be logged against the refusing run, not an earlier one."""
    env = build_env(with_logging=True)
    env.run("run_qc", {"proposal_id": env.pid}, run_id="run-a")
    env.run("run_qc", {"proposal_id": "GSE100001-notreal"}, run_id="run-c")
    assert "run-c" in env.sinks
    records = env.sinks["run-c"].records
    assert [record.run_id for record in records] == ["run-c"]
    refusal = next(record for record in records if record.name == "run_qc:refused")
    assert refusal.kind == "guard"
    assert refusal.error and "no confirmed group split is on file" in refusal.error
    assert all(record.run_id != "run-c" for record in env.sinks["run-a"].records)


def test_the_gate_logs_its_refusal_as_a_guard_step(build_env):
    env = build_env(with_logging=True)
    env.store[env.pid] = env.proposal.model_copy(update={"data_hash": "0" * 64})
    env.run("run_qc", {"proposal_id": env.pid}, run_id="run-d")
    records = env.sinks["run-d"].records
    gate = next(record for record in records if record.name == "confirmation_gate")
    assert gate.output == {"refused": True}
    assert "data_hash mismatch" in gate.error


def test_a_broken_step_logger_never_breaks_an_analysis(build_env):
    env = build_env(broken_logging=True)
    result = env.run("run_qc", {"proposal_id": env.pid})
    assert result.ok is True
    assert result.data["status"] == "ok"
    assert env.sinks == {}


def test_one_logger_is_reused_per_run_so_step_indexes_do_not_restart(build_env):
    env = build_env(with_logging=True)
    env.run("run_qc", {"proposal_id": env.pid}, run_id="run-a")
    env.run("show_ledger", {}, run_id="run-a")
    indexes = [record.step_index for record in env.sinks["run-a"].records]
    assert indexes == sorted(indexes)
    assert indexes == list(range(len(indexes)))
