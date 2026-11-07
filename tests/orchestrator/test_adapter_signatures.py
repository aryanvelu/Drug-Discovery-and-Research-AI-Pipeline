"""Agent 19's adapters call each specialist with arguments its real entry point can bind (contract 19.3).

The other adapter tests replace each entry point with a stub that accepts any arguments, so a call the real
function would reject (agent 8's `gene` passed positionally where it is keyword-only) passed them and failed
only live. Here every entry point is replaced by a stub that first binds the call against the REAL function's
signature (`inspect.signature(real).bind`, a TypeError if it would not bind) and then raises a sentinel, so the
specialist never runs. Every client constructor the adapters call is stubbed: no network, no database, no model.
"""
from __future__ import annotations

import importlib
import inspect
from pathlib import Path
from typing import Any

import pytest

from bioagents.orchestrator import adapters
from bioagents.orchestrator.models import SpecialistTask
from bioagents.steplog import MemorySink, StepLogger
from tests.orchestrator.reports import RUN
from tests.orchestrator.test_adapters import build_env

# The exact module and name each `_call_*` in adapters.py imports its specialist's entry point from.
ENTRY_POINTS: dict[str, tuple[str, str]] = {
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
    "design": ("bioagents.agents.experiment_designer", "design_experiment"),
    "critique": ("bioagents.agents.hypothesis_critic", "critique"),
}

# Client constructors the adapters import at call time; each is replaced so nothing can reach a host.
CLIENT_CONSTRUCTORS: list[tuple[str, str]] = [
    ("bioagents.variants.normalise", "variant_http_client"),
    ("bioagents.variants.gnomad", "gnomad_http_client"),
    ("bioagents.transcripts.ensembl", "make_transcripts_client"),
    ("bioagents.singlecell.catalogue", "make_cellxgene_client"),
    ("bioagents.compounds.chembl", "compounds_http_client"),
    ("bioagents.targets.opentargets", "opentargets_http_client"),
    ("bioagents.pathways.enrich", "reactome_analysis_client"),
    ("bioagents.pathways.string_db", "string_http_client"),
    ("bioagents.trials.ctgov", "ctgov_http_client"),
]

_QUESTION = "What is known?"

# A minimal valid task per agent (only what the task model requires).
MINIMAL: dict[str, dict[str, Any]] = {agent: {"agent": agent, "question": _QUESTION} for agent in ENTRY_POINTS}
MINIMAL["genomics"]["gene"] = "TREM2"
MINIMAL["transcripts"]["gene"] = "TREM2"

# A task per agent setting every optional field it takes, so every keyword path the adapter has is bound.
FULL: dict[str, dict[str, Any]] = {
    "literature_qa": {"hgnc_id": "HGNC:17761"},
    "genomics": {"gene": "TREM2", "confirm_as": "AD vs control"},
    "structure": {"hgnc_id": "HGNC:4177", "sites": ["P04062:N409"]},
    "variant": {},
    "transcripts": {"gene": "TREM2"},
    "singlecell": {},
    "dock": {"hgnc_id": "HGNC:4177", "uniprot_id": "P04062", "smiles": ["CCO"]},
    "compound": {"hgnc_id": "HGNC:4177", "uniprot_id": "P04062"},
    "targets": {},
    "pathways": {},
    "trials": {},
    "design": {"gene": "TREM2"},
    "critique": {"statements": [{"text": "TREM2 variants raise Alzheimer risk."}]},
}
FULL = {agent: {"agent": agent, "question": _QUESTION, **extra} for agent, extra in FULL.items()}


class EntryPointReached(Exception):
    """Raised by the binding stub after the call bound, so the real specialist never runs."""


# ============================================================================== fixtures


@pytest.fixture(autouse=True)
def offline(monkeypatch: pytest.MonkeyPatch) -> None:
    """Every client helper and constructor the adapters call returns a sentinel object (raising=True by default,
    so a renamed constructor fails here instead of silently reaching the network)."""
    for name in ("_genomics_http", "_identity_http", "_structure_http", "_http_cache", "_session"):
        monkeypatch.setattr(adapters, name, lambda *a, **k: object())
    for module, attr in CLIENT_CONSTRUCTORS:
        monkeypatch.setattr(importlib.import_module(module), attr, lambda *a, **k: object())


@pytest.fixture
def env(tmp_path: Path) -> Any:
    # vina=True: agent 10's adapter stops before calling the specialist when VINA_BINARY is unset.
    return build_env(tmp_path, StepLogger(run_id=RUN, sinks=[MemorySink()]))


def install_binding_stub(monkeypatch: pytest.MonkeyPatch, agent: str) -> tuple[inspect.Signature, list[Any]]:
    """Replace the agent's real entry point with a stub that binds against the real signature, then raises."""
    module_name, name = ENTRY_POINTS[agent]
    module = importlib.import_module(module_name)
    real = getattr(module, name)
    signature = inspect.signature(real)
    bound: list[Any] = []

    def stub(*args: Any, **kwargs: Any) -> Any:
        bound.append(signature.bind(*args, **kwargs))  # TypeError if the real function could not take this call
        raise EntryPointReached(agent)

    monkeypatch.setattr(module, name, stub)
    return signature, bound


def call_adapter(env: Any, agent: str, task_fields: dict[str, Any]) -> None:
    """Run the adapter's call function directly (run_specialist would turn a TypeError into an error result)."""
    call, _extract = adapters.ADAPTERS[agent]
    task = SpecialistTask(**task_fields)
    log = StepLogger(run_id=RUN, sinks=[MemorySink()])
    call(env, task, log)


# ============================================================================== coverage of the map


def test_every_adapter_has_an_entry_point_listed_here() -> None:
    # A new adapter must be added to ENTRY_POINTS, or its signature goes unchecked.
    assert set(ENTRY_POINTS) == set(adapters.ADAPTERS)


@pytest.mark.parametrize("agent", sorted(ENTRY_POINTS))
def test_each_entry_point_is_importable_and_callable(agent: str) -> None:
    module_name, name = ENTRY_POINTS[agent]
    assert callable(getattr(importlib.import_module(module_name), name))


# ============================================================================== the adapters bind


@pytest.mark.parametrize("agent", sorted(ENTRY_POINTS))
def test_adapter_call_binds_to_the_real_signature_minimal_task(monkeypatch, env, agent: str) -> None:
    _signature, bound = install_binding_stub(monkeypatch, agent)
    with pytest.raises(EntryPointReached):
        call_adapter(env, agent, MINIMAL[agent])
    assert len(bound) == 1


@pytest.mark.parametrize("agent", sorted(ENTRY_POINTS))
def test_adapter_call_binds_to_the_real_signature_full_task(monkeypatch, env, agent: str) -> None:
    _signature, bound = install_binding_stub(monkeypatch, agent)
    with pytest.raises(EntryPointReached):
        call_adapter(env, agent, FULL[agent])
    assert len(bound) == 1


@pytest.mark.parametrize("agent", sorted(ENTRY_POINTS))
def test_adapter_passes_the_question_and_its_logger(monkeypatch, env, agent: str) -> None:
    # Every specialist gets the task's question (agent 18 as its claim) and a step logger by keyword.
    _signature, bound = install_binding_stub(monkeypatch, agent)
    with pytest.raises(EntryPointReached):
        call_adapter(env, agent, MINIMAL[agent])
    arguments = bound[0].arguments
    assert _QUESTION in arguments.values()
    assert isinstance(arguments.get("logger"), StepLogger)


def test_transcripts_gets_gene_as_its_gene_argument(monkeypatch, env) -> None:
    _signature, bound = install_binding_stub(monkeypatch, "transcripts")
    with pytest.raises(EntryPointReached):
        call_adapter(env, "transcripts", MINIMAL["transcripts"])
    assert bound[0].arguments["gene"] == "TREM2"


def test_genomics_gets_gene_as_its_gene_argument(monkeypatch, env) -> None:
    _signature, bound = install_binding_stub(monkeypatch, "genomics")
    with pytest.raises(EntryPointReached):
        call_adapter(env, "genomics", MINIMAL["genomics"])
    assert bound[0].arguments["gene"] == "TREM2"


# ============================================================================== the check is not vacuous


def test_the_old_positional_gene_call_does_not_bind() -> None:
    # The pre-fix _call_transcripts passed gene positionally after the question; the real function refuses it.
    from bioagents.agents.transcript_analyst import analyse_transcripts

    signature = inspect.signature(analyse_transcripts)
    assert signature.parameters["gene"].kind is inspect.Parameter.KEYWORD_ONLY
    with pytest.raises(TypeError):
        signature.bind(object(), object(), object(), object(), object(), _QUESTION, "TREM2")


def test_a_broken_adapter_fails_through_the_same_stub(monkeypatch, env) -> None:
    # The pre-fix adapter body, run through the binding stub: it must raise TypeError, not reach the sentinel.
    install_binding_stub(monkeypatch, "transcripts")

    def old_call_transcripts(env: Any, task: SpecialistTask, log: StepLogger) -> Any:
        from bioagents.agents.transcript_analyst import analyse_transcripts

        deps = env.deps
        return analyse_transcripts(env.llm, env.conn_factory, env.embedder, object(), object(),
                                   task.question, task.gene or "", settings=deps.settings, logger=log)

    monkeypatch.setitem(adapters.ADAPTERS, "transcripts", (old_call_transcripts, adapters._extract_transcripts))
    with pytest.raises(TypeError, match="positional"):
        call_adapter(env, "transcripts", MINIMAL["transcripts"])


@pytest.mark.parametrize("agent", sorted(ENTRY_POINTS))
def test_an_unknown_keyword_does_not_bind(monkeypatch, env, agent: str) -> None:
    # The adapter's own call plus one keyword the real function does not take must be refused, unless the
    # function accepts **kwargs (then the check could not catch a misnamed keyword, so say so).
    signature, bound = install_binding_stub(monkeypatch, agent)
    with pytest.raises(EntryPointReached):
        call_adapter(env, agent, MINIMAL[agent])
    if any(p.kind is inspect.Parameter.VAR_KEYWORD for p in signature.parameters.values()):
        pytest.skip(f"{agent}'s entry point takes **kwargs; a misnamed keyword would bind")
    with pytest.raises(TypeError):
        signature.bind(*bound[0].args, **bound[0].kwargs, not_a_real_parameter=1)
