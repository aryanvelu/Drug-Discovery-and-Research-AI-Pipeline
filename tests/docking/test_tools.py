"""The three model-callable docking tools: rule 4, no model-supplied paths, rule 6 (contract 16.3).

Every argument goes through `ToolRegistry.execute`, which is what the agent loop uses, so the validation
asserted here is the validation the model actually meets. The attacks:

* a bad type, an out-of-range number, a disallowed value or an extra field is `invalid_arguments`, and the
  tool body never runs (the workspace blows up if it is touched);
* no path from the model reaches the filesystem: `../../etc/passwd`, an absolute path, a `file://` URL and
  a shell-injection string are all refused as identifiers, and a path-shaped SMILES writes nothing;
* every step is logged against the run's own logger with its tool name, inputs, duration and output.
"""
from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from bioagents.config import Settings
from bioagents.docking.tools import (
    DockCompoundInput,
    ListSitesInput,
    PrepareSetupInput,
    make_docking_tools,
)
from bioagents.docking.vina import DockingWorkspace
from bioagents.steplog.logger import StepLogger
from bioagents.steplog.sinks import MemorySink
from bioagents.tools import ToolContext
from bioagents.tools.registry import ToolRegistry

from tests.docking import helpers as h
from tests.docking.conftest import content_of, registry_of

ASPIRIN = "CC(=O)Oc1ccccc1C(=O)O"
UNIPROT = "P04062"

SETUP_ARGS = {
    "kind": "experimental",
    "identifier": "1OGS",
    "box_origin": "ligand",
    "ligand_resname": h.LIGAND_RESNAME,
}


@pytest.fixture
def live(
    make_workspace: Callable[..., DockingWorkspace], store: h.FakeStore
) -> tuple[ToolRegistry, h.FakeVina, DockingWorkspace]:
    """A registry over a real workspace whose engine is the fake, with a passing redocking control."""
    fake = h.FakeVina(rmsd_offset=0.6, scores=(-9.1, -8.2))
    workspace = make_workspace(store, runner=fake)
    return registry_of(make_docking_tools(workspace)), fake, workspace


@pytest.fixture
def guarded() -> tuple[ToolRegistry, h.ExplodingWorkspace]:
    """A registry over a workspace that fails the test if a tool body ever reaches it."""
    workspace = h.ExplodingWorkspace()
    return registry_of(make_docking_tools(workspace)), workspace


# ------------------------------------------------------------------ what is advertised


def test_the_three_tools_of_the_contract_are_registered(
    live: tuple[ToolRegistry, h.FakeVina, DockingWorkspace]
) -> None:
    """Contract 16.10 fixes these names so round 2 can depend on them."""
    registry, _fake, _workspace = live
    assert sorted(spec.name for spec in registry.specs()) == [
        "dock_compound", "list_docking_sites", "prepare_docking_setup"
    ]


def test_no_tool_accepts_a_path_a_url_or_a_file_name(
    live: tuple[ToolRegistry, h.FakeVina, DockingWorkspace]
) -> None:
    """The model names a structure and gives a SMILES; it never names a file (contract 16.3)."""
    registry, _fake, _workspace = live
    for spec in registry.specs():
        properties = set(spec.input_schema["properties"])
        for forbidden in ("path", "file", "url", "receptor_file", "ligand_file", "command", "cwd"):
            assert forbidden not in properties, f"{spec.name} exposes {forbidden}"
        assert spec.input_schema["additionalProperties"] is False


def test_the_box_origin_offers_exactly_two_choices() -> None:
    """There is no third option: a whole-protein box is not something the model can ask for."""
    schema = PrepareSetupInput.model_json_schema()
    assert schema["properties"]["box_origin"]["enum"] == ["ligand", "residues"]


# ------------------------------------------------------------------ rule 4


@pytest.mark.parametrize(
    "args",
    [
        {"kind": "whole_protein", "identifier": "1OGS"},
        {"kind": "experimental", "identifier": "1OG"},            # under min_length
        {"kind": "experimental", "identifier": "A" * 41},         # over max_length
        {"kind": "experimental", "identifier": 1234},             # wrong type
        {"kind": "experimental"},                                 # missing
        {"identifier": "1OGS"},                                   # missing
        {"kind": "experimental", "identifier": "1OGS", "path": "/etc/passwd"},   # extra field
        {"kind": "experimental", "identifier": "1OGS", "uniprot_id": "P1"},      # too short
        {"kind": "experimental", "identifier": "1OGS", "uniprot_id": "P04062/x"},
    ],
)
def test_list_docking_sites_rejects_bad_arguments_before_any_work(
    guarded: tuple[ToolRegistry, h.ExplodingWorkspace], args: dict
) -> None:
    registry, workspace = guarded
    result = registry.execute("list_docking_sites", args, ToolContext(run_id="r"))
    assert result.ok is False
    assert result.error_kind == "invalid_arguments"
    assert workspace.touched is False


@pytest.mark.parametrize(
    "args",
    [
        {**SETUP_ARGS, "box_origin": "whole_protein"},
        {**SETUP_ARGS, "box_origin": "protein"},
        {**SETUP_ARGS, "ligand_resname": None},                      # ligand box with no ligand
        {**SETUP_ARGS, "residues": ["N409"]},                        # ligand box with residues too
        {**SETUP_ARGS, "ligand_resname": "TOOLONG"},                 # over max_length
        {**SETUP_ARGS, "ligand_resname": "ST I"},                    # pattern
        {**SETUP_ARGS, "ligand_resname": "../x"},                    # pattern
        {**SETUP_ARGS, "padding_a": 20.0},                           # over the range
        {**SETUP_ARGS, "padding_a": -1.0},                           # under the range
        {**SETUP_ARGS, "padding_a": "4.0"},                          # wrong type under strict
        {"kind": "experimental", "identifier": "1OGS", "box_origin": "residues"},  # no residues
        {"kind": "experimental", "identifier": "1OGS", "box_origin": "residues",
         "residues": ["N409"]},                                      # no uniprot_id for the guard
        {"kind": "experimental", "identifier": "1OGS", "box_origin": "residues",
         "residues": ["409"], "uniprot_id": UNIPROT},                # a bare number has no guard
        {"kind": "experimental", "identifier": "1OGS", "box_origin": "residues",
         "residues": [f"A{n}" for n in range(100, 130)], "uniprot_id": UNIPROT},   # over max_length
        {**SETUP_ARGS, "exhaustiveness": 8},                         # not an argument of this tool
    ],
)
def test_prepare_docking_setup_rejects_bad_arguments_before_any_work(
    guarded: tuple[ToolRegistry, h.ExplodingWorkspace], args: dict
) -> None:
    registry, workspace = guarded
    result = registry.execute("prepare_docking_setup", args, ToolContext(run_id="r"))
    assert result.ok is False
    assert result.error_kind == "invalid_arguments"
    assert workspace.touched is False


@pytest.mark.parametrize(
    "args",
    [
        {"kind": "experimental", "identifier": "1OGS", "smiles": "C"},            # under min_length
        {"kind": "experimental", "identifier": "1OGS", "smiles": "C" * 401},      # over max_length
        {"kind": "experimental", "identifier": "1OGS", "smiles": "CC O"},         # whitespace
        {"kind": "experimental", "identifier": "1OGS", "smiles": 'CC"O'},         # a quote
        {"kind": "experimental", "identifier": "1OGS", "smiles": "CCO; rm -rf /"},
        {"kind": "experimental", "identifier": "1OGS", "smiles": "CCO\nCCO"},
        {"kind": "experimental", "identifier": "1OGS", "smiles": "CCO", "exhaustiveness": 0},
        {"kind": "experimental", "identifier": "1OGS", "smiles": "CCO", "exhaustiveness": 33},
        {"kind": "experimental", "identifier": "1OGS", "smiles": "CCO", "exhaustiveness": 8.5},
        {"kind": "experimental", "identifier": "1OGS", "smiles": "CCO", "seed": 7},  # not an argument
    ],
)
def test_dock_compound_rejects_bad_arguments_before_any_work(
    guarded: tuple[ToolRegistry, h.ExplodingWorkspace], args: dict
) -> None:
    registry, workspace = guarded
    result = registry.execute("dock_compound", args, ToolContext(run_id="r"))
    assert result.ok is False
    assert result.error_kind == "invalid_arguments"
    assert workspace.touched is False


def test_arguments_that_are_not_an_object_are_rejected(
    guarded: tuple[ToolRegistry, h.ExplodingWorkspace]
) -> None:
    registry, workspace = guarded
    for raw in ("1OGS", ["1OGS"], 7, None):
        result = registry.execute("dock_compound", raw, ToolContext(run_id="r"))
        assert result.error_kind == "invalid_arguments"
    assert workspace.touched is False


# ------------------------------------------------------------------ no model-supplied paths


@pytest.mark.parametrize(
    "identifier",
    [
        "../../etc/passwd",
        "/etc/passwd",
        "../../../../../../etc/shadow",
        "file:///etc/passwd",
        "https://evil.example/x.pdb",
        "1TUP; rm -rf /",
        "1TUP && cat /etc/passwd",
        "1TUP`id`",
        "1TUP$(id)",
        "1TUP\x00.pdb",
        "~/secret.pdb",
        "C:\\Windows\\win.ini",
    ],
)
def test_a_path_or_injection_string_is_never_accepted_as_an_identifier(
    guarded: tuple[ToolRegistry, h.ExplodingWorkspace], identifier: str
) -> None:
    """None of these reaches the filesystem, because none of them is a valid identifier."""
    registry, workspace = guarded
    for name, args in (
        ("list_docking_sites", {"kind": "experimental", "identifier": identifier}),
        ("prepare_docking_setup", {**SETUP_ARGS, "identifier": identifier}),
        ("dock_compound", {"kind": "experimental", "identifier": identifier, "smiles": ASPIRIN}),
    ):
        result = registry.execute(name, args, ToolContext(run_id="r"))
        assert result.error_kind == "invalid_arguments", f"{name} accepted {identifier!r}"
    assert workspace.touched is False


def test_the_receptor_comes_only_from_the_file_the_store_resolved(
    live: tuple[ToolRegistry, h.FakeVina, DockingWorkspace], store: h.FakeStore, tmp_path: Path
) -> None:
    """Whatever the model names, the coordinates are the ones the structure layer handed over."""
    registry, fake, _workspace = live
    ctx = ToolContext(run_id="r")
    registry.execute("prepare_docking_setup", SETUP_ARGS, ctx)
    assert [call["identifier"] for call in store.calls] == ["1OGS"]
    receptor_arg = Path(fake.argument_value("--receptor"))
    assert receptor_arg.suffix == ".pdbqt"
    assert receptor_arg.read_text().startswith("REMARK  Receptor prepared by bioagents.docking")
    assert "1ogs.pdb" in receptor_arg.read_text()


def test_a_path_shaped_smiles_is_refused_and_writes_nothing(
    live: tuple[ToolRegistry, h.FakeVina, DockingWorkspace], tmp_path: Path
) -> None:
    """"../../etc/passwd" is a legal SMILES character set, so RDKit is what refuses it; nothing is read."""
    registry, fake, _workspace = live
    ctx = ToolContext(run_id="r")
    assert content_of(registry.execute("prepare_docking_setup", SETUP_ARGS, ctx))["status"] == "ok"
    docked_before = len(fake.dock_calls)
    output = content_of(
        registry.execute(
            "dock_compound",
            {"kind": "experimental", "identifier": "1OGS", "smiles": "../../etc/passwd"},
            ctx,
        )
    )
    assert output["status"] == "refused"
    assert "RDKit cannot parse" in " ".join(output["refusal_reasons"])
    assert len(fake.dock_calls) == docked_before, "nothing was scored from a path-shaped SMILES"


def test_a_ligand_file_is_always_one_we_wrote_inside_the_workspace(
    live: tuple[ToolRegistry, h.FakeVina, DockingWorkspace], tmp_path: Path
) -> None:
    registry, fake, _workspace = live
    ctx = ToolContext(run_id="r")
    registry.execute("prepare_docking_setup", SETUP_ARGS, ctx)
    registry.execute(
        "dock_compound", {"kind": "experimental", "identifier": "1OGS", "smiles": ASPIRIN}, ctx
    )
    ligand = Path(fake.argument_value("--ligand", index=len(fake.dock_calls) - 1))
    assert ligand.name.startswith("lig_") and ligand.suffix == ".pdbqt"
    assert tmp_path in ligand.parents
    assert ligand.read_text().startswith("REMARK  Ligand prepared by bioagents.docking")


# ------------------------------------------------------------------ the happy path, status first


def test_list_docking_sites_shows_what_the_box_may_be_centred_on(
    live: tuple[ToolRegistry, h.FakeVina, DockingWorkspace]
) -> None:
    registry, _fake, _workspace = live
    output = content_of(
        registry.execute(
            "list_docking_sites", {"kind": "experimental", "identifier": "1ogs"}, ToolContext(run_id="r")
        )
    )
    assert list(output)[0] == "status"
    assert output["status"] == "ok"
    assert output["receptor"] == "1OGS"
    assert output["count"] == 1
    assert output["candidate_ligands"][0]["resname"] == h.LIGAND_RESNAME
    assert output["evidence_tier"] == "database", "what a file holds is a database fact, not a prediction"
    assert any("never centred on the whole protein" in note for note in output["notes"])
    assert output["provenance"]["tool_version"].startswith("bioagents.docking/")


def test_prepare_docking_setup_puts_the_control_result_in_front(
    live: tuple[ToolRegistry, h.FakeVina, DockingWorkspace]
) -> None:
    registry, _fake, _workspace = live
    output = content_of(registry.execute("prepare_docking_setup", SETUP_ARGS, ToolContext(run_id="r")))
    keys = list(output)
    assert keys[0] == "status"
    assert output["status"] == "ok"
    assert output["redock_control_ran"] is True
    assert output["redock_rmsd_a"] == pytest.approx(0.6, abs=0.01)
    assert output["redock_rmsd_max_a"] == 2.0
    assert output["is_prediction"] is False
    assert output["box"]["origin"] == "ligand"
    assert output["provenance"]["parameters"]["padding_a"] == 4.0
    assert output["provenance"]["parameters"]["engine"] == h.VINA_VERSION_LINE
    assert keys.index("status") < keys.index("warnings")


def test_a_refused_setup_is_reported_status_first_with_its_reasons(
    make_workspace: Callable[..., DockingWorkspace], store: h.FakeStore
) -> None:
    registry = registry_of(make_docking_tools(make_workspace(store, runner=h.FakeVina(rmsd_offset=6.0))))
    output = content_of(registry.execute("prepare_docking_setup", SETUP_ARGS, ToolContext(run_id="r")))
    assert list(output)[0] == "status"
    assert output["status"] == "refused"
    assert output["refusal_reasons"], "a refusal must say why"
    assert "over the 2 A limit" in " ".join(output["refusal_reasons"])


def test_dock_compound_refuses_without_a_setup_and_says_to_prepare_one(
    live: tuple[ToolRegistry, h.FakeVina, DockingWorkspace]
) -> None:
    registry, fake, _workspace = live
    output = content_of(
        registry.execute(
            "dock_compound", {"kind": "experimental", "identifier": "1OGS", "smiles": ASPIRIN},
            ToolContext(run_id="r"),
        )
    )
    assert output["status"] == "refused"
    assert "prepare one first" in " ".join(output["refusal_reasons"])
    assert fake.dock_calls == []


def test_dock_compound_reports_the_score_with_its_seed_box_and_engine(
    live: tuple[ToolRegistry, h.FakeVina, DockingWorkspace]
) -> None:
    registry, _fake, _workspace = live
    ctx = ToolContext(run_id="r")
    registry.execute("prepare_docking_setup", SETUP_ARGS, ctx)
    output = content_of(
        registry.execute(
            "dock_compound", {"kind": "experimental", "identifier": "1OGS", "smiles": ASPIRIN}, ctx
        )
    )
    assert output["status"] == "ok"
    assert output["best_score_kcal_mol"] == -9.1
    assert output["n_poses"] == 2
    assert output["seed"] == 0 and output["exhaustiveness"] == 8
    assert output["vina_version"] == h.VINA_VERSION_LINE
    provenance = output["provenance"]["parameters"]
    assert provenance["inchikey"].startswith("BSYNRYMUTXBXSQ")
    assert provenance["box_center"] and provenance["box_size"]
    assert any("One score is not a ranking" in note for note in output["notes"])


def test_an_engine_failure_is_reported_as_failed_with_no_score(
    make_workspace: Callable[..., DockingWorkspace], store: h.FakeStore, tmp_path: Path
) -> None:
    """The control passes, then the compound's own run dies: a failure, never an absent interaction."""
    fake = h.FakeVina(rmsd_offset=0.5)
    workspace = make_workspace(store, runner=fake)
    registry = registry_of(make_docking_tools(workspace))
    ctx = ToolContext(run_id="r")
    registry.execute("prepare_docking_setup", SETUP_ARGS, ctx)
    fake.returncode = 1
    fake.stderr = "the search crashed"
    output = content_of(
        registry.execute(
            "dock_compound", {"kind": "experimental", "identifier": "1OGS", "smiles": ASPIRIN}, ctx
        )
    )
    assert output["status"] == "failed"
    assert output["best_score_kcal_mol"] is None
    assert output["n_poses"] == 0
    assert "nothing was measured" in output["wording"]


def test_a_structure_with_no_ligand_says_the_box_must_come_from_residues(
    make_workspace: Callable[..., DockingWorkspace], tmp_path: Path
) -> None:
    path = h.write_experimental(tmp_path / "bare", ligand=None, fragment=False, glycerol=False)
    store = h.FakeStore(h.experimental_hit(), path)
    registry = registry_of(make_docking_tools(make_workspace(store, runner=h.FakeVina())))
    output = content_of(
        registry.execute(
            "list_docking_sites", {"kind": "experimental", "identifier": "1OGS"}, ToolContext(run_id="r")
        )
    )
    assert output["count"] == 0
    assert output["candidate_ligands"] == []
    assert any("no redocking control is possible" in note for note in output["notes"])


# ------------------------------------------------------------------ rule 6


def test_every_tool_call_is_logged_with_its_tool_inputs_duration_and_output(
    make_workspace: Callable[..., DockingWorkspace],
    store: h.FakeStore,
    sink: MemorySink,
    step_logger: StepLogger,
) -> None:
    # The same logger goes to both the workspace and the tools, which is what contract 15.10's
    # "one step logger per run" requires of the caller: the engine step and the tool step are separate
    # records and both belong to this run.
    workspace = make_workspace(
        store, runner=h.FakeVina(rmsd_offset=0.5, scores=(-9.1,)), step_logger=step_logger
    )
    registry = registry_of(make_docking_tools(workspace, step_logger=step_logger))
    ctx = ToolContext(run_id="run-docking-1", settings=Settings())
    registry.execute("list_docking_sites", {"kind": "experimental", "identifier": "1OGS"}, ctx)
    registry.execute("prepare_docking_setup", SETUP_ARGS, ctx)
    registry.execute("dock_compound", {"kind": "experimental", "identifier": "1OGS", "smiles": ASPIRIN}, ctx)

    names = [record.name for record in sink.records]
    for expected in ("list_docking_sites", "prepare_docking_setup", "dock_compound", "vina_dock"):
        assert expected in names, f"{expected} was never logged"
    assert {record.run_id for record in sink.records} == {"run-docking-1"}
    assert [record.step_index for record in sink.records] == list(range(len(sink.records)))

    tool_steps = [r for r in sink.records if r.name in {"list_docking_sites", "prepare_docking_setup", "dock_compound"}]
    for record in tool_steps:
        assert record.kind == "tool"
        assert record.inputs, "a step with no inputs cannot be audited"
        assert record.output is not None
        assert record.duration_ms == 250, "the logger's clock advances 0.25 s per reading"
    dock_step = next(r for r in sink.records if r.name == "dock_compound")
    assert dock_step.inputs["smiles"] == ASPIRIN
    assert dock_step.output == {"status": "ok", "best_score": -9.1}


def test_the_engine_step_is_logged_only_when_the_workspace_has_the_logger_too(
    make_workspace: Callable[..., DockingWorkspace],
    store: h.FakeStore,
    sink: MemorySink,
    step_logger: StepLogger,
) -> None:
    """Noted so it cannot regress silently: the engine run is logged by the *workspace*, not the tool.

    `make_docking_tools(..., step_logger=...)` records the tool call; the `vina_dock` step comes from
    `DockingWorkspace(..., step_logger=...)`. A caller that wires the logger into only one of them gets an
    audit trail with no engine step in it, so round 2 must pass the run's logger to both.
    """
    workspace = make_workspace(store, runner=h.FakeVina(rmsd_offset=0.5, scores=(-9.1,)))
    registry = registry_of(make_docking_tools(workspace, step_logger=step_logger))
    ctx = ToolContext(run_id="run-docking-1")
    registry.execute("prepare_docking_setup", SETUP_ARGS, ctx)
    registry.execute("dock_compound", {"kind": "experimental", "identifier": "1OGS", "smiles": ASPIRIN}, ctx)
    names = [record.name for record in sink.records]
    assert "prepare_docking_setup" in names and "dock_compound" in names
    assert "vina_dock" not in names


def test_a_refusal_is_logged_too(
    make_workspace: Callable[..., DockingWorkspace],
    store: h.FakeStore,
    sink: MemorySink,
    step_logger: StepLogger,
) -> None:
    workspace = make_workspace(store, runner=h.FakeVina())
    registry = registry_of(make_docking_tools(workspace, step_logger=step_logger))
    registry.execute(
        "dock_compound", {"kind": "experimental", "identifier": "1OGS", "smiles": ASPIRIN},
        ToolContext(run_id="run-docking-1"),
    )
    record = next(r for r in sink.records if r.name == "dock_compound")
    assert record.output == {"status": "refused"}
    assert record.inputs["identifier"] == "1OGS"


def test_tools_built_without_a_logger_still_work(
    live: tuple[ToolRegistry, h.FakeVina, DockingWorkspace]
) -> None:
    """Step logging is optional at construction; a missing logger must not break a tool."""
    registry, _fake, _workspace = live
    output = content_of(registry.execute("prepare_docking_setup", SETUP_ARGS, ToolContext(run_id="r")))
    assert output["status"] == "ok"


# ------------------------------------------------------------------ output budget


def test_the_output_stays_inside_the_registry_budget(
    make_workspace: Callable[..., DockingWorkspace], tmp_path: Path
) -> None:
    """A long list of removals must not push the refusal or the provenance off the end of the result."""
    from bioagents.tools.registry import MAX_CONTENT_CHARS

    path = h.write_experimental(tmp_path / "big", waters=200, n_filler=60)
    store = h.FakeStore(h.experimental_hit(), path)
    registry = registry_of(make_docking_tools(make_workspace(store, runner=h.FakeVina(rmsd_offset=0.5))))
    result = registry.execute("prepare_docking_setup", SETUP_ARGS, ToolContext(run_id="r"))
    assert result.ok is True
    assert "[truncated]" not in result.content
    assert len(result.content) <= MAX_CONTENT_CHARS
    output = content_of(result)
    assert output["status"] == "ok"
    assert "provenance" in output
    assert output["redock_rmsd_max_a"] == 2.0


def test_input_models_are_strict_and_forbid_extra_fields() -> None:
    for model in (ListSitesInput, PrepareSetupInput, DockCompoundInput):
        assert model.model_config.get("extra") == "forbid"
        assert model.model_config.get("strict") is True
