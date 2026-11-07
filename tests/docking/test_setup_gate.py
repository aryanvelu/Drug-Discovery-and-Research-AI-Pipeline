"""The redocking control gates everything (contract 16.3, 16.10): no verified setup, no score.

Contract 16.10: "Docking is stateful by necessity. The mandatory redocking control means a *setup*
(receptor + box + passed control) must exist before any ligand is scored". These tests attack that from
every side a caller or a model could come at it:

* a control above `Settings.redock_rmsd_max_a` (2.0 A) refuses the setup;
* a refused setup is remembered and blocks every later scoring call;
* there is no path from a SMILES string to a score that skips the setup, and the proof is that the engine
  is never handed a `--ligand` on any of those paths;
* a predicted receptor carries its box pLDDT and the side-chain-unreliability note.
"""
from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from bioagents.config import Settings
from bioagents.docking.models import (
    NO_TOXICITY_NOTE,
    PREDICTED_RECEPTOR_NOTE,
    REDOCK_NOTE,
    BoxRequest,
    DockingError,
    VinaUnavailableError,
)
from bioagents.docking.vina import DockingWorkspace, workspace_from_settings
from bioagents.structure.numbering import STOP_MESSAGE

from tests.docking import helpers as h
from tests.docking.conftest import overclaims_in

ASPIRIN = "CC(=O)Oc1ccccc1C(=O)O"
CAFFEINE = "Cn1cnc2c1c(=O)n(C)c(=O)n2C"
UNIPROT = "P04062"

LIGAND_BOX = BoxRequest(origin="ligand", ligand_resname=h.LIGAND_RESNAME, padding_a=4.0)


def _setup(workspace: DockingWorkspace, **kwargs: Any) -> Any:
    call = {"kind": "experimental", "identifier": "1OGS", "request": LIGAND_BOX, **kwargs}
    return workspace.setup(**call)


# ------------------------------------------------------------------ the control passes


def test_a_setup_with_a_passing_control_records_everything_needed_to_distrust_it(
    make_workspace: Callable[..., DockingWorkspace], store: h.FakeStore
) -> None:
    fake = h.FakeVina(rmsd_offset=0.8)
    workspace = make_workspace(store, runner=fake)
    setup = _setup(workspace)

    assert setup.status == "ok"
    assert setup.receptor == "1OGS"
    assert setup.receptor_kind == "experimental"
    assert setup.redock_ligand == h.LIGAND_RESNAME
    assert setup.redock_rmsd_a == pytest.approx(0.8, abs=0.01)
    assert setup.redock_rmsd_max_a == 2.0
    assert setup.box is not None and setup.box.origin == "ligand"
    assert setup.vina_version == h.VINA_VERSION_LINE
    assert REDOCK_NOTE in setup.warnings
    assert NO_TOXICITY_NOTE in setup.warnings
    assert any("water molecule(s)" in item for item in setup.removals)
    assert [item.resname for item in setup.candidate_ligands] == [h.LIGAND_RESNAME]
    # The receptor file came from the store, by kind + identifier, never from a caller-chosen path.
    assert store.calls == [{"kind": "experimental", "identifier": "1OGS", "uniprot_id": None}]


def test_the_uncalibrated_threshold_travels_with_the_setup_and_with_every_score(
    make_workspace: Callable[..., DockingWorkspace], store: h.FakeStore
) -> None:
    """The 2.0 A threshold is the field's convention, not a number measured here, and says so wherever it
    goes: a reader of a passing control must not take the limit for a calibrated one."""
    workspace = make_workspace(store, runner=h.FakeVina(rmsd_offset=0.8, scores=(-9.1,)))
    setup = _setup(workspace)
    result = workspace.dock_smiles(kind="experimental", identifier="1OGS", smiles=ASPIRIN)

    assert setup.redock_rmsd_max_a == 2.0
    assert "not calibrated on this setup" in " ".join(setup.warnings)
    assert "not calibrated on this setup" in " ".join(result.warnings)


def test_the_setup_is_remembered_so_a_later_score_can_find_it(
    make_workspace: Callable[..., DockingWorkspace], store: h.FakeStore
) -> None:
    workspace = make_workspace(store, runner=h.FakeVina(rmsd_offset=0.5))
    _setup(workspace)
    assert workspace.get_setup("experimental", "1ogs") is not None
    assert workspace.get_setup("experimental", "2NT0") is None
    assert workspace.get_setup("predicted", "1OGS") is None


def test_a_control_exactly_at_the_limit_is_still_accepted(
    make_workspace: Callable[..., DockingWorkspace], store: h.FakeStore
) -> None:
    """2.0 A is the limit, not the first refusal: the rule is "above the limit"."""
    workspace = make_workspace(store, runner=h.FakeVina(rmsd_offset=2.0))
    setup = _setup(workspace)
    assert setup.status == "ok"
    assert setup.redock_rmsd_a == pytest.approx(2.0)


# ------------------------------------------------------------------ the control fails


def test_a_control_above_the_limit_refuses_the_setup(
    make_workspace: Callable[..., DockingWorkspace], store: h.FakeStore
) -> None:
    workspace = make_workspace(store, runner=h.FakeVina(rmsd_offset=2.5))
    setup = _setup(workspace)

    assert setup.status == "refused"
    assert setup.redock_rmsd_a == pytest.approx(2.5, abs=0.01)
    reason = " ".join(setup.refusal_reasons)
    assert "2.5 A RMSD" in reason
    assert "over the 2 A limit" in reason
    assert "cannot rank unknown compounds" in reason
    assert setup.wording == "No score may be produced from this receptor: the setup was refused."


def test_a_refused_setup_blocks_every_scoring_call(
    make_workspace: Callable[..., DockingWorkspace], store: h.FakeStore
) -> None:
    """The one guarantee of 16.10: a refused setup cannot be scored against, by any entry point."""
    fake = h.FakeVina(rmsd_offset=4.0)
    workspace = make_workspace(store, runner=fake)
    assert _setup(workspace).status == "refused"
    docked_during_control = len(fake.dock_calls)

    with pytest.raises(DockingError, match="setup for that receptor was refused"):
        workspace.dock_smiles(kind="experimental", identifier="1OGS", smiles=ASPIRIN)
    with pytest.raises(DockingError, match="no verified docking setup"):
        workspace.dock_smiles_many(
            kind="experimental", identifier="1OGS", smiles=[ASPIRIN, CAFFEINE],
            max_ligands=10, total_budget_s=100.0,
        )
    # Only the control itself ever reached the engine; no unknown compound was scored.
    assert len(fake.dock_calls) == docked_during_control


def test_a_control_that_cannot_run_at_all_refuses_the_setup(
    make_workspace: Callable[..., DockingWorkspace], store: h.FakeStore
) -> None:
    workspace = make_workspace(store, runner=h.FakeVina(returncode=1, stderr="search failed"))
    setup = _setup(workspace)
    assert setup.status == "refused"
    assert "mandatory redocking control could not run" in " ".join(setup.refusal_reasons)
    assert setup.redock_rmsd_a is None


def test_a_setup_with_no_control_possible_says_so_rather_than_implying_one_ran(
    make_workspace: Callable[..., DockingWorkspace], tmp_path: Path
) -> None:
    """No co-crystallised ligand in the box means the box was never checked, and that is stated."""
    path = h.write_experimental(tmp_path / "noligand", ligand=None, fragment=False, glycerol=False)
    store = h.FakeStore(h.experimental_hit(), path)
    workspace = make_workspace(store, runner=h.FakeVina())
    setup = workspace.setup(
        kind="experimental", identifier="1OGS",
        request=BoxRequest(origin="residues", residues=["N409", "F370"], padding_a=4.0),
        uniprot_id=UNIPROT,
    )
    assert setup.status == "ok"
    assert setup.redock_rmsd_a is None
    assert setup.redock_ligand is None
    assert any("never been shown to reproduce a pose known to be right" in w for w in setup.warnings)
    assert "No redocking control was possible on this receptor." in setup.wording


# ------------------------------------------------------------------ no setup at all


def test_scoring_without_a_setup_is_refused(
    make_workspace: Callable[..., DockingWorkspace], store: h.FakeStore
) -> None:
    fake = h.FakeVina()
    workspace = make_workspace(store, runner=fake)
    with pytest.raises(DockingError, match="no docking setup exists"):
        workspace.dock_smiles(kind="experimental", identifier="1OGS", smiles=ASPIRIN)
    with pytest.raises(DockingError, match="no verified docking setup"):
        workspace.dock_smiles_many(
            kind="experimental", identifier="1OGS", smiles=[ASPIRIN],
            max_ligands=5, total_budget_s=10.0,
        )
    assert fake.calls == [], "nothing may reach the engine without a setup"


def test_a_setup_for_one_receptor_does_not_unlock_another(
    make_workspace: Callable[..., DockingWorkspace], store: h.FakeStore
) -> None:
    workspace = make_workspace(store, runner=h.FakeVina(rmsd_offset=0.5))
    assert _setup(workspace).status == "ok"
    with pytest.raises(DockingError, match="no docking setup exists"):
        workspace.dock_smiles(kind="experimental", identifier="2NT0", smiles=ASPIRIN)
    with pytest.raises(DockingError, match="no docking setup exists"):
        workspace.dock_smiles(kind="predicted", identifier="1OGS", smiles=ASPIRIN)


def test_without_the_binary_no_setup_exists_either(
    make_workspace: Callable[..., DockingWorkspace], store: h.FakeStore
) -> None:
    """No engine, no setup: the refusal comes before a receptor is even prepared."""
    workspace = make_workspace(store, runner=h.FakeVina(), binary=None)
    with pytest.raises(VinaUnavailableError, match="AutoDock Vina is not installed"):
        _setup(workspace)
    assert store.calls == []


# ------------------------------------------------------------------ the numbering guard in the setup


def test_a_residue_box_on_legacy_numbering_refuses_with_nothing_measured(
    make_workspace: Callable[..., DockingWorkspace], store: h.FakeStore
) -> None:
    """"N370" is GBA1's legacy name for N409; the setup stops and no compound is ever scored."""
    fake = h.FakeVina()
    workspace = make_workspace(store, runner=fake)
    setup = workspace.setup(
        kind="experimental", identifier="1OGS",
        request=BoxRequest(origin="residues", residues=["N370"], padding_a=4.0),
        uniprot_id=UNIPROT,
    )
    assert setup.status == "refused"
    assert STOP_MESSAGE in " ".join(setup.refusal_reasons)
    assert setup.box is None
    assert fake.dock_calls == []
    with pytest.raises(DockingError, match="was refused"):
        workspace.dock_smiles(kind="experimental", identifier="1OGS", smiles=ASPIRIN)


def test_a_residues_box_without_a_uniprot_id_is_refused_because_the_guard_cannot_run(
    make_workspace: Callable[..., DockingWorkspace], store: h.FakeStore
) -> None:
    workspace = make_workspace(store, runner=h.FakeVina())
    setup = workspace.setup(
        kind="experimental", identifier="1OGS",
        request=BoxRequest(origin="residues", residues=["N409"], padding_a=4.0),
    )
    assert setup.status == "refused"
    assert "numbering guard runs first" in " ".join(setup.refusal_reasons)


def test_a_ligand_box_without_a_ligand_name_is_refused_rather_than_guessed(
    make_workspace: Callable[..., DockingWorkspace], store: h.FakeStore
) -> None:
    workspace = make_workspace(store, runner=h.FakeVina())
    setup = workspace.setup(
        kind="experimental", identifier="1OGS", request=BoxRequest(origin="ligand", padding_a=4.0)
    )
    assert setup.status == "refused"
    assert "the box is never guessed" in " ".join(setup.refusal_reasons)


# ------------------------------------------------------------------ a predicted receptor


def test_a_predicted_receptor_reports_its_box_plddt_and_the_side_chain_warning(
    make_workspace: Callable[..., DockingWorkspace], predicted_store: h.FakeStore
) -> None:
    """Contract 16.3: a predicted receptor is allowed, but every result carries the box pLDDT and the note."""
    workspace = make_workspace(predicted_store, runner=h.FakeVina())
    setup = workspace.setup(
        kind="predicted", identifier="AF-P04062-F1",
        request=BoxRequest(origin="residues", residues=["N409", "F370"], padding_a=4.0),
        uniprot_id=UNIPROT,
    )
    assert setup.status == "ok"
    assert setup.receptor_kind == "predicted"
    assert setup.box_plddt is not None
    assert setup.box_plddt.n_residues > 0
    assert setup.box_plddt.min_plddt == h.PREDICTED_MIN_PLDDT
    assert PREDICTED_RECEPTOR_NOTE in setup.warnings
    assert any("pLDDT of the" in warning and "lining this box" in warning for warning in setup.warnings)
    assert any(
        "numbered on the UniProt canonical sequence" in warning for warning in setup.warnings
    ), "a predicted model's author numbers are UniProt positions, and that must be said"


def test_an_experimental_receptor_never_reports_b_factors_as_plddt(
    make_workspace: Callable[..., DockingWorkspace], store: h.FakeStore
) -> None:
    """The 1OGS fixture has B-factors of 18-30; reading them as pLDDT would be a confidence claim."""
    workspace = make_workspace(store, runner=h.FakeVina(rmsd_offset=0.5))
    setup = _setup(workspace)
    assert setup.box_plddt is None
    assert PREDICTED_RECEPTOR_NOTE not in setup.warnings


# ------------------------------------------------------------------ scoring against a verified setup


def test_a_verified_setup_scores_a_smiles_and_carries_the_setup_caveats(
    make_workspace: Callable[..., DockingWorkspace], store: h.FakeStore
) -> None:
    fake = h.FakeVina(rmsd_offset=0.5, scores=(-9.1, -8.2))
    workspace = make_workspace(store, runner=fake)
    setup = _setup(workspace)
    result = workspace.dock_smiles(kind="experimental", identifier="1OGS", smiles=ASPIRIN)

    assert result.status == "ok"
    assert result.best_score == -9.1
    assert result.inchikey.startswith("BSYNRYMUTXBXSQ")
    assert result.box == setup.box
    assert result.receptor == "1OGS"
    assert REDOCK_NOTE in result.warnings, "the caveats of the setup travel with every score from it"
    assert overclaims_in(result.wording) == []
    # The ligand file is one we wrote inside the workspace, not anything the caller named.
    assert fake.docked_ligands[-1].startswith("lig_")


def test_screening_many_smiles_against_a_verified_setup_reports_its_counts(
    make_workspace: Callable[..., DockingWorkspace], store: h.FakeStore
) -> None:
    workspace = make_workspace(store, runner=h.FakeVina(rmsd_offset=0.5, scores=(-9.1,)))
    _setup(workspace)
    batch = workspace.dock_smiles_many(
        kind="experimental", identifier="1OGS", smiles=[ASPIRIN, CAFFEINE],
        max_ligands=10, total_budget_s=1_000.0,
    )
    assert batch.status == "ok"
    assert (batch.n_requested, batch.n_completed) == (2, 2)


def test_a_compound_that_cannot_be_prepared_is_counted_and_never_silently_dropped(
    make_workspace: Callable[..., DockingWorkspace], store: h.FakeStore
) -> None:
    workspace = make_workspace(store, runner=h.FakeVina(rmsd_offset=0.5, scores=(-9.1,)))
    _setup(workspace)
    batch = workspace.dock_smiles_many(
        kind="experimental", identifier="1OGS", smiles=[ASPIRIN, "CCO", "C1CC"],
        max_ligands=10, total_budget_s=1_000.0,
    )
    assert batch.status == "partial"
    assert any("could not be prepared and were never scored" in w for w in batch.warnings)
    assert batch.n_completed == 1


# ------------------------------------------------------------------ settings wiring


def test_workspace_from_settings_takes_every_number_from_settings(
    tmp_path: Path, http: Any, store: h.FakeStore, binary: Path
) -> None:
    settings = Settings(
        vina_binary=binary, vina_exhaustiveness=16, vina_seed=99,
        vina_timeout_s=45.0, vina_box_padding_a=6.0, redock_rmsd_max_a=1.0,
    )
    fake = h.FakeVina(rmsd_offset=0.4)
    workspace = workspace_from_settings(http, store, tmp_path / "ws", settings, runner=fake)
    assert (workspace.exhaustiveness, workspace.seed) == (16, 99)
    assert (workspace.timeout_s, workspace.padding_a, workspace.redock_rmsd_max_a) == (45.0, 6.0, 1.0)
    setup = _setup(workspace)
    assert setup.status == "ok"
    assert setup.redock_rmsd_max_a == 1.0
    assert "seed 99" in setup.wording and "exhaustiveness 16" in setup.wording


def test_a_tighter_redock_limit_from_settings_refuses_what_the_default_would_allow(
    tmp_path: Path, http: Any, store: h.FakeStore, binary: Path
) -> None:
    settings = Settings(vina_binary=binary, redock_rmsd_max_a=0.5)
    workspace = workspace_from_settings(
        http, store, tmp_path / "ws", settings, runner=h.FakeVina(rmsd_offset=1.0)
    )
    setup = _setup(workspace)
    assert setup.status == "refused"
    assert "over the 0.5 A limit" in " ".join(setup.refusal_reasons)
