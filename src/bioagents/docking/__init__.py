"""Agent 10's docking engine: receptor and ligand preparation, the box, and the Vina runner (16.3).

Three rules hold this package together, and all three are enforced in code, not in prose:

1. **A docking score is not a binding affinity.** Every sentence generated here goes through
   `assert_no_overclaim`, which raises on "potent", "selective", "efficacy" and the rest. The tier is
   always `computational_prediction`.
2. **The box is never guessed.** It comes from a co-crystallised ligand or from residue numbers that pass
   agent 6's `check_residue_numbering` first. A blind whole-protein box is refused.
3. **A redocking control is mandatory** where the box holds a co-crystallised ligand: above
   `Settings.redock_rmsd_max_a` the setup is refused, because a box that cannot reproduce a known pose
   cannot rank unknown compounds.

AutoDock Vina is a binary, not a Python package: its path comes from `Settings.vina_binary`, it is run
through `subprocess` with an argument list, and it is never downloaded automatically.
"""
from __future__ import annotations

from bioagents.docking.box import (
    MAX_BOX_SIDE_A,
    box_from_ligand,
    box_from_residues,
    box_plddt,
    candidate_ligands,
    guarded_residue_box,
    read_coordinates,
    select_ligand_copy,
)
from bioagents.docking.models import (
    COMMERCIAL_USE_OK,
    LICENCE,
    NO_HYDROGENS_NOTE,
    PREDICTED_RECEPTOR_NOTE,
    PREDICTION_TIER,
    REDOCK_NOTE,
    SCORE_NOTE,
    TOOL_VERSION,
    VINA_INSTALL_MESSAGE,
    BoxRequest,
    DockingBatch,
    DockingBox,
    DockingError,
    DockingResult,
    DockingSetup,
    LigandCandidate,
    LigandPrep,
    PlddtSummary,
    Pose,
    PreparationError,
    ReceptorPrep,
    RedockControl,
    VinaUnavailableError,
    assert_no_overclaim,
    is_overclaim,
    score_wording,
)
from bioagents.docking.prepare import (
    ligand_from_structure,
    ligand_inchikey,
    prepare_ligand,
    prepare_ligand_detailed,
    prepare_ligand_from_mol,
    prepare_receptor,
    prepare_receptor_detailed,
)
from bioagents.docking.tools import (
    make_dock_compound_tool,
    make_docking_tools,
    make_list_docking_sites_tool,
    make_prepare_docking_setup_tool,
)
from bioagents.docking.vina import (
    DockingWorkspace,
    check_binary,
    dock,
    MAX_SYMMETRY_MATCHES,
    REDOCK_SEED_OFFSETS,
    dock_many,
    heavy_atom_rmsd,
    parse_log_poses,
    parse_model_coordinates,
    parse_result_poses,
    redock_control,
    symmetry_aware_rmsd,
    vina_version,
    workspace_from_settings,
)

__all__ = [
    "COMMERCIAL_USE_OK",
    "LICENCE",
    "MAX_BOX_SIDE_A",
    "NO_HYDROGENS_NOTE",
    "PREDICTED_RECEPTOR_NOTE",
    "PREDICTION_TIER",
    "REDOCK_NOTE",
    "SCORE_NOTE",
    "TOOL_VERSION",
    "VINA_INSTALL_MESSAGE",
    "BoxRequest",
    "DockingBatch",
    "DockingBox",
    "DockingError",
    "DockingResult",
    "DockingSetup",
    "DockingWorkspace",
    "LigandCandidate",
    "LigandPrep",
    "PlddtSummary",
    "Pose",
    "PreparationError",
    "ReceptorPrep",
    "VinaUnavailableError",
    "assert_no_overclaim",
    "box_from_ligand",
    "box_from_residues",
    "box_plddt",
    "candidate_ligands",
    "check_binary",
    "dock",
    "dock_many",
    "guarded_residue_box",
    "MAX_SYMMETRY_MATCHES",
    "REDOCK_SEED_OFFSETS",
    "RedockControl",
    "heavy_atom_rmsd",
    "select_ligand_copy",
    "symmetry_aware_rmsd",
    "is_overclaim",
    "ligand_from_structure",
    "ligand_inchikey",
    "make_dock_compound_tool",
    "make_docking_tools",
    "make_list_docking_sites_tool",
    "make_prepare_docking_setup_tool",
    "parse_log_poses",
    "parse_model_coordinates",
    "parse_result_poses",
    "prepare_ligand",
    "prepare_ligand_detailed",
    "prepare_ligand_from_mol",
    "prepare_receptor",
    "prepare_receptor_detailed",
    "read_coordinates",
    "redock_control",
    "score_wording",
    "vina_version",
    "workspace_from_settings",
]
