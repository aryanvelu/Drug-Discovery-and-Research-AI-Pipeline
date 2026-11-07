"""Running AutoDock Vina, and the controls that decide whether a score is allowed to exist (16.3).

Vina is a **binary, not a Python package**: the `vina` PyPI wheel needs Boost headers and fails to build
here, so it is not a dependency. The path comes from `Settings.vina_binary` and the binary is **never
downloaded automatically**; if it is absent every entry point here refuses with `VINA_INSTALL_MESSAGE`.

How it is run, and why:

* an **argument list** through `subprocess`, never a shell string, with a timeout and a working directory
  of its own per ligand, so one hung or chatty run cannot touch another;
* nothing from the model reaches the command line: a ligand arrives as SMILES, `prepare` writes the file,
  and only paths this package produced are passed on;
* `seed` and `exhaustiveness` are fixed, passed explicitly and recorded on every result, because a
  docking score without them is not reproducible;
* a screen runs **sequentially** with a per-ligand timeout and a total budget, and reports the number
  attempted and the number completed, so a truncated screen can never look complete.

The two controls that gate everything:

1. the box comes from a co-crystallised ligand or from guarded residue numbers (`box.py`) - never a blind
   whole-protein box;
2. **redocking**: when the box holds a co-crystallised ligand, that ligand is re-docked first and its RMSD
   to the crystal pose reported. Above `Settings.redock_rmsd_max_a` the whole setup is refused, because a
   box that cannot reproduce a known pose cannot rank unknown compounds.
"""
from __future__ import annotations

import hashlib
import logging
import os
import re
import subprocess
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Literal

import numpy as np

from bioagents.config import Settings

from bioagents.docking.box import (
    MAX_BOX_SIDE_A,
    box_from_ligand,
    box_plddt,
    candidate_ligands,
    find_ligand_residues,
    guarded_residue_box,
    point_in_box,
    read_coordinates,
    select_ligand_copy,
)
from bioagents.docking.models import (
    NO_TOXICITY_NOTE,
    PREDICTED_RECEPTOR_NOTE,
    REDOCK_NOTE,
    VINA_INSTALL_MESSAGE,
    BoxRequest,
    DockingBatch,
    DockingBox,
    DockingError,
    DockingResult,
    DockingSetup,
    LigandCandidate,
    LigandPrep,
    Pose,
    PreparationError,
    ReceptorPrep,
    RedockControl,
    VinaUnavailableError,
    assert_no_overclaim_all,
    batch_wording,
    no_score_wording,
    score_wording,
)
from bioagents.docking.prepare import (
    ligand_from_structure,
    prepare_ligand_detailed,
    prepare_ligand_from_mol,
    prepare_receptor_detailed,
)
from bioagents.llm.errors import LLMError
from bioagents.steplog import StepLogger
from bioagents.structure.geometry import StructureFileStore
from bioagents.structure.sources import StructureHit, StructureHttp, pdb_entry_hit

logger = logging.getLogger(__name__)

Runner = Callable[..., "subprocess.CompletedProcess[str]"]

MAX_EXHAUSTIVENESS = 64
MAX_NUM_MODES = 20
MAX_SEED = 2_147_483_647
MAX_VINA_OUTPUT_BYTES = 20_000_000   # a pose file bigger than this is not something we parse
DEFAULT_NUM_MODES = 9
# Graph matches the symmetry-aware RMSD will consider. A ligand with several equivalent rings has many
# automorphisms and enumerating all of them is factorial in the worst case, so the search is capped and the
# cap recorded on the result: a capped search may report a slightly higher RMSD, never a lower one.
MAX_SYMMETRY_MATCHES = 1_000
# The redocking control runs at these seeds relative to the configured one, and refuses only when EVERY
# seed misses the threshold (contract 18.44 item 2b). Vina's search is stochastic, so one seed landing
# 2.17 A and another 1.97 A is the same setup, not two: a single seed makes the verdict a coin toss near
# the limit. Two is the number the owner chose; it doubles the control's runtime (2 x `vina_timeout_s`,
# 600 s by default), which still sits far inside `prepare_docking_setup`'s 1,800 s tool timeout and agent
# 10's 3,600 s setup headroom, so the budget ordering in `agents/docking_agent.py` is unchanged.
REDOCK_SEED_OFFSETS = (0, 1)

# Every docking number has one home: `Settings` (contract 16.8). These are its *field defaults* only --
# `Settings()` reads nothing from the environment, `load_settings()` does -- so the keyword defaults below
# cannot drift away from the configured values. `workspace_from_settings` is what production code uses.
SETTINGS_DEFAULTS = Settings()

_VINA_RESULT_RE = re.compile(
    r"^REMARK\s+VINA\s+RESULT:\s*(-?\d+(?:\.\d+)?)\s+(-?\d+(?:\.\d+)?)\s+(-?\d+(?:\.\d+)?)", re.IGNORECASE
)
_LOG_ROW_RE = re.compile(r"^\s*(\d{1,2})\s+(-?\d+(?:\.\d+)?)\s+(-?\d+(?:\.\d+)?)\s+(-?\d+(?:\.\d+)?)\s*$")

# The version string is read from the binary itself, once per (path, size, mtime): it goes in provenance on
# every result and a per-ligand `--version` call in a 5,000-ligand screen would be 5,000 processes.
_VERSION_CACHE: dict[tuple[str, int, float], str] = {}


# --------------------------------------------------------------------------------------------------
# The binary
# --------------------------------------------------------------------------------------------------


def check_binary(binary: str | Path | None) -> Path:
    """Return the Vina executable, or refuse with instructions. Nothing is ever downloaded."""
    if binary is None or str(binary).strip() == "":
        raise VinaUnavailableError(VINA_INSTALL_MESSAGE)
    path = Path(binary).expanduser()
    if not path.is_file():
        raise VinaUnavailableError(f"no file at {path}. {VINA_INSTALL_MESSAGE}")
    if not os.access(path, os.X_OK):
        raise VinaUnavailableError(
            f"{path} is not executable (chmod +x it). {VINA_INSTALL_MESSAGE}"
        )
    return path


def vina_version(
    binary: str | Path | None, *, runner: Runner = subprocess.run, timeout_s: float = 30.0
) -> str:
    """The engine's own version string, e.g. "AutoDock Vina v1.2.7" (read from the binary, not assumed)."""
    path = check_binary(binary)
    stat = path.stat()
    key = (str(path), stat.st_size, stat.st_mtime)
    cached = _VERSION_CACHE.get(key)
    if cached is not None:
        return cached
    try:
        completed = runner(
            [str(path), "--version"], capture_output=True, text=True, timeout=timeout_s, check=False
        )
    except subprocess.TimeoutExpired:
        raise VinaUnavailableError(f"{path} did not answer --version within {timeout_s:g}s") from None
    except OSError as exc:
        raise VinaUnavailableError(f"{path} could not be run ({type(exc).__name__}). {VINA_INSTALL_MESSAGE}") from None
    text = f"{completed.stdout or ''}\n{completed.stderr or ''}"
    first = next((line.strip() for line in text.splitlines() if line.strip()), "")
    version = first[:80] or "AutoDock Vina (version not reported)"
    _VERSION_CACHE[key] = version
    return version


# --------------------------------------------------------------------------------------------------
# Parsing what Vina returned
# --------------------------------------------------------------------------------------------------


def parse_result_poses(text: str) -> list[Pose]:
    """Poses from an output PDBQT: one `REMARK VINA RESULT` per model, in the order Vina ranked them."""
    poses: list[Pose] = []
    for line in text.splitlines():
        match = _VINA_RESULT_RE.match(line.strip())
        if match is None:
            continue
        poses.append(
            Pose(
                rank=len(poses) + 1,
                score_kcal_mol=float(match.group(1)),
                rmsd_lb=float(match.group(2)),
                rmsd_ub=float(match.group(3)),
            )
        )
    return poses


def parse_log_poses(text: str) -> list[Pose]:
    """Poses from Vina's own stdout table, used only when the output file could not be read."""
    poses: list[Pose] = []
    for line in text.splitlines():
        match = _LOG_ROW_RE.match(line)
        if match is None:
            continue
        rank = int(match.group(1))
        if rank != len(poses) + 1:  # the table is strictly 1, 2, 3...; anything else is not the table
            continue
        poses.append(
            Pose(
                rank=rank,
                score_kcal_mol=float(match.group(2)),
                rmsd_lb=float(match.group(3)),
                rmsd_ub=float(match.group(4)),
            )
        )
    return poses


def parse_model_coordinates(text: str) -> list[list[tuple[float, float, float]]]:
    """The atom coordinates of every model in an output PDBQT, in file order (for the redocking RMSD)."""
    models: list[list[tuple[float, float, float]]] = []
    current: list[tuple[float, float, float]] | None = None
    for line in text.splitlines():
        if line.startswith("MODEL"):
            current = []
            continue
        if line.startswith("ENDMDL"):
            if current is not None:
                models.append(current)
            current = None
            continue
        if not line.startswith(("ATOM", "HETATM")):
            continue
        try:
            point = (float(line[30:38]), float(line[38:46]), float(line[46:54]))
        except ValueError:
            continue
        if current is None:
            current = []
        current.append(point)
    if current:
        models.append(current)
    return models


def heavy_atom_rmsd(
    prep: LigandPrep, pose_coordinates: Sequence[tuple[float, float, float]]
) -> float:
    """RMSD over heavy atoms between the ligand as written and one pose Vina returned, matched by file order.

    Atoms are paired by position in the file, which is exact because Vina writes the atoms back in the order
    it read them, but molecular symmetry is **not** resolved: for a symmetric ligand this value can come out
    higher than the symmetry-aware one, because it insists that each atom return to the position of the very
    atom it started as. `symmetry_aware_rmsd` is what the redocking verdict uses; this is reported beside it.
    """
    reference, pose = _heavy_pairs(prep, pose_coordinates)
    return round(float(np.sqrt(((reference - pose) ** 2).sum(axis=1).mean())), 3)


def _heavy_pairs(
    prep: LigandPrep, pose_coordinates: Sequence[tuple[float, float, float]]
) -> tuple[np.ndarray, np.ndarray]:
    """Heavy-atom (reference, pose) coordinate arrays in written order, refusing a comparison that cannot be made."""
    if len(pose_coordinates) != len(prep.coordinates):
        raise DockingError(
            f"the pose has {len(pose_coordinates)} atoms but the ligand was written with "
            f"{len(prep.coordinates)}; the two cannot be compared, so no RMSD is reported"
        )
    types = prep.atom_types or ["C"] * len(prep.coordinates)
    pairs = [
        (reference, pose)
        for ad_type, reference, pose in zip(types, prep.coordinates, pose_coordinates, strict=True)
        if ad_type.upper() != "HD"
    ]
    if not pairs:
        raise DockingError("the ligand has no heavy atoms to compare")
    return (
        np.array([pair[0] for pair in pairs], dtype=float),
        np.array([pair[1] for pair in pairs], dtype=float),
    )


def _heavy_written_positions(prep: LigandPrep) -> list[int]:
    """The positions, in written order, of the heavy atoms (the ones a redocking RMSD is measured over)."""
    types = prep.atom_types or ["C"] * len(prep.coordinates)
    return [index for index, ad_type in enumerate(types) if ad_type.upper() != "HD"]


def symmetry_aware_rmsd(
    prep: LigandPrep,
    pose_coordinates: Sequence[tuple[float, float, float]],
    *,
    mol: object | None = None,
    max_matches: int = MAX_SYMMETRY_MATCHES,
) -> tuple[float, int]:
    """Heavy-atom RMSD with molecular symmetry resolved: the smallest RMSD over graph matches of the ligand on itself.

    Returns `(rmsd, matches considered)`. A benzene ring, a tert-butyl group or imatinib's piperazine can
    come back rotated onto itself: chemically the same pose, but file-order matching scores it as moved. The
    matches come from RDKit graph (substructure) matching of the molecule against itself, i.e. its
    automorphisms, and are **capped at `max_matches`** so a highly symmetric ligand cannot make the control
    run unboundedly long; the cap is reported so a capped search is visible.

    Without `mol`, or without the written-atom-to-graph-atom map, this falls back to the file-order value with
    one match: the conservative direction, since symmetry can only lower the number.
    """
    file_order = heavy_atom_rmsd(prep, pose_coordinates)
    positions = _heavy_written_positions(prep)
    if mol is None or len(prep.atom_indices) != len(prep.coordinates):
        return file_order, 1
    written_of_graph = {prep.atom_indices[index]: index for index in positions}
    try:
        matches = mol.GetSubstructMatches(  # type: ignore[attr-defined]
            mol, uniquify=False, useChirality=False, maxMatches=int(max_matches)
        )
    except Exception as exc:  # noqa: BLE001 - RDKit raises several types; a failure must not lose the control
        logger.warning("symmetry matching failed (%s); the file-order RMSD stands", type(exc).__name__)
        return file_order, 1
    if not matches:
        return file_order, 1
    reference = np.array([prep.coordinates[index] for index in positions], dtype=float)
    best = file_order
    for match in matches:
        try:
            moved = np.array(
                [pose_coordinates[written_of_graph[match[prep.atom_indices[index]]]] for index in positions],
                dtype=float,
            )
        except (KeyError, IndexError):
            continue  # a match that does not map heavy atoms onto heavy atoms tells us nothing
        value = round(float(np.sqrt(((reference - moved) ** 2).sum(axis=1).mean())), 3)
        best = min(best, value)
    return best, len(matches)


# --------------------------------------------------------------------------------------------------
# dock
# --------------------------------------------------------------------------------------------------


def _validate_box(box: DockingBox) -> None:
    """Rule 4 at the engine boundary: a box must be finite and no bigger than this project allows."""
    for value in (*box.center, *box.size):
        if not np.isfinite(value):
            raise DockingError("the box has a non-finite number in it")
    for side in box.size:
        if not 0 < side <= MAX_BOX_SIDE_A:
            raise DockingError(
                f"every box side must be between 0 and {MAX_BOX_SIDE_A:g} A; a larger box is a blind "
                "whole-protein search"
            )
    if box.origin not in ("ligand", "residues"):
        raise DockingError("a box must come from a co-crystallised ligand or from named residues")


def work_dir_for(ligand: str | Path) -> Path:
    """The per-ligand working directory Vina is run in (one directory per ligand, beside its PDBQT)."""
    file = Path(ligand)
    return file.parent / f"{file.stem}.work"


def out_file_for(ligand: str | Path) -> Path:
    """Where Vina writes this ligand's poses, so the runner and the RMSD control agree on one path."""
    return work_dir_for(ligand) / "out.pdbqt"


def _validate_pdbqt(path: str | Path, role: str) -> Path:
    """A receptor or ligand file must exist, be a PDBQT this package wrote, and not be empty."""
    file = Path(path)
    if file.suffix.lower() != ".pdbqt":
        raise DockingError(f"the {role} must be a .pdbqt file written by bioagents.docking.prepare")
    if not file.is_file() or file.stat().st_size == 0:
        raise DockingError(f"no prepared {role} at {file.name}; prepare it first")
    return file


def vina_arguments(
    *,
    binary: Path,
    receptor: Path,
    ligand: Path,
    box: DockingBox,
    out: Path,
    exhaustiveness: int,
    seed: int,
    num_modes: int,
    cpu: int,
) -> list[str]:
    """The exact argument list passed to Vina (a list, never a shell string)."""
    return [
        str(binary),
        "--receptor", str(receptor),
        "--ligand", str(ligand),
        "--out", str(out),
        "--center_x", f"{box.center[0]:.3f}",
        "--center_y", f"{box.center[1]:.3f}",
        "--center_z", f"{box.center[2]:.3f}",
        "--size_x", f"{box.size[0]:.3f}",
        "--size_y", f"{box.size[1]:.3f}",
        "--size_z", f"{box.size[2]:.3f}",
        "--exhaustiveness", str(int(exhaustiveness)),
        "--num_modes", str(int(num_modes)),
        "--seed", str(int(seed)),
        "--cpu", str(int(cpu)),
    ]


def dock(
    binary: str | Path | None,
    receptor: str | Path,
    ligand: str | Path,
    box: DockingBox,
    *,
    exhaustiveness: int,
    seed: int,
    timeout_s: float,
    num_modes: int = DEFAULT_NUM_MODES,
    cpu: int = 1,
    inchikey: str = "",
    receptor_label: str | None = None,
    extra_warnings: Sequence[str] = (),
    runner: Runner = subprocess.run,
    step_logger: StepLogger | None = None,
) -> DockingResult:
    """Run one ligand against one receptor in one box and report the poses, the seed and the engine.

    Returns a `DockingResult` whose `status` is `ok` (poses were produced), `failed` (the engine ran and
    produced none, or timed out) or `refused`. Nothing here decides anything about the compound: the
    wording is generated in code and says only what the score is and what it ranks.
    """
    _validate_box(box)
    receptor_file = _validate_pdbqt(receptor, "receptor")
    ligand_file = _validate_pdbqt(ligand, "ligand")
    if not 1 <= int(exhaustiveness) <= MAX_EXHAUSTIVENESS:
        raise DockingError(f"exhaustiveness must be between 1 and {MAX_EXHAUSTIVENESS}")
    if not 1 <= int(num_modes) <= MAX_NUM_MODES:
        raise DockingError(f"num_modes must be between 1 and {MAX_NUM_MODES}")
    if not 0 <= int(seed) <= MAX_SEED:
        raise DockingError(f"seed must be between 0 and {MAX_SEED}")
    if not 0 < float(timeout_s) <= 86_400:
        raise DockingError("timeout_s must be a positive number of seconds")
    if not 1 <= int(cpu) <= 64:
        raise DockingError("cpu must be between 1 and 64")

    executable = check_binary(binary)
    version = vina_version(executable, runner=runner)
    label = receptor_label or receptor_file.stem
    work_dir = work_dir_for(ligand_file)
    work_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_file_for(ligand_file)
    # A pose file left by an earlier run of the same ligand would otherwise be read as this run's result,
    # turning a failed search into a score. It is our own scratch file and it goes before every run.
    out_file.unlink(missing_ok=True)
    arguments = vina_arguments(
        binary=executable, receptor=receptor_file, ligand=ligand_file, box=box, out=out_file,
        exhaustiveness=int(exhaustiveness), seed=int(seed), num_modes=int(num_modes), cpu=int(cpu),
    )
    warnings = list(extra_warnings)
    started = time.monotonic()
    try:
        completed = runner(
            arguments, capture_output=True, text=True, timeout=float(timeout_s), check=False,
            cwd=str(work_dir),
        )
        stdout, stderr, returncode = completed.stdout or "", completed.stderr or "", completed.returncode
        timed_out = False
    except subprocess.TimeoutExpired:
        stdout, stderr, returncode, timed_out = "", "", None, True
    except OSError as exc:
        raise VinaUnavailableError(
            f"{executable} could not be started ({type(exc).__name__}). {VINA_INSTALL_MESSAGE}"
        ) from None
    duration_ms = int((time.monotonic() - started) * 1000)

    reasons: list[str] = []
    poses: list[Pose] = []
    if timed_out:
        reasons.append(f"the search did not finish within the {float(timeout_s):g}s per-ligand timeout")
    elif returncode != 0:
        # A non-zero exit is a failure, full stop: its output is never parsed for a score.
        message = (stderr or stdout).strip()
        reasons.append(
            f"the engine exited with code {returncode}: "
            f"{message.splitlines()[-1][:200] if message else 'no message'}"
        )
    else:
        poses = _read_poses(out_file, stdout)
        if not poses:
            reasons.append("the engine produced no pose in this box")
    try:
        (work_dir / "vina.stdout.txt").write_text(stdout[-200_000:], encoding="utf-8", errors="replace")
    except OSError as exc:  # a full or read-only scratch directory must not discard a completed dock
        logger.warning("the engine's stdout could not be saved (%s)", type(exc).__name__)
        warnings.append(
            f"The engine's stdout could not be written to the working directory ({type(exc).__name__}), so "
            "it is not available for this run. The score itself was read before the write."
        )

    best = poses[0].score_kcal_mol if poses else None
    status: Literal["ok", "refused", "failed"] = "ok" if poses else "failed"
    wording = (
        score_wording(score=best, receptor=label, vina_version=version)
        if best is not None
        else no_score_wording(receptor=label, reasons=reasons)
    )
    result = DockingResult(
        status=status,
        inchikey=inchikey,
        receptor=label,
        box=box,
        poses=poses,
        best_score=best,
        exhaustiveness=int(exhaustiveness),
        seed=int(seed),
        vina_version=version,
        wording=wording,
        warnings=warnings,
        refusal_reasons=reasons if status != "ok" else [],
    )
    if step_logger is not None:
        step_logger.log(
            "tool",
            "vina_dock",
            {
                "receptor": label, "ligand": ligand_file.name, "box_center": list(box.center),
                "box_size": list(box.size), "exhaustiveness": int(exhaustiveness), "seed": int(seed),
                "timeout_s": float(timeout_s), "engine": version,
            },
            output={"status": status, "best_score": best, "poses": len(poses)},
            duration_ms=duration_ms,
        )
    return result


def _read_poses(out_file: Path, stdout: str) -> list[Pose]:
    """Poses from the output file, falling back to Vina's stdout table when the file is unusable."""
    if out_file.is_file() and 0 < out_file.stat().st_size <= MAX_VINA_OUTPUT_BYTES:
        poses = parse_result_poses(out_file.read_text(encoding="utf-8", errors="replace"))
        if poses:
            return poses
    return parse_log_poses(stdout)


def dock_many(
    binary: str | Path | None,
    receptor: str | Path,
    ligands: Sequence[LigandPrep],
    box: DockingBox,
    *,
    exhaustiveness: int,
    seed: int,
    timeout_s: float,
    total_budget_s: float,
    max_ligands: int,
    receptor_label: str | None = None,
    extra_warnings: Sequence[str] = (),
    runner: Runner = subprocess.run,
    clock: Callable[[], float] = time.monotonic,
    step_logger: StepLogger | None = None,
) -> DockingBatch:
    """Dock many prepared ligands one after another, inside a per-ligand timeout and a total budget.

    The counts are the result: `n_requested`, `n_attempted` and `n_completed` are always reported, so a
    run that hit the budget cannot be read as a finished screen. Ranking is by Vina score among the
    ligands that finished, and the wording says how many never ran.
    """
    requested = list(ligands)
    if max_ligands <= 0 or total_budget_s <= 0:
        raise DockingError("max_ligands and total_budget_s must both be positive")
    stopped: str | None = None
    if len(requested) > max_ligands:
        stopped = f"only the first {max_ligands:,} of {len(requested):,} compounds were attempted (max_ligands)"
    started = clock()
    results: list[DockingResult] = []
    attempted = 0
    for prep in requested[:max_ligands]:
        elapsed = clock() - started
        if elapsed >= total_budget_s:
            stopped = (
                f"the total budget of {total_budget_s:g}s ran out after {attempted:,} of "
                f"{len(requested):,} compounds"
            )
            break
        attempted += 1
        remaining = min(float(timeout_s), total_budget_s - elapsed)
        try:
            results.append(
                dock(
                    binary, receptor, prep.path, box, exhaustiveness=exhaustiveness, seed=seed,
                    timeout_s=remaining, inchikey=prep.inchikey, receptor_label=receptor_label,
                    extra_warnings=[*extra_warnings, *prep.warnings], runner=runner,
                    step_logger=step_logger,
                )
            )
        except DockingError as exc:
            logger.warning("docking %s failed: %s", prep.inchikey or prep.path.name, exc)
            results.append(
                DockingResult(
                    status="failed", inchikey=prep.inchikey, receptor=receptor_label or "", box=box,
                    exhaustiveness=int(exhaustiveness), seed=int(seed),
                    wording=no_score_wording(receptor=receptor_label or "", reasons=[str(exc)[:200]]),
                    refusal_reasons=[str(exc)[:200]],
                )
            )
    completed = [result for result in results if result.status == "ok" and result.best_score is not None]
    completed.sort(key=lambda result: result.best_score or 0.0)
    for rank, result in enumerate(completed, start=1):
        result.wording = score_wording(
            score=result.best_score or 0.0, receptor=result.receptor,
            vina_version=result.vina_version, rank=rank, total=len(completed),
        )
    batch = DockingBatch(
        status="ok" if stopped is None and len(completed) == len(requested) else "partial",
        n_requested=len(requested),
        n_attempted=attempted,
        n_completed=len(completed),
        n_failed=attempted - len(completed),
        stopped_because=stopped,
        results=results,
        wording=batch_wording(
            n_requested=len(requested), n_attempted=attempted, n_completed=len(completed),
            stopped_because=stopped,
        ),
        warnings=[*extra_warnings, NO_TOXICITY_NOTE],
    )
    if step_logger is not None:
        step_logger.log(
            "tool", "vina_dock_many",
            {"n_requested": len(requested), "max_ligands": max_ligands, "total_budget_s": total_budget_s},
            output={"attempted": attempted, "completed": len(completed), "stopped_because": stopped},
        )
    return batch


# --------------------------------------------------------------------------------------------------
# The redocking control (contract 16.3: mandatory before a screen)
# --------------------------------------------------------------------------------------------------


def redock_control(
    binary: str | Path | None,
    structure_path: str | Path,
    ligand_resname: str,
    *,
    dest_dir: str | Path,
    receptor: str | Path | None = None,
    box: DockingBox | None = None,
    exhaustiveness: int = SETTINGS_DEFAULTS.vina_exhaustiveness,
    seed: int = SETTINGS_DEFAULTS.vina_seed,
    timeout_s: float = SETTINGS_DEFAULTS.vina_timeout_s,
    padding_a: float = SETTINGS_DEFAULTS.vina_box_padding_a,
    template_smiles: str | None = None,
    seed_offsets: Sequence[int] = REDOCK_SEED_OFFSETS,
    max_symmetry_matches: int = MAX_SYMMETRY_MATCHES,
    runner: Runner = subprocess.run,
    step_logger: StepLogger | None = None,
) -> RedockControl:
    """Re-dock the co-crystallised ligand at each seed and report the RMSDs to its crystal pose.

    A small RMSD says the box, the receptor preparation and the search can reproduce a pose that is known
    to be right. A large one says they cannot, and then no ranking of unknown compounds in this box means
    anything, which is why the caller refuses above `Settings.redock_rmsd_max_a` -- but only when *every*
    seed misses it, because Vina's search is stochastic and one run near the limit is not the setup.

    `box` is **the box that will be screened**, and the caller should always pass it: a control run in a
    different box (a tighter one around the ligand, say) measures a different setup from the one every
    library compound is scored in. Only when no box is supplied is one built around the ligand here, on the
    same copy of the ligand that is re-docked (`select_ligand_copy`).
    """
    directory = Path(dest_dir)
    directory.mkdir(parents=True, exist_ok=True)
    copy_chain, copy_seq_id, n_copies = _control_copy(structure_path, ligand_resname, box)
    mol, candidate = ligand_from_structure(
        structure_path, ligand_resname, template_smiles=template_smiles,
        chain=copy_chain, seq_id=copy_seq_id,
    )
    copy_label = (
        f"{candidate.resname} in chain {candidate.chain} at residue {candidate.seq_id} "
        f"({n_copies} copy/copies in the file)"
    )
    receptor_file = (
        Path(receptor)
        if receptor is not None
        else prepare_receptor_detailed(structure_path, directory / "receptor.pdbqt").path
    )
    control_box = box if box is not None else box_from_ligand(
        structure_path, candidate.resname, padding_a=padding_a,
        chain=candidate.chain, seq_id=candidate.seq_id,
    )
    seeds = [int(seed) + int(offset) for offset in (seed_offsets or (0,))]
    symmetry: list[float] = []
    file_order: list[float] = []
    matches = 1
    for run_seed in seeds:
        # One directory per seed: the pose file is named after the ligand file, so sharing one would make
        # the second run overwrite the first and the two RMSDs would be measured on one pose.
        prep = prepare_ligand_from_mol(
            mol,
            directory / f"seed_{run_seed}" / f"redock_{candidate.resname}.pdbqt",
            warnings=[REDOCK_NOTE],
        )
        models = _control_pose(
            binary, receptor_file, prep, control_box, structure_path,
            exhaustiveness=exhaustiveness, seed=run_seed, timeout_s=timeout_s,
            runner=runner, step_logger=step_logger,
        )
        value, matches = symmetry_aware_rmsd(
            prep, models[0], mol=mol, max_matches=max_symmetry_matches
        )
        symmetry.append(value)
        file_order.append(heavy_atom_rmsd(prep, models[0]))
    return RedockControl(
        ligand=candidate.resname,
        copy_label=copy_label,
        chain=candidate.chain,
        seq_id=candidate.seq_id,
        n_copies=n_copies or 1,
        rmsd_a=min(symmetry),
        rmsds_a=symmetry,
        file_order_rmsds_a=file_order,
        seeds=seeds,
        exhaustiveness=int(exhaustiveness),
        symmetry_matches=matches,
    )


def _control_copy(
    structure_path: str | Path, ligand_resname: str, box: DockingBox | None
) -> tuple[str | None, int | None, int]:
    """Which copy of a multi-copy ligand the control uses: the one inside the screened box, else the first.

    2HYY holds four copies of STI, and the box and the reference ligand each used to take "the first in the
    file" independently; identical settings then measured 1.97 A and 2.17 A. The copy is now chosen once,
    preferring the copy that actually lies in the box being screened (otherwise the control would re-dock a
    ligand from the far side of the protein into this box), and named on the result.
    """
    structure, _waters = read_coordinates(structure_path)
    copies = find_ligand_residues(structure, ligand_resname)
    if not copies:
        return None, None, 0
    if box is not None:
        inside: list[tuple[str, int]] = []
        for chain_name, residue in copies:
            atoms = [atom for atom in residue.first_conformer() if not atom.is_hydrogen()]
            if atoms and all(
                point_in_box((atom.pos.x, atom.pos.y, atom.pos.z), box) for atom in atoms
            ):
                inside.append((chain_name.strip(), residue.seqid.num))
        if inside:
            chain_name, seq_id = min(inside)
            return chain_name, seq_id, len(copies)
    chain_name, residue = select_ligand_copy(copies)
    return chain_name.strip(), residue.seqid.num, len(copies)


def _control_pose(
    binary: str | Path | None,
    receptor_file: Path,
    prep: LigandPrep,
    control_box: DockingBox,
    structure_path: str | Path,
    *,
    exhaustiveness: int,
    seed: int,
    timeout_s: float,
    runner: Runner,
    step_logger: StepLogger | None,
) -> list[list[tuple[float, float, float]]]:
    """Run one control docking and return its pose coordinates, refusing when it produced no pose."""
    result = dock(
        binary, receptor_file, prep.path, control_box, exhaustiveness=exhaustiveness, seed=seed,
        timeout_s=timeout_s, inchikey=prep.inchikey, receptor_label=Path(structure_path).stem,
        runner=runner, step_logger=step_logger,
    )
    if result.status != "ok":
        raise DockingError(
            "the redocking control produced no pose, so this box has not been shown to reproduce a known "
            f"one: {'; '.join(result.refusal_reasons) or 'no reason reported'}"
        )
    out_file = out_file_for(prep.path)
    models = (
        parse_model_coordinates(out_file.read_text(encoding="utf-8", errors="replace"))
        if out_file.is_file()
        else []
    )
    if not models:
        raise DockingError("the redocking control wrote no pose coordinates, so no RMSD can be reported")
    return models


# --------------------------------------------------------------------------------------------------
# The workspace: the only place a receptor, a box and a passed control come together
# --------------------------------------------------------------------------------------------------


class DockingWorkspace:
    """Server-side scratch directory holding prepared receptors, ligands and Vina's working directories.

    A ligand may only be docked against a *setup*: a receptor PDBQT, a box that came from a ligand or from
    guarded residues, and a redocking control that passed where one was possible. `dock_smiles` refuses
    without one, so no code path can produce a score from a box nobody checked.
    """

    def __init__(
        self,
        http: StructureHttp,
        store: StructureFileStore,
        root: str | Path,
        *,
        binary: str | Path | None,
        exhaustiveness: int = SETTINGS_DEFAULTS.vina_exhaustiveness,
        seed: int = SETTINGS_DEFAULTS.vina_seed,
        timeout_s: float = SETTINGS_DEFAULTS.vina_timeout_s,
        padding_a: float = SETTINGS_DEFAULTS.vina_box_padding_a,
        redock_rmsd_max_a: float = SETTINGS_DEFAULTS.redock_rmsd_max_a,
        runner: Runner = subprocess.run,
        clock: Callable[[], float] = time.monotonic,
        step_logger: StepLogger | None = None,
    ) -> None:
        self._http = http
        self._store = store
        self._root = Path(root)
        self._binary = binary
        self.exhaustiveness = int(exhaustiveness)
        self.seed = int(seed)
        self.timeout_s = float(timeout_s)
        self.padding_a = float(padding_a)
        self.redock_rmsd_max_a = float(redock_rmsd_max_a)
        self._runner = runner
        self._clock = clock
        self._step_logger = step_logger
        self._setups: dict[tuple[str, str], DockingSetup] = {}

    # -- plumbing ----------------------------------------------------------------------------------

    def binary_path(self) -> Path:
        """The Vina executable, or a refusal with installation instructions."""
        return check_binary(self._binary)

    def version(self) -> str:
        """The engine's version string, read from the binary."""
        return vina_version(self._binary, runner=self._runner)

    def _receptor_dir(self, kind: str, identifier: str) -> Path:
        """One directory per receptor, named from the validated kind and identifier (never model text)."""
        safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", identifier)[:40] or "receptor"
        directory = self._root / f"{kind}_{safe}"
        directory.mkdir(parents=True, exist_ok=True)
        return directory

    def get_setup(self, kind: str, identifier: str) -> DockingSetup | None:
        """The setup already prepared for this receptor, if any."""
        return self._setups.get((kind, identifier.strip().upper()))

    def describe_sites(
        self,
        *,
        kind: Literal["experimental", "predicted"],
        identifier: str,
        uniprot_id: str | None = None,
    ) -> list[LigandCandidate]:
        """The co-crystallised ligands a receptor file holds (no engine needed, tier `database`)."""
        _hit, path = self._store.resolve(kind, identifier, uniprot_id=uniprot_id)
        return candidate_ligands(path)

    # -- the setup ---------------------------------------------------------------------------------

    def setup(
        self,
        *,
        kind: Literal["experimental", "predicted"],
        identifier: str,
        request: BoxRequest,
        uniprot_id: str | None = None,
        template_smiles: str | None = None,
    ) -> DockingSetup:
        """Prepare a receptor and a box, run the redocking control, and refuse if the control fails."""
        self.binary_path()  # no engine, no setup: refuse early with the installation instructions
        hit, path = self._store.resolve(kind, identifier, uniprot_id=uniprot_id)
        accession = (uniprot_id or "").strip().upper() or None
        chains = self._uniprot_chains(kind, hit, accession)
        directory = self._receptor_dir(kind, hit.identifier)
        warnings: list[str] = [NO_TOXICITY_NOTE]
        candidates = candidate_ligands(path)
        receptor = prepare_receptor_detailed(path, directory / "receptor.pdbqt")
        warnings.extend(receptor.warnings)

        try:
            box, notes = self._build_box(
                path, kind=kind, identifier=hit.identifier, request=request, uniprot_id=uniprot_id
            )
        except DockingError as exc:
            return self._refused(
                kind=kind, identifier=hit.identifier, reasons=[str(exc)], candidates=candidates,
                receptor=receptor, warnings=warnings,
            )
        warnings.extend(notes)

        plddt = None
        if kind == "predicted":
            plddt = box_plddt(path, box)
            warnings.append(PREDICTED_RECEPTOR_NOTE)
            if plddt.min_plddt is not None:
                warnings.append(
                    f"pLDDT of the {plddt.n_residues} residues lining this box: minimum "
                    f"{plddt.min_plddt:g}, mean {plddt.mean_plddt:g}."
                )

        rmsd: float | None = None
        control: RedockControl | None = None
        control_ligand = self._control_ligand(candidates, box, path)
        if control_ligand is None:
            warnings.append(
                "No co-crystallised ligand lies in this box, so no redocking control could be run: this "
                "box has never been shown to reproduce a pose known to be right. Treat every score from "
                "it as an ordering of compounds under an unchecked setup."
            )
        else:
            try:
                control = redock_control(
                    self._binary, path, control_ligand, dest_dir=directory / "control",
                    receptor=receptor.path, box=box, exhaustiveness=self.exhaustiveness, seed=self.seed,
                    timeout_s=self.timeout_s, padding_a=request.padding_a,
                    template_smiles=template_smiles, runner=self._runner,
                    step_logger=self._step_logger,
                )
            except DockingError as exc:
                return self._refused(
                    kind=kind, identifier=hit.identifier,
                    reasons=[f"the mandatory redocking control could not run: {exc}"],
                    candidates=candidates, receptor=receptor, warnings=warnings, box=box,
                    redock_ligand=control_ligand,
                )
            warnings.append(REDOCK_NOTE)
            rmsd = control.rmsd_a
            # Refuse only when every seed missed the limit (18.44 item 2b): the best run is what says
            # whether this setup *can* reproduce the known pose.
            if all(value > self.redock_rmsd_max_a for value in control.rmsds_a):
                return self._refused(
                    kind=kind, identifier=hit.identifier,
                    reasons=[
                        "the redocking control reproduced the known pose to only "
                        f"{', '.join(f'{value:g}' for value in control.rmsds_a)} A RMSD at seeds "
                        f"{', '.join(str(value) for value in control.seeds)} (exhaustiveness "
                        f"{control.exhaustiveness}, reference {control.copy_label}), every run over the "
                        f"{self.redock_rmsd_max_a:g} A limit. A box that cannot reproduce a known pose "
                        "cannot rank unknown compounds, so this setup is refused."
                    ],
                    candidates=candidates, receptor=receptor, warnings=warnings, box=box,
                    redock_ligand=control_ligand, rmsd=rmsd, control=control,
                )

        setup = DockingSetup(
            status="ok",
            receptor=hit.identifier,
            receptor_kind=kind,
            receptor_pdbqt=receptor.path,
            uniprot_id=accession,
            uniprot_chains=chains,
            box=box,
            redock_rmsd_a=rmsd,
            redock_ligand=control_ligand,
            redock_rmsd_max_a=self.redock_rmsd_max_a,
            redock_control=control,
            box_plddt=plddt,
            candidate_ligands=candidates[:10],
            removals=[
                f"{receptor.removed_waters} water molecule(s)",
                *receptor.removed_residues,
                *receptor.removed_atoms,
            ],
            vina_version=self.version(),
            wording=self._setup_wording(hit.identifier, box, control),
            warnings=warnings,
        )
        self._setups[(kind, hit.identifier.strip().upper())] = setup
        return setup

    def _uniprot_chains(
        self, kind: str, hit: StructureHit, accession: str | None
    ) -> list[str]:
        """The chains SIFTS maps this accession to in an experimental entry; empty when it maps to none.

        This is what ties a receptor to a protein, so it is asked for *this* accession rather than read
        off the `StructureHit`: the file store caches a hit by kind and identifier alone, so the chains on
        a cached hit may have been resolved for a different accession, or for none at all.
        """
        if accession is None or kind != "experimental":
            return list(hit.chains)
        try:
            return list(pdb_entry_hit(self._http, hit.identifier, accession).chains)
        except (ValueError, LLMError, OSError) as exc:  # a failure to read the mapping is not a mapping
            logger.warning(
                "no SIFTS chain mapping for %s and %s (%s)", hit.identifier, accession, type(exc).__name__
            )
            return []

    def _build_box(
        self,
        path: Path,
        *,
        kind: str,
        identifier: str,
        request: BoxRequest,
        uniprot_id: str | None,
    ) -> tuple[DockingBox, list[str]]:
        """The box, from a co-crystallised ligand or from guarded residue numbers. Never guessed."""
        if request.origin == "ligand":
            if not request.ligand_resname:
                raise DockingError(
                    "name the co-crystallised ligand the box is centred on (ligand_resname); the box is "
                    "never guessed, and list_docking_sites shows which ligands this structure holds"
                )
            return box_from_ligand(path, request.ligand_resname, padding_a=request.padding_a), []
        if not uniprot_id:
            raise DockingError("a residues-origin box needs uniprot_id, because the numbering guard runs first")
        box, _checks, notes = guarded_residue_box(
            self._http, path, uniprot_id=uniprot_id, kind=kind, identifier=identifier,
            residues=request.residues, padding_a=request.padding_a,
        )
        return box, notes

    def _control_ligand(
        self, candidates: Sequence[LigandCandidate], box: DockingBox, path: Path
    ) -> str | None:
        """The co-crystallised ligand to re-dock: the biggest one whose site is inside this box."""
        if not candidates:
            return None
        structure, _waters = read_coordinates(path)
        for candidate in candidates:
            copies = find_ligand_residues(structure, candidate.resname)
            for _chain_name, residue in copies:
                atoms = [atom for atom in residue.first_conformer() if not atom.is_hydrogen()]
                if not atoms:
                    continue
                inside = sum(
                    1 for atom in atoms if point_in_box((atom.pos.x, atom.pos.y, atom.pos.z), box)
                )
                if inside >= max(1, int(0.8 * len(atoms))):
                    return candidate.resname
        return None

    def _setup_wording(
        self, identifier: str, box: DockingBox, control: RedockControl | None
    ) -> str:
        """What the setup is, in code-generated words: the box, where it came from, and the control.

        The control sentence carries every RMSD, its seeds and the exhaustiveness (18.44 item 2c), because a
        single number with no seed behind it cannot be judged: 1.97 A and 2.17 A came from the same setup.
        """
        if control is None:
            sentence = "No redocking control was possible on this receptor."
        else:
            sentence = (
                # The ligand's own code is NOT repeated here: PDB component ids include HIT, which the
                # wording guard bans in our own voice, and the code is already in the box reference and in
                # `redock_ligand`. The copy is placed by chain and residue number, which is what 18.44
                # item 2d needs named.
                f"The redocking control re-docked the co-crystallised ligand in chain {control.chain} at "
                f"residue {control.seq_id} ({control.n_copies} copy/copies in the file) and reproduced "
                "the known pose to "
                f"{', '.join(f'{value:g}' for value in control.rmsds_a)} A RMSD (symmetry-aware; "
                f"{', '.join(f'{value:g}' for value in control.file_order_rmsds_a)} A matching atoms in "
                f"file order) at seeds {', '.join(str(value) for value in control.seeds)}, exhaustiveness "
                f"{control.exhaustiveness}, limit {self.redock_rmsd_max_a:g} A."
            )
        text = (
            f"Receptor {identifier} is prepared with a {box.size[0]:g} x {box.size[1]:g} x "
            f"{box.size[2]:g} A box from {box.origin} (<reference>). {sentence} Scores from this setup "
            f"order compounds against each other under exactly this box, seed {self.seed} and "
            f"exhaustiveness {self.exhaustiveness}."
        )
        # The reference and the control's copy label name residues and a ligand code read out of the
        # structure file; it is data, not our wording, so it is substituted after the check (as
        # `no_score_wording` does with engine text).
        assert_no_overclaim_all(text)
        return text.replace("<reference>", box.reference)

    def _refused(
        self,
        *,
        kind: str,
        identifier: str,
        reasons: Sequence[str],
        candidates: Sequence[LigandCandidate],
        receptor: ReceptorPrep | None,
        warnings: Sequence[str],
        box: DockingBox | None = None,
        redock_ligand: str | None = None,
        rmsd: float | None = None,
        control: RedockControl | None = None,
    ) -> DockingSetup:
        """A refused setup, recorded so a later docking call cannot find a usable one."""
        setup = DockingSetup(
            status="refused",
            receptor=identifier,
            receptor_kind="predicted" if kind == "predicted" else "experimental",
            receptor_pdbqt=getattr(receptor, "path", None),
            box=box,
            redock_rmsd_a=rmsd,
            redock_ligand=redock_ligand,
            redock_rmsd_max_a=self.redock_rmsd_max_a,
            redock_control=control,
            candidate_ligands=list(candidates)[:10],
            wording="No score may be produced from this receptor: the setup was refused.",
            warnings=list(warnings),
            refusal_reasons=[str(reason)[:400] for reason in reasons],
        )
        self._setups[(kind, identifier.strip().upper())] = setup
        logger.info("docking setup for %s refused: %s", identifier, "; ".join(setup.refusal_reasons))
        return setup

    # -- docking -----------------------------------------------------------------------------------

    def prepare_smiles(self, kind: str, identifier: str, smiles: str) -> LigandPrep:
        """Write one SMILES string as a ligand PDBQT inside this receptor's directory."""
        directory = self._receptor_dir(kind, identifier) / "ligands"
        directory.mkdir(parents=True, exist_ok=True)
        digest = hashlib.sha256(smiles.strip().encode("utf-8")).hexdigest()[:16]
        return prepare_ligand_detailed(smiles, directory / f"lig_{digest}.pdbqt", seed=self.seed)

    def dock_smiles(
        self,
        *,
        kind: Literal["experimental", "predicted"],
        identifier: str,
        smiles: str,
        exhaustiveness: int | None = None,
    ) -> DockingResult:
        """Dock one SMILES string against a verified setup; refuses when there is no verified setup."""
        setup = self.get_setup(kind, identifier)
        if setup is None:
            raise DockingError(
                "no docking setup exists for that receptor: prepare one first, so the box and the "
                "redocking control are in place before anything is scored"
            )
        if setup.status != "ok" or setup.box is None or setup.receptor_pdbqt is None:
            raise DockingError(
                "the setup for that receptor was refused, so no score may be produced from it: "
                + "; ".join(setup.refusal_reasons)
            )
        prep = self.prepare_smiles(kind, setup.receptor, smiles)
        result = dock(
            self._binary, setup.receptor_pdbqt, prep.path, setup.box,
            exhaustiveness=self.exhaustiveness if exhaustiveness is None else int(exhaustiveness),
            seed=self.seed, timeout_s=self.timeout_s, inchikey=prep.inchikey,
            receptor_label=setup.receptor, extra_warnings=[*setup.warnings, *prep.warnings],
            runner=self._runner, step_logger=self._step_logger,
        )
        return result

    def dock_smiles_many(
        self,
        *,
        kind: Literal["experimental", "predicted"],
        identifier: str,
        smiles: Sequence[str],
        max_ligands: int,
        total_budget_s: float,
        exhaustiveness: int | None = None,
    ) -> DockingBatch:
        """Prepare and dock many SMILES strings sequentially, with a per-ligand timeout and a total budget."""
        setup = self.get_setup(kind, identifier)
        if setup is None or setup.status != "ok" or setup.box is None or setup.receptor_pdbqt is None:
            raise DockingError(
                "no verified docking setup exists for that receptor, so nothing may be screened against it"
            )
        preparations: list[LigandPrep] = []
        failures: list[str] = []
        for text in list(smiles)[:max_ligands]:
            try:
                preparations.append(self.prepare_smiles(kind, setup.receptor, text))
            except PreparationError as exc:
                failures.append(f"{text[:60]}: {exc}")
        batch = dock_many(
            self._binary, setup.receptor_pdbqt, preparations, setup.box,
            exhaustiveness=self.exhaustiveness if exhaustiveness is None else int(exhaustiveness),
            seed=self.seed, timeout_s=self.timeout_s, total_budget_s=total_budget_s,
            max_ligands=max_ligands, receptor_label=setup.receptor,
            extra_warnings=setup.warnings, runner=self._runner, clock=self._clock,
            step_logger=self._step_logger,
        )
        if failures:
            batch.status = "partial"
            batch.warnings.append(
                f"{len(failures)} compound(s) could not be prepared and were never scored: "
                + "; ".join(failures[:5])
            )
        return batch


def workspace_from_settings(
    http: StructureHttp,
    store: StructureFileStore,
    root: str | Path,
    settings: Settings,
    *,
    runner: Runner = subprocess.run,
    clock: Callable[[], float] = time.monotonic,
    step_logger: StepLogger | None = None,
) -> DockingWorkspace:
    """Build a workspace with every docking number taken from `Settings` (contract 16.8)."""
    return DockingWorkspace(
        http,
        store,
        root,
        binary=settings.vina_binary,
        exhaustiveness=settings.vina_exhaustiveness,
        seed=settings.vina_seed,
        timeout_s=settings.vina_timeout_s,
        padding_a=settings.vina_box_padding_a,
        redock_rmsd_max_a=settings.redock_rmsd_max_a,
        runner=runner,
        clock=clock,
        step_logger=step_logger,
    )
