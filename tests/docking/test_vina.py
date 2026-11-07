"""Running the engine: how it is invoked, what a failure returns, and the counts of a partial screen.

The engine itself is `FakeVina`, injected through the `runner` parameter (no Vina binary exists here,
contract 16.10). The guarantees attacked:

* a score never appears without poses, and a non-zero exit or a timeout is `failed` with no score;
* a **stale pose file** from an earlier run of the same ligand must never be read as this run's result
  (the builder caught this one; the regression test is `test_a_stale_pose_file_is_never_read_*`);
* nothing from the model reaches the command line: it is an argument list, cwd is our own directory, and
  the file paths are ones this package wrote;
* a partial batch reports requested / attempted / completed and why it stopped.
"""
from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from bioagents.config import Settings
from bioagents.docking.models import (
    DockingBox,
    DockingError,
    VinaUnavailableError,
    is_overclaim,
)
from bioagents.docking.prepare import prepare_ligand_detailed, prepare_receptor_detailed
from bioagents.docking.vina import (
    MAX_EXHAUSTIVENESS,
    MAX_SEED,
    SETTINGS_DEFAULTS,
    check_binary,
    dock,
    dock_many,
    heavy_atom_rmsd,
    out_file_for,
    parse_log_poses,
    parse_model_coordinates,
    parse_result_poses,
    redock_control,
    vina_arguments,
    vina_version,
    work_dir_for,
)
from bioagents.steplog.logger import StepLogger
from bioagents.steplog.sinks import MemorySink

from tests.docking import helpers as h

ASPIRIN = "CC(=O)Oc1ccccc1C(=O)O"
CAFFEINE = "Cn1cnc2c1c(=O)n(C)c(=O)n2C"
IBUPROFEN = "CC(C)Cc1ccc(cc1)C(C)C(=O)O"


@pytest.fixture
def box(receptor_file: Path) -> DockingBox:
    from bioagents.docking.box import box_from_ligand

    return box_from_ligand(receptor_file, h.LIGAND_RESNAME, padding_a=4.0)


@pytest.fixture
def receptor_pdbqt(tmp_path: Path, receptor_file: Path) -> Path:
    return prepare_receptor_detailed(receptor_file, tmp_path / "prep" / "receptor.pdbqt").path


@pytest.fixture
def ligand_pdbqt(tmp_path: Path) -> Path:
    return prepare_ligand_detailed(ASPIRIN, tmp_path / "prep" / "aspirin.pdbqt", seed=0).path


# ------------------------------------------------------------------ the binary is never downloaded


@pytest.mark.parametrize("value", [None, "", "   "])
def test_no_binary_refuses_with_installation_instructions(value: str | None) -> None:
    with pytest.raises(VinaUnavailableError) as excinfo:
        check_binary(value)
    message = str(excinfo.value)
    assert "nothing will download it for you" in message
    assert "a score with no engine is not a score" in message


def test_a_missing_or_non_executable_binary_refuses(tmp_path: Path) -> None:
    with pytest.raises(VinaUnavailableError, match="no file at"):
        check_binary(tmp_path / "absent")
    path = tmp_path / "not_executable"
    path.write_text("x", encoding="ascii")
    path.chmod(0o644)
    with pytest.raises(VinaUnavailableError, match="not executable"):
        check_binary(path)


def test_the_version_is_read_from_the_binary_and_cached(binary: Path) -> None:
    fake = h.FakeVina()
    assert vina_version(binary, runner=fake) == h.VINA_VERSION_LINE
    assert vina_version(binary, runner=fake) == h.VINA_VERSION_LINE
    assert fake.version_calls == 1  # one process per binary, not one per ligand


def test_a_binary_that_cannot_answer_version_refuses(binary: Path) -> None:
    def timing_out(args, **kwargs):
        raise subprocess.TimeoutExpired(args, 30.0)

    with pytest.raises(VinaUnavailableError, match="did not answer --version"):
        vina_version(binary, runner=timing_out)


def test_settings_defaults_are_the_contract_numbers() -> None:
    """Contract 16.8: every docking number lives in Settings, and these are its values."""
    assert SETTINGS_DEFAULTS.vina_exhaustiveness == 8
    assert SETTINGS_DEFAULTS.vina_seed == 0
    assert SETTINGS_DEFAULTS.vina_timeout_s == 300.0
    assert SETTINGS_DEFAULTS.vina_box_padding_a == 4.0
    assert SETTINGS_DEFAULTS.redock_rmsd_max_a == 2.0
    assert Settings().vina_binary is None  # absent until the owner installs it by hand


# ------------------------------------------------------------------ the command line


def test_vina_is_run_with_an_argument_list_in_our_own_directory(
    binary: Path, receptor_pdbqt: Path, ligand_pdbqt: Path, box: DockingBox
) -> None:
    fake = h.FakeVina()
    result = dock(
        binary, receptor_pdbqt, ligand_pdbqt, box,
        exhaustiveness=8, seed=0, timeout_s=300.0, runner=fake,
    )
    assert result.status == "ok"
    call = fake.dock_calls[0]
    assert call[0] == str(binary)
    assert "--scoring" not in call, "contract 16.10: the scoring function is never switched silently"
    assert fake.argument_value("--receptor") == str(receptor_pdbqt)
    assert fake.argument_value("--ligand") == str(ligand_pdbqt)
    assert fake.argument_value("--seed") == "0"
    assert fake.argument_value("--exhaustiveness") == "8"
    # The working directory is the per-ligand one this package made, never the process's cwd.
    assert fake.cwds[-1] == str(work_dir_for(ligand_pdbqt))
    assert fake.timeouts == [300.0]


def test_only_prepared_pdbqt_files_may_be_docked(
    binary: Path, receptor_pdbqt: Path, ligand_pdbqt: Path, box: DockingBox, tmp_path: Path
) -> None:
    """A path that is not a .pdbqt this package wrote is refused before the engine is started."""
    stray = tmp_path / "passwd"
    stray.write_text("root:x:0:0\n", encoding="ascii")
    fake = h.FakeVina()
    with pytest.raises(DockingError, match="must be a .pdbqt file"):
        dock(binary, stray, ligand_pdbqt, box, exhaustiveness=8, seed=0, timeout_s=10.0, runner=fake)
    with pytest.raises(DockingError, match="must be a .pdbqt file"):
        dock(binary, receptor_pdbqt, stray, box, exhaustiveness=8, seed=0, timeout_s=10.0, runner=fake)
    empty = tmp_path / "empty.pdbqt"
    empty.write_text("", encoding="ascii")
    with pytest.raises(DockingError, match="no prepared receptor"):
        dock(binary, empty, ligand_pdbqt, box, exhaustiveness=8, seed=0, timeout_s=10.0, runner=fake)
    assert fake.calls == []


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"exhaustiveness": 0}, "exhaustiveness must be"),
        ({"exhaustiveness": MAX_EXHAUSTIVENESS + 1}, "exhaustiveness must be"),
        ({"num_modes": 0}, "num_modes must be"),
        ({"num_modes": 21}, "num_modes must be"),
        ({"seed": -1}, "seed must be"),
        ({"seed": MAX_SEED + 1}, "seed must be"),
        ({"timeout_s": 0.0}, "timeout_s must be"),
        ({"timeout_s": -5.0}, "timeout_s must be"),
        ({"timeout_s": 90_000.0}, "timeout_s must be"),
        ({"cpu": 0}, "cpu must be"),
        ({"cpu": 65}, "cpu must be"),
    ],
)
def test_engine_arguments_are_validated_before_the_engine_starts(
    binary: Path, receptor_pdbqt: Path, ligand_pdbqt: Path, box: DockingBox, kwargs: dict, match: str
) -> None:
    fake = h.FakeVina()
    call = {"exhaustiveness": 8, "seed": 0, "timeout_s": 300.0, **kwargs}
    with pytest.raises(DockingError, match=match):
        dock(binary, receptor_pdbqt, ligand_pdbqt, box, runner=fake, **call)
    assert fake.calls == []


def test_a_box_bigger_than_the_limit_is_refused_at_the_engine_boundary(
    binary: Path, receptor_pdbqt: Path, ligand_pdbqt: Path
) -> None:
    """Even a hand-built box cannot get a blind whole-protein search past `dock`."""
    blind = DockingBox(
        center=(0.0, 0.0, 0.0), size=(60.0, 60.0, 60.0), origin="ligand",
        reference="hand-built", padding_a=4.0,
    )
    fake = h.FakeVina()
    with pytest.raises(DockingError, match="blind whole-protein search"):
        dock(binary, receptor_pdbqt, ligand_pdbqt, blind, exhaustiveness=8, seed=0, timeout_s=10.0, runner=fake)
    assert fake.calls == []


def test_a_non_finite_box_is_refused(binary: Path, receptor_pdbqt: Path, ligand_pdbqt: Path) -> None:
    nan_box = DockingBox(
        center=(float("nan"), 0.0, 0.0), size=(10.0, 10.0, 10.0), origin="ligand",
        reference="hand-built", padding_a=4.0,
    )
    with pytest.raises(DockingError, match="non-finite"):
        dock(
            binary, receptor_pdbqt, ligand_pdbqt, nan_box,
            exhaustiveness=8, seed=0, timeout_s=10.0, runner=h.FakeVina(),
        )


def test_the_argument_list_formats_the_box_to_three_decimals(box: DockingBox, binary: Path) -> None:
    args = vina_arguments(
        binary=binary, receptor=Path("r.pdbqt"), ligand=Path("l.pdbqt"), box=box,
        out=Path("o.pdbqt"), exhaustiveness=8, seed=0, num_modes=9, cpu=1,
    )
    assert args.count("--center_x") == 1
    assert float(args[args.index("--size_x") + 1]) == pytest.approx(box.size[0])
    assert all(isinstance(item, str) for item in args)


# ------------------------------------------------------------------ no score without poses


def test_a_successful_run_reports_poses_the_seed_and_the_engine(
    binary: Path, receptor_pdbqt: Path, ligand_pdbqt: Path, box: DockingBox
) -> None:
    fake = h.FakeVina(scores=(-9.1, -8.4, -7.9))
    result = dock(
        binary, receptor_pdbqt, ligand_pdbqt, box,
        exhaustiveness=8, seed=0, timeout_s=300.0, runner=fake, inchikey="KEY",
    )
    assert result.status == "ok"
    assert [pose.score_kcal_mol for pose in result.poses] == [-9.1, -8.4, -7.9]
    assert [pose.rank for pose in result.poses] == [1, 2, 3]
    assert result.best_score == -9.1
    assert result.seed == 0 and result.exhaustiveness == 8
    assert result.vina_version == h.VINA_VERSION_LINE
    assert result.evidence_tier == "computational_prediction"
    assert result.refusal_reasons == []


@pytest.mark.parametrize(
    "fake_kwargs",
    [
        {"returncode": 1, "stderr": "Parse error on line 3"},
        {"returncode": 127, "stderr": ""},
        {"timeout": True},
        {"write_out": False, "stdout": "no output table here"},
        {"scores": ()},
    ],
    ids=["exit-1", "exit-127", "timeout", "no-pose-file", "no-poses"],
)
def test_a_failed_run_has_no_score_and_says_why(
    binary: Path, receptor_pdbqt: Path, ligand_pdbqt: Path, box: DockingBox, fake_kwargs: dict
) -> None:
    """status `failed`, `best_score` None, no poses, and a reason: never a quietly low score."""
    fake = h.FakeVina(**fake_kwargs)
    result = dock(
        binary, receptor_pdbqt, ligand_pdbqt, box,
        exhaustiveness=8, seed=0, timeout_s=12.0, runner=fake,
    )
    assert result.status == "failed"
    assert result.best_score is None
    assert result.poses == []
    assert result.refusal_reasons, "a failure must say why"
    assert "not a low score" in result.wording
    assert "nothing was measured" in result.wording


def test_a_timeout_names_the_per_ligand_limit(
    binary: Path, receptor_pdbqt: Path, ligand_pdbqt: Path, box: DockingBox
) -> None:
    result = dock(
        binary, receptor_pdbqt, ligand_pdbqt, box,
        exhaustiveness=8, seed=0, timeout_s=7.5, runner=h.FakeVina(timeout=True),
    )
    assert result.status == "failed"
    assert "7.5s per-ligand timeout" in result.refusal_reasons[0]


def test_a_non_zero_exit_is_never_parsed_for_a_score(
    binary: Path, receptor_pdbqt: Path, ligand_pdbqt: Path, box: DockingBox
) -> None:
    """A crash that still printed a score table must not be mined for that score."""
    table = "-----+------------+----------+----------\n   1       -9.100      0.000      0.000\n"
    result = dock(
        binary, receptor_pdbqt, ligand_pdbqt, box,
        exhaustiveness=8, seed=0, timeout_s=10.0, runner=h.FakeVina(returncode=2, stdout=table),
    )
    assert result.status == "failed"
    assert result.best_score is None and result.poses == []
    # The table on its own does parse, which is exactly why the exit code has to gate it.
    assert parse_log_poses(table)[0].score_kcal_mol == -9.1


def test_an_unstartable_binary_refuses_rather_than_failing_quietly(
    binary: Path, receptor_pdbqt: Path, ligand_pdbqt: Path, box: DockingBox
) -> None:
    with pytest.raises(VinaUnavailableError, match="could not be started"):
        dock(
            binary, receptor_pdbqt, ligand_pdbqt, box,
            exhaustiveness=8, seed=0, timeout_s=10.0, runner=h.FakeVina(oserror=True),
        )


# ------------------------------------------------------------------ the stale pose file regression


def test_a_stale_pose_file_is_never_read_after_a_non_zero_exit(
    binary: Path, receptor_pdbqt: Path, ligand_pdbqt: Path, box: DockingBox
) -> None:
    """Regression: a pose file from an earlier run turned a failed search into a score."""
    first = dock(
        binary, receptor_pdbqt, ligand_pdbqt, box,
        exhaustiveness=8, seed=0, timeout_s=10.0, runner=h.FakeVina(scores=(-12.5,)),
    )
    assert first.best_score == -12.5
    out_file = out_file_for(ligand_pdbqt)
    assert out_file.is_file(), "the first run must really have left a pose file behind"

    second = dock(
        binary, receptor_pdbqt, ligand_pdbqt, box,
        exhaustiveness=8, seed=0, timeout_s=10.0,
        runner=h.FakeVina(returncode=1, stderr="search failed"),
    )
    assert second.status == "failed"
    assert second.best_score is None and second.poses == []
    assert not out_file.is_file(), "the stale pose file must be gone before the engine runs"


def test_a_stale_pose_file_is_never_read_after_a_silent_run(
    binary: Path, receptor_pdbqt: Path, ligand_pdbqt: Path, box: DockingBox
) -> None:
    """Same regression, the harder way: exit code 0 but nothing written and nothing printed."""
    dock(
        binary, receptor_pdbqt, ligand_pdbqt, box,
        exhaustiveness=8, seed=0, timeout_s=10.0, runner=h.FakeVina(scores=(-11.0,)),
    )
    assert out_file_for(ligand_pdbqt).is_file()
    second = dock(
        binary, receptor_pdbqt, ligand_pdbqt, box,
        exhaustiveness=8, seed=0, timeout_s=10.0, runner=h.FakeVina(write_out=False, stdout=""),
    )
    assert second.status == "failed"
    assert second.best_score is None and second.poses == []


def test_a_stale_pose_file_is_never_read_after_a_timeout(
    binary: Path, receptor_pdbqt: Path, ligand_pdbqt: Path, box: DockingBox
) -> None:
    dock(
        binary, receptor_pdbqt, ligand_pdbqt, box,
        exhaustiveness=8, seed=0, timeout_s=10.0, runner=h.FakeVina(scores=(-10.0,)),
    )
    second = dock(
        binary, receptor_pdbqt, ligand_pdbqt, box,
        exhaustiveness=8, seed=0, timeout_s=10.0, runner=h.FakeVina(timeout=True),
    )
    assert second.status == "failed" and second.best_score is None


# ------------------------------------------------------------------ parsing


def test_poses_come_from_the_output_file_in_vina_rank_order() -> None:
    text = (
        "MODEL 1\nREMARK VINA RESULT:   -9.100   0.000   0.000\nATOM      1  C1  UNL  1\nENDMDL\n"
        "MODEL 2\nREMARK VINA RESULT:   -8.400   1.230   2.340\nENDMDL\n"
    )
    poses = parse_result_poses(text)
    assert [(p.rank, p.score_kcal_mol, p.rmsd_lb, p.rmsd_ub) for p in poses] == [
        (1, -9.1, 0.0, 0.0), (2, -8.4, 1.23, 2.34)
    ]


def test_a_log_table_that_is_not_strictly_ranked_is_not_a_table() -> None:
    """Rows that do not run 1, 2, 3 are not Vina's table and must not become poses."""
    assert parse_log_poses("   7       -9.100      0.000      0.000\n") == []
    assert parse_log_poses("nothing here\n") == []


def test_model_coordinates_are_read_per_model() -> None:
    text = (
        "MODEL 1\nATOM      1  C1  UNL     1       1.000   2.000   3.000  1.00  0.00    +0.000 C\nENDMDL\n"
        "MODEL 2\nATOM      1  C1  UNL     1       4.000   5.000   6.000  1.00  0.00    +0.000 C\nENDMDL\n"
    )
    models = parse_model_coordinates(text)
    assert models == [[(1.0, 2.0, 3.0)], [(4.0, 5.0, 6.0)]]


def test_an_rmsd_between_different_atom_counts_is_refused(tmp_path: Path) -> None:
    """Two molecules that cannot be compared get no RMSD, rather than a number nobody can trust."""
    prep = prepare_ligand_detailed(ASPIRIN, tmp_path / "a.pdbqt", seed=0)
    with pytest.raises(DockingError, match="cannot be compared"):
        heavy_atom_rmsd(prep, [(0.0, 0.0, 0.0)])


def test_the_rmsd_is_the_shift_we_applied(tmp_path: Path) -> None:
    prep = prepare_ligand_detailed(ASPIRIN, tmp_path / "a.pdbqt", seed=0)
    shifted = [(x + 1.25, y, z) for x, y, z in prep.coordinates]
    assert heavy_atom_rmsd(prep, shifted) == pytest.approx(1.25)


# ------------------------------------------------------------------ the redocking control


def test_the_redocking_control_reports_the_rmsd_to_the_crystal_pose(
    binary: Path, receptor_file: Path, tmp_path: Path
) -> None:
    """Contract 18.44 item 2: a `RedockControl` (not a float), one docking per seed, seed and seed+1."""
    fake = h.FakeVina(rmsd_offset=0.75)
    control = redock_control(
        binary, receptor_file, h.LIGAND_RESNAME, dest_dir=tmp_path / "control", seed=7, runner=fake
    )
    assert control.rmsd_a == pytest.approx(0.75, abs=0.01)
    assert control.rmsds_a == pytest.approx([0.75, 0.75], abs=0.01)
    assert control.seeds == [7, 8]
    assert control.ligand == h.LIGAND_RESNAME
    assert (control.chain, control.seq_id, control.n_copies) == ("A", h.LIGAND_SEQ, 1)
    # Two dockings, one per seed, each in its own seed_<n>/ directory so the second never overwrites the first.
    assert fake.docked_ligands == [f"redock_{h.LIGAND_RESNAME}.pdbqt"] * 2
    ligand_dirs = [Path(fake.argument_value("--ligand", index=i)).parent.name for i in range(2)]
    assert ligand_dirs == ["seed_7", "seed_8"]
    assert [fake.argument_value("--seed", index=i) for i in range(2)] == ["7", "8"]


def test_a_redocking_control_that_produced_no_pose_refuses(
    binary: Path, receptor_file: Path, tmp_path: Path
) -> None:
    with pytest.raises(DockingError, match="not been shown to reproduce a known"):
        redock_control(
            binary, receptor_file, h.LIGAND_RESNAME, dest_dir=tmp_path / "control",
            runner=h.FakeVina(returncode=1, stderr="no pose"),
        )


# ------------------------------------------------------------------ a partial batch


def _preps(tmp_path: Path, smiles: list[str]) -> list:
    return [
        prepare_ligand_detailed(text, tmp_path / "libs" / f"lig{index}.pdbqt", seed=0)
        for index, text in enumerate(smiles)
    ]


def test_a_full_batch_is_ok_and_ranked_by_score(
    binary: Path, receptor_pdbqt: Path, box: DockingBox, tmp_path: Path
) -> None:
    preps = _preps(tmp_path, [ASPIRIN, CAFFEINE, IBUPROFEN])
    batch = dock_many(
        binary, receptor_pdbqt, preps, box,
        exhaustiveness=8, seed=0, timeout_s=10.0, total_budget_s=1_000.0, max_ligands=10,
        runner=h.FakeVina(scores=(-9.1,)),
    )
    assert batch.status == "ok"
    assert (batch.n_requested, batch.n_attempted, batch.n_completed, batch.n_failed) == (3, 3, 3, 0)
    assert batch.stopped_because is None
    assert "3 of 3 compounds were scored" in batch.wording
    for result in batch.results:
        assert "ranks it" in result.wording and "of 3 in this screen" in result.wording


def test_max_ligands_truncates_the_batch_and_says_so(
    binary: Path, receptor_pdbqt: Path, box: DockingBox, tmp_path: Path
) -> None:
    """A truncated screen can never look complete (contract 16.3)."""
    preps = _preps(tmp_path, [ASPIRIN, CAFFEINE, IBUPROFEN])
    fake = h.FakeVina(scores=(-9.1,))
    batch = dock_many(
        binary, receptor_pdbqt, preps, box,
        exhaustiveness=8, seed=0, timeout_s=10.0, total_budget_s=1_000.0, max_ligands=2, runner=fake,
    )
    assert batch.status == "partial"
    assert (batch.n_requested, batch.n_attempted, batch.n_completed) == (3, 2, 2)
    assert "only the first 2 of 3 compounds were attempted" in batch.stopped_because
    assert "2 of 3 compounds were scored" in batch.wording
    assert "1 were never attempted" in batch.wording
    assert "The compounds never attempted are not ranked." in batch.wording
    assert len(fake.dock_calls) == 2


def test_the_total_budget_stops_the_batch_and_reports_the_counts(
    binary: Path, receptor_pdbqt: Path, box: DockingBox, tmp_path: Path
) -> None:
    preps = _preps(tmp_path, [ASPIRIN, CAFFEINE, IBUPROFEN])
    readings = iter([0.0, 0.0, 500.0, 500.0, 500.0])

    def clock() -> float:
        return next(readings, 500.0)

    batch = dock_many(
        binary, receptor_pdbqt, preps, box,
        exhaustiveness=8, seed=0, timeout_s=10.0, total_budget_s=50.0, max_ligands=10,
        runner=h.FakeVina(scores=(-9.1,)), clock=clock,
    )
    assert batch.status == "partial"
    assert (batch.n_requested, batch.n_attempted, batch.n_completed) == (3, 1, 1)
    assert "total budget of 50s ran out after 1 of 3 compounds" in batch.stopped_because
    assert "2 were never attempted" in batch.wording


def test_a_batch_where_every_ligand_failed_reports_zero_completed(
    binary: Path, receptor_pdbqt: Path, box: DockingBox, tmp_path: Path
) -> None:
    preps = _preps(tmp_path, [ASPIRIN, CAFFEINE])
    batch = dock_many(
        binary, receptor_pdbqt, preps, box,
        exhaustiveness=8, seed=0, timeout_s=10.0, total_budget_s=1_000.0, max_ligands=10,
        runner=h.FakeVina(returncode=1, stderr="crashed"),
    )
    assert batch.status == "partial"
    assert (batch.n_attempted, batch.n_completed, batch.n_failed) == (2, 0, 2)
    assert "0 of 2 compounds were scored" in batch.wording
    assert all(result.best_score is None for result in batch.results)


def test_a_batch_refuses_a_nonsensical_budget(
    binary: Path, receptor_pdbqt: Path, box: DockingBox, tmp_path: Path
) -> None:
    preps = _preps(tmp_path, [ASPIRIN])
    for kwargs in ({"max_ligands": 0}, {"total_budget_s": 0.0}, {"total_budget_s": -1.0}):
        call = {"max_ligands": 10, "total_budget_s": 100.0, **kwargs}
        with pytest.raises(DockingError, match="must both be positive"):
            dock_many(
                binary, receptor_pdbqt, preps, box,
                exhaustiveness=8, seed=0, timeout_s=10.0, runner=h.FakeVina(), **call,
            )


def test_batch_wording_never_overclaims_even_when_the_engine_does(
    binary: Path, receptor_pdbqt: Path, box: DockingBox, tmp_path: Path
) -> None:
    """Engine text full of forbidden words must not crash the batch or become a claim (contract 16.10)."""
    preps = _preps(tmp_path, [ASPIRIN, CAFFEINE])
    fake = h.FakeVina(returncode=1, stderr="this compound will bind; it is potent and highly selective")
    batch = dock_many(
        binary, receptor_pdbqt, preps, box,
        exhaustiveness=8, seed=0, timeout_s=10.0, total_budget_s=100.0, max_ligands=10, runner=fake,
    )
    assert batch.status == "partial"
    assert is_overclaim(batch.wording) is None
    # The engine's own words travel in the reason, quoted, and never in a sentence we assert as ours.
    assert any("potent" in reason for result in batch.results for reason in result.refusal_reasons)


# ------------------------------------------------------------------ rule 6


def test_every_engine_run_is_logged_with_its_inputs_and_outcome(
    binary: Path, receptor_pdbqt: Path, ligand_pdbqt: Path, box: DockingBox
) -> None:
    sink = MemorySink()
    logger = StepLogger("run-engine-1", [sink])
    dock(
        binary, receptor_pdbqt, ligand_pdbqt, box,
        exhaustiveness=8, seed=0, timeout_s=300.0, runner=h.FakeVina(scores=(-9.1,)),
        step_logger=logger, inchikey="KEY",
    )
    record = next(r for r in sink.records if r.name == "vina_dock")
    assert record.run_id == "run-engine-1"
    assert record.kind == "tool"
    assert record.inputs["exhaustiveness"] == 8
    assert record.inputs["seed"] == 0
    assert record.inputs["timeout_s"] == 300.0
    assert record.inputs["box_size"] == list(box.size)
    assert record.inputs["engine"] == h.VINA_VERSION_LINE
    assert record.output == {"status": "ok", "best_score": -9.1, "poses": 1}
    assert isinstance(record.duration_ms, int) and record.duration_ms >= 0


def test_a_batch_logs_one_step_per_ligand_plus_its_own_summary(
    binary: Path, receptor_pdbqt: Path, box: DockingBox, tmp_path: Path
) -> None:
    sink = MemorySink()
    logger = StepLogger("run-engine-2", [sink])
    preps = _preps(tmp_path, [ASPIRIN, CAFFEINE])
    dock_many(
        binary, receptor_pdbqt, preps, box,
        exhaustiveness=8, seed=0, timeout_s=10.0, total_budget_s=100.0, max_ligands=10,
        runner=h.FakeVina(scores=(-9.1,)), step_logger=logger,
    )
    names = [record.name for record in sink.records]
    assert names.count("vina_dock") == 2
    assert names.count("vina_dock_many") == 1
    assert {record.run_id for record in sink.records} == {"run-engine-2"}
    assert [record.step_index for record in sink.records] == list(range(len(sink.records)))
    summary = next(r for r in sink.records if r.name == "vina_dock_many")
    assert summary.output == {"attempted": 2, "completed": 2, "stopped_because": None}
