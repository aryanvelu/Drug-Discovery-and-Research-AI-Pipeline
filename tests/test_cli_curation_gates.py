"""The piece 8.4 review fixes to CLI curation (docs/CONTRACT.md 18.42; commit 44abe7c).

What is pinned here, each with an accepted twin beside the refused case:

* agents 6 (`structure`) and 10 (`dock`) curate a finding only after its (HGNC id, UniProt accession) pair
  verifies through `verify_gene_protein_pair`, checked on the canonical accession (P10636-8 -> P10636), once
  per distinct pair. A refused or proteinless finding is dropped, printed with its reason and logged as a
  `guard:gene_protein_pair` step; a check that cannot run (service down, client cannot be built) curates
  nothing at all. Dock without `--uniprot-id` names no protein, so nothing it scores is curated;
* only a run whose final status is ok (`ok`, `not_found`, `uninformative`) is curated; any other status logs
  a skipped `guard:curate` step and records `skipped (status X)` -- for the CLI and for gene_profile;
* `runs.output["curation"]` reads "interrupted" until curation finishes, so a Ctrl-C during curation leaves
  the row `error` + "interrupted"; and every label the row can carry is pinned;
* the curate step opens the connection inside itself, so a database that cannot be reached is a logged
  `guard:curate` step with an error and the label `failed`;
* gene_profile's `main` hands the curator its identity client, so an unregistered gene can be registered.

The fakes are `tests/test_cli_recording.py`'s: recording `create_run` / `finish_run` / `PostgresSink` /
`curate` / `verify_gene_protein_pair`, dummy clients and a fake agent. No LLM, network, database or key.
"""
from __future__ import annotations

import argparse
import uuid
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

import bioagents.steplog as steplog
from bioagents import cli
from bioagents.agents.claims import Finding
from bioagents.agents.curator import VerifiedGene
from tests.agents.gene_registry_fakes import hgnc_for
from tests.test_cli import _settings, _subparsers
from tests.test_cli_recording import (  # noqa: F401 - `rec` is a fixture, used by name
    APOE,
    APOE_DOC,
    APOE_UNIPROT,
    EXPECTED_RUN_STATUS,
    FAKE_DSN,
    FAKE_PASSWORD,
    FINDING_SUBCOMMANDS,
    PAIR_CHECKED,
    REPORT_MODELS,
    FakeConn,
    Recorder,
    _agent,
    _finding,
    _identity_calls_with_no_curate,
    _run,
    _statuses,
    rec,
)

MAPT = "HGNC:6893"
MAPT_UNIPROT = "P10636"
MAPT_ISOFORM = "P10636-8"  # an isoform: checked under its canonical entry
PAIR_SUBCOMMANDS = sorted(PAIR_CHECKED)
NOT_PAIR_CHECKED = sorted(set(FINDING_SUBCOMMANDS) - PAIR_CHECKED)


def _steps(rec: Recorder, kind: str, name: str) -> list[Any]:
    return [r for r in rec.sinks[-1].records if (r.kind, r.name) == (kind, name)]


def _output(rec: Recorder) -> dict[str, Any]:
    (_, _, output) = rec.finished[-1]
    assert output is not None
    return output


def _protein_agent(subcommand: str, uniprot_id: str, hgnc_id: str, n: int = 2) -> Any:
    """Agent 6's findings name `uniprot_id` in their payload; agent 10's name none (it is `--uniprot-id`)."""
    payload_protein = uniprot_id if subcommand == "structure" else None
    return _agent(subcommand, make_findings=lambda run_id: [
        _finding(run_id, i, hgnc_id=hgnc_id, uniprot_id=payload_protein) for i in range(n)])


# ------------------------------------------------------------ which subcommands check the pair (enumerated)


@pytest.mark.parametrize("subcommand", FINDING_SUBCOMMANDS)
def test_exactly_the_pair_checked_subcommands_drop_proteinless_findings(subcommand: str, rec: Recorder,
                                                                         monkeypatch: pytest.MonkeyPatch,
                                                                         tmp_path: Path, capsys: Any) -> None:
    """Runs every finding subcommand with findings naming no protein. Agents 6 and 10 drop them all (their pair
    cannot be checked); every other agent curates them untouched and never asks for a pair check. This is what
    keeps `PAIR_CHECKED` honest in both directions."""
    code = _run(subcommand, _agent(subcommand, uniprot_id=None, n_findings=2), rec, monkeypatch, tmp_path,
                uniprot_id=None)
    out = capsys.readouterr().out
    assert code == 0
    assert rec.pair_calls == []  # nothing to verify: no finding names a protein
    if subcommand in PAIR_CHECKED:
        assert rec.curate_calls == []
        assert len(_steps(rec, "guard", "gene_protein_pair")) == 2
        assert "the finding names no protein, so its gene/protein pair cannot be checked" in out
        assert _output(rec)["curation"] == "skipped (no finding passed the gene/protein pair check)"
    else:
        assert len(rec.curate_calls) == 1 and len(rec.curate_calls[0]) == 2
        assert _steps(rec, "guard", "gene_protein_pair") == []
        assert _steps(rec, "tool", "verify_gene_protein_pair") == []
        assert "pair_dropped" not in _output(rec)["curation"]  # the key is only the pair-checked agents'


# ---------------------------------------------------------------- verified pair (twin) vs refused pair


@pytest.mark.parametrize("subcommand", PAIR_SUBCOMMANDS)
def test_an_isoform_pair_that_verifies_is_curated_on_its_canonical_accession(subcommand: str, rec: Recorder,
                                                                             monkeypatch: pytest.MonkeyPatch,
                                                                             tmp_path: Path, capsys: Any) -> None:
    rec.registered = {APOE, MAPT}
    agent = _protein_agent(subcommand, MAPT_ISOFORM, MAPT)
    code = _run(subcommand, agent, rec, monkeypatch, tmp_path, uniprot_id=MAPT_ISOFORM)
    out = capsys.readouterr().out

    assert code == 0
    assert rec.pair_calls == [(MAPT, MAPT_UNIPROT)], "the isoform suffix must be stripped, and asked once"
    assert rec.curate_calls == [list(agent.report.findings)]
    (verify,) = _steps(rec, "tool", "verify_gene_protein_pair")
    assert verify.inputs == {"hgnc_id": MAPT, "uniprot_id": MAPT_UNIPROT}
    assert verify.output["ok"] is True and verify.output["status"] == "verified"
    assert _steps(rec, "guard", "gene_protein_pair") == []
    assert "dropped" not in out
    names = [(r.kind, r.name) for r in rec.sinks[-1].records]
    assert names.index(("tool", "verify_gene_protein_pair")) < names.index(("guard", "curate"))
    curation = _output(rec)["curation"]
    assert curation["accepted"] == 2 and curation["pair_dropped"] == 0


@pytest.mark.parametrize("subcommand", PAIR_SUBCOMMANDS)
def test_a_refused_pair_is_dropped_printed_logged_and_never_curated(subcommand: str, rec: Recorder,
                                                                    monkeypatch: pytest.MonkeyPatch,
                                                                    tmp_path: Path, capsys: Any) -> None:
    """The typo case: APOE's accession filed under MAPT. Both findings go, with the services' reason."""
    rec.registered = {APOE, MAPT}
    rec.pair_reasons[(MAPT, APOE_UNIPROT)] = "gene_disagrees"
    code = _run(subcommand, _protein_agent(subcommand, APOE_UNIPROT, MAPT), rec, monkeypatch, tmp_path,
                uniprot_id=APOE_UNIPROT)
    out = capsys.readouterr().out

    assert code == 0  # the agent's result stands; only the write-back is refused
    assert rec.curate_calls == []
    assert rec.pair_calls == [(MAPT, APOE_UNIPROT)]  # one distinct pair, one check
    assert "gene/protein pair check: 2 finding(s) dropped, not curated" in out
    reason = f"gene/protein pair refused (gene_disagrees): HGNC and UniProt disagree about {MAPT} / {APOE_UNIPROT}"
    assert out.count(f"dropped [other] {MAPT} / {APOE_UNIPROT}: {reason}") == 2
    dropped = _steps(rec, "guard", "gene_protein_pair")
    assert len(dropped) == 2
    for step in dropped:
        assert step.inputs == {"hgnc_id": MAPT, "uniprot_id": APOE_UNIPROT, "kind": "other"}
        assert step.output == {"outcome": "dropped", "reason": reason}
    assert _steps(rec, "guard", "curate") == []
    assert "curation (agent 4): skipped, no finding passed the gene/protein pair check" in out
    assert rec.finished[-1][1] == "ok"
    assert _output(rec)["curation"] == "skipped (no finding passed the gene/protein pair check)"


@pytest.mark.parametrize("subcommand", PAIR_SUBCOMMANDS)
def test_an_id_the_check_rejects_as_malformed_is_dropped_not_read_as_unavailable(
        subcommand: str, rec: Recorder, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: Any) -> None:
    """`verify_gene_protein_pair` raises ValueError for an id that is not an id: the pair is refused."""
    rec.pair_error = ValueError("not a UniProt accession")
    code = _run(subcommand, _agent(subcommand, n_findings=1), rec, monkeypatch, tmp_path)
    out = capsys.readouterr().out
    assert code == 0
    assert rec.curate_calls == []
    assert f"the pair {APOE} / {APOE_UNIPROT} is not checkable: not a UniProt accession" in out
    (verify,) = _steps(rec, "tool", "verify_gene_protein_pair")
    assert verify.output == {"status": "invalid", "ok": False}
    assert _output(rec)["curation"] == "skipped (no finding passed the gene/protein pair check)"


# ------------------------------------------------------------------- the check cannot run: fail closed


@pytest.mark.parametrize("failure", ["service_unavailable", "verify_raises", "identity_factory_raises"])
@pytest.mark.parametrize("subcommand", PAIR_SUBCOMMANDS)
def test_an_unavailable_pair_check_curates_nothing(subcommand: str, failure: str, rec: Recorder,
                                                   monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: Any,
                                                   caplog: Any) -> None:
    if failure == "service_unavailable":
        rec.pair_reasons[(APOE, APOE_UNIPROT)] = "unavailable"
    elif failure == "verify_raises":
        rec.pair_error = RuntimeError(f"UniProt down behind {FAKE_DSN}")
    else:
        baseline = _identity_calls_with_no_curate(subcommand, rec, monkeypatch, tmp_path)
        capsys.readouterr()
        rec.identity_error = RuntimeError(f"cannot build client for {FAKE_DSN}")
        rec.identity_error_from_call = baseline + 1  # only the build the pair check asks for fails
    code = _run(subcommand, _agent(subcommand, n_findings=2), rec, monkeypatch, tmp_path)
    captured = capsys.readouterr()

    assert code == 0
    assert rec.curate_calls == []
    assert "nothing is curated without a verified pair, 2 finding(s) not filed" in captured.out
    assert _steps(rec, "guard", "curate") == []
    assert _steps(rec, "guard", "gene_protein_pair") == []  # nothing was refused; nothing was checked
    assert rec.finished[-1][1] == "ok"
    assert _output(rec)["curation"] == "skipped (gene/protein pair unchecked)"
    assert FAKE_PASSWORD not in captured.out + captured.err + caplog.text
    if failure == "verify_raises":
        (verify,) = _steps(rec, "tool", "verify_gene_protein_pair")
        assert verify.output == {"status": "unavailable", "error": "RuntimeError"}
    if failure == "identity_factory_raises":
        assert rec.pair_calls == []
        assert "the identity client could not be built (RuntimeError)" in captured.out


def test_one_unavailable_pair_stops_the_whole_batch_even_after_another_verified(
        rec: Recorder, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: Any) -> None:
    """Fail closed for the batch: an already-verified pair does not get its findings curated on its own."""
    rec.registered = {APOE, MAPT}
    rec.pair_reasons[(MAPT, MAPT_UNIPROT)] = "unavailable"
    agent = _agent("structure", make_findings=lambda run_id: [
        _finding(run_id, 0, uniprot_id=APOE_UNIPROT), _finding(run_id, 1, hgnc_id=MAPT, uniprot_id=MAPT_UNIPROT)])
    code = _run("structure", agent, rec, monkeypatch, tmp_path)
    out = capsys.readouterr().out
    assert code == 0
    assert rec.pair_calls == [(APOE, APOE_UNIPROT), (MAPT, MAPT_UNIPROT)]
    assert rec.curate_calls == []
    assert f"the pair {MAPT} / {MAPT_UNIPROT} could not be checked" in out
    assert _output(rec)["curation"] == "skipped (gene/protein pair unchecked)"


# ------------------------------------------------------------------------ dock with / without --uniprot-id


def test_dock_with_uniprot_id_is_curated(rec: Recorder, monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
                                         capsys: Any) -> None:
    agent = _agent("dock", n_findings=2)
    code = _run("dock", agent, rec, monkeypatch, tmp_path, uniprot_id=APOE_UNIPROT)
    capsys.readouterr()
    assert code == 0
    assert rec.pair_calls == [(APOE, APOE_UNIPROT)]
    assert rec.curate_calls == [list(agent.report.findings)]


def test_dock_without_uniprot_id_curates_no_score(rec: Recorder, monkeypatch: pytest.MonkeyPatch,
                                                  tmp_path: Path, capsys: Any) -> None:
    code = _run("dock", _agent("dock", n_findings=3), rec, monkeypatch, tmp_path, uniprot_id=None)
    out = capsys.readouterr().out
    assert code == 0
    assert rec.pair_calls == []
    assert rec.curate_calls == []
    assert out.count(f"dropped [other] {APOE} / no protein named: the finding names no protein") == 3
    assert len(_steps(rec, "guard", "gene_protein_pair")) == 3
    assert all(s.inputs["uniprot_id"] is None for s in _steps(rec, "guard", "gene_protein_pair"))
    assert _output(rec)["curation"] == "skipped (no finding passed the gene/protein pair check)"


# ----------------------------------------------------------------------------- mixed findings, one batch


def test_mixed_findings_only_the_passing_ones_are_curated_and_each_pair_is_checked_once(
        rec: Recorder, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: Any) -> None:
    rec.registered = {APOE, MAPT}
    rec.pair_reasons[(MAPT, APOE_UNIPROT)] = "hgnc_disagrees"

    def findings(run_id: str) -> list[Finding]:
        return [
            _finding(run_id, 0, hgnc_id=MAPT, uniprot_id=MAPT_UNIPROT),   # verified
            _finding(run_id, 1, hgnc_id=MAPT, uniprot_id=MAPT_ISOFORM),   # same pair as 0: no second check
            _finding(run_id, 2, hgnc_id=MAPT, uniprot_id=APOE_UNIPROT),   # refused
            _finding(run_id, 3, hgnc_id=MAPT, uniprot_id=None),           # names no protein
            _finding(run_id, 4, hgnc_id=APOE, uniprot_id=APOE_UNIPROT),   # verified
            _finding(run_id, 5, hgnc_id=MAPT, uniprot_id=" p10636 "),     # same pair as 0 after cleaning
        ]

    agent = _agent("structure", make_findings=findings)
    code = _run("structure", agent, rec, monkeypatch, tmp_path)
    out = capsys.readouterr().out

    assert code == 0
    assert sorted(rec.pair_calls) == sorted([(MAPT, MAPT_UNIPROT), (MAPT, APOE_UNIPROT), (APOE, APOE_UNIPROT)])
    assert len(rec.pair_calls) == 3, "each distinct pair is verified exactly once"
    report = agent.report.findings
    assert rec.curate_calls == [[report[0], report[1], report[4], report[5]]]
    assert "gene/protein pair check: 2 finding(s) dropped, not curated" in out
    assert f"dropped [other] {MAPT} / {APOE_UNIPROT}: gene/protein pair refused (hgnc_disagrees)" in out
    assert f"dropped [other] {MAPT} / no protein named" in out
    assert len(_steps(rec, "guard", "gene_protein_pair")) == 2
    assert len(_steps(rec, "tool", "verify_gene_protein_pair")) == 3
    curation = _output(rec)["curation"]
    assert curation["accepted"] == 4 and curation["pair_dropped"] == 2
    (curate_step,) = _steps(rec, "guard", "curate")
    assert curate_step.inputs == {"findings": 4}  # the dropped ones never reach the curator


# ------------------------------------------------------------------------------------------- help text


def _help_of(subcommand: str, dest: str) -> str:
    (action,) = [a for a in _subparsers()[subcommand]._actions if a.dest == dest]  # noqa: SLF001
    return " ".join((action.help or "").split())


@pytest.mark.parametrize("subcommand", PAIR_SUBCOMMANDS)
def test_hgnc_id_help_mentions_the_pair_check(subcommand: str) -> None:
    text = _help_of(subcommand, "hgnc_id")
    assert "HGNC and UniProt" in text, text
    assert "if the check cannot run" in text and "nothing is curated" in text, text


def test_dock_uniprot_id_help_says_no_score_is_curated_without_it() -> None:
    text = _help_of("dock", "uniprot_id")
    assert "without it no score is curated" in text, text


# ------------------------------------------------------------------ Ctrl-C during curation: "interrupted"


@pytest.mark.parametrize("subcommand", FINDING_SUBCOMMANDS)
def test_ctrl_c_inside_curate_finishes_the_row_error_and_interrupted(subcommand: str, rec: Recorder,
                                                                     monkeypatch: pytest.MonkeyPatch,
                                                                     tmp_path: Path, capsys: Any) -> None:
    rec.curate_error = KeyboardInterrupt()
    with pytest.raises(KeyboardInterrupt):
        _run(subcommand, _agent(subcommand, n_findings=2), rec, monkeypatch, tmp_path)
    capsys.readouterr()
    assert len(rec.curate_calls) == 1  # it was interrupted inside the curator
    assert len(rec.finished) == 1
    (run_id, status, output) = rec.finished[0]
    assert run_id == rec.created[0]["run_id"]
    assert status == "error", "some findings may be committed and others not: the run did not finish ok"
    assert output["curation"] == "interrupted"
    assert output["status"] == "ok"  # the agent's own status is still recorded
    assert rec.sinks[0].closed >= 1
    (curate_step,) = _steps(rec, "guard", "curate")
    assert curate_step.error is not None and curate_step.error.startswith("KeyboardInterrupt")


@pytest.mark.parametrize("subcommand", FINDING_SUBCOMMANDS)
def test_a_normal_run_replaces_interrupted_with_the_summary(subcommand: str, rec: Recorder,
                                                            monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
                                                            capsys: Any) -> None:
    _run(subcommand, _agent(subcommand, n_findings=2), rec, monkeypatch, tmp_path)
    capsys.readouterr()
    (_, status, output) = rec.finished[0]
    assert status == "ok"
    assert isinstance(output["curation"], dict) and output["curation"]["accepted"] == 2


def test_ctrl_c_during_the_pair_check_also_finishes_error_and_interrupted(
        rec: Recorder, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: Any) -> None:
    rec.pair_error = KeyboardInterrupt()
    with pytest.raises(KeyboardInterrupt):
        _run("structure", _agent("structure", n_findings=1), rec, monkeypatch, tmp_path)
    capsys.readouterr()
    assert rec.curate_calls == []
    (_, status, output) = rec.finished[0]
    assert (status, output["curation"]) == ("error", "interrupted")


# ------------------------------------------------------------------------ the status gate: only ok curates


def _status_cases() -> list[Any]:
    return [pytest.param(sub, status, id=f"{sub}-{status}")
            for sub in FINDING_SUBCOMMANDS for status in _statuses(REPORT_MODELS[sub])]


@pytest.mark.parametrize(("subcommand", "status"), _status_cases())
def test_only_a_run_whose_final_status_is_ok_is_curated(subcommand: str, status: str, rec: Recorder,
                                                        monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
                                                        capsys: Any) -> None:
    """ok / not_found / uninformative (final status ok) are curated -- the accepted twin; error, refused,
    unsupported and max_steps are not, and say so in a logged step and in the runs row."""
    final = EXPECTED_RUN_STATUS[status]
    code = _run(subcommand, _agent(subcommand, status, n_findings=2), rec, monkeypatch, tmp_path)
    out = capsys.readouterr().out
    (_, run_status, output) = rec.finished[0]
    assert run_status == final
    assert (code == 0) == (final == "ok")
    if final == "ok":
        assert len(rec.curate_calls) == 1
        assert isinstance(output["curation"], dict) and output["curation"]["accepted"] == 2
        (curate_step,) = _steps(rec, "guard", "curate")
        assert curate_step.output["accepted"] == 2
    else:
        assert rec.curate_calls == []
        assert rec.pair_calls == []
        (curate_step,) = _steps(rec, "guard", "curate")
        assert curate_step.output == {"outcome": "skipped", "reason": f"the run ended {final}, not ok"}
        assert curate_step.error is None
        assert f"skipped, the run ended {final} (only an ok run is curated); 2 finding(s) not filed" in out
        assert output["curation"] == f"skipped (status {final})"


def test_the_status_cases_cover_both_sides_of_the_gate() -> None:
    finals = {EXPECTED_RUN_STATUS[status] for _, status in (p.values for p in _status_cases())}
    assert {"ok", "error", "refused", "max_steps"} <= finals, finals


def _profile_args(no_curate: bool = False) -> argparse.Namespace:
    return argparse.Namespace(no_curate=no_curate)


def _profile(n: int) -> Any:
    return SimpleNamespace(findings=[_finding(str(uuid.uuid4()), i) for i in range(n)])


@pytest.mark.parametrize("run_status", ["ok", "error", "refused", "max_steps"])
def test_gene_profile_curates_only_an_ok_run(run_status: str, rec: Recorder, capsys: Any) -> None:
    from bioagents.agents.gene_profile import _curate_profile

    sink = steplog.MemorySink()
    logger = steplog.StepLogger(str(uuid.uuid4()), [sink])
    profile = _profile(3)
    outcome = _curate_profile(_profile_args(), True, rec.conn_factory, None, profile, logger,
                              run_status=run_status)
    out = capsys.readouterr().out
    (step,) = [r for r in sink.records if (r.kind, r.name) == ("guard", "curate")]
    if run_status == "ok":
        assert outcome == {"accepted": 3, "rejected": [], "edges": 0, "chunks": 3}
        assert rec.curate_calls == [profile.findings]
        assert step.output["accepted"] == 3
    else:
        assert outcome == f"skipped (status {run_status})"
        assert rec.curate_calls == []
        assert step.output == {"outcome": "skipped", "reason": f"the run ended {run_status}, not ok"}
        assert f"skipped, the run ended {run_status} (only an ok run is curated); 3 finding(s) not filed" in out


def _profile_outcome(rec: Recorder, *, no_curate: bool = False, recorded: bool = True, run_status: str = "ok",
                     n: int = 1) -> Any:
    from bioagents.agents.gene_profile import _curate_profile

    logger = steplog.StepLogger(str(uuid.uuid4()), [steplog.MemorySink()])
    return _curate_profile(_profile_args(no_curate), recorded, rec.conn_factory, None, _profile(n), logger,
                           run_status=run_status)


def test_gene_profile_curation_outcome_labels(rec: Recorder, capsys: Any) -> None:
    """Every value `_curate_profile` can hand to `runs.output["curation"]` (it returns cli._curate_report's)."""
    assert _profile_outcome(rec, n=0) is None
    assert _profile_outcome(rec, no_curate=True) == "skipped (--no-curate)"
    assert _profile_outcome(rec, run_status="error") == "skipped (status error)"
    assert _profile_outcome(rec, recorded=False) == "skipped (no run row)"
    assert rec.curate_calls == []  # none of the above reached the curator
    assert _profile_outcome(rec) == {"accepted": 1, "rejected": [], "edges": 0, "chunks": 1}
    rec.curate_rejects_all = True
    assert _profile_outcome(rec, n=2) == {"accepted": 0, "rejected": ["unknown gene: HGNC:0"] * 2,
                                          "edges": 0, "chunks": 0}
    rec.curate_error = RuntimeError(f"boom {FAKE_DSN}")
    assert _profile_outcome(rec) == "failed"
    out = capsys.readouterr().out
    assert FAKE_PASSWORD not in out


def test_gene_profile_label_order_matches_the_cli(rec: Recorder, capsys: Any) -> None:
    """--no-curate wins over a bad status, a bad status over a missing run row (the CLI's own order)."""
    assert _profile_outcome(rec, no_curate=True, run_status="error", recorded=False) == "skipped (--no-curate)"
    assert _profile_outcome(rec, run_status="max_steps", recorded=False) == "skipped (status max_steps)"
    assert rec.curate_calls == []
    capsys.readouterr()


def test_gene_profile_returns_what_cli_curate_report_returns(rec: Recorder, monkeypatch: pytest.MonkeyPatch,
                                                             capsys: Any) -> None:
    """One code path (18.45): the profile's outcome IS cli._curate_report's, with --json kept off stdout's way."""
    from bioagents.agents.gene_profile import _curate_profile

    seen: list[tuple[Any, Any]] = []
    sentinel = object()

    def fake_report(args: Any, conn_factory: Any, embedder: Any, result: Any, run_id: Any, step_logger: Any,
                    identity_http: Any = None, *, run_status: str = "ok", protein_of: Any = None) -> Any:
        seen.append((args, run_id))
        return sentinel

    monkeypatch.setattr(cli, "_curate_report", fake_report)
    logger = steplog.StepLogger(str(uuid.uuid4()), [steplog.MemorySink()])
    assert _curate_profile(_profile_args(), True, rec.conn_factory, None, _profile(1), logger) is sentinel
    assert _curate_profile(_profile_args(), False, rec.conn_factory, None, _profile(1), logger) is sentinel
    (args_recorded, run_id_recorded), (_, run_id_unrecorded) = seen
    assert args_recorded.json is None and args_recorded.no_curate is False
    assert run_id_recorded == logger.run_id and run_id_unrecorded is None
    capsys.readouterr()


def test_gene_profile_passes_the_identity_client_to_curation(rec: Recorder, capsys: Any) -> None:
    """An unregistered gene is offered to the curator from HGNC, as the CLI does (18.43.4)."""
    from bioagents.agents.gene_profile import _curate_profile

    rec.registered = set()
    built: list[int] = []

    def identity_http() -> Any:
        built.append(1)
        return hgnc_for(APOE_DOC)

    logger = steplog.StepLogger(str(uuid.uuid4()), [steplog.MemorySink()])
    _curate_profile(_profile_args(), True, rec.conn_factory, None, _profile(2), logger, identity_http=identity_http)
    capsys.readouterr()
    assert built == [1]
    (genes,) = [kw["genes"] for kw in rec.curate_kwargs]
    assert isinstance(genes[APOE], VerifiedGene) and genes[APOE].source == "hgnc"


# ------------------------------------------------------------------------- gene_profile's main, end to end


def _wire_gene_profile(rec: Recorder, monkeypatch: pytest.MonkeyPatch, profile_status: str,
                       n_findings: int) -> SimpleNamespace:
    import bioagents.agents.gene_profile as gene_profile
    import bioagents.config as config
    import bioagents.db as db
    import bioagents.retrieval as retrieval

    clients = SimpleNamespace(identity_http=hgnc_for(APOE_DOC))
    monkeypatch.setattr(config, "load_settings", lambda *a, **k: _settings())
    monkeypatch.setattr(db, "connect", lambda *a, **k: rec.conn_factory())
    monkeypatch.setattr(retrieval, "make_embedder", lambda *a, **k: None)
    monkeypatch.setattr(gene_profile, "make_profile_clients", lambda *a, **k: clients)
    monkeypatch.setattr(gene_profile, "format_profile", lambda profile: "")

    def build(*args: Any, logger: Any, **kwargs: Any) -> Any:
        return SimpleNamespace(status=profile_status, narrative_status="ok", gaps=[],
                               findings=[_finding(logger.run_id, i) for i in range(n_findings)])

    monkeypatch.setattr(gene_profile, "build_gene_profile", build)
    return clients


def test_gene_profile_main_records_the_summary_and_registers_through_hgnc(
        rec: Recorder, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: Any) -> None:
    from bioagents.agents.gene_profile import main

    rec.registered = set()  # so curation must ask HGNC through main's identity client
    _wire_gene_profile(rec, monkeypatch, "ok", 2)
    code = main(["APOE", "--cache-dir", str(tmp_path)])
    capsys.readouterr()
    assert code == 0
    (genes,) = [kw["genes"] for kw in rec.curate_kwargs]
    assert isinstance(genes[APOE], VerifiedGene), "main did not hand its identity client to the curator"
    (_, status, output) = rec.finished[0]
    assert status == "ok"
    assert output["curation"]["accepted"] == 2


def test_gene_profile_main_ctrl_c_inside_curate_finishes_error_and_interrupted(
        rec: Recorder, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: Any) -> None:
    from bioagents.agents.gene_profile import main

    _wire_gene_profile(rec, monkeypatch, "ok", 2)
    rec.curate_error = KeyboardInterrupt()
    with pytest.raises(KeyboardInterrupt):
        main(["APOE", "--cache-dir", str(tmp_path)])
    capsys.readouterr()
    (_, status, output) = rec.finished[0]
    assert (status, output["curation"]) == ("error", "interrupted")


def test_gene_profile_main_does_not_curate_a_failed_profile(rec: Recorder, monkeypatch: pytest.MonkeyPatch,
                                                            tmp_path: Path, capsys: Any) -> None:
    from bioagents.agents.gene_profile import main

    _wire_gene_profile(rec, monkeypatch, "error", 2)
    code = main(["APOE", "--cache-dir", str(tmp_path)])
    capsys.readouterr()
    assert code == 1
    assert rec.curate_calls == []
    (_, status, output) = rec.finished[0]
    assert (status, output["curation"]) == ("error", "skipped (status error)")


def test_gene_profile_main_without_findings_records_no_curation_key(rec: Recorder,
                                                                    monkeypatch: pytest.MonkeyPatch,
                                                                    tmp_path: Path, capsys: Any) -> None:
    from bioagents.agents.gene_profile import main

    _wire_gene_profile(rec, monkeypatch, "ok", 0)
    main(["APOE", "--cache-dir", str(tmp_path)])
    capsys.readouterr()
    (_, status, output) = rec.finished[0]
    assert status == "ok" and "curation" not in output


# ------------------------------------------------------- the connection opens inside the guard:curate step


class _ConnFailsOnceArmed:
    """A connection factory that fails exactly once after the agent ran, i.e. when curation opens it."""

    def __init__(self, rec: Recorder) -> None:
        self.rec, self.armed = rec, False

    def __call__(self) -> Any:
        if self.armed:
            self.armed = False
            raise RuntimeError(f'connection failed: "{FAKE_DSN}"')
        return FakeConn(self.rec.registered, None)


@pytest.mark.parametrize("subcommand", FINDING_SUBCOMMANDS)
def test_a_connection_failure_inside_curation_is_a_logged_step_and_failed(subcommand: str, rec: Recorder,
                                                                          monkeypatch: pytest.MonkeyPatch,
                                                                          tmp_path: Path, capsys: Any,
                                                                          caplog: Any) -> None:
    factory = _ConnFailsOnceArmed(rec)
    rec.make_conn = factory
    protein = APOE_UNIPROT if subcommand == "structure" else None

    def findings(run_id: str) -> list[Finding]:
        factory.armed = True  # the run row is open; the next connection is curation's
        return [_finding(run_id, i, uniprot_id=protein) for i in range(2)]

    code = _run(subcommand, _agent(subcommand, make_findings=findings), rec, monkeypatch, tmp_path)
    captured = capsys.readouterr()

    assert code == 0
    assert rec.curate_calls == []
    (curate_step,) = _steps(rec, "guard", "curate")
    assert curate_step.inputs == {"findings": 2}
    assert curate_step.error is not None and curate_step.error.startswith("RuntimeError")
    assert FAKE_PASSWORD not in curate_step.error
    assert "curation (agent 4): failed; 2 finding(s) not filed" in captured.out
    assert FAKE_PASSWORD not in captured.out + captured.err + caplog.text
    (_, status, output) = rec.finished[0]
    assert status == "ok" and output["curation"] == "failed"


def test_curate_findings_logs_a_connection_failure_on_its_own_step() -> None:
    """Directly: `curate_findings` returns None, and the step it wrote carries the (redacted) error."""
    sink = steplog.MemorySink()
    logger = steplog.StepLogger(str(uuid.uuid4()), [sink])
    asked: list[int] = []

    def conn_factory() -> Any:
        raise RuntimeError(f'connection failed: "{FAKE_DSN}"')

    def identity_http() -> Any:
        asked.append(1)
        return None

    assert cli.curate_findings(conn_factory, None, [_finding(str(uuid.uuid4()), 0)], logger,
                               identity_http=identity_http) is None
    (step,) = sink.records
    assert (step.kind, step.name, step.inputs) == ("guard", "curate", {"findings": 1})
    assert step.error is not None and step.error.startswith("RuntimeError") and FAKE_PASSWORD not in step.error
    assert step.output is None
    assert asked == []  # no identity lookups without a connection


# ------------------------------------------------------------------------------- every runs.output label


LABEL_CASES = [
    pytest.param("pathways", "summary", id="summary-no-pair-key"),
    pytest.param("structure", "summary", id="summary-with-pair-dropped"),
    pytest.param("pathways", "no_curate", id="no-curate"),
    pytest.param("pathways", "status_error", id="status-error"),
    pytest.param("structure", "pair_unchecked", id="pair-unchecked"),
    pytest.param("dock", "no_finding_passed", id="no-finding-passed"),
    pytest.param("pathways", "failed", id="failed"),
    pytest.param("pathways", "no_findings", id="absent-when-no-findings"),
    pytest.param("trials", "no_findings_field", id="absent-for-an-agent-without-findings"),
]


@pytest.mark.parametrize(("subcommand", "case"), LABEL_CASES)
def test_every_curation_label_the_runs_row_can_carry(subcommand: str, case: str, rec: Recorder,
                                                     monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
                                                     capsys: Any) -> None:
    status, n, after, uniprot = "ok", 2, (), APOE_UNIPROT
    if case == "no_curate":
        after = ("--no-curate",)
    elif case == "status_error":
        status = "error"
    elif case == "pair_unchecked":
        rec.pair_reasons[(APOE, APOE_UNIPROT)] = "unavailable"
    elif case == "no_finding_passed":
        uniprot = None
    elif case == "failed":
        rec.curate_error = RuntimeError("boom")
    elif case == "no_findings":
        n = 0
    _run(subcommand, _agent(subcommand, status, n_findings=n), rec, monkeypatch, tmp_path, after=after,
         uniprot_id=uniprot)
    capsys.readouterr()
    output = _output(rec)
    expected: Any = {
        "no_curate": "skipped (--no-curate)",
        "status_error": "skipped (status error)",
        "pair_unchecked": "skipped (gene/protein pair unchecked)",
        "no_finding_passed": "skipped (no finding passed the gene/protein pair check)",
        "failed": "failed",
    }.get(case)
    if case in ("no_findings", "no_findings_field"):
        assert "curation" not in output, output
    elif case == "summary":
        keys = {"accepted", "rejected", "edges", "chunks"} | ({"pair_dropped"} if subcommand in PAIR_CHECKED else set())
        assert set(output["curation"]) == keys
    else:
        assert output["curation"] == expected
    assert output.get("curation") != "interrupted"  # a finished run never keeps the placeholder


def test_the_no_run_row_label(rec: Recorder, capsys: Any) -> None:
    """A run with no row has nothing to finish, so the label is read off `_curate_report` itself."""
    report = SimpleNamespace(findings=[_finding(str(uuid.uuid4()), 0)])
    logger = steplog.StepLogger(str(uuid.uuid4()), [steplog.MemorySink()])
    args = argparse.Namespace(json=False, no_curate=False)
    assert cli._curate_report(args, rec.conn_factory, None, report, None, logger) == "skipped (no run row)"
    assert "skipped, this run has no database row; 1 finding(s) not filed" in capsys.readouterr().out
    assert rec.curate_calls == []
    # the accepted twin: the same report with a run id is curated
    assert cli._curate_report(args, rec.conn_factory, None, report, str(uuid.uuid4()), logger)["accepted"] == 1


def test_no_identity_client_means_the_pair_is_unchecked(rec: Recorder, capsys: Any) -> None:
    """`_curate_report` with a `protein_of` but no identity factory fails closed, never skips the check."""
    report = SimpleNamespace(findings=[_finding(str(uuid.uuid4()), 0, uniprot_id=APOE_UNIPROT)])
    logger = steplog.StepLogger(str(uuid.uuid4()), [steplog.MemorySink()])
    args = argparse.Namespace(json=True, no_curate=False)
    label = cli._curate_report(args, rec.conn_factory, None, report, str(uuid.uuid4()), logger,
                               protein_of=cli.structure_finding_protein)
    assert label == "skipped (gene/protein pair unchecked)"
    assert "no identity client was given" in capsys.readouterr().err
    assert rec.curate_calls == [] and rec.pair_calls == []


@pytest.mark.parametrize(("payload", "expected"), [
    ({"uniprot_id": "P10636-8"}, "P10636-8"),
    ({"uniprot_id": "  "}, None),
    ({"uniprot_id": 5}, None),
    ({}, None),
])
def test_structure_finding_protein_reads_only_a_non_blank_string(payload: dict[str, Any],
                                                                 expected: str | None) -> None:
    assert cli.structure_finding_protein(SimpleNamespace(payload=payload)) == expected
    assert cli.structure_finding_protein(SimpleNamespace(payload=None)) is None
