"""The CLI records every run and hands findings to the curator (docs/CONTRACT.md 18.42.1-2, piece 8.4).

What is pinned here, for every agent subcommand, enumerated off the real parser (tests/test_cli.py's helpers):

* a `runs` row is created through `create_run` before the agent starts, the agent's logger carries that UUID
  (so its findings carry it), its steps reach a `PostgresSink`, and `finish_run` is ALWAYS called with the
  status the report maps to -- including when the agent raises;
* findings are curated by default inside a logged `guard:curate` step, and `--no-curate` skips that and says
  how many findings were not filed;
* the exit code is the agent's own status: curation rejections and a curator crash never change it, and an
  accepted curation never turns a failed run into a success;
* a database that cannot record the run leaves the agent running, says so on stderr without the DSN, and
  curates nothing;
* `--json` keeps stdout exactly the model dump; curation lines go to stderr.

`create_run`, `finish_run`, `PostgresSink` and `curate` are replaced by recording fakes, every client the
subcommand builds is a dummy, and the agent entry point is a fake. No LLM, network, database or key.
"""
from __future__ import annotations

import argparse
import importlib
import json
import uuid
from pathlib import Path
from typing import Any

import pytest

import bioagents.agents.curator as curator_module
import bioagents.steplog as steplog
from bioagents import cli
from bioagents.agents.claims import Finding, Provenance
from bioagents.agents.curator import CurationResult
from tests.test_cli import (
    AGENT_SUBCOMMANDS,
    REPORT_MODELS,
    _argv_for,
    _build_report,
    _deps,
    _Dummy,
    _imports_of,
    _statuses,
    _subparsers,
)

FAKE_PASSWORD = "not-a-real-password-8x4"  # noqa: S105 - an obviously fake value; no real secret is read
FAKE_DSN = f"postgresql://postgres:{FAKE_PASSWORD}@127.0.0.1:5432/bioagents"
APOE = "HGNC:613"

#: Subcommands whose report carries `findings` (agents 5-13), read off the report models, not listed by hand.
FINDING_SUBCOMMANDS = sorted(name for name, model in REPORT_MODELS.items() if "findings" in model.model_fields)

#: The runs table's final status for each report status. Hand-written on purpose: this is the mapping the
#: test asserts, so it must not be read off `cli`. An unknown status raises KeyError, so a new status in a
#: report model fails loudly here rather than being skipped.
EXPECTED_RUN_STATUS = {
    "ok": "ok", "not_found": "ok", "uninformative": "ok",
    "refused": "refused", "unsupported": "refused",
    "max_steps": "max_steps",
    "error": "error",
}


# --------------------------------------------------------------------------------------------- the fakes


class FakeConn:
    def __init__(self) -> None:
        self.closed = False

    def close(self) -> None:
        self.closed = True


class Recorder:
    """Everything the CLI did with the database side, in order."""

    def __init__(self) -> None:
        self.created: list[dict[str, Any]] = []
        self.finished: list[tuple[str, str, dict[str, Any] | None]] = []
        self.curate_calls: list[list[Finding]] = []
        self.sinks: list[FakePostgresSink] = []
        self.connections: list[FakeConn] = []
        self.create_error: BaseException | None = None
        self.finish_error: BaseException | None = None
        self.curate_error: BaseException | None = None
        self.curate_rejects_all = False
        self.curate_accepts_all = True
        self.conn_error: BaseException | None = None

    # conn factory
    def conn_factory(self) -> FakeConn:
        if self.conn_error is not None:
            raise self.conn_error
        conn = FakeConn()
        self.connections.append(conn)
        return conn

    # steplog.create_run / finish_run
    def create_run(self, conn: Any, agent: str, model: str, config: dict[str, Any], input: dict[str, Any]) -> str:  # noqa: A002
        if self.create_error is not None:
            raise self.create_error
        run_id = str(uuid.uuid4())
        self.created.append({"run_id": run_id, "agent": agent, "model": model, "config": config, "input": input})
        return run_id

    def finish_run(self, conn: Any, run_id: str, status: str, output: dict[str, Any] | None) -> None:
        self.finished.append((run_id, status, output))
        if self.finish_error is not None:
            raise self.finish_error

    # curator.curate
    def curate(self, conn: Any, embedder: Any, findings: list[Finding], **kwargs: Any) -> CurationResult:
        self.curate_calls.append(list(findings))
        if self.curate_error is not None:
            raise self.curate_error
        if self.curate_rejects_all:
            return CurationResult(accepted=[], rejected=[(f, "unknown gene: HGNC:0") for f in findings],
                                  edges=0, chunks=0)
        return CurationResult(accepted=list(range(1, len(findings) + 1)), rejected=[], edges=0,
                              chunks=len(findings))


class FakePostgresSink:
    """Replaces `PostgresSink`: keeps the records it was given and whether it was closed."""

    recorder: Recorder

    def __init__(self, conn_factory: Any) -> None:
        self.conn_factory = conn_factory
        self.records: list[Any] = []
        self.closed = 0
        type(self).recorder.sinks.append(self)

    def write(self, record: Any) -> None:
        self.records.append(record)

    def close(self) -> None:
        self.closed += 1


class FakeAgent:
    """An agent entry point: logs one step, returns a report whose findings carry the logger's run id."""

    def __init__(self, model: type, status: str, *, n_findings: int = 2, raises: BaseException | None = None) -> None:
        self.model, self.status, self.n_findings, self.raises = model, status, n_findings, raises
        self.calls = 0
        self.logger: Any = None
        self.report: Any = None

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        self.calls += 1
        self.logger = kwargs.get("logger")
        if self.logger is not None:
            self.logger.log("tool", "fake_tool", {"x": 1}, output={"ok": True}, duration_ms=3)
        if self.raises is not None:
            raise self.raises
        run_id = self.logger.run_id if self.logger is not None else "no-logger"
        overrides: dict[str, Any] = {}
        if "findings" in self.model.model_fields:
            overrides["findings"] = [_finding(run_id, i) for i in range(self.n_findings)]
        self.report = _build_report(self.model, self.status, **overrides)
        return self.report


def _finding(run_id: str, i: int) -> Finding:
    return Finding(
        hgnc_id=APOE, kind="other", evidence_tier="database", statement=f"Fake database fact number {i}.",
        payload={"i": i}, source_agent="fake-agent", run_id=run_id,
        provenance=Provenance(source="fake", tool_version="0", parameters={}, timestamp="2026-11-07T00:00:00Z"),
    )


@pytest.fixture
def rec(monkeypatch: pytest.MonkeyPatch) -> Recorder:
    recorder = Recorder()
    monkeypatch.setattr(steplog, "create_run", recorder.create_run)
    monkeypatch.setattr(steplog, "finish_run", recorder.finish_run)
    FakePostgresSink.recorder = recorder
    monkeypatch.setattr(steplog, "PostgresSink", FakePostgresSink)
    monkeypatch.setattr(curator_module, "curate", recorder.curate)
    return recorder


def _wire(subcommand: str, agent: FakeAgent, rec: Recorder, monkeypatch: pytest.MonkeyPatch) -> None:
    for helper in ("_llm", "_embedder", "_session", "_identity_http", "_genomics_http", "_structure_http",
                   "_http_cache"):
        monkeypatch.setattr(cli, helper, _Dummy())
    monkeypatch.setattr(cli, "_conn_factory", lambda settings: rec.conn_factory)
    func = _subparsers()[subcommand].get_default("func")
    for module_name, name in _imports_of(func):
        if not module_name.startswith("bioagents.agents."):
            monkeypatch.setattr(importlib.import_module(module_name), name, _Dummy())
    agent_module, agent_name = AGENT_SUBCOMMANDS[subcommand]
    monkeypatch.setattr(importlib.import_module(agent_module), agent_name, agent)


def _run(subcommand: str, agent: FakeAgent, rec: Recorder, monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
         *, before: tuple[str, ...] = (), after: tuple[str, ...] = ()) -> int:
    _wire(subcommand, agent, rec, monkeypatch)
    argv = [*before, *_argv_for(subcommand), *after]
    args = cli.build_parser().parse_args(argv)
    return args.func(args, _deps(tmp_path))


def _agent(subcommand: str, status: str = "ok", **kw: Any) -> FakeAgent:
    return FakeAgent(REPORT_MODELS[subcommand], status, **kw)


# --------------------------------------------------------------------------------- enumeration sanity


def test_the_finding_subcommands_are_agents_5_to_13() -> None:
    """Agents 1 (ask) and 14 (trials) emit no findings by design; every other agent subcommand does."""
    assert set(FINDING_SUBCOMMANDS) == set(AGENT_SUBCOMMANDS) - {"ask", "trials"}, FINDING_SUBCOMMANDS
    assert len(FINDING_SUBCOMMANDS) == 9


def test_no_curate_is_offered_exactly_where_there_are_findings() -> None:
    def has_no_curate(parser: argparse.ArgumentParser) -> bool:
        return any("--no-curate" in action.option_strings for action in parser._actions)  # noqa: SLF001

    offered = {name for name, parser in _subparsers().items() if has_no_curate(parser)}
    assert offered == set(FINDING_SUBCOMMANDS)


def test_every_report_status_has_an_expected_run_status() -> None:
    emitted = {status for model in REPORT_MODELS.values() for status in _statuses(model)}
    assert emitted <= set(EXPECTED_RUN_STATUS), emitted - set(EXPECTED_RUN_STATUS)


# ---------------------------------------------------------------------------------- a run is a real run


@pytest.mark.parametrize("subcommand", sorted(set(AGENT_SUBCOMMANDS) - {"ask"}))
def test_a_run_row_is_created_and_the_agent_logs_under_its_uuid(subcommand: str, rec: Recorder,
                                                                 monkeypatch: pytest.MonkeyPatch,
                                                                 tmp_path: Path, capsys: Any) -> None:
    agent = _agent(subcommand)
    code = _run(subcommand, agent, rec, monkeypatch, tmp_path)
    capsys.readouterr()

    assert agent.calls == 1
    assert code == 0
    assert len(rec.created) == 1
    created = rec.created[0]
    run_id = created["run_id"]
    assert str(uuid.UUID(run_id)) == run_id
    assert created["agent"] == subcommand
    assert created["config"] == {"entry": "cli"}
    assert agent.logger.run_id == run_id, "the agent's logger is not on the created run"
    # its steps went to a Postgres sink on that run, and the sink was closed
    (sink,) = rec.sinks
    assert [r.name for r in sink.records][:1] == ["fake_tool"]
    assert all(r.run_id == run_id for r in sink.records)
    assert sink.closed >= 1
    # the row was finished, once, on that id
    assert [(r, s) for r, s, _ in rec.finished] == [(run_id, "ok")]
    # every connection the CLI opened, it closed
    assert rec.connections and all(c.closed for c in rec.connections)


@pytest.mark.parametrize("subcommand", FINDING_SUBCOMMANDS)
def test_findings_are_curated_by_default_and_carry_the_run_id(subcommand: str, rec: Recorder,
                                                              monkeypatch: pytest.MonkeyPatch,
                                                              tmp_path: Path, capsys: Any) -> None:
    agent = _agent(subcommand, n_findings=2)
    code = _run(subcommand, agent, rec, monkeypatch, tmp_path)
    out = capsys.readouterr().out

    run_id = rec.created[0]["run_id"]
    assert code == 0
    assert len(rec.curate_calls) == 1
    curated = rec.curate_calls[0]
    assert curated == list(agent.report.findings)
    assert [f.run_id for f in curated] == [run_id, run_id]
    assert "curation (agent 4): 2 accepted, 0 rejected" in out
    # the curation happened inside a logged guard:curate step on the run
    steps = [(r.kind, r.name) for r in rec.sinks[0].records]
    assert ("guard", "curate") in steps
    curate_step = next(r for r in rec.sinks[0].records if r.name == "curate")
    assert curate_step.inputs == {"findings": 2}
    assert curate_step.output["accepted"] == 2
    # and the runs row records the curation summary
    (_, status, output) = rec.finished[0]
    assert status == "ok"
    assert output["curation"]["accepted"] == 2


@pytest.mark.parametrize("subcommand", FINDING_SUBCOMMANDS)
def test_no_curate_skips_the_curator_and_says_how_many_were_not_filed(subcommand: str, rec: Recorder,
                                                                      monkeypatch: pytest.MonkeyPatch,
                                                                      tmp_path: Path, capsys: Any) -> None:
    agent = _agent(subcommand, n_findings=3)
    code = _run(subcommand, agent, rec, monkeypatch, tmp_path, after=("--no-curate",))
    out = capsys.readouterr().out

    assert code == 0
    assert rec.curate_calls == []
    assert "skipped by --no-curate; 3 finding(s) not filed" in out
    assert len(rec.created) == 1 and len(rec.finished) == 1  # still a recorded run
    assert "curate" not in [r.name for r in rec.sinks[0].records]


@pytest.mark.parametrize("subcommand", FINDING_SUBCOMMANDS)
def test_a_report_with_no_findings_does_not_call_the_curator(subcommand: str, rec: Recorder,
                                                             monkeypatch: pytest.MonkeyPatch,
                                                             tmp_path: Path, capsys: Any) -> None:
    code = _run(subcommand, _agent(subcommand, n_findings=0), rec, monkeypatch, tmp_path)
    out = capsys.readouterr().out
    assert code == 0
    assert rec.curate_calls == []
    assert "carries no findings" in out


def test_trials_is_recorded_but_never_curated(rec: Recorder, monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
                                              capsys: Any) -> None:
    code = _run("trials", _agent("trials"), rec, monkeypatch, tmp_path)
    out = capsys.readouterr().out
    assert code == 0
    assert len(rec.created) == 1 and len(rec.finished) == 1
    assert rec.curate_calls == []
    assert "curation" not in out


# ------------------------------------------------------------------- the exit code is the agent's alone


@pytest.mark.parametrize("subcommand", FINDING_SUBCOMMANDS)
def test_curation_rejections_do_not_change_a_successful_exit(subcommand: str, rec: Recorder,
                                                             monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
                                                             capsys: Any) -> None:
    rec.curate_rejects_all = True
    code = _run(subcommand, _agent(subcommand, n_findings=2), rec, monkeypatch, tmp_path)
    out = capsys.readouterr().out
    assert code == 0
    assert "0 accepted, 2 rejected" in out
    assert "unknown gene: HGNC:0" in out  # each rejection's reason is printed
    assert rec.finished[0][1] == "ok"


@pytest.mark.parametrize("subcommand", FINDING_SUBCOMMANDS)
def test_a_curator_crash_does_not_change_the_exit_or_the_run_status(subcommand: str, rec: Recorder,
                                                                    monkeypatch: pytest.MonkeyPatch,
                                                                    tmp_path: Path, capsys: Any) -> None:
    rec.curate_error = RuntimeError(f"curator exploded on {FAKE_DSN}")
    code = _run(subcommand, _agent(subcommand, n_findings=2), rec, monkeypatch, tmp_path)
    captured = capsys.readouterr()
    assert code == 0
    assert "curation (agent 4): failed; 2 finding(s) not filed" in captured.out
    assert FAKE_PASSWORD not in captured.out + captured.err
    assert rec.finished[0][1] == "ok"
    curate_step = next(r for r in rec.sinks[0].records if r.name == "curate")
    assert curate_step.error is not None and curate_step.error.startswith("RuntimeError")
    assert FAKE_PASSWORD not in curate_step.error, "the step log kept the password from the curator's error"


@pytest.mark.parametrize("subcommand", FINDING_SUBCOMMANDS)
def test_a_failed_agent_stays_failed_when_curation_accepts(subcommand: str, rec: Recorder,
                                                           monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
                                                           capsys: Any) -> None:
    code = _run(subcommand, _agent(subcommand, "error", n_findings=1), rec, monkeypatch, tmp_path)
    out = capsys.readouterr().out
    assert "1 accepted, 0 rejected" in out
    assert code != 0
    assert rec.finished[0][1] == "error"


@pytest.mark.parametrize("subcommand", sorted(set(AGENT_SUBCOMMANDS) - {"ask"}))
def test_finish_run_gets_the_mapped_status_for_every_status(subcommand: str, rec: Recorder,
                                                            monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
                                                            capsys: Any) -> None:
    model = REPORT_MODELS[subcommand]
    for status in _statuses(model):
        before = len(rec.finished)
        code = _run(subcommand, _agent(subcommand, status, n_findings=0), rec, monkeypatch, tmp_path)
        capsys.readouterr()
        assert len(rec.finished) == before + 1
        run_id, run_status, output = rec.finished[-1]
        assert run_id == rec.created[-1]["run_id"]
        assert run_status == EXPECTED_RUN_STATUS[status], (subcommand, status, run_status)
        assert output["status"] == status
        assert (code == 0) == (EXPECTED_RUN_STATUS[status] == "ok")


@pytest.mark.parametrize("subcommand", sorted(set(AGENT_SUBCOMMANDS) - {"ask"}))
def test_an_agent_that_raises_still_finishes_the_run_as_error(subcommand: str, rec: Recorder,
                                                              monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
                                                              capsys: Any) -> None:
    agent = _agent(subcommand, raises=RuntimeError("agent blew up"))
    with pytest.raises(RuntimeError, match="agent blew up"):
        _run(subcommand, agent, rec, monkeypatch, tmp_path)
    capsys.readouterr()
    assert [(r, s) for r, s, _ in rec.finished] == [(rec.created[0]["run_id"], "error")]
    assert rec.sinks[0].closed >= 1
    assert rec.curate_calls == []


@pytest.mark.parametrize("subcommand", sorted(set(AGENT_SUBCOMMANDS) - {"ask"}))
def test_ctrl_c_in_the_agent_still_finishes_the_run_as_error(subcommand: str, rec: Recorder,
                                                             monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
                                                             capsys: Any) -> None:
    agent = _agent(subcommand, raises=KeyboardInterrupt())
    with pytest.raises(KeyboardInterrupt):
        _run(subcommand, agent, rec, monkeypatch, tmp_path)
    capsys.readouterr()
    assert [s for _, s, _ in rec.finished] == ["error"]


def test_a_finish_run_failure_is_reported_without_the_dsn_and_keeps_the_exit(rec: Recorder,
                                                                              monkeypatch: pytest.MonkeyPatch,
                                                                              tmp_path: Path, capsys: Any,
                                                                              caplog: Any) -> None:
    rec.finish_error = RuntimeError(f"update failed on {FAKE_DSN}")
    code = _run("pathways", _agent("pathways"), rec, monkeypatch, tmp_path)
    captured = capsys.readouterr()
    assert code == 0
    assert "could not be finished (RuntimeError)" in captured.err
    assert FAKE_PASSWORD not in captured.out + captured.err + caplog.text


# ------------------------------------------------------------------- the database cannot record the run


@pytest.mark.parametrize("failure", ["create_run", "connect"])
@pytest.mark.parametrize("subcommand", FINDING_SUBCOMMANDS)
def test_an_unrecorded_run_still_runs_and_curates_nothing(subcommand: str, failure: str, rec: Recorder,
                                                          monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
                                                          capsys: Any, caplog: Any) -> None:
    error = RuntimeError(f'connection failed: "{FAKE_DSN}"')
    if failure == "create_run":
        rec.create_error = error
    else:
        rec.conn_error = error
    agent = _agent(subcommand, n_findings=2)
    code = _run(subcommand, agent, rec, monkeypatch, tmp_path)
    captured = capsys.readouterr()

    assert agent.calls == 1
    assert code == 0
    assert "could not be recorded in the database (RuntimeError)" in captured.err
    assert "will not be curated" in captured.err
    assert FAKE_PASSWORD not in captured.out + captured.err + caplog.text
    assert "postgresql://" not in captured.err
    assert rec.curate_calls == []
    assert "skipped, this run has no database row; 2 finding(s) not filed" in captured.out
    assert rec.finished == []      # there is no row to finish
    assert rec.sinks == []         # and no Postgres sink on a run that does not exist
    uuid.UUID(agent.logger.run_id)  # the logger still has a well-formed id


# ------------------------------------------------------------------------------------------------ --json


@pytest.mark.parametrize("subcommand", FINDING_SUBCOMMANDS)
def test_json_stdout_is_exactly_the_dump_and_curation_goes_to_stderr(subcommand: str, rec: Recorder,
                                                                     monkeypatch: pytest.MonkeyPatch,
                                                                     tmp_path: Path, capsys: Any) -> None:
    agent = _agent(subcommand, n_findings=2)
    _run(subcommand, agent, rec, monkeypatch, tmp_path, before=("--json",))
    captured = capsys.readouterr()
    assert json.loads(captured.out) == agent.report.model_dump(mode="json")
    assert "curation (agent 4): 2 accepted, 0 rejected" in captured.err
    assert "curation" not in captured.out


@pytest.mark.parametrize("subcommand", FINDING_SUBCOMMANDS)
def test_json_stdout_stays_clean_when_curation_is_skipped_or_fails(subcommand: str, rec: Recorder,
                                                                   monkeypatch: pytest.MonkeyPatch,
                                                                   tmp_path: Path, capsys: Any) -> None:
    agent = _agent(subcommand, n_findings=1)
    _run(subcommand, agent, rec, monkeypatch, tmp_path, before=("--json",), after=("--no-curate",))
    captured = capsys.readouterr()
    assert json.loads(captured.out) == agent.report.model_dump(mode="json")
    assert "skipped by --no-curate" in captured.err

    rec.curate_error = RuntimeError("boom")
    agent = _agent(subcommand, n_findings=1)
    _run(subcommand, agent, rec, monkeypatch, tmp_path, before=("--json",))
    captured = capsys.readouterr()
    assert json.loads(captured.out) == agent.report.model_dump(mode="json")
    assert "failed; 1 finding(s) not filed" in captured.err


def test_log_file_still_gets_the_steps_beside_postgres(rec: Recorder, monkeypatch: pytest.MonkeyPatch,
                                                      tmp_path: Path, capsys: Any) -> None:
    log_file = tmp_path / "steps.jsonl"
    _run("variant", _agent("variant", n_findings=1), rec, monkeypatch, tmp_path,
         before=("--log-file", str(log_file)))
    capsys.readouterr()
    lines = [json.loads(line) for line in log_file.read_text(encoding="utf-8").splitlines()]
    run_id = rec.created[0]["run_id"]
    assert [line["name"] for line in lines] == [r.name for r in rec.sinks[0].records]
    assert {line["run_id"] for line in lines} == {run_id}
    assert "curate" in [line["name"] for line in lines]


# ------------------------------------------------------------------------------------------------- ask


def test_asks_logger_carries_a_postgres_sink_and_it_is_closed(rec: Recorder, monkeypatch: pytest.MonkeyPatch,
                                                             tmp_path: Path, capsys: Any) -> None:
    agent = FakeAgent(REPORT_MODELS["ask"], _statuses(REPORT_MODELS["ask"])[0])
    _run("ask", agent, rec, monkeypatch, tmp_path)
    capsys.readouterr()
    assert agent.calls == 1
    sinks = agent.logger._sinks  # noqa: SLF001 - the property under test is which sinks the logger has
    postgres = [s for s in sinks if isinstance(s, FakePostgresSink)]
    assert len(postgres) == 1, sinks
    assert postgres[0].conn_factory == rec.conn_factory  # bound methods compare equal, not identical
    assert postgres[0].closed >= 1
    uuid.UUID(agent.logger.run_id)
    # the pipeline makes and finishes its own run (12.6), so the CLI does neither for ask
    assert rec.created == [] and rec.finished == []


def test_ask_closes_its_postgres_sink_even_when_the_pipeline_raises(rec: Recorder,
                                                                   monkeypatch: pytest.MonkeyPatch,
                                                                   tmp_path: Path) -> None:
    agent = FakeAgent(REPORT_MODELS["ask"], "error", raises=RuntimeError("pipeline blew up"))
    with pytest.raises(RuntimeError):
        _run("ask", agent, rec, monkeypatch, tmp_path)
    assert rec.sinks and all(s.closed >= 1 for s in rec.sinks)


# ------------------------------------------------------------------------------------------- help text


def _help_of(subcommand: str, dest: str) -> str:
    parser = _subparsers()[subcommand]
    (action,) = [a for a in parser._actions if a.dest == dest]  # noqa: SLF001
    return action.help or ""


@pytest.mark.parametrize("subcommand", sorted(
    name for name, parser in _subparsers().items()
    if any(a.dest == "hgnc_id" for a in parser._actions)  # noqa: SLF001
))
def test_hgnc_id_help_does_not_claim_findings_bypass_the_curator(subcommand: str) -> None:
    text = _help_of(subcommand, "hgnc_id")
    assert text, f"{subcommand} --hgnc-id has no help text"
    assert "needed only to write dossier findings" not in text
    lowered = text.lower()
    assert "write" not in lowered or "curat" in lowered, text
    # it says what happens without it: nothing is filed or curated
    assert "without it" in lowered or "only with" in lowered, text


# --------------------------------------------------------------------------- gene_profile's own caller


def _profile_args(no_curate: bool) -> argparse.Namespace:
    return argparse.Namespace(no_curate=no_curate)


class _Profile:
    def __init__(self, n: int) -> None:
        self.findings = [_finding(str(uuid.uuid4()), i) for i in range(n)]


def test_gene_profile_no_curate_skips_and_counts(rec: Recorder, capsys: Any) -> None:
    from bioagents.agents.gene_profile import _curate_profile

    logger = steplog.StepLogger(str(uuid.uuid4()), [steplog.MemorySink()])
    assert _curate_profile(_profile_args(True), True, rec.conn_factory, None, _Profile(4), logger) is None
    assert "skipped by --no-curate; 4 finding(s) not filed" in capsys.readouterr().out
    assert rec.curate_calls == []


def test_gene_profile_unrecorded_run_curates_nothing(rec: Recorder, capsys: Any) -> None:
    from bioagents.agents.gene_profile import _curate_profile

    logger = steplog.StepLogger(str(uuid.uuid4()), [steplog.MemorySink()])
    assert _curate_profile(_profile_args(False), False, rec.conn_factory, None, _Profile(2), logger) is None
    assert "no database row; 2 finding(s) not filed" in capsys.readouterr().out
    assert rec.curate_calls == []


def test_gene_profile_recorded_run_is_curated_in_a_guard_step(rec: Recorder, capsys: Any) -> None:
    from bioagents.agents.gene_profile import _curate_profile

    sink = steplog.MemorySink()
    logger = steplog.StepLogger(str(uuid.uuid4()), [sink])
    profile = _Profile(2)
    result = _curate_profile(_profile_args(False), True, rec.conn_factory, None, profile, logger)
    assert result is not None and len(result.accepted) == 2
    assert rec.curate_calls == [profile.findings]
    assert [(r.kind, r.name) for r in sink.records] == [("guard", "curate")]
    assert "2 accepted, 0 rejected" in capsys.readouterr().out


def test_gene_profile_curator_crash_is_reported_not_raised(rec: Recorder, capsys: Any) -> None:
    from bioagents.agents.gene_profile import _curate_profile

    rec.curate_error = RuntimeError(f"boom {FAKE_DSN}")
    logger = steplog.StepLogger(str(uuid.uuid4()), [steplog.MemorySink()])
    assert _curate_profile(_profile_args(False), True, rec.conn_factory, None, _Profile(1), logger) is None
    out = capsys.readouterr().out
    assert "failed; 1 finding(s) not filed" in out
    assert FAKE_PASSWORD not in out
