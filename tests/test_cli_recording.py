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
* `--json` keeps stdout exactly the model dump; curation lines go to stderr;
* only a run whose final status is ok is curated (piece 8.4 review fix): a failed agent is not curated at all.

`create_run`, `finish_run`, `PostgresSink`, `curate` and `verify_gene_protein_pair` are replaced by recording
fakes, every client the subcommand builds is a dummy, and the agent entry point is a fake. No LLM, network,
database or key. Agents 6 (`structure`) and 10 (`dock`) curate only after their (HGNC id, UniProt accession)
pair verifies, so their fake findings name a protein (`payload["uniprot_id"]`, or `--uniprot-id` for dock)
and the pair-check fake verifies by default; `tests/test_cli_curation_gates.py` tests the check itself.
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
import bioagents.genomics.ids as ids_module
import bioagents.steplog as steplog
from bioagents import cli
from bioagents.agents.claims import Finding, Provenance
from bioagents.agents.curator import CurationResult, VerifiedGene
from bioagents.genomics.ids import PairCheck
from bioagents.retrieval.embedder import FakeEmbedder
from tests.agents.gene_registry_fakes import GeneRegistryConn, GeneRegistryDB, hgnc_for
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
APOE_UNIPROT = "P02649"  # HGNC's own accession for APOE (genomics/ids.py docstring, verified live)
REAL_CURATE = curator_module.curate  # kept before the `rec` fixture swaps in the recording fake

#: Subcommands that verify each finding's (HGNC id, UniProt accession) pair before curating (18.42 review
#: fix): agent 6 reads the accession off each finding's payload, agent 10 off `--uniprot-id`. Hand-written on
#: purpose; `test_cli_curation_gates.py::test_exactly_the_pair_checked_subcommands_drop_proteinless_findings`
#: runs every finding subcommand to prove this set is exactly the ones that check.
PAIR_CHECKED = {"structure", "dock"}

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
    "blocked": "error", "budget_stopped": "error",  # agent 19 (contract 19.14): report status kept in runs.output
}


# --------------------------------------------------------------------------------------------- the fakes


class _GeneCursor:
    """Answers only `dossier.store.resolve_gene`'s exact-term query on the gene table; anything else fails loudly."""

    def __init__(self, conn: FakeConn) -> None:
        self._conn = conn
        self._rows: list[dict[str, Any]] = []

    def __enter__(self) -> _GeneCursor:
        return self

    def __exit__(self, *exc: object) -> None:
        return None

    def execute(self, sql: Any, params: Any = None) -> None:
        text = " ".join(str(sql).split())
        assert "match_rank" in text and "FROM genes" in text, f"unexpected statement in a CLI test: {text}"
        self._conn.gene_lookups.append(params["term"])
        if self._conn.lookup_error is not None:
            raise self._conn.lookup_error
        term = params["term"]
        self._rows = [
            {"hgnc_id": hgnc_id, "symbol": f"SYM{hgnc_id[5:]}", "ensembl_id": "", "uniprot_id": None,
             "name": "", "aliases": [], "match_rank": 0}
            for hgnc_id in sorted(self._conn.registered) if hgnc_id == term
        ]

    def fetchall(self) -> list[dict[str, Any]]:
        return list(self._rows)


class FakeConn:
    """A connection that knows which HGNC ids the gene table holds (piece 8.5 reads them before curating)."""

    def __init__(self, registered: set[str], lookup_error: BaseException | None = None) -> None:
        self.closed = False
        self.registered = registered
        self.lookup_error = lookup_error
        self.gene_lookups: list[str] = []
        self.rollbacks = 0

    def cursor(self) -> _GeneCursor:
        return _GeneCursor(self)

    def rollback(self) -> None:
        self.rollbacks += 1

    def close(self) -> None:
        self.closed = True


class Recorder:
    """Everything the CLI did with the database side, in order."""

    def __init__(self) -> None:
        self.created: list[dict[str, Any]] = []
        self.finished: list[tuple[str, str, dict[str, Any] | None]] = []
        self.curate_calls: list[list[Finding]] = []
        self.curate_kwargs: list[dict[str, Any]] = []
        self.sinks: list[FakePostgresSink] = []
        self.connections: list[Any] = []
        self.create_error: BaseException | None = None
        self.finish_error: BaseException | None = None
        self.curate_error: BaseException | None = None
        self.curate_rejects_all = False
        self.curate_accepts_all = True
        self.conn_error: BaseException | None = None
        # The gene table as the CLI's pre-curation lookup sees it: APOE (every fake finding's gene) is a starter.
        self.registered: set[str] = {APOE}
        self.lookup_error: BaseException | None = None
        self.make_conn: Any = None  # a test may hand out a richer fake connection instead
        # The HGNC identity client factory (cli._identity_http): how often it was built, and what it returns.
        self.identity_calls = 0
        self.identity_error: BaseException | None = None
        self.identity_error_from_call = 1  # some subcommands build one for the agent too; fail only from here
        self.identity_client: Any = None
        self.embedder: Any = None  # a real (fake) embedder for the end-to-end curation tests
        # genomics.ids.verify_gene_protein_pair: every (HGNC id, accession) it was asked about, in order;
        # the reason it answers per pair ("verified" unless a test says otherwise), or an error it raises.
        self.pair_calls: list[tuple[str, str]] = []
        self.pair_reasons: dict[tuple[str, str], str] = {}
        self.pair_error: BaseException | None = None

    # genomics.ids.verify_gene_protein_pair(http, hgnc_id, uniprot_id)
    def verify_pair(self, http: Any, hgnc_id: str, uniprot_id: str) -> PairCheck:
        self.pair_calls.append((hgnc_id, uniprot_id))
        if self.pair_error is not None:
            raise self.pair_error
        reason = self.pair_reasons.get((hgnc_id, uniprot_id), "verified")
        checked = [] if reason == "unavailable" else ["hgnc", "uniprot"]
        message = "" if reason == "verified" else f"HGNC and UniProt disagree about {hgnc_id} / {uniprot_id}"
        return PairCheck(ok=reason == "verified", reason=reason, hgnc_id=hgnc_id, uniprot_id=uniprot_id,  # type: ignore[arg-type]
                         checked=checked, message=message)

    # conn factory
    def conn_factory(self) -> Any:
        if self.conn_error is not None:
            raise self.conn_error
        conn = self.make_conn() if self.make_conn is not None else FakeConn(self.registered, self.lookup_error)
        self.connections.append(conn)
        return conn

    # cli._identity_http(deps)
    def identity_http(self, deps: Any) -> Any:
        self.identity_calls += 1
        if self.identity_error is not None and self.identity_calls >= self.identity_error_from_call:
            raise self.identity_error
        return self.identity_client if self.identity_client is not None else _Dummy()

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
        self.curate_kwargs.append(dict(kwargs))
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

    def __init__(self, model: type, status: str, *, n_findings: int = 2, raises: BaseException | None = None,
                 uniprot_id: str | None = None, make_findings: Any = None) -> None:
        self.model, self.status, self.n_findings, self.raises = model, status, n_findings, raises
        self.uniprot_id = uniprot_id  # the protein each finding's payload names, or None for none
        self.make_findings = make_findings  # run_id -> findings, for a test that needs particular ones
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
            if self.make_findings is not None:
                overrides["findings"] = list(self.make_findings(run_id))
            else:
                overrides["findings"] = [_finding(run_id, i, uniprot_id=self.uniprot_id)
                                         for i in range(self.n_findings)]
        self.report = _build_report(self.model, self.status, **overrides)
        return self.report


def _finding(run_id: str, i: int, *, hgnc_id: str = APOE, uniprot_id: str | None = None) -> Finding:
    payload: dict[str, Any] = {"i": i}
    if uniprot_id is not None:
        payload["uniprot_id"] = uniprot_id  # where agent 6 records the accession a verdict measured
    return Finding(
        hgnc_id=hgnc_id, kind="other", evidence_tier="database", statement=f"Fake database fact number {i}.",
        payload=payload, source_agent="fake-agent", run_id=run_id,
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
    # cli._verify_pair imports it from the module at call time, so the module attribute is the one to replace.
    monkeypatch.setattr(ids_module, "verify_gene_protein_pair", recorder.verify_pair)
    return recorder


def _wire(subcommand: str, agent: FakeAgent, rec: Recorder, monkeypatch: pytest.MonkeyPatch) -> None:
    for helper in ("_llm", "_embedder", "_session", "_genomics_http", "_structure_http", "_http_cache"):
        monkeypatch.setattr(cli, helper, _Dummy())
    # Counted, so a test can show the HGNC client is built only when a finding's gene is unregistered (8.5).
    monkeypatch.setattr(cli, "_identity_http", rec.identity_http)
    if rec.embedder is not None:
        monkeypatch.setattr(cli, "_embedder", lambda *args, **kwargs: rec.embedder)
    monkeypatch.setattr(cli, "_conn_factory", lambda settings: rec.conn_factory)
    func = _subparsers()[subcommand].get_default("func")
    for module_name, name in _imports_of(func):
        if not module_name.startswith("bioagents.agents."):
            monkeypatch.setattr(importlib.import_module(module_name), name, _Dummy())
    agent_module, agent_name = AGENT_SUBCOMMANDS[subcommand]
    monkeypatch.setattr(importlib.import_module(agent_module), agent_name, agent)


def _run(subcommand: str, agent: FakeAgent, rec: Recorder, monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
         *, before: tuple[str, ...] = (), after: tuple[str, ...] = (), uniprot_id: str | None = APOE_UNIPROT) -> int:
    """Run one subcommand; `dock` gets `--uniprot-id <uniprot_id>` (the protein its scores are filed for)
    unless `uniprot_id` is None."""
    _wire(subcommand, agent, rec, monkeypatch)
    protein = ("--uniprot-id", uniprot_id) if subcommand == "dock" and uniprot_id is not None else ()
    argv = [*before, *_argv_for(subcommand), *protein, *after]
    args = cli.build_parser().parse_args(argv)
    return args.func(args, _deps(tmp_path))


def _agent(subcommand: str, status: str = "ok", **kw: Any) -> FakeAgent:
    """A fake agent for the subcommand; agent 6's findings name APOE's protein unless the test says otherwise."""
    if subcommand == "structure":
        kw.setdefault("uniprot_id", APOE_UNIPROT)
    return FakeAgent(REPORT_MODELS[subcommand], status, **kw)


def _pair_builds(subcommand: str) -> int:
    """Identity-client builds the gene/protein pair check adds before curation: one for agents 6 and 10."""
    return 1 if subcommand in PAIR_CHECKED else 0


# --------------------------------------------------------------------------------- enumeration sanity


def test_the_finding_subcommands_are_agents_5_to_13() -> None:
    """Agents 1 (ask), 14 (trials), 17 (design), 18 (critique) and 19 (report) emit no findings of their own by
    design (agent 19's specialists curate through make_env); every other agent subcommand does."""
    assert set(FINDING_SUBCOMMANDS) == set(AGENT_SUBCOMMANDS) - {"ask", "trials", "design", "critique", "report"}, \
        FINDING_SUBCOMMANDS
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
    # agents 6 and 10 verified their one distinct gene/protein pair first; no other agent asks
    assert rec.pair_calls == ([(APOE, APOE_UNIPROT)] if subcommand in PAIR_CHECKED else [])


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
def test_a_failed_agent_stays_failed_and_is_not_curated(subcommand: str, rec: Recorder,
                                                        monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
                                                        capsys: Any) -> None:
    """Only a run whose final status is ok is curated (piece 8.4 review fix): a failed run's findings are
    not filed, the skip is a logged `guard:curate` step, and the exit code and run status stay failed."""
    code = _run(subcommand, _agent(subcommand, "error", n_findings=1), rec, monkeypatch, tmp_path)
    out = capsys.readouterr().out
    assert code != 0
    assert rec.curate_calls == []
    assert rec.pair_calls == []  # nothing is verified for a run that will not be curated
    assert "accepted" not in out
    assert "curation (agent 4): skipped, the run ended error (only an ok run is curated); 1 finding(s) not filed" in out
    curate_steps = [r for r in rec.sinks[0].records if (r.kind, r.name) == ("guard", "curate")]
    assert len(curate_steps) == 1
    assert curate_steps[0].inputs == {"findings": 1}
    assert curate_steps[0].output == {"outcome": "skipped", "reason": "the run ended error, not ok"}
    (_, status, output) = rec.finished[0]
    assert status == "error"
    assert output["curation"] == "skipped (status error)"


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


# ------------------------------------------- unregistered genes are verified in HGNC first (CONTRACT 18.43.4)

#: HGNC's record for APOE, for the tests where the gene table does not (yet) hold it.
APOE_DOC = {
    "hgnc_id": APOE, "symbol": "APOE", "ensembl_gene_id": "ENSG00000130203", "alias_symbol": ["AD2"],
    "prev_symbol": [], "uniprot_ids": ["P02649"], "entrez_id": "348",
}


def _identity_calls_with_no_curate(subcommand: str, rec: Recorder, monkeypatch: pytest.MonkeyPatch,
                                   tmp_path: Path) -> int:
    """How often the subcommand builds an identity client on its own (curation skipped), so a test can
    count only the builds curation adds. Resets the counter afterwards."""
    _run(subcommand, _agent(subcommand, n_findings=2), rec, monkeypatch, tmp_path, after=("--no-curate",))
    baseline = rec.identity_calls
    rec.identity_calls = 0
    return baseline


@pytest.mark.parametrize("subcommand", FINDING_SUBCOMMANDS)
def test_registered_genes_build_no_hgnc_client_and_offer_no_identities(subcommand: str, rec: Recorder,
                                                                       monkeypatch: pytest.MonkeyPatch,
                                                                       tmp_path: Path, capsys: Any) -> None:
    baseline = _identity_calls_with_no_curate(subcommand, rec, monkeypatch, tmp_path)
    code = _run(subcommand, _agent(subcommand, n_findings=2), rec, monkeypatch, tmp_path)
    capsys.readouterr()

    assert code == 0
    # Agents 6 and 10 build one identity client for the gene/protein pair check; registration builds none.
    assert rec.identity_calls == baseline + _pair_builds(subcommand), (
        "curation built an HGNC client although every gene is registered")
    assert len(rec.curate_calls) == 1
    assert rec.curate_kwargs[0]["genes"] == {}
    assert rec.curate_kwargs[0]["step_logger"] is not None
    # the gene table was asked once about the one distinct gene, and nothing was looked up in HGNC
    assert [c.gene_lookups for c in rec.connections if c.gene_lookups] == [[APOE]]
    assert "hgnc_identity" not in [r.name for r in rec.sinks[-1].records]


@pytest.mark.parametrize("subcommand", FINDING_SUBCOMMANDS)
def test_an_unregistered_gene_is_verified_once_in_hgnc_and_offered(subcommand: str, rec: Recorder,
                                                                    monkeypatch: pytest.MonkeyPatch,
                                                                    tmp_path: Path, capsys: Any) -> None:
    baseline = _identity_calls_with_no_curate(subcommand, rec, monkeypatch, tmp_path)
    rec.registered = set()
    rec.identity_client = hgnc_for(APOE_DOC)
    code = _run(subcommand, _agent(subcommand, n_findings=2), rec, monkeypatch, tmp_path)
    capsys.readouterr()

    assert code == 0
    # Registration builds the HGNC client exactly once, only when needed (plus the pair check's own build).
    assert rec.identity_calls == baseline + 1 + _pair_builds(subcommand), (
        "the HGNC client must be built exactly once for registration, only when needed")
    (genes,) = [kw["genes"] for kw in rec.curate_kwargs]
    assert set(genes) == {APOE}
    offered = genes[APOE]
    assert isinstance(offered, VerifiedGene)
    assert (offered.source, offered.hgnc_id, offered.symbol, offered.ensembl_id) == (
        "hgnc", APOE, "APOE", "ENSG00000130203")
    # one logged HGNC lookup for the one gene, although two findings name it, before the curate step
    names = [(r.kind, r.name) for r in rec.sinks[-1].records]
    assert names.count(("tool", "hgnc_identity")) == 1
    assert names.index(("tool", "hgnc_identity")) < names.index(("guard", "curate"))
    step = next(r for r in rec.sinks[-1].records if r.name == "hgnc_identity")
    assert step.inputs == {"hgnc_id": APOE}
    assert step.output["outcome"] == "verified"


@pytest.mark.parametrize("failure", ["identity_client", "gene_lookup"])
def test_a_failed_verify_phase_still_curates_with_no_identities(failure: str, rec: Recorder,
                                                                monkeypatch: pytest.MonkeyPatch,
                                                                tmp_path: Path, capsys: Any,
                                                                caplog: Any) -> None:
    baseline = _identity_calls_with_no_curate("pathways", rec, monkeypatch, tmp_path)
    capsys.readouterr()
    rec.registered = set()
    if failure == "identity_client":
        rec.identity_error = RuntimeError(f"cannot build client for {FAKE_DSN}")
        rec.identity_error_from_call = baseline + 1  # only the build curation asks for fails
    else:
        rec.lookup_error = RuntimeError(f"genes lookup failed on {FAKE_DSN}")
    code = _run("pathways", _agent("pathways", n_findings=2), rec, monkeypatch, tmp_path)
    captured = capsys.readouterr()

    assert code == 0
    assert len(rec.curate_calls) == 1, "a verify failure must not stop curation"
    assert rec.curate_kwargs[0]["genes"] == {}
    assert "verifying unregistered genes failed: RuntimeError" in caplog.text
    assert FAKE_PASSWORD not in captured.out + captured.err + caplog.text
    (curation_conn,) = [c for c in rec.connections if c.gene_lookups]
    assert curation_conn.rollbacks >= 1  # the failed read transaction was ended before curating
    assert all(c.closed for c in rec.connections)


def test_a_failed_verify_phase_leaves_the_real_curator_refusing_the_unknown_gene_with_a_reason(
        rec: Recorder, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: Any) -> None:
    """End to end through the real curator: the gene table lacks APOE and HGNC cannot be reached.

    The run has its runs row, so the findings pass the content and run checks and registration is attempted
    (contract 18.45); with no identity it is refused, and that reason reaches each finding.
    """
    baseline = _identity_calls_with_no_curate("pathways", rec, monkeypatch, tmp_path)
    capsys.readouterr()
    db = GeneRegistryDB()
    del db.genes[APOE]

    def create_run(conn: Any, agent: str, model: str, config: dict[str, Any], input: dict[str, Any]) -> str:  # noqa: A002
        run_id = rec.create_run(conn, agent, model, config, input)
        db.runs.append(run_id)  # the curator checks that the finding's run exists
        return run_id

    monkeypatch.setattr(steplog, "create_run", create_run)
    rec.make_conn = lambda: GeneRegistryConn(db)
    rec.identity_error = RuntimeError("HGNC client could not be built")
    rec.identity_error_from_call = baseline + 1
    monkeypatch.setattr(curator_module, "curate", REAL_CURATE)

    code = _run("pathways", _agent("pathways", n_findings=2), rec, monkeypatch, tmp_path)
    out = capsys.readouterr().out

    assert code == 0
    assert "curation (agent 4): 0 accepted, 2 rejected" in out
    reason = f"unknown gene: {APOE} (not registered: no HGNC-verified identity was supplied for it)"
    assert out.count(reason) == 2
    assert db.findings == {} and APOE not in db.genes
    records = rec.sinks[-1].records
    register_steps = [r for r in records if (r.kind, r.name) == ("guard", "register_gene")]
    assert len(register_steps) == 1, "one registration attempt per gene per call"
    assert register_steps[0].output == {"outcome": "refused",
                                        "reason": "no HGNC-verified identity was supplied for it"}
    curate_step = next(r for r in records if r.name == "curate")
    assert curate_step.output["accepted"] == 0 and len(curate_step.output["rejected"]) == 2


def test_with_no_runs_row_the_unknown_gene_is_not_registered_and_each_finding_says_unknown_run(
        rec: Recorder, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: Any) -> None:
    """Contract 18.45: no finding can pass the run check, so no registration is attempted at all."""
    baseline = _identity_calls_with_no_curate("pathways", rec, monkeypatch, tmp_path)
    capsys.readouterr()
    db = GeneRegistryDB()
    del db.genes[APOE]
    rec.make_conn = lambda: GeneRegistryConn(db)
    rec.identity_error = RuntimeError("HGNC client could not be built")
    rec.identity_error_from_call = baseline + 1
    monkeypatch.setattr(curator_module, "curate", REAL_CURATE)

    code = _run("pathways", _agent("pathways", n_findings=2), rec, monkeypatch, tmp_path)
    out = capsys.readouterr().out

    assert code == 0
    assert "curation (agent 4): 0 accepted, 2 rejected" in out
    assert out.count(f"{APOE}: unknown run: ") == 2
    assert "unknown gene" not in out
    assert db.findings == {} and APOE not in db.genes
    records = rec.sinks[-1].records
    # no VerifiedGene was offered (HGNC unreachable), so the skip is logged but not as a register_gene step
    assert [r for r in records if (r.kind, r.name) == ("guard", "register_gene")] == []
    curate_step = next(r for r in records if r.name == "curate")
    assert curate_step.output["accepted"] == 0
    assert [reason.split(":")[0] for reason in curate_step.output["rejected"]] == ["unknown run", "unknown run"]


def test_an_unregistered_gene_verified_by_hgnc_is_registered_and_its_findings_filed(
        rec: Recorder, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: Any) -> None:
    """End to end through the real curator: HGNC verifies the gene, it is inserted, the findings are filed."""
    db = GeneRegistryDB()
    del db.genes[APOE]
    run_holder: dict[str, str] = {}

    def create_run(conn: Any, agent: str, model: str, config: dict[str, Any], input: dict[str, Any]) -> str:  # noqa: A002
        run_holder["id"] = rec.create_run(conn, agent, model, config, input)
        db.runs.append(run_holder["id"])  # the curator checks that the finding's run exists
        return run_holder["id"]

    monkeypatch.setattr(steplog, "create_run", create_run)
    rec.make_conn = lambda: GeneRegistryConn(db)
    rec.identity_client = hgnc_for(APOE_DOC)
    rec.embedder = FakeEmbedder()
    monkeypatch.setattr(curator_module, "curate", REAL_CURATE)

    code = _run("pathways", _agent("pathways", n_findings=2), rec, monkeypatch, tmp_path)
    out = capsys.readouterr().out

    assert code == 0
    assert "curation (agent 4): 2 accepted, 0 rejected" in out, out
    assert db.genes[APOE]["symbol"] == "APOE"
    assert db.genes[APOE]["ensembl_id"] == "ENSG00000130203"
    assert len(db.findings) == 2 and {f["hgnc_id"] for f in db.findings.values()} == {APOE}
    names = [(r.kind, r.name) for r in rec.sinks[-1].records]
    assert names.count(("tool", "hgnc_identity")) == 1
    assert names.count(("guard", "register_gene")) == 1
    step = next(r for r in rec.sinks[-1].records if r.name == "register_gene")
    assert step.output == {"outcome": "inserted", "reason": None}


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

    sink = steplog.MemorySink()
    logger = steplog.StepLogger(str(uuid.uuid4()), [sink])
    outcome = _curate_profile(_profile_args(True), True, rec.conn_factory, None, _Profile(4), logger)
    assert outcome == "skipped (--no-curate)"
    assert "skipped by --no-curate; 4 finding(s) not filed" in capsys.readouterr().out
    assert rec.curate_calls == [] and sink.records == []


def test_gene_profile_unrecorded_run_curates_nothing(rec: Recorder, capsys: Any) -> None:
    from bioagents.agents.gene_profile import _curate_profile

    sink = steplog.MemorySink()
    logger = steplog.StepLogger(str(uuid.uuid4()), [sink])
    outcome = _curate_profile(_profile_args(False), False, rec.conn_factory, None, _Profile(2), logger)
    assert outcome == "skipped (no run row)"
    assert "no database row; 2 finding(s) not filed" in capsys.readouterr().out
    assert rec.curate_calls == [] and sink.records == []


def test_gene_profile_with_no_findings_returns_none_and_prints_nothing(rec: Recorder, capsys: Any) -> None:
    from bioagents.agents.gene_profile import _curate_profile

    logger = steplog.StepLogger(str(uuid.uuid4()), [steplog.MemorySink()])
    assert _curate_profile(_profile_args(False), True, rec.conn_factory, None, _Profile(0), logger) is None
    assert capsys.readouterr().out == ""
    assert rec.curate_calls == []


def test_gene_profile_recorded_run_is_curated_in_a_guard_step(rec: Recorder, capsys: Any) -> None:
    from bioagents.agents.gene_profile import _curate_profile

    sink = steplog.MemorySink()
    logger = steplog.StepLogger(str(uuid.uuid4()), [sink])
    profile = _Profile(2)
    outcome = _curate_profile(_profile_args(False), True, rec.conn_factory, None, profile, logger)
    assert isinstance(outcome, dict) and outcome["accepted"] == 2
    assert outcome["rejected"] == []
    assert set(outcome) == {"accepted", "rejected", "edges", "chunks"}  # cli._curation_summary's shape
    assert rec.curate_calls == [profile.findings]
    assert [(r.kind, r.name) for r in sink.records] == [("guard", "curate")]
    assert "2 accepted, 0 rejected" in capsys.readouterr().out


def test_gene_profile_curator_crash_is_reported_not_raised(rec: Recorder, capsys: Any) -> None:
    from bioagents.agents.gene_profile import _curate_profile

    rec.curate_error = RuntimeError(f"boom {FAKE_DSN}")
    logger = steplog.StepLogger(str(uuid.uuid4()), [steplog.MemorySink()])
    assert _curate_profile(_profile_args(False), True, rec.conn_factory, None, _Profile(1), logger) == "failed"
    out = capsys.readouterr().out
    assert "failed; 1 finding(s) not filed" in out
    assert FAKE_PASSWORD not in out
