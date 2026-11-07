"""Agent 19's specialist adapters with mocked entry points: no network, no database, no model (contract 19.3).

Each specialist's entry point is replaced by a fake that returns a real report model, so what is under test is
only the adapter: argument checking, step relay, report -> ledger mapping, error handling and curation.
"""
from __future__ import annotations

import importlib
import json
import logging
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from pydantic import ValidationError

from bioagents.cli import Deps
from bioagents.config import Settings
from bioagents.orchestrator import adapters
from bioagents.orchestrator.adapters import make_env, run_specialist, write_ledger
from bioagents.orchestrator.models import AgentResult, NewLedgerEntry, SpecialistTask
from bioagents.steplog import MemorySink, StepLogger
from tests.orchestrator import reports
from tests.orchestrator.reports import BUILDERS, ENTRY_POINTS, EXPECTED, RUN, TASKS

ALL_AGENTS = sorted(BUILDERS)


# ============================================================================== fixtures


def _no_db() -> Any:
    raise AssertionError("the database must not be opened in this test")


@pytest.fixture(autouse=True)
def offline(monkeypatch: pytest.MonkeyPatch) -> None:
    """Every client the adapters would build is a sentinel: nothing can reach the network."""
    for name in ("_genomics_http", "_identity_http", "_structure_http", "_http_cache", "_session"):
        monkeypatch.setattr(adapters, name, lambda *a, **k: object())
    for module, attr in [("bioagents.variants.gnomad", "GnomadHTTPClient"),
                         ("bioagents.compounds.chembl", "compounds_http_client"),
                         ("bioagents.targets.opentargets", "opentargets_http_client"),
                         ("bioagents.pathways.enrich", "reactome_analysis_client"),
                         ("bioagents.pathways.string_db", "string_http_client"),
                         ("bioagents.trials.ctgov", "ctgov_http_client")]:
        monkeypatch.setattr(importlib.import_module(module), attr, lambda *a, **k: object())


@pytest.fixture
def parent_sink() -> MemorySink:
    return MemorySink()


@pytest.fixture
def parent_logger(parent_sink: MemorySink) -> StepLogger:
    return StepLogger(run_id=RUN, sinks=[parent_sink])


def build_env(tmp_path: Path, logger: StepLogger, *, vina: bool = True, curate: bool = True) -> Any:
    settings = Settings(vina_binary=tmp_path / "vina") if vina else Settings()
    deps = Deps(settings=settings, cache_dir=tmp_path / "cache", work_dir=tmp_path / "work")
    return make_env(deps, logger, llm=object(), conn_factory=_no_db, embedder=object(), curate=curate)


@pytest.fixture
def env(tmp_path: Path, parent_logger: StepLogger) -> Any:
    return build_env(tmp_path, parent_logger)


@pytest.fixture
def ledger_calls(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    """Replaces write_ledger: records what would be written and reports every entry as verified."""
    calls: list[dict[str, Any]] = []

    def fake(conn_factory: Any, run_id: str, entries: Any, ran_tools: frozenset[str]) -> tuple[list[int], int]:
        calls.append({"run_id": run_id, "entries": list(entries), "ran_tools": ran_tools})
        return list(range(101, 101 + len(entries))), len(entries)

    monkeypatch.setattr(adapters, "write_ledger", fake)
    return calls


@pytest.fixture
def curated(monkeypatch: pytest.MonkeyPatch) -> list[Any]:
    """Replaces the hand-off to agent 4: records the findings it was given."""
    calls: list[Any] = []

    def fake(conn_factory: Any, embedder: Any, findings: Any, step_logger: Any, **kw: Any) -> None:
        calls.append(list(findings))

    monkeypatch.setattr(adapters, "curate_findings", fake)
    return calls


def install(monkeypatch: pytest.MonkeyPatch, agent: str, behaviour: Any) -> list[dict[str, Any]]:
    """Replace one specialist's entry point; `behaviour(logger, args, kwargs)` returns its report or raises."""
    module, name = ENTRY_POINTS[agent]
    calls: list[dict[str, Any]] = []

    def fake(*args: Any, **kwargs: Any) -> Any:
        calls.append({"args": args, "kwargs": kwargs})
        return behaviour(kwargs.get("logger"), args, kwargs)

    monkeypatch.setattr(importlib.import_module(module), name, fake)
    return calls


def returning(report: Any) -> Any:
    return lambda log, args, kwargs: report


def task(agent: str, **extra: Any) -> SpecialistTask:
    return SpecialistTask(**{**TASKS[agent], **extra})


def dump(records: list[Any]) -> str:
    return json.dumps([r.model_dump(mode="json") for r in records], default=str)


# ============================================================================== report -> ledger mapping


@pytest.mark.parametrize("agent", ALL_AGENTS)
def test_each_report_maps_to_the_right_ledger_kinds_and_tiers(monkeypatch, env, ledger_calls, curated, agent) -> None:
    install(monkeypatch, agent, returning(BUILDERS[agent]()))
    result = run_specialist(env, task(agent))
    assert result.error is None, result.error
    (call,) = ledger_calls
    got = [(e.kind, e.evidence_tier, e.source_ref, e.quote) for e in call["entries"]]
    assert got == EXPECTED[agent]
    assert all(e.produced_by == agent for e in call["entries"])
    assert call["run_id"] == RUN
    assert result.ledger_ids == list(range(101, 101 + len(EXPECTED[agent])))


@pytest.mark.parametrize("agent", ALL_AGENTS)
def test_every_entry_is_a_valid_new_ledger_entry(monkeypatch, env, ledger_calls, curated, agent) -> None:
    install(monkeypatch, agent, returning(BUILDERS[agent]()))
    run_specialist(env, task(agent))
    for entry in ledger_calls[0]["entries"]:
        NewLedgerEntry.model_validate(entry.model_dump())


@pytest.mark.parametrize("agent", ALL_AGENTS)
def test_cost_is_never_invented(monkeypatch, env, ledger_calls, curated, agent) -> None:
    install(monkeypatch, agent, returning(BUILDERS[agent]()))
    assert run_specialist(env, task(agent)).cost_usd is None


def test_a_structure_verdict_keeps_its_confidence_in_the_claim(monkeypatch, env, ledger_calls, curated) -> None:
    install(monkeypatch, "structure", returning(reports.structure()))
    run_specialist(env, task("structure"))
    verdict = ledger_calls[0]["entries"][-1]
    assert "consistent_with" in verdict.claim_text and "confidence high" in verdict.claim_text


def test_raw_tool_outputs_are_not_ledgered(monkeypatch, env, ledger_calls, curated) -> None:
    # Agent 12's rankings and agent 14's landscapes are raw tool output; only guarded statements are ledgered.
    from bioagents.agents.trials_analyst import TrialsReport

    install(monkeypatch, "trials", returning(TrialsReport(status="ok", searches=[{"q": 1}], nct_ids=["NCT02450006"])))
    result = run_specialist(env, task("trials"))
    assert ledger_calls == [] or ledger_calls[0]["entries"] == []
    assert result.ledger_ids == []


def test_a_report_with_nothing_to_ledger_opens_no_connection(tmp_path, parent_logger, monkeypatch, curated) -> None:
    from bioagents.agents.trials_analyst import TrialsReport

    env = build_env(tmp_path, parent_logger)  # conn_factory raises if called
    install(monkeypatch, "trials", returning(TrialsReport(status="not_found", message="no trials")))
    result = run_specialist(env, task("trials"))
    assert result.status == "not_found" and result.error is None and result.ledger_ids == []


def test_an_entry_the_ledger_rules_reject_fails_the_whole_write(monkeypatch, env, ledger_calls, curated) -> None:
    # A tool name the ledger cannot name (upper case) makes NewLedgerEntry refuse; nothing is half-written.
    from bioagents.agents.medchem import MedchemReport

    bad = MedchemReport.model_construct(status="ok", message="", claims=[], results=[], findings=[],
                                        compound_claims=[SimpleNamespace(statement="x", source_tool="Bad-Tool",
                                                                         inchikey=None, target_chembl_id=None,
                                                                         citations=[])])
    install(monkeypatch, "compound", returning(bad))
    result = run_specialist(env, task("compound"))
    assert result.status == "ok"  # the specialist's answer stands
    assert result.error and "ledger write failed" in result.error
    assert result.ledger_ids == []
    assert ledger_calls == []


# ============================================================================== statuses and failures


@pytest.mark.parametrize("agent", ALL_AGENTS)
def test_a_refusal_is_a_normal_result(monkeypatch, env, ledger_calls, curated, agent) -> None:
    from bioagents.agents.literature_qa import QAOutput

    report = BUILDERS[agent]("refused", message="the guard refused") if agent != "literature_qa" else \
        QAOutput(status="refused", message="the guard refused")
    install(monkeypatch, agent, returning(report))
    result = run_specialist(env, task(agent))
    assert isinstance(result, AgentResult)
    assert result.status == "refused"
    assert result.error is None
    assert "the guard refused" in result.summary


def test_a_specialist_error_status_sets_error_from_its_message(monkeypatch, env, ledger_calls, curated) -> None:
    from bioagents.agents.trials_analyst import TrialsReport

    install(monkeypatch, "trials", returning(TrialsReport(status="error", message="the registry could not be read")))
    result = run_specialist(env, task("trials"))
    assert result.status == "error"
    assert result.error == "the registry could not be read"


SECRETS = {
    "dsn": ("connect failed: postgresql://postgres:hunter2secretpw@127.0.0.1:5432/bioagents", "hunter2secretpw"),
    "anthropic": ("auth failed for sk-ant-api03-FAKEFAKEFAKEFAKE1234567890abcdef", "FAKEFAKEFAKEFAKE1234567890"),
    "openai": ("auth failed for sk-proj-ABCDEFGHIJKLMNOPQRSTUVWXYZ012345", "ABCDEFGHIJKLMNOPQRSTUVWXYZ012345"),
    "password": ("password=opensesame99 was rejected", "opensesame99"),
    "bearer": ("401 with Authorization: Bearer abc.def.ghijklmnop123", "abc.def.ghijklmnop123"),
}


@pytest.mark.parametrize("case", sorted(SECRETS))
def test_an_exception_becomes_an_error_with_secrets_masked(monkeypatch, env, parent_sink, ledger_calls, curated,
                                                           caplog, case) -> None:
    message, secret = SECRETS[case]

    def boom(log: Any, args: Any, kwargs: Any) -> Any:
        log.log("tool", "resolve_gene", {"api_key": "sk-ant-api03-ZZZZZZZZZZZZZZZZZZZZZZZZ", "note": message},
                output=message, error=message)
        raise RuntimeError(message)

    install(monkeypatch, "trials", boom)
    with caplog.at_level(logging.DEBUG):
        result = run_specialist(env, task("trials"))
    assert result.status == "error"
    assert result.error and result.error.startswith("RuntimeError: ")
    assert "[REDACTED]" in result.error  # the detail is kept, with the secret masked
    for text in (result.model_dump_json(), dump(parent_sink.records), caplog.text):
        assert secret not in text
        assert "ZZZZZZZZZZZZZZZZ" not in text
    assert ledger_calls == [] and curated == []


def test_an_exception_whose_text_cannot_be_read_still_returns_a_result(monkeypatch, env, ledger_calls, curated) -> None:
    class Hostile(Exception):
        def __str__(self) -> str:
            raise ValueError("no text for you")

    def boom(log: Any, args: Any, kwargs: Any) -> Any:
        raise Hostile()

    install(monkeypatch, "trials", boom)
    result = run_specialist(env, task("trials"))  # "never raises for a specialist failure"
    assert result.status == "error"


def test_a_failed_ledger_write_keeps_the_answer_and_reports_it_masked(monkeypatch, env, curated) -> None:
    def broken(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("could not connect to postgresql://postgres:s3cr3tpw@db:5432/x")

    monkeypatch.setattr(adapters, "write_ledger", broken)
    install(monkeypatch, "trials", returning(reports.trials()))
    result = run_specialist(env, task("trials"))
    assert result.status == "ok"
    assert result.ledger_ids == []
    assert result.error and result.error.startswith("ledger write failed")
    assert "s3cr3tpw" not in result.model_dump_json()


def test_keyboard_interrupt_is_not_swallowed(monkeypatch, env, ledger_calls, curated) -> None:
    def stop(log: Any, args: Any, kwargs: Any) -> Any:
        raise KeyboardInterrupt

    install(monkeypatch, "trials", stop)
    with pytest.raises(KeyboardInterrupt):
        run_specialist(env, task("trials"))


# ============================================================================== step relay and counting


def test_specialist_steps_are_relayed_in_order_with_increasing_numbers(monkeypatch, env, parent_logger, parent_sink,
                                                                      ledger_calls, curated) -> None:
    parent_logger.log("guard", "plan", {})
    parent_logger.log("llm", "router", {})
    seen_run_ids: list[str] = []

    def behaviour(log: Any, args: Any, kwargs: Any) -> Any:
        seen_run_ids.append(log.run_id)
        log.log("llm", "claude-haiku-5-5", {"n": 1}, meta={"usage": {"input_tokens": 10, "output_tokens": 5}})
        log.log("tool", "ct_landscape_counts", {"condition": "AD"}, output={"n": 12}, duration_ms=40)
        log.log("tool", "ct_stop_reasons", {"condition": "AD"}, error="timeout")
        log.log("llm", "claude-haiku-5-5", {"n": 3},
                meta={"usage": {"input_tokens": 7, "output_tokens": 3, "cache_read_tokens": 2, "bogus": 99}})
        return reports.trials()

    install(monkeypatch, "trials", behaviour)
    result = run_specialist(env, task("trials"))

    records = parent_sink.records
    assert [r.step_index for r in records] == list(range(len(records)))
    assert [r.name for r in records] == ["plan", "router", "claude-haiku-5-5", "ct_landscape_counts",
                                         "ct_stop_reasons", "claude-haiku-5-5", "specialist:trials"]
    assert {r.run_id for r in records} == {RUN}
    assert seen_run_ids == [RUN]
    assert records[3].duration_ms == 40 and records[4].error == "timeout"

    guard = records[-1]
    assert guard.kind == "guard"
    assert guard.inputs == {"agent": "trials", "question": "What is known?"}
    assert guard.output["usage"] == {"input_tokens": 17, "output_tokens": 8, "cache_read_tokens": 2,
                                     "cache_write_tokens": 0}
    assert guard.output["ledger_ids"] == result.ledger_ids
    assert result.steps == 2  # model calls only

    # Only the tool that returned without error counts for verification.
    assert ledger_calls[0]["ran_tools"] == frozenset({"ct_landscape_counts"})


def test_two_specialist_calls_keep_numbering_on_one_run(monkeypatch, env, parent_sink, ledger_calls, curated) -> None:
    def behaviour(log: Any, args: Any, kwargs: Any) -> Any:
        log.log("tool", "ct_landscape_counts", {})
        return reports.trials()

    install(monkeypatch, "trials", behaviour)
    run_specialist(env, task("trials"))
    run_specialist(env, task("trials"))
    assert [r.step_index for r in parent_sink.records] == [0, 1, 2, 3]
    # Each call's ran_tools come from that call only.
    assert [c["ran_tools"] for c in ledger_calls] == [frozenset({"ct_landscape_counts"})] * 2


def test_a_tool_that_ran_in_an_earlier_specialist_call_does_not_verify_a_later_one(monkeypatch, env, ledger_calls,
                                                                                    curated) -> None:
    def first(log: Any, args: Any, kwargs: Any) -> Any:
        log.log("tool", "ct_landscape_counts", {})
        return reports.trials()

    install(monkeypatch, "trials", first)
    run_specialist(env, task("trials"))
    install(monkeypatch, "trials", returning(reports.trials()))
    run_specialist(env, task("trials"))
    assert ledger_calls[1]["ran_tools"] == frozenset()


def test_the_summary_counts_entries_and_verified(monkeypatch, env, curated) -> None:
    monkeypatch.setattr(adapters, "write_ledger", lambda cf, run, entries, ran: ([1, 2, 3, 4], 1))
    install(monkeypatch, "trials", returning(reports.trials(message="Twelve trials recruiting.")))
    result = run_specialist(env, task("trials"))
    assert "4 ledger entries, 1 verified" in result.summary
    assert "Twelve trials recruiting." in result.summary


# ============================================================================== per-agent wiring


def test_dock_refuses_without_vina_binary(tmp_path, parent_logger, monkeypatch, ledger_calls, curated) -> None:
    env = build_env(tmp_path, parent_logger, vina=False)
    calls = install(monkeypatch, "dock", returning(reports.dock()))
    result = run_specialist(env, task("dock"))
    assert calls == []
    assert result.status == "refused"
    assert "VINA_BINARY" in result.summary
    assert ledger_calls == [] and curated == []
    assert result.cost_usd is None


def test_dock_passes_the_library_and_ids(monkeypatch, env, ledger_calls, curated) -> None:
    calls = install(monkeypatch, "dock", returning(reports.dock()))
    run_specialist(env, task("dock", smiles=["CCO", "c1ccccc1"], hgnc_id="HGNC:4177", uniprot_id="P04062"))
    kwargs = calls[0]["kwargs"]
    assert kwargs["library"] == ("CCO", "c1ccccc1")
    assert kwargs["hgnc_id"] == "HGNC:4177" and kwargs["uniprot_id"] == "P04062"


def test_genomics_confirms_only_with_a_name_in_the_task(monkeypatch, env, ledger_calls, curated) -> None:
    calls = install(monkeypatch, "genomics", returning(reports.genomics()))
    run_specialist(env, task("genomics"))
    run_specialist(env, task("genomics", confirm_as="Dr Example"))
    proposal = SimpleNamespace(proposal_id="P1")
    assert calls[0]["kwargs"]["confirm"](proposal) is None
    assert calls[1]["kwargs"]["confirm"](proposal) == "Dr Example"
    assert calls[0]["kwargs"]["gene"] == "TREM2"


def test_literature_qa_scopes_by_hgnc_id(monkeypatch, env, ledger_calls, curated) -> None:
    calls = install(monkeypatch, "literature_qa", returning(reports.literature_qa()))
    run_specialist(env, task("literature_qa", hgnc_id="HGNC:17761"))
    assert calls[0]["kwargs"]["gene_id"] == "HGNC:17761"


def test_structure_parses_sites_into_claim_sites(monkeypatch, env, ledger_calls, curated) -> None:
    calls = install(monkeypatch, "structure", returning(reports.structure()))
    run_specialist(env, task("structure", sites=["P04062:N409", "P04062:N370:mature protein"]))
    sites = calls[0]["kwargs"]["sites"]
    assert [(s.uniprot_id, s.wild_type, s.position) for s in sites] == [("P04062", "N", 409), ("P04062", "N", 370)]
    assert sites[1].numbering_frame == "mature protein"


def test_structure_with_an_unreadable_site_stops_before_the_agent(monkeypatch, env, ledger_calls, curated) -> None:
    calls = install(monkeypatch, "structure", returning(reports.structure()))
    result = run_specialist(env, task("structure", sites=["P04062:B409"]))  # B is not an amino acid
    assert calls == []
    assert result.status == "error" and result.error
    assert ledger_calls == []


@pytest.mark.parametrize("agent", ALL_AGENTS)
def test_the_question_reaches_the_entry_point(monkeypatch, env, ledger_calls, curated, agent) -> None:
    calls = install(monkeypatch, agent, returning(BUILDERS[agent]()))
    run_specialist(env, task(agent, question="Exactly this question?"))
    (call,) = calls
    assert "Exactly this question?" in call["args"]


# ============================================================================== SpecialistTask (rule 4)


FIELD_VALUES = {"gene": "TREM2", "hgnc_id": "HGNC:17761", "uniprot_id": "Q9NZC2", "confirm_as": "Dr Example",
                "sites": ["P04062:N409"], "smiles": ["CCO"]}
TAKES = {
    "literature_qa": {"hgnc_id"}, "genomics": {"gene", "confirm_as"}, "structure": {"hgnc_id", "sites"},
    "variant": set(), "transcripts": {"gene"}, "singlecell": set(), "dock": {"hgnc_id", "uniprot_id", "smiles"},
    "compound": {"hgnc_id", "uniprot_id"}, "targets": set(), "pathways": set(), "trials": set(),
}


@pytest.mark.parametrize("agent, field", [(a, f) for a in ALL_AGENTS for f in FIELD_VALUES if f not in TAKES[a]])
def test_a_field_the_agent_does_not_take_is_refused(agent: str, field: str) -> None:
    with pytest.raises(ValidationError):
        task(agent, **{field: FIELD_VALUES[field]})


@pytest.mark.parametrize("agent, field", [(a, f) for a in ALL_AGENTS for f in FIELD_VALUES if f in TAKES[a]])
def test_a_field_the_agent_takes_is_accepted(agent: str, field: str) -> None:
    task(agent, **{field: FIELD_VALUES[field]})


@pytest.mark.parametrize("agent", ["genomics", "transcripts"])
def test_gene_is_required_for_genomics_and_transcripts(agent: str) -> None:
    with pytest.raises(ValidationError):
        SpecialistTask(agent=agent, question="What is known?")


@pytest.mark.parametrize("question", ["", "   ", "???", "x" * 4001])
def test_a_question_without_text_is_refused(question: str) -> None:
    with pytest.raises(ValidationError):
        SpecialistTask(agent="trials", question=question)


@pytest.mark.parametrize("payload", [
    {"agent": "orchestrator", "question": "q"},
    {"agent": "trials", "question": "q", "budget": 5},
    {"agent": "transcripts", "question": "q", "gene": "TREM2; DROP"},
    {"agent": "structure", "question": "q", "sites": ["N409"]},
    {"agent": "structure", "question": "q", "sites": ["P04062:409N"]},
    {"agent": "dock", "question": "q", "smiles": ["C C O"]},
    {"agent": "dock", "question": "q", "smiles": [""]},
    {"agent": "dock", "question": "q", "smiles": ["C" * 501]},
    {"agent": "dock", "question": "q", "smiles": ["CCO"] * 201},
    {"agent": "compound", "question": "q", "hgnc_id": "17761"},
    {"agent": "compound", "question": "q", "uniprot_id": "Q9"},
])
def test_malformed_tasks_are_refused(payload: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        SpecialistTask(**payload)


def test_run_specialist_rechecks_a_task_built_without_validation(monkeypatch, env, ledger_calls, curated) -> None:
    calls = install(monkeypatch, "variant", returning(reports.variant()))
    sneaky = SpecialistTask.model_construct(agent="variant", question="q", gene="APOE", hgnc_id=None,
                                            uniprot_id=None, sites=[], smiles=[], confirm_as=None)
    with pytest.raises(ValidationError):
        run_specialist(env, sneaky)
    assert calls == []


# ============================================================================== curation (agent 4)


def test_curate_false_sends_nothing_to_agent_4(tmp_path, parent_logger, monkeypatch, ledger_calls, curated) -> None:
    env = build_env(tmp_path, parent_logger, curate=False)
    install(monkeypatch, "genomics", returning(reports.genomics(findings=[reports.finding("genomics")])))
    result = run_specialist(env, task("genomics"))
    assert result.status == "ok"
    assert curated == []


def test_findings_of_an_ok_run_go_to_agent_4(monkeypatch, env, ledger_calls, curated) -> None:
    findings = [reports.finding("genomics", kind="expression_result")]
    install(monkeypatch, "genomics", returning(reports.genomics(findings=findings)))
    run_specialist(env, task("genomics"))
    assert curated == [findings]


def test_a_report_without_findings_curates_nothing(monkeypatch, env, ledger_calls, curated) -> None:
    install(monkeypatch, "genomics", returning(reports.genomics()))
    run_specialist(env, task("genomics"))
    assert curated == []


@pytest.mark.parametrize("status", ["refused", "error", "max_steps", "unsupported"])
def test_findings_of_a_run_that_did_not_end_ok_are_not_curated(monkeypatch, env, ledger_calls, curated,
                                                               status) -> None:
    # The CLI curates only a run whose final status is ok (cli._curate_report); the dossier is append-only,
    # so the adapter, which says it curates "as every CLI run does", must not file findings of a failed run.
    install(monkeypatch, "genomics", returning(reports.genomics(status, findings=[reports.finding("genomics")])))
    run_specialist(env, task("genomics"))
    assert curated == []


def test_structure_findings_with_a_refused_gene_protein_pair_are_not_curated(monkeypatch, env, ledger_calls,
                                                                            curated) -> None:
    # The CLI checks every agent 6 / agent 10 finding's (HGNC id, UniProt) pair before curating
    # (cli.check_gene_protein_pairs). A finding whose pair HGNC/UniProt refuse must not reach agent 4.
    import bioagents.genomics.ids as ids

    def refuse(http: Any, hgnc_id: str, accession: str) -> Any:
        return SimpleNamespace(ok=False, reason="gene_disagrees", message="UniProt says another gene",
                               checked=["hgnc", "uniprot"])

    monkeypatch.setattr(ids, "verify_gene_protein_pair", refuse)
    bad = reports.finding("structure", kind="structure", tier="computational_prediction",
                          payload={"uniprot_id": "P10636"})  # MAPT's protein filed under TREM2
    install(monkeypatch, "structure", returning(reports.structure(findings=[bad])))
    run_specialist(env, task("structure", hgnc_id="HGNC:17761"))
    assert all(bad not in batch for batch in curated)


# ============================================================================== write_ledger


class FakeConn:
    def __init__(self, fail_on: int | None = None, fail_close: bool = False) -> None:
        self.events: list[str] = []
        self.calls = 0
        self.fail_on = fail_on
        self.fail_close = fail_close

    def execute(self, *args: Any, **kwargs: Any) -> Any:
        self.calls += 1
        if self.fail_on is not None and self.calls >= self.fail_on:
            raise RuntimeError("insert failed")
        return SimpleNamespace(fetchone=lambda: {"id": self.calls}, fetchall=lambda: [])

    def commit(self) -> None:
        self.events.append("commit")

    def rollback(self) -> None:
        self.events.append("rollback")

    def close(self) -> None:
        self.events.append("close")
        if self.fail_close:
            raise RuntimeError("close failed")


def entry() -> NewLedgerEntry:
    return NewLedgerEntry(kind="computation", source_ref="tool:x", claim_text="c", evidence_tier="computational_prediction",
                          produced_by="trials")


def test_write_ledger_with_no_entries_opens_no_connection() -> None:
    assert write_ledger(_no_db, RUN, [], frozenset()) == ([], 0)


def test_write_ledger_rolls_back_everything_on_a_failure() -> None:
    conn = FakeConn(fail_on=1)
    with pytest.raises(RuntimeError):
        write_ledger(lambda: conn, RUN, [entry(), entry()], frozenset({"x"}))
    assert "commit" not in conn.events
    assert conn.events[-2:] == ["rollback", "close"]


def test_write_ledger_rolls_back_when_a_later_entry_fails(monkeypatch) -> None:
    conn = FakeConn()
    seen: list[int] = []

    def append(c: Any, run: str, e: Any) -> int:
        seen.append(len(seen) + 1)
        if len(seen) == 2:
            raise RuntimeError("second append failed")
        return len(seen)

    monkeypatch.setattr(adapters.ledger, "append", append)
    monkeypatch.setattr(adapters.ledger, "verify", lambda c, i, ran_tools: SimpleNamespace(verified=True))
    with pytest.raises(RuntimeError):
        write_ledger(lambda: conn, RUN, [entry(), entry(), entry()], frozenset())
    assert conn.events == ["rollback", "close"]


def test_write_ledger_counts_passes_and_commits_once(monkeypatch) -> None:
    conn = FakeConn()
    ids = iter([7, 8, 9])
    verdicts = iter([True, False, True])
    monkeypatch.setattr(adapters.ledger, "append", lambda c, run, e: next(ids))
    monkeypatch.setattr(adapters.ledger, "verify", lambda c, i, ran_tools: SimpleNamespace(verified=next(verdicts)))
    assert write_ledger(lambda: conn, RUN, [entry()] * 3, frozenset()) == ([7, 8, 9], 2)
    assert conn.events == ["commit", "close"]


def test_a_failed_close_after_commit_does_not_undo_the_write(monkeypatch) -> None:
    conn = FakeConn(fail_close=True)
    monkeypatch.setattr(adapters.ledger, "append", lambda c, run, e: 1)
    monkeypatch.setattr(adapters.ledger, "verify", lambda c, i, ran_tools: SimpleNamespace(verified=True))
    assert write_ledger(lambda: conn, RUN, [entry()], frozenset()) == ([1], 1)
