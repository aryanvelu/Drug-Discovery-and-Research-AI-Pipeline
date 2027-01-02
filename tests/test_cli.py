"""Tests for `bioagents.cli`: every subcommand prints the agent's report and exits with its status.

The point of this file is that it **enumerates**. The subcommands come out of `build_parser()`, each
subcommand's agent entry point is read off its own bytecode, each report model comes off that entry
point's return annotation, and the statuses come off the model's own `status` Literal. Nothing here
is a hand-written list of agents, so a new agent 15 cannot be added without its output being printed
and its exit code being checked: `test_every_subcommand_is_classified` fails if its subcommand does
not follow the pattern, and every other test picks it up automatically.

Two defects these tests guard (both found by the wave-8 audit):
  * `_print_result` printed a hardcoded list of nine field names. `message` was in no list, so an
    agent whose run failed printed `status: error` and nothing else.
  * every agent subcommand returned 0 whatever happened, so a script could not tell a refusal or a
    timeout from an answer.

No real LLM, HTTP client, database or embedder is built: the CLI's wiring helpers and every client
factory a subcommand imports are stubbed, and the agent entry point is replaced by a fake that
records that it was called. That last assertion is what keeps these tests honest -- if a patch
target were wrong the real agent would run, and `calls == 1` would fail.
"""

from __future__ import annotations

import dis
import importlib
import typing
from pathlib import Path
from typing import Any

import pytest
from pydantic import BaseModel

from bioagents import cli
from bioagents.config import Settings

# ------------------------------------------------------------------ enumerating what the CLI exposes

#: Subcommands that run no agent, so they have no report and no report-driven exit code.
#: `reembed` is a maintenance command (clear every embedding, migrate, embed again); its own exit codes
#: are covered in tests/test_cli_reembed.py. `figures` calls the data layers and the chart builders
#: directly, with no agent loop and no model call, and prints what it wrote.
NON_AGENT_SUBCOMMANDS = {"doctor", "tools", "reembed", "figures"}


def _subparsers() -> dict[str, Any]:
    """{subcommand name: its parser}, straight from the real parser."""
    parser = cli.build_parser()
    for action in parser._actions:  # noqa: SLF001 - argparse exposes no public way to list subcommands
        choices = getattr(action, "choices", None)
        if isinstance(choices, dict) and choices:
            return dict(choices)
    raise AssertionError("build_parser() exposed no subcommands")


def _imports_of(func: Any) -> list[tuple[str, str]]:
    """Every `from <module> import <name>` inside a function body, as (module, name) pairs.

    The subcommands import their agent and their HTTP clients inside the function so that
    `python -m bioagents --help` does not import scipy, rdkit and torch. Reading those imports off
    the bytecode is what lets this file find a new subcommand's agent without being told about it.
    """
    pairs: list[tuple[str, str]] = []
    module: str | None = None
    for ins in dis.get_instructions(func):
        if ins.opname == "IMPORT_NAME":
            module = ins.argval
        elif ins.opname == "IMPORT_FROM" and module:
            pairs.append((module, ins.argval))
    return pairs


def _agent_entry_points(func: Any) -> list[tuple[str, str]]:
    """The callables a subcommand imports from `bioagents.agents.*` (a class like `ClaimSite` is not one)."""
    return [
        (mod, name)
        for mod, name in _imports_of(func)
        if mod.startswith("bioagents.agents.") and name[:1].islower()
    ]


def _agent_subcommands() -> dict[str, tuple[str, str]]:
    """{subcommand: (module, function)} for every subcommand that runs an agent."""
    out: dict[str, tuple[str, str]] = {}
    for name, parser in _subparsers().items():
        entries = _agent_entry_points(parser.get_default("func"))
        if entries:
            assert len(entries) == 1, f"{name} imports {entries}; this file assumes one agent entry point"
            out[name] = entries[0]
    return out


AGENT_SUBCOMMANDS = _agent_subcommands()


def _report_model(subcommand: str) -> type[BaseModel]:
    """The report class a subcommand's agent returns, from the entry point's return annotation."""
    module_name, func_name = AGENT_SUBCOMMANDS[subcommand]
    func = getattr(importlib.import_module(module_name), func_name)
    annotation = typing.get_type_hints(func)["return"]
    assert isinstance(annotation, type) and issubclass(annotation, BaseModel), (
        f"{module_name}.{func_name} does not return a pydantic report: {annotation!r}"
    )
    return annotation


REPORT_MODELS = {name: _report_model(name) for name in AGENT_SUBCOMMANDS}


def _statuses(model: type[BaseModel]) -> tuple[str, ...]:
    """The values the model's own `status` Literal allows."""
    field = model.model_fields["status"]
    values = typing.get_args(field.annotation)
    assert values, f"{model.__name__}.status is not a Literal: {field.annotation!r}"
    return values


# --------------------------------------------------------------------------------- the fakes and deps


_real_build_logger = cli._build_logger


class _Dummy:
    """Stands in for anything a subcommand wires up: an LLM, an embedder, an HTTP client, a cache."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        self.args, self.kwargs = args, kwargs

    def __call__(self, *args: Any, **kwargs: Any) -> _Dummy:
        return _Dummy(*args, **kwargs)

    def __truediv__(self, other: Any) -> _Dummy:  # a cache dir is sometimes divided into
        return self

    def __repr__(self) -> str:
        return "<dummy>"


class _FakeAgent:
    """Replaces an agent entry point: records the call, returns the report the test wants printed."""

    def __init__(self, report: Any) -> None:
        self.report, self.calls = report, 0

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        self.calls += 1
        return self.report


def _settings() -> Settings:
    # An obviously fake password: no test ever touches a real secret, and nothing here prints one.
    return Settings(
        ncbi_email="cli-tests@example.invalid",
        vina_binary=Path("/nonexistent/vina-for-tests"),
        postgres_password="not-a-real-password",
    )


def _deps(tmp_path: Path) -> cli.Deps:
    return cli.Deps(settings=_settings(), cache_dir=tmp_path / "cache", work_dir=tmp_path / "work")


def _argv_for(subcommand: str) -> list[str]:
    """`[subcommand, <one value per positional argument>]`, read off the subparser."""
    parser = _subparsers()[subcommand]
    argv = [subcommand]
    for action in parser._actions:  # noqa: SLF001 - no public accessor for a parser's arguments
        if action.option_strings or action.dest == "help":
            continue
        argv.append("1" if action.type is int else "APOE")
    return argv


def _run_subcommand(subcommand: str, report: Any, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> tuple[int, _FakeAgent]:
    """Parse the subcommand's own argv, stub everything it wires up, run it, return (exit code, fake)."""
    args = cli.build_parser().parse_args(_argv_for(subcommand))
    func = args.func

    for helper in ("_llm", "_embedder", "_conn_factory", "_session",
                   "_identity_http", "_genomics_http", "_structure_http", "_http_cache"):
        monkeypatch.setattr(cli, helper, _Dummy())
    if subcommand == "report":  # `report` needs a runs row (19.14: agent 19's ledger references it); fake one
        monkeypatch.setattr(cli, "_open_run", lambda *a, **k: "00000000-0000-4000-8000-000000000019")
        monkeypatch.setattr(cli, "_close_run", lambda *a, **k: None)
        monkeypatch.setattr(cli, "_build_logger", lambda run_id, log_file, conn_factory: (_real_build_logger(
            run_id, log_file, None)[0], None))

    agent_module, agent_name = AGENT_SUBCOMMANDS[subcommand]
    fake = _FakeAgent(report)
    for module_name, name in _imports_of(func):
        if module_name.startswith("bioagents.agents."):
            continue  # the agent's own module: only the entry point is replaced, just below
        monkeypatch.setattr(importlib.import_module(module_name), name, _Dummy())
    monkeypatch.setattr(importlib.import_module(agent_module), agent_name, fake)

    code = func(args, _deps(tmp_path))
    return code, fake


# ------------------------------------------------------------------------------------ what is covered


def test_the_cli_is_the_module_under_test() -> None:
    """Guards the worktree wiring: the `src/` next to these tests is the code being measured."""
    assert cli.__file__.endswith("/src/bioagents/cli.py"), cli.__file__


def test_every_subcommand_is_classified() -> None:
    """A new subcommand is either a known helper or an agent whose output these tests check.

    If this fails because an agent was added: give its subcommand one `from bioagents.agents.<mod>
    import <entry>` and the rest of this file covers it. If it fails because a helper was added,
    add it to NON_AGENT_SUBCOMMANDS -- deliberately, because helpers print their own output.
    """
    names = set(_subparsers())
    assert names - set(AGENT_SUBCOMMANDS) == NON_AGENT_SUBCOMMANDS
    # Agents 1-4 share `ask`, so eleven subcommands cover agents 1-14 (CLAUDE.md status 2026-11-06).
    assert len(AGENT_SUBCOMMANDS) >= 11, AGENT_SUBCOMMANDS
    assert {"ask", "variant", "transcripts", "singlecell", "genomics", "structure",
            "dock", "compound", "targets", "pathways", "trials"} <= set(AGENT_SUBCOMMANDS)


# ------------------------------------------------------------- defect 1: the default output must show


def _build_report(model: type[BaseModel], status: str, **overrides: Any) -> BaseModel:
    """A valid report with `status`, filling whatever else the model requires.

    Generic on purpose: a new report model is constructed by the same rules, and if those rules do not
    fit it the failure is loud rather than a skipped test.
    """
    values: dict[str, Any] = {"status": status}
    for name, field in model.model_fields.items():
        if name in values or name in overrides or not field.is_required():
            continue
        values[name] = _value_for(field.annotation, name)
    values.update(overrides)
    return model(**values)


def _value_for(annotation: Any, name: str) -> Any:
    literal = typing.get_args(annotation) if typing.get_origin(annotation) is typing.Literal else ()
    if literal:
        return literal[0]
    origin = typing.get_origin(annotation)
    if origin in (list, tuple, set):
        return []
    args = typing.get_args(annotation)
    if type(None) in args:  # an optional field: None is always acceptable
        return None
    if annotation is bool:
        return False
    if annotation is int:
        return 0
    if annotation is float:
        return 0.0
    if isinstance(annotation, type) and issubclass(annotation, BaseModel):
        return _build_report(annotation, _statuses(annotation)[0] if "status" in annotation.model_fields else "ok")
    return f"cli-test-{name}"


def _message_overrides(model: type[BaseModel], sentinel: str) -> dict[str, Any]:
    """Put `sentinel` wherever this model keeps its explanation: its own `message`, or a nested one.

    `PipelineResult` (the `ask` subcommand) has no top-level `message`: its explanation lives on the
    `CitedAnswer` it carries, which the printer must reach too.
    """
    if "message" in model.model_fields:
        return {"message": sentinel}
    for name, field in model.model_fields.items():
        nested = field.annotation
        if isinstance(nested, type) and issubclass(nested, BaseModel) and "message" in nested.model_fields:
            status = _statuses(nested)[0] if "status" in nested.model_fields else "ok"
            return {name: _build_report(nested, status, message=sentinel)}
    raise AssertionError(f"{model.__name__} carries no message field, nested or not")


@pytest.mark.parametrize("subcommand", sorted(AGENT_SUBCOMMANDS))
def test_subcommand_prints_the_agents_message(subcommand: str, monkeypatch: pytest.MonkeyPatch,
                                              tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """The explanation of a failed run reaches the default (non-`--json`) output.

    This is the audit's case: `MedchemReport(status="error", message="... the call timed out")` used
    to print `status: error` and nothing more.
    """
    model = REPORT_MODELS[subcommand]
    sentinel = f"explanation-for-{subcommand}: the call timed out"
    report = _build_report(model, "error", **_message_overrides(model, sentinel))

    code, fake = _run_subcommand(subcommand, report, monkeypatch, tmp_path)
    out = capsys.readouterr().out

    assert fake.calls == 1, "the agent entry point was not the thing that got patched"
    assert sentinel in out, out
    assert "status: error" in out
    assert code != 0


@pytest.mark.parametrize("subcommand", sorted(AGENT_SUBCOMMANDS))
def test_json_output_is_still_the_exact_one(subcommand: str, monkeypatch: pytest.MonkeyPatch,
                                            tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """`--json` prints the model dump and only that, so it stays the machine-readable path."""
    import json

    model = REPORT_MODELS[subcommand]
    report = _build_report(model, "error", **_message_overrides(model, "machine readable"))
    args = cli.build_parser().parse_args(["--json", *_argv_for(subcommand)])
    for helper in ("_llm", "_embedder", "_conn_factory", "_session",
                   "_identity_http", "_genomics_http", "_structure_http", "_http_cache"):
        monkeypatch.setattr(cli, helper, _Dummy())
    if subcommand == "report":  # `report` needs a runs row (19.14); fake one, as in _run_subcommand
        monkeypatch.setattr(cli, "_open_run", lambda *a, **k: "00000000-0000-4000-8000-000000000019")
        monkeypatch.setattr(cli, "_close_run", lambda *a, **k: None)
        monkeypatch.setattr(cli, "_build_logger", lambda run_id, log_file, conn_factory: (_real_build_logger(
            run_id, log_file, None)[0], None))
    agent_module, agent_name = AGENT_SUBCOMMANDS[subcommand]
    for module_name, name in _imports_of(args.func):
        if not module_name.startswith("bioagents.agents."):
            monkeypatch.setattr(importlib.import_module(module_name), name, _Dummy())
    monkeypatch.setattr(importlib.import_module(agent_module), agent_name, _FakeAgent(report))

    args.func(args, _deps(tmp_path))
    out = capsys.readouterr().out
    assert json.loads(out[out.index("{"):]) == report.model_dump(mode="json")


_SIMPLE = (str, bool, int, float)


def _simple_fields(model: type[BaseModel]) -> dict[str, Any]:
    """Field name -> a sentinel value, for every field a test can fill without touching another module.

    Only plain `str`, `bool`, `int`, `float` and `list[str]` fields: the nested models belong to the
    data layers, which other agents are editing, so `test_complex_fields_are_printed` fills those
    without constructing them.
    """
    out: dict[str, Any] = {}
    for name, field in model.model_fields.items():
        if name == "status":
            continue
        annotation = field.annotation
        if typing.get_origin(annotation) is typing.Literal:
            continue
        if annotation is bool:
            out[name] = True
        elif annotation is int:
            out[name] = 4242
        elif annotation is float:
            out[name] = 42.25
        elif annotation is str:
            out[name] = f"sentinel-{name}-value"
        elif annotation == list[str]:
            out[name] = [f"sentinel-{name}-entry"]
    return out


@pytest.mark.parametrize("subcommand", sorted(REPORT_MODELS))
def test_every_simple_field_of_a_report_is_printed(subcommand: str,
                                                   capsys: pytest.CaptureFixture[str]) -> None:
    """Every plain field a report model declares appears in the default output, with its value.

    The old printer knew nine names, so agent 14's `coverage` and `licence`, agent 5's
    `denominator_note` and every `message` were invisible. This test reads the model, not a list.
    """
    model = REPORT_MODELS[subcommand]
    filled = _simple_fields(model)
    assert filled, f"{model.__name__} has no plain fields; this test would be vacuous"
    report = _build_report(model, _statuses(model)[0], **filled)

    cli._print_result(report, as_json=False)
    out = capsys.readouterr().out

    for name, value in filled.items():
        assert name in out, f"{model.__name__}.{name} was not printed:\n{out}"
        expected = value[0] if isinstance(value, list) else str(value)
        assert str(expected) in out, f"{model.__name__}.{name} printed no value:\n{out}"
    # A Literal field (e.g. `literature_status`) shows its value too, not just the name.
    for name, field in model.model_fields.items():
        if typing.get_origin(field.annotation) is typing.Literal and name != "status":
            assert f"{name}: {getattr(report, name)}" in out, out


def _complex_fields(model: type[BaseModel]) -> list[str]:
    """The fields holding lists of records or a nested model -- the ones the audit found hidden."""
    simple = set(_simple_fields(model))
    return [n for n in model.model_fields if n != "status" and n not in simple
            and typing.get_origin(model.model_fields[n].annotation) is not typing.Literal]


@pytest.mark.parametrize("subcommand", sorted(REPORT_MODELS))
def test_every_complex_field_of_a_report_is_printed(subcommand: str,
                                                    capsys: pytest.CaptureFixture[str]) -> None:
    """Agent 6's `verdicts`, agent 12's `rankings`, agent 14's `landscapes`, every `claims`: shown.

    `model_construct` puts a sentinel straight into each field without validating it, so this test
    does not build (or depend on) the data-layer models the fields really hold -- those live in
    modules other agents are changing. The printer is what is under test here.
    """
    model = REPORT_MODELS[subcommand]
    names = _complex_fields(model)
    assert names, f"{model.__name__} has no record fields; this test would be vacuous"
    for name in names:
        annotation = model.model_fields[name].annotation
        sentinel = f"sentinel-{name}-record"
        value: Any = [sentinel] if typing.get_origin(annotation) in (list, tuple, set) else {"it": sentinel}
        report = model.model_construct(status=_statuses(model)[0], **{name: value})

        cli._print_result(report, as_json=False)
        out = capsys.readouterr().out
        assert name in out, f"{model.__name__}.{name} was not printed:\n{out}"
        assert sentinel in out, f"{model.__name__}.{name} printed no value:\n{out}"


def test_a_long_list_is_capped_and_says_so(capsys: pytest.CaptureFixture[str]) -> None:
    """A report with hundreds of records stays readable, and the output says where the rest are."""
    model = REPORT_MODELS["trials"]
    report = model.model_construct(status="ok", nct_ids=[f"NCT{i:08d}" for i in range(50)])
    cli._print_result(report, as_json=False)
    out = capsys.readouterr().out
    assert "nct_ids (50):" in out
    assert "NCT00000000" in out
    assert f"... {50 - cli._MAX_ITEMS} more item(s); --json prints all" in out
    assert "NCT00000049" not in out


def test_a_result_that_is_not_a_model_is_still_printed(capsys: pytest.CaptureFixture[str]) -> None:
    """The fallback path: anything an agent hands back that is not a pydantic model is shown whole."""
    cli._print_result({"unexpected": "shape-of-answer"}, as_json=False)
    out = capsys.readouterr().out
    assert "shape-of-answer" in out


# ------------------------------------------------------- defect 2: the exit code must follow the status


def test_the_status_sets_match_the_models() -> None:
    """Every status the eleven report models can emit is classified in `cli`, and none is invented.

    Both directions matter: an unclassified status would fall through to "failed" silently (so a
    legitimate new outcome would look like a failure), and a status in `cli` that no model emits is
    a guess about an agent's behaviour.
    """
    classified = cli._STATUS_OK | cli._STATUS_NOTHING | cli._STATUS_FAILED
    emitted = {status for model in REPORT_MODELS.values() for status in _statuses(model)}
    assert emitted - classified == set(), f"unclassified statuses: {emitted - classified}"
    assert classified - emitted == set(), f"classified but emitted by no report: {classified - emitted}"


@pytest.mark.parametrize("subcommand", sorted(AGENT_SUBCOMMANDS))
def test_exit_code_follows_every_status_the_model_can_emit(subcommand: str, monkeypatch: pytest.MonkeyPatch,
                                                           tmp_path: Path) -> None:
    """`ok`/`not_found` exit 0; a refusal, a timeout, `max_steps` or `unsupported` exit non-zero."""
    model = REPORT_MODELS[subcommand]
    for status in _statuses(model):
        report = _build_report(model, status)
        code, fake = _run_subcommand(subcommand, report, monkeypatch, tmp_path)
        assert fake.calls == 1
        if status in cli._STATUS_OK or status in cli._STATUS_NOTHING:
            assert code == 0, f"{subcommand} status {status!r} should succeed, got {code}"
        else:
            assert code != 0, f"{subcommand} status {status!r} should fail, got {code}"


@pytest.mark.parametrize("subcommand", sorted(AGENT_SUBCOMMANDS))
def test_a_refused_run_exits_non_zero(subcommand: str, monkeypatch: pytest.MonkeyPatch,
                                      tmp_path: Path) -> None:
    """The case the owner cares about: a guard refused the run and a script must be able to see it."""
    report = _build_report(REPORT_MODELS[subcommand], "refused")
    code, _ = _run_subcommand(subcommand, report, monkeypatch, tmp_path)
    assert code != 0


@pytest.mark.parametrize("status,expected", [("ok", 0), ("refused", 1), ("error", 1)])
def test_main_returns_the_code_the_process_exits_with(status: str, expected: int,
                                                      monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
                                                      capsys: pytest.CaptureFixture[str]) -> None:
    """`__main__` does `sys.exit(main())`, so the code must survive `main`'s own wiring.

    `--cache-dir`, `--work-dir` and `--env-file` are pointed at the test's tmp_path: `main` creates
    those directories, and it must not create them in the repository.
    """
    subcommand = "trials"
    report = _build_report(REPORT_MODELS[subcommand], status)
    for helper in ("_llm", "_embedder", "_conn_factory", "_session",
                   "_identity_http", "_genomics_http", "_structure_http", "_http_cache"):
        monkeypatch.setattr(cli, helper, _Dummy())
    agent_module, agent_name = AGENT_SUBCOMMANDS[subcommand]
    func = _subparsers()[subcommand].get_default("func")
    for module_name, name in _imports_of(func):
        if not module_name.startswith("bioagents.agents."):
            monkeypatch.setattr(importlib.import_module(module_name), name, _Dummy())
    monkeypatch.setattr(importlib.import_module(agent_module), agent_name, _FakeAgent(report))

    code = cli.main([
        "--env-file", str(tmp_path / "no-such.env"),
        "--cache-dir", str(tmp_path / "cache"),
        "--work-dir", str(tmp_path / "work"),
        *_argv_for(subcommand),
    ])
    capsys.readouterr()
    assert code == expected


def test_an_unknown_status_is_a_failure_not_a_success(capsys: pytest.CaptureFixture[str]) -> None:
    """A status no model declares today must not map to success; it says so on stderr."""

    class _Odd:
        status = "something-new"

    assert cli._exit_code(_Odd()) != 0
    assert "something-new" in capsys.readouterr().err


def test_a_result_without_a_status_is_a_failure() -> None:
    """Every report model requires `status`; a result without one is a bug, not a successful run."""

    class _NoStatus:
        pass

    assert cli._exit_code(_NoStatus()) != 0


# ---------------------------------------------- the doctor's detail line must not echo a secret


def test_doctor_masks_a_connection_string_in_a_database_error(monkeypatch: pytest.MonkeyPatch,
                                                              tmp_path: Path,
                                                              capsys: pytest.CaptureFixture[str]) -> None:
    """`Settings.dsn()` carries the Postgres password, so a psycopg error echoing it must be masked.

    The password here is a made-up string; no real secret is read, printed or asserted on.
    """
    fake_password = "not-a-real-password"  # noqa: S105 - an obviously fake value for this test

    def boom(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError(
            f'connection failed: "postgresql://postgres:{fake_password}@127.0.0.1:5432/bioagents"'
        )

    import bioagents.db.connection as connection

    monkeypatch.setattr(connection, "connect", boom)
    monkeypatch.setattr(cli, "_embedder", _Dummy())

    args = cli.build_parser().parse_args(["doctor"])
    code = args.func(args, _deps(tmp_path))
    out = capsys.readouterr().out

    assert fake_password not in out, "the doctor printed the password from a connection string"
    assert "[REDACTED]" in out
    assert code != 0  # the database was unreachable, so the doctor must not report everything ready


def test_doctor_reports_key_presence_only(monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
                                          capsys: pytest.CaptureFixture[str]) -> None:
    """The configuration block says `set` or `missing` for a key, never its value or length."""
    fake_key = "sk-ant-not-a-real-key-0123456789"  # noqa: S105 - an obviously fake value

    import bioagents.db.connection as connection

    monkeypatch.setattr(connection, "connect", _Dummy())
    monkeypatch.setattr(cli, "_embedder", _Dummy())
    deps = cli.Deps(settings=_settings().model_copy(update={"anthropic_api_key": _secret(fake_key)}),
                    cache_dir=tmp_path / "cache", work_dir=tmp_path / "work")

    args = cli.build_parser().parse_args(["doctor"])
    args.func(args, deps)
    out = capsys.readouterr().out

    assert fake_key not in out
    assert str(len(fake_key)) not in out.split("configuration")[1].split("database")[0]
    assert "ANTHROPIC_API_KEY" in out and "set" in out


def _secret(value: str) -> Any:
    from pydantic import SecretStr

    return SecretStr(value)


def test_report_with_no_runs_row_stops_before_any_agent_call(monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
                                                             capsys: pytest.CaptureFixture[str]) -> None:
    """Review of 19.14: agent 19's ledger references the runs row, so `report` refuses to run without one
    (an empty report would otherwise read as "nothing found"). Twin: with a row, the agent is called."""
    import bioagents.agents.orchestrator as orch

    calls: list[Any] = []
    monkeypatch.setattr(orch, "write_report", lambda *a, **k: calls.append(1))
    for helper in ("_llm", "_embedder", "_conn_factory"):
        monkeypatch.setattr(cli, helper, _Dummy())
    monkeypatch.setattr(cli, "_open_run", lambda *a, **k: None)
    args = cli.build_parser().parse_args(["report", "Is TREM2 a good therapeutic target?"])
    assert args.func(args, _deps(tmp_path)) == 1
    assert calls == []
    assert "could not record the report run" in capsys.readouterr().err
