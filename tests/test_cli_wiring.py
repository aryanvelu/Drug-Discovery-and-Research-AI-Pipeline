"""The CLI calls each agent with a call shape the agent accepts, and hands it clients that reach its hosts.

Two defects in `bioagents.cli` (fixed in c4747ca) got past `test_cli.py`, `test_cli_recording.py` and
`test_cli_curation_gates.py`, because those files replace every agent with a fake that takes `*args, **kwargs`
and every client factory with a dummy:

(a) `cmd_transcripts` passed `gene` positionally; `analyse_transcripts` takes it keyword-only, so every live
    run raised "too many positional arguments" before the agent started.
(b) agents 7, 8 and 9 were given generic HTTP clients whose host allow-lists lack the hosts they need
    (CELLxGENE, rest.ensembl.org, the variant normalisers), and a gnomAD client spaced below
    `Settings.gnomad_min_interval_s`, which agent 7's tool builder refuses.

So this file does neither. Each agent entry point is replaced by `_BindingStub`, which binds the call against
`inspect.signature` of the REAL function (a wrong shape raises TypeError exactly as the real call would), and
the subcommand runs with its REAL client factories, cache helpers and identity/structure clients -- built, never
called, so nothing touches the network. Only the LLM, the embedder and the database are fakes. The clients the
stub receives are then checked through `GenomicsHTTPClient._check_url`, the gate every request passes through.

The subcommands come off the real parser (`tests/test_cli.py::AGENT_SUBCOMMANDS`), so a new agent subcommand is
bound-checked here without being listed. The hosts each agent needs are hand-written on purpose: they are the
requirement, and must not be read off the code under test.
"""
from __future__ import annotations

import importlib
import inspect
from pathlib import Path
from typing import Any

import pytest

import bioagents.steplog as steplog
from bioagents import cli
from bioagents.agents.transcript_analyst import analyse_transcripts
from bioagents.genomics.cache import GenomicsHTTPClient, HttpCache
from bioagents.variants.gnomad import GnomadHTTPClient
from bioagents.variants.tools import _make_support, make_variant_interpreter_tools
from tests.test_cli import AGENT_SUBCOMMANDS, REPORT_MODELS, _argv_for, _build_report, _deps, _Dummy

# ------------------------------------------------------------------------------------------- the fakes


class _NoDatabase(RuntimeError):
    """Raised by the fake connection factory: these tests run with no Postgres."""


def _no_db() -> Any:
    raise _NoDatabase("no database in the CLI wiring tests")


class _NullSink:
    """Stands in for `steplog.PostgresSink` (only `ask` builds one unconditionally); stores nothing."""

    def __init__(self, conn_factory: Any) -> None:
        self.conn_factory = conn_factory

    def write(self, record: Any) -> None:
        return None

    def close(self) -> None:
        return None


class _BindingStub:
    """An agent entry point that accepts exactly the call shapes the real one accepts.

    `inspect.signature(real).bind(*args, **kwargs)` raises TypeError for a missing required argument, a
    surplus positional, a keyword-only parameter passed positionally or an unknown keyword -- the same
    TypeError the real call raises before its body runs. The error is kept for the assertion message and
    re-raised, so the subcommand fails the way a live run would.
    """

    def __init__(self, real: Any, report: Any) -> None:
        self.real = real
        self.signature = inspect.signature(real)
        self.report = report
        self.calls = 0
        self.bound: inspect.BoundArguments | None = None
        self.error: TypeError | None = None

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        self.calls += 1
        try:
            self.bound = self.signature.bind(*args, **kwargs)
        except TypeError as exc:
            self.error = exc
            raise
        return self.report


def _run_wired(cli_module: Any, subcommand: str, monkeypatch: pytest.MonkeyPatch,
               tmp_path: Path) -> tuple[int | None, _BindingStub]:
    """Run `cli_module`'s real cmd_* for `subcommand` with a binding stub as the agent; (exit code, stub).

    The exit code is None when the subcommand raised the stub's TypeError (the call shape was wrong).
    Real: the parser, `_run_recorded`, `_http_cache`, `_genomics_http`, `_identity_http`, `_structure_http`,
    `_session` and every client factory the subcommand imports. Fake: `_llm`, `_embedder`, the database.
    """
    args = cli.build_parser().parse_args(_argv_for(subcommand))
    func = getattr(cli_module, args.func.__name__)
    monkeypatch.setattr(cli_module, "_llm", lambda settings: _Dummy())
    monkeypatch.setattr(cli_module, "_embedder", lambda settings: _Dummy())
    monkeypatch.setattr(cli_module, "_conn_factory", lambda settings: _no_db)
    monkeypatch.setattr(steplog, "PostgresSink", _NullSink)
    if subcommand == "report":  # `report` needs a runs row (19.14: agent 19's ledger references it); fake one
        monkeypatch.setattr(cli_module, "_open_run", lambda *a, **k: "00000000-0000-4000-8000-000000000019")
        monkeypatch.setattr(cli_module, "_close_run", lambda *a, **k: None)

    module_name, func_name = AGENT_SUBCOMMANDS[subcommand]
    module = importlib.import_module(module_name)
    real = getattr(module, func_name)
    if isinstance(real, _BindingStub):  # never wrap a stub left by another patch
        real = real.real
    stub = _BindingStub(real, _build_report(REPORT_MODELS[subcommand], "ok"))
    monkeypatch.setattr(module, func_name, stub)
    try:
        code = func(args, _deps(tmp_path))
    except TypeError:
        if stub.error is None:
            raise  # a TypeError from somewhere other than the agent call: a real failure, not a shape error
        code = None
    return code, stub


def _allows(client: Any, host: str) -> bool:
    """True when the client's host allow-list lets an https request to `host` through (no request is made)."""
    assert isinstance(client, GenomicsHTTPClient), f"{type(client).__name__} has no GenomicsHTTPClient host gate"
    try:
        client._check_url(f"https://{host}/")  # noqa: SLF001 - the gate every get/post passes through
    except ValueError:
        return False
    return True


# ------------------------------------------------------------------- 1. the call shape each agent accepts


def test_every_agent_subcommand_is_enumerated() -> None:
    """The parametrisation below is the parser's own list; the three subcommands c4747ca fixed are in it."""
    assert {"variant", "transcripts", "singlecell"} <= set(AGENT_SUBCOMMANDS)
    assert len(AGENT_SUBCOMMANDS) >= 11, AGENT_SUBCOMMANDS


@pytest.mark.parametrize("subcommand", sorted(AGENT_SUBCOMMANDS))
def test_the_cli_calls_the_agent_with_a_shape_its_signature_accepts(subcommand: str, monkeypatch: pytest.MonkeyPatch,
                                                                     tmp_path: Path, capsys: Any) -> None:
    code, stub = _run_wired(cli, subcommand, monkeypatch, tmp_path)
    capsys.readouterr()

    assert stub.calls == 1, f"{subcommand}: the agent entry point was not called (patch target wrong?)"
    assert stub.error is None, f"{subcommand}: the CLI's call does not bind to {stub.real.__qualname__}: {stub.error}"
    assert stub.bound is not None
    assert code == 0, f"{subcommand}: exit code {code} for an ok report"


@pytest.mark.parametrize("subcommand", sorted(AGENT_SUBCOMMANDS))
def test_every_http_client_the_agent_receives_is_a_real_client(subcommand: str, monkeypatch: pytest.MonkeyPatch,
                                                                tmp_path: Path, capsys: Any) -> None:
    """A parameter named `*http` is given a built client, never None or a placeholder."""
    _, stub = _run_wired(cli, subcommand, monkeypatch, tmp_path)
    capsys.readouterr()
    assert stub.bound is not None, stub.error
    for name, value in stub.bound.arguments.items():
        if name.endswith("http") and value is not None:
            assert not isinstance(value, _Dummy), f"{subcommand}: {name} is a test dummy, not a real client"


def test_refused_twin_the_old_positional_gene_does_not_bind() -> None:
    """The pre-c4747ca call shape (gene positional) is refused by analyse_transcripts' real signature."""
    stub = _BindingStub(analyse_transcripts, report=None)
    common = ("llm", "conn_factory", "embedder", "http", "identity_http", "Which isoforms of APOE?")
    with pytest.raises(TypeError, match="too many positional arguments"):
        stub(*common, "APOE", settings="s", session="r", cache_dir=Path("."))
    assert stub.bound is None

    # Accepted twin: the same arguments with gene by keyword bind.
    stub(*common, gene="APOE", settings="s", session="r", cache_dir=Path("."))
    assert stub.bound is not None and stub.bound.arguments["gene"] == "APOE"


def test_refused_twin_a_keyword_only_gene_signature_rejects_positional() -> None:
    """The stub mechanism itself, on a hand-written keyword-only signature: positional gene is refused."""

    def agent(llm: Any, question: str, *, gene: str, settings: Any) -> None:  # pragma: no cover - never run
        raise AssertionError("the stub must not run the real function")

    stub = _BindingStub(agent, report="report")
    with pytest.raises(TypeError):
        stub("llm", "q", "APOE", settings=None)
    assert stub("llm", "q", gene="APOE", settings=None) == "report"


def test_refused_twin_the_binding_stub_reports_through_run_wired(monkeypatch: pytest.MonkeyPatch,
                                                                 tmp_path: Path, capsys: Any) -> None:
    """When the agent's signature cannot take the CLI's call, `_run_wired` reports it (it is not swallowed)."""
    module_name, func_name = AGENT_SUBCOMMANDS["transcripts"]
    module = importlib.import_module(module_name)

    def narrower(llm: Any, conn_factory: Any, embedder: Any, http: Any, identity_http: Any,
                 question: str, *, settings: Any) -> Any:  # pragma: no cover - never run; no `gene` keyword
        raise AssertionError

    monkeypatch.setattr(module, func_name, narrower)
    code, stub = _run_wired(cli, "transcripts", monkeypatch, tmp_path)
    capsys.readouterr()
    assert code is None
    assert stub.error is not None and "gene" in str(stub.error)


# --------------------------------------------------------------- 2. the clients reach the hosts they need

#: (subcommand, the agent's parameter, a host that client must reach). Hand-written: this is the requirement.
REQUIRED_HOSTS = [
    ("singlecell", "cxg_http", "api.cellxgene.cziscience.com"),   # CELLxGENE curation API
    ("singlecell", "http", "rest.genenames.org"),                  # HGNC
    ("singlecell", "http", "gtexportal.org"),                      # GTEx
    ("transcripts", "http", "rest.ensembl.org"),                   # Ensembl REST
    ("transcripts", "http", "ftp.ncbi.nlm.nih.gov"),               # MANE summary file
    ("transcripts", "http", "gtexportal.org"),                     # tissue isoform usage
    ("transcripts", "identity_http", "rest.genenames.org"),        # HGNC
    ("variant", "http", "reg.genome.network"),                     # ClinGen Allele Registry
    ("variant", "http", "rest.variantvalidator.org"),              # VariantValidator
    ("variant", "http", "mutalyzer.nl"),                           # Mutalyzer (tie-break)
    ("variant", "http", "eutils.ncbi.nlm.nih.gov"),                # ClinVar
    ("variant", "http", "rest.ensembl.org"),                       # VEP
    ("variant", "http", "rest.genenames.org"),                     # HGNC
    ("variant", "gnomad_http", "gnomad.broadinstitute.org"),       # gnomAD r4
]


@pytest.mark.parametrize(("subcommand", "parameter", "host"), REQUIRED_HOSTS)
def test_the_client_the_agent_receives_reaches_its_host(subcommand: str, parameter: str, host: str,
                                                        monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
                                                        capsys: Any) -> None:
    _, stub = _run_wired(cli, subcommand, monkeypatch, tmp_path)
    capsys.readouterr()
    assert stub.bound is not None, stub.error
    client = stub.bound.arguments[parameter]
    assert _allows(client, host), f"{subcommand}: the {parameter} client cli.py builds cannot reach {host}"


def test_the_gnomad_client_is_spaced_by_settings(monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
                                                 capsys: Any) -> None:
    _, stub = _run_wired(cli, "variant", monkeypatch, tmp_path)
    capsys.readouterr()
    assert stub.bound is not None, stub.error
    gnomad = stub.bound.arguments["gnomad_http"]
    settings = stub.bound.arguments["settings"]
    assert isinstance(gnomad, GnomadHTTPClient)
    assert gnomad.min_interval_s >= settings.gnomad_min_interval_s
    assert settings.gnomad_min_interval_s > 1.0, "the fixture's settings must carry gnomAD's real spacing"


def test_refused_twin_the_generic_genomics_client_cannot_reach_the_agents_hosts(tmp_path: Path) -> None:
    """The client c4747ca replaced really is refused: the host checks above are not vacuous."""
    generic = cli._genomics_http(_deps(tmp_path))  # noqa: SLF001
    assert _allows(generic, "rest.genenames.org")  # accepted twin: it does reach its own hosts
    for host in ("api.cellxgene.cziscience.com", "rest.ensembl.org", "reg.genome.network",
                 "rest.variantvalidator.org", "mutalyzer.nl", "gnomad.broadinstitute.org"):
        assert not _allows(generic, host), f"the generic genomics client unexpectedly allows {host}"
    # The old `_genomics_http(deps, "cellxgene")` differed only in its cache directory: same refusal.
    assert not _allows(cli._genomics_http(_deps(tmp_path), "cellxgene"), "api.cellxgene.cziscience.com")  # noqa: SLF001


def test_refused_twin_the_cellxgene_client_reaches_nothing_else(monkeypatch: pytest.MonkeyPatch,
                                                                tmp_path: Path, capsys: Any) -> None:
    _, stub = _run_wired(cli, "singlecell", monkeypatch, tmp_path)
    capsys.readouterr()
    assert stub.bound is not None, stub.error
    cxg = stub.bound.arguments["cxg_http"]
    for host in ("rest.genenames.org", "rest.ensembl.org", "evil.example.com"):
        assert not _allows(cxg, host), host


def test_refused_twin_the_old_gnomad_client_is_spaced_too_tightly(tmp_path: Path) -> None:
    """The pre-c4747ca construction, `GnomadHTTPClient(cache=...)`, keeps the 0.34 s default spacing."""
    settings = _deps(tmp_path).settings
    old = GnomadHTTPClient(cache=HttpCache(tmp_path / "gnomad"))
    assert old.min_interval_s < settings.gnomad_min_interval_s


# ------------------------------------------------- 3. agent 7's tool builder accepts the clients cli.py builds


def test_the_variant_tools_accept_the_clients_cli_builds(monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
                                                         capsys: Any) -> None:
    _, stub = _run_wired(cli, "variant", monkeypatch, tmp_path)
    capsys.readouterr()
    assert stub.bound is not None, stub.error
    arguments = stub.bound.arguments
    settings = arguments["settings"]
    support = _make_support(arguments["http"], arguments["gnomad_http"], settings,
                            arguments.get("structure_http"), lambda: None)
    assert support.gnomad_http is arguments["gnomad_http"]
    tools = make_variant_interpreter_tools(arguments["http"], arguments["gnomad_http"], settings=settings,
                                           structure_http=arguments.get("structure_http"))
    assert len(tools) == 7


def test_refused_twin_the_variant_tools_refuse_the_old_clients(tmp_path: Path) -> None:
    """What cmd_variant passed before c4747ca: the builder refuses both clients, for the reason expected."""
    deps = _deps(tmp_path)
    generic = cli._genomics_http(deps)  # noqa: SLF001
    old_gnomad = GnomadHTTPClient(cache=HttpCache(tmp_path / "gnomad"))
    with pytest.raises(ValueError, match="gnomad_min_interval_s"):
        _make_support(generic, old_gnomad, deps.settings, None, lambda: None)
    with pytest.raises(ValueError, match="gnomad_min_interval_s"):
        make_variant_interpreter_tools(generic, old_gnomad, settings=deps.settings)
    # And a client that is not a GnomadHTTPClient at all is refused by type.
    with pytest.raises(TypeError, match="GnomadHTTPClient"):
        _make_support(generic, generic, deps.settings, None, lambda: None)
