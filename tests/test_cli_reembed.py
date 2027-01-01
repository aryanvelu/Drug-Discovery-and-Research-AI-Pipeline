"""`reembed`'s two gates: nothing is cleared without `--yes`, and a bad `--batch-size` stops before that.

Clearing every embedding is irreversible -- the vectors only come back by paying to compute them again --
so these are the checks that stand in front of the destructive path. Neither test reaches it: no OpenAI
call and no Postgres. `cli._embedder` is replaced by a trap that fails if an embedder is built at all, and
`connect` hands out a recording fake whose cursor answers the two count queries and refuses anything else,
so the command is pinned on the statements it actually ran.
"""
from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from bioagents import cli
from bioagents.config import Settings
from tests.retrieval.helpers import FakeConnection

TOTAL = 7      # chunks in the table
EMBEDDED = 5   # of which this many already hold a vector

COUNT_ALL = "SELECT count(*) AS n FROM chunks"
COUNT_NULL = "SELECT count(*) AS n FROM chunks WHERE embedding IS NULL"


def counts_responder(total: int = TOTAL, embedded: int = EMBEDDED) -> Callable[[str, Any], list[dict[str, int]]]:
    """Answers the two counts `reembed` reads, and fails the test on any other statement."""

    def respond(sql: str, params: Any) -> list[dict[str, int]]:
        if sql == COUNT_NULL:
            return [{"n": total - embedded}]
        if sql == COUNT_ALL:
            return [{"n": total}]
        raise AssertionError(f"reembed ran unexpected SQL: {sql!r}")

    return respond


@pytest.fixture
def conn() -> FakeConnection:
    return FakeConnection(counts_responder())


@pytest.fixture
def deps(tmp_path: Path) -> cli.Deps:
    return cli.Deps(settings=Settings(), cache_dir=tmp_path / "cache", work_dir=tmp_path / "work")


@pytest.fixture
def no_embedder(monkeypatch: pytest.MonkeyPatch) -> None:
    """An embedder is built only past `--yes`; building one before that could mean a paid call."""

    def trap(settings: Settings) -> Any:
        raise AssertionError("reembed built an embedder")

    monkeypatch.setattr(cli, "_embedder", trap)


@pytest.fixture
def connects(monkeypatch: pytest.MonkeyPatch, conn: FakeConnection) -> list[tuple[Any, ...]]:
    """Records every `connect(...)` call and hands back the recording fake instead of a database."""
    import bioagents.db.connection as connection

    calls: list[tuple[Any, ...]] = []

    def fake_connect(*args: Any, **kwargs: Any) -> FakeConnection:
        calls.append((args, kwargs))
        return conn

    monkeypatch.setattr(connection, "connect", fake_connect)
    return calls


@pytest.fixture
def no_connection(monkeypatch: pytest.MonkeyPatch) -> list[tuple[Any, ...]]:
    """`connect` raises: a test using this fixture asserts the command never reached a database."""
    import bioagents.db.connection as connection

    calls: list[tuple[Any, ...]] = []

    def trap(*args: Any, **kwargs: Any) -> Any:
        calls.append((args, kwargs))
        raise AssertionError("reembed opened a connection")

    monkeypatch.setattr(connection, "connect", trap)
    return calls


_KEEP = object()  # a sentinel, so `batch_size=None` can itself be tested as a bad value


def run_reembed(deps: cli.Deps, *argv: str, batch_size: Any = _KEEP) -> int:
    """Parse a real `reembed` command line and run it; `batch_size` overrides what argparse produced."""
    args = cli.build_parser().parse_args(["reembed", *argv])
    if batch_size is not _KEEP:
        args.batch_size = batch_size
    return args.func(args, deps)


# ================================================================== without --yes: counted, never changed


def test_without_yes_it_reports_the_counts_and_writes_nothing(
    conn: FakeConnection, deps: cli.Deps, connects: list[Any], no_embedder: None,
    capsys: pytest.CaptureFixture[str],
) -> None:
    code = run_reembed(deps)
    out = capsys.readouterr().out
    assert code == 2
    # Only the two counts were read: no UPDATE, no ALTER, no migration, and no commit.
    assert conn.statements == [COUNT_ALL, COUNT_NULL]
    assert conn.events == []
    assert conn.closed
    # What it would re-embed with, so the operator can judge before saying yes.
    assert f"embedder {deps.settings.embedder}, {deps.settings.embedding_dim} dims" in out
    assert f"{TOTAL} in total, {EMBEDDED} with an embedding, {TOTAL - EMBEDDED} without" in out
    assert f"would clear {EMBEDDED} embedding(s)" in out
    assert "nothing was changed" in out


def test_it_asks_for_a_connection_with_no_statement_timeout(
    deps: cli.Deps, connects: list[Any], no_embedder: None, capsys: pytest.CaptureFixture[str],
) -> None:
    # Rebuilding the HNSW index outlasts the default 30 s statement timeout, so the command must ask for
    # none; being cancelled halfway through the migration would leave the index dropped.
    run_reembed(deps)
    assert len(connects) == 1
    args, kwargs = connects[0]
    assert args == ()
    assert kwargs["settings"] is deps.settings
    assert kwargs["statement_timeout_ms"] is None


def test_the_batch_size_it_would_use_is_the_one_asked_for(
    deps: cli.Deps, connects: list[Any], no_embedder: None, capsys: pytest.CaptureFixture[str],
) -> None:
    assert run_reembed(deps, "--batch-size", "32") == 2
    assert "batches of 32" in capsys.readouterr().out


# ========================================================== --batch-size: refused before any connection


@pytest.mark.parametrize("bad", [0, -1, 513, 1000, True, 1.5, "64", None], ids=repr)
def test_a_batch_size_outside_1_to_512_exits_2_before_connecting(
    deps: cli.Deps, no_connection: list[Any], no_embedder: None,
    capsys: pytest.CaptureFixture[str], bad: Any,
) -> None:
    # `--yes` is passed on purpose: the argument check has to come before the destructive path, not after.
    code = run_reembed(deps, "--yes", batch_size=bad)
    captured = capsys.readouterr()
    assert code == 2
    assert "--batch-size must be a whole number between 1 and 512." in captured.err
    assert no_connection == []  # nothing was cleared, because nothing was connected to
    assert captured.out == ""


@pytest.mark.parametrize("size", [1, 64, 512])
def test_a_batch_size_inside_the_range_is_accepted(
    deps: cli.Deps, connects: list[Any], no_embedder: None,
    capsys: pytest.CaptureFixture[str], size: int,
) -> None:
    """The accepted twin: the bounds themselves pass the check and reach the `--yes` gate instead."""
    code = run_reembed(deps, "--batch-size", str(size))
    captured = capsys.readouterr()
    assert code == 2
    assert "--batch-size" not in captured.err
    assert f"batches of {size}" in captured.out
    assert len(connects) == 1


def test_a_batch_size_that_is_not_a_number_is_refused_by_the_parser() -> None:
    with pytest.raises(SystemExit) as exc:
        cli.build_parser().parse_args(["reembed", "--batch-size", "many"])
    assert exc.value.code == 2
