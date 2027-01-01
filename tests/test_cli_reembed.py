"""`reembed`: the two gates in front of the destructive path, and then the destructive path itself.

Clearing every embedding is irreversible -- the vectors only come back by paying to compute them again --
so the first half of this file covers the checks that stand in front of it (no `--yes`, a bad
`--batch-size`). Neither of those tests reaches the destructive path: no OpenAI call and no Postgres.
`cli._embedder` is replaced by a trap that fails if an embedder is built at all, and `connect` hands out a
recording fake whose cursor answers the two count queries and refuses anything else, so the command is
pinned on the statements it actually ran.

The second half (from "the destructive path" below) runs `--yes` to the end against `FakeChunks`, a stand-in
chunks table that keeps committed and uncommitted state apart and records an ordered timeline. What is
asserted there is the order (the embedder is built, then the clear, then the migration), the commit after
every batch, which rows a resume touches, what survives a failed batch, and what the refusals leave intact.
Still no OpenAI call and no Postgres.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest

from bioagents import cli
from bioagents.config import Settings
from bioagents.llm.errors import LLMAuthError
from bioagents.retrieval.embedder import FakeEmbedder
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


# ============================================================== the destructive path: `reembed --yes`

SELECT_PENDING = "SELECT id, text FROM chunks WHERE embedding IS NULL ORDER BY id LIMIT %s"
CLEAR = "UPDATE chunks SET embedding = NULL WHERE embedding IS NOT NULL"
WRITE_ONE = "UPDATE chunks SET embedding = %s WHERE id = %s"


def chunk_text(chunk_id: int) -> str:
    """The text the fake table holds for a chunk; the embedder is checked against exactly these."""
    return f"Text of chunk {chunk_id}."


def old_vector(chunk_id: int) -> list[float]:
    """A vector that was in the table before the run, recognisable so a survivor can be told from a rewrite."""
    return [float(chunk_id)] * 3


def vector_values(stored: Any) -> list[float]:
    """The numbers inside whatever the UPDATE handed the driver (a pgvector Vector, or a plain list)."""
    return list(stored.to_list()) if hasattr(stored, "to_list") else list(stored)


class FakeChunks:
    """A stand-in chunks table that keeps committed and uncommitted state apart and records an ordered timeline.

    `reembed`'s safety argument is entirely about order and about what survives an interruption, so both are
    recorded: `timeline` is every statement, commit, rollback, close and out-of-band call in the order they
    happened, and `committed` is what a run killed at this instant would leave behind. Any statement the
    command was not supposed to run fails the test rather than being quietly answered.
    """

    def __init__(self, chunks: dict[int, list[float] | None]) -> None:
        self._committed: dict[int, Any] = dict(chunks)
        self._live: dict[int, Any] = dict(chunks)
        self.timeline: list[str] = []
        self.executed: list[tuple[str, Any]] = []
        self.limits: list[Any] = []
        self.writes: list[tuple[int, Any]] = []
        self.closed = False

    @property
    def committed(self) -> dict[int, Any]:
        """What is durably stored right now: id -> the stored vector, or None."""
        return dict(self._committed)

    @property
    def committed_null_ids(self) -> list[int]:
        return sorted(cid for cid, value in self._committed.items() if value is None)

    @property
    def committed_vector_ids(self) -> list[int]:
        return sorted(cid for cid, value in self._committed.items() if value is not None)

    @property
    def statements(self) -> list[str]:
        return [sql for sql, _ in self.executed]

    def note(self, event: str) -> None:
        """Record something that happened outside a statement (building the embedder, the migration)."""
        self.timeline.append(event)

    def run(self, sql: str, params: Any) -> list[dict[str, Any]]:
        self.executed.append((sql, params))
        if sql == COUNT_ALL:
            self.timeline.append("count:all")
            return [{"n": len(self._live)}]
        if sql == COUNT_NULL:
            self.timeline.append("count:null")
            return [{"n": sum(1 for value in self._live.values() if value is None)}]
        if sql == SELECT_PENDING:
            assert isinstance(params, tuple) and len(params) == 1, f"bad LIMIT parameters: {params!r}"
            limit = params[0]
            assert isinstance(limit, int) and not isinstance(limit, bool), f"LIMIT is not an int: {limit!r}"
            self.limits.append(limit)
            ids = sorted(cid for cid, value in self._live.items() if value is None)[:limit]
            self.timeline.append("select:" + ",".join(str(cid) for cid in ids))
            return [{"id": cid, "text": chunk_text(cid)} for cid in ids]
        if sql == CLEAR:
            cleared = [cid for cid, value in self._live.items() if value is not None]
            for cid in cleared:
                self._live[cid] = None
            self.timeline.append(f"clear:{len(cleared)}")
            return []
        if sql == WRITE_ONE:
            assert isinstance(params, tuple) and len(params) == 2, f"bad UPDATE parameters: {params!r}"
            vector, chunk_id = params
            assert chunk_id in self._live, f"reembed wrote to a chunk that does not exist: {chunk_id!r}"
            self.writes.append((chunk_id, vector))
            self._live[chunk_id] = vector
            self.timeline.append(f"write:{chunk_id}")
            return []
        raise AssertionError(f"reembed ran unexpected SQL: {sql!r}")

    def cursor(self) -> FakeChunksCursor:
        return FakeChunksCursor(self)

    def commit(self) -> None:
        self.timeline.append("commit")
        self._committed = dict(self._live)

    def rollback(self) -> None:
        self.timeline.append("rollback")
        self._live = dict(self._committed)

    def close(self) -> None:
        self.timeline.append("close")
        self.closed = True


class FakeChunksCursor:
    """`conn.cursor()` as the command uses it: a context manager with execute / fetchone / fetchall."""

    def __init__(self, db: FakeChunks) -> None:
        self._db = db
        self._rows: list[dict[str, Any]] = []

    def __enter__(self) -> FakeChunksCursor:
        return self

    def __exit__(self, *exc: object) -> None:
        return None

    def execute(self, sql: str, params: Any = None) -> None:
        self._rows = self._db.run(sql, params)

    def fetchone(self) -> dict[str, Any] | None:
        return self._rows[0] if self._rows else None

    def fetchall(self) -> list[dict[str, Any]]:
        return list(self._rows)


class RecordingEmbedder:
    """A `FakeEmbedder` that remembers the texts of every call and can misbehave on a chosen one.

    Recording what it received is the point: a fake that accepts anything and returns something plausible
    has hidden a real signature mistake in this repo before, so the tests check the texts, not the call.
    """

    def __init__(
        self,
        dim: int,
        *,
        fail_on_call: int | None = None,
        failure: BaseException | None = None,
        short_vector_on_call: int | None = None,
        drop_vector_on_call: int | None = None,
    ) -> None:
        self.dim = dim
        self.calls: list[list[str]] = []
        self._inner = FakeEmbedder(dim=dim)
        self._fail_on_call = fail_on_call
        self._failure = failure or RuntimeError("the embedding provider went away")
        self._short_vector_on_call = short_vector_on_call
        self._drop_vector_on_call = drop_vector_on_call

    def embed(self, texts: list[str]) -> list[list[float]]:
        self.calls.append(list(texts))
        call = len(self.calls)
        if call == self._fail_on_call:
            raise self._failure
        vectors = self._inner.embed(texts)
        if call == self._short_vector_on_call:
            vectors[0] = vectors[0][:-1]  # one value short of `dim`
        if call == self._drop_vector_on_call:
            vectors = vectors[:-1]  # one vector short of the batch
        return vectors


@dataclass
class Wiring:
    """What the patched `connect`, `cli._embedder` and `apply_migrations` saw."""

    db: FakeChunks
    embedder: RecordingEmbedder | None
    connect_kwargs: list[dict[str, Any]] = field(default_factory=list)
    migrate_conns: list[Any] = field(default_factory=list)


def wire(
    monkeypatch: pytest.MonkeyPatch,
    db: FakeChunks,
    embedder: RecordingEmbedder | None,
    *,
    applied: tuple[str, ...] = ("0010_embedding_dim",),
    migration_error: BaseException | None = None,
    build_error: BaseException | None = None,
) -> Wiring:
    """Point `connect`, `cli._embedder` and `apply_migrations` at the fakes, each noted on the timeline."""
    import bioagents.db.connection as connection
    import bioagents.db.migrate as migrate

    wiring = Wiring(db=db, embedder=embedder)

    def fake_connect(*args: Any, **kwargs: Any) -> FakeChunks:
        assert args == (), "connect takes keyword arguments"
        wiring.connect_kwargs.append(dict(kwargs))
        return db

    def fake_embedder(settings: Settings) -> Any:
        db.note("embedder")
        if build_error is not None:
            raise build_error
        return embedder

    def fake_apply_migrations(conn: Any) -> list[str]:
        db.note("migrate")
        wiring.migrate_conns.append(conn)
        if migration_error is not None:
            raise migration_error
        return list(applied)

    monkeypatch.setattr(connection, "connect", fake_connect)
    monkeypatch.setattr(cli, "_embedder", fake_embedder)
    monkeypatch.setattr(migrate, "apply_migrations", fake_apply_migrations)
    return wiring


def full_table(ids: range | list[int]) -> dict[int, list[float] | None]:
    """A table where every chunk already holds a vector, i.e. what a real re-embed starts from."""
    return {cid: old_vector(cid) for cid in ids}


# ------------------------------------------------------------------------------------ order of operations


def test_the_embedder_is_built_before_the_clear_and_the_clear_runs_before_the_migration(
    deps: cli.Deps, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    """The whole safety argument: a migration that ran before the clear would hit 0010's own refusal."""
    db = FakeChunks(full_table(range(1, 4)))
    wiring = wire(monkeypatch, db, RecordingEmbedder(deps.settings.embedding_dim))

    assert run_reembed(deps, "--yes") == 0
    capsys.readouterr()

    assert db.timeline[:6] == ["count:all", "count:null", "embedder", "clear:3", "commit", "migrate"]
    # And the clear really was one statement, not a DELETE or a per-row loop.
    assert db.statements.count(CLEAR) == 1
    assert wiring.migrate_conns == [db]  # the migration ran on the same connection, not a second one
    assert wiring.connect_kwargs == [{"settings": deps.settings, "statement_timeout_ms": None}]
    assert db.closed


def test_a_commit_follows_every_batch_so_an_interrupted_run_keeps_the_finished_ones(
    deps: cli.Deps, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    dim = deps.settings.embedding_dim
    db = FakeChunks(full_table(range(1, 6)))
    wiring = wire(monkeypatch, db, RecordingEmbedder(dim))

    assert run_reembed(deps, "--yes", "--batch-size", "2") == 0
    capsys.readouterr()

    # Five chunks at a batch size of two: select, commit, write each row, commit -- three times over, then
    # the empty select that ends the loop, then the final recount.
    assert db.timeline == [
        "count:all", "count:null", "embedder", "clear:5", "commit", "migrate",
        "select:1,2", "commit", "write:1", "write:2", "commit",
        "select:3,4", "commit", "write:3", "write:4", "commit",
        "select:5", "commit", "write:5", "commit",
        "select:", "commit",
        "count:all", "count:null", "close",
    ]
    assert db.limits == [2, 2, 2, 2]  # the asked-for batch size reached the LIMIT, every time
    assert wiring.embedder is not None
    assert wiring.embedder.calls == [
        [chunk_text(1), chunk_text(2)], [chunk_text(3), chunk_text(4)], [chunk_text(5)]
    ]
    assert db.committed_null_ids == []


def test_the_default_batch_size_takes_a_small_table_in_one_call(
    deps: cli.Deps, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    """The accepted twin of the batching test: below the batch size there is one call and one commit per batch."""
    db = FakeChunks(full_table(range(1, 4)))
    wiring = wire(monkeypatch, db, RecordingEmbedder(deps.settings.embedding_dim))

    assert run_reembed(deps, "--yes") == 0
    capsys.readouterr()

    assert db.limits == [cli.REEMBED_DEFAULT_BATCH_SIZE, cli.REEMBED_DEFAULT_BATCH_SIZE]
    assert wiring.embedder is not None
    assert wiring.embedder.calls == [[chunk_text(1), chunk_text(2), chunk_text(3)]]
    assert db.committed_null_ids == []


# ------------------------------------------------------------------------------------------------ resume


def test_embedding_resumes_on_the_null_rows_and_leaves_the_others_alone(
    deps: cli.Deps, capsys: pytest.CaptureFixture[str],
) -> None:
    """`_embed_pending` on a half-finished table: only the NULL rows are selected, embedded and written."""
    dim = deps.settings.embedding_dim
    db = FakeChunks({1: None, 2: old_vector(2), 3: None, 4: old_vector(4), 5: None})
    embedder = RecordingEmbedder(dim)

    written = cli._embed_pending(db, embedder, dim, 2, 3)
    capsys.readouterr()

    assert written == 3
    assert embedder.calls == [[chunk_text(1), chunk_text(3)], [chunk_text(5)]]
    assert [chunk_id for chunk_id, _ in db.writes] == [1, 3, 5]
    # The rows that already had a vector were never selected and never rewritten.
    assert db.committed[2] == old_vector(2)
    assert db.committed[4] == old_vector(4)
    assert db.committed_null_ids == []
    assert db.timeline == [
        "select:1,3", "commit", "write:1", "write:3", "commit",
        "select:5", "commit", "write:5", "commit",
        "select:", "commit",
    ]


def test_embedding_a_table_with_nothing_pending_writes_nothing(
    deps: cli.Deps, capsys: pytest.CaptureFixture[str],
) -> None:
    """The empty edge of resume: no NULL rows means no embedding call and no write at all."""
    dim = deps.settings.embedding_dim
    db = FakeChunks(full_table(range(1, 4)))
    embedder = RecordingEmbedder(dim)

    assert cli._embed_pending(db, embedder, dim, 64, 0) == 0
    capsys.readouterr()

    assert embedder.calls == []
    assert db.writes == []
    assert db.committed == full_table(range(1, 4))


# ---------------------------------------------------------------------------------------- a failed batch


def test_a_batch_that_fails_keeps_the_batches_already_committed(
    deps: cli.Deps, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    dim = deps.settings.embedding_dim
    db = FakeChunks(full_table(range(1, 6)))
    wire(monkeypatch, db, RecordingEmbedder(dim, fail_on_call=2))

    code = run_reembed(deps, "--yes", "--batch-size", "2")
    captured = capsys.readouterr()

    assert code == 1
    # The first batch was committed before the second was even selected, so it is still there -- and what is
    # there is the new vector (`dim` values), not the three-value one the table started with.
    assert db.committed_vector_ids == [1, 2]
    assert db.committed_null_ids == [3, 4, 5]
    assert [len(vector_values(db.committed[cid])) for cid in (1, 2)] == [dim, dim]
    assert "rollback" in db.timeline  # the open transaction was dropped, the committed batches were not
    assert "3 chunk(s) still have no embedding" in captured.err
    assert "re-run" in captured.err
    assert db.timeline[-1] == "close"


# ----------------------------------------------------------------------- vectors of the wrong shape


@pytest.mark.parametrize(
    "kwargs, expected_count",
    [({"short_vector_on_call": 1}, "2"), ({"drop_vector_on_call": 1}, "2")],
    ids=["one value short", "one vector short"],
)
def test_a_batch_whose_vectors_are_the_wrong_shape_is_refused_rather_than_stored(
    deps: cli.Deps, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
    kwargs: dict[str, int], expected_count: str,
) -> None:
    db = FakeChunks(full_table(range(1, 3)))
    wire(monkeypatch, db, RecordingEmbedder(deps.settings.embedding_dim, **kwargs))

    code = run_reembed(deps, "--yes")
    captured = capsys.readouterr()

    assert code == 1
    assert db.writes == []  # nothing of that batch reached the table
    assert db.committed_null_ids == [1, 2]
    assert f"{expected_count} chunk(s) still have no embedding" in captured.err


def test_a_batch_of_the_right_shape_is_stored(
    deps: cli.Deps, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    """The accepted twin of the shape check: the same batch, with vectors of `dim` values, is written."""
    dim = deps.settings.embedding_dim
    db = FakeChunks(full_table(range(1, 3)))
    wire(monkeypatch, db, RecordingEmbedder(dim))

    assert run_reembed(deps, "--yes") == 0
    capsys.readouterr()

    assert [chunk_id for chunk_id, _ in db.writes] == [1, 2]
    assert [len(vector_values(vector)) for _, vector in db.writes] == [dim, dim]


# -------------------------------------------------------------- the dimension gate, in both directions


@pytest.mark.parametrize(
    "wrong_dim",
    [lambda configured: configured - 1, lambda configured: configured + 1, lambda configured: 1],
    ids=["one short", "one long", "a single dimension"],
)
def test_an_embedder_whose_dim_does_not_match_changes_nothing(
    deps: cli.Deps, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
    wrong_dim: Callable[[int], int],
) -> None:
    before = full_table(range(1, 6))
    db = FakeChunks(dict(before))
    embedder = RecordingEmbedder(wrong_dim(deps.settings.embedding_dim))
    wiring = wire(monkeypatch, db, embedder)

    code = run_reembed(deps, "--yes")
    captured = capsys.readouterr()

    assert code == 2
    # The gate is before the clear, so every original vector is still exactly where it was.
    assert db.committed == before
    assert db.timeline == ["count:all", "count:null", "embedder", "close"]
    assert CLEAR not in db.statements
    assert wiring.migrate_conns == []
    assert embedder.calls == []
    assert str(embedder.dim) in captured.err and str(deps.settings.embedding_dim) in captured.err


def test_an_embedder_whose_dim_matches_is_accepted(
    deps: cli.Deps, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    """The accepted twin: at the configured dimension the same command clears, migrates and embeds."""
    dim = deps.settings.embedding_dim
    db = FakeChunks(full_table(range(1, 6)))
    wiring = wire(monkeypatch, db, RecordingEmbedder(dim))

    code = run_reembed(deps, "--yes")
    captured = capsys.readouterr()

    assert code == 0
    assert CLEAR in db.statements
    assert wiring.migrate_conns == [db]
    assert db.committed_null_ids == []
    assert "does not match" not in captured.err


# ----------------------------------------------------------------- the embedder cannot be built at all


def test_an_embedder_that_cannot_be_built_changes_nothing_and_leaks_no_key(
    deps: cli.Deps, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    secret = "A1B2C3D4E5F6G7H8I9J0K1L2"  # stands in for key material an auth error can echo back
    before = full_table(range(1, 4))
    db = FakeChunks(dict(before))
    wiring = wire(monkeypatch, db, None, build_error=LLMAuthError(f"no key configured: sk-proj-{secret}"))

    code = run_reembed(deps, "--yes")
    captured = capsys.readouterr()

    assert code == 2
    assert db.committed == before
    assert db.timeline == ["count:all", "count:null", "embedder", "close"]
    assert CLEAR not in db.statements
    assert wiring.migrate_conns == []
    assert secret not in captured.err + captured.out
    assert "LLMAuthError" in captured.err


# --------------------------------------------------------------------- a migration failure after the clear


def test_a_migration_failure_after_the_clear_says_how_many_chunks_now_have_none(
    deps: cli.Deps, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    db = FakeChunks(full_table(range(1, 6)))
    wiring = wire(monkeypatch, db, RecordingEmbedder(deps.settings.embedding_dim),
                  migration_error=RuntimeError("0010 could not alter the column"))

    code = run_reembed(deps, "--yes")
    captured = capsys.readouterr()

    assert code == 1
    # The clear was already committed, which is exactly why the message has to say so.
    assert db.committed_null_ids == [1, 2, 3, 4, 5]
    assert "5 chunk(s) now have none" in captured.err
    assert "re-run" in captured.err
    assert wiring.embedder is not None
    assert wiring.embedder.calls == []  # nothing was embedded against a half-migrated schema
    assert db.closed


def test_a_migration_that_succeeds_is_followed_by_the_embedding(
    deps: cli.Deps, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    """The accepted twin of the migration failure: the same run, with the migration working, embeds."""
    db = FakeChunks(full_table(range(1, 6)))
    wiring = wire(monkeypatch, db, RecordingEmbedder(deps.settings.embedding_dim), applied=("0010_embedding_dim",))

    assert run_reembed(deps, "--yes") == 0
    out = capsys.readouterr().out

    assert "0010_embedding_dim" in out
    assert wiring.embedder is not None
    assert len(wiring.embedder.calls) == 1
    assert db.committed_null_ids == []


# ----------------------------------------------------------------------------------- the run that works


def test_every_chunk_is_re_embedded_at_the_configured_dimension(
    deps: cli.Deps, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    dim = deps.settings.embedding_dim
    ids = list(range(1, 8))
    # Two rows start without a vector, as a half-finished earlier run would have left them.
    start: dict[int, list[float] | None] = full_table(ids)
    start[3] = None
    start[6] = None
    db = FakeChunks(start)
    wire(monkeypatch, db, RecordingEmbedder(dim))

    code = run_reembed(deps, "--yes", "--batch-size", "3")
    out = capsys.readouterr().out

    assert code == 0
    assert db.committed_vector_ids == ids
    assert f"re-embedded {len(ids)} chunk(s)" in out
    assert "0 still without an embedding" in out

    # Every stored value is a pgvector Vector of exactly EMBEDDING_DIM floats, and it is the vector the
    # embedder produced for *that* chunk's text -- so no row got another row's vector.
    expected = FakeEmbedder(dim=dim).embed([chunk_text(cid) for cid in ids])
    for chunk_id, want in zip(ids, expected, strict=True):
        stored = db.committed[chunk_id]
        assert type(stored).__module__.startswith("pgvector"), f"chunk {chunk_id} was not stored as a Vector"
        assert type(stored).__name__ == "Vector"
        values = vector_values(stored)
        assert len(values) == dim
        assert all(isinstance(value, float) for value in values)
        assert values == pytest.approx(want)


def test_a_table_with_no_chunks_at_all_succeeds_without_an_embedding_call(
    deps: cli.Deps, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    """The empty edge of the destructive path: nothing to clear, nothing to embed, still exit 0."""
    db = FakeChunks({})
    wiring = wire(monkeypatch, db, RecordingEmbedder(deps.settings.embedding_dim))

    assert run_reembed(deps, "--yes") == 0
    capsys.readouterr()

    assert db.timeline == [
        "count:all", "count:null", "embedder", "clear:0", "commit", "migrate",
        "select:", "commit", "count:all", "count:null", "close",
    ]
    assert wiring.embedder is not None
    assert wiring.embedder.calls == []
    assert db.writes == []
