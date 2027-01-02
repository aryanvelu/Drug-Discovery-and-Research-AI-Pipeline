"""The Postgres source cache, and the tiered cache that reads the disk before it.

No database here: the connection is a fake that records the SQL it was given, which is what these tests
are about -- which cache is asked in which order, what is written to both, and what happens when Postgres
is not there at all. Migration 0013's table itself is exercised by the Postgres tests in tests/db.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from bioagents.genomics.cache import HttpCache, cache_key
from bioagents.http.pool import HttpClientPool
from bioagents.sources.cache import (
    FAILURE_PAUSE_S,
    MAX_CACHED_BODY_BYTES,
    SOURCE_CACHE_SLOT,
    SOURCE_CACHE_TTL_S,
    SOURCE_SLOTS,
    SourceCache,
    TieredCache,
    current_gene,
    install_source_caches,
    pooled_source_cache,
)

KEY = cache_key("https://example.org/gene/TREM2")


class FakeCursor:
    def __init__(self, row: Any, rowcount: int = 0) -> None:
        self._row = row
        self.rowcount = rowcount

    def fetchone(self) -> Any:
        return self._row


class FakeConn:
    """Answers every statement with `row`, recording what it was asked.

    `fail_on` makes every matching statement raise, and `dies_after` makes it raise once the connection has
    been used that many times -- which is what a connection dropped by an idle database does: it worked,
    and then the next statement on it does not.
    """

    def __init__(self, row: Any = None, *, fail_on: str | None = None,
                 dies_after: int | None = None) -> None:
        self.row = row
        self.fail_on = fail_on
        self.dies_after = dies_after
        self.statements: list[tuple[str, tuple[Any, ...]]] = []
        self.commits = 0
        self.closed = 0

    def execute(self, sql: str, params: tuple[Any, ...] = ()) -> FakeCursor:
        self.statements.append((sql, params))
        if self.fail_on is not None and self.fail_on in sql:
            raise RuntimeError("statement failed")
        if self.dies_after is not None and len(self.statements) > self.dies_after:
            raise RuntimeError("server closed the connection unexpectedly")
        return FakeCursor(self.row, rowcount=3)

    def commit(self) -> None:
        self.commits += 1

    def close(self) -> None:
        self.closed += 1


class Deps:
    """Just enough of `cli.Deps` for the installer: a pool, a cache directory and settings."""

    def __init__(self, tmp_path: Path, settings: Any, pool: HttpClientPool | None) -> None:
        self.http = pool
        self.cache_dir = tmp_path / "cache"
        self.work_dir = tmp_path / "work"
        self.settings = settings


@pytest.fixture
def settings() -> Any:
    from bioagents.config import Settings

    return Settings(anthropic_api_key=None, ncbi_email="someone@example.org")


# ============================================================================ SourceCache


def test_a_stored_body_comes_back_and_the_lifetime_is_part_of_the_read() -> None:
    conn = FakeConn({"body": b"{}"})
    cache = SourceCache(lambda: conn)
    assert cache.read("ctgov", KEY) == b"{}"
    sql, params = conn.statements[-1]
    assert "SELECT body FROM source_cache" in sql
    assert params == ("ctgov", KEY, SOURCE_CACHE_TTL_S)
    assert "fetched_at >" in sql  # the lifetime is the database's comparison, not ours


def test_a_missing_row_is_a_miss_and_a_write_upserts_the_body_with_its_gene() -> None:
    conn = FakeConn(None)
    cache = SourceCache(lambda: conn)
    assert cache.read("ctgov", KEY) is None
    cache.write("ctgov", KEY, b"body", gene="TREM2")
    sql, params = conn.statements[-1]
    assert "INSERT INTO source_cache" in sql and "ON CONFLICT (source, cache_key) DO UPDATE" in sql
    assert params == ("ctgov", KEY, "TREM2", b"body")
    assert conn.commits == 2


def test_no_database_switches_the_cache_off_instead_of_retrying_every_read() -> None:
    attempts: list[int] = []

    def factory() -> Any:
        attempts.append(1)
        raise RuntimeError("could not connect")

    cache = SourceCache(factory)
    assert cache.read("ctgov", KEY) is None
    assert cache.read("ctgov", KEY) is None
    cache.write("ctgov", KEY, b"body")
    assert len(attempts) == 1 and not cache.available


def test_a_dropped_connection_is_reopened_and_the_read_still_answers() -> None:
    """The long-lived deployment's case: the cache works, the connection dies, the next read recovers."""
    opened: list[FakeConn] = []

    def factory() -> FakeConn:
        # The first connection answers once and then behaves like one an idle database has dropped.
        conn = FakeConn({"body": b"{}"}, dies_after=1 if not opened else None)
        opened.append(conn)
        return conn

    cache = SourceCache(factory)
    assert cache.read("ctgov", KEY) == b"{}"         # on the first connection
    assert cache.read("ctgov", KEY) == b"{}"         # its death is absorbed: reconnected inside this call
    assert len(opened) == 2 and opened[0].closed == 1
    assert cache.available                           # and the cache is still on for the next request


def test_a_statement_that_fails_twice_pauses_the_cache_and_the_pause_ends() -> None:
    now = [1000.0]
    conns: list[FakeConn] = []

    def factory() -> FakeConn:
        conns.append(FakeConn({"body": b"{}"}, fail_on="SELECT body" if len(conns) < 2 else None))
        return conns[-1]

    cache = SourceCache(factory, clock=lambda: now[0])
    assert cache.read("ctgov", KEY) is None          # failed, reconnected, failed again
    assert len(conns) == 2 and not cache.available   # paused, not off for good
    assert cache.read("ctgov", KEY) is None and len(conns) == 2   # the pause asks nothing
    now[0] += FAILURE_PAUSE_S
    assert cache.read("ctgov", KEY) == b"{}"         # the pause ended and a fresh connection answers
    assert cache.available


def test_a_connect_that_fails_is_final_but_a_statement_failure_is_not() -> None:
    def refuses() -> Any:
        raise RuntimeError("could not connect")

    cache = SourceCache(refuses)
    assert cache.read("ctgov", KEY) is None and not cache.available

    statement_only = SourceCache(lambda: FakeConn({"body": b"{}"}, dies_after=1))
    assert statement_only.read("ctgov", KEY) == b"{}"
    assert statement_only.available  # the accepted twin: a live cache is not switched off by a bad statement


def test_a_body_past_the_row_limit_is_not_stored_and_one_at_the_limit_is() -> None:
    conn = FakeConn(None)
    cache = SourceCache(lambda: conn)
    cache.write("genomics", KEY, b"x" * (MAX_CACHED_BODY_BYTES + 1))
    assert conn.statements == []                     # nothing was sent: the disk keeps it, this table does not
    cache.write("genomics", KEY, b"x" * MAX_CACHED_BODY_BYTES)
    assert len(conn.statements) == 1                 # the accepted twin: a body at the limit is stored


def test_closing_the_cache_stops_a_late_thread_opening_another_connection() -> None:
    opened: list[FakeConn] = []

    def factory() -> FakeConn:
        opened.append(FakeConn(None))
        return opened[-1]

    cache = SourceCache(factory)
    cache.write("ctgov", KEY, b"body")
    cache.close()
    cache.write("ctgov", KEY, b"late")               # a prefetch thread still finishing its last job
    assert len(opened) == 1 and opened[0].closed == 1 and not cache.available


def test_a_reader_does_not_queue_behind_another_thread_s_connect() -> None:
    """A connect is a network round trip: a thread that finds one in progress takes a miss instead."""
    cache = SourceCache(lambda: FakeConn({"body": b"{}"}))
    cache._connect_lock.acquire()                    # stand in for a thread that is opening the connection
    try:
        assert cache.read("ctgov", KEY) is None      # answered at once, not after the connect
    finally:
        cache._connect_lock.release()
    assert cache.read("ctgov", KEY) == b"{}"         # the accepted twin: once it is free, the read answers


def test_purge_deletes_past_the_lifetime_and_reports_how_many() -> None:
    conn = FakeConn(None)
    cache = SourceCache(lambda: conn, ttl_s=60.0)
    assert cache.purge_expired() == 3
    sql, params = conn.statements[-1]
    assert "DELETE FROM source_cache" in sql and params == (60.0,)


def test_a_lifetime_must_be_positive() -> None:
    with pytest.raises(ValueError):
        SourceCache(lambda: FakeConn(), ttl_s=0)


# ============================================================================ TieredCache


def test_the_disk_answers_first_and_postgres_is_not_asked(tmp_path: Path) -> None:
    disk = HttpCache(tmp_path)
    disk.write(KEY, b"from-disk")
    conn = FakeConn({"body": b"from-postgres"})
    tiered = TieredCache(disk, SourceCache(lambda: conn), "ctgov")
    assert tiered.read(KEY) == b"from-disk" and conn.statements == []


def test_postgres_answers_a_cold_disk_and_the_body_is_written_back_to_it(tmp_path: Path) -> None:
    disk = HttpCache(tmp_path)
    conn = FakeConn({"body": b"from-postgres"})
    tiered = TieredCache(disk, SourceCache(lambda: conn), "ctgov")
    assert tiered.read(KEY) == b"from-postgres"
    assert disk.read(KEY) == b"from-postgres"  # the next read of it is local


def test_a_write_stores_the_body_in_both_caches_and_attributes_the_gene(tmp_path: Path) -> None:
    disk = HttpCache(tmp_path)
    conn = FakeConn(None)
    tiered = TieredCache(disk, SourceCache(lambda: conn), "opentargets")
    with current_gene("TREM2"):
        tiered.write(KEY, b"body")
    assert disk.read(KEY) == b"body"
    assert conn.statements[-1][1] == ("opentargets", KEY, "TREM2", b"body")


def test_a_body_fetched_outside_a_prefetch_is_stored_with_no_gene(tmp_path: Path) -> None:
    conn = FakeConn(None)
    TieredCache(HttpCache(tmp_path), SourceCache(lambda: conn), "opentargets").write(KEY, b"body")
    assert conn.statements[-1][1] == ("opentargets", KEY, None, b"body")


def test_both_caches_missing_it_is_a_miss(tmp_path: Path) -> None:
    conn = FakeConn(None)
    assert TieredCache(HttpCache(tmp_path), SourceCache(lambda: conn), "string").read(KEY) is None


# ============================================================================ installing it


def test_the_source_clients_are_built_with_the_tiered_cache(tmp_path: Path, settings: Any) -> None:
    with HttpClientPool() as pool:
        deps = Deps(tmp_path, settings, pool)
        db = pooled_source_cache(deps, lambda: FakeConn(None))
        assert db is not None
        installed = install_source_caches(deps, db)
        assert installed == SOURCE_SLOTS
        for slot in installed:
            client = pool.get(slot, lambda: None)
            cache = client._cache
            assert isinstance(cache, TieredCache) and cache.db is db
            assert cache.disk.directory.parent == deps.cache_dir


def test_a_client_another_command_already_built_is_left_alone(tmp_path: Path, settings: Any) -> None:
    sentinel = object()
    with HttpClientPool() as pool:
        deps = Deps(tmp_path, settings, pool)
        pool.get("ctgov", lambda: sentinel)
        db = pooled_source_cache(deps, lambda: FakeConn(None))
        assert db is not None
        installed = install_source_caches(deps, db)
        assert "ctgov" not in installed and pool.get("ctgov", lambda: None) is sentinel


def test_both_reactome_clients_share_one_source_name(tmp_path: Path, settings: Any) -> None:
    with HttpClientPool() as pool:
        deps = Deps(tmp_path, settings, pool)
        db = pooled_source_cache(deps, lambda: FakeConn(None))
        assert db is not None
        install_source_caches(deps, db)
        names = {slot: pool.get(slot, lambda: None)._cache.source
                 for slot in ("reactome_analysis", "reactome_content")}
        assert names == {"reactome_analysis": "reactome", "reactome_content": "reactome"}


def test_without_a_pool_there_is_no_shared_cache_and_nothing_is_installed(tmp_path: Path,
                                                                         settings: Any) -> None:
    deps = Deps(tmp_path, settings, None)
    assert pooled_source_cache(deps, lambda: FakeConn(None)) is None
    assert install_source_caches(deps, SourceCache(lambda: FakeConn(None))) == ()


def test_the_pool_keeps_one_cache_and_closes_it_with_the_clients(tmp_path: Path, settings: Any) -> None:
    conn = FakeConn(None)
    pool = HttpClientPool()
    deps = Deps(tmp_path, settings, pool)
    first = pooled_source_cache(deps, lambda: conn)
    assert first is not None and pooled_source_cache(deps, lambda: conn) is first
    assert SOURCE_CACHE_SLOT in pool.names
    first.write("ctgov", KEY, b"body")  # opens the connection
    pool.close()
    assert conn.closed == 1
