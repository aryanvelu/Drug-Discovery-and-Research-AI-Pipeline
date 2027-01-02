"""Migration 0013 and the source cache's own SQL, against Postgres.

Marked `db`: skipped unless RUN_DB_TESTS=1, run in CI, and run in the main checkout. These are the only
tests that execute the statements in `sources.cache` -- the upsert, the lifetime comparison and the purge
-- rather than asserting their text, which is the half a fake connection cannot check.
"""
from __future__ import annotations

from typing import Any

import pytest

from bioagents.db.migrate import DEFAULT_MIGRATIONS_DIR
from bioagents.sources.cache import SourceCache

pytestmark = pytest.mark.db

VERSION = "0013_source_cache"
KEY = "a" * 64
OTHER = "b" * 64


def test_the_migration_is_applied_with_the_rest(migrated_conn: Any) -> None:
    applied = [row["version"] for row in
               migrated_conn.execute("SELECT version FROM schema_migrations ORDER BY version").fetchall()]
    assert VERSION in applied
    assert migrated_conn.execute("SELECT to_regclass('source_cache') AS t").fetchone()["t"] is not None
    indexes = {row["indexname"] for row in
               migrated_conn.execute("SELECT indexname FROM pg_indexes WHERE tablename = 'source_cache'"
                                     ).fetchall()}
    assert {"source_cache_pkey", "source_cache_fetched_at", "source_cache_gene"} <= indexes


def test_applying_it_twice_changes_nothing(migrated_conn: Any) -> None:
    sql_text = (DEFAULT_MIGRATIONS_DIR / f"{VERSION}.sql").read_text(encoding="utf-8")
    migrated_conn.execute(sql_text)  # IF NOT EXISTS throughout, so this is a no-op rather than an error
    migrated_conn.commit()
    assert migrated_conn.execute("SELECT count(*) AS n FROM source_cache").fetchone()["n"] == 0


def test_a_body_survives_a_write_and_comes_back_byte_for_byte(temp_db_dsn: str,
                                                              migrated_conn: Any) -> None:
    from bioagents.db import connect

    body = b'{"studies": [], "bytes": "\\x00\\xff not text"}'
    cache = SourceCache(lambda: connect(dsn=temp_db_dsn))
    try:
        cache.write("ctgov", KEY, body, gene="TREM2")
        assert cache.read("ctgov", KEY) == body
        assert cache.read("chembl", KEY) is None      # the source is part of the key
        assert cache.read("ctgov", OTHER) is None
    finally:
        cache.close()


def test_a_second_fetch_replaces_the_body_and_keeps_the_gene(temp_db_dsn: str, migrated_conn: Any) -> None:
    from bioagents.db import connect

    cache = SourceCache(lambda: connect(dsn=temp_db_dsn))
    try:
        cache.write("ctgov", KEY, b"first", gene="TREM2")
        cache.write("ctgov", KEY, b"second")          # a specialist's own fetch: no gene of its own
        assert cache.read("ctgov", KEY) == b"second"
    finally:
        cache.close()
    row = migrated_conn.execute("SELECT gene FROM source_cache WHERE cache_key = %s", (KEY,)).fetchone()
    assert row["gene"] == "TREM2" and migrated_conn.execute(
        "SELECT count(*) AS n FROM source_cache").fetchone()["n"] == 1


def test_a_real_connection_killed_under_the_cache_is_reopened(temp_db_dsn: str, migrated_conn: Any) -> None:
    """The deployment case, against a real server: the connection dies, the next read still answers.

    A machine that idles has its connection dropped -- a suspended serverless compute, a TCP timeout. The
    server ends the connection here with `pg_terminate_backend`, from the other connection this test
    already holds, which is the same thing from the cache's side: its next statement raises, and the one
    after that must come back on a new connection.
    """
    from bioagents.db import connect

    cache = SourceCache(lambda: connect(dsn=temp_db_dsn))
    try:
        cache.write("ctgov", KEY, b"body")
        assert cache.read("ctgov", KEY) == b"body"
        pid = cache._conn.execute("SELECT pg_backend_pid() AS pid").fetchone()["pid"]
        migrated_conn.execute("SELECT pg_terminate_backend(%s)", (pid,))  # the drop, with no warning
        migrated_conn.commit()
        assert cache.read("ctgov", KEY) == b"body"
        assert cache.available                   # and it is still on for every request after this one
        cache.write("ctgov", OTHER, b"second")   # including writes
        assert cache.read("ctgov", OTHER) == b"second"
    finally:
        cache.close()


def test_a_body_past_the_lifetime_is_a_miss_and_is_purged(temp_db_dsn: str, migrated_conn: Any) -> None:
    from bioagents.db import connect

    fresh = SourceCache(lambda: connect(dsn=temp_db_dsn))
    expired = SourceCache(lambda: connect(dsn=temp_db_dsn), ttl_s=0.000001)
    try:
        fresh.write("ctgov", KEY, b"body")
        assert fresh.read("ctgov", KEY) == b"body"
        assert expired.read("ctgov", KEY) is None     # the same row, read with a lifetime it has passed
        assert expired.purge_expired() == 1
        assert fresh.read("ctgov", KEY) is None
    finally:
        fresh.close()
        expired.close()
