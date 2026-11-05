"""apply_migrations / applied_versions logic against an in-memory fake connection (no database)."""
from __future__ import annotations

import re
from pathlib import Path

import pytest

from bioagents.db import migrate
from bioagents.db.migrate import DEFAULT_MIGRATIONS_DIR, applied_versions, apply_migrations
from tests.db.helpers import FakeConnection


@pytest.fixture(autouse=True)
def vector_registrations(monkeypatch: pytest.MonkeyPatch) -> list[object]:
    """Replace register_vector_types (needs a real DB) with a recorder."""
    calls: list[object] = []
    monkeypatch.setattr(migrate, "register_vector_types", lambda conn: calls.append(conn) or True)
    return calls


# ------------------------------------------------------------------------------ default directory

def test_default_dir_is_absolute_and_exists() -> None:
    assert DEFAULT_MIGRATIONS_DIR.is_absolute()
    assert DEFAULT_MIGRATIONS_DIR.is_dir()
    assert (DEFAULT_MIGRATIONS_DIR / "0001_init.sql").is_file()


def shipped_versions() -> list[str]:
    """Every migration that ships with the package, in the order the runner applies them."""
    return sorted(path.stem for path in DEFAULT_MIGRATIONS_DIR.glob("*.sql"))


def test_default_dir_does_not_depend_on_cwd(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    # The list is read from the shipped directory, not hardcoded, so adding a migration does not fail here.
    # The names of the first five are pinned so an empty or wrong directory still fails this test.
    expected = shipped_versions()
    assert expected[:5] == [
        "0001_init", "0002_genes_dossier", "0003_dossier_integrity", "0004_finding_kinds", "0005_embedding_dim",
    ]
    monkeypatch.chdir(tmp_path)
    conn = FakeConnection()
    assert apply_migrations(conn) == expected
    assert conn.committed_versions == expected


def test_default_migration_files_follow_naming_convention() -> None:
    names = [p.name for p in DEFAULT_MIGRATIONS_DIR.glob("*.sql")]
    assert names, "no migration files shipped"
    for name in names:
        assert re.fullmatch(r"\d{4}_[a-z0-9_]+\.sql", name), name


# --------------------------------------------------------------------------- discovery and order

def test_applies_in_filename_order_not_creation_order(write_migrations, make_fake_conn) -> None:
    directory = write_migrations({
        "0010_third.sql": "SELECT 10;",
        "0002_second.sql": "SELECT 2;",
        "0001_first.sql": "SELECT 1;",
    })
    conn = make_fake_conn()
    assert apply_migrations(conn, directory) == ["0001_first", "0002_second", "0010_third"]
    assert conn.committed_effects == ["SELECT 1;", "SELECT 2;", "SELECT 10;"]


def test_ignores_files_that_are_not_sql(write_migrations, make_fake_conn) -> None:
    directory = write_migrations({
        "0001_a.sql": "SELECT 1;",
        "README.md": "notes",
        "0002_b.sql.bak": "SELECT 2;",
        "0003_c.txt": "SELECT 3;",
    })
    assert apply_migrations(make_fake_conn(), directory) == ["0001_a"]


def test_version_is_filename_stem(write_migrations, make_fake_conn) -> None:
    directory = write_migrations({"0001_init.sql": "SELECT 1;"})
    conn = make_fake_conn()
    assert apply_migrations(conn, directory) == ["0001_init"]
    assert applied_versions(conn) == ["0001_init"]


def test_accepts_directory_as_string(write_migrations, make_fake_conn) -> None:
    directory = write_migrations({"0001_a.sql": "SELECT 1;"})
    assert apply_migrations(make_fake_conn(), str(directory)) == ["0001_a"]  # type: ignore[arg-type]


def test_empty_directory_applies_nothing_but_creates_bookkeeping(tmp_path: Path, make_fake_conn,
                                                                 vector_registrations) -> None:
    conn = make_fake_conn()
    assert apply_migrations(conn, tmp_path) == []
    assert conn.statements[0].startswith("CREATE TABLE IF NOT EXISTS schema_migrations")
    assert applied_versions(conn) == []
    assert vector_registrations == []  # nothing applied -> no need to re-register


def test_reads_files_as_utf8(write_migrations, make_fake_conn) -> None:
    directory = write_migrations({"0001_a.sql": "-- café α\nSELECT 1;"})
    conn = make_fake_conn()
    apply_migrations(conn, directory)
    assert conn.committed_effects == ["-- café α\nSELECT 1;"]


# ------------------------------------------------------------------------------ skip and idempotence

def test_skips_already_applied(write_migrations, make_fake_conn) -> None:
    directory = write_migrations({"0001_a.sql": "SELECT 1;", "0002_b.sql": "SELECT 2;"})
    conn = make_fake_conn(applied=["0001_a"])
    assert apply_migrations(conn, directory) == ["0002_b"]
    assert conn.committed_effects == ["SELECT 2;"]  # 0001 SQL was not run again
    assert conn.committed_versions == ["0001_a", "0002_b"]


def test_second_call_returns_empty_and_runs_nothing(write_migrations, make_fake_conn) -> None:
    directory = write_migrations({"0001_a.sql": "SELECT 1;", "0002_b.sql": "SELECT 2;"})
    conn = make_fake_conn()
    assert apply_migrations(conn, directory) == ["0001_a", "0002_b"]
    effects_before = conn.committed_effects
    assert apply_migrations(conn, directory) == []
    assert conn.committed_effects == effects_before
    assert conn.committed_versions == ["0001_a", "0002_b"]


def test_new_file_added_later_is_picked_up(write_migrations, make_fake_conn) -> None:
    directory = write_migrations({"0001_a.sql": "SELECT 1;"})
    conn = make_fake_conn()
    apply_migrations(conn, directory)
    (directory / "0002_b.sql").write_text("SELECT 2;", encoding="utf-8")
    assert apply_migrations(conn, directory) == ["0002_b"]


def test_registers_vector_types_after_applying(write_migrations, make_fake_conn, vector_registrations) -> None:
    directory = write_migrations({"0001_a.sql": "SELECT 1;"})
    conn = make_fake_conn()
    apply_migrations(conn, directory)
    assert vector_registrations == [conn]
    apply_migrations(conn, directory)  # no-op run
    assert vector_registrations == [conn]


# ---------------------------------------------------------------------------------- failure paths

def test_failing_migration_raises_and_is_not_recorded(write_migrations, make_fake_conn) -> None:
    directory = write_migrations({"0001_a.sql": "SELECT 1;", "0002_bad.sql": "BOOM;"})
    conn = make_fake_conn()
    with pytest.raises(RuntimeError, match="BOOM"):
        apply_migrations(conn, directory)
    assert conn.committed_versions == ["0001_a"]  # earlier one stays applied, bad one is not recorded
    assert conn.committed_effects == ["SELECT 1;"]
    assert "rollback" in conn.events
    assert not conn.has_open_transaction  # connection left clean, usable


def test_failing_migration_stops_later_ones(write_migrations, make_fake_conn) -> None:
    directory = write_migrations({"0001_bad.sql": "BOOM;", "0002_later.sql": "SELECT 2;"})
    conn = make_fake_conn()
    with pytest.raises(RuntimeError):
        apply_migrations(conn, directory)
    assert conn.committed_versions == []
    assert conn.committed_effects == []
    assert all("SELECT 2;" not in s for s in conn.statements)


def test_bookkeeping_insert_failure_rolls_back_the_migration_too(write_migrations, make_fake_conn) -> None:
    """The file's SQL and its bookkeeping row are one transaction."""
    directory = write_migrations({"0001_a.sql": "SELECT 1;"})
    conn = make_fake_conn(fail_insert_for="0001_a")
    with pytest.raises(RuntimeError, match="bookkeeping"):
        apply_migrations(conn, directory)
    assert conn.committed_effects == []
    assert conn.committed_versions == []


def test_failed_migration_can_be_retried_after_fixing(write_migrations, make_fake_conn) -> None:
    directory = write_migrations({"0001_a.sql": "BOOM;"})
    conn = make_fake_conn()
    with pytest.raises(RuntimeError):
        apply_migrations(conn, directory)
    (directory / "0001_a.sql").write_text("SELECT 1;", encoding="utf-8")
    assert apply_migrations(conn, directory) == ["0001_a"]


def test_failure_does_not_register_vector_types(write_migrations, make_fake_conn, vector_registrations) -> None:
    directory = write_migrations({"0001_bad.sql": "BOOM;"})
    with pytest.raises(RuntimeError):
        apply_migrations(make_fake_conn(), directory)
    assert vector_registrations == []


def test_missing_directory_raises_file_not_found_before_touching_db(tmp_path: Path, make_fake_conn) -> None:
    conn = make_fake_conn()
    with pytest.raises(FileNotFoundError):
        apply_migrations(conn, tmp_path / "does_not_exist")
    assert conn.statements == []


def test_directory_that_is_a_file_raises_file_not_found(tmp_path: Path, make_fake_conn) -> None:
    not_a_dir = tmp_path / "file.sql"
    not_a_dir.write_text("SELECT 1;", encoding="utf-8")
    with pytest.raises(FileNotFoundError):
        apply_migrations(make_fake_conn(), not_a_dir)


# ------------------------------------------------------------------------------- applied_versions

def test_applied_versions_empty_when_table_missing(make_fake_conn) -> None:
    conn = make_fake_conn(table_exists=False)
    assert applied_versions(conn) == []
    assert not any(s.startswith("SELECT version") for s in conn.statements)  # never queried the missing table


def test_applied_versions_sorted_by_name(make_fake_conn) -> None:
    conn = make_fake_conn(applied=["0002_b", "0001_a", "0010_c"])
    assert applied_versions(conn) == ["0001_a", "0002_b", "0010_c"]


def test_applied_versions_empty_table(make_fake_conn) -> None:
    assert applied_versions(make_fake_conn(table_exists=True)) == []
