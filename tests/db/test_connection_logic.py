"""bioagents.db.connection without a database: psycopg.connect and register_vector are replaced by fakes."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from typing import Any

import psycopg
import pytest
from psycopg.rows import dict_row

from bioagents.config import Settings
from bioagents.db import connection as conn_mod
from tests.db.helpers import FakePsycopgConnection

SRC_DIR = Path(__file__).resolve().parents[2] / "src"


@pytest.fixture
def fake_psycopg(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """Patch psycopg.connect; record its arguments and hand out one FakePsycopgConnection."""
    state: dict[str, Any] = {"calls": [], "conn": FakePsycopgConnection()}

    def fake_connect(dsn: str, **kwargs: Any) -> FakePsycopgConnection:
        state["calls"].append((dsn, kwargs))
        return state["conn"]

    monkeypatch.setattr(conn_mod.psycopg, "connect", fake_connect)
    monkeypatch.setattr(conn_mod, "register_vector", lambda conn: None)
    return state


# ----------------------------------------------------------------------------------- import safety

def test_import_has_no_side_effects(tmp_path: Path) -> None:
    """Importing bioagents.db must not open a connection, touch the network, or write files."""
    script = (
        "import sys, socket, psycopg\n"
        f"sys.path.insert(0, {str(SRC_DIR)!r})\n"
        "def boom(*a, **k):\n"
        "    raise AssertionError('network or database access at import time')\n"
        "psycopg.connect = boom\n"
        "psycopg.Connection.connect = boom\n"
        "socket.socket.connect = boom\n"
        "socket.create_connection = boom\n"
        "socket.getaddrinfo = boom\n"
        "import bioagents.db\n"
        "assert set(bioagents.db.__all__) == {'connect', 'apply_migrations', 'applied_versions'}\n"
        "print('imported-ok')\n"
    )
    result = subprocess.run(
        [sys.executable, "-I", "-c", script], cwd=tmp_path, capture_output=True, text=True, timeout=60, check=False,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "imported-ok"
    assert list(tmp_path.iterdir()) == []  # nothing written to the working directory


def test_public_names_are_reexported() -> None:
    import bioagents.db as db

    assert callable(db.connect)
    assert callable(db.apply_migrations)
    assert callable(db.applied_versions)


# ------------------------------------------------------------------------------------- connect()

def test_connect_uses_dsn_when_given(fake_psycopg) -> None:
    conn = conn_mod.connect(dsn="postgresql://u@h:1/db")
    assert conn is fake_psycopg["conn"]
    dsn, kwargs = fake_psycopg["calls"][0]
    assert dsn == "postgresql://u@h:1/db"
    assert kwargs["autocommit"] is False
    assert kwargs["row_factory"] is dict_row


def test_connect_dsn_wins_over_settings(fake_psycopg) -> None:
    settings = Settings(database_url="postgresql://postgres@settings-host:5432/other")
    conn_mod.connect(settings=settings, dsn="postgresql://u@explicit:1/db")
    assert fake_psycopg["calls"][0][0] == "postgresql://u@explicit:1/db"


def test_connect_builds_dsn_from_settings_with_password(fake_psycopg) -> None:
    settings = Settings(database_url="postgresql://postgres@127.0.0.1:5432/bioagents_test", postgres_password="pw")
    conn_mod.connect(settings=settings)
    assert fake_psycopg["calls"][0][0] == "postgresql://postgres:pw@127.0.0.1:5432/bioagents_test"


def test_connect_without_arguments_loads_settings(fake_psycopg, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(conn_mod, "load_settings",
                        lambda: Settings(database_url="postgresql://postgres@loaded:5432/x"))
    conn_mod.connect()
    assert fake_psycopg["calls"][0][0] == "postgresql://postgres@loaded:5432/x"


def test_connect_closes_connection_if_registration_fails_unexpectedly(fake_psycopg,
                                                                      monkeypatch: pytest.MonkeyPatch) -> None:
    def broken(conn: Any) -> None:
        raise psycopg.OperationalError("server went away")

    monkeypatch.setattr(conn_mod, "register_vector", broken)
    with pytest.raises(psycopg.OperationalError):
        conn_mod.connect(dsn="postgresql://u@h:1/db")
    assert fake_psycopg["conn"].closed is True


def test_connect_propagates_connection_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    def refuse(dsn: str, **kwargs: Any) -> None:
        raise psycopg.OperationalError("connection refused")

    monkeypatch.setattr(conn_mod.psycopg, "connect", refuse)
    with pytest.raises(psycopg.OperationalError, match="refused"):
        conn_mod.connect(dsn="postgresql://u@h:1/db")


def test_connect_tolerates_missing_vector_extension(fake_psycopg, monkeypatch: pytest.MonkeyPatch) -> None:
    def no_vector_type(conn: Any) -> None:
        raise psycopg.ProgrammingError("vector type not found in the database")

    monkeypatch.setattr(conn_mod, "register_vector", no_vector_type)
    conn = conn_mod.connect(dsn="postgresql://u@h:1/db")
    assert conn is fake_psycopg["conn"]
    assert fake_psycopg["conn"].closed is False  # returned, not closed


# ------------------------------------------------------------------------ register_vector_types()

def test_register_vector_types_success_commits(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(conn_mod, "register_vector", lambda conn: None)
    conn = FakePsycopgConnection()
    assert conn_mod.register_vector_types(conn) is True
    assert conn.events == ["commit"]  # ends the transaction opened by the type lookup


def test_register_vector_types_missing_extension_returns_false_and_rolls_back(
        monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture) -> None:
    def no_vector_type(conn: Any) -> None:
        raise psycopg.ProgrammingError("vector type not found in the database")

    monkeypatch.setattr(conn_mod, "register_vector", no_vector_type)
    conn = FakePsycopgConnection()
    with caplog.at_level("INFO", logger=conn_mod.logger.name):
        assert conn_mod.register_vector_types(conn) is False
    assert conn.events == ["rollback"]
    assert any("pgvector" in r.getMessage() for r in caplog.records)  # logged, not silent


def test_register_vector_types_does_not_swallow_other_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    def broken(conn: Any) -> None:
        raise psycopg.OperationalError("boom")

    monkeypatch.setattr(conn_mod, "register_vector", broken)
    with pytest.raises(psycopg.OperationalError):
        conn_mod.register_vector_types(FakePsycopgConnection())


# ------------------------------------------------------------------------------------- timeouts

def test_connect_sets_connect_and_statement_timeouts_by_default(fake_psycopg) -> None:
    conn_mod.connect(dsn="postgresql://u@h:1/db")
    _, kwargs = fake_psycopg["calls"][0]
    assert kwargs["connect_timeout"] == 10
    assert kwargs["options"] == "-c statement_timeout=30000"
    assert kwargs["autocommit"] is False and kwargs["row_factory"] is dict_row


def test_connect_statement_timeout_is_configurable(fake_psycopg) -> None:
    conn_mod.connect(dsn="postgresql://u@h:1/db", statement_timeout_ms=5000)
    _, kwargs = fake_psycopg["calls"][0]
    assert kwargs["options"] == "-c statement_timeout=5000"


def test_connect_statement_timeout_none_passes_no_options(fake_psycopg) -> None:
    conn_mod.connect(dsn="postgresql://u@h:1/db", statement_timeout_ms=None)
    _, kwargs = fake_psycopg["calls"][0]
    assert "options" not in kwargs
    assert kwargs["connect_timeout"] == 10
