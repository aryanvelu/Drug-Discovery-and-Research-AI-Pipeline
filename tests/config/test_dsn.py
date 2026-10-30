"""Settings.dsn(): the password is URL-encoded so special characters cannot break the connection string."""
from __future__ import annotations

import pytest
from psycopg.conninfo import conninfo_to_dict

from bioagents.config import Settings

PLAIN = "postgresql://postgres@127.0.0.1:5432/bioagents"


@pytest.mark.parametrize("password", ["ab/cd:ef@x", "p@ss", "a b", "100%", "x?y#z", "pa:ss/w@rd?x=1&y=2#f", "plain"])
def test_dsn_round_trips_any_password(password):
    dsn = Settings(database_url=PLAIN, postgres_password=password).dsn()
    info = conninfo_to_dict(dsn)  # the same parser psycopg uses
    assert info["password"] == password
    assert info["user"] == "postgres"
    assert info["host"] == "127.0.0.1"
    assert info["port"] == "5432"
    assert info["dbname"] == "bioagents"


def test_special_characters_are_percent_encoded_in_the_url():
    dsn = Settings(database_url=PLAIN, postgres_password="ab/cd:ef@x").dsn()
    assert dsn == "postgresql://postgres:ab%2Fcd%3Aef%40x@127.0.0.1:5432/bioagents"


def test_plain_password_is_unchanged():
    dsn = Settings(database_url=PLAIN, postgres_password="secret").dsn()
    assert dsn == "postgresql://postgres:secret@127.0.0.1:5432/bioagents"


def test_no_password_leaves_url_alone():
    assert Settings(database_url=PLAIN).dsn() == PLAIN
