"""A signed-in person reads their own runs and nobody else's -- proved against real Postgres.

The companion to `test_run_scoping_db.py`, which covers the machine-key half. Two controls stack
here, and each is tested on its own because either one alone would be enough to pass a careless test:

1. **the query** -- `app.py:_RUN_BY_USER_SQL` selects `WHERE id = %s::uuid AND user_id = %s`, and
   `read_run` sets `bioagents.user_id` for the transaction before running it;
2. **row-level security** -- migration `0012_run_user.sql` puts policies on `runs` so that *even a
   query with no predicate at all* returns only the rows belonging to whoever the transaction names.

Control 2 is the one worth the trouble: it is the floor under a future endpoint that forgets the
`WHERE`. So the RLS tests here do not go through the endpoint. They connect as a **non-superuser**
role, set `bioagents.user_id`, run `SELECT * FROM runs` with no predicate, and count. A superuser
bypasses RLS unconditionally, so a test run as `postgres` would pass while proving nothing; the role
is created per test and owns nothing.

No model, no network. The app is built with a fake runner, an explicit key store and an explicit empty
environment; only its `conn_factory` points at the throw-away database.
"""
from __future__ import annotations

import os
import time
import uuid
from collections.abc import Callable, Iterator
from typing import Any

import psycopg
import pytest
from fastapi.testclient import TestClient
from psycopg import sql
from psycopg.conninfo import make_conninfo
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb

from bioagents.api.auth import USER_TOKEN_HEADER
from bioagents.api.clerk import ClerkVerifier
from bioagents.api.ratelimit import RateLimits
from bioagents.db import connect
from bioagents.steplog.runs import create_run

from tests.api.clerk_key import jwks, make_token
from tests.api.helpers import AUTH, CALLER, build_app
from tests.api.test_clerk import ORIGIN, FakeJwksClient

pytestmark = [
    pytest.mark.db,
    pytest.mark.skipif(os.environ.get("RUN_DB_TESTS") != "1", reason="set RUN_DB_TESTS=1 to run Postgres tests"),
]

ISSUER = "https://test-app.clerk.accounts.dev"
ALICE = "user_alice"
BOB = "user_bob"
ABSENT_RUN_ID = "11111111-2222-3333-4444-555555555555"

#: Generous on purpose: `_meter` spends a request token on every read, and the bucket is not the subject.
UNMETERED_ENOUGH = RateLimits(requests_per_minute=1000, max_concurrent_runs=4)

#: The setting `read_run` sets per transaction and the policies read.
USER_SETTING = "bioagents.user_id"


def token_for(user: str) -> str:
    now = int(time.time())
    return make_token({"azp": ORIGIN, "exp": now + 60, "iat": now, "iss": ISSUER,
                       "nbf": now - 5, "sid": f"sess_{user}", "sub": user, "v": 2})


def headers_for(user: str) -> dict[str, str]:
    """The UI's own key plus the person's token, which is how a browser request arrives."""
    return {**AUTH, USER_TOKEN_HEADER: token_for(user)}


def seed_run(conn: psycopg.Connection, *, user_id: str | None, caller: str | None = CALLER,
             agent: str = "targets") -> str:
    """One finished `runs` row owned by `user_id` (or by nobody), committed."""
    config: dict[str, Any] = {"entry": "api"}
    if caller is not None:
        config["api_caller"] = caller
    row = conn.execute(
        "INSERT INTO runs (agent, model, status, config, input, output, finished_at, user_id) "
        "VALUES (%s, 'claude-haiku-5-5', 'ok', %s, %s, %s, now(), %s) RETURNING id::text AS id",
        (agent, Jsonb(config), Jsonb({"query": "rank targets"}), Jsonb({"ranked": ["TREM2"]}), user_id),
    ).fetchone()
    assert row is not None
    conn.commit()
    return str(row["id"])


# ------------------------------------------------------------------------------------------ fixtures


@pytest.fixture
def conn_factory(temp_db_dsn: str) -> Callable[[], psycopg.Connection]:
    return lambda: connect(dsn=temp_db_dsn)


@pytest.fixture
def client(conn_factory: Callable[[], psycopg.Connection]) -> Iterator[TestClient]:
    verifier = ClerkVerifier(ISSUER, http_client=FakeJwksClient(jwks()), authorized_parties=(ORIGIN,))
    app = build_app(conn_factory=conn_factory, limits=UNMETERED_ENOUGH, clerk=verifier)
    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture
def unprivileged_dsn(migrated_conn: psycopg.Connection, temp_db_dsn: str) -> Iterator[str]:
    """A DSN for a fresh NOSUPERUSER role with plain read access to `runs`.

    Why this exists: `postgres` is a superuser, and Postgres lets a superuser read straight through
    every policy. Proving RLS as `postgres` proves nothing at all, so the isolation tests connect as
    this role instead -- which is also what production looks like, since Neon's application role is
    not a superuser.
    """
    role = f"t_rls_{uuid.uuid4().hex[:10]}"
    password = uuid.uuid4().hex  # throwaway, never logged, dropped with the role
    migrated_conn.execute(
        sql.SQL("CREATE ROLE {} LOGIN NOSUPERUSER PASSWORD {}").format(
            sql.Identifier(role), sql.Literal(password)))
    migrated_conn.execute(sql.SQL("GRANT USAGE ON SCHEMA public TO {}").format(sql.Identifier(role)))
    migrated_conn.execute(
        sql.SQL("GRANT SELECT, INSERT, UPDATE ON runs TO {}").format(sql.Identifier(role)))
    migrated_conn.commit()
    try:
        yield make_conninfo(temp_db_dsn, user=role, password=password)
    finally:
        migrated_conn.rollback()
        migrated_conn.execute(
            sql.SQL("REVOKE ALL ON runs FROM {}").format(sql.Identifier(role)))
        migrated_conn.execute(
            sql.SQL("REVOKE USAGE ON SCHEMA public FROM {}").format(sql.Identifier(role)))
        migrated_conn.execute(sql.SQL("DROP ROLE IF EXISTS {}").format(sql.Identifier(role)))
        migrated_conn.commit()


@pytest.fixture
def seeded(migrated_conn: psycopg.Connection) -> dict[str, str]:
    """One run for Alice, one for Bob, and one owned by no person at all."""
    return {
        "alice": seed_run(migrated_conn, user_id=ALICE),
        "bob": seed_run(migrated_conn, user_id=BOB),
        "machine": seed_run(migrated_conn, user_id=None),
    }


# --------------------------------------------------------------------------- the endpoint's scoping


def test_a_person_reads_their_own_run(client: TestClient, seeded: dict[str, str]) -> None:
    """ACCEPTED TWIN, first: without it every assertion below would pass on a broken endpoint."""
    answered = client.get(f"/v1/runs/{seeded['alice']}", headers=headers_for(ALICE))
    assert answered.status_code == 200, answered.text
    body = answered.json()
    assert body["run_id"] == seeded["alice"]
    assert body["result"]["agent"] == "targets"
    assert body["result"]["output"] == {"ranked": ["TREM2"]}


def test_another_persons_run_is_indistinguishable_from_an_id_that_was_never_issued(
    client: TestClient, seeded: dict[str, str]
) -> None:
    """Bytes, not status codes: a body that differs by a word tells a prober which run ids are real."""
    for reader, foreign in ((ALICE, seeded["bob"]), (BOB, seeded["alice"])):
        headers = headers_for(reader)
        not_theirs = client.get(f"/v1/runs/{foreign}", headers=headers)
        unknown = client.get(f"/v1/runs/{ABSENT_RUN_ID}", headers=headers)
        assert not_theirs.status_code == 404, f"{reader} read a run belonging to someone else"
        assert unknown.status_code == 404
        assert not_theirs.content == unknown.content, (
            f"{reader}: another person's run must answer exactly as an unissued id does\n"
            f"  not-theirs: {not_theirs.text}\n  unknown:    {unknown.text}")
        for secret in (foreign, ALICE, BOB, "targets"):
            assert secret not in not_theirs.text


def test_a_machine_run_is_invisible_to_a_signed_in_person(
    client: TestClient, seeded: dict[str, str]
) -> None:
    """A run the CLI started belongs to no person, so no person may read it back."""
    answered = client.get(f"/v1/runs/{seeded['machine']}", headers=headers_for(ALICE))
    assert answered.status_code == 404


def test_a_persons_run_is_invisible_to_the_ui_key_that_started_it(
    client: TestClient, seeded: dict[str, str]
) -> None:
    """The point of `user_id IS NULL` in the key query, and the reason it is not redundant.

    The UI presents one machine key for every researcher. Without that predicate, holding the UI's key
    -- or being any caller it was configured under -- would read every researcher's run.
    """
    answered = client.get(f"/v1/runs/{seeded['alice']}", headers=AUTH)
    assert answered.status_code == 404, "a bare machine key read a signed-in person's run"


def test_the_machine_key_still_reads_its_own_run(client: TestClient, seeded: dict[str, str]) -> None:
    """ACCEPTED TWIN for the rule above: the key path is narrowed, not broken."""
    answered = client.get(f"/v1/runs/{seeded['machine']}", headers=AUTH)
    assert answered.status_code == 200, answered.text
    assert answered.json()["run_id"] == seeded["machine"]


# ------------------------------------------------------------------- row-level security, on its own
#
# These bypass the endpoint entirely. They run the query a careless future endpoint would run -- no
# predicate at all -- as a role that cannot bypass policies, and assert the database refuses anyway.


def rows_visible_as(dsn: str, user_id: str | None) -> list[dict[str, Any]]:
    """Every row of `runs` an unprivileged connection can see while naming `user_id`, no predicate."""
    with psycopg.connect(dsn, row_factory=dict_row) as conn:
        if user_id is not None:
            conn.execute("SELECT set_config(%s, %s, true)", (USER_SETTING, user_id))
        return list(conn.execute("SELECT id::text AS id, user_id FROM runs").fetchall())


def test_row_level_security_is_enabled_and_forced_on_runs(migrated_conn: psycopg.Connection) -> None:
    """FORCE matters: without it the table's owner -- which the migration runs as -- ignores policies."""
    row = migrated_conn.execute(
        "SELECT relrowsecurity, relforcerowsecurity FROM pg_class WHERE relname = 'runs'").fetchone()
    assert row is not None
    assert row["relrowsecurity"] is True, "row-level security is not enabled on runs"
    assert row["relforcerowsecurity"] is True, "row-level security is not forced on runs"


def test_the_unprivileged_role_really_cannot_bypass_policies(unprivileged_dsn: str) -> None:
    """The fixture's own premise. A superuser reads through every policy, so if this role were one,
    every isolation test below would pass while proving nothing."""
    with psycopg.connect(unprivileged_dsn, row_factory=dict_row) as conn:
        row = conn.execute("SELECT usesuper FROM pg_user WHERE usename = current_user").fetchone()
        assert row is not None and row["usesuper"] is False
        assert conn.execute("SELECT row_security_active('runs') AS active").fetchone()["active"] is True


def test_a_named_person_sees_only_their_own_rows_even_with_no_predicate(
    unprivileged_dsn: str, seeded: dict[str, str]
) -> None:
    """The floor under the endpoint: the database itself filters, whatever SQL is sent."""
    for person, theirs in ((ALICE, seeded["alice"]), (BOB, seeded["bob"])):
        visible = rows_visible_as(unprivileged_dsn, person)
        assert [row["id"] for row in visible] == [theirs], (
            f"{person} saw {len(visible)} rows from an unfiltered SELECT; expected only their own")
        assert {row["user_id"] for row in visible} == {person}


def test_a_named_person_with_no_rows_sees_nothing_at_all(
    unprivileged_dsn: str, seeded: dict[str, str]
) -> None:
    """Including the machine-owned row: naming yourself does not grant the ownerless rows."""
    assert rows_visible_as(unprivileged_dsn, "user_nobody") == []


def test_naming_nobody_leaves_the_service_path_unfiltered(
    unprivileged_dsn: str, seeded: dict[str, str]
) -> None:
    """ACCEPTED TWIN for the policies, and the reason the app is not locked out of its own table.

    Every write path -- the runner, the step logger, the migrations -- runs without naming a person.
    If the policies refused those, the API would not be able to record a run at all. So with the
    setting unset all three rows are visible, which is exactly the behaviour before this migration.
    """
    visible = rows_visible_as(unprivileged_dsn, None)
    assert {row["id"] for row in visible} == set(seeded.values()), (
        "the service path lost rows: a connection that names no person must see the table as before")


def test_the_setting_does_not_survive_the_transaction(
    unprivileged_dsn: str, seeded: dict[str, str]
) -> None:
    """`set_config(..., true)` is transaction-local, so a pooled connection cannot leak one person's
    scope into the next request that borrows it. This is the test that makes the pooler safe."""
    with psycopg.connect(unprivileged_dsn, row_factory=dict_row) as conn:
        conn.execute("SELECT set_config(%s, %s, true)", (USER_SETTING, ALICE))
        assert len(conn.execute("SELECT id FROM runs").fetchall()) == 1
        conn.commit()  # the transaction ends, and the setting must end with it
        after = conn.execute("SELECT current_setting(%s, true) AS value", (USER_SETTING,)).fetchone()
        assert after is not None and not after["value"], (
            f"the scope outlived its transaction: {after['value']!r}")
        assert len(conn.execute("SELECT id FROM runs").fetchall()) == len(seeded)


def test_a_person_cannot_write_a_row_for_someone_else(
    unprivileged_dsn: str, seeded: dict[str, str]
) -> None:
    """The SELECT policy does not carry a WITH CHECK, so a scoped transaction may not insert at all.

    Writes are the service path's business. A transaction that has named a person is serving a browser
    request, and nothing in that path inserts runs, so refusing is right -- and it means a scoped
    transaction cannot forge a row under another person's id.
    """
    with psycopg.connect(unprivileged_dsn, row_factory=dict_row) as conn:
        conn.execute("SELECT set_config(%s, %s, true)", (USER_SETTING, ALICE))
        with pytest.raises(psycopg.errors.InsufficientPrivilege):
            conn.execute(
                "INSERT INTO runs (agent, model, config, input, user_id) "
                "VALUES ('targets', 'claude-haiku-5-5', '{}', '{}', %s)", (BOB,))


def test_read_run_refuses_an_empty_user_id_instead_of_unscoping_the_transaction(
    conn_factory: Callable[[], psycopg.Connection], seeded: dict[str, str]
) -> None:
    """An empty string satisfies the service policy (`current_setting(...) = ''`), so scoping a
    transaction to `''` would re-open every row and leave the application's WHERE as the only control.
    `read_run` validates at its own boundary rather than trusting the claim check one module away."""
    from bioagents.api.app import read_run

    with pytest.raises(ValueError):
        read_run(conn_factory, seeded["alice"], caller=CALLER, user_id="")

    # ACCEPTED TWIN: a real id still reads the row.
    found = read_run(conn_factory, seeded["alice"], caller=CALLER, user_id=ALICE)
    assert found is not None and found.run_id == seeded["alice"]


def test_create_run_records_the_user_id_it_is_given(migrated_conn: psycopg.Connection) -> None:
    """`steplog.runs.create_run` is the one writer of the column; this is its own check."""
    run_id = create_run(migrated_conn, agent="targets", model="claude-haiku-5-5",
                        config={"entry": "api"}, input={"query": "x"}, user_id=ALICE)
    migrated_conn.commit()
    row = migrated_conn.execute("SELECT user_id FROM runs WHERE id = %s::uuid", (run_id,)).fetchone()
    assert row is not None and row["user_id"] == ALICE


def test_create_run_leaves_the_user_id_null_when_it_is_not_given(
    migrated_conn: psycopg.Connection
) -> None:
    """ACCEPTED TWIN: the CLI and every existing caller still write ownerless rows."""
    run_id = create_run(migrated_conn, agent="targets", model="claude-haiku-5-5",
                        config={"entry": "cli"}, input={"query": "x"})
    migrated_conn.commit()
    row = migrated_conn.execute("SELECT user_id FROM runs WHERE id = %s::uuid", (run_id,)).fetchone()
    assert row is not None and row["user_id"] is None
