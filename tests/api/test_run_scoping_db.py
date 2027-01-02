"""`GET /v1/runs/{run_id}` is scoped to the key that started the run -- proved against real Postgres.

Ticket T19. The access control is a predicate in SQL, not a branch in Python:

    app.py:_RUN_BY_KEY_SQL  SELECT ... WHERE id = %s::uuid AND user_id IS NULL AND config->>'api_caller' = %s
    runner.py               UPDATE runs SET config = config || %s, user_id = %s WHERE id = %s::uuid

`user_id IS NULL` is the half that keeps a machine key out of a signed-in person's runs: a key reads
only rows that belong to no person. The person's own half is `_RUN_BY_USER_SQL`, whose isolation is
proved in `test_run_user_scoping_db.py` -- in the database's own row-level security as well as here.

Until this file existed that SQL had never been executed by a database. Reading the schema and
concluding that `config` is JSONB and `->>` is valid is reasoning, not a run: an access control that
has never touched its store is a claim. Everything here therefore works against a throw-away Postgres
(`temp_db_dsn` / `migrated_conn` from `tests/db/conftest.py`, a fresh database per test, dropped on
teardown), which means it **skips locally and executes in CI**, where the workflow starts a Postgres
service with RUN_DB_TESTS=1.

What is pinned, and why each one is load-bearing:

1. a run tagged for caller A is invisible to caller B -- and B's 404 is *byte-identical* to the 404
   for an id that was never issued. A different body is still a leak: it tells a prober which run ids
   are real, and a run id alone says that some other key asked this deployment about a gene;
2. the accepted twin -- caller A reads its own run and gets 200 with the right agent on it. Without
   it, breaking the endpoint for everyone would pass assertion 1 perfectly (CLAUDE.md: every guard
   needs an accepted twin);
3. a row with no `api_caller` is invisible to everyone, including a CLI-started run. **That is the
   owner's decision of 2026-12-29 (fail closed), not an oversight** -- see the test's own docstring;
4. the tag *merges* into the config the row already had rather than replacing it;
5. a malformed run id does not become a 500 (in `test_run_id_validation.py`, which needs no database).

The last two tests are the mutation harness, in the style of `tests/test_t14_tests_can_fail.py`: they
break the predicate with `monkeypatch` (a test-writer may not edit `src/`) and assert that the checks
above fail. A test for an access control that cannot fail is worse than no test, because it reads as
proof.

No model is called and no network is touched: the app is built with a fake runner, an explicit key
store and an explicit empty environment, and only its `conn_factory` points at the temp database.
"""
from __future__ import annotations

import os
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from typing import Any

import psycopg
import pytest
from fastapi.testclient import TestClient
from psycopg import errors as pg_errors
from psycopg.types.json import Jsonb

from bioagents.api import app as app_module
from bioagents.api.ratelimit import RateLimits
from bioagents.api.runner import AgentRunner
from bioagents.config import Settings
from bioagents.db import connect
from tests.api.helpers import AUTH, CALLER, OTHER_AUTH, OTHER_CALLER
from tests.api.helpers import build_app as build_api

pytestmark = [
    pytest.mark.db,
    pytest.mark.skipif(os.environ.get("RUN_DB_TESTS") != "1", reason="set RUN_DB_TESTS=1 to run Postgres tests"),
]

#: A syntactically valid UUID that is deliberately never inserted: the reference 404.
ABSENT_RUN_ID = "11111111-2222-3333-4444-555555555555"

#: The agent and model written onto the seeded rows. `targets` is agent 12; the name only has to be a
#: string the endpoint echoes back, but a real one keeps the row honest.
SEEDED_AGENT = "targets"
SEEDED_MODEL = "claude-haiku-5-5"

#: Generous on purpose: `_meter` spends a request token on every one of these reads (finding 9), and
#: the point of these tests is the scoping, not the bucket (that is `test_ratelimit.py`'s subject).
UNMETERED_ENOUGH = RateLimits(requests_per_minute=1000, max_concurrent_runs=4)


# ----------------------------------------------------------------------------------- seeding helpers


def insert_run(conn: psycopg.Connection, config: dict[str, Any], *, status: str = "ok",
               agent: str = SEEDED_AGENT, finished: bool = False,
               output: dict[str, Any] | None = None) -> str:
    """One `runs` row with exactly `config` on it; returns its id as text."""
    row = conn.execute(
        "INSERT INTO runs (agent, model, status, config, input, output, finished_at) "
        "VALUES (%s, %s, %s, %s, %s, %s, CASE WHEN %s::boolean THEN now() ELSE NULL END) "
        "RETURNING id::text AS id",
        (agent, SEEDED_MODEL, status, Jsonb(config), Jsonb({"query": "rank targets"}),
         None if output is None else Jsonb(output), finished),
    ).fetchone()
    assert row is not None
    return str(row["id"])


def insert_step(conn: psycopg.Connection, run_id: str, index: int, *, kind: str = "tool",
                name: str = "vector_tool", duration_ms: int = 12, error: str | None = None) -> None:
    """One `run_steps` row, so the accepted twin can see the step summary the endpoint builds."""
    conn.execute(
        "INSERT INTO run_steps (run_id, step_index, kind, name, inputs, duration_ms, error, started_at) "
        "VALUES (%s::uuid, %s, %s, %s, %s, %s, %s, now())",
        (run_id, index, kind, name, Jsonb({"gene": "TREM2"}), duration_ms, error),
    )


def config_of(conn: psycopg.Connection, run_id: str) -> dict[str, Any]:
    """The row's `config` as a dict, read on a connection that is not the one that wrote it."""
    conn.rollback()  # fresh snapshot: the tag was committed by a different connection
    row = conn.execute("SELECT config FROM runs WHERE id = %s::uuid", (run_id,)).fetchone()
    assert row is not None, "the seeded run disappeared"
    return dict(row["config"])


@dataclass(frozen=True)
class SeededRuns:
    """Four rows that differ only in what their `config` records about who started them."""

    owned_by_a: str   # config.api_caller = CALLER      (the key `AUTH` presents)
    owned_by_b: str   # config.api_caller = OTHER_CALLER (the key `OTHER_AUTH` presents)
    cli_run: str      # config.entry = "cli", no api_caller at all
    bare_config: str  # config = {} -- the column's own default, e.g. a row from an older build


# ------------------------------------------------------------------------------------------ fixtures


@pytest.fixture
def seeded(migrated_conn: psycopg.Connection) -> SeededRuns:
    """Commit the four runs the scoping tests read back."""
    owned_by_a = insert_run(migrated_conn, {"entry": "api", "api_caller": CALLER},
                            finished=True, output={"ranked": ["TREM2"]})
    insert_step(migrated_conn, owned_by_a, 0, kind="llm", name="plan", duration_ms=700)
    insert_step(migrated_conn, owned_by_a, 1, kind="tool", name="vector_tool", error="timeout")
    runs = SeededRuns(
        owned_by_a=owned_by_a,
        owned_by_b=insert_run(migrated_conn, {"entry": "api", "api_caller": OTHER_CALLER}),
        cli_run=insert_run(migrated_conn, {"entry": "cli"}),
        bare_config=insert_run(migrated_conn, {}),
    )
    migrated_conn.commit()
    return runs


@pytest.fixture
def conn_factory(temp_db_dsn: str) -> Callable[[], psycopg.Connection]:
    """A factory that hands `read_run` a fresh connection to the throw-away database, as the app does."""
    return lambda: connect(dsn=temp_db_dsn)


@pytest.fixture
def client(conn_factory: Callable[[], psycopg.Connection]) -> Iterator[TestClient]:
    """The real app -- auth, metering, routes, `read_run` -- over the temp database and a fake runner."""
    with TestClient(build_api(conn_factory=conn_factory, limits=UNMETERED_ENOUGH)) as test_client:
        yield test_client


# ------------------------------------------------------------- the checks, as functions the mutations reuse
#
# The assertions live in functions rather than directly in the tests so the mutation harness at the
# bottom can run the very same checks under a broken predicate and assert that they fail. Importing a
# `test_*` function would collect it twice (see tests/test_t14_tests_can_fail.py); these are not tests.


def assert_another_keys_run_is_indistinguishable_from_an_unknown_id(
    client: TestClient, seeded: SeededRuns
) -> None:
    """Each caller gets, for the other caller's run, exactly the 404 an unissued id gets."""
    for label, headers, foreign_run in (
        ("B reading A's run", OTHER_AUTH, seeded.owned_by_a),
        ("A reading B's run", AUTH, seeded.owned_by_b),
    ):
        foreign = client.get(f"/v1/runs/{foreign_run}", headers=headers)
        absent = client.get(f"/v1/runs/{ABSENT_RUN_ID}", headers=headers)
        assert foreign.status_code == 404, f"{label}: expected 404, got {foreign.status_code} {foreign.text}"
        assert absent.status_code == 404, f"{label}: the reference id should be a 404 too"
        # Bytes, not parsed JSON: a body that differs by a word still tells a prober which ids exist.
        assert foreign.content == absent.content, (
            f"{label}: a run that is not yours must be byte-identical to an id that was never issued\n"
            f"  not-yours: {foreign.text}\n  unknown:   {absent.text}"
        )
        assert foreign.headers.get("content-type") == absent.headers.get("content-type"), label
        # And the body names nothing about the run or its owner.
        for secret in (foreign_run, CALLER, OTHER_CALLER, SEEDED_AGENT):
            assert secret not in foreign.text, f"{label}: the 404 leaked {secret!r}"


def assert_a_row_with_no_api_caller_is_invisible_to_everyone(
    client: TestClient, seeded: SeededRuns
) -> None:
    """Neither key may read a row whose config records no `api_caller`."""
    reference = {"A": client.get(f"/v1/runs/{ABSENT_RUN_ID}", headers=AUTH),
                 "B": client.get(f"/v1/runs/{ABSENT_RUN_ID}", headers=OTHER_AUTH)}
    for who, headers in (("A", AUTH), ("B", OTHER_AUTH)):
        for label, run_id in (("a CLI-started run", seeded.cli_run), ("an empty config", seeded.bare_config)):
            response = client.get(f"/v1/runs/{run_id}", headers=headers)
            assert response.status_code == 404, (
                f"caller {who} could read {label} ({response.status_code}): a run with no recorded "
                f"caller belongs to nobody and must be readable by nobody"
            )
            assert response.content == reference[who].content, f"caller {who}, {label}"


# ------------------------------------------------------------------ 1. another key's run is not there


def test_a_run_started_by_another_key_answers_exactly_as_an_unknown_id_does(
    client: TestClient, seeded: SeededRuns
) -> None:
    """The core of the ticket: ownership is enforced by the database, and the refusal says nothing.

    Both directions are checked -- B cannot read A's run and A cannot read B's -- so a predicate that
    happened to favour one configured key would be caught. The comparison is against the 404 for
    `ABSENT_RUN_ID`, fetched by the same caller in the same app, so status, body bytes and content type
    all have to match: "not yours" and "no such run" must be the same answer.
    """
    assert_another_keys_run_is_indistinguishable_from_an_unknown_id(client, seeded)


def test_the_scoping_happens_in_sql_so_no_foreign_row_is_ever_fetched(
    seeded: SeededRuns, conn_factory: Callable[[], psycopg.Connection]
) -> None:
    """`read_run` returns None for a foreign run, not a `RunInfo` that something later has to suppress.

    Called directly rather than over HTTP: the endpoint could in principle turn a fetched row into a
    404, and then one refactor away the row would be rendered. The comment at `app.py:401` claims there
    is "no path on which an unscoped RunInfo could be built", and this is that claim executed.
    """
    assert app_module.read_run(conn_factory, seeded.owned_by_b, caller=CALLER) is None
    assert app_module.read_run(conn_factory, seeded.owned_by_a, caller=OTHER_CALLER) is None
    assert app_module.read_run(conn_factory, ABSENT_RUN_ID, caller=CALLER) is None
    # The accepted twin at this level too, so "returns None for everything" cannot pass.
    mine = app_module.read_run(conn_factory, seeded.owned_by_a, caller=CALLER)
    assert mine is not None and mine.run_id == seeded.owned_by_a


# ----------------------------------------------------------------------------- 2. the accepted twin


def test_the_key_that_started_a_run_reads_it_back(client: TestClient, seeded: SeededRuns) -> None:
    """MANDATORY twin: scoping must not have turned `/v1/runs/{id}` into a 404 for everybody.

    Asserted on the content, not just the status: the right run id, the right agent and model, the
    recorded status, and the step summary built from `run_steps` -- including the failed step, which is
    reported as `failed: true` rather than with its error text.
    """
    response = client.get(f"/v1/runs/{seeded.owned_by_a}", headers=AUTH)
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["status"] == "ok"
    assert body["run_id"] == seeded.owned_by_a
    result = body["result"]
    assert result["run_id"] == seeded.owned_by_a
    assert result["agent"] == SEEDED_AGENT, "the endpoint must report the run's own agent"
    assert result["model"] == SEEDED_MODEL
    assert result["output"] == {"ranked": ["TREM2"]}
    assert result["finished_at"] is not None
    assert result["steps_total"] == 2
    assert [(step["step_index"], step["kind"], step["name"], step["failed"]) for step in result["steps"]] == [
        (0, "llm", "plan", False),
        (1, "tool", "vector_tool", True),
    ]


def test_each_key_reads_its_own_run_and_only_its_own(client: TestClient, seeded: SeededRuns) -> None:
    """The twin for the second key: both configured callers are served their own run.

    This is what makes assertion 1 mean something. If the predicate matched nothing, every 404 above
    would still be identical and the suite would be green on a dead endpoint.
    """
    assert client.get(f"/v1/runs/{seeded.owned_by_a}", headers=AUTH).status_code == 200
    assert client.get(f"/v1/runs/{seeded.owned_by_b}", headers=OTHER_AUTH).status_code == 200
    assert client.get(f"/v1/runs/{seeded.owned_by_a}", headers=OTHER_AUTH).status_code == 404
    assert client.get(f"/v1/runs/{seeded.owned_by_b}", headers=AUTH).status_code == 404


# ---------------------------------------------------------------------------- 3. fail closed, on purpose


def test_a_run_with_no_api_caller_is_invisible_to_every_key(
    client: TestClient, seeded: SeededRuns
) -> None:
    """A row with no `api_caller` -- a CLI-started run, or `config = {}` -- belongs to nobody.

    **This is a decision, not an accident. Do not "fix" it.** A run started from the command line records
    `config.entry = "cli"` and no API caller, so there is no key it could be shown to; the owner was asked
    on 2026-12-29 whether a CLI run should instead be readable by any authenticated key (so the UI could
    open a permalink for it) and answered: leave it closed, fail closed. Making these rows readable means
    every API key can read every CLI run on the deployment, which is the fail-open direction.

    `config = {}` is in here as well because it is the column's own default: a row written by an older
    build, or one whose tag failed to be written (`runner._tag_run_caller` logs and moves on precisely so
    that a failure leaves the run unreadable instead of readable by everyone).

    If this behaviour is ever changed deliberately, the change belongs in `docs/CONTRACT.md` first, and
    this test should be rewritten to pin the new rule -- not deleted.
    """
    assert_a_row_with_no_api_caller_is_invisible_to_everyone(client, seeded)


# ------------------------------------------------------------------- 4. the tag merges, never replaces


def test_tagging_a_run_merges_the_caller_into_the_config_already_on_the_row(
    client: TestClient, seeded: SeededRuns, conn_factory: Callable[[], psycopg.Connection],
    migrated_conn: psycopg.Connection,
) -> None:
    """`config = config || %s` must preserve the keys the row already had (agents 1-4's path).

    Agents 1-4 create their own `runs` row inside the pipeline, which knows nothing about API callers,
    so the runner tags that row afterwards. If the UPDATE assigned instead of merging, whatever the
    pipeline recorded on the row -- the settings a run was made with -- would be silently destroyed every
    time a run was tagged, and nothing about the endpoint would look wrong.

    The row starts with three keys and no `api_caller`, so it is also a second instance of assertion 3:
    unreadable before the tag, readable by exactly one key after it.
    """
    before = {"entry": "cli", "budget_usd": 1.0, "ingest": {"papers": 10}}
    run_id = insert_run(migrated_conn, before, agent="ask")
    migrated_conn.commit()

    assert client.get(f"/v1/runs/{run_id}", headers=AUTH).status_code == 404, (
        "before tagging, the row has no api_caller and must belong to nobody"
    )

    runner = AgentRunner(Settings(), conn_factory=conn_factory, curate=False)
    runner._tag_run_caller(run_id, CALLER)

    after = config_of(migrated_conn, run_id)
    assert after["budget_usd"] == 1.0, "the merge dropped a key the row already had"
    assert after["ingest"] == {"papers": 10}, "the merge dropped a nested key the row already had"
    assert after["api_caller"] == CALLER
    # `||` is right-biased, so the tag's own keys win: `entry` moves from "cli" to "api". Pinned because
    # it is the one key the tag overwrites, and it is the honest record (this run was finished over HTTP).
    assert after["entry"] == "api"
    assert set(after) == {"entry", "budget_usd", "ingest", "api_caller"}, after

    # And the tag is what the endpoint reads: the same row is now readable, by that caller alone.
    tagged = client.get(f"/v1/runs/{run_id}", headers=AUTH)
    assert tagged.status_code == 200, tagged.text
    assert tagged.json()["result"]["agent"] == "ask"
    assert client.get(f"/v1/runs/{run_id}", headers=OTHER_AUTH).status_code == 404


def test_a_tag_written_for_one_caller_does_not_reach_any_other_run(
    seeded: SeededRuns, conn_factory: Callable[[], psycopg.Connection],
    migrated_conn: psycopg.Connection,
) -> None:
    """The UPDATE is scoped by id: tagging one run must not re-own the rest of the table.

    `WHERE id = %s::uuid` with no id would tag every row, which no test of a single run would notice.
    """
    runner = AgentRunner(Settings(), conn_factory=conn_factory, curate=False)
    runner._tag_run_caller(seeded.cli_run, CALLER)

    assert config_of(migrated_conn, seeded.cli_run)["api_caller"] == CALLER
    assert config_of(migrated_conn, seeded.bare_config) == {}, "another run was tagged as collateral"
    assert config_of(migrated_conn, seeded.owned_by_b)["api_caller"] == OTHER_CALLER, (
        "tagging one run reassigned another run's owner"
    )


def test_tagging_a_run_id_that_is_not_there_changes_nothing_and_raises_nothing(
    seeded: SeededRuns, conn_factory: Callable[[], psycopg.Connection],
    migrated_conn: psycopg.Connection,
) -> None:
    """An UPDATE matching no row is a no-op, and the runner swallows a failure by design.

    The run is already finished by the time it is tagged, so a tag that cannot be written must not take
    the result down with it -- it just leaves the run unreadable over the API (the safe direction).
    """
    runner = AgentRunner(Settings(), conn_factory=conn_factory, curate=False)
    runner._tag_run_caller(ABSENT_RUN_ID, CALLER)          # no row: silent no-op
    runner._tag_run_caller("not-a-uuid-at-all", CALLER)    # invalid cast: logged by type, not raised
    assert config_of(migrated_conn, seeded.bare_config) == {}


# ----------------------------------------------------------- 5. a malformed id reaches the database as nothing


def test_a_malformed_run_id_is_refused_by_the_endpoint_before_any_sql_runs(
    client: TestClient, seeded: SeededRuns, conn_factory: Callable[[], psycopg.Connection]
) -> None:
    """400 from the route's own UUID check; `%s::uuid` is never asked to parse the caller's text.

    Pinned at both levels because the second one is the answer to "what does `%s::uuid` do with it":
    Postgres raises `invalid input syntax for type uuid`, a `psycopg.DataError`. That is **not** a defect
    -- the route validates the id first and answers 400, and even if that check were removed the route's
    own `except Exception` turns a read failure into 503, never a 500 with a driver message in it. The
    raise is pinned here so that nobody deletes the route's check believing the cast is harmless.
    """
    for bad in ("not-a-uuid", "12345", "00000000-0000-0000-0000-00000000bee", f"{seeded.owned_by_a}x",
                "' OR 1=1 --", "null", "0"):
        response = client.get(f"/v1/runs/{bad}", headers=AUTH)
        assert response.status_code == 400, f"{bad!r} gave {response.status_code}: {response.text}"
        assert response.json()["type"] == "invalid_request"

    with pytest.raises(pg_errors.DataError):
        app_module.read_run(conn_factory, "not-a-uuid", caller=CALLER)


# ------------------------------------------------------------------------------- the mutation harness
#
# Proof that the checks above bite. The predicate is replaced with `monkeypatch.setattr` rather than by
# editing app.py, which a test-writer may not do; `read_run` reads `_RUN_BY_KEY_SQL` from its module
# globals at call time, so patching that name is exactly as effective as editing the line.

#: A failing pytest assertion arrives as AssertionError (or Failed, from pytest.raises).
FAILURES = (AssertionError, pytest.fail.Exception)

# MUTATION 1: the caller predicate is gone. `%s::text IS NOT NULL` is always true and consumes the
# second parameter, which is what makes it the behaviour of a query with no predicate at all:
#
#   - FROM runs WHERE id = %s::uuid AND user_id IS NULL AND config->>'api_caller' = %s
#   + FROM runs WHERE id = %s::uuid AND %s::text IS NOT NULL
UNSCOPED_SQL = (
    "SELECT id::text AS id, agent, model, status, started_at, finished_at, output "
    "FROM runs WHERE id = %s::uuid AND %s::text IS NOT NULL"
)

# MUTATION 2: the plausible "be kind to CLI runs" change -- show a run nobody owns to anyone who asks.
# It is the exact change the owner declined on 2026-12-29, and it leaves assertion 1 passing.
#
#   + ... AND user_id IS NULL AND (config->>'api_caller' = %s OR config->>'api_caller' IS NULL)
FAIL_OPEN_SQL = (
    "SELECT id::text AS id, agent, model, status, started_at, finished_at, output "
    "FROM runs WHERE id = %s::uuid AND user_id IS NULL "
    "AND (config->>'api_caller' = %s OR config->>'api_caller' IS NULL)"
)


def test_dropping_the_caller_predicate_is_caught(
    client: TestClient, seeded: SeededRuns, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Unscope the query and both access-control checks must fail, while the twin still passes."""
    monkeypatch.setattr(app_module, "_RUN_BY_KEY_SQL", UNSCOPED_SQL)

    with pytest.raises(FAILURES) as foreign:
        assert_another_keys_run_is_indistinguishable_from_an_unknown_id(client, seeded)
    assert "expected 404" in str(foreign.value)

    with pytest.raises(FAILURES) as untagged:
        assert_a_row_with_no_api_caller_is_invisible_to_everyone(client, seeded)
    assert "readable by nobody" in str(untagged.value)

    # The twin is unaffected, which is how we know the mutation broke the control and not the endpoint.
    assert client.get(f"/v1/runs/{seeded.owned_by_a}", headers=AUTH).status_code == 200


def test_showing_an_unowned_run_to_everyone_is_caught(
    client: TestClient, seeded: SeededRuns, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The fail-open mutation breaks assertion 3 **only** -- so the two assertions are independent.

    If assertion 3 were really just a restatement of assertion 1, this mutation would break both or
    neither, and the fail-closed rule would have no test of its own.
    """
    monkeypatch.setattr(app_module, "_RUN_BY_KEY_SQL", FAIL_OPEN_SQL)

    with pytest.raises(FAILURES) as untagged:
        assert_a_row_with_no_api_caller_is_invisible_to_everyone(client, seeded)
    assert "a CLI-started run" in str(untagged.value)

    # Still scoped between the two keys, which is exactly why assertion 1 alone is not enough.
    assert_another_keys_run_is_indistinguishable_from_an_unknown_id(client, seeded)


def test_the_mutation_harness_restored_the_real_query(client: TestClient, seeded: SeededRuns) -> None:
    """After the mutations, the shipped predicate must be back -- or this file poisons the suite."""
    assert "config->>'api_caller' = %s" in app_module._RUN_BY_KEY_SQL
    assert "user_id IS NULL" in app_module._RUN_BY_KEY_SQL
    assert_another_keys_run_is_indistinguishable_from_an_unknown_id(client, seeded)
    assert_a_row_with_no_api_caller_is_invisible_to_everyone(client, seeded)
    assert client.get(f"/v1/runs/{seeded.owned_by_a}", headers=AUTH).status_code == 200
