"""`GET /v1/runs/{run_id}` never turns a bad id or a broken store into a 500 (ticket T19, item 5).

The companion of `test_run_scoping_db.py`, and deliberately **not** database-gated: it needs no Postgres
and so it runs everywhere, including an agent worktree. The app is built with `no_database`, the factory
that raises if anything opens a connection, which is what makes the first assertion mean something -- the
route's own `uuid.UUID(run_id)` check answers 400 *before* `read_run` is reached, so a caller's text never
becomes a `%s::uuid` for Postgres to choke on.

The second assertion is the other half: when the store genuinely cannot be read, the caller gets 503 with
this API's own sentence, never a 500 and never a driver message (which carries the DSN, and so the
Postgres password).
"""
from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from tests.api.helpers import AUTH, API_KEY, CALLER, OTHER_CALLER, build_app, no_database

GOOD_RUN_ID = "11111111-2222-3333-4444-555555555555"

#: Every shape of "that is not a run id". A value with a `/` in it is left out on purpose: it is a
#: different path, answered by the router's own 404, and says nothing about this endpoint.
MALFORMED_IDS = [
    "not-a-uuid",
    "12345",
    "",                                        # trailing slash: no such route
    "00000000-0000-0000-0000-00000000bee",     # one character short of a UUID
    "00000000-0000-0000-0000-00000000beeff",   # one too many
    "' OR 1=1 --",
    "null",
    "undefined",
    "0",
    "x" * 1000,
]


@pytest.fixture
def client() -> TestClient:
    """The real app with a connection factory that raises if it is ever called."""
    return TestClient(build_app(conn_factory=no_database))


@pytest.mark.parametrize("bad", MALFORMED_IDS)
def test_a_malformed_run_id_is_a_400_and_never_opens_a_database_connection(
    client: TestClient, bad: str
) -> None:
    """400 or (for the empty segment) the router's 404 -- never a 500, and never a connection.

    `no_database` raises `AssertionError` when called, and an `AssertionError` inside the route would come
    back as a 500 or a 503. A 400 therefore proves the id was refused before the store was touched, which
    is the property worth pinning: the database is never asked to parse text a caller chose.
    """
    with client as live:
        response = live.get(f"/v1/runs/{bad}", headers=AUTH)
    assert response.status_code in (400, 404), f"{bad!r} gave {response.status_code}: {response.text}"
    body = response.json()
    assert body["status"] == response.status_code
    assert body["type"] in ("invalid_request", "not_found")
    # Nothing about the configuration, the keys or the store leaks into the refusal.
    for secret in (API_KEY, CALLER, OTHER_CALLER, "psycopg", "dsn", "password", "Traceback"):
        assert secret not in response.text, f"{bad!r} leaked {secret!r}"


def test_a_well_formed_id_is_not_refused_by_the_shape_check(client: TestClient) -> None:
    """The accepted twin for the id check: a real UUID gets past it and reaches the store.

    It reaches `no_database`, which raises, so the answer is the store's 503 rather than the 400 above.
    That is the point: the shape check must refuse malformed ids *only*, and a change that started
    refusing valid UUIDs would be invisible in the parametrised test, where everything is a 400 already.
    """
    with client as live:
        response = live.get(f"/v1/runs/{GOOD_RUN_ID}", headers=AUTH)
    assert response.status_code == 503, response.text
    body = response.json()
    assert body["type"] == "unavailable"
    assert body["detail"] == "the run store could not be read (AssertionError)"


def test_an_unreadable_store_is_a_503_with_no_internal_detail_in_it(client: TestClient) -> None:
    """A store that cannot be read is 503, by exception type alone -- not 500, and no message.

    `app.get_run` catches every exception from `read_run` and reports `type(exc).__name__`. A driver
    message would carry the DSN; a 500 would mean an unhandled crash, which `UnhandledErrorMiddleware`
    logs with a reference id. Pinned so a future refactor cannot let either out.
    """
    with client as live:
        response = live.get(f"/v1/runs/{GOOD_RUN_ID}", headers=AUTH)
    assert response.status_code == 503
    for forbidden in ("Traceback", "psycopg", "postgresql://", "password", "reference "):
        assert forbidden not in response.text, f"the 503 leaked {forbidden!r}"


def test_reading_a_run_still_needs_a_key(client: TestClient) -> None:
    """Scoping sits behind auth: with no key there is no caller to scope to, so it is a 401."""
    with client as live:
        assert live.get(f"/v1/runs/{GOOD_RUN_ID}").status_code == 401
        assert live.get(f"/v1/runs/{GOOD_RUN_ID}",
                        headers={"Authorization": "Bearer " + "z" * 40}).status_code == 401
        assert live.get("/v1/runs/not-a-uuid").status_code == 401, (
            "auth must be decided before the id is even looked at"
        )
