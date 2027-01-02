"""User accounts over the API: who a request is, and what that changes.

Three shapes of caller reach `require_principal`, and all three are exercised here through the real
app with a `TestClient`:

* a machine key alone -- the CLI and `curl`, which must behave exactly as before accounts existed;
* a machine key plus a forwarded session token -- the Next.js UI acting for a signed-in researcher;
* a session token alone in `Authorization` -- a client Clerk signed in, calling the API directly.

The Clerk side is a real `ClerkVerifier` over the throwaway key in `tests/api/clerk_key.py` and a
fake JWKS endpoint, so the tokens here are genuinely signed and genuinely verified. No network, no
Clerk account, no model and no database.
"""
from __future__ import annotations

import time
from typing import Any

import pytest
from fastapi.testclient import TestClient

from bioagents.api.auth import USER_TOKEN_HEADER, ApiKeyStore, Principal
from bioagents.api.clerk import ClerkUser, ClerkVerifier
from bioagents.api.ratelimit import (USER_BUCKET_PREFIX, RateLimiter, RateLimits, bucket_key,
                                     user_label)

from tests.api.clerk_key import jwks, make_token
from tests.api.helpers import AUTH, CALLER, RUN_PATH, build_app, payload_for
from tests.api.test_clerk import ORIGIN, FakeJwksClient

ISSUER = "https://test-app.clerk.accounts.dev"
ALICE = "user_alice"
BOB = "user_bob"


def token_for(user: str, **overrides: Any) -> str:
    """A signed session token naming one person."""
    now = int(time.time())
    payload: dict[str, Any] = {
        "azp": ORIGIN, "exp": now + 60, "iat": now, "iss": ISSUER,
        "nbf": now - 5, "sid": f"sess_{user}", "sub": user, "v": 2,
    }
    payload.update(overrides)
    return make_token({key: value for key, value in payload.items() if value is not None})


def verifier() -> ClerkVerifier:
    return ClerkVerifier(ISSUER, http_client=FakeJwksClient(jwks()), authorized_parties=(ORIGIN,))


def client_with_clerk(**kwargs: Any) -> TestClient:
    return TestClient(build_app(clerk=verifier(), **kwargs))


# --------------------------------------------------------------------------------- the principal


class TestPrincipal:
    """The value object: what a caller is called, and which bucket it spends from."""

    def test_a_machine_key_alone_is_named_after_its_key(self) -> None:
        principal = Principal(api_key_name=CALLER)
        assert principal.name == CALLER
        assert principal.user_id is None
        assert principal.rate_limit_key == CALLER
        assert principal.describe() == CALLER

    def test_a_person_behind_a_key_is_metered_as_the_person_but_logged_as_both(self) -> None:
        """The whole point of keying on the user: the UI's key is one key for every researcher."""
        principal = Principal(api_key_name=CALLER, user=ClerkUser(user_id=ALICE, session_id="s"))
        assert principal.name == CALLER, "the run row still records which key asked"
        assert principal.user_id == ALICE
        assert principal.rate_limit_key == f"{USER_BUCKET_PREFIX}{ALICE}"
        assert ALICE in principal.describe() and CALLER in principal.describe()

    def test_a_person_with_no_key_is_named_after_themselves(self) -> None:
        principal = Principal(user=ClerkUser(user_id=ALICE))
        assert principal.name == f"{USER_BUCKET_PREFIX}{ALICE}"
        assert principal.rate_limit_key == f"{USER_BUCKET_PREFIX}{ALICE}"

    def test_a_principal_that_is_nobody_cannot_be_built(self) -> None:
        with pytest.raises(ValueError):
            Principal()

    def test_two_people_behind_one_key_do_not_share_a_bucket(self) -> None:
        alice = Principal(api_key_name=CALLER, user=ClerkUser(user_id=ALICE))
        bob = Principal(api_key_name=CALLER, user=ClerkUser(user_id=BOB))
        assert alice.rate_limit_key != bob.rate_limit_key


class TestBucketKey:
    def test_a_user_key_can_never_collide_with_an_api_key_name(self) -> None:
        """An API key may legitimately be *named* after a user id; the two must still differ.

        `ApiKeyStore.parse` allows letters, digits, `.`, `_` and `-`, so `user_alice` is a name an
        operator could choose. The prefix contains a colon, which that pattern forbids, so no key
        name can be written that lands in a person's bucket.
        """
        store = ApiKeyStore.parse(f"{ALICE}:{'k' * 40}")
        assert store.names == (ALICE,), "this name is not one the key store accepts; fix the fixture"
        assert bucket_key(api_key_name=ALICE, user_id=None) != bucket_key(api_key_name=None, user_id=ALICE)

        # Written as the prefixed form, the colon is read as the name/key separator: the entry parses
        # as a key called "clerk" rather than one called "clerk:user_alice". Either way the name a
        # store can hold is never a user bucket key, which is the invariant that matters.
        prefixed = ApiKeyStore.parse(f"{USER_BUCKET_PREFIX}{ALICE}:{'k' * 40}")
        assert f"{USER_BUCKET_PREFIX}{ALICE}" not in prefixed.names
        assert all(":" not in name for name in prefixed.names)

    def test_the_user_wins_when_there_is_both(self) -> None:
        assert bucket_key(api_key_name=CALLER, user_id=ALICE) == f"{USER_BUCKET_PREFIX}{ALICE}"

    def test_the_key_is_used_when_there_is_no_user(self) -> None:
        assert bucket_key(api_key_name=CALLER, user_id=None) == CALLER
        assert bucket_key(api_key_name=CALLER, user_id="   ") == CALLER

    def test_a_key_for_nobody_at_all_is_refused(self) -> None:
        with pytest.raises(ValueError):
            bucket_key(api_key_name=None, user_id=None)


class TestUserLabel:
    """`user_label` is what a run row records; `bucket_key` is what the limiter counts. Same spelling
    today, separate functions so a change made for the limiter cannot silently rewrite run rows."""

    def test_it_spells_a_person_the_same_way_the_bucket_does(self) -> None:
        assert user_label(ALICE) == bucket_key(api_key_name=None, user_id=ALICE)

    def test_it_refuses_to_label_nobody(self) -> None:
        for empty in (None, "", "   "):
            with pytest.raises(ValueError):
                user_label(empty)


# --------------------------------------------------------------------------------- through the app


class TestTheMachineKeyPathIsUnchanged:
    """The existing contract. A deployment with no Clerk instance must behave as it always did."""

    def test_a_key_alone_is_served_with_no_clerk_configured(self) -> None:
        with TestClient(build_app()) as client:
            assert client.get("/v1/agents", headers=AUTH).status_code == 200

    def test_a_key_alone_is_served_with_clerk_configured(self) -> None:
        """ACCEPTED TWIN: turning accounts on does not start refusing the CLI."""
        with client_with_clerk() as client:
            assert client.get("/v1/agents", headers=AUTH).status_code == 200

    def test_the_run_reaches_the_runner_with_no_user(self) -> None:
        from tests.api.helpers import FakeRunner

        runner = FakeRunner()
        with client_with_clerk(runner=runner) as client:
            assert client.post(RUN_PATH, headers=AUTH, json=payload_for()).status_code == 200
        assert runner.users == [None], "a machine call must not invent a user"
        assert runner.calls == [("targets", CALLER)]

    def test_a_session_token_is_refused_when_no_clerk_instance_is_configured(self) -> None:
        """Fail closed: an app with no verifier cannot check a token, so it must not accept one."""
        with TestClient(build_app()) as client:
            answered = client.get("/v1/agents", headers={"Authorization": f"Bearer {token_for(ALICE)}"})
            assert answered.status_code == 401


class TestAKeyActingForAPerson:
    """The UI's path: its own key in `Authorization`, the researcher's token in the extra header."""

    def test_the_run_is_attributed_to_the_person(self) -> None:
        from tests.api.helpers import FakeRunner

        runner = FakeRunner()
        with client_with_clerk(runner=runner) as client:
            answered = client.post(RUN_PATH, json=payload_for(),
                                   headers={**AUTH, USER_TOKEN_HEADER: token_for(ALICE)})
            assert answered.status_code == 200, answered.text
        assert runner.users == [ALICE]
        assert runner.calls == [("targets", CALLER)], "the key that asked is still recorded"

    def test_a_forwarded_token_that_does_not_verify_is_a_401_not_an_anonymous_run(self) -> None:
        """A UI bug must not quietly bill a run to nobody; it must stop at the door."""
        from tests.api.helpers import FakeRunner

        runner = FakeRunner()
        with client_with_clerk(runner=runner) as client:
            answered = client.post(RUN_PATH, json=payload_for(),
                                   headers={**AUTH, USER_TOKEN_HEADER: "not-a-token"})
            assert answered.status_code == 401
        assert runner.calls == [], "a refused request reached the runner"

    def test_an_expired_forwarded_token_is_a_401(self) -> None:
        with client_with_clerk() as client:
            stale = token_for(ALICE, exp=int(time.time()) - 3_600)
            answered = client.get("/v1/agents", headers={**AUTH, USER_TOKEN_HEADER: stale})
            assert answered.status_code == 401

    def test_an_empty_forwarded_header_is_treated_as_no_person_rather_than_a_refusal(self) -> None:
        """ACCEPTED TWIN: a proxy that sends the header with nothing in it has nobody signed in."""
        with client_with_clerk() as client:
            answered = client.get("/v1/agents", headers={**AUTH, USER_TOKEN_HEADER: "  "})
            assert answered.status_code == 200

    def test_the_refusal_never_names_the_token_or_the_user(self) -> None:
        with client_with_clerk() as client:
            presented = token_for(ALICE, exp=int(time.time()) - 3_600)
            answered = client.get("/v1/agents", headers={**AUTH, USER_TOKEN_HEADER: presented})
            assert presented not in answered.text
            assert ALICE not in answered.text


class TestAPersonWithNoMachineKey:
    """A signed-in client calling the API directly, with its session token as the bearer credential."""

    def test_a_valid_session_token_authenticates(self) -> None:
        with client_with_clerk() as client:
            answered = client.get("/v1/agents",
                                  headers={"Authorization": f"Bearer {token_for(ALICE)}"})
            assert answered.status_code == 200, answered.text

    def test_the_run_is_attributed_to_that_person_and_to_no_key(self) -> None:
        from tests.api.helpers import FakeRunner

        runner = FakeRunner()
        with client_with_clerk(runner=runner) as client:
            answered = client.post(RUN_PATH, json=payload_for(),
                                   headers={"Authorization": f"Bearer {token_for(BOB)}"})
            assert answered.status_code == 200, answered.text
        assert runner.users == [BOB]
        assert runner.calls == [("targets", f"{USER_BUCKET_PREFIX}{BOB}")]

    def test_a_token_from_another_clerk_instance_is_refused(self) -> None:
        with client_with_clerk() as client:
            forged = token_for(ALICE, iss="https://someone-else.clerk.accounts.dev")
            assert client.get("/v1/agents",
                              headers={"Authorization": f"Bearer {forged}"}).status_code == 401

    def test_a_wrong_bearer_credential_is_still_one_indistinguishable_401(self) -> None:
        """A prober must not be able to tell "not a key" from "not a valid token"."""
        with client_with_clerk() as client:
            as_key = client.get("/v1/agents", headers={"Authorization": f"Bearer {'z' * 40}"})
            as_token = client.get("/v1/agents",
                                  headers={"Authorization": f"Bearer {token_for(ALICE, exp=1)}"})
            assert as_key.status_code == as_token.status_code == 401
            assert as_key.json()["detail"] == as_token.json()["detail"]


class TestTheLimiterIsPerPerson:
    def test_one_persons_exhausted_bucket_does_not_refuse_another(self) -> None:
        """The behaviour the per-user key buys: two researchers behind one UI key, one allowance each."""
        limiter = RateLimiter(RateLimits(requests_per_minute=1, max_concurrent_runs=1))
        with client_with_clerk(limiter=limiter) as client:
            alice = {**AUTH, USER_TOKEN_HEADER: token_for(ALICE)}
            bob = {**AUTH, USER_TOKEN_HEADER: token_for(BOB)}
            assert client.get("/v1/agents", headers=alice).status_code == 200
            assert client.get("/v1/agents", headers=alice).status_code == 429
            assert client.get("/v1/agents", headers=bob).status_code == 200, (
                "Bob was refused for Alice's spending: the limiter is keyed on the API key, not the person"
            )

    def test_a_persons_bucket_is_theirs_across_both_ways_of_calling(self) -> None:
        """Forwarded by the UI or presented directly, it is the same person and the same allowance."""
        limiter = RateLimiter(RateLimits(requests_per_minute=1, max_concurrent_runs=1))
        with client_with_clerk(limiter=limiter) as client:
            assert client.get("/v1/agents",
                              headers={**AUTH, USER_TOKEN_HEADER: token_for(ALICE)}).status_code == 200
            assert client.get("/v1/agents", headers={
                "Authorization": f"Bearer {token_for(ALICE)}"}).status_code == 429

    def test_a_machine_caller_still_has_its_own_bucket(self) -> None:
        limiter = RateLimiter(RateLimits(requests_per_minute=1, max_concurrent_runs=1))
        with client_with_clerk(limiter=limiter) as client:
            assert client.get("/v1/agents", headers=AUTH).status_code == 200
            assert client.get("/v1/agents", headers=AUTH).status_code == 429
            # The person is not charged for what the bare key spent.
            assert client.get("/v1/agents",
                              headers={**AUTH, USER_TOKEN_HEADER: token_for(ALICE)}).status_code == 200
