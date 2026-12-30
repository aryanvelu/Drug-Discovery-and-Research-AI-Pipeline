"""Inbound API-key auth: the only thing between the internet and an endpoint that spends money.

What these tests are actually about is failing closed, and telling a prober nothing:

* a configuration that cannot be trusted is **refused**, and the refusal never carries the secret;
* with no keys, nobody authenticates -- and in production mode the app will not even start;
* every auth failure comes back as the *identical* 401, asserted by comparing the responses to each
  other rather than by checking each is a 401, because "wrong key" and "no keys configured" being
  distinguishable is exactly what a prober wants to learn;
* the accepted twin throughout: a correct key on a well-formed header gets 200. A guard that refuses
  everything is not security, it is an outage (CLAUDE.md: every guard needs an accepted twin).

Nothing here calls a model, opens a socket or reads `.env`: the app is built with explicit settings,
an explicit key store and an explicit (empty) environment.
"""
from __future__ import annotations

import hashlib
from typing import Any

import pytest
from fastapi.testclient import TestClient

from bioagents.api import auth as auth_module
from bioagents.api.auth import (
    DEV_MODE,
    ENV_API_KEYS,
    ENV_API_MODE,
    MIN_KEY_CHARS,
    PRODUCTION_MODE,
    ApiKeyStore,
    AuthConfigError,
    api_mode,
    require_keys_or_fail,
)
from tests.api.helpers import (
    API_KEY,
    AUTH,
    CALLER,
    OTHER_AUTH,
    OTHER_CALLER,
    OTHER_KEY,
    RUN_AGENT,
    RUN_PATH,
    TWO_KEYS,
    WRONG_KEY,
    FakeRunner,
    build_app,
    payload_for,
)

# A secret that looks like a real one and is long enough to pass every length check, so a test can
# assert it never appears in an error message. Nothing in this file is a real key.
SECRET = "s3cr3t-" + "q" * 40
OTHER_SECRET = "n0t-th3-s4me-" + "w" * 40


# --------------------------------------------------------------------------------- ApiKeyStore.parse


def test_a_pair_per_key_is_parsed_and_only_the_names_are_readable() -> None:
    store = ApiKeyStore.parse(TWO_KEYS)
    assert len(store) == 2
    assert store.names == (CALLER, OTHER_CALLER)


def test_whitespace_around_names_keys_and_entries_is_ignored() -> None:
    store = ApiKeyStore.parse(f"  {CALLER} : {SECRET} ,\n {OTHER_CALLER}:{OTHER_SECRET}  ,  ")
    assert store.names == (CALLER, OTHER_CALLER)
    assert store.caller_for(SECRET) == CALLER
    assert store.caller_for(OTHER_SECRET) == OTHER_CALLER


def test_the_empty_string_gives_an_empty_store_rather_than_an_error() -> None:
    """An unconfigured deployment is a normal state to be in; it just authenticates nobody."""
    for raw in ("", "   ", ",", ",,  ,"):
        store = ApiKeyStore.parse(raw)
        assert len(store) == 0
        assert store.names == ()
        assert store.caller_for(SECRET) is None


def test_a_key_shorter_than_the_minimum_is_refused() -> None:
    short = "a" * (MIN_KEY_CHARS - 1)
    with pytest.raises(AuthConfigError) as raised:
        ApiKeyStore.parse(f"{CALLER}:{short}")
    assert str(MIN_KEY_CHARS) in str(raised.value)
    assert short not in str(raised.value)


def test_a_key_of_exactly_the_minimum_length_is_accepted() -> None:
    """The accepted twin for the length check: the boundary itself is allowed, not refused."""
    exact = "a" * MIN_KEY_CHARS
    store = ApiKeyStore.parse(f"{CALLER}:{exact}")
    assert store.caller_for(exact) == CALLER


def test_a_duplicate_name_is_refused_so_one_key_cannot_shadow_another() -> None:
    with pytest.raises(AuthConfigError) as raised:
        ApiKeyStore.parse(f"{CALLER}:{SECRET},{CALLER}:{OTHER_SECRET}")
    assert CALLER in str(raised.value)
    assert "twice" in str(raised.value)


def test_two_names_sharing_one_key_are_refused() -> None:
    """Two callers behind one secret would make the run log's caller name a guess."""
    with pytest.raises(AuthConfigError) as raised:
        ApiKeyStore.parse(f"{CALLER}:{SECRET},{OTHER_CALLER}:{SECRET}")
    message = str(raised.value)
    assert CALLER in message and OTHER_CALLER in message


def test_an_entry_with_no_separator_is_refused() -> None:
    with pytest.raises(AuthConfigError) as raised:
        ApiKeyStore.parse(f"{CALLER}:{SECRET},noseparatorhere")
    assert "name:key" in str(raised.value)


@pytest.mark.parametrize(
    "entry",
    [
        f":{SECRET}",                       # no name at all
        f"{CALLER}:",                       # a name with no key
        f"-leading-dash:{SECRET}",          # the pattern requires a letter or digit first
        f"has space:{SECRET}",
        f"has/slash:{SECRET}",
        f"{'n' * 65}:{SECRET}",             # 65 characters, one past the pattern's cap
        f"na\u00efve\u2014name:{SECRET}",   # non-ASCII
    ],
    ids=["no-name", "no-key", "leading-dash", "space", "slash", "too-long", "non-ascii"],
)
def test_a_name_that_is_not_a_plain_label_is_refused(entry: str) -> None:
    with pytest.raises(AuthConfigError):
        ApiKeyStore.parse(entry)


def test_a_name_of_every_allowed_shape_is_accepted() -> None:
    """The accepted twin for the name pattern: letters, digits, dot, underscore and dash all pass."""
    names = ("vercel-ui", "owner_cli", "ci.bot", "a", "9lives", "n" * 64)
    raw = ",".join(f"{name}:{'k' * 40}{index}" for index, name in enumerate(names))
    assert ApiKeyStore.parse(raw).names == names


def test_a_key_may_contain_a_colon() -> None:
    """Only the first colon separates: a secret with a colon in it is still its own key."""
    key = f"{SECRET}:with:colons"
    store = ApiKeyStore.parse(f"{CALLER}:{key}")
    assert store.caller_for(key) == CALLER
    assert store.caller_for(SECRET) is None


@pytest.mark.parametrize(
    "raw",
    [
        f"{CALLER}:{'a' * (MIN_KEY_CHARS - 1)}",        # too short
        f"{CALLER}:{SECRET},{CALLER}:{OTHER_SECRET}",   # duplicate name
        f"{CALLER}:{SECRET},{OTHER_CALLER}:{SECRET}",   # one key, two names
        f"has space:{SECRET}",                          # unusable name
        f":{SECRET}",                                   # no name
    ],
    ids=["short", "duplicate-name", "shared-key", "bad-name", "no-name"],
)
def test_no_configuration_error_ever_carries_the_key_itself(raw: str) -> None:
    """The name is a label and may be quoted; the secret may not be, in any message or in `repr`.

    An operator reads these on a terminal, pastes them into an issue and ships them to a log
    aggregator. The length, the name and the variable's name are enough to fix the configuration.
    """
    with pytest.raises(AuthConfigError) as raised:
        ApiKeyStore.parse(raw)
    for text in (str(raised.value), repr(raised.value)):
        assert SECRET not in text, text
        assert OTHER_SECRET not in text, text
        assert "a" * (MIN_KEY_CHARS - 1) not in text, text
        assert ENV_API_KEYS in text, "the message should name the variable to fix"


def test_a_bare_key_pasted_with_no_name_is_not_echoed_into_the_error() -> None:
    """Arrived as a strict xfail; the defect it described is fixed, so it now asserts the fix.

    `entry.partition(":")` returns the WHOLE entry as `name` when there is no separator, and the
    likeliest way to write a separator-less entry is to paste the secret on its own -- so quoting
    the name put the key into the error, the log, and whatever collects logs. The entry is now
    reported by position alone in that case. Keep this: the leak is silent and the wrong version
    looked perfectly reasonable.
    """
    with pytest.raises(AuthConfigError) as raised:
        ApiKeyStore.parse(f"{CALLER}:{OTHER_SECRET},{SECRET}")
    assert SECRET not in str(raised.value)


def test_from_env_reads_the_variable_and_an_absent_one_gives_an_empty_store() -> None:
    assert ApiKeyStore.from_env({ENV_API_KEYS: f"{CALLER}:{SECRET}"}).names == (CALLER,)
    assert len(ApiKeyStore.from_env({})) == 0


# ------------------------------------------------------------------------------------- caller_for


def test_the_right_key_returns_its_caller_name_and_a_wrong_one_returns_none() -> None:
    store = ApiKeyStore.parse(TWO_KEYS)
    assert store.caller_for(API_KEY) == CALLER
    assert store.caller_for(OTHER_KEY) == OTHER_CALLER
    assert store.caller_for(WRONG_KEY) is None
    assert store.caller_for("") is None
    assert store.caller_for(API_KEY + "x") is None
    assert store.caller_for(API_KEY[:-1]) is None
    assert store.caller_for(f" {API_KEY} ") is None, "the header value is not re-stripped here"


def test_a_very_long_presented_key_is_answered_with_none_not_an_error() -> None:
    """Whatever arrives in the header is hashed; a megabyte of it is still just a miss."""
    store = ApiKeyStore.parse(TWO_KEYS)
    assert store.caller_for("x" * 1_000_000) is None


def test_the_store_holds_only_digests_never_the_key() -> None:
    store = ApiKeyStore.parse(f"{CALLER}:{SECRET}")
    state: dict[str, Any] = dict(vars(store))
    assert list(state) == ["_digests"], "only the digest table should be held on the object"
    digests = state["_digests"]
    assert digests == {CALLER: hashlib.sha256(SECRET.encode("utf-8")).digest()}
    assert all(isinstance(value, bytes) and len(value) == 32 for value in digests.values())
    assert SECRET not in repr(state)
    assert SECRET.encode("utf-8") not in b"".join(digests.values())


def test_caller_for_compares_every_entry_even_when_the_first_one_matches(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """No early exit, pinned by counting comparisons -- a `break` would still return the right name.

    `caller_for` deliberately keeps comparing after a match so the loop does not finish sooner for a
    key that matches the first entry than for one that matches the last. That is invisible in the
    return value, so an "optimisation" adding a `break` can only be caught by a test that counts, or
    by someone timing the endpoint from outside.
    """
    keys = {f"caller-{index}": chr(ord("a") + index) * 40 for index in range(5)}
    store = ApiKeyStore.parse(",".join(f"{name}:{key}" for name, key in keys.items()))
    comparisons: list[tuple[bytes, bytes]] = []
    real = auth_module.hmac.compare_digest

    def counting(left: Any, right: Any) -> bool:
        comparisons.append((left, right))
        return real(left, right)

    monkeypatch.setattr(auth_module.hmac, "compare_digest", counting)

    for position, (name, key) in enumerate(keys.items()):
        comparisons.clear()
        assert store.caller_for(key) == name, f"entry {position} must still match"
        assert len(comparisons) == len(keys), (
            f"a key matching entry {position} was compared against {len(comparisons)} of "
            f"{len(keys)} entries: the loop must not exit early"
        )

    comparisons.clear()
    assert store.caller_for(WRONG_KEY) is None
    assert len(comparisons) == len(keys)


# ------------------------------------------------------------------------------------ fail closed


def test_with_no_keys_configured_nobody_authenticates() -> None:
    empty = ApiKeyStore.parse("")
    for presented in ("", API_KEY, SECRET, "admin", "null"):
        assert empty.caller_for(presented) is None


def test_production_mode_refuses_to_start_with_an_empty_key_list() -> None:
    with pytest.raises(AuthConfigError) as raised:
        require_keys_or_fail(ApiKeyStore.parse(""), PRODUCTION_MODE)
    assert ENV_API_KEYS in str(raised.value)
    assert PRODUCTION_MODE in str(raised.value)


def test_dev_mode_starts_without_keys_but_says_so_out_loud(
    caplog: pytest.LogCaptureFixture,
) -> None:
    with caplog.at_level("WARNING", logger="bioagents.api.auth"):
        require_keys_or_fail(ApiKeyStore.parse(""), DEV_MODE)
    assert ENV_API_KEYS in caplog.text
    assert "401" in caplog.text


def test_keys_configured_passes_both_modes_without_complaint() -> None:
    """The accepted twin: a configured deployment starts in either mode and logs no warning."""
    store = ApiKeyStore.parse(TWO_KEYS)
    assert require_keys_or_fail(store, PRODUCTION_MODE) is None
    assert require_keys_or_fail(store, DEV_MODE) is None


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("production", PRODUCTION_MODE),
        ("PRODUCTION", PRODUCTION_MODE),
        ("  Production  ", PRODUCTION_MODE),
        ("dev", DEV_MODE),
        ("prod", DEV_MODE),
        ("", DEV_MODE),
        ("staging", DEV_MODE),
    ],
)
def test_api_mode_treats_anything_but_production_as_dev(value: str, expected: str) -> None:
    assert api_mode({ENV_API_MODE: value}) == expected


def test_api_mode_defaults_to_dev_when_the_variable_is_absent() -> None:
    assert api_mode({}) == DEV_MODE


def test_the_app_refuses_to_start_in_production_mode_with_no_keys() -> None:
    """Fail closed at the other level: not a 401 per request, but no process at all."""
    with pytest.raises(AuthConfigError):
        build_app(api_keys="", environ={ENV_API_MODE: PRODUCTION_MODE})


def test_the_app_starts_in_dev_mode_with_no_keys_and_authenticates_nobody() -> None:
    runner = FakeRunner()
    with TestClient(build_app(api_keys="", runner=runner)) as client:
        assert client.get("/health").status_code == 200, "liveness must not need a key"
        assert client.get("/v1/agents", headers=AUTH).status_code == 401
        assert client.post(RUN_PATH, headers=AUTH, json=payload_for()).status_code == 401
    assert runner.calls == [], "nothing may reach the runner without a key"


# -------------------------------------------------------------- one 401 for every auth failure


def _every_refusal() -> dict[str, Any]:
    """One response per way of failing auth, all against the same endpoint."""
    configured = build_app()
    unconfigured = build_app(api_keys="")       # dev mode: starts, authenticates nobody
    misassembled = build_app()
    misassembled.state.api_keys = None          # a misassembled app must refuse, not wave callers through
    with TestClient(configured) as ok, TestClient(unconfigured) as none, TestClient(misassembled) as broken:
        return {
            "no header": ok.get("/v1/agents"),
            "empty header": ok.get("/v1/agents", headers={"Authorization": ""}),
            "wrong scheme": ok.get("/v1/agents", headers={"Authorization": f"Basic {API_KEY}"}),
            "bearer with no key": ok.get("/v1/agents", headers={"Authorization": "Bearer "}),
            "wrong key": ok.get("/v1/agents", headers={"Authorization": f"Bearer {WRONG_KEY}"}),
            "key of another deployment": ok.get("/v1/agents",
                                                headers={"Authorization": f"Bearer {SECRET}"}),
            "no keys configured": none.get("/v1/agents", headers=AUTH),
            "no key store at all": broken.get("/v1/agents", headers=AUTH),
        }


def test_every_auth_failure_returns_the_identical_401_body_and_header() -> None:
    """Asserted as equality between the responses, not as "each one is a 401".

    If "wrong key" and "no keys configured" differed by a word, a prober could tell a deployment
    that has keys from one that does not, and a brute-forcer could tell a live key name from a dead
    one. So the bodies and the `WWW-Authenticate` header are compared to each other.
    """
    responses = _every_refusal()
    reference = responses["no header"]
    assert reference.status_code == 401
    assert reference.headers["WWW-Authenticate"] == 'Bearer realm="bioagents"'
    for label, response in responses.items():
        assert response.status_code == 401, label
        assert response.json() == reference.json(), label
        assert response.headers["WWW-Authenticate"] == reference.headers["WWW-Authenticate"], label


def test_no_401_echoes_the_presented_key_or_names_a_configured_caller() -> None:
    for label, response in _every_refusal().items():
        body = response.text
        for secret in (API_KEY, WRONG_KEY, SECRET, OTHER_KEY):
            assert secret not in body, f"{label} echoed a presented key"
        for name in (CALLER, OTHER_CALLER):
            assert name not in body, f"{label} named a configured caller"


def test_the_401_says_how_to_authenticate_without_saying_what_went_wrong() -> None:
    body = _every_refusal()["wrong key"].json()
    assert body["status"] == 401
    assert body["type"] == "unauthenticated"
    assert "Bearer" in body["detail"]


def test_a_correct_key_on_a_correctly_formed_header_gets_200() -> None:
    """The accepted twin for the whole auth layer: a legitimate caller is served, not refused."""
    runner = FakeRunner()
    with TestClient(build_app(runner=runner)) as client:
        listing = client.get("/v1/agents", headers=AUTH)
        assert listing.status_code == 200, listing.text
        run = client.post(RUN_PATH, headers=AUTH, json=payload_for())
        assert run.status_code == 200, run.text
    assert runner.calls == [(RUN_AGENT, CALLER)], "the run must be attributed to the key's name"


def test_each_configured_key_authenticates_as_its_own_caller() -> None:
    """Both entries of the store work, and each run is attributed to the key that asked for it."""
    runner = FakeRunner()
    with TestClient(build_app(runner=runner)) as client:
        assert client.post(RUN_PATH, headers=AUTH, json=payload_for()).status_code == 200
        assert client.post(RUN_PATH, headers=OTHER_AUTH, json=payload_for()).status_code == 200
    assert [caller for _, caller in runner.calls] == [CALLER, OTHER_CALLER]


def test_the_scheme_is_matched_case_insensitively() -> None:
    """`bearer` is as valid as `Bearer` (RFC 7235 schemes are case-insensitive): an accepted twin."""
    with TestClient(build_app()) as client:
        response = client.get("/v1/agents", headers={"Authorization": f"bearer {API_KEY}"})
    assert response.status_code == 200, response.text
