"""The caller name a run row records must be the name `/v1/runs/{id}` matches on (ticket T19).

Scoping is an equality between two values written by different code paths:

* `runner._create_run_row` stores `{"entry": "api", "api_caller": caller}` through `steplog.create_run`,
  which puts the whole config through `redact_default` before the INSERT;
* `app._RUN_BY_KEY_SQL` matches `config->>'api_caller' = %s` against the name straight from
  `ApiKeyStore`, for a machine caller with nobody signed in.

If redaction rewrites that value the two are no longer the same string, and the owner of a run cannot
read its own run -- a silent outage no test of an ordinary caller name would see. This file needs no
database: it compares what gets stored with what gets matched, for every shape of name the key store
accepts. One of those shapes is broken today; see the xfail below.
"""
from __future__ import annotations

import pytest

from bioagents.api.auth import ApiKeyStore, AuthConfigError
from bioagents.steplog import redact_default

#: A caller name that `ApiKeyStore.parse` accepts and `redact.REDACTED`-masks: it matches
#: `_SECRET_VALUE`'s generic `sk-` rule (an `sk-` not preceded by a letter or digit, followed by 20 or
#: more key characters), which exists to catch an API key pasted into a prompt or a URL.
KEY_SHAPED_NAME = "sk-" + "a" * 20

#: Names `ApiKeyStore.parse` accepts (letters, digits, dot, underscore, dash; 1-64 characters), chosen to
#: poke at the redactor: several resemble a *secret key name* (the redactor's key rule, which does not
#: apply here because the key is `api_caller`), and the last resembles a *secret value*.
CALLER_NAMES = [
    "vercel-ui",
    "owner-cli",
    "owner_cli",
    "ci.bot",
    "a",
    "9lives",
    "n" * 64,
    "sk-team",          # shares the refused prefix, must still work
    "token-bot",
    "secret-service",
    "api_key-rotator",
    "authorization-ui",
    "password-reset-ui",
]


@pytest.mark.parametrize("name", CALLER_NAMES)
def test_every_name_the_key_store_accepts_is_a_name_a_run_row_can_record(name: str) -> None:
    """The key store and the run row must agree on the string, or the run's owner cannot read it.

    The accepted-twin direction is the whole point: these are all legitimate caller names, each asserted
    to survive the trip into `runs.config` unchanged, rather than a list of things that get masked.
    """
    store = ApiKeyStore.parse(f"{name}:{'k' * 40}")
    assert store.names == (name,), "this name is not one the key store accepts; fix the fixture"

    stored = redact_default({"entry": "api", "api_caller": name})
    assert stored["api_caller"] == name, (
        f"caller {name!r} is stored as {stored['api_caller']!r}: the run row and the WHERE clause would "
        f"no longer hold the same string, so this caller could not read its own run"
    )
    assert stored["entry"] == "api"


def test_the_masked_name_can_never_match_a_configured_caller() -> None:
    """Why the defect above is an outage and not a privilege escalation.

    A run whose `api_caller` was masked holds the literal `[REDACTED]`. `ApiKeyStore.parse` refuses a
    name containing `[`, so no key can ever present that string as its caller name and pick the run up.
    Pinned because the fix for the defect must not change this: if `REDACTED` ever became a name-shaped
    word, every masked run would become readable by a caller of that name.
    """
    from bioagents.steplog.redact import REDACTED

    assert "[" in REDACTED, "the mask no longer contains a character the name pattern forbids"
    with pytest.raises(Exception):  # noqa: B017 - AuthConfigError; the point is that it is refused
        ApiKeyStore.parse(f"{REDACTED}:{'k' * 40}")


def test_the_caller_name_is_recorded_under_the_key_the_endpoint_reads() -> None:
    """The two sides name the same JSON field: `api_caller`, at the top level of `config`.

    A rename on one side alone would make every run unreadable, and both sides would still look right in
    isolation. This reads the production SQL rather than restating the string.
    """
    from bioagents.api.app import _RUN_BY_KEY_SQL

    assert "config->>'api_caller'" in _RUN_BY_KEY_SQL
    stored = redact_default({"entry": "api", "api_caller": "vercel-ui"})
    assert "api_caller" in stored, "the field the WHERE clause reads is not the field that is written"


def test_a_name_shaped_like_a_secret_is_refused_when_the_keys_are_parsed() -> None:
    """The defect this file found, fixed at the point an operator can see it.

    A caller name of the shape `sk-` + twenty-odd key characters was accepted by `ApiKeyStore.parse`
    and then written into `runs.config` through `steplog.redact_default`, which masks anything
    key-shaped. The stored name became `[REDACTED]`, the WHERE clause matched the real name against
    it, and that caller could never read any of its own runs -- every `GET /v1/runs/{id}` a 404.

    It failed closed (`[REDACTED]` contains `[`, which the name pattern forbids, so no configured
    caller could ever be matched by a masked row), so this was availability, not a security hole.

    The fix asks the redactor itself -- `redact_default(name) != name` -- rather than re-describing
    its rules, so it cannot drift if those rules change. `redact._SECRET_VALUE` was deliberately NOT
    weakened: the redactor is right, the name was wrong.
    """
    with pytest.raises(AuthConfigError) as caught:
        ApiKeyStore.parse(f"{KEY_SHAPED_NAME}:{'k' * 40}")
    message = str(caught.value)
    assert "shaped like a secret" in message
    assert "k" * 40 not in message, "the key must never be echoed, even when the name is the problem"


@pytest.mark.parametrize("name", CALLER_NAMES)
def test_a_legitimate_name_is_not_caught_by_the_secret_shaped_guard(name: str) -> None:
    """The accepted twin for the guard above, over every name in CALLER_NAMES.

    The list deliberately includes `token-bot`, `secret-service`, `api_key-rotator`,
    `authorization-ui` and `password-reset-ui` -- names that read as secret-ish without being
    key-shaped -- plus `sk-team`, which shares the refused name's prefix and must still work. An
    over-wide guard here would lock a legitimate deployment out of its own runs, which is the same
    failure the project has recorded twelve times in its wording guards.
    """
    store = ApiKeyStore.parse(f"{name}:{'k' * 40}")
    assert store.caller_for("k" * 40) == name
