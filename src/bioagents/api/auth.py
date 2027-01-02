"""Inbound authentication: who is allowed to spend this deployment's model budget, and who they are.

Two questions, two answers, one dependency. **Authorisation** comes from a machine API key, exactly as it
always has. **Identity** comes from a Clerk session token (`clerk.py`), and is what lets a run belong to a
researcher rather than to a deployment. `require_principal` returns both as a `Principal`.

Three shapes of caller reach this module:

* **A machine key alone** -- the CLI, `curl`, a cron job. `Authorization: Bearer <key>` matching an entry
  of `BIOAGENTS_API_KEYS`. Unchanged in every respect: same header, same keys, same 401, no user.
* **A machine key plus a person** -- the Next.js UI, which is a confidential server-side proxy: it sends
  its own key *and* forwards the signed-in person's Clerk token in `X-Bioagents-User-Token`. The key says
  the request came from the UI; the token says which researcher is behind it. A token that is present but
  does not verify is a 401, not an anonymous run -- a UI bug must not quietly bill its runs to nobody.
* **A person alone** -- `Authorization: Bearer <session token>` from a client Clerk has signed in, with no
  machine key. Accepted only when this deployment has a Clerk instance configured (`CLERK_ISSUER`).

The key path is the only thing between the open internet and an endpoint that costs real money per call,
so it fails closed everywhere:

* Keys live in the environment, never in code (project rule 8). `BIOAGENTS_API_KEYS` holds a
  comma-separated list of `name:key` pairs, for example
  `BIOAGENTS_API_KEYS=vercel-ui:9f3c...,owner-cli:7d12...`. The name is a label for logs and for the
  rate limiter; the key is the secret.
* No keys configured means **no caller is authenticated**, never "anyone may call". In production mode
  (`BIOAGENTS_API_ENV=production`) the app refuses to start at all; in the default `dev` mode it starts
  so `/health` works, and every authenticated endpoint answers 401.
* Only SHA-256 digests of the keys are kept in memory, and the comparison runs through
  `hmac.compare_digest`, so neither a memory dump nor a timing measurement hands over a key.
* A key is never logged, never echoed in an error and never put in the step log. An invalid key gets the
  same answer as a missing one, so probing cannot tell "wrong key" from "no keys configured".
"""
from __future__ import annotations

import hashlib
import hmac
import logging
import os
import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Annotated, Final

from bioagents.api.clerk import ClerkUser, ClerkVerificationError, ClerkVerifier
from bioagents.api.ratelimit import bucket_key, user_label
from bioagents.steplog.redact import redact_default

from fastapi import Depends, HTTPException, Request, Security, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

_log = logging.getLogger(__name__)

ENV_API_KEYS: Final = "BIOAGENTS_API_KEYS"
ENV_API_MODE: Final = "BIOAGENTS_API_ENV"       # "dev" (default) or "production"
PRODUCTION_MODE: Final = "production"
DEV_MODE: Final = "dev"

# Where a server-side proxy puts the session token of the person it is acting for, next to its own key in
# `Authorization`. A separate header because the two credentials answer separate questions and one header
# cannot hold both.
USER_TOKEN_HEADER: Final = "X-Bioagents-User-Token"

# A key reachable from the internet is brute-forcible, so a short one is refused rather than warned about.
# 32 characters is roughly 160 bits for a random base32/hex secret; generate with `secrets.token_urlsafe(32)`.
MIN_KEY_CHARS: Final = 32
_NAME_PATTERN: Final = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")

# `auto_error=False`: a missing header must come back as this module's own ProblemDetail, not FastAPI's
# default `{"detail": ...}` body, so every error on this API has one shape.
_bearer = HTTPBearer(bearerFormat="opaque", auto_error=False, description="Authorization: Bearer <api key>")


class AuthConfigError(RuntimeError):
    """The configured keys cannot be used (missing, malformed, too short, or duplicated)."""


def _digest(key: str) -> bytes:
    return hashlib.sha256(key.encode("utf-8")).digest()


class ApiKeyStore:
    """The accepted API keys, held as SHA-256 digests and compared in constant time."""

    def __init__(self, digests: Mapping[str, bytes]) -> None:
        self._digests: dict[str, bytes] = dict(digests)

    @classmethod
    def from_env(cls, environ: Mapping[str, str] | None = None) -> ApiKeyStore:
        """Build the store from `BIOAGENTS_API_KEYS` (`name:key,name:key`); an empty variable gives an empty store."""
        raw = (environ if environ is not None else os.environ).get(ENV_API_KEYS, "")
        return cls.parse(raw)

    @classmethod
    def parse(cls, raw: str) -> ApiKeyStore:
        """Parse `name:key,name:key` into a store. Raises AuthConfigError, naming the entry but never its key."""
        digests: dict[str, bytes] = {}
        seen: dict[bytes, str] = {}
        for position, entry in enumerate((raw or "").split(","), start=1):
            entry = entry.strip()
            if not entry:
                continue
            name, separator, key = entry.partition(":")
            name, key = name.strip(), key.strip()
            # Only name the entry when a separator actually split it. Without one, `partition`
            # returns the WHOLE entry as `name` -- and the likeliest way to write a separator-less
            # entry is pasting the secret on its own, so quoting `name` here would print the key
            # into the error, the log and whatever collects it. The position is enough to find it.
            where = f"entry {position} ({name!r})" if separator and name else f"entry {position}"
            if not separator or not name or not key:
                raise AuthConfigError(f"{ENV_API_KEYS} {where} is not in the form name:key")
            if not _NAME_PATTERN.match(name):
                raise AuthConfigError(
                    f"{ENV_API_KEYS} {where} has an unusable name: use letters, digits, '.', '_' or '-'"
                )
            if redact_default(name) != name:
                # A name the step-log redactor would mask cannot be used, because the caller is
                # written into `runs.config` through that redactor and read back by matching the
                # real name against the stored one: a masked row would never match, so the caller
                # could never read its own runs. We ask the redactor rather than re-describing it,
                # so this cannot drift if its rules change. It refuses a name shaped like a key
                # (`sk-` plus twenty-odd key characters) and nothing else -- `sk-team` is fine.
                raise AuthConfigError(
                    f"{ENV_API_KEYS} {where} has a name shaped like a secret, which the step log "
                    "would mask; name the caller after who it is, not after its key"
                )
            if len(key) < MIN_KEY_CHARS:
                # The length is the complaint; the key itself is not in the message.
                raise AuthConfigError(f"{ENV_API_KEYS} {where} has a key shorter than {MIN_KEY_CHARS} characters")
            if name in digests:
                raise AuthConfigError(f"{ENV_API_KEYS} names {name!r} twice")
            digest = _digest(key)
            if digest in seen:
                raise AuthConfigError(f"{ENV_API_KEYS} gives {name!r} and {seen[digest]!r} the same key")
            seen[digest] = name
            digests[name] = digest
        return cls(digests)

    def __len__(self) -> int:
        return len(self._digests)

    @property
    def names(self) -> tuple[str, ...]:
        """The caller names this deployment accepts (labels only, never keys)."""
        return tuple(self._digests)

    def caller_for(self, presented: str) -> str | None:
        """The caller name whose key this is, or None. Constant-time, and every entry is always compared."""
        candidate = _digest(presented)
        match: str | None = None
        for name, digest in self._digests.items():
            # No early exit: the loop must not finish sooner for a key that matches the first entry.
            if hmac.compare_digest(candidate, digest):
                match = name
        return match


def require_keys_or_fail(store: ApiKeyStore, mode: str) -> None:
    """In production mode, refuse to start without keys. In dev mode, start but warn that nothing is authorised.

    Fail closed either way: with no keys, no request is ever authenticated. The difference is only whether
    the operator finds out at boot (production) or on the first 401 (dev).
    """
    if len(store) > 0:
        return
    if mode == PRODUCTION_MODE:
        raise AuthConfigError(
            f"{ENV_API_KEYS} is empty: set it to 'name:key' pairs before starting in {PRODUCTION_MODE} mode"
        )
    _log.warning(
        "%s is empty, so no caller can be authenticated: /health answers, every /v1 endpoint returns 401. "
        "Set %s=name:key[,name:key] (and %s=%s when deploying).",
        ENV_API_KEYS, ENV_API_KEYS, ENV_API_MODE, PRODUCTION_MODE,
    )


def api_mode(environ: Mapping[str, str] | None = None) -> str:
    """`BIOAGENTS_API_ENV`, defaulting to dev. Any value other than 'production' is treated as dev."""
    value = (environ if environ is not None else os.environ).get(ENV_API_MODE, DEV_MODE).strip().lower()
    return PRODUCTION_MODE if value == PRODUCTION_MODE else DEV_MODE


def _unauthenticated(reason: str) -> HTTPException:
    """The one 401 every auth failure returns: the same body and the same headers, whatever went wrong.

    `reason` is for the server log only. The client is told nothing that distinguishes a wrong key from an
    unconfigured deployment, because that difference is exactly what a prober wants to learn.
    """
    _log.warning("refused an unauthenticated request: %s", reason)
    return HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="a valid API key is required: send 'Authorization: Bearer <key>'",
        headers={"WWW-Authenticate": 'Bearer realm="bioagents"'},
    )


# ------------------------------------------------------------------------------- who is calling


@dataclass(frozen=True)
class Principal:
    """One authenticated caller: the machine key it presented, the person behind it, or both.

    At least one of the two is always set -- a `Principal` with neither cannot be built by
    `require_principal`, which raises a 401 instead.
    """

    api_key_name: str | None = None
    user: ClerkUser | None = None

    def __post_init__(self) -> None:
        if self.api_key_name is None and self.user is None:
            raise ValueError("a principal is either an API key, a user, or both")

    @property
    def user_id(self) -> str | None:
        """The Clerk user id of the person making this request, or None for a machine caller."""
        return None if self.user is None else self.user.user_id

    @property
    def name(self) -> str:
        """The label written to logs and to `runs.config.api_caller`: the key's name, or the user's id.

        Never a secret either way: an API key's name is the label left of the colon in
        `BIOAGENTS_API_KEYS`, and a Clerk user id is an opaque identifier Clerk hands to the browser.
        """
        if self.api_key_name is not None:
            return self.api_key_name
        return user_label(self.user_id)

    @property
    def rate_limit_key(self) -> str:
        """The bucket this caller spends from: the person when there is one, else the machine key."""
        return bucket_key(api_key_name=self.api_key_name, user_id=self.user_id)

    def describe(self) -> str:
        """One short phrase for a log line, naming both halves when there are two."""
        if self.api_key_name is not None and self.user_id is not None:
            return f"{self.api_key_name} acting for {self.user_id}"
        return self.name


def _verified_user(request: Request, token: str, *, where: str) -> ClerkUser:
    """Verify a Clerk session token, or raise the one 401. `where` names the header, for the log only."""
    verifier: ClerkVerifier | None = getattr(request.app.state, "clerk", None)
    if verifier is None:
        raise _unauthenticated(f"a session token arrived in {where} but no Clerk instance is configured")
    try:
        return verifier.verify(token)
    except ClerkVerificationError as exc:
        # The reason reaches the server log; the caller gets the same sentence as a missing key.
        raise _unauthenticated(f"the session token in {where} did not verify: {exc}") from None


def require_principal(
    request: Request,
    credentials: Annotated[HTTPAuthorizationCredentials | None, Security(_bearer)] = None,
) -> Principal:
    """FastAPI dependency: authenticate the request and return who made it.

    The bearer credential is tried as a machine API key first, because that is the path every existing
    caller uses and matching it costs one constant-time comparison per configured key. Only a credential
    that matches no key is offered to Clerk, so a deployment with no Clerk instance behaves exactly as it
    did before this existed.
    """
    store: ApiKeyStore | None = getattr(request.app.state, "api_keys", None)
    if store is None:  # a misassembled app must refuse, not wave callers through
        raise _unauthenticated("the app has no key store")
    if credentials is None or credentials.scheme.lower() != "bearer" or not credentials.credentials:
        raise _unauthenticated("no bearer credentials on the request")

    key_name = store.caller_for(credentials.credentials)
    if key_name is None:
        # Not one of our keys. It may still be a session token a signed-in client sent directly.
        user = _verified_user(request, credentials.credentials, where="the Authorization header")
        _log.info("authenticated user %s for %s %s", user.user_id, request.method, request.url.path)
        return Principal(user=user)

    forwarded = request.headers.get(USER_TOKEN_HEADER)
    if forwarded is not None and forwarded.strip():
        user = _verified_user(request, forwarded.strip(), where=USER_TOKEN_HEADER)
        _log.info("authenticated caller %s acting for user %s for %s %s",
                  key_name, user.user_id, request.method, request.url.path)
        return Principal(api_key_name=key_name, user=user)

    _log.info("authenticated caller %s for %s %s", key_name, request.method, request.url.path)
    return Principal(api_key_name=key_name)


# What an endpoint writes to receive the caller: `caller: Caller`.
Caller = Annotated[Principal, Depends(require_principal)]

__all__ = [
    "ENV_API_KEYS",
    "ENV_API_MODE",
    "MIN_KEY_CHARS",
    "USER_TOKEN_HEADER",
    "ApiKeyStore",
    "AuthConfigError",
    "Caller",
    "DEV_MODE",
    "PRODUCTION_MODE",
    "Principal",
    "api_mode",
    "require_keys_or_fail",
    "require_principal",
]
