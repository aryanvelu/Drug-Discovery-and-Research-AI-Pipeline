"""Inbound API-key authentication: who is allowed to spend this deployment's model budget.

Everything auth-shaped in this repo until now pointed outwards -- our key for Anthropic, our contact
address for NCBI. This is the first inbound check, and it is the only thing between the open internet and
an endpoint that costs real money per call, so it fails closed everywhere:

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
from typing import Annotated, Final

from bioagents.steplog.redact import redact_default

from fastapi import Depends, HTTPException, Request, Security, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

_log = logging.getLogger(__name__)

ENV_API_KEYS: Final = "BIOAGENTS_API_KEYS"
ENV_API_MODE: Final = "BIOAGENTS_API_ENV"       # "dev" (default) or "production"
PRODUCTION_MODE: Final = "production"
DEV_MODE: Final = "dev"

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


def require_api_key(
    request: Request,
    credentials: Annotated[HTTPAuthorizationCredentials | None, Security(_bearer)] = None,
) -> str:
    """FastAPI dependency: check `Authorization: Bearer <key>` and return the caller's name.

    The name goes into the rate limiter's bucket key, the step log and the run row, so one caller cannot
    spend another's allowance and a run can be traced back to the key that asked for it. The key itself
    stops here.
    """
    store: ApiKeyStore | None = getattr(request.app.state, "api_keys", None)
    if store is None:  # a misassembled app must refuse, not wave callers through
        raise _unauthenticated("the app has no key store")
    if credentials is None or credentials.scheme.lower() != "bearer" or not credentials.credentials:
        raise _unauthenticated("no bearer credentials on the request")
    caller = store.caller_for(credentials.credentials)
    if caller is None:
        raise _unauthenticated("the presented key matches no configured key")
    _log.info("authenticated caller %s for %s %s", caller, request.method, request.url.path)
    return caller


# What an endpoint writes to receive the caller's name: `caller: CallerName`.
CallerName = Annotated[str, Depends(require_api_key)]

__all__ = [
    "ENV_API_KEYS",
    "ENV_API_MODE",
    "MIN_KEY_CHARS",
    "ApiKeyStore",
    "AuthConfigError",
    "CallerName",
    "DEV_MODE",
    "PRODUCTION_MODE",
    "api_mode",
    "require_api_key",
    "require_keys_or_fail",
]
