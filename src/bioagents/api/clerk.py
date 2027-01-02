"""Clerk session-token verification: which *person* is making this request.

`auth.py` answers "may this caller spend the budget" from a machine API key. This module answers a
different question -- "who is this" -- from a Clerk session token, so a run can belong to a researcher
rather than to a deployment.

A session token is a JWT that Clerk signs with an RSA key it holds. Verifying one needs no secret of
ours and no call to Clerk on the request path: the public half of the signing key is published at the
instance's JWKS endpoint, which is the Frontend API URL followed by `/.well-known/jwks.json`, and the
fetched keys are cached. `CLERK_SECRET_KEY` -- the key that can *act* as the Clerk application -- is
not used here and does not belong in this service at all.

Configuration, both read from the environment (project rule 8):

* `CLERK_ISSUER` -- the instance's Frontend API URL, e.g. `https://example.clerk.accounts.dev` in a
  development instance or `https://clerk.example.com` in a production one. It is the `iss` claim every
  token carries, and the JWKS URL is derived from it. **Unset means no user identity is accepted**:
  `from_env` returns None, the API keeps serving API-key callers and nothing else. Clerk's
  documentation does not describe deriving this host from the publishable key, so it is asked for
  rather than guessed.
* `CLERK_AUTHORIZED_PARTIES` -- comma-separated origins (e.g. `https://app.example.com`) that may mint
  tokens for this backend. Clerk's manual-verification documentation asks for this check against the
  token's `azp` claim; without it a token minted for a different site of the same Clerk instance is
  accepted here. Tokens with no `azp` are accepted, as that documentation specifies.

What a verified token yields is only an identifier: `sub` (the Clerk user id, e.g. `user_2abc...`) and
`sid` (the session id). No email, no name, nothing that needs handling as personal data. `sub` is
recorded -- it becomes `runs.user_id`, and on the token-only path the run's `api_caller` label -- which
is the attribution this module exists to provide. Nothing from the token reaches a *response body*: every
refusal here is the one fixed 401 sentence, and no message interpolates the token or any claim in it.
"""
from __future__ import annotations

import base64
import binascii
import hashlib
import hmac
import json
import logging
import os
import random
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Final
from urllib.parse import urlsplit

import httpx

from bioagents.llm.retry import RetryPolicy, compute_delay

_log = logging.getLogger(__name__)

ENV_CLERK_ISSUER: Final = "CLERK_ISSUER"
ENV_CLERK_AUTHORIZED_PARTIES: Final = "CLERK_AUTHORIZED_PARTIES"

JWKS_PATH: Final = "/.well-known/jwks.json"

# Clerk signs session tokens with RS256. Only that algorithm is accepted: taking the algorithm from the
# token's own header is the classic JWT forgery, since "none" and the HMAC families let the presenter
# choose a verification the public key makes trivial.
SIGNING_ALGORITHM: Final = "RS256"

# How long fetched keys are reused. Clerk rotates signing keys, and the JWKS endpoint always serves the
# instance's current set, so this only bounds how stale a cached set may be; a token whose `kid` is not
# in the cache triggers a refetch straight away, which is what makes a rotation land quickly.
DEFAULT_JWKS_TTL_S: Final = 600.0
# The shortest gap between two refetches prompted by an unknown `kid`, so a stream of tokens naming
# made-up key ids cannot turn into a stream of requests to Clerk.
DEFAULT_JWKS_MIN_REFETCH_S: Final = 30.0
DEFAULT_JWKS_TIMEOUT_S: Final = 5.0
# Clocks on two hosts disagree by a second or two; `exp` and `nbf` are allowed that much slack so a
# freshly minted token is not refused by arithmetic.
DEFAULT_LEEWAY_S: Final = 5.0

# A JWT this long is not one Clerk issued; parsing stops before the base64 decode.
MAX_TOKEN_CHARS: Final = 8_192

# RFC 8017's DigestInfo prefix for SHA-256, which an RSASSA-PKCS1-v1_5 signature covers along with the
# digest itself.
_SHA256_DIGEST_INFO: Final = bytes.fromhex("3031300d060960864801650304020105000420")


class ClerkConfigError(RuntimeError):
    """`CLERK_ISSUER` or `CLERK_AUTHORIZED_PARTIES` cannot be used as given."""


class ClerkVerificationError(Exception):
    """A presented token is not a valid session token of this Clerk instance.

    The message is for the server log. Callers of this module turn every instance of it into one
    indistinguishable 401, so a prober learns nothing from which check failed.
    """


@dataclass(frozen=True)
class ClerkUser:
    """Who a verified session token says is calling: the Clerk user id, and the session it came from."""

    user_id: str
    session_id: str | None = None


# --------------------------------------------------------------------------------- JWT decoding


#: `-` and `_` are base64url's substitutes for base64's `+` and `/`.
_URLSAFE_TO_STANDARD: Final = bytes.maketrans(b"-_", b"+/")


def _b64url_decode(segment: str) -> bytes:
    """Decode one base64url JWT segment, whose padding the encoding strips."""
    padded = segment + "=" * (-len(segment) % 4)
    try:
        # Translated and then decoded with validate=True, rather than `urlsafe_b64decode`, which has no
        # such parameter and silently drops any character outside the alphabet -- including the `+` and
        # `/` of standard base64. Not forgeable either way, since the signature covers the text as
        # presented, but it means one logical token has exactly one wire spelling.
        return base64.b64decode(padded.encode("ascii").translate(_URLSAFE_TO_STANDARD), validate=True)
    except (binascii.Error, UnicodeEncodeError, ValueError) as exc:
        raise ClerkVerificationError("a token segment is not base64url") from exc


def _b64url_int(value: str) -> int:
    """A JWK's big-endian base64url number (`n`, `e`) as an integer."""
    return int.from_bytes(_b64url_decode(value), "big")


def _json_object(raw: bytes, what: str) -> dict[str, Any]:
    """One JWT segment parsed as a JSON object."""
    try:
        parsed = json.loads(raw)
    except ValueError as exc:
        raise ClerkVerificationError(f"the token's {what} is not JSON") from exc
    if not isinstance(parsed, dict):
        raise ClerkVerificationError(f"the token's {what} is not a JSON object")
    return parsed


def split_token(token: str) -> tuple[dict[str, Any], dict[str, Any], bytes, bytes]:
    """Split `header.payload.signature` into the two decoded objects, the signed bytes and the signature.

    Nothing here is trusted yet: the header and payload are readable by anyone holding the token, and
    the only thing that makes them true is the signature check that follows.
    """
    if not isinstance(token, str) or not token.strip():
        raise ClerkVerificationError("no token was presented")
    if len(token) > MAX_TOKEN_CHARS:
        raise ClerkVerificationError("the presented token is longer than any Clerk session token")
    parts = token.split(".")
    if len(parts) != 3:
        raise ClerkVerificationError("the presented token is not a three-part JWT")
    header_b64, payload_b64, signature_b64 = parts
    header = _json_object(_b64url_decode(header_b64), "header")
    payload = _json_object(_b64url_decode(payload_b64), "payload")
    signed = f"{header_b64}.{payload_b64}".encode("ascii")
    return header, payload, signed, _b64url_decode(signature_b64)


# --------------------------------------------------------------------------------- RSA signatures


def rsa_pkcs1_sha256_verify(modulus: int, exponent: int, message: bytes, signature: bytes) -> bool:
    """Is `signature` a valid RSASSA-PKCS1-v1_5 SHA-256 signature of `message` under this RSA key?

    RFC 8017 section 8.2.2. The encoded message is rebuilt from the digest and compared to the one the
    signature decrypts to, rather than the decrypted block being parsed field by field: a parser that
    accepts trailing bytes after the digest is what lets a signature be forged without the private key
    (Bleichenbacher's attack), and a whole-block comparison has nothing to be lenient about.

    Returns False rather than raising for every malformed input, because "this is not a valid
    signature" is the one answer a verifier needs from any of them.
    """
    key_bytes = (modulus.bit_length() + 7) // 8
    if key_bytes < 1 or len(signature) != key_bytes:
        return False
    numeric = int.from_bytes(signature, "big")
    if numeric >= modulus:
        return False
    decrypted = pow(numeric, exponent, modulus).to_bytes(key_bytes, "big")

    digest_info = _SHA256_DIGEST_INFO + hashlib.sha256(message).digest()
    # Three bytes of structure (0x00 0x01 ... 0x00) plus at least eight bytes of padding: a key too
    # small to hold that cannot have signed anything.
    if key_bytes < len(digest_info) + 11:
        return False
    expected = b"\x00\x01" + b"\xff" * (key_bytes - len(digest_info) - 3) + b"\x00" + digest_info
    return hmac.compare_digest(decrypted, expected)


# --------------------------------------------------------------------------------- the verifier


def _normalised_issuer(raw: str) -> str:
    """`CLERK_ISSUER` as a bare `https://host` origin, which is what Clerk puts in the `iss` claim."""
    issuer = (raw or "").strip().rstrip("/")
    if not issuer:
        raise ClerkConfigError(f"{ENV_CLERK_ISSUER} is empty")
    parts = urlsplit(issuer)
    if parts.scheme != "https" or not parts.netloc:
        raise ClerkConfigError(
            f"{ENV_CLERK_ISSUER} must be the https Frontend API URL of the Clerk instance, "
            "for example https://your-app.clerk.accounts.dev"
        )
    if parts.path or parts.query or parts.fragment:
        raise ClerkConfigError(f"{ENV_CLERK_ISSUER} must be an origin with no path, query or fragment")
    return f"https://{parts.netloc}"


def _authorized_parties(raw: str) -> tuple[str, ...]:
    """`CLERK_AUTHORIZED_PARTIES` as a tuple of origins; an empty variable gives an empty tuple."""
    parties: list[str] = []
    for entry in (raw or "").split(","):
        origin = entry.strip().rstrip("/")
        if not origin:
            continue
        parts = urlsplit(origin)
        if parts.scheme not in ("http", "https") or not parts.netloc:
            raise ClerkConfigError(
                f"{ENV_CLERK_AUTHORIZED_PARTIES} entry {origin!r} is not an origin such as "
                "https://app.example.com"
            )
        parties.append(f"{parts.scheme}://{parts.netloc}")
    return tuple(parties)


class ClerkVerifier:
    """Verifies Clerk session tokens against the instance's published signing keys.

    Thread-safe: the key cache is guarded by a lock, and several request threads verifying at once
    share one fetch rather than each making their own.
    """

    def __init__(
        self,
        issuer: str,
        *,
        authorized_parties: Sequence[str] = (),
        http_client: httpx.Client | None = None,
        jwks_ttl_s: float = DEFAULT_JWKS_TTL_S,
        min_refetch_s: float = DEFAULT_JWKS_MIN_REFETCH_S,
        timeout_s: float = DEFAULT_JWKS_TIMEOUT_S,
        leeway_s: float = DEFAULT_LEEWAY_S,
        retry_policy: RetryPolicy | None = None,
        clock: Callable[[], float] = time.time,
        sleep: Callable[[float], None] = time.sleep,
        rng: Callable[[], float] = random.random,
    ) -> None:
        self._issuer = _normalised_issuer(issuer)
        self._authorized_parties = tuple(authorized_parties)
        self._client = http_client
        self._jwks_ttl_s = float(jwks_ttl_s)
        self._min_refetch_s = float(min_refetch_s)
        self._timeout_s = float(timeout_s)
        self._leeway_s = float(leeway_s)
        self._retry = retry_policy if retry_policy is not None else RetryPolicy(max_attempts=3)
        self._clock = clock
        self._sleep = sleep
        self._rng = rng
        self._lock = threading.Lock()
        self._keys: dict[str, tuple[int, int]] = {}
        self._fetched_at: float | None = None
        # When an unknown `kid` last prompted a refetch, which is what `min_refetch_s` throttles.
        self._probed_at: float | None = None
        # When a fetch last failed. Throttled by the same window, because a fetch that never succeeds
        # leaves `_fetched_at` None, and every throttle measured from it would stay open forever.
        self._failed_at: float | None = None

    @classmethod
    def from_env(cls, environ: Mapping[str, str] | None = None, **kwargs: Any) -> ClerkVerifier | None:
        """Build a verifier from `CLERK_ISSUER`, or None when that variable is unset.

        None is the configured state of a deployment that has no Clerk instance: API-key callers are
        served exactly as before and no request can name a user.
        """
        source = environ if environ is not None else os.environ
        issuer = (source.get(ENV_CLERK_ISSUER) or "").strip()
        if not issuer:
            return None
        return cls(
            issuer,
            authorized_parties=_authorized_parties(source.get(ENV_CLERK_AUTHORIZED_PARTIES, "")),
            **kwargs,
        )

    @property
    def issuer(self) -> str:
        """The Clerk Frontend API URL this verifier accepts tokens from."""
        return self._issuer

    @property
    def jwks_url(self) -> str:
        """Where the instance publishes the public half of its signing keys."""
        return f"{self._issuer}{JWKS_PATH}"

    @property
    def authorized_parties(self) -> tuple[str, ...]:
        """The origins allowed in a token's `azp` claim; empty means the claim is not checked."""
        return self._authorized_parties

    # ------------------------------------------------------------------ keys

    def _parse_jwks(self, document: Any) -> dict[str, tuple[int, int]]:
        """The RS256 signing keys of a JWKS document, as `kid -> (modulus, exponent)`."""
        if not isinstance(document, dict):
            raise ClerkVerificationError("the JWKS document is not a JSON object")
        keys = document.get("keys")
        if not isinstance(keys, list):
            raise ClerkVerificationError("the JWKS document has no key list")
        parsed: dict[str, tuple[int, int]] = {}
        for entry in keys:
            if not isinstance(entry, dict):
                continue
            if entry.get("kty") != "RSA":
                continue
            if entry.get("alg") not in (None, SIGNING_ALGORITHM):
                continue
            kid, modulus, exponent = entry.get("kid"), entry.get("n"), entry.get("e")
            if not isinstance(kid, str) or not isinstance(modulus, str) or not isinstance(exponent, str):
                continue
            n, e = _b64url_int(modulus), _b64url_int(exponent)
            # A public exponent must be odd and at least 3 for the key to be an RSA key at all. The
            # case that matters is `e == 1`: there, `pow(s, 1, n) == s`, so anyone could forge a
            # signature by sending the expected block verbatim. Only reachable if Clerk's JWKS were
            # swapped out, but the condition is arithmetic rather than a judgement about key strength,
            # so it cannot refuse a key Clerk would really publish.
            if e < 3 or e % 2 == 0 or n <= e:
                continue
            parsed[kid] = (n, e)
        if not parsed:
            raise ClerkVerificationError("the JWKS document holds no usable RSA signing key")
        return parsed

    def _fetch_jwks(self) -> dict[str, tuple[int, int]]:
        """Read the instance's JWKS, retrying transport failures with exponential backoff (rule 3)."""
        client = self._client
        attempt = 1
        while True:
            try:
                if client is None:
                    with httpx.Client(timeout=self._timeout_s) as owned:
                        response = owned.get(self.jwks_url)
                else:
                    response = client.get(self.jwks_url, timeout=self._timeout_s)
                response.raise_for_status()
                return self._parse_jwks(response.json())
            except (httpx.HTTPError, ValueError) as exc:
                if attempt >= self._retry.max_attempts:
                    # The type only: an httpx error carries the URL it called, and a future
                    # configuration could put a token in that URL's query string.
                    raise ClerkVerificationError(
                        f"the Clerk signing keys could not be read ({type(exc).__name__})"
                    ) from None
                delay = compute_delay(self._retry, attempt, self._rng())
                _log.warning("reading the Clerk signing keys failed (%s); retry %d/%d in %.2fs",
                             type(exc).__name__, attempt, self._retry.max_attempts - 1, delay)
                self._sleep(delay)
                attempt += 1

    def _key_for(self, kid: str) -> tuple[int, int]:
        """The cached signing key with this id, fetching or refetching the JWKS when it is not held.

        The fetch happens *outside* the lock. `_fetch_jwks` can spend three timeouts and two backoff
        sleeps -- around eighteen seconds -- before it gives up, and `require_principal` is a sync
        dependency, so holding the lock across that would queue every token-bearing request behind one
        unreachable JWKS endpoint, each waiter occupying a threadpool worker shared with the rest of
        the API. Two requests racing the same cold cache may both fetch; that costs one extra request
        to Clerk and is the cheaper mistake.
        """
        with self._lock:
            decision = self._cached(kid)
            if isinstance(decision, tuple):
                return decision
            was_fresh = decision

        try:
            keys = self._fetch_jwks()
        except ClerkVerificationError:
            with self._lock:
                self._failed_at = self._clock()
            raise

        with self._lock:
            # Another thread may have refreshed while this one was waiting on the network; prefer
            # whichever document actually holds the key being asked for.
            if kid not in keys and kid in self._keys:
                return self._keys[kid]
            self._keys = keys
            self._fetched_at = self._clock()
            self._failed_at = None
            if was_fresh:
                self._probed_at = self._fetched_at
            key = keys.get(kid)
            if key is None:
                raise ClerkVerificationError("the token names a signing key this instance does not publish")
            return key

    def _cached(self, kid: str) -> tuple[int, int] | bool:
        """The cached key, or whether the cache was fresh when it could not answer. Call under the lock.

        Returns the `(modulus, exponent)` pair when the cache can serve `kid`. Otherwise returns True
        if the cache was fresh (so the coming fetch is a rotation probe and sets `_probed_at`) or
        False if it had expired (an ordinary refresh). Raises when a probe is throttled, and when a
        recent fetch failed and the window it is throttled for has not passed.
        """
        now = self._clock()
        fresh = self._fetched_at is not None and now - self._fetched_at < self._jwks_ttl_s
        if fresh and kid in self._keys:
            return self._keys[kid]
        # A fetch that fails costs three timeouts and two backoff sleeps, around eighteen seconds in a
        # threadpool worker shared with the rest of the API. While the endpoint is unreachable that
        # would be the cost of *every* token-bearing request, so one attempt per window is allowed and
        # the rest are refused at once. A cache still inside its TTL is served above either way.
        if self._failed_at is not None and now - self._failed_at < self._min_refetch_s:
            raise ClerkVerificationError("the Clerk signing keys could not be read")
        # An unknown id is what a rotation looks like, so it prompts a refetch even while the cache
        # is fresh. The throttle is measured from the last refetch an unknown id *prompted*, not
        # from the last fetch of any kind: measured from the latter, the first token to arrive
        # after a rotation would be refused for the whole window, which is the case this refetch
        # exists to handle. So the first unknown id always costs one request, and the ones behind
        # it within `min_refetch_s` cost none -- a stream of made-up key ids cannot become a
        # stream of requests to Clerk.
        if fresh and self._probed_at is not None and now - self._probed_at < self._min_refetch_s:
            raise ClerkVerificationError("the token names a signing key this instance does not publish")
        return fresh

    # ------------------------------------------------------------------ claims

    def _check_claims(self, payload: Mapping[str, Any]) -> ClerkUser:
        """The claims a verified Clerk session token must satisfy, and the identity it then carries.

        Clerk's manual-verification documentation names the checks: the expiry and not-before times,
        the signature (done by the caller), and the authorized party. `iss` is checked as well, so a
        token signed by a *different* Clerk instance whose key this deployment somehow fetched cannot
        stand in for one of ours.
        """
        issuer = payload.get("iss")
        if not isinstance(issuer, str) or issuer.rstrip("/") != self._issuer:
            raise ClerkVerificationError("the token was issued by a different Clerk instance")

        now = self._clock()
        expiry = payload.get("exp")
        if not isinstance(expiry, (int, float)) or isinstance(expiry, bool):
            raise ClerkVerificationError("the token has no expiry")
        if now > float(expiry) + self._leeway_s:
            raise ClerkVerificationError("the token has expired")

        # `nbf` is optional, but a claim that is *present* and not a number is not a claim this code
        # can honour, and silently skipping the check would be the one reading that helps an attacker.
        not_before = payload.get("nbf")
        if not_before is not None:
            if not isinstance(not_before, (int, float)) or isinstance(not_before, bool):
                raise ClerkVerificationError("the token's not-before claim is not a time")
            if now < float(not_before) - self._leeway_s:
                raise ClerkVerificationError("the token is not valid yet")

        # Clerk omits `azp` when the minting request had no Origin, and its documentation says to skip
        # the check when the claim is absent.
        party = payload.get("azp")
        if self._authorized_parties and party is not None:
            if not isinstance(party, str):
                raise ClerkVerificationError("the token's authorized-party claim is not an origin")
            if party and party.rstrip("/") not in self._authorized_parties:
                raise ClerkVerificationError("the token was minted for an origin this API does not serve")

        subject = payload.get("sub")
        if not isinstance(subject, str) or not subject.strip():
            raise ClerkVerificationError("the token names no user")
        session = payload.get("sid")
        return ClerkUser(
            user_id=subject.strip(),
            session_id=session.strip() if isinstance(session, str) and session.strip() else None,
        )

    # ------------------------------------------------------------------ the check

    def verify(self, token: str) -> ClerkUser:
        """Verify a session token and return who it names. Raises `ClerkVerificationError` otherwise."""
        header, payload, signed, signature = split_token(token)

        if header.get("alg") != SIGNING_ALGORITHM:
            raise ClerkVerificationError(f"the token is not signed with {SIGNING_ALGORITHM}")
        kid = header.get("kid")
        if not isinstance(kid, str) or not kid.strip():
            raise ClerkVerificationError("the token names no signing key")

        modulus, exponent = self._key_for(kid.strip())
        if not rsa_pkcs1_sha256_verify(modulus, exponent, signed, signature):
            raise ClerkVerificationError("the token's signature does not match this instance's key")

        return self._check_claims(payload)


__all__ = [
    "DEFAULT_JWKS_MIN_REFETCH_S",
    "DEFAULT_JWKS_TTL_S",
    "DEFAULT_LEEWAY_S",
    "ENV_CLERK_AUTHORIZED_PARTIES",
    "ENV_CLERK_ISSUER",
    "JWKS_PATH",
    "MAX_TOKEN_CHARS",
    "SIGNING_ALGORITHM",
    "ClerkConfigError",
    "ClerkUser",
    "ClerkVerificationError",
    "ClerkVerifier",
    "rsa_pkcs1_sha256_verify",
    "split_token",
]
