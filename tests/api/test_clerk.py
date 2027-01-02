"""`bioagents.api.clerk`: a Clerk session token is accepted only when Clerk really signed it.

No network and no Clerk account: the JWKS is served by a fake `httpx.Client` out of
`tests/api/clerk_key.py`, which also signs the tokens. That file writes the signature from RFC 8017
section 9.2 independently of the module's verifier, so a mistake in one does not cancel out in the
other.

Both directions, everywhere. A verifier that refuses everything passes every refusal test ever
written, so each one here is paired with the legitimate token it must still accept -- the same token
with the one thing under test put back.
"""
from __future__ import annotations

import hashlib
import json
import threading
import time
from typing import Any

import httpx
import pytest

from bioagents.api.clerk import (
    ENV_CLERK_AUTHORIZED_PARTIES,
    ENV_CLERK_ISSUER,
    ClerkConfigError,
    ClerkUser,
    ClerkVerificationError,
    ClerkVerifier,
    rsa_pkcs1_sha256_verify,
)

from tests.api.clerk_key import (KEY_ID, MODULUS, PRIVATE_EXPONENT, PUBLIC_EXPONENT, b64url,
                                 jwks, make_token, sign)

ISSUER = "https://test-app.clerk.accounts.dev"
USER = "user_2abcDEF"
SESSION = "sess_2xyz"
ORIGIN = "https://app.example.com"


def claims(**overrides: Any) -> dict[str, Any]:
    """A well-formed session token's claims, as Clerk's documented v2 table describes them."""
    now = int(time.time())
    base: dict[str, Any] = {
        "azp": ORIGIN,
        "exp": now + 60,
        "iat": now,
        "iss": ISSUER,
        "nbf": now - 5,
        "sid": SESSION,
        "sub": USER,
        "v": 2,
    }
    base.update(overrides)
    return {key: value for key, value in base.items() if value is not None}


class FakeJwksClient:
    """An `httpx.Client` stand-in that serves one JWKS document and counts how often it is asked."""

    def __init__(self, document: Any = None, *, status: int = 200, raise_with: Exception | None = None,
                 body: bytes | None = None) -> None:
        self.document = jwks() if document is None else document
        self.status = status
        self.raise_with = raise_with
        self.body = body
        self.calls: list[str] = []

    def get(self, url: str, **_: Any) -> httpx.Response:
        self.calls.append(url)
        if self.raise_with is not None:
            raise self.raise_with
        content = self.body if self.body is not None else json.dumps(self.document).encode()
        return httpx.Response(self.status, content=content,
                              headers={"content-type": "application/json"},
                              request=httpx.Request("GET", url))


class MovableClock:
    """A clock a test can wind forward, so cache ages and token lifetimes share one timeline.

    `claims()` mints tokens against `at`, so winding the clock ages the cache and the token together.
    The verifier calls `clock()` a number of times per verification that is its own business, so the
    clock answers the same value until a test moves it rather than walking a fixed list.
    """

    def __init__(self, at: float = 1_700_000_000.0) -> None:
        self.at = at

    def __call__(self) -> float:
        return self.at

    def claims(self, **overrides: Any) -> dict[str, Any]:
        """Claims minted on this timeline rather than on the wall clock."""
        now = int(self.at)
        return claims(exp=now + 60, iat=now, nbf=now - 5, **overrides)


def verifier(client: FakeJwksClient | None = None, **kwargs: Any) -> ClerkVerifier:
    """A verifier wired to a fake JWKS endpoint and nothing else."""
    return ClerkVerifier(ISSUER, http_client=client if client is not None else FakeJwksClient(),
                         authorized_parties=kwargs.pop("authorized_parties", (ORIGIN,)), **kwargs)


# --------------------------------------------------------------------------------- configuration


class TestConfiguration:
    def test_no_issuer_means_no_accounts_rather_than_an_error(self) -> None:
        """An unset `CLERK_ISSUER` is a deployment with no Clerk instance, not a misconfiguration.

        This is what keeps every existing API-key caller working on a deployment that has never heard
        of Clerk: `create_app` gets None, nothing can present a user, and the key path is untouched.
        """
        assert ClerkVerifier.from_env({}) is None
        assert ClerkVerifier.from_env({ENV_CLERK_ISSUER: "   "}) is None

    def test_an_issuer_builds_a_verifier_and_derives_the_jwks_url(self) -> None:
        """ACCEPTED TWIN: a real Frontend API URL is accepted, and names the documented JWKS path."""
        built = ClerkVerifier.from_env({ENV_CLERK_ISSUER: ISSUER})
        assert built is not None
        assert built.issuer == ISSUER
        assert built.jwks_url == f"{ISSUER}/.well-known/jwks.json"

    @pytest.mark.parametrize("issuer", [
        "http://test-app.clerk.accounts.dev",      # not https
        "test-app.clerk.accounts.dev",             # no scheme
        "https://test-app.clerk.accounts.dev/v1",  # a path, which would break the JWKS URL
        "https://test-app.clerk.accounts.dev?x=1",
    ])
    def test_an_issuer_that_is_not_a_bare_https_origin_is_refused(self, issuer: str) -> None:
        with pytest.raises(ClerkConfigError):
            ClerkVerifier.from_env({ENV_CLERK_ISSUER: issuer})

    def test_a_trailing_slash_is_tolerated_because_a_dashboard_copy_often_has_one(self) -> None:
        """ACCEPTED TWIN for the rule above: `https://host/` is the same origin, not a path."""
        built = ClerkVerifier.from_env({ENV_CLERK_ISSUER: f"{ISSUER}/"})
        assert built is not None and built.issuer == ISSUER

    def test_authorized_parties_are_parsed_as_origins(self) -> None:
        built = ClerkVerifier.from_env({
            ENV_CLERK_ISSUER: ISSUER,
            ENV_CLERK_AUTHORIZED_PARTIES: f" {ORIGIN} , http://localhost:3000/ ,",
        })
        assert built is not None
        assert built.authorized_parties == (ORIGIN, "http://localhost:3000")

    def test_an_authorized_party_that_is_not_an_origin_is_refused(self) -> None:
        with pytest.raises(ClerkConfigError):
            ClerkVerifier.from_env({ENV_CLERK_ISSUER: ISSUER,
                                    ENV_CLERK_AUTHORIZED_PARTIES: "app.example.com"})


# --------------------------------------------------------------------------------- signatures


class TestTheSignatureCheck:
    def test_a_token_this_key_signed_verifies_and_names_its_user(self) -> None:
        """ACCEPTED TWIN, and the one test the whole module exists to pass."""
        assert verifier().verify(make_token(claims())) == ClerkUser(user_id=USER, session_id=SESSION)

    def test_a_token_with_one_flipped_payload_byte_is_refused(self) -> None:
        token = make_token(claims())
        header, payload, signature = token.split(".")
        # Re-sign nothing: keep the signature and change what it covers.
        tampered = f"{header}.{payload[:-1]}{'A' if payload[-1] != 'A' else 'B'}.{signature}"
        with pytest.raises(ClerkVerificationError):
            verifier().verify(tampered)

    def test_a_token_signed_by_another_key_is_refused(self) -> None:
        """A valid RSA signature from the wrong key is the attack the public key exists to stop."""
        with pytest.raises(ClerkVerificationError):
            verifier().verify(make_token(claims(), signature=sign(b"some other message")))

    @pytest.mark.parametrize("alg", ["none", "HS256", "RS512", "ES256", ""])
    def test_the_algorithm_is_taken_from_this_module_not_from_the_token(self, alg: str) -> None:
        """`alg: none` and the HMAC families are the classic JWT forgery; only RS256 is accepted."""
        with pytest.raises(ClerkVerificationError):
            verifier().verify(make_token(claims(), alg=alg))

    def test_a_token_naming_no_signing_key_is_refused(self) -> None:
        with pytest.raises(ClerkVerificationError):
            verifier().verify(make_token(claims(), kid=None))

    def test_a_token_naming_an_unpublished_signing_key_is_refused(self) -> None:
        with pytest.raises(ClerkVerificationError):
            verifier().verify(make_token(claims(), kid="some-other-kid"))

    @pytest.mark.parametrize("token", [
        "", "   ", "not-a-jwt", "a.b", "a.b.c.d",
        "!!!.!!!.!!!",                      # not base64url
        f"{b64url(b'{}')}.{b64url(b'{}')}+.x",   # standard-base64 characters, refused by validate=True
        f"{b64url(b'[]')}.{b64url(b'{}')}.x",   # a JSON array, not an object
    ])
    def test_a_malformed_token_is_refused_rather_than_crashing(self, token: str) -> None:
        with pytest.raises(ClerkVerificationError):
            verifier().verify(token)

    def test_an_absurdly_long_token_is_refused_before_it_is_decoded(self) -> None:
        with pytest.raises(ClerkVerificationError):
            verifier().verify("a" * 9_000)


class TestTheRsaPrimitive:
    """`rsa_pkcs1_sha256_verify` on its own: it must answer False, not raise, for any rubbish."""

    def test_a_real_signature_verifies(self) -> None:
        message = b"header.payload"
        assert rsa_pkcs1_sha256_verify(MODULUS, PUBLIC_EXPONENT, message, sign(message)) is True

    def test_a_signature_of_a_different_message_does_not(self) -> None:
        assert rsa_pkcs1_sha256_verify(MODULUS, PUBLIC_EXPONENT, b"x", sign(b"y")) is False

    @pytest.mark.parametrize("signature", [b"", b"\x00", b"\xff" * 256, b"\x00" * 256])
    def test_a_signature_of_the_wrong_shape_is_false_not_an_exception(self, signature: bytes) -> None:
        assert rsa_pkcs1_sha256_verify(MODULUS, PUBLIC_EXPONENT, b"x", signature) is False

    def test_a_signature_numerically_at_or_above_the_modulus_is_refused(self) -> None:
        size = (MODULUS.bit_length() + 7) // 8
        assert rsa_pkcs1_sha256_verify(MODULUS, PUBLIC_EXPONENT, b"x",
                                       MODULUS.to_bytes(size, "big")) is False

    def test_a_corrupted_signature_is_refused(self) -> None:
        """One flipped byte of the signature itself decrypts to unrelated bytes."""
        message = b"header.payload"
        corrupted = bytearray(sign(message))
        corrupted[5] ^= 0xFF
        assert rsa_pkcs1_sha256_verify(MODULUS, PUBLIC_EXPONENT, message, bytes(corrupted)) is False

    def test_a_bleichenbacher_style_short_padding_forgery_is_refused(self) -> None:
        """The forgery a *parsing* verifier accepts: correct prefix, right digest, rubbish after it.

        A verifier that walks `00 01`, skips the `FF` run to the `00`, reads the DigestInfo and stops
        will accept this block -- the digest in it is genuinely the digest of `message`. It is only
        refused by rebuilding the whole expected block, with the padding run at its full width, and
        comparing every byte. So this test fails against the lenient implementation and passes against
        the shipped one, which is the property `rsa_pkcs1_sha256_verify` is written for.

        The block is signed with the real private exponent, so the RSA step itself succeeds: nothing
        here is caught by the signature being wrong. Only the padding is.
        """
        message = b"header.payload"
        size = (MODULUS.bit_length() + 7) // 8
        digest_info = bytes.fromhex("3031300d060960864801650304020105000420") + hashlib.sha256(message).digest()

        # 00 01 | FF * 8 (the RFC minimum) | 00 | DigestInfo | garbage out to the modulus width
        prefix = b"\x00\x01" + b"\xff" * 8 + b"\x00" + digest_info
        forged_block = prefix + b"\xab" * (size - len(prefix))
        assert len(forged_block) == size
        forged = pow(int.from_bytes(forged_block, "big"), PRIVATE_EXPONENT, MODULUS).to_bytes(size, "big")

        # The block really does decrypt to what was signed, and really does carry the right digest --
        # so a parsing verifier has everything it looks for.
        assert pow(int.from_bytes(forged, "big"), PUBLIC_EXPONENT, MODULUS).to_bytes(size, "big") == forged_block
        assert digest_info in forged_block

        assert rsa_pkcs1_sha256_verify(MODULUS, PUBLIC_EXPONENT, message, forged) is False

    def test_the_genuine_signature_is_full_width_as_the_rfc_requires(self) -> None:
        """ACCEPTED TWIN for the block-width rule: the real signature is exactly the modulus size."""
        assert len(sign(b"header.payload")) == (MODULUS.bit_length() + 7) // 8


# --------------------------------------------------------------------------------- claims


class TestTheClaimChecks:
    def test_an_expired_token_is_refused(self) -> None:
        now = time.time()
        with pytest.raises(ClerkVerificationError):
            verifier(clock=lambda: now).verify(make_token(claims(exp=int(now) - 3_600)))

    def test_a_token_expiring_in_a_moment_is_still_accepted(self) -> None:
        """ACCEPTED TWIN: an unexpired token is not refused by the same arithmetic."""
        now = time.time()
        built = verifier(clock=lambda: now)
        assert built.verify(make_token(claims(exp=int(now) + 2))).user_id == USER

    def test_a_token_whose_expiry_has_just_passed_is_allowed_the_configured_leeway(self) -> None:
        """Two hosts' clocks differ by a second or two; that is not a forged token."""
        now = time.time()
        built = verifier(clock=lambda: now, leeway_s=30.0)
        assert built.verify(make_token(claims(exp=int(now) - 5))).user_id == USER

    def test_a_token_with_no_expiry_at_all_is_refused(self) -> None:
        with pytest.raises(ClerkVerificationError):
            verifier().verify(make_token(claims(exp=None)))

    def test_a_token_that_is_not_valid_yet_is_refused(self) -> None:
        now = time.time()
        with pytest.raises(ClerkVerificationError):
            verifier(clock=lambda: now).verify(make_token(claims(nbf=int(now) + 3_600)))

    def test_a_token_with_no_nbf_is_accepted_because_the_claim_is_optional(self) -> None:
        assert verifier().verify(make_token(claims(nbf=None))).user_id == USER

    def test_a_token_from_another_clerk_instance_is_refused(self) -> None:
        with pytest.raises(ClerkVerificationError):
            verifier().verify(make_token(claims(iss="https://someone-else.clerk.accounts.dev")))

    def test_a_token_minted_for_an_origin_this_api_does_not_serve_is_refused(self) -> None:
        with pytest.raises(ClerkVerificationError):
            verifier().verify(make_token(claims(azp="https://evil.example.com")))

    def test_a_token_with_no_azp_is_accepted_as_clerks_documentation_specifies(self) -> None:
        """Clerk omits `azp` when the minting request carried no Origin, and says to skip the check."""
        assert verifier().verify(make_token(claims(azp=None))).user_id == USER

    def test_azp_is_not_checked_when_no_authorized_parties_are_configured(self) -> None:
        built = verifier(authorized_parties=())
        assert built.verify(make_token(claims(azp="https://anywhere.example.com"))).user_id == USER

    @pytest.mark.parametrize("nbf", ["soon", [], {}, True])
    def test_a_not_before_claim_that_is_not_a_time_is_refused_rather_than_skipped(self, nbf: Any) -> None:
        """Present but unusable is not the same as absent. Skipping the check is the reading that helps
        an attacker, so a malformed claim is refused instead."""
        with pytest.raises(ClerkVerificationError):
            verifier().verify(make_token(claims(nbf=nbf)))

    @pytest.mark.parametrize("azp", [["https://app.example.com"], {}, 42, True])
    def test_an_authorized_party_claim_that_is_not_an_origin_is_refused(self, azp: Any) -> None:
        with pytest.raises(ClerkVerificationError):
            verifier().verify(make_token(claims(azp=azp)))

    def test_a_malformed_azp_is_ignored_when_no_parties_are_configured(self) -> None:
        """ACCEPTED TWIN: the claim is only consulted when this deployment says which origins it serves."""
        assert verifier(authorized_parties=()).verify(make_token(claims(azp=[1]))).user_id == USER

    @pytest.mark.parametrize("sub", [None, "", "   ", 12345, ["user_1"]])
    def test_a_token_naming_no_user_is_refused(self, sub: Any) -> None:
        with pytest.raises(ClerkVerificationError):
            verifier().verify(make_token(claims(sub=sub) if sub is not None else claims(sub=None)))

    def test_a_token_with_no_session_id_still_names_its_user(self) -> None:
        """`sid` is useful, not required: the identity this API needs is `sub`."""
        assert verifier().verify(make_token(claims(sid=None))) == ClerkUser(user_id=USER)


# --------------------------------------------------------------------------------- the key cache


class TestTheKeyCache:
    def test_the_keys_are_fetched_once_and_reused(self) -> None:
        client = FakeJwksClient()
        built = verifier(client)
        for _ in range(4):
            assert built.verify(make_token(claims())).user_id == USER
        assert len(client.calls) == 1, "every verification refetched the signing keys"
        assert client.calls[0] == f"{ISSUER}/.well-known/jwks.json"

    def test_an_expired_cache_is_refetched(self) -> None:
        client = FakeJwksClient()
        clock = MovableClock()
        built = ClerkVerifier(ISSUER, http_client=client, jwks_ttl_s=10.0, clock=clock,
                              authorized_parties=(ORIGIN,))
        built.verify(make_token(clock.claims()))
        assert len(client.calls) == 1
        clock.at += 5.0                       # still inside the TTL
        built.verify(make_token(clock.claims()))
        assert len(client.calls) == 1, "a fresh cache was refetched"
        clock.at += 100.0                     # past it
        built.verify(make_token(clock.claims()))
        assert len(client.calls) == 2, "a stale cache was not refetched"

    def test_an_unknown_kid_prompts_one_refetch_but_not_a_flood(self) -> None:
        """A rotation must land quickly; a stream of made-up key ids must not become a stream of
        requests to Clerk. One refetch, then the minimum gap holds."""
        client = FakeJwksClient()
        clock = MovableClock()
        built = ClerkVerifier(ISSUER, http_client=client, clock=clock, min_refetch_s=30.0,
                              authorized_parties=(ORIGIN,))
        built.verify(make_token(clock.claims()))                # fetch 1
        for _ in range(5):
            with pytest.raises(ClerkVerificationError):
                built.verify(make_token(clock.claims(), kid="rotated-in"))
        assert len(client.calls) == 2, f"expected one refetch, got {len(client.calls) - 1}"

    def test_a_key_rotation_is_picked_up_once_the_minimum_gap_has_passed(self) -> None:
        """ACCEPTED TWIN for the throttle: the new key really is fetched and really does verify."""
        client = FakeJwksClient(jwks(kid="old-key"))
        clock = MovableClock()
        built = ClerkVerifier(ISSUER, http_client=client, min_refetch_s=30.0, clock=clock,
                              authorized_parties=(ORIGIN,))
        with pytest.raises(ClerkVerificationError):
            built.verify(make_token(clock.claims(), kid=KEY_ID))
        client.document = jwks(kid=KEY_ID)
        clock.at += 60.0                      # past the minimum gap
        assert built.verify(make_token(clock.claims(), kid=KEY_ID)).user_id == USER

    def test_an_unreachable_jwks_endpoint_is_retried_once_a_window_not_once_a_request(self) -> None:
        """A fetch that never succeeds leaves `_fetched_at` None, so a throttle measured from it can
        never close. Each attempt costs three timeouts and two backoff sleeps in a threadpool worker
        shared with the rest of the API, so a Clerk outage would otherwise be an outage here."""
        client = FakeJwksClient(raise_with=httpx.ConnectTimeout("jwks unreachable"))
        clock = MovableClock()
        built = ClerkVerifier(ISSUER, http_client=client, clock=clock, min_refetch_s=30.0,
                              sleep=lambda _: None, authorized_parties=(ORIGIN,))
        for _ in range(40):
            with pytest.raises(ClerkVerificationError):
                built.verify(make_token(clock.claims()))
        attempts = len(client.calls)
        assert attempts <= 3, f"40 requests during an outage cost {attempts} calls to Clerk"

        clock.at += 60.0                      # past the minimum gap
        with pytest.raises(ClerkVerificationError):
            built.verify(make_token(clock.claims()))
        assert len(client.calls) > attempts, "the endpoint was never retried after the window"

    def test_the_endpoint_coming_back_is_picked_up_on_the_next_window(self) -> None:
        """ACCEPTED TWIN for the outage throttle: refusing fast must not mean refusing forever."""
        client = FakeJwksClient(raise_with=httpx.ConnectTimeout("jwks unreachable"))
        clock = MovableClock()
        built = ClerkVerifier(ISSUER, http_client=client, clock=clock, min_refetch_s=30.0,
                              sleep=lambda _: None, authorized_parties=(ORIGIN,))
        with pytest.raises(ClerkVerificationError):
            built.verify(make_token(clock.claims()))
        client.raise_with = None              # Clerk comes back
        clock.at += 60.0
        assert built.verify(make_token(clock.claims())).user_id == USER

    def test_the_lock_is_not_held_across_the_network_fetch(self) -> None:
        """A slow JWKS endpoint must not serialise every token-bearing request behind one lock.

        `_fetch_jwks` can spend three timeouts and two backoff sleeps before giving up, and
        `require_principal` is a sync dependency, so a lock held across that would queue every caller
        -- each holding a threadpool worker shared with the rest of the API -- behind one outage.

        Two threads are started against a cold cache and the fake endpoint blocks until both are
        inside it. If the fetch ran under the lock, the second thread could never arrive and this
        would time out.
        """
        both_inside = threading.Barrier(2, timeout=5.0)
        arrivals: list[int] = []

        class BlockingClient(FakeJwksClient):
            def get(self, url: str, **kwargs: Any) -> httpx.Response:
                arrivals.append(1)
                both_inside.wait()  # raises BrokenBarrierError on timeout -> the test fails
                return super().get(url, **kwargs)

        built = verifier(BlockingClient())
        results: list[str] = []
        errors: list[BaseException] = []

        def verify_one() -> None:
            try:
                results.append(built.verify(make_token(claims())).user_id)
            except BaseException as exc:  # noqa: BLE001 - the thread must not swallow it silently
                errors.append(exc)

        threads = [threading.Thread(target=verify_one) for _ in range(2)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=10.0)
            assert not thread.is_alive(), "a verification never finished: the lock spans the fetch"

        assert not errors, f"a thread failed: {errors}"
        assert results == [USER, USER]
        assert len(arrivals) == 2, "both threads must reach the endpoint for the barrier to clear"

    def test_an_unreachable_jwks_endpoint_refuses_the_token(self) -> None:
        """Fail closed: a verifier that cannot read the keys cannot vouch for anyone."""
        client = FakeJwksClient(raise_with=httpx.ConnectError("no route"))
        built = ClerkVerifier(ISSUER, http_client=client, sleep=lambda _s: None, rng=lambda: 0.5)
        with pytest.raises(ClerkVerificationError):
            built.verify(make_token(claims()))
        assert len(client.calls) == 3, "the fetch must retry with backoff before giving up"

    def test_the_jwks_failure_message_never_carries_the_exception_text(self) -> None:
        """An httpx error carries the URL it called; only the type may reach a message."""
        client = FakeJwksClient(raise_with=httpx.ConnectError("secret-looking-detail"))
        built = ClerkVerifier(ISSUER, http_client=client, sleep=lambda _s: None, rng=lambda: 0.5)
        with pytest.raises(ClerkVerificationError) as caught:
            built.verify(make_token(claims()))
        assert "secret-looking-detail" not in str(caught.value)
        assert "ConnectError" in str(caught.value)

    @pytest.mark.parametrize("document", [
        {}, {"keys": []}, {"keys": "nope"}, [], "nope",
        {"keys": [{"kty": "EC", "kid": "k", "n": "AQ", "e": "AQ"}]},   # not RSA
        {"keys": [{"kty": "RSA", "kid": "k"}]},                        # no modulus
    ])
    def test_a_jwks_document_with_no_usable_key_refuses_the_token(self, document: Any) -> None:
        with pytest.raises(ClerkVerificationError):
            ClerkVerifier(ISSUER, http_client=FakeJwksClient(document)).verify(make_token(claims()))

    def test_a_jwk_with_no_alg_is_usable_because_the_field_is_optional(self) -> None:
        """ACCEPTED TWIN: JWKS entries may omit `alg`, and Clerk's do not always carry one."""
        client = FakeJwksClient(jwks(alg=None))
        assert verifier(client).verify(make_token(claims())).user_id == USER

    @pytest.mark.parametrize("exponent", [0, 1, 2, 4, 65536])
    def test_a_jwk_whose_exponent_cannot_belong_to_an_rsa_key_is_refused(self, exponent: int) -> None:
        """`e == 1` is the one that matters: `pow(s, 1, n) == s`, so anyone could forge a signature by
        sending the expected block verbatim. An even exponent is not an RSA exponent at all."""
        document = jwks()
        document["keys"][0]["e"] = b64url(exponent.to_bytes(max(1, (exponent.bit_length() + 7) // 8), "big"))
        with pytest.raises(ClerkVerificationError):
            ClerkVerifier(ISSUER, http_client=FakeJwksClient(document)).verify(make_token(claims()))

    def test_the_real_exponent_is_still_accepted(self) -> None:
        """ACCEPTED TWIN for the rule above: 65537, which is what every Clerk key uses."""
        assert verifier().verify(make_token(claims())).user_id == USER

    def test_a_non_200_jwks_response_refuses_the_token(self) -> None:
        client = FakeJwksClient(status=500)
        built = ClerkVerifier(ISSUER, http_client=client, sleep=lambda _s: None, rng=lambda: 0.5)
        with pytest.raises(ClerkVerificationError):
            built.verify(make_token(claims()))

    def test_a_jwks_body_that_is_not_json_refuses_the_token(self) -> None:
        client = FakeJwksClient(body=b"<html>an error page</html>")
        built = ClerkVerifier(ISSUER, http_client=client, sleep=lambda _s: None, rng=lambda: 0.5)
        with pytest.raises(ClerkVerificationError):
            built.verify(make_token(claims()))
