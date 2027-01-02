"""One throwaway RSA key pair, so the Clerk tests can sign a token and watch it verify.

Generated once with `openssl genrsa 2048` for this file and used nowhere else. It is **not a secret**:
it signs nothing real, it is not a Clerk key, and no deployment has ever held it. Committing it is the
point -- a test that generated a key on every run would spend seconds doing it, and a test that only
checked *refusals* would never prove the verifier accepts a token it should (the accepted twin).

The signing here is deliberately hand-rolled rather than imported: this repository has no JWT library
and no `cryptography`, and `clerk.rsa_pkcs1_sha256_verify` is itself plain integer arithmetic, so the
test signs with `pow(m, d, n)` the same way. Signing and verifying are written from RFC 8017 section
9.2 independently, so a mistake in one does not cancel out in the other.
"""
from __future__ import annotations

import base64
import hashlib
import json
from typing import Any, Final

#: The 2048-bit modulus, `n`.
MODULUS: Final = int(
    "9fba33f9d2464693dcca65032c29b672894d07bdb430511a01c96640e1a63933b5b8fa42f200a5afe013"
    "14c968663f380a4e13e261b118a03ac7e759c0c68a75345d4683f17cdcc0ef3a271215f0a21c5f01cff9"
    "103d8954007dfd3f40ca00ddd85bc756db78f365a34eba1cd904fc53a3a998c58978c674f2672b99650a"
    "ddbe5d3ee556e8b4fa5f5bedea4ba507f7ecb11c4a2807077e14158615753d486e5b4cc7db338d07edb8"
    "35971a6c1468a2ac2e22a70ca5fb4460dac801a4385c3e1df5e9371f605d73e05383deada3fc6c7178ff"
    "eb6445368126bd8129e555cec2748e9a9aa267d0895196dc782ce31471e69d1434386e13e6c58f3272ad"
    "879a7137",
    16,
)

#: The public exponent, `e`. 65537, as `openssl genrsa` chooses.
PUBLIC_EXPONENT: Final = 65537

#: The private exponent, `d`. Throwaway; see the module docstring.
PRIVATE_EXPONENT: Final = int(
    "a3b3d35157916f045c6592e18d81b2dbf09c6232ab5a59c4add01c5ca2e819f8456730172cb03d1fe427"
    "aa46421988f1869e3f02e5dcfbc03c7e653e37b544729b187e0cfc935c2ce10258c8d073afb2242d5759"
    "8cab84f3f30d2d6086a681fcdca233cb7164a510a62f29d0271c54ffe3dd0e1666aec1b75a39231633d8"
    "cf298ce6b6ea598db42b2addb0f3ada42e2b7b98cbda950d19d8d08257548417fa816d8f00bf2b0b2035"
    "f0d12297682ed82fb99d6300a29265b06744c512e675ba4c5fcf253f7c6b738c83110599e031a54c7a00"
    "e690fec06239c006b2f2f835e807ff0381b06cd6b72d08ec13acdb2bd68898c7b295ff86d0b6c0b09925"
    "8c92741",
    16,
)

#: The `kid` the fake JWKS publishes this key under.
KEY_ID: Final = "test-signing-key-1"

_SHA256_DIGEST_INFO: Final = bytes.fromhex("3031300d060960864801650304020105000420")


def b64url(raw: bytes) -> str:
    """Base64url with the padding stripped, as a JWT segment is encoded."""
    return base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=")


def jwks(kid: str = KEY_ID, *, alg: str | None = "RS256", kty: str = "RSA") -> dict[str, Any]:
    """The JWKS document a Clerk instance would publish for this key."""
    size = (MODULUS.bit_length() + 7) // 8
    entry: dict[str, Any] = {
        "kid": kid,
        "kty": kty,
        "use": "sig",
        "n": b64url(MODULUS.to_bytes(size, "big")),
        "e": b64url(PUBLIC_EXPONENT.to_bytes((PUBLIC_EXPONENT.bit_length() + 7) // 8, "big")),
    }
    if alg is not None:
        entry["alg"] = alg
    return {"keys": [entry]}


def sign(message: bytes) -> bytes:
    """An RSASSA-PKCS1-v1_5 SHA-256 signature of `message`, built from RFC 8017 section 9.2."""
    size = (MODULUS.bit_length() + 7) // 8
    digest_info = _SHA256_DIGEST_INFO + hashlib.sha256(message).digest()
    encoded = b"\x00\x01" + b"\xff" * (size - len(digest_info) - 3) + b"\x00" + digest_info
    return pow(int.from_bytes(encoded, "big"), PRIVATE_EXPONENT, MODULUS).to_bytes(size, "big")


def make_token(claims: dict[str, Any], *, kid: str | None = KEY_ID, alg: str = "RS256",
               signature: bytes | None = None) -> str:
    """A signed JWT carrying `claims`. The header fields are overridable so a test can break one."""
    header: dict[str, Any] = {"typ": "JWT", "alg": alg}
    if kid is not None:
        header["kid"] = kid
    parts = f"{b64url(_compact(header))}.{b64url(_compact(claims))}"
    raw = signature if signature is not None else sign(parts.encode("ascii"))
    return f"{parts}.{b64url(raw)}"


def _compact(value: dict[str, Any]) -> bytes:
    return json.dumps(value, separators=(",", ":"), sort_keys=True).encode("utf-8")
