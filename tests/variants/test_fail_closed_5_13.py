"""Piece 5.13 (contract 17.8 item 2), attacked: a documented isoform that cannot be fetched fails closed.

Two paths read MAPT's documented frame (isoform P10636-8, contract 17.7):
* canonical-pass (W10L on a synthetic MAPT whose MANE protein is canonical): `_documented_holds_residue` must
  turn a failed isoform fetch into "cannot check", and `_check_documented_alternative` must refuse with
  NumberingMismatch naming the isoform and "none is chosen";
* canonical-fail (P301L, read through P10636-8): `_documented_isoform_frame` must refuse the same way.

Each failure is tried over HTTP (404, persistent 503, a read timeout, a connection error, a non-FASTA body) and by
raising directly from `fetch_protein` (ResourceNotFound, LLMServerError, LLMTimeoutError, ValueError). Every one
refuses before anything about the variant is looked up; none leaks as an exception. A bug-type exception
(KeyError) is NOT swallowed. When the isoform is served the same fixtures are still accepted (the control), and a
503 that recovers on retry is accepted too.

Sequences are synthetic (see test_legacy_frames.py). No network, no LLM.
"""
from __future__ import annotations

from collections.abc import Callable
from typing import Any

import httpx
import pytest

from bioagents.llm.errors import LLMServerError, LLMTimeoutError
from bioagents.structure.sources import ResourceNotFound
from bioagents.variants import NumberingMismatch
from bioagents.variants import normalise as normalise_module
from bioagents.variants.normalise import LegacyNormalisedVariant

from . import payloads as p
from .conftest import UNIPROT, json_response
from .structure_fakes import StructureVariantApi
from .test_legacy_frames import (
    MAPT_ENSP,
    MAPT_ENTRY,
    _mapt_mane_equals_canonical,
    assert_never_asked_about_the_variant,
    mapt_api,
    norm,
    seed_mapt_p301l,
    seed_trace,
)

ISOFORM = "P10636-8"
LABEL = "the documented MAPT frame (isoform P10636-8, 2N4R tau)"


def w10l_api() -> StructureVariantApi:
    """Canonical holds W10 and so does P10636-8: the canonical-pass path must check the documented frame."""
    api = _mapt_mane_equals_canonical({})
    seed_trace(api, protein_hgvs=f"{MAPT_ENSP}:p.Trp10Leu", registered="ENST00000262410.10:c.29G>T",
               mane_c="NM_001377265.1:c.29G>T", hgvs_g="NC_000017.11:g.45894000G>T", ca="CA000010",
               tlr="NP_001364194.1:p.(Trp10Leu)", gene=p.MAPT, vcf=("17", "45894000", "G", "T"))
    return api


def p301l_api() -> StructureVariantApi:
    return seed_mapt_p301l(mapt_api())


PATHS = {"canonical-pass": (w10l_api, "W10L"), "documented-frame": (p301l_api, "P301L")}


# --------------------------------------------------------------------------- failure injection


def fail_isoform_fasta(api: StructureVariantApi, answer: Callable[[httpx.Request], httpx.Response],
                       accession: str = ISOFORM) -> list[httpx.Request]:
    """Answer UniProt's FASTA for `accession` with `answer`; everything else as seeded. Returns the hits."""
    original = api._route
    hits: list[httpx.Request] = []

    def route(request: httpx.Request) -> httpx.Response:
        if request.url.host == UNIPROT and request.url.path.upper() == f"/UNIPROTKB/{accession}.FASTA":
            hits.append(request)
            return answer(request)
        return original(request)

    api._route = route  # type: ignore[method-assign]
    return hits


def _timeout(request: httpx.Request) -> httpx.Response:
    raise httpx.ReadTimeout("read timed out (synthetic)", request=request)


def _connect(request: httpx.Request) -> httpx.Response:
    raise httpx.ConnectError("connection refused (synthetic)", request=request)


HTTP_FAILURES = {
    "404": (lambda r: json_response({"messages": ["not found"]}, 404), "HTTP 404"),
    "503": (lambda r: httpx.Response(503, content=b"down"), "LLMServerError"),
    "timeout": (_timeout, "LLMTimeoutError"),
    "connection": (_connect, "LLMConnectionError"),
    "not-fasta": (lambda r: httpx.Response(200, content=b"<html>maintenance</html>",
                                           headers={"content-type": "text/plain"}), None),
}


def patch_fetch(monkeypatch: pytest.MonkeyPatch, exc: BaseException, accession: str = ISOFORM) -> list[str]:
    """Make normalise's fetch_protein raise `exc` for `accession` only; returns every accession asked for."""
    original = normalise_module.fetch_protein
    asked: list[str] = []

    def fetch(structure_http: Any, uniprot_id: str, *args: Any, **kwargs: Any) -> Any:
        asked.append(uniprot_id)
        if uniprot_id.upper() == accession:
            raise exc
        return original(structure_http, uniprot_id, *args, **kwargs)

    monkeypatch.setattr(normalise_module, "fetch_protein", fetch)
    return asked


DIRECT_FAILURES = {
    "ResourceNotFound": ResourceNotFound("rest.uniprot.org has no such record (HTTP 404)"),
    "LLMServerError": LLMServerError("rest.uniprot.org server error (HTTP 503)"),
    "LLMTimeoutError": LLMTimeoutError("rest.uniprot.org timed out (ReadTimeout)"),
    "ValueError": ValueError("UniProt FASTA for P10636-8 has no sequence"),
}


# --------------------------------------------------------------------------- assertions


def assert_canonical_pass_refusal(info: pytest.ExceptionInfo[NumberingMismatch], reason: str | None) -> None:
    message, frames = info.value.message, info.value.candidate_frames
    assert info.value.status == "numbering_mismatch"
    assert ISOFORM in message and "could not be fetched" in message
    assert "cannot be checked" in message and "none is chosen" in message
    assert message.startswith("W10L holds W10 in UniProt canonical P10636"), message
    assert len(frames) == 2
    assert frames[0].startswith("UniProt canonical reading: P10636 W10 -> MANE protein"), frames
    assert frames[1].startswith(f"{LABEL} reading: not checked, its isoform {ISOFORM} could not be fetched"), frames
    assert f"source: {MAPT_ENTRY.source}" in frames[1]
    if reason:
        assert reason in message and reason in frames[1], (reason, message)


def assert_documented_frame_refusal(info: pytest.ExceptionInfo[NumberingMismatch], reason: str | None) -> None:
    message, frames = info.value.message, info.value.candidate_frames
    assert info.value.status == "numbering_mismatch"
    assert f"UniProt did not serve {ISOFORM}" in message
    assert "could not be fetched and none is chosen" in message
    assert "The documented frame is not applied" in message
    assert frames[0].startswith(f"{LABEL}: the documented frame's isoform {ISOFORM} could not be fetched"), frames
    if reason:
        assert reason in message and reason in frames[0], (reason, message)


ASSERT_REFUSAL = {"canonical-pass": assert_canonical_pass_refusal, "documented-frame": assert_documented_frame_refusal}


# =========================================================================== the control: served -> accepted


@pytest.mark.parametrize("path", list(PATHS))
def test_with_the_isoform_served_both_paths_are_still_accepted(make_env, monkeypatch, path):
    make_api, legacy = PATHS[path]
    asked = patch_fetch(monkeypatch, RuntimeError("never raised"), accession="NONE-1")
    env = make_env(make_api())
    variant = norm(env, legacy, "MAPT")
    assert isinstance(variant, LegacyNormalisedVariant) and variant.agreement == "agree"
    assert ISOFORM in [a.upper() for a in asked], "the documented isoform must actually be fetched"
    if path == "canonical-pass":
        assert variant.numbering_frame.convention == "uniprot_canonical"
        assert any("also holds in the documented MAPT frame" in w for w in variant.warnings), variant.warnings
    else:
        assert (variant.numbering_frame.frame_id, variant.numbering_frame.mane_position) == (ISOFORM, 693)


# =========================================================================== HTTP-level failures


@pytest.mark.parametrize("failure", list(HTTP_FAILURES))
@pytest.mark.parametrize("path", list(PATHS))
def test_an_isoform_fetch_failure_over_http_refuses_before_any_variant_lookup(make_env, path, failure):
    make_api, legacy = PATHS[path]
    answer, reason = HTTP_FAILURES[failure]
    api = make_api()
    hits = fail_isoform_fasta(api, answer)
    env = make_env(api)
    with pytest.raises(NumberingMismatch) as info:
        norm(env, legacy, "MAPT")
    assert hits, "the isoform was never requested, so the failure path was not exercised"
    ASSERT_REFUSAL[path](info, reason)
    assert_never_asked_about_the_variant(env.api)


@pytest.mark.parametrize("path", list(PATHS))
def test_a_persistent_503_is_retried_then_refused(make_env, path):
    make_api, legacy = PATHS[path]
    api = make_api()
    hits = fail_isoform_fasta(api, lambda r: httpx.Response(503, content=b"down"))
    env = make_env(api)
    with pytest.raises(NumberingMismatch):
        norm(env, legacy, "MAPT")
    assert len(hits) >= 2, "a 5xx is retryable and should be retried before failing closed"
    assert env.time.sleeps, "retries back off on the fake clock"


@pytest.mark.parametrize("path", list(PATHS))
def test_a_503_that_recovers_on_retry_is_accepted(make_env, path):
    make_api, legacy = PATHS[path]
    api = make_api()
    served = dict(api.uniprot_fasta)
    original = api._route
    calls = {"n": 0}

    def route(request: httpx.Request) -> httpx.Response:
        if request.url.host == UNIPROT and request.url.path.upper() == f"/UNIPROTKB/{ISOFORM}.FASTA":
            calls["n"] += 1
            if calls["n"] == 1:
                return httpx.Response(503, content=b"down")
        return original(request)

    api._route = route  # type: ignore[method-assign]
    env = make_env(api)
    variant = norm(env, legacy, "MAPT")
    assert isinstance(variant, LegacyNormalisedVariant)
    assert calls["n"] >= 2 and ISOFORM in served


# =========================================================================== fetch_protein raising directly


@pytest.mark.parametrize("name", list(DIRECT_FAILURES))
@pytest.mark.parametrize("path", list(PATHS))
def test_every_fetch_error_type_refuses_naming_the_isoform(make_env, monkeypatch, path, name):
    make_api, legacy = PATHS[path]
    patch_fetch(monkeypatch, DIRECT_FAILURES[name])
    env = make_env(make_api())
    with pytest.raises(NumberingMismatch) as info:
        norm(env, legacy, "MAPT")
    expected = "HTTP 404" if name == "ResourceNotFound" else name
    ASSERT_REFUSAL[path](info, expected)
    assert_never_asked_about_the_variant(env.api)


@pytest.mark.parametrize("path", list(PATHS))
def test_a_banned_word_in_the_fetch_error_is_masked_in_the_refusal(make_env, monkeypatch, path):
    make_api, legacy = PATHS[path]
    patch_fetch(monkeypatch, ValueError('1 validation error: "proven" malformed FASTA'))
    env = make_env(make_api())
    with pytest.raises(NumberingMismatch) as info:
        norm(env, legacy, "MAPT")
    text = info.value.message + " ".join(info.value.candidate_frames)
    assert "proven" not in text and "validation" not in text
    assert "[...]" in text


@pytest.mark.parametrize("path", list(PATHS))
def test_a_bug_type_exception_is_not_swallowed(make_env, monkeypatch, path):
    """Only fetch failures (LLMError, ValueError) mean "cannot check"; a KeyError is a bug and must surface."""
    make_api, legacy = PATHS[path]
    patch_fetch(monkeypatch, KeyError("sequence"))
    env = make_env(make_api())
    with pytest.raises(KeyError):
        norm(env, legacy, "MAPT")


@pytest.mark.parametrize("path", list(PATHS))
def test_the_canonical_fetch_is_not_what_fails_here(make_env, monkeypatch, path):
    """Guard on the test itself: the injected failure hits only the documented isoform, never canonical P10636."""
    make_api, legacy = PATHS[path]
    asked = patch_fetch(monkeypatch, DIRECT_FAILURES["LLMServerError"])
    env = make_env(make_api())
    with pytest.raises(NumberingMismatch):
        norm(env, legacy, "MAPT")
    upper = [a.upper() for a in asked]
    assert "P10636" in upper and ISOFORM in upper
    assert upper.index("P10636") < upper.index(ISOFORM)


# =========================================================================== through the tool


@pytest.mark.parametrize("failure", ["404", "503", "timeout"])
@pytest.mark.parametrize("path", list(PATHS))
def test_normalise_tool_returns_numbering_mismatch_not_an_error(make_env, path, failure):
    make_api, legacy = PATHS[path]
    api = make_api()
    fail_isoform_fasta(api, HTTP_FAILURES[failure][0])
    env = make_env(api)
    result, out = env.run("normalise_variant", {"variant": legacy, "gene": "MAPT", "numbering": "legacy_protein"})
    assert result.ok, out
    assert out["status"] == "numbering_mismatch", out["message"]
    assert out["may_continue"] is False and "variant" not in out
    assert ISOFORM in out["message"] and "none is chosen" in out["message"]
    assert any(ISOFORM in f for f in out["candidate_frames"])
    assert_never_asked_about_the_variant(env.api)
