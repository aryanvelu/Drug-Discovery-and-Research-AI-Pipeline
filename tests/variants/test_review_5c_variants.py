"""Wave 5c code-review fix 6 (contract 17.8, piece 5.13 item 1): foreign text is masked, our own text is checked.

The unmatched-MANE warning is OUR template with provider values embedded (VEP's transcript id and gene symbol, the
normaliser's transcript and HGNC id). vep.py now masks only those values, and `get_vep_annotation` no longer masks
the whole warning, so a banned word in the template itself would still be caught by `checked_statement`.

Lookup errors (`_lookup_error`: exception class name + exception message) are exception text throughout, so
evidence.py keeps masking them whole; that is pinned here too.
"""
from __future__ import annotations

from typing import Any

import pytest

from bioagents.variants import tools as tools_module
from bioagents.variants import vep as vep_module
from bioagents.variants.evidence import _clinvar_part
from bioagents.variants.models import NormalisedVariant, VepAnnotation, banned_words

from . import payloads as p
from .structure_fakes import StructureVariantApi
from .test_tools_round2 import Rig


def _variant(**overrides: Any) -> NormalisedVariant:
    base: dict[str, Any] = dict(
        input="x", clingen_ca_id=None, hgvs_g="NC_000019.10:g.1A>G", hgvs_c=None, hgvs_p=None,
        transcript="ENST00000252486.9", gene_hgnc_id="HGNC:613", rsids=[], gnomad_id=None, clinvar_variation_ids=[],
        agreement="agree", services=[], warnings=[],
    )
    return NormalisedVariant(**{**base, **overrides})


def _stranger(symbol: str) -> dict[str, Any]:
    return {"mane_select": "NM_999999.1", "transcript_id": "ENST00000999999", "gene_symbol": symbol,
            "hgnc_id": "HGNC:9999"}


@pytest.mark.parametrize("symbol", ["CONFIRMED", "proven", 'X "validated" Y'])
def test_the_warning_masks_the_provider_gene_symbol_and_keeps_our_template(symbol):
    _, kind, warning = vep_module._pick_transcript([_stranger(symbol)], _variant())
    assert kind == "mane_select_unmatched" and warning is not None
    assert banned_words(warning) == [] and '"' not in warning and "[...]" in warning
    assert warning.startswith("VEP's MANE Select consequence on ENST00000999999 (")
    assert "could not be matched to the normalised transcript (ENST00000252486.9) or gene (HGNC:613)" in warning


def test_a_plain_gene_symbol_is_left_exactly_as_given():
    _, _, warning = vep_module._pick_transcript([_stranger("APP")], _variant())
    assert warning is not None and "(APP)" in warning and "[...]" not in warning


def test_the_normaliser_values_in_the_warning_are_masked_too():
    _, _, warning = vep_module._pick_transcript([_stranger("APP")], _variant(transcript='ENST1 "proven"'))
    assert warning is not None and banned_words(warning) == [] and "[...]" in warning and '"' not in warning


@pytest.fixture
def rig(make_env) -> Rig:
    return Rig(make_env(StructureVariantApi()))


def _vep() -> VepAnnotation:
    return VepAnnotation(
        most_severe_consequence="missense_variant", transcript="ENST00000346798.8",
        consequence_terms=["missense_variant"], hgvs_p="ENSP00000284981.4:p.Val717Ile", alphamissense=None,
        alphamissense_class=None, cadd_phred=None, spliceai=None,
    )


def test_a_banned_word_in_our_own_warning_text_is_no_longer_hidden_by_the_tool(rig, monkeypatch):
    """Rejected case: the tool used to mask the whole warning, so our own template escaped the wording check."""
    rig.api.seed_v717i()
    ours = "VEP's MANE Select consequence was confirmed on another gene."  # a template defect, not provider text
    details = {"transcript_kind": "mane_select_unmatched", "warnings": [ours], "transcript_consequence_count": 2}
    monkeypatch.setattr(tools_module, "vep_lookup", lambda http, variant: (_vep(), details))
    result, out = rig.run("get_vep_annotation", {"variant": p.V717I_C})
    assert out["status"] != "ok", out  # the wording check fired instead of the text being masked into a success
    assert not any(ours in s for s in out.get("statements") or []), out


def test_a_clean_warning_from_our_template_passes_unchanged(rig, monkeypatch):
    """Accepted twin of the case above."""
    rig.api.seed_v717i()
    ours = "VEP's MANE Select consequence on ENST00000999999 (APP) could not be matched; it may belong to an overlapping gene."
    details = {"transcript_kind": "mane_select_unmatched", "warnings": [ours], "transcript_consequence_count": 2}
    monkeypatch.setattr(tools_module, "vep_lookup", lambda http, variant: (_vep(), details))
    result, out = rig.run("get_vep_annotation", {"variant": p.V717I_C})
    assert result.ok and out["status"] == "ok", out
    assert ours in out["statements"]


def test_a_lookup_error_is_exception_text_and_stays_masked_whole():
    _, _, gaps = _clinvar_part(_variant(), [], 'LLMServerError: upstream said "proven" (HTTP 503)')
    assert len(gaps) == 1 and banned_words(gaps[0]) == [] and "[...]" in gaps[0] and '"' not in gaps[0]
    assert gaps[0].startswith("ClinVar lookup failed (LLMServerError: ")
