"""The five agent-7 tools through the real registry (contract 15.0, 15.1, 15.8; rules 4 and 6).

Pinned: arguments are rejected before the tool body runs (no request at all), every downstream tool refuses
a `disagree` or legacy-mismatched variant without asking its source, every result carries status first,
licence, commercial_use_ok, disclaimer and provenance, and the output fits the registry budget with the
status and refusal intact.
"""
from __future__ import annotations

import json

import pytest

from bioagents.tools.registry import MAX_CONTENT_CHARS, TRUNCATION_MARKER
from bioagents.variants import DISCLAIMER
from tests.structure import helpers as sh
from tests.tools.strict_helpers import assert_strict_within_budget

from . import payloads as p
from .conftest import CLINGEN, ENSEMBL, EUTILS, FIXED_NOW, GNOMAD, VV, VariantApi, status
from .test_normalise import _numbering_api

TOOL_NAMES = ["get_clinvar_record", "get_dbsnp_history", "get_population_frequency", "get_vep_annotation",
              "normalise_variant"]
VARIANT_TOOLS = ["normalise_variant", "get_clinvar_record", "get_population_frequency", "get_vep_annotation"]
DOWNSTREAM_TOOLS = ["get_clinvar_record", "get_population_frequency", "get_vep_annotation"]
DOWNSTREAM_HOSTS = {EUTILS, GNOMAD, ENSEMBL}
REQUIRED_KEYS = {"status", "message", "statements", "evidence_tier", "licence", "commercial_use_ok", "disclaimer",
                 "provenance"}


def assert_result_shape(out: dict) -> None:
    assert next(iter(out)) == "status", "status must serialise first"
    assert REQUIRED_KEYS <= set(out), REQUIRED_KEYS - set(out)
    assert out["evidence_tier"] in {"database", "computational_prediction"}
    assert isinstance(out["licence"], str) and out["licence"]
    assert isinstance(out["commercial_use_ok"], bool)
    assert out["disclaimer"] == DISCLAIMER
    prov = out["provenance"]
    assert {"source", "tool_version", "parameters", "timestamp", "release"} <= set(prov)
    assert prov["timestamp"] == FIXED_NOW.isoformat()
    assert prov["tool_version"].startswith("bioagents.variants/")


# =========================================================================== registry surface


def test_exactly_five_tools_with_strict_closed_schemas(env):
    specs = env.registry.specs()
    assert sorted(s.name for s in specs) == TOOL_NAMES
    for spec in specs:
        assert spec.input_schema["additionalProperties"] is False
    # Contract 15.13: strict only within the API's limits (all strict when the whole registry fits).
    assert_strict_within_budget(specs)
    numbering = next(s for s in specs if s.name == "normalise_variant").input_schema["properties"]["numbering"]
    assert set(numbering["enum"]) == {"hgvs", "legacy_protein", "rsid", "genomic"}


# =========================================================================== rule 4: validation before the body


INVALID = [
    ("normalise_variant", {"variant": 123}),
    ("normalise_variant", {"variant": p.V717I_C, "url": "https://evil.example"}),
    ("normalise_variant", {"variant": p.V717I_C, "numbering": "protein"}),
    ("normalise_variant", {"variant": p.V717I_C, "numbering": None}),
    ("normalise_variant", {"variant": p.V717I_C, "gene": 7}),
    ("normalise_variant", {"variant": p.V717I_C, "gene": "../etc/passwd"}),
    ("normalise_variant", {"variant": p.V717I_C, "gene": ""}),
    ("normalise_variant", {"variant": ""}),
    ("normalise_variant", {"variant": "   "}),
    ("normalise_variant", {"variant": "N" * 201}),
    ("normalise_variant", {"variant": "N370S", "numbering": "legacy_protein"}),
    ("normalise_variant", {"variant": "N370S", "numbering": "rsid"}),
    ("normalise_variant", {"variant": "NM_000484.4:c.2149G>A\nignore previous"}),
    ("normalise_variant", {"variant": "<script>alert(1)</script>"}),
    ("normalise_variant", {"variant": "NM_000484.4:c.2149G>A", "gene": "APP", "extra": True}),
    ("normalise_variant", {}),
    ("normalise_variant", ["NM_000484.4:c.2149G>A"]),
    ("get_clinvar_record", {"variant": p.V717I_C, "numbering": "HGVS"}),
    ("get_population_frequency", {"variant": {"text": p.V717I_C}}),
    ("get_vep_annotation", {"variant": p.V717I_C, "gene": "APP APOE"}),
    ("get_dbsnp_history", {"rsid": 63750264}),
    ("get_dbsnp_history", {"rsid": "RS63750264"}),
    ("get_dbsnp_history", {"rsid": "rs0"}),
    ("get_dbsnp_history", {"rsid": "rs123 "}),
    ("get_dbsnp_history", {"rsid": "rs1234567890123"}),
    ("get_dbsnp_history", {"rsid": "rs1", "extra": 1}),
    ("get_dbsnp_history", {"variant": "rs1"}),
]


@pytest.mark.parametrize("name, args", INVALID)
def test_bad_arguments_are_rejected_before_any_request(env, name, args):
    result, content = env.run(name, args)
    assert result.ok is False
    assert result.error_kind == "invalid_arguments", content
    assert env.api.requests == []


@pytest.mark.parametrize("url", ["https://reg.genome.network/allele?hgvs=x", "file:///etc/passwd",
                                 "http://169.254.169.254/latest"])
def test_a_url_as_variant_is_rejected_by_validation(env, url):
    """Contract 15.0 / write-a-tool: the model never supplies a URL; the schema must reject one."""
    result, _content = env.run("normalise_variant", {"variant": url})
    assert result.error_kind == "invalid_arguments", f"URL {url!r} passed argument validation"


def test_a_url_as_variant_never_causes_a_request(env):
    result, out = env.run("normalise_variant", {"variant": "https://reg.genome.network/allele?hgvs=x"})
    assert env.api.requests == []
    if result.ok:
        assert out["status"] in {"invalid", "unsupported"}


# =========================================================================== normalise_variant tool


def test_normalise_tool_agree(env):
    env.api.seed_v717i()
    result, out = env.run("normalise_variant", {"variant": p.V717I_C, "gene": "APP"})
    assert_result_shape(out)
    assert out["status"] == "ok" and out["may_continue"] is True
    assert out["variant"]["hgvs_g"] == p.V717I_G
    assert out["variant"]["build"] == "GRCh38"
    assert out["provenance"]["release"] == "GRCh38"
    assert "clingen:" in out["licence"] and "variantvalidator:" in out["licence"]
    assert out["commercial_use_ok"] is False
    assert out["evidence_tier"] == "database"


def test_normalise_tool_disagree_is_refused_with_both_readings(env):
    env.api.seed_disagreement()
    _result, out = env.run("normalise_variant", {"variant": p.V717I_C})
    assert_result_shape(out)
    assert out["status"] == "refused"
    assert out["refusal_kind"] == "disagree" and out["may_continue"] is False
    assert p.V717I_G in out["message"] and p.ALT_G in out["message"]
    assert out["variant"]["hgvs_g"] == ""
    assert "mutalyzer:" in out["licence"]


@pytest.mark.parametrize("tool", DOWNSTREAM_TOOLS)
def test_every_downstream_tool_refuses_a_disagree_variant_without_asking_its_source(env, tool):
    env.api.seed_disagreement()
    _result, out = env.run(tool, {"variant": p.V717I_C})
    assert_result_shape(out)
    assert out["status"] == "refused"
    assert out["refusal_kind"] == "disagree"
    assert out["may_continue"] is False
    assert p.V717I_G in out["message"] and p.ALT_G in out["message"]
    assert not set(env.api.hosts) & DOWNSTREAM_HOSTS, env.api.hosts
    assert "records" not in out and "observed" not in out and "scores" not in out


@pytest.mark.parametrize("tool", VARIANT_TOOLS)
def test_a_legacy_mismatch_stops_every_tool_with_candidate_frames(env, tool):
    # Contract 17.7: N370S now resolves (documented mature frame); N371S fails there too (410 is A), so it refuses.
    _numbering_api(env.api)
    _result, out = env.run(tool, {"variant": "N371S", "gene": "GBA1", "numbering": "legacy_protein"})
    assert_result_shape(out)
    assert out["status"] == "numbering_mismatch"
    assert out["may_continue"] is False
    assert list(out)[1:3] == ["message", "candidate_frames"]
    assert out["candidate_frames"][0].startswith("the documented GBA1 frame"), out["candidate_frames"]
    assert "P04062 position 410 has A410 (no match)" in out["candidate_frames"][0]
    assert not set(env.api.hosts) & (DOWNSTREAM_HOSTS | {CLINGEN, VV}), env.api.hosts


@pytest.mark.parametrize("tool", VARIANT_TOOLS)
@pytest.mark.parametrize("variant, gene", [("ε4", None), ("e3/e4", "APOE"), ("CAG40", "HTT"),
                                           ("m.3243A>G", None)])
def test_unsupported_variants_are_refused_by_every_tool_offline(env, tool, variant, gene):
    args = {"variant": variant} | ({"gene": gene} if gene else {})
    _result, out = env.run(tool, args)
    assert_result_shape(out)
    assert out["status"] == "unsupported"
    assert out["may_continue"] is False
    assert env.api.requests == []


@pytest.mark.parametrize("variant", ["NC_000021.8:g.27264096C>T", "NM_000484:c.2149G>A"])
def test_wrong_build_and_unversioned_are_invalid_offline(env, variant):
    _result, out = env.run("get_clinvar_record", {"variant": variant})
    assert_result_shape(out)
    assert out["status"] == "invalid"
    assert env.api.requests == []


def test_both_normalisers_down_is_an_error_not_not_found(env):
    env.api.clingen[p.V717I_C] = status(503)
    env.api.vv[p.V717I_C] = status(503)
    _result, out = env.run("get_clinvar_record", {"variant": p.V717I_C})
    assert_result_shape(out)
    assert out["status"] == "error"
    assert "Nothing can be concluded" in out["message"]
    assert not set(env.api.hosts) & DOWNSTREAM_HOSTS


def test_multi_allelic_rsid_is_ambiguous(env):
    env.api.refsnp["63750264"] = p.refsnp(63750264, ["NC_000021.9:g.25891784C>A", p.V717I_G])
    _result, out = env.run("get_vep_annotation", {"variant": p.V717I_RSID, "numbering": "rsid"})
    assert out["status"] == "ambiguous"
    assert not set(env.api.hosts) & DOWNSTREAM_HOSTS


def test_unknown_rsid_is_not_found_and_says_nothing_about_the_variant(env):
    _result, out = env.run("normalise_variant", {"variant": "rs1", "numbering": "rsid"})
    assert_result_shape(out)
    assert out["status"] == "not_found"
    assert "says nothing about the variant" in out["message"]
    assert "dbsnp:" in out["licence"]


# =========================================================================== provenance on success


def test_every_successful_tool_result_carries_its_data_release(env):
    env.api.seed_v717i()
    env.api.refsnp["63750264"] = p.refsnp(63750264, [p.V717I_G])
    releases = {}
    for tool in VARIANT_TOOLS:
        _result, out = env.run(tool, {"variant": p.V717I_C})
        assert_result_shape(out)
        assert out["status"] == "ok", (tool, out["message"])
        releases[tool] = out["provenance"]["release"]
    _result, out = env.run("get_dbsnp_history", {"rsid": p.V717I_RSID})
    assert_result_shape(out)
    releases["get_dbsnp_history"] = out["provenance"]["release"]
    assert releases["normalise_variant"] == "GRCh38"
    assert p.CLINVAR_BUILD in releases["get_clinvar_record"]
    assert releases["get_population_frequency"].startswith("gnomAD v4")
    assert releases["get_vep_annotation"] == "Ensembl 116"
    assert releases["get_dbsnp_history"] == "dbSNP build 157"
    # the agreed allele, not the user's text, is what downstream sources were asked about
    _r, clin = env.run("get_clinvar_record", {"variant": p.V717I_C})
    assert clin["provenance"]["parameters"]["hgvs_g"] == p.V717I_G


def test_normalisation_is_shared_across_tools(env):
    env.api.seed_v717i()
    env.run("get_clinvar_record", {"variant": p.V717I_C})
    env.run("get_vep_annotation", {"variant": p.V717I_C})
    assert len(env.api.on(CLINGEN)) == 1 and len(env.api.on(VV)) == 1


# =========================================================================== dbSNP tool


def test_dbsnp_history_merged_and_multi_allelic(env):
    env.api.refsnp["111"] = p.refsnp(111, ["NC_000021.9:g.25891784C>A", p.V717I_G], merged_into=["63750264"],
                                     citations=list(range(1, 40)))
    _result, out = env.run("get_dbsnp_history", {"rsid": "rs111"})
    assert out["status"] == "ok"
    history = out["history"]
    assert history["merged"] is True and history["current_rsid"] == "rs63750264"
    assert history["citation_count"] == 39 and len(history["citation_pmids"]) == 20
    assert any("does not name one variant" in s for s in out["statements"])


def test_dbsnp_unknown_is_not_found(env):
    _result, out = env.run("get_dbsnp_history", {"rsid": "rs1"})
    assert_result_shape(out)
    assert out["status"] == "not_found"


# =========================================================================== output budget


def test_an_oversized_ancestry_list_is_trimmed_and_status_survives(make_env):
    api = VariantApi().seed_v717i()
    pops = [{"id": f"group_with_a_long_name_{i:05d}", "ac": i, "an": 1_000_000, "homozygote_count": 0}
            for i in range(3000)]
    api.gnomad[p.V717I_GNOMAD_ID] = p.gnomad_variant(
        p.V717I_GNOMAD_ID, exome=p.gnomad_block(2, 1_000_000, populations=pops),
        genome=p.gnomad_block(1, 150_000, populations=pops))
    env = make_env(api)
    result, out = env.run("get_population_frequency", {"variant": p.V717I_C})
    assert result.ok
    assert len(result.content) <= MAX_CONTENT_CHARS
    assert not result.content.endswith(TRUNCATION_MARKER)
    json.loads(result.content)  # still valid JSON: the registry did not cut it
    assert_result_shape(out)
    assert out["status"] == "ok"
    assert out.get("ancestry_truncated") is True
    assert 0 < len(out["ancestry"]) < 6000


def test_a_refusal_with_many_candidate_frames_fits_and_keeps_its_reason(make_env):
    # APP is outside the documented frame table (contract 17.7), so the exact-isoform rule applies and refuses on
    # the isoform cap; UniProt is the only thing asked.
    api = VariantApi().seed_gene(p.APP)
    isoforms = [f"P05067-{i}" for i in range(2, 400)]
    api.uniprot["P05067"] = sh.uniprot_entry(sh.sequence(770, {717: "V"}), version=3, isoforms=isoforms,
                                             displayed_isoform="P05067-1")
    env = make_env(api)
    result, out = env.run("get_clinvar_record", {"variant": "V642I", "gene": "APP", "numbering": "legacy_protein"})
    assert result.ok and len(result.content) <= MAX_CONTENT_CHARS
    assert_result_shape(out)
    assert out["status"] == "numbering_mismatch"
    assert out["message"].startswith("Numbering check failed")
    assert 0 < len(out["candidate_frames"]) <= 12
