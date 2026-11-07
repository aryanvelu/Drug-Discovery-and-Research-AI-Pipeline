"""Regression tests for the wave 5b review fixes in `map_variant_to_isoforms` and agent 8 (commit 24962bb).

Covered: `version_differs` on a row only when it is true; no `dominant_hit` across a version change (None, flagged,
with a note) and such a tissue counted in both n_tissues_dominant_unmatched and n_tissues_dominant_version_differs;
an unversioned GTEx id "cannot be compared"; the version sentence in the message only when the count is > 0; all 54
GTEx tissues with a version-changed dominant isoform still fit the output budget; transcripts_hit_truncated at
60 / 61 hits; n_other_genes_at_position and n_vep_only_transcripts counted beyond the 20 listed; agent 8's
SearchFailures keeps the error type only.

Everything runs through the real code over httpx.MockTransport; the normaliser is a fake. No network, no LLM.
"""
from __future__ import annotations

import json
from typing import Any

import pytest

from bioagents.agents import transcript_analyst as ta
from bioagents.llm.errors import LLMAuthError, LLMRateLimitError
from bioagents.tools import ToolContext
from bioagents.tools.registry import MAX_CONTENT_CHARS, TRUNCATION_MARKER
from bioagents.transcripts import tools as tools_module
from bioagents.transcripts.isoforms import isoform_usage
from bioagents.transcripts.variant_isoforms import IsoformHit, map_variant, versions_differ
from tests.transcripts.helpers import Router, json_response, t1
from tests.transcripts.piece59_helpers import (
    GENCODE,
    GENE,
    GTEX_TX,
    build_registry,
    csq,
    gtex_ref,
    transcript_medians,
    vep_payload,
)
from tests.transcripts.test_variant_isoforms import (
    ARGS,
    GTEX_A,
    GTEX_A_OLD,
    GTEX_B,
    GTEX_B_OLD,
    GTEX_X,
    MAP,
    FakeNormaliser,
    consequences,
    gene_transcripts,
    listed_transcripts,
    map_routes,
)

A_CURRENT = "ENST00000000001.3"
B_CURRENT = "ENST00000000021.2"


@pytest.fixture
def ctx() -> ToolContext:
    return ToolContext(run_id="run-5b-review")


@pytest.fixture
def build(make_client, make_identity_client, background_dir, monkeypatch):
    variant_client, _ = make_client(Router({}))

    def _build(*, transcripts=None, routes=None):
        monkeypatch.setattr(tools_module, "normalise_variant", FakeNormaliser())
        registry, _, _ = build_registry(
            make_client, make_identity_client, background_dir,
            transcripts=transcripts if transcripts is not None else gene_transcripts(),
            routes=routes if routes is not None else map_routes(), variant_http=variant_client,
        )
        return registry

    return _build


def run_map(registry, ctx, **overrides) -> Any:
    result = registry.execute(MAP, {**ARGS, **overrides}, ctx)
    assert result.ok is True, result.content
    return result


def usage_from(make_client, table: dict[str, dict[str, float]]) -> Any:
    client, _ = make_client(Router({GTEX_TX: transcript_medians(table)}))
    return isoform_usage(client, GENCODE, "gtex_v10")


def tissue_table(a: str, b: str) -> dict[str, dict[str, float]]:
    return {"Brain_Cortex": {a: 30.0, b: 10.0, GTEX_X: 10.0}, "Liver": {a: 2.0, b: 8.0, GTEX_X: 0.0}}


# ------------------------------------------------------------------------------ versions_differ (pure)


@pytest.mark.parametrize("current, gtex, expected", [
    ("ENST1.3", "ENST1.3", False),
    ("ENST1.3", "ENST1.2", True),
    ("ENST1.3", "ENST1", None),      # GTEx id without a version: cannot be compared
    ("ENST1", "ENST1.2", None),      # current id without a version
    ("ENST1.3", None, None),         # GTEx does not list it
    ("ENST1.3", "ENST1.", None),     # empty version part
])
def test_versions_differ_is_none_when_either_version_is_unknown(current, gtex, expected):
    assert versions_differ(current, gtex) is expected


# ------------------------------------------------------------------------------ version_differs on a row


def _hit(**kw: Any) -> IsoformHit:
    values: dict[str, Any] = dict(transcript_id=A_CURRENT, biotype="protein_coding", is_mane_select=False,
                                  is_canonical=False, reported_by_vep=True, hit=False, location="intron",
                                  intron="4/8")
    values.update(kw)
    return IsoformHit(**values)


@pytest.mark.parametrize("flag, shown", [(True, True), (False, False), (None, False)])
def test_isoform_row_carries_version_differs_only_when_true(flag, shown):
    row = tools_module._isoform_row(_hit(gtex_transcript_id=GTEX_A_OLD, version_differs=flag))
    assert ("version_differs" in row) is shown
    if shown:
        assert row["version_differs"] is True


def test_isoform_line_names_the_gtex_version_only_when_it_differs():
    assert "(GTEx version ENST00000000001.2 differs)" in tools_module._isoform_line(
        _hit(gtex_transcript_id=GTEX_A_OLD, version_differs=True))
    assert "GTEx version" not in tools_module._isoform_line(_hit(gtex_transcript_id=GTEX_A, version_differs=False))
    assert "GTEx version" not in tools_module._isoform_line(_hit())


def test_tool_rows_flag_only_the_transcripts_whose_version_changed(build, ctx):
    table = {"Brain_Cortex": {GTEX_A: 30.0, GTEX_B_OLD: 10.0}, "Liver": {GTEX_A: 2.0, GTEX_B_OLD: 8.0}}
    data = run_map(build(routes=map_routes(gtex_tx=transcript_medians(table))), ctx).data
    rows = {r["transcript_id"]: r for r in data["isoforms"]}
    assert "version_differs" not in rows[A_CURRENT]  # same version: no key at all
    assert rows[B_CURRENT]["version_differs"] is True
    assert all("version_differs" not in r for r in data["isoforms"] if "gtex_transcript_id" not in r)
    # map_routes answers GTEx reference/exon with `data: []`: nothing compared, nothing bridged (contract 17.8)
    assert data["gtex_exon_models"]["status"] == "not_found"
    assert "exon_model_identical" not in rows[B_CURRENT] and "variant_exon_identical" not in rows[B_CURRENT]


# ------------------------------------------------------------------------------ dominant isoform across a version change


def test_dominant_hit_is_none_across_a_version_change_with_a_note(make_client):
    mapping = map_variant({"transcript_consequences": consequences()}, listed_transcripts(), GENE,
                          usage_from(make_client, tissue_table(GTEX_A_OLD, GTEX_B)))
    cortex, liver = mapping.tissues
    assert (cortex.dominant, cortex.dominant_hit, cortex.dominant_version_differs) == (GTEX_A_OLD, None, True)
    assert cortex.note == (f"The versions differ: GTEx measured {GTEX_A_OLD}, Ensembl now serves {A_CURRENT}. The exon "
                           "model may differ, so whether the variant falls in the isoform GTEx measured is not stated.")
    # Liver's dominant isoform (B) has the same version: hit / not hit is stated as before
    assert (liver.dominant, liver.dominant_hit, liver.dominant_version_differs, liver.note) == (GTEX_B, False, False,
                                                                                               None)
    summary = tools_module._tissue_summary(mapping)
    assert summary["n_tissues_dominant_unmatched"] == 1 and summary["n_tissues_dominant_version_differs"] == 1
    assert summary["tissues_dominant_unmatched"] == ["Brain_Cortex"]
    assert summary["tissues_dominant_version_differs"] == ["Brain_Cortex"]
    assert summary["n_tissues_dominant_hit"] == 0 and summary["n_tissues_dominant_not_hit"] == 1


def test_an_unversioned_gtex_dominant_id_cannot_be_compared(make_client):
    unversioned = "ENST00000000001"
    mapping = map_variant({"transcript_consequences": consequences()}, listed_transcripts(), GENE,
                          usage_from(make_client, tissue_table(unversioned, GTEX_B)))
    cortex = mapping.tissues[0]
    assert cortex.dominant == unversioned
    assert (cortex.dominant_hit, cortex.dominant_version_differs) == (None, None)
    assert cortex.note is not None and "cannot be compared" in cortex.note and A_CURRENT in cortex.note
    summary = tools_module._tissue_summary(mapping)
    assert summary["n_tissues_dominant_unmatched"] == 1 and summary["n_tissues_dominant_version_differs"] == 0
    note = tools_module._tissue_version_note(mapping)
    assert note == "In 1 tissues the dominant isoform's versions cannot be compared, so dominant_hit is null there."


def test_the_message_names_the_version_change_only_when_the_count_is_positive(build, ctx):
    same = run_map(build(routes=map_routes(gtex_tx=transcript_medians(tissue_table(GTEX_A, GTEX_B)))), ctx).data
    assert same["tissue_summary"]["n_tissues_dominant_version_differs"] == 0
    assert "versions differ" not in same["message"] and same["tissue_version_note"] is None
    changed = run_map(build(routes=map_routes(gtex_tx=transcript_medians(tissue_table(GTEX_A_OLD, GTEX_B)))),
                      ctx).data
    assert changed["tissue_summary"]["n_tissues_dominant_version_differs"] == 1
    assert ("For 1 tissues the versions differ between the dominant isoform GTEx measured and the one Ensembl "
            "serves now, so no hit is stated for them.") in changed["message"]
    assert "0 of 2 tissues" in changed["message"]  # Brain_Cortex is no longer counted as a hit
    assert same["gtex_exon_models"]["status"] == "not_needed"
    assert changed["gtex_exon_models"]["status"] == "not_found"
    assert "identical at the variant" not in changed["message"]


def test_an_unversioned_dominant_adds_no_version_sentence_to_the_message(build, ctx):
    data = run_map(build(routes=map_routes(gtex_tx=transcript_medians(tissue_table("ENST00000000001", GTEX_B)))),
                   ctx).data
    assert data["tissue_summary"]["n_tissues_dominant_version_differs"] == 0
    assert "versions differ" not in data["message"]
    assert "cannot be compared" in data["tissue_version_note"]


def test_54_tissues_with_every_dominant_version_changed_still_fit_the_budget(build, ctx):
    many = [t1(stable_id=f"ENST{100 + i:011d}", version=1, is_canonical=0) for i in range(150)]
    gtex_listed = [f"ENST{100 + i:011d}.1" for i in range(40)]
    tissues = [f"Brain_Region_Number_{i:02d}" if i < 13 else f"Peripheral_Tissue_Number_{i:02d}" for i in range(54)]
    # A (Ensembl .3) is dominant everywhere, measured by GTEx at .2
    table = {tissue: {GTEX_A_OLD: 50.0 + i, **{g: 1.0 + (k % 7) for k, g in enumerate(gtex_listed)}}
             for i, tissue in enumerate(tissues)}
    vep_rows = [csq("ENST00000000001", ["missense_variant"], exon="5/9", hgvsc="ENST00000000001.3:c.902C>T",
                    hgvsp="ENSP1.1:p.Pro301Leu")]
    for i in range(150):
        stable = f"ENST{100 + i:011d}"
        vep_rows.append(csq(stable, ["missense_variant"], exon="5/9", hgvsc=f"{stable}.1:c.{900 + i}C>T",
                            hgvsp=f"ENSP{100 + i:011d}.1:p.Pro{300 + i}Leu") if i % 3 == 0
                        else csq(stable, ["intron_variant"], intron="4/8"))
    routes = map_routes(vep=json_response(vep_payload(vep_rows)), gtex_tx=transcript_medians(table))
    result = run_map(build(transcripts=[t1(), *many], routes=routes), ctx, max_isoforms=200)
    assert len(result.content) <= MAX_CONTENT_CHARS and TRUNCATION_MARKER not in result.content
    data = json.loads(result.content)
    assert data["status"] == "ok" and len(data["tissue_usage"]) == 54 and "tissue_usage_truncated" not in data
    assert all(row["dominant_hit"] is None and row["dominant_version_differs"] is True for row in data["tissue_usage"])
    summary = data["tissue_summary"]
    assert summary["n_tissues_dominant_version_differs"] == 54 and summary["n_tissues_dominant_unmatched"] == 54
    assert "tissues_dominant_version_differs" not in summary  # more than 20: counted, listed per row
    assert "54 tissues" in data["tissue_version_note"] and GTEX_A_OLD in data["tissue_version_note"]
    assert "For 54 tissues the versions differ" in data["message"]
    assert data["n_hit"] == 51 and len(data["transcripts_hit"]) == 51
    assert data["gtex_exon_models"]["status"] == "not_found"
    assert "no hit is stated across a version change" in data["gtex_exon_models"]["message"]


# ------------------------------------------------------------------------------ counts beyond the listed caps


def _hits_world(n_hits: int) -> tuple[list[Any], dict[str, Any]]:
    """t1 plus n_hits-1 other transcripts, all hit by a missense row; GTEx does not list the gene."""
    others = [t1(stable_id=f"ENST{500 + i:011d}", version=1, is_canonical=0) for i in range(n_hits - 1)]
    rows = [csq("ENST00000000001", ["missense_variant"], exon="5/9", hgvsc="ENST00000000001.3:c.902C>T",
                hgvsp="ENSP1.1:p.Pro301Leu")]
    rows += [csq(t.stable_id, ["missense_variant"], exon="5/9", hgvsc=f"{t.versioned}:c.902C>T",
                 hgvsp=f"ENSP{500 + i:011d}.1:p.Pro301Leu") for i, t in enumerate(others)]
    return [t1(), *others], map_routes(vep=json_response(vep_payload(rows)), ref=gtex_ref(None))


@pytest.mark.parametrize("n_hits, truncated", [(60, False), (61, True)])
def test_transcripts_hit_is_cut_at_60_and_says_so(build, ctx, n_hits, truncated):
    transcripts, routes = _hits_world(n_hits)
    data = run_map(build(transcripts=transcripts, routes=routes), ctx, max_isoforms=200).data
    assert data["n_hit"] == n_hits
    assert len(data["transcripts_hit"]) == min(n_hits, tools_module.MAX_TRANSCRIPTS_HIT) == min(n_hits, 60)
    assert data["transcripts_hit_truncated"] is truncated


def test_other_genes_and_vep_only_transcripts_are_counted_beyond_the_20_listed(build, ctx):
    rows = list(consequences())
    rows += [csq(f"ENST{700 + i:011d}", ["intron_variant"], gene_id=f"ENSG{700 + i:011d}",
                 gene_symbol=f"OTHERGENE{i:02d}", intron="1/2") for i in range(24)]  # + TST1-AS1 = 25
    rows += [csq(f"ENST{800 + i:011d}", ["missense_variant"], exon="4/8", hgvsc=f"ENST{800 + i:011d}.1:c.700C>T",
                 biotype="protein_coding") for i in range(24)]  # + ENST00000000099 = 25
    data = run_map(build(routes=map_routes(vep=json_response(vep_payload(rows)))), ctx, max_isoforms=200).data
    assert data["n_other_genes_at_position"] == 25 and len(data["other_genes_at_position"]) == 20
    assert data["n_vep_only_transcripts"] == 25 and len(data["vep_only_transcripts"]) == 20


def test_counts_equal_the_lists_when_under_the_cap(build, ctx):
    data = run_map(build(), ctx).data
    assert data["n_other_genes_at_position"] == len(data["other_genes_at_position"]) == 1
    assert data["n_vep_only_transcripts"] == len(data["vep_only_transcripts"]) == 1
    assert data["transcripts_hit_truncated"] is False


# ------------------------------------------------------------------------------ agent 8: SearchFailures


def test_search_failures_keep_the_error_type_only():
    failures = ta.SearchFailures()
    failures.record(LLMAuthError("OpenAI credits are exhausted (insufficient_quota) sk-proj-SECRET"))
    failures.record(LLMRateLimitError("embedding rate limit, retry in 30 s"))
    failures.record(ValueError(""))
    assert failures.reasons() == ["LLMAuthError", "LLMRateLimitError", "ValueError"]
    joined = " ".join(failures.reasons())
    for text in ("insufficient_quota", "sk-proj", "SECRET", "credits", "retry", "30"):
        assert text not in joined
