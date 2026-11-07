"""Adversarial tests for piece 5.14, part 2: the gene profile's masking, gaps and within-tissue number check.

Read against contract 17.8 piece 5.14 item 2 ("when an external label trips a guard and a GTEx or CELLxGENE fact is
dropped, the profile records a gap naming the source and the reason"), 17.4 (the profile, the guarded narrative,
findings database tier only), 17.6 (rounded numbers) and 18.32 (every wording guard needs an accepted twin).

Gathering runs through the real `ToolRegistry`/`StepLogger` with stubbed tool factories (gene_profile_helpers);
narrative checks go through the real `submit_report` tool. No network, no database, no API key, no real LLM.
"""
from __future__ import annotations

import copy
from typing import Any

import pytest

from bioagents.agents import gene_profile as gp
from bioagents.variants.models import banned_words
from tests.agents.gene_profile_helpers import (
    APOE,
    HGNC,
    World,
    atlas_ok,
    atlas_rows,
    failures_of,
    gtex_ok,
    gtex_rows,
    run_profile,
    stmt,
)

BRAIN, LUNG, LIVER = "UBERON:0000955", "UBERON:0002048", "UBERON:0002107"
BANNED_LABEL_CELL = "benign tumour-associated astrocyte"
BANNED_LABEL_GTEX = "Liver (validated sample set)"


def wrow(cid: str, name: str, frac: float, n: int, total: int) -> dict[str, Any]:
    return {"cell_type_id": cid, "cell_type_label": name, "label_resolved": True, "frac_expressing": frac,
            "api_pc": frac, "denominator_mismatch": False, "n_expressing": n, "n_cells": total}


def within_entries() -> list[dict[str, Any]]:
    return [
        {"tissue_id": BRAIN, "tissue_label": "brain", "tissue_rank": 1, "status": "ok",
         "cell_types": [wrow("CL:0000129", "microglial cell", 0.6, 3000, 5000),
                        wrow("CL:0000540", "neuron", 0.25, 500, 2000)],
         "n_ranked_in_tissue": 4, "n_rollup_only_dropped": 0, "n_not_shown": 2,
         "note": "2 more ranked cell type row(s) of this tissue not shown (limit 3)"},
        {"tissue_id": LUNG, "tissue_label": "lung", "tissue_rank": 2, "status": "ok",
         "cell_types": [wrow("CL:0000235", "macrophage", 0.3, 600, 2000),
                        wrow("CL:0000084", "T cell", 0.2, 200, 1000)],
         "n_ranked_in_tissue": 7, "n_rollup_only_dropped": 0, "n_not_shown": 5,
         "note": "5 more ranked cell type row(s) of this tissue not shown (limit 3)"},
        {"tissue_id": LIVER, "tissue_label": "liver", "tissue_rank": 3, "status": "ok",
         "cell_types": [wrow("CL:0000182", "hepatocyte", 0.55, 5500, 10000),
                        wrow("CL:0000235", "macrophage", 0.1, 300, 3000)],
         "n_ranked_in_tissue": 2, "n_rollup_only_dropped": 0, "n_not_shown": 0, "note": ""},
    ]


def atlas_with_within(entries: list[dict[str, Any]] | None = None, rows: list[dict[str, Any]] | None = None,
                      **extra: Any) -> dict[str, Any]:
    out = atlas_ok(rows)
    out["within_tissue"] = within_entries() if entries is None else entries
    out.update(extra)
    return out


def masked_gaps(profile: gp.GeneProfile) -> list[str]:
    return [g for g in profile.gaps if "may not repeat" in g and "show it as" in g]


def all_text(profile: gp.GeneProfile) -> list[str]:
    return list(profile.summary_lines) + [f.statement for f in profile.findings] + list(profile.gaps)


# ============================================================================== masked_label and LabelGuard


@pytest.mark.parametrize("label, expected", [
    (BANNED_LABEL_CELL, "[...] tumour-associated astrocyte"),
    (BANNED_LABEL_GTEX, "Liver ([...] sample set)"),
    ("BENIGN Validated cell", "[...] [...] cell"),
    ("non-pathogenic-state microglia", "non-[...]-state microglia"),
    ("proven, confirmed, established set", "[...], [...], [...] set"),
])
def test_masked_label_replaces_every_banned_word_and_reports_it(label, expected):
    text, masked = gp.masked_label(label)
    assert text == expected
    assert masked is True
    assert banned_words(text) == []


@pytest.mark.parametrize("label", [
    "astrocyte", "Liver", "Brain - Cortex",
    # accepted twins (18.32): the same letters, not the banned words
    "provenance-tracked astrocyte", "unconfirmed-lineage microglia", "invalidated-donor liver", "proofreading cell",
])
def test_a_clean_label_is_unchanged_and_not_masked(label):
    assert banned_words(label) == [], "twin is not clean; fix the test"
    assert gp.masked_label(label) == (label, False)


def test_label_guard_records_one_gap_per_masked_item_and_none_for_clean_ones():
    guard = gp.LabelGuard()
    assert guard.label("CELLxGENE Gene Expression", "cell type CL:1 in tissue UBERON:1", "astrocyte") == "astrocyte"
    assert guard.gaps == []
    for _ in range(3):
        out = guard.label("CELLxGENE Gene Expression", "cell type CL:1 in tissue UBERON:1", BANNED_LABEL_CELL)
    assert out == "[...] tumour-associated astrocyte"
    assert len(guard.gaps) == 1
    gap = guard.gaps[0]
    assert gap.startswith("CELLxGENE Gene Expression: cell type CL:1 in tissue UBERON:1")
    assert banned_words(gap) == [] and "benign" not in gap.lower()


def test_label_guard_dropped_names_source_item_and_reason():
    guard = gp.LabelGuard()
    guard.dropped("GTEx tissue ranking", "the finding for X", "some reason")
    guard.dropped("GTEx tissue ranking", "the finding for X", "some reason")
    assert guard.gaps == ["GTEx tissue ranking: the finding for X was left out: some reason"]


# ============================================================================== masking through a full run


@pytest.fixture
def masked_run(monkeypatch, tmp_path):
    world = World()
    rows = atlas_rows()
    rows[0]["cell_type_label"] = BANNED_LABEL_CELL
    world.atlas = atlas_ok(rows)
    gtex = gtex_rows()
    gtex[0]["tissue"] = BANNED_LABEL_GTEX
    world.gtex = gtex_ok(gtex)
    return run_profile(monkeypatch, tmp_path, world)


def test_masked_labels_appear_as_mask_in_summary_and_findings(masked_run):
    p = masked_run.profile
    assert gp.WITHHELD not in p.summary_lines
    assert any("'[...] tumour-associated astrocyte'" in line for line in p.summary_lines)
    assert any("Liver ([...] sample set)" in line for line in p.summary_lines)
    cell = [f for f in p.findings if f.payload.get("cell_type_id") == "CL:0000127"]
    assert len(cell) == 1 and "'[...] tumour-associated astrocyte'" in cell[0].statement
    liver = [f for f in p.findings if f.payload.get("subkind") == "gtex_median_tpm"
             and f.payload.get("tissue") == BANNED_LABEL_GTEX]
    assert len(liver) == 1 and "Liver ([...] sample set): 3015.42 TPM" in liver[0].statement


def test_no_banned_word_reaches_any_summary_line_finding_statement_or_gap(masked_run):
    for text in all_text(masked_run.profile):
        assert banned_words(text) == [], text
        assert "benign" not in text.lower() and "validated" not in text.lower(), text


def test_payload_and_section_data_keep_the_sources_label(masked_run):
    p = masked_run.profile
    cell = next(f for f in p.findings if f.payload.get("cell_type_id") == "CL:0000127")
    assert cell.payload["cell_type_label"] == BANNED_LABEL_CELL
    assert p.sections.body_expression.data["top_cell_types"][0]["cell_type_label"] == BANNED_LABEL_CELL
    assert p.sections.tissue_ranking.data["tissues"][0]["tissue"] == BANNED_LABEL_GTEX


def test_every_masked_label_is_one_gap_naming_source_and_item(masked_run):
    gaps = masked_gaps(masked_run.profile)
    atlas = [g for g in gaps if g.startswith("CELLxGENE Gene Expression:")]
    gtex = [g for g in gaps if g.startswith("GTEx tissue ranking:")]
    assert len(atlas) == 1 and len(gtex) == 1, gaps
    assert "CL:0000127" in atlas[0] and BRAIN in atlas[0]
    assert "[...] tumour-associated astrocyte" in atlas[0]
    assert "Liver ([...] sample set)" in gtex[0]
    assert len(masked_run.profile.gaps) == len(set(masked_run.profile.gaps))  # never recorded twice


def test_all_five_atlas_findings_are_kept_when_a_label_is_masked(masked_run):
    atlas = [f for f in masked_run.profile.findings if f.payload.get("subkind") == "cellxgene_fraction_expressing"]
    gtex = [f for f in masked_run.profile.findings if f.payload.get("subkind") == "gtex_median_tpm"]
    assert len(atlas) == gp.TOP_FINDINGS == 5
    assert len(gtex) == 5


def test_the_gap_count_line_matches_the_gaps_recorded(masked_run):
    p = masked_run.profile
    assert f"{len(p.gaps)} gap(s) recorded; see gaps." in p.summary_lines


def test_summary_is_idempotent_after_the_run(masked_run):
    p = masked_run.profile
    lines, new = gp.summary_lines_and_gaps(p)
    assert lines == p.summary_lines and new == []
    assert gp.summary_lines_for(p) == p.summary_lines


def test_a_clean_profile_records_no_masking_gap(monkeypatch, tmp_path):
    p = run_profile(monkeypatch, tmp_path).profile
    assert masked_gaps(p) == []
    assert not any("was left out" in g for g in p.gaps)


def test_accepted_twin_labels_are_shown_verbatim_with_no_gap(monkeypatch, tmp_path):
    world = World()
    rows = atlas_rows()
    rows[0]["cell_type_label"] = "unconfirmed-lineage astrocyte"
    world.atlas = atlas_ok(rows)
    gtex = gtex_rows()
    gtex[0]["tissue"] = "Liver (provenance-tracked set)"
    world.gtex = gtex_ok(gtex)
    p = run_profile(monkeypatch, tmp_path, world).profile
    assert any("'unconfirmed-lineage astrocyte'" in line for line in p.summary_lines)
    assert any("Liver (provenance-tracked set)" in line for line in p.summary_lines)
    assert masked_gaps(p) == []


def test_a_banned_tissue_label_in_the_cellxgene_top_tissues_is_masked_with_a_gap(monkeypatch, tmp_path):
    world = World()
    out = atlas_ok()
    out["top_tissues"][1] = {"tissue_id": LIVER, "tissue_label": "liver (proven donors)", "frac_expressing": 0.3921}
    world.atlas = out
    p = run_profile(monkeypatch, tmp_path, world).profile
    line = next(x for x in p.summary_lines if x.startswith("Fraction of all sampled cells"))
    assert "liver ([...] donors) 39.2%" in line
    gaps = [g for g in masked_gaps(p) if LIVER in g]
    assert len(gaps) == 1 and "proven" not in gaps[0]


def test_findings_for_profile_appends_gaps_only_when_a_list_is_given(masked_run):
    p = masked_run.profile
    found = gp.findings_for_profile(APOE, "r", p.sections, [])
    assert len([f for f in found if f.payload.get("subkind") == "cellxgene_fraction_expressing"]) == 5
    gaps: list[str] = []
    gp.findings_for_profile(APOE, "r", p.sections, [], gaps=gaps)
    gp.findings_for_profile(APOE, "r", p.sections, [], gaps=gaps)  # called twice: no duplicates
    assert len(gaps) == 2 and len(set(gaps)) == 2


# ============================================================================== still-withheld lines and dropped findings


@pytest.fixture
def banned_snapshot_run(monkeypatch, tmp_path):
    """The snapshot id (not a label, so never masked) carries a banned word."""
    world = World()
    out = atlas_ok()
    out["snapshot_id"] = "validated-1730851200"
    world.atlas = out
    return run_profile(monkeypatch, tmp_path, world)


def test_a_line_still_carrying_a_banned_word_is_withheld_and_recorded(banned_snapshot_run):
    p = banned_snapshot_run.profile
    assert gp.WITHHELD in p.summary_lines
    gap = [g for g in p.gaps if g.startswith("CELLxGENE Gene Expression: a summary line was left out")]
    assert len(gap) == 1, p.gaps
    assert "validated" not in gap[0]


def test_a_finding_still_carrying_a_banned_word_is_dropped_and_each_drop_is_a_gap(banned_snapshot_run):
    p = banned_snapshot_run.profile
    assert not [f for f in p.findings if f.payload.get("subkind") == "cellxgene_fraction_expressing"]
    dropped = [g for g in p.gaps if g.startswith("CELLxGENE Gene Expression: the finding for")]
    assert len(dropped) == 5
    for row in atlas_rows()[:5]:
        assert any(row["cell_type_id"] in g and row["tissue_id"] in g for g in dropped), row
    for g in p.gaps:
        assert banned_words(g) == [], g
    assert len([f for f in p.findings if f.payload.get("subkind") == "gtex_median_tpm"]) == 5  # GTEx untouched


def test_a_label_shaped_like_an_attributed_clinvar_quote_is_not_let_through(monkeypatch, tmp_path):
    """An external cell-type label must not borrow the ClinVar-quote exemption: the label is CELLxGENE's text."""
    world = World()
    rows = atlas_rows()
    rows[0]["cell_type_label"] = 'ClinVar classification: "Pathogenic"'
    world.atlas = atlas_ok(rows)
    p = run_profile(monkeypatch, tmp_path, world, variants=()).profile
    for text in list(p.summary_lines) + [f.statement for f in p.findings]:
        assert "pathogenic" not in text.lower(), text


# ============================================================================== within-tissue lines


@pytest.fixture
def within_run(monkeypatch, tmp_path):
    world = World()
    world.atlas = atlas_with_within()
    return run_profile(monkeypatch, tmp_path, world)


def test_within_tissue_lines_list_each_tissue_with_rows_and_counts(within_run):
    lines = [x for x in within_run.profile.summary_lines if x.startswith("Within ")]
    assert len(lines) == 3
    assert lines[0].startswith("Within brain,")
    assert "'microglial cell' 60.0% (3,000 of 5,000 cells)" in lines[0]
    assert "2 more ranked cell type(s) not shown" in lines[0]
    assert "'macrophage' 30.0% (600 of 2,000 cells)" in lines[1]
    assert "not shown" not in lines[2]


def test_a_not_checked_entry_says_why_and_never_not_expressed(monkeypatch, tmp_path):
    entries = within_entries()
    entries[2] = {"tissue_id": LIVER, "tissue_label": "liver", "tissue_rank": 3, "status": "not_checked",
                  "cell_types": [], "n_ranked_in_tissue": 2, "n_rollup_only_dropped": 0, "n_not_shown": 2,
                  "note": "not listed: the annotation check is limited to 15 tissues per call and this tissue was "
                          "not reached; unchecked rows are never listed"}
    world = World()
    world.atlas = atlas_with_within(entries)
    p = run_profile(monkeypatch, tmp_path, world).profile
    line = next(x for x in p.summary_lines if x.startswith("Within liver"))
    assert "no cell type is listed" in line and "annotation check is limited" in line
    assert "not expressed" not in line


def test_a_banned_word_in_a_within_tissue_label_is_masked_with_one_gap(monkeypatch, tmp_path):
    entries = within_entries()
    entries[0]["cell_types"][0]["cell_type_label"] = "benign-appearing microglial cell"
    entries[1]["tissue_label"] = "lung (validated)"
    world = World()
    world.atlas = atlas_with_within(entries)
    p = run_profile(monkeypatch, tmp_path, world).profile
    assert any("'[...]-appearing microglial cell'" in x for x in p.summary_lines)
    assert any(x.startswith("Within lung ([...]),") for x in p.summary_lines)
    for text in all_text(p):
        assert banned_words(text) == [], text
    cell_gaps = [g for g in masked_gaps(p) if "CL:0000129" in g]
    assert len(cell_gaps) == 1 and BRAIN in cell_gaps[0]
    lung_gaps = [g for g in masked_gaps(p) if g.startswith(f"CELLxGENE Gene Expression: tissue {LUNG}")]
    assert len(lung_gaps) == 1
    assert p.sections.body_expression.data["within_tissue"][0]["cell_types"][0]["cell_type_label"] == \
        "benign-appearing microglial cell"


# ============================================================================== row-scoped numbers for within_tissue


def test_within_row_label_is_registered_as_a_row_list():
    assert gp._ROW_LISTS["body_expression"][("within_tissue", "cell_types")] == "cell_type_label"


def test_a_within_tissue_statement_backed_by_its_own_row_is_accepted(within_run):
    s = stmt("body_expression", HGNC,
             "Within lung, APOE is expressed in 30.0% of cells labelled 'macrophage' (600 of 2,000 cells; CELLxGENE).")
    assert failures_of(within_run, s) == []


def test_a_within_tissue_percent_is_fraction_times_100_not_the_raw_fraction(within_run):
    s = stmt("body_expression", HGNC, "Within lung, APOE is expressed in 0.3% of cells labelled 'macrophage'.")
    assert failures_of(within_run, s)


def test_numbers_from_two_within_rows_are_refused(within_run):
    s = stmt("body_expression", HGNC,
             "Within brain, APOE is expressed in 60.0% of cells labelled 'microglial cell' (600 of 2,000 cells).")
    failures = failures_of(within_run, s)
    assert failures and any("one body_expression row" in f for f in failures), failures


def test_a_number_from_an_unnamed_within_row_is_refused(within_run):
    s = stmt("body_expression", HGNC, "Within lung, APOE is expressed in 30.0% of cells labelled 'T cell'.")
    assert failures_of(within_run, s)


def test_a_cell_type_number_cannot_be_backed_by_the_same_label_in_another_tissue(within_run):
    """'macrophage' is a row in lung (30.0%, 600 of 2,000) and in liver (10.0%, 300 of 3,000). A statement about
    liver's macrophages must not be backed by lung's row (contract 15.12 / 17.8: numbers from the one named row)."""
    s = stmt("body_expression", HGNC,
             "Within liver, APOE is expressed in 30.0% of cells labelled 'macrophage' (600 of 2,000 cells).")
    assert failures_of(within_run, s), "liver's macrophages were backed by lung's row"


def test_the_right_tissue_twin_of_the_cross_tissue_statement_is_accepted(within_run):
    s = stmt("body_expression", HGNC,
             "Within liver, APOE is expressed in 10.0% of cells labelled 'macrophage' (300 of 3,000 cells).")
    assert failures_of(within_run, s) == []


def test_one_tissues_entry_count_cannot_back_a_statement_about_another_tissue(within_run):
    """n_not_shown is 5 for lung and 0 for liver: '5 more ... in liver' must not pass on lung's count."""
    s = stmt("body_expression", HGNC, "Within liver, 5 more ranked cell types are not shown (CELLxGENE).")
    assert failures_of(within_run, s), "liver's count was backed by lung's n_not_shown"


# ============================================================================== narrative twins (18.32)


def test_rejected_twin_model_text_repeating_a_banned_label_word_is_refused(monkeypatch, tmp_path):
    world = World()
    rows = atlas_rows()
    rows[0]["cell_type_label"] = BANNED_LABEL_CELL
    world.atlas = atlas_ok(rows)
    r = run_profile(monkeypatch, tmp_path, world)
    s = stmt("body_expression", HGNC,
             f"APOE is expressed in 81.2% of cells labelled '{BANNED_LABEL_CELL}' in brain (8,123 of 10,000 cells).")
    failures = failures_of(r, s)
    assert any("banned wording" in f and "benign" in f for f in failures), failures


def test_rejected_twin_a_banned_verb_beside_a_clean_label_is_refused(within_run):
    s = stmt("body_expression", HGNC,
             "Within lung, APOE is expressed in 30.0% of cells labelled 'macrophage', which confirms its role.")
    failures = failures_of(within_run, s)
    assert any("banned wording" in f for f in failures), failures


def test_rejected_twin_the_masked_form_cannot_name_the_row(monkeypatch, tmp_path):
    """The model writing the masked label does not name the row, so the row's numbers cannot back it."""
    world = World()
    rows = atlas_rows()
    rows[0]["cell_type_label"] = BANNED_LABEL_CELL
    world.atlas = atlas_ok(rows)
    r = run_profile(monkeypatch, tmp_path, world)
    s = stmt("body_expression", HGNC,
             "APOE is expressed in 81.2% of cells labelled '[...] tumour-associated astrocyte' (8,123 of 10,000).")
    assert failures_of(r, s)


def test_accepted_twin_a_clean_label_row_statement_passes(monkeypatch, tmp_path):
    world = World()
    rows = atlas_rows()
    rows[0]["cell_type_label"] = BANNED_LABEL_CELL
    world.atlas = atlas_ok(rows)
    r = run_profile(monkeypatch, tmp_path, world)
    s = stmt("body_expression", HGNC,
             "APOE is expressed in 64.6% of cells labelled 'microglial cell' in brain (2,583 of 4,000 cells).")
    assert failures_of(r, s) == []


# ============================================================================== SEA-AD labels


def test_a_banned_sea_ad_cell_type_label_is_masked_with_a_gap():
    sea_ad = gp.SectionResult(name="sea_ad", status="ok", data={"expression": [{"gene": HGNC, "cell_types": [
        {"rank": 1, "cell_type": "Pathogenic-state microglia",
         "overall": {"median_frac_expressing": 0.42, "n_donors": 12}},
        {"rank": 2, "cell_type": "Astrocyte", "overall": {"median_frac_expressing": 0.3, "n_donors": 12}}]}]})
    profile = gp.GeneProfile(status="ok", run_id="r", gene_query="APOE", identity=APOE,
                             sections=gp.ProfileSections(sea_ad=sea_ad))
    before = copy.deepcopy(sea_ad.data)
    lines, gaps = gp.summary_lines_and_gaps(profile)
    assert any("'[...]-state microglia'" in x for x in lines)
    assert any("'Astrocyte'" in x for x in lines)
    for text in lines + gaps:
        assert banned_words(text) == [], text
    sea = [g for g in gaps if g.startswith("SEA-AD:")]
    assert len(sea) == 1 and "ranked 1" in sea[0]
    assert sea_ad.data == before  # the section keeps the source's label
