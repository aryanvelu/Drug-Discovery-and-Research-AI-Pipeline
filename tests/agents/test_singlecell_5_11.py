"""Agent 9, piece 5.11 (contract 17.8): row-scoped numbers, a reachable composition caveat, 4-figure display
rounding in the number check, and "computed" wording. Adversarial.

The existing fixtures all held ONE row per result, which is how the original bug (a TREM2 claim backed by APOE's
fold change) went unseen, so every row-scoping case here builds results with several rows. The submit guard is
driven directly with hand-built ledger records so each case is exact; a few cases go through the real loop
(FakeLLMClient, FakeEmbedder, fake connection factory, httpx.MockTransport, synthetic H5AD). No network, database
or API key.

Every wording guard here has an accepted twin (contract 18.32).
"""
from __future__ import annotations

import re
from typing import Any

import pytest

from bioagents.agents import singlecell_analyst as sa
from bioagents.genomics.ids import GeneIdentity
from bioagents.retrieval.session import RetrievalSession
from bioagents.singlecell.pseudobulk import (
    CAVEAT_ABSENT,
    CAVEAT_EXPLORATORY,
    CAVEAT_MOVED,
    CAVEAT_NO_P_VALUE,
    GUARD_BOTH_MOVE,
    caveat_example,
)
from bioagents.singlecell.tools import ResultRecord, round_for_display
from tests.retrieval.helpers import make_chunk
from tests.singlecell.helpers import APOE_ENSEMBL, MAPT_ENSEMBL, TREM2_ENSEMBL, make_dataset

MG, AS, OL = "microglial cell", "astrocyte", "oligodendrocyte"
H1 = "sch_0123456789abcdef"
APOE = GeneIdentity(hgnc_id="HGNC:613", symbol="APOE", ensembl_id=APOE_ENSEMBL)
TREM2 = GeneIdentity(hgnc_id="HGNC:17761", symbol="TREM2", ensembl_id=TREM2_ENSEMBL)
CHUNK = "APOE and TREM2 are expressed by microglia in the human cortex."
QUOTE = {"kind": "quote", "chunk_id": 1, "quote": "APOE and TREM2 are expressed by microglia"}

# composition summary fields as the sc_pseudobulk_de tool records them (tools.py, contract 17.8 item 2)
CLEARED = {"composition_available": True, "composition_exploratory": False, "composition_tested": True,
           "composition_moved": False, "composition_caveat": ""}
EXPLORATORY = {"composition_available": True, "composition_exploratory": True, "composition_tested": False,
               "composition_moved": False, "composition_caveat": CAVEAT_EXPLORATORY}
ABSENT = {"composition_available": False, "composition_exploratory": False, "composition_tested": False,
          "composition_moved": False, "composition_caveat": CAVEAT_ABSENT}
NO_P_VALUE = {"composition_available": True, "composition_exploratory": False, "composition_tested": False,
              "composition_moved": False, "composition_caveat": CAVEAT_NO_P_VALUE}
MOVED = {"composition_available": True, "composition_exploratory": False, "composition_tested": True,
         "composition_moved": True, "composition_caveat": CAVEAT_MOVED}

APOE_ROW = {"hgnc_id": "HGNC:613", "ensembl_id": APOE_ENSEMBL, "symbol": "APOE", "measured": True,
            "log2_fold_change": 1.25, "fdr": 0.031, "composition_guard": ""}
TREM2_ROW = {"hgnc_id": "HGNC:17761", "ensembl_id": TREM2_ENSEMBL, "symbol": "TREM2", "measured": True,
             "log2_fold_change": -0.6789, "fdr": 0.0042, "composition_guard": ""}


# ------------------------------------------------------------------------------------------ builders


def de_record(rows: list[dict[str, Any]], *, composition: dict[str, Any] | None = None,
              genes: tuple[GeneIdentity, ...] = (APOE, TREM2), n_case: int = 9, n_control: int = 11,
              **extra: Any) -> ResultRecord:
    summary: dict[str, Any] = {"genes": [dict(r) for r in rows], "case_label": "dementia", "control_label": "normal",
                               "n_case": n_case, "n_control": n_control}
    summary.update(CLEARED if composition is None else composition)
    summary.update(extra)
    return ResultRecord(run_id="r", tool="sc_pseudobulk_de", handle_id=H1, dataset=make_dataset(), primary_data=True,
                        genes=genes, cell_types=(MG,), disease_labels=("dementia", "normal"), summary=summary)


def gbc_record(rows: list[dict[str, Any]], *, cell_types: tuple[str, ...] | None = None,
               gene: GeneIdentity = APOE) -> ResultRecord:
    types = cell_types if cell_types is not None else tuple(r["cell_type"] for r in rows)
    return ResultRecord(run_id="r", tool="gene_by_celltype", handle_id=H1, dataset=make_dataset(), primary_data=True,
                        genes=(gene,), cell_types=types, disease_labels=("dementia", "normal"),
                        summary={"rows": [dict(r) for r in rows], "downsampled": False})


def gbc_row(cell_type: str, *, frac: float, n_cells: int, n_donors: int = 6, mean: float = 0.731) -> dict[str, Any]:
    return {"cell_type": cell_type, "n_cells": n_cells, "n_donors": n_donors, "frac_expressing": frac,
            "mean_log_norm": mean}


def ct(statement: str, *, gene: str = "APOE", cell_type: str = MG, source_tool: str = "sc_pseudobulk_de") -> dict:
    return {"statement": statement, "gene": gene, "cell_type": cell_type, "handle_id": H1,
            "source_tool": source_tool, "citations": [QUOTE]}


def session() -> RetrievalSession:
    s = RetrievalSession()
    s.record([make_chunk(1, text=CHUNK)])
    return s


def failures(records: list[ResultRecord], *claims: dict[str, Any]) -> list[str]:
    args = sa.SubmitReportInput(status="ok", message="Scope: one dataset.", claims=[], cell_type_claims=list(claims))
    return sa._submission_failures(args, session(), records, lambda: True, None)


def number_failures(found: list[str]) -> list[str]:
    return [f for f in found if "do not appear" in f]


def caveat_failures(found: list[str]) -> list[str]:
    return [f for f in found if "composition" in f and ("caveat" in f or "must say the difference" in f)]


# ================================================================== 1. row scoping (contract 17.8 item 1)


def test_a_trem2_claim_quoting_apoes_fold_change_is_rejected():
    record = de_record([APOE_ROW, TREM2_ROW])
    found = failures([record], ct("TREM2 had a computed log2 fold change of 1.25 in microglial cells.", gene="TREM2"))
    numbers = number_failures(found)
    assert numbers and "1.25" in numbers[0], found
    assert "TREM2's row" in numbers[0], numbers  # the reason names the row it was checked against


def test_a_trem2_claim_quoting_apoes_fdr_is_rejected_even_beside_its_own_fold_change():
    record = de_record([APOE_ROW, TREM2_ROW])
    found = failures([record], ct("TREM2 had a computed log2 fold change of -0.6789 (FDR 0.031) in microglial cells.",
                                  gene="TREM2"))
    numbers = number_failures(found)
    assert numbers and "0.031" in numbers[0] and "-0.6789" not in numbers[0], found


def test_a_trem2_claim_quoting_its_own_numbers_is_accepted():
    record = de_record([APOE_ROW, TREM2_ROW])
    assert failures([record], ct("TREM2 had a computed log2 fold change of -0.6789 (FDR 0.0042) in microglial "
                                 "cells.", gene="TREM2")) == []


def test_an_apoe_claim_in_the_same_record_still_uses_its_own_row():
    record = de_record([APOE_ROW, TREM2_ROW])
    assert failures([record], ct("APOE had a computed log2 fold change of 1.25 (FDR 0.031) in microglial cells.")) == []
    found = failures([record], ct("APOE had a computed log2 fold change of -0.6789 in microglial cells."))
    assert number_failures(found), found


def test_the_row_order_does_not_matter():
    record = de_record([TREM2_ROW, APOE_ROW])
    assert failures([record], ct("TREM2 had a computed log2 fold change of -0.6789 in microglial cells.",
                                 gene="TREM2")) == []
    assert number_failures(failures([record], ct("TREM2 had a computed log2 fold change of 1.25 in microglial cells.",
                                                 gene="TREM2")))


def test_result_wide_scalars_are_still_evidence():
    record = de_record([APOE_ROW, TREM2_ROW], n_case=9, n_control=11)
    assert failures([record], ct("TREM2 had a computed log2 fold change of -0.6789 in microglial cells across 9 "
                                 "dementia and 11 normal donors.", gene="TREM2")) == []


def test_a_number_from_another_list_of_rows_is_never_evidence():
    # A top_genes-style list about other genes is dropped from the claim's view (fail closed).
    record = de_record([APOE_ROW, TREM2_ROW], top_genes=[{"symbol": "MAPT", "ensembl_id": MAPT_ENSEMBL,
                                                          "log2_fold_change": 3.33, "fdr": 0.0001}])
    found = failures([record], ct("TREM2 had a computed log2 fold change of 3.33 in microglial cells.", gene="TREM2"))
    assert number_failures(found), found


def test_a_list_of_plain_strings_stays_in_the_view():
    # notes are a list of strings, not rows about another entity; the age-band note must stay quotable (18.34).
    record = de_record([APOE_ROW, TREM2_ROW], notes=["age band 2: 60-69"])
    assert failures([record], ct("TREM2 had a computed log2 fold change of -0.6789 in microglial cells, with age "
                                 "modelled in bands such as 60-69.", gene="TREM2")) == []


def test_the_gene_row_is_found_by_ensembl_id_when_the_row_has_no_hgnc_id():
    row = {**TREM2_ROW, "hgnc_id": None}  # _de_gene_view gives hgnc_id None when the identity map misses
    record = de_record([APOE_ROW, row])
    assert failures([record], ct("TREM2 had a computed log2 fold change of -0.6789 in microglial cells.",
                                 gene="TREM2")) == []
    found = failures([record], ct("TREM2 had a computed log2 fold change of 1.25 in microglial cells.", gene="TREM2"))
    assert number_failures(found), found


def test_a_claim_naming_the_gene_by_ensembl_id_uses_that_genes_row():
    record = de_record([APOE_ROW, TREM2_ROW])
    assert failures([record], ct("A computed log2 fold change of -0.6789 in microglial cells.",
                                 gene=TREM2_ENSEMBL)) == []
    assert number_failures(failures([record], ct("A computed log2 fold change of 1.25 in microglial cells.",
                                                 gene=TREM2_ENSEMBL)))


def test_a_gene_with_no_row_is_rejected_with_a_clear_reason():
    record = de_record([APOE_ROW])  # TREM2 is in record.genes but has no row
    found = failures([record], ct("TREM2 was computed in microglial cells.", gene="TREM2"))
    assert any("has no row for TREM2 (HGNC:17761)" in f and "no number in it can back this claim" in f
               for f in found), found


def test_a_gene_with_no_row_is_rejected_even_when_its_statement_quotes_no_number():
    record = de_record([APOE_ROW])
    found = failures([record], ct("TREM2 was computed in microglial cells; composition was tested.", gene="TREM2"))
    assert found and all(f.startswith("cell_type_claims[0]") for f in found), found


def test_a_gene_with_no_row_cannot_borrow_a_row_quoting_the_other_genes_numbers():
    record = de_record([APOE_ROW])
    found = failures([record], ct("TREM2 had a computed log2 fold change of 1.25 in microglial cells.", gene="TREM2"))
    assert any("has no row for TREM2" in f for f in found), found


def test_duplicated_gene_rows_check_against_the_first_row_only():
    # Pinned current behaviour: _de_gene_row returns the first matching row. Duplicates never come from the
    # tool (one row per tested gene), so the second row's numbers are not evidence. A stricter guard could refuse
    # duplicates outright; this test would then need the rejection branch only.
    second = {**TREM2_ROW, "log2_fold_change": 2.0, "fdr": 0.5}
    record = de_record([APOE_ROW, TREM2_ROW, second])
    assert failures([record], ct("TREM2 had a computed log2 fold change of -0.6789 in microglial cells.",
                                 gene="TREM2")) == []
    found = failures([record], ct("TREM2 had a computed log2 fold change of 2.0 in microglial cells.", gene="TREM2"))
    assert number_failures(found), found


# ---------------------------------------------------------------- gene_by_celltype: the claim's cell type row


def test_a_microglia_claim_quoting_the_astrocyte_row_is_rejected():
    record = gbc_record([gbc_row(MG, frac=0.42, n_cells=50), gbc_row(AS, frac=0.97, n_cells=80)])
    found = failures([record], ct("APOE had a raw count above zero in 0.97 of 80 microglial cells.",
                                  source_tool="gene_by_celltype"))
    numbers = number_failures(found)
    assert numbers and "0.97" in numbers[0] and "80" in numbers[0], found
    assert f"the {MG!r} row" in numbers[0], numbers


def test_each_cell_type_claim_is_accepted_with_its_own_row():
    record = gbc_record([gbc_row(MG, frac=0.42, n_cells=50), gbc_row(AS, frac=0.97, n_cells=80)])
    assert failures([record], ct("APOE had a raw count above zero in 0.42 of 50 microglial cells.",
                                 source_tool="gene_by_celltype")) == []
    assert failures([record], ct("APOE had a raw count above zero in 0.97 of 80 astrocytes.", cell_type=AS,
                                 source_tool="gene_by_celltype")) == []


def test_a_cell_type_listed_on_the_record_but_without_a_row_is_rejected():
    record = gbc_record([gbc_row(MG, frac=0.42, n_cells=50), gbc_row(AS, frac=0.97, n_cells=80)],
                        cell_types=(MG, AS, OL))
    found = failures([record], ct("APOE had a raw count above zero in oligodendrocytes.", cell_type=OL,
                                  source_tool="gene_by_celltype"))
    assert any(f"has no row for cell type {OL!r}" in f for f in found), found


def test_a_per_donor_value_inside_the_claims_own_row_is_still_evidence():
    row = {**gbc_row(MG, frac=0.42, n_cells=50), "per_donor_frac": {"D1": 0.61}}
    other = {**gbc_row(AS, frac=0.97, n_cells=80), "per_donor_frac": {"D1": 0.13}}
    record = gbc_record([row, other])
    assert failures([record], ct("APOE had a raw count above zero in 0.61 of one donor's microglial cells.",
                                 source_tool="gene_by_celltype")) == []
    assert number_failures(failures([record], ct("APOE had a raw count above zero in 0.13 of one donor's "
                                                 "microglial cells.", source_tool="gene_by_celltype")))


@pytest.mark.xfail(strict=True, reason=(
    "Latent gap, reported: _claim_view drops other entities' rows only when they sit in a LIST of dicts; a "
    "dict keyed by gene is copied into the view whole. No current tool records such a summary, so nothing "
    "leaks today, but a future summary field shaped {gene: numbers} would reopen the 17.8 item 1 bug."))
def test_a_dict_keyed_by_another_gene_is_not_evidence_either():
    record = de_record([APOE_ROW, TREM2_ROW], by_gene={"APOE": {"log2_fold_change": 1.25}})
    found = failures([record], ct("TREM2 had a computed log2 fold change of 1.25 in microglial cells.", gene="TREM2"))
    assert number_failures(found), found


# ================================================================== 2. composition caveat (contract 17.8 item 2)

BASE = "TREM2 had a computed log2 fold change of -0.6789 in microglial cells."
REQUIRED = [
    pytest.param(EXPLORATORY, CAVEAT_EXPLORATORY, id="exploratory_3_to_7_donors"),
    pytest.param(ABSENT, CAVEAT_ABSENT, id="single_cell_type_file_absent"),
    pytest.param(NO_P_VALUE, CAVEAT_NO_P_VALUE, id="non_exploratory_without_p_value"),
    pytest.param(MOVED, CAVEAT_MOVED, id="moved_cell_type"),
]


@pytest.mark.parametrize(("composition", "reason"), REQUIRED)
def test_a_de_claim_without_a_composition_caveat_is_rejected_when_composition_did_not_clear(composition, reason):
    found = failures([de_record([APOE_ROW, TREM2_ROW], composition=composition)], ct(BASE, gene="TREM2"))
    caveats = caveat_failures(found)
    assert len(caveats) == 1, found
    assert "a composition caveat is required (mention composition)" in caveats[0]
    assert reason in caveats[0]  # the reason is stated in the example wording
    assert len(caveats[0]) <= sa._MAX_FAILURE_CHARS  # survives the failure-length cap whole


@pytest.mark.parametrize(("composition", "reason"), REQUIRED)
def test_the_accepted_twin_carries_the_suggested_wording(composition, reason):
    statement = f"{BASE} Caveat: {caveat_example(reason)}."
    assert failures([de_record([APOE_ROW, TREM2_ROW], composition=composition)], ct(statement, gene="TREM2")) == []


@pytest.mark.parametrize(("composition", "reason"), REQUIRED)
def test_pasting_the_example_from_the_failure_message_is_accepted(composition, reason):
    record = de_record([APOE_ROW, TREM2_ROW], composition=composition)
    failure = caveat_failures(failures([record], ct(BASE, gene="TREM2")))[0]
    example = re.search(r"for example: '(.+)'$", failure)
    assert example, failure
    assert failures([record], ct(f"{BASE} {example.group(1)}.", gene="TREM2")) == []


def test_any_mention_of_composition_satisfies_the_caveat_capitalised_or_not():
    record = de_record([APOE_ROW, TREM2_ROW], composition=EXPLORATORY)
    assert failures([record], ct(f"{BASE} Composition was only explored here.", gene="TREM2")) == []
    assert failures([record], ct(f"{BASE} A compositional shift was not tested.", gene="TREM2")) == []


def test_decomposition_is_not_a_composition_caveat():
    record = de_record([APOE_ROW, TREM2_ROW], composition=EXPLORATORY)
    found = failures([record], ct(f"{BASE} No decomposition was attempted.", gene="TREM2"))
    assert caveat_failures(found), found


def test_the_caveat_is_lifted_only_for_a_non_exploratory_test_with_a_p_value_and_no_shift():
    assert failures([de_record([APOE_ROW, TREM2_ROW], composition=CLEARED)], ct(BASE, gene="TREM2")) == []


def test_a_gene_that_differs_while_composition_moved_needs_the_exact_15_6_wording():
    row = {**TREM2_ROW, "composition_guard": GUARD_BOTH_MOVE}
    record = de_record([APOE_ROW, row], composition=MOVED)
    found = failures([record], ct(f"{BASE} The cell type's composition also differs.", gene="TREM2"))
    assert any(f"must say the difference '{GUARD_BOTH_MOVE}'" in f for f in found), found
    assert failures([record], ct(f"{BASE} The difference {GUARD_BOTH_MOVE}.", gene="TREM2")) == []


def test_the_guard_on_another_genes_row_does_not_apply_to_this_claim():
    apoe = {**APOE_ROW, "composition_guard": GUARD_BOTH_MOVE}
    record = de_record([apoe, TREM2_ROW], composition=MOVED)
    # TREM2 itself did not differ: a plain composition caveat is enough for it, the exact wording is APOE's.
    assert failures([record], ct(f"{BASE} This cell type's composition also differs.", gene="TREM2")) == []


@pytest.mark.parametrize("missing", ["composition_available", "composition_exploratory", "composition_tested",
                                     "composition_moved"])
def test_a_missing_composition_field_fails_closed(missing):
    composition = {k: v for k, v in CLEARED.items() if k != missing}
    found = failures([de_record([APOE_ROW, TREM2_ROW], composition=composition)], ct(BASE, gene="TREM2"))
    assert caveat_failures(found), (missing, found)


def test_a_record_with_no_composition_fields_at_all_fails_closed_as_absent():
    record = ResultRecord(run_id="r", tool="sc_pseudobulk_de", handle_id=H1, dataset=make_dataset(),
                          primary_data=True, genes=(APOE, TREM2), cell_types=(MG,),
                          disease_labels=("dementia", "normal"), summary={"genes": [APOE_ROW, TREM2_ROW]})
    caveats = caveat_failures(failures([record], ct(BASE, gene="TREM2")))
    assert caveats and CAVEAT_ABSENT in caveats[0], caveats


@pytest.mark.parametrize(("field", "value"), [
    ("composition_available", 1), ("composition_available", "true"),
    ("composition_exploratory", 0), ("composition_exploratory", "false"), ("composition_exploratory", None),
    ("composition_tested", 1), ("composition_tested", "yes"),
    ("composition_moved", 0), ("composition_moved", None),
])
def test_a_composition_field_of_the_wrong_type_fails_closed(field, value):
    composition = {**CLEARED, field: value}
    found = failures([de_record([APOE_ROW, TREM2_ROW], composition=composition)], ct(BASE, gene="TREM2"))
    assert caveat_failures(found), (field, value, found)


def test_the_caveat_rule_ignores_the_stored_caveat_text_and_recomputes_from_the_flags():
    # composition_caveat is a display copy; an empty one beside exploratory flags must not lift the rule.
    composition = {**EXPLORATORY, "composition_caveat": ""}
    found = failures([de_record([APOE_ROW, TREM2_ROW], composition=composition)], ct(BASE, gene="TREM2"))
    assert caveat_failures(found), found


def test_saying_composition_did_not_differ_on_an_exploratory_result_is_rejected():
    record = de_record([APOE_ROW, TREM2_ROW], composition=EXPLORATORY)
    found = failures([record], ct(f"{BASE} Cell-type composition did not differ between the groups.", gene="TREM2"))
    assert found, "an exploratory composition result was reported as 'did not differ'"


def test_the_accepted_twin_says_composition_could_not_be_tested():
    # Accepted twin of the rejection above (contract 18.32): a caveat, not a contrary claim, passes.
    record = de_record([APOE_ROW, TREM2_ROW], composition=EXPLORATORY)
    assert failures([record], ct(f"{BASE} Cell-type composition could not be tested between the groups.",
                                 gene="TREM2")) == []


def test_gene_by_celltype_claims_never_need_a_composition_caveat():
    record = gbc_record([gbc_row(MG, frac=0.42, n_cells=50)])
    assert failures([record], ct("APOE had a raw count above zero in 0.42 of 50 microglial cells.",
                                 source_tool="gene_by_celltype")) == []


# ================================================================== 3. displayed values in the number check

V = 0.22270862517510506


def _frac_claim(written: str) -> list[str]:
    record = gbc_record([gbc_row(MG, frac=V, n_cells=50), gbc_row(AS, frac=0.5, n_cells=80)])
    return failures([record], ct(f"APOE had a raw count above zero in {written} of microglial cells.",
                                 source_tool="gene_by_celltype"))


@pytest.mark.parametrize("written", ["0.2227", "0.22", "0.223", "0.22271", "0.22270862517510506"])
def test_the_displayed_value_and_its_roundings_are_accepted(written):
    assert _frac_claim(written) == []


@pytest.mark.parametrize("written", ["0.2", "0.2228", "0.2226", "-0.2227", "−0.2227", "22.27", "0.22272"])
def test_a_value_that_is_not_a_rounding_or_has_the_wrong_sign_is_rejected(written):
    assert number_failures(_frac_claim(written)), written


@pytest.mark.parametrize("value", [V, -1.2549999, 123456.789, 99999.5, 1.8812345e-25, 0.000123456, -0.000987654,
                                   1.2345e16, 0.5, 3.0])
def test_a_value_copied_from_the_display_is_always_accepted(value):
    shown = str(round_for_display(value))
    record = de_record([APOE_ROW, {**TREM2_ROW, "log2_fold_change": value}])
    assert failures([record], ct(f"TREM2 had a computed log2 fold change of {shown} in microglial cells.",
                                 gene="TREM2")) == [], shown


def test_a_very_small_fdr_is_accepted_exactly_as_displayed():
    record = de_record([APOE_ROW, {**TREM2_ROW, "fdr": 1.8812345e-25}])
    assert failures([record], ct("TREM2 had a computed log2 fold change of -0.6789 (FDR 1.881e-25) in microglial "
                                 "cells.", gene="TREM2")) == []


@pytest.mark.parametrize("written", ["1.88e-25", "1.9e-25"])
def test_a_very_small_fdr_rounded_further_is_accepted_and_never_crashes_the_guard(written):
    # BUG (left failing, reported): `_rounds_to` quantizes EVERY value of the row to the statement's own decimal
    # places (1e-27 here). Decimal's default 28-digit context cannot hold n_control=11 at 1e-27, so quantize
    # raises decimal.InvalidOperation and the whole submission check crashes instead of answering. Any claim
    # that rounds a tiny p-value or FDR (common in DE output) hits it.
    record = de_record([APOE_ROW, {**TREM2_ROW, "fdr": 1.8812345e-25}])
    assert failures([record], ct(f"TREM2 had a computed log2 fold change of -0.6789 (FDR {written}) in "
                                 "microglial cells.", gene="TREM2")) == []


def test_a_very_small_fdr_that_is_not_a_rounding_is_rejected_without_crashing():
    record = de_record([APOE_ROW, {**TREM2_ROW, "fdr": 1.8812345e-25}])
    found = failures([record], ct("TREM2 had a computed log2 fold change of -0.6789 (FDR 1.89e-25) in microglial "
                                  "cells.", gene="TREM2"))
    assert number_failures(found), found


def test_display_values_of_another_row_are_not_evidence_either():
    record = de_record([{**APOE_ROW, "log2_fold_change": 0.987654321}, TREM2_ROW])
    found = failures([record], ct("TREM2 had a computed log2 fold change of 0.9877 in microglial cells.",
                                  gene="TREM2"))
    assert number_failures(found), found


def test_double_rounding_through_the_display_is_not_a_match():
    # -1.2549999 is shown as -1.255. 17.6 (unchanged by 17.8 item 3) matches a value that rounds to the statement
    # at its own decimal places; the stored value rounds to -1.25 at two decimals, so "-1.26" is a rounding of the
    # display, not of the value, and is refused. "-1.255" (the display itself) and "-1.25" (the value) are fine.
    record = de_record([APOE_ROW, {**TREM2_ROW, "log2_fold_change": -1.2549999}])
    for written in ("-1.255", "-1.25"):
        assert failures([record], ct(f"TREM2 had a computed log2 fold change of {written} in microglial cells.",
                                     gene="TREM2")) == [], written
    for written in ("-1.26", "-1.27"):
        found = failures([record], ct(f"TREM2 had a computed log2 fold change of {written} in microglial cells.",
                                      gene="TREM2"))
        assert number_failures(found), written


def test_the_number_check_does_not_mutate_the_ledger_record():
    row = {**TREM2_ROW, "log2_fold_change": V}
    record = de_record([APOE_ROW, row])
    before = repr(record.summary)
    failures([record], ct("TREM2 had a computed log2 fold change of 0.2227 in microglial cells.", gene="TREM2"))
    assert repr(record.summary) == before
    assert record.summary["genes"][1]["log2_fold_change"] == V


def test_the_report_result_view_keeps_full_precision_and_does_not_alias_the_ledger():
    # Contract 17.8 item 3 rounds what tools show the MODEL; the user-facing report keeps every digit (wave 5c
    # review: base_mean 123456.7 must not become 123500.0 in the report).
    record = de_record([APOE_ROW, {**TREM2_ROW, "log2_fold_change": V, "base_mean": 123456.7}])
    view = sa._result_view(record)
    assert view["summary"]["genes"][1]["log2_fold_change"] == V
    assert view["summary"]["genes"][1]["base_mean"] == 123456.7
    assert view["summary"]["n_case"] == 9 and isinstance(view["summary"]["n_case"], int)
    view["summary"]["genes"][1]["log2_fold_change"] = 0.0
    assert record.summary["genes"][1]["log2_fold_change"] == V


@pytest.mark.parametrize("written", ["123456.7", "123500", "1.235e5"])  # full, displayed, displayed as e-notation
def test_the_claim_check_accepts_both_the_full_and_the_displayed_number(written):
    record = de_record([APOE_ROW, {**TREM2_ROW, "base_mean": 123456.7}])
    assert failures([record], ct(f"TREM2 had a computed base mean of {written} in microglial cells.",
                                 gene="TREM2")) == [], written


def test_the_claim_check_still_rejects_a_number_that_is_neither():
    record = de_record([APOE_ROW, {**TREM2_ROW, "base_mean": 123456.7}])
    assert number_failures(failures([record], ct("TREM2 had a computed base mean of 123600 in microglial cells.",
                                                 gene="TREM2")))


# ================================================================== 4. wording: computed, and predicted not refused


def test_a_pseudobulk_claim_with_neither_word_gets_an_error_asking_for_computed():
    found = failures([de_record([APOE_ROW, TREM2_ROW])],
                     ct("TREM2 had a log2 fold change of -0.6789 in microglial cells.", gene="TREM2"))
    wording = [f for f in found if "computed statistic" in f]
    assert len(wording) == 1, found
    assert "say 'computed'" in wording[0] and "'predicted'" not in wording[0]


@pytest.mark.parametrize("word", ["computed", "Computed", "predicted", "PREDICTED"])
def test_computed_and_predicted_are_both_accepted(word):
    statement = f"TREM2 had a {word} log2 fold change of -0.6789 in microglial cells."
    assert failures([de_record([APOE_ROW, TREM2_ROW])], ct(statement, gene="TREM2")) == []


def test_computation_or_precomputed_is_not_the_word():
    for statement in ("TREM2 had a log2 fold change of -0.6789 from our computation in microglial cells.",
                      "TREM2 had a precomputed log2 fold change of -0.6789 in microglial cells."):
        found = failures([de_record([APOE_ROW, TREM2_ROW])], ct(statement, gene="TREM2"))
        assert any("computed statistic" in f for f in found), (statement, found)


def test_the_system_prompt_says_computed_never_predicted():
    prompt = " ".join(sa.SYSTEM_PROMPT.split())
    assert 'call them "computed", never "predicted"' in prompt
    assert 'says "predicted"' not in prompt and "'predicted' or" not in prompt


# ================================================================== through the real loop

from tests.agents.test_singlecell_analyst import (  # noqa: E402  (loop helpers, kept beside the loop tests)
    Run,
    call,
    ct_claim,
    done,
    failures_of,
    handle_for,
    load_call,
    search,
    submit,
    turn,
)
from tests.singlecell.harness import ScEnv  # noqa: E402
from tests.singlecell.helpers import DATASET_ID, VERSION_ID, cxg_record  # noqa: E402
from tests.singlecell.pb_helpers import Donor, standard_donors, write_donor_file  # noqa: E402

TREM2_QUOTE = {"kind": "quote", "chunk_id": 2, "quote": "TREM2 is expressed by microglia"}


def _four_figures(value: float) -> bool:
    return value != value or value in (float("inf"), float("-inf")) or float(f"{value:.4g}") == value


def _floats(value: Any):
    if isinstance(value, bool):
        return
    if isinstance(value, float):
        yield value
    elif isinstance(value, dict):
        for item in value.values():
            yield from _floats(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from _floats(item)


def balanced_donors(n: int = 8) -> list[Donor]:
    """n case and n control donors whose cell-type shares vary per donor but are the same set in both groups."""
    cells = [{MG: 14 + i, AS: 10 + (3 * i) % 7} for i in range(n)]
    return ([Donor(f"C{i:02d}", "dementia", cells[i], sex="female" if i % 2 else "male") for i in range(n)]
            + [Donor(f"N{i:02d}", "normal", cells[i], sex="male" if i % 2 else "female") for i in range(n)])


def displayed_de(tmp_path, donors: list[Donor]) -> dict[str, Any]:
    """The sc_pseudobulk_de output for APOE and TREM2 in microglia, computed beforehand on the same file."""
    body = write_donor_file(tmp_path / "src" / "f.h5ad", donors).read_bytes()
    env = ScEnv(tmp_path / "env", records=[cxg_record(filesize=len(body), primary_cell_count=100)],
                files={VERSION_ID: body})
    try:
        _, loaded = env.run_json("load_sc_dataset", {"dataset_id": DATASET_ID, "genes": ["APOE", "TREM2"]})
        _, out = env.run_json("sc_pseudobulk_de", {"handle_id": loaded["handle_id"], "cell_type": MG,
                                                   "case_label": "dementia", "control_label": "normal",
                                                   "genes": []})
    finally:
        env.close()
    assert out["status"] == "ok", out.get("reasons")
    return out


def test_loop_a_trem2_claim_with_apoes_displayed_fold_change_is_rejected_and_its_own_is_accepted(tmp_path):
    donors = standard_donors(4, 4, cells={MG: 15, AS: 12})
    out = displayed_de(tmp_path / "pre", donors)
    lfc = {g["symbol"]: g["log2_fold_change"] for g in out["genes"]}
    assert lfc["APOE"] != lfc["TREM2"], lfc
    caveat = out["composition"]["caveat_wording"]
    assert out["composition"]["caveat_required"] is True and "composition" in caveat
    handle = handle_for((APOE_ENSEMBL, TREM2_ENSEMBL))

    def claim(value: Any) -> dict[str, Any]:
        return ct_claim(statement=f"TREM2 had a computed log2 fold change of {value} in microglial cells; {caveat}.",
                        gene="TREM2", handle=handle, source_tool="sc_pseudobulk_de", citations=[TREM2_QUOTE])

    script = [turn(search()), turn(load_call(("APOE", "TREM2"))),
              turn(call("sc_pseudobulk_de", handle_id=handle, cell_type=MG, case_label="dementia",
                        control_label="normal", genes=[])),
              turn(submit(cell_type_claims=[claim(lfc["APOE"])])),
              turn(submit(cell_type_claims=[claim(lfc["TREM2"])])),
              done()]
    run = Run(tmp_path / "run", script, donors=donors)
    subs = run.submissions()
    assert subs[0]["accepted"] is False, subs[0]
    assert any("TREM2's row" in f for f in subs[0]["failures"]), subs[0]
    assert subs[1]["accepted"] is True, subs[1]
    assert run.report.status == "ok" and len(run.report.cell_type_claims) == 1


def test_loop_an_exploratory_result_returns_the_full_caveat_example_to_the_model(tmp_path):
    handle = handle_for((APOE_ENSEMBL, TREM2_ENSEMBL))
    plain = ct_claim(statement="APOE was tested at the donor level in microglia; the result is a computed statistic.",
                     handle=handle, source_tool="sc_pseudobulk_de")
    script = [turn(search()), turn(load_call(("APOE", "TREM2"))),
              turn(call("sc_pseudobulk_de", handle_id=handle, cell_type=MG, case_label="dementia",
                        control_label="normal", genes=[])),
              turn(submit(cell_type_claims=[plain])), done()]
    run = Run(tmp_path, script, donors=standard_donors(4, 4, cells={MG: 15, AS: 12}))
    failures = failures_of(run)
    assert any(caveat_example(CAVEAT_EXPLORATORY) in f for f in failures), failures


def test_loop_the_caveat_is_lifted_at_eight_balanced_donors_per_group(tmp_path):
    handle = handle_for((APOE_ENSEMBL, TREM2_ENSEMBL))
    plain = ct_claim(statement="APOE was tested at the donor level in microglia; the result is a computed statistic.",
                     handle=handle, source_tool="sc_pseudobulk_de")
    script = [turn(search()), turn(load_call(("APOE", "TREM2"))),
              turn(call("sc_pseudobulk_de", handle_id=handle, cell_type=MG, case_label="dementia",
                        control_label="normal", genes=[])),
              turn(submit(cell_type_claims=[plain])), done()]
    run = Run(tmp_path, script, donors=balanced_donors(8))
    view = next(v for v in run.report.results if v["tool"] == "sc_pseudobulk_de")
    summary = view["summary"]
    assert summary["composition_exploratory"] is False and summary["composition_tested"] is True, summary
    assert summary["composition_moved"] is False and summary["composition_caveat"] == "", summary
    assert run.report.status == "ok", failures_of(run)


def test_loop_report_results_keep_full_precision_and_counts_exact(tmp_path):
    handle = handle_for((APOE_ENSEMBL, TREM2_ENSEMBL))
    script = [turn(search()), turn(load_call(("APOE", "TREM2"))),
              turn(call("gene_by_celltype", handle_id=handle, gene="APOE")),
              turn(call("sc_pseudobulk_de", handle_id=handle, cell_type=MG, case_label="dementia",
                        control_label="normal", genes=[])),
              turn(submit(cell_type_claims=[ct_claim(handle=handle)])), done()]
    run = Run(tmp_path, script, donors=standard_donors(4, 4, cells={MG: 15, AS: 12}))
    assert run.report.status == "ok", failures_of(run)
    # The model saw 4 significant figures (17.8 item 3); the user-facing report keeps every digit (wave 5c review).
    for view in run.report.results:
        floats = list(_floats(view["summary"]))
        assert floats, view["tool"]
        assert not all(_four_figures(x) for x in floats), (view["tool"], floats)
    de = next(v for v in run.report.results if v["tool"] == "sc_pseudobulk_de")["summary"]
    assert de["n_case"] == 4 and isinstance(de["n_case"], int)
