"""Agent 9 round-2 review fixes (contract 15.12), pinned as regressions.

* A cell-type claim is checked against the ONE ledger record it names: every number must be in that record's
  summary (not another record of the run, not its provenance), gene_by_celltype claims use no comparison words,
  sc_pseudobulk_de claims say computed (predicted is still accepted), carry the composition caveat when the guard
  is set, and are refused for an unmeasured gene. Labels with digits ("L2/3 IT") are not read as numbers.
  Since contract 17.8 the DE fixtures record a cleared composition test by default (the only case that lifts the
  composition caveat); tests/agents/test_singlecell_5_11.py covers the cases that require it.
* Literature claims go through agent 3's `verify_claim` and the metadata-only rule, failing closed without a
  database (no DSN in the failure); a metadata citation on a cell-type claim must equal the database column.
* Banned and absence wording apply to literature claims; "AD" (case-sensitive) counts as rewording "dementia".
* Findings state the mean_log_norm unit, ln(1 + counts per 10,000).
* SIGN RULE (implemented in parallel; the tests marked below fail until it lands).

The guard is driven directly with hand-built ledger records, so each case is exact; no network, LLM or database.
"""
from __future__ import annotations

from decimal import Decimal
from typing import Any

import pytest

from bioagents.agents import singlecell_analyst as sa
from bioagents.agents.singlecell_analyst import MEAN_LOG_NORM_UNIT, findings_from_results
from bioagents.genomics.ids import GeneIdentity
from bioagents.retrieval.session import RetrievalSession
from bioagents.singlecell.pseudobulk import AGE_BAND_NOTE, GUARD_BOTH_MOVE
from bioagents.singlecell.tools import ResultRecord
from tests.retrieval.helpers import FakeConnectionFactory, make_chunk
from tests.singlecell.helpers import APOE_ENSEMBL, make_dataset

MG = "microglial cell"
H1, H2 = "sch_0123456789abcdef", "sch_fedcba9876543210"
APOE = GeneIdentity(hgnc_id="HGNC:613", symbol="APOE", ensembl_id=APOE_ENSEMBL)
CHUNK_APOE = "APOE is highly expressed in astrocytes and microglia in the human cortex."
CHUNK_AD = "APOE4 raises Alzheimer disease risk in human carriers."
QUOTE_APOE = "APOE is highly expressed in astrocytes and microglia"
DOC_ID = 101  # make_chunk(1) belongs to document 101
DSN_SECRET = "s3cret-pw"
DSN = f"postgresql://bio:{DSN_SECRET}@127.0.0.1:5432/bioagents"
SIGN_RULE = "SIGN RULE (contract 15.12) is being implemented in parallel; expected to fail until it lands"


# ------------------------------------------------------------------------------ builders


def gbc_record(handle: str = H1, cell_type: str = MG, *, n_cells: int = 50, frac: float = 0.42,
               labels: tuple[str, ...] = ("dementia", "normal"), **extra: Any) -> ResultRecord:
    row = {"cell_type": cell_type, "n_cells": n_cells, "n_donors": 6, "frac_expressing": frac,
           "mean_log_norm": 0.731}
    return ResultRecord(run_id="r", tool="gene_by_celltype", handle_id=handle, dataset=make_dataset(),
                        primary_data=True, genes=(APOE,), cell_types=(cell_type,), disease_labels=labels,
                        summary={"rows": [row]}, **extra)


def de_record(*, lfc: float = 1.25, measured: bool = True, guard: str = "", handle: str = H1,
              composition_cleared: bool = True) -> ResultRecord:
    row = {"hgnc_id": "HGNC:613", "ensembl_id": APOE_ENSEMBL, "symbol": "APOE", "measured": measured,
           "log2_fold_change": lfc, "fdr": 0.031, "composition_guard": guard}
    summary = {"cell_type": MG, "genes": [row], "covariates_used": ["cov_sex"], "notes": [AGE_BAND_NOTE]}
    if composition_cleared:
        # Contract 17.8 item 2: a non-exploratory composition test with a p-value that found no shift is the only
        # case that lifts the composition caveat, so these fixtures record one (moved when the gene guard is set),
        # keeping each test about what it was written to check (signs, wording, the 15.6 guard).
        summary.update({"composition_available": True, "composition_exploratory": False,
                        "composition_tested": True, "composition_moved": bool(guard), "composition_caveat": ""})
    return ResultRecord(run_id="r", tool="sc_pseudobulk_de", handle_id=handle, dataset=make_dataset(),
                        primary_data=True, genes=(APOE,), cell_types=(MG,), disease_labels=("dementia", "normal"),
                        summary=summary)


def quote(chunk_id: int = 1, text: str = QUOTE_APOE) -> dict[str, Any]:
    return {"kind": "quote", "chunk_id": chunk_id, "quote": text}


def meta(value: str, field: str = "pub_year") -> dict[str, Any]:
    return {"kind": "metadata", "document_id": DOC_ID, "field": field, "value": value}


def ct(statement: str, *, source_tool: str = "gene_by_celltype", cell_type: str = MG, handle: str = H1,
       citations: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    return {"statement": statement, "gene": "APOE", "cell_type": cell_type, "handle_id": handle,
            "source_tool": source_tool, "citations": citations or [quote()]}


def lit(statement: str, *citations: dict[str, Any]) -> dict[str, Any]:
    return {"statement": statement, "citations": list(citations) or [quote()]}


def document_row(**overrides: Any) -> dict[str, Any]:
    row = {"id": DOC_ID, "source": "pubmed", "title": "Paper 1", "authors": [], "journal": "Journal of Tests",
           "pub_year": 2023, "doi": "10.1000/test.1", "pmid": "30000001", "pmcid": None}
    row.update(overrides)
    return row


def doc_factory() -> FakeConnectionFactory:
    def respond(sql: str, params: Any) -> list[dict[str, Any]]:
        if "FROM documents WHERE id" in sql and isinstance(params, (tuple, list)) and params[0] == DOC_ID:
            return [document_row()]
        return []

    return FakeConnectionFactory(respond)


def _session() -> RetrievalSession:
    session = RetrievalSession()
    session.record([make_chunk(1, text=CHUNK_APOE), make_chunk(3, text=CHUNK_AD)])
    return session


def failures(records: list[ResultRecord], *, cell_type_claims=(), claims=(), message: str = "Scope: one dataset.",
             conn_factory: Any = "doc") -> list[str]:
    args = sa.SubmitReportInput(status="ok", message=message, claims=list(claims),
                                cell_type_claims=list(cell_type_claims))
    factory = doc_factory() if conn_factory == "doc" else conn_factory
    return sa._submission_failures(args, _session(), records, lambda: True, factory)


def _raising_factory() -> Any:
    raise RuntimeError(f"could not connect to {DSN}")


# ------------------------------------------------------------------------------ numbers against the named record


def test_the_correct_numbers_of_the_matched_record_pass():
    statement = "APOE had a raw count above zero in 0.42 of 50 microglial cells across 6 donors."
    assert failures([gbc_record()], cell_type_claims=[ct(statement)]) == []


def test_a_number_not_in_the_matched_record_is_rejected():
    found = failures([gbc_record()], cell_type_claims=[ct("APOE had a raw count above zero in 0.97 of the cells.")])
    assert any("the number(s) 0.97 do not appear in the gene_by_celltype result it names" in f for f in found), found


def test_a_number_only_in_a_different_record_of_the_same_run_is_rejected():
    records = [gbc_record(H1, n_cells=50), gbc_record(H2, n_cells=77)]
    found = failures(records, cell_type_claims=[ct("APOE had counts in 77 microglial cells.", handle=H1)])
    assert any("77" in f and "do not appear" in f for f in found), found
    assert failures(records, cell_type_claims=[ct("APOE had counts in 77 microglial cells.", handle=H2)]) == []


@pytest.mark.parametrize("number", ["4242", "2026"])
def test_a_number_only_in_provenance_is_rejected(number):
    record = gbc_record(sha256="4242" + "a" * 60, timestamp="2026-11-04T09:31:00+00:00")
    found = failures([record], cell_type_claims=[ct(f"APOE had counts in {number} microglial cells.")])
    assert any(number in f and "do not appear" in f for f in found), found


def test_a_cell_type_label_with_digits_is_not_read_as_numbers():
    label = "L2/3 IT"
    statement = f"APOE had a raw count above zero in 0.42 of 50 {label} cells."
    assert failures([gbc_record(cell_type=label)], cell_type_claims=[ct(statement, cell_type=label)]) == []


@pytest.mark.parametrize(
    "statement",
    ["APOE had counts in microglial cells of case donors.",
     "APOE had counts in microglial cells of control donors.",
     "APOE was higher in microglial cells.",
     "APOE was lower in microglial cells.",
     "APOE was increased in microglial cells.",
     "APOE was decreased in microglial cells.",
     "APOE differed in microglial cells.",
     "APOE was significantly present in microglial cells.",
     "APOE changed in microglial cells.",
     "APOE was upregulated in microglial cells.",
     "APOE was down-regulated in microglial cells."],
)
def test_each_comparison_word_is_rejected_on_a_gene_by_celltype_claim(statement):
    found = failures([gbc_record()], cell_type_claims=[ct(statement)])
    assert any("gene_by_celltype makes no comparison" in f for f in found), found


# ------------------------------------------------------------------------------ pseudobulk claims


COMPUTED = "APOE was computed to be higher in microglial cells of dementia donors (log2 fold change 1.25)."
CAVEAT = f" The difference {GUARD_BOTH_MOVE}."


def test_a_pseudobulk_claim_without_predicted_or_computed_is_rejected():
    statement = "APOE was higher in microglial cells of dementia donors (log2 fold change 1.25)."
    found = failures([de_record()], cell_type_claims=[ct(statement, source_tool="sc_pseudobulk_de")])
    # Contract 17.8 item 4: the error asks for "computed" ("predicted" is still accepted, never asked for).
    assert any("say 'computed'" in f for f in found), found
    assert found == [f for f in found if "computed statistic" in f], found  # the only failure is the wording


def test_a_pseudobulk_claim_without_the_caveat_when_the_guard_is_set_is_rejected():
    found = failures([de_record(guard=GUARD_BOTH_MOVE)],
                     cell_type_claims=[ct(COMPUTED, source_tool="sc_pseudobulk_de")])
    assert any(f"must say the difference '{GUARD_BOTH_MOVE}'" in f for f in found), found


def test_a_pseudobulk_claim_with_the_caveat_when_the_guard_is_set_is_accepted():
    assert failures([de_record(guard=GUARD_BOTH_MOVE)],
                    cell_type_claims=[ct(COMPUTED + CAVEAT, source_tool="sc_pseudobulk_de")]) == []


def test_a_pseudobulk_claim_without_the_caveat_when_the_guard_is_empty_is_accepted():
    # Holds when composition cleared the cell type (17.8 item 2); otherwise a composition caveat is required.
    assert failures([de_record(guard="")], cell_type_claims=[ct(COMPUTED, source_tool="sc_pseudobulk_de")]) == []
    found = failures([de_record(guard="", composition_cleared=False)],
                     cell_type_claims=[ct(COMPUTED, source_tool="sc_pseudobulk_de")])
    assert any("a composition caveat is required" in f for f in found), found


def test_a_claim_about_an_unmeasured_gene_is_rejected():
    statement = "APOE was computed in microglial cells of dementia donors."
    found = failures([de_record(measured=False)], cell_type_claims=[ct(statement, source_tool="sc_pseudobulk_de")])
    assert any("was not measured in this sc_pseudobulk_de result" in f for f in found), found


# ------------------------------------------------------------------------------ metadata on a cell-type claim


def test_a_metadata_citation_with_a_wrong_value_on_a_cell_type_claim_is_rejected():
    found = failures([gbc_record()], cell_type_claims=[ct("APOE had counts in microglial cells.",
                                                          citations=[quote(), meta("2021")])])
    assert any(f"metadata citation for document_id {DOC_ID} failed" in f and "does not match" in f
               for f in found), found


def test_a_metadata_citation_with_the_right_value_on_a_cell_type_claim_passes():
    assert failures([gbc_record()], cell_type_claims=[ct("APOE had counts in microglial cells.",
                                                         citations=[quote(), meta("2023")])]) == []


# ------------------------------------------------------------------------------ literature claims: agent 3's checks


def test_a_literature_metadata_value_that_differs_from_the_database_is_rejected():
    found = failures([], claims=[lit("The paper was published in 2021.", meta("2021"))])
    assert any(f"metadata value does not match document {DOC_ID} pub_year" in f for f in found), found


def test_a_correct_pub_year_literature_claim_is_accepted():
    assert failures([], claims=[lit("The paper was published in 2023.", meta("2023"))]) == []


def test_a_metadata_only_claim_asserting_a_finding_is_rejected():
    found = failures([], claims=[lit("The paper published in 2023 reports APOE in microglia.", meta("2023"))])
    assert any("statement says more than the cited document record" in f for f in found), found


def test_a_number_in_a_literature_claim_that_is_not_in_its_quote_is_rejected():
    found = failures([], claims=[lit("A paper reports APOE expression in 3 cell types.")])
    assert any("statement contains a number that is not in its quotes or metadata values" in f for f in found), found


@pytest.mark.parametrize("conn_factory", [None, _raising_factory], ids=["no_factory", "factory_raises"])
def test_literature_claims_without_a_working_database_are_rejected_and_no_dsn_leaks(conn_factory):
    found = failures([], claims=[lit("A paper reports APOE expression in astrocytes and microglia.")],
                     conn_factory=conn_factory)
    assert any("no database connection is available" in f for f in found), found
    text = repr(found)
    assert DSN_SECRET not in text and "postgresql://" not in text and "127.0.0.1" not in text


@pytest.mark.parametrize("conn_factory", [None, _raising_factory], ids=["no_factory", "factory_raises"])
def test_a_metadata_citation_on_a_cell_type_claim_without_a_database_is_rejected(conn_factory):
    found = failures([gbc_record()], cell_type_claims=[ct("APOE had counts in microglial cells.",
                                                          citations=[quote(), meta("2023")])],
                     conn_factory=conn_factory)
    assert any(f"document_id {DOC_ID}: no database connection is available" in f for f in found), found
    assert DSN_SECRET not in repr(found)


def test_a_submission_with_no_literature_or_metadata_needs_no_database():
    assert failures([gbc_record()], cell_type_claims=[ct("APOE had counts in microglial cells.")],
                    conn_factory=None) == []


def test_the_submit_tool_uses_its_conn_factory():
    from bioagents.singlecell.tools import ResultLedger
    from bioagents.tools import ToolContext

    ledger = ResultLedger()
    sink: list[Any] = []
    tool = sa.make_submit_report_tool(_session(), ledger, sink, search_ran=lambda: True, conn_factory=None)
    out = tool.fn(sa.SubmitReportInput(status="ok", message="", cell_type_claims=[],
                                       claims=[lit("A paper reports APOE in astrocytes.")]),
                  ToolContext(run_id="r"))
    assert out["accepted"] is False and sink == []
    factory = doc_factory()
    tool = sa.make_submit_report_tool(_session(), ledger, sink, search_ran=lambda: True, conn_factory=factory)
    out = tool.fn(sa.SubmitReportInput(status="ok", message="", cell_type_claims=[],
                                       claims=[lit("The paper was published in 2023.", meta("2023"))]),
                  ToolContext(run_id="r"))
    assert out["accepted"] is True, out
    assert factory.connections and all(c.closed for c in factory.connections)


# ------------------------------------------------------------------------------ wording on literature claims


@pytest.mark.parametrize(
    ("statement", "word"),
    [("A paper reports APOE is absent from oligodendrocytes.", "absent"),
     ("A paper proves APOE expression in astrocytes and microglia.", "proves")],
)
def test_banned_or_absence_wording_in_a_literature_claim_is_rejected(statement, word):
    found = failures([gbc_record()], claims=[lit(statement)])
    assert any(f.startswith("claims[0]") and word in f.lower() for f in found), found


def test_a_literature_claim_may_say_alzheimer_when_its_quote_does():
    claim = lit("A paper links APOE to Alzheimer disease risk.", quote(3, "APOE4 raises Alzheimer disease risk"))
    assert failures([gbc_record()], claims=[claim]) == []  # the dataset says "dementia"; the paper may say Alzheimer


def test_ad_is_rejected_in_a_cell_type_claim_when_the_labels_say_dementia():
    found = failures([gbc_record()], cell_type_claims=[ct("APOE had counts in microglial cells of AD donors.")])
    assert any(f.startswith("cell_type_claims[0]") and "Alzheimer disease or AD" in f for f in found), found


def test_ad_is_rejected_in_the_message_when_the_labels_say_dementia():
    found = failures([gbc_record()], cell_type_claims=[ct("APOE had counts in microglial cells.")],
                     message="Scope: one dataset of AD donors.")
    assert any(f.startswith("message") and "AD" in f for f in found), found


def test_lowercase_ad_is_not_the_abbreviation():
    assert failures([gbc_record()], cell_type_claims=[ct("APOE counts in microglial cells, read with no ad hoc filter.")],
                    message="Scope: one dataset, no ad hoc filtering.") == []


def test_ad_is_allowed_when_the_dataset_labels_say_alzheimer():
    record = gbc_record(labels=("Alzheimer disease", "normal"))
    assert failures([record], cell_type_claims=[ct("APOE had counts in microglial cells of AD donors.")]) == []


# ------------------------------------------------------------------------------ finding unit


def test_the_finding_statement_and_payload_carry_the_mean_log_norm_unit():
    assert MEAN_LOG_NORM_UNIT == "ln(1 + counts per 10,000)"
    found = findings_from_results([gbc_record()], run_id="r")
    assert found
    for finding in found:
        assert MEAN_LOG_NORM_UNIT in finding.statement
        assert finding.payload["mean_log_norm_unit"] == MEAN_LOG_NORM_UNIT


# ------------------------------------------------------------------------------ SIGN RULE (15.12, in parallel)


def _de_claim(statement: str) -> dict[str, Any]:
    return ct(statement, source_tool="sc_pseudobulk_de")


def test_sign_rule_minus_in_the_statement_against_a_positive_result_is_rejected():
    found = failures([de_record(lfc=1.25)], cell_type_claims=[_de_claim(
        "APOE was computed in microglial cells with log2 fold change -1.25.")])
    assert found, f"-1.25 accepted against +1.25. {SIGN_RULE}"


def test_sign_rule_positive_statement_against_a_negative_result_is_rejected():
    found = failures([de_record(lfc=-1.25)], cell_type_claims=[_de_claim(
        "APOE was computed in microglial cells with log2 fold change 1.25.")])
    assert found, f"1.25 accepted against -1.25. {SIGN_RULE}"


def test_sign_rule_unicode_minus_matches_a_negative_result():
    assert failures([de_record(lfc=-1.25)], cell_type_claims=[_de_claim(
        "APOE was computed in microglial cells with log2 fold change −1.25.")]) == []


def test_sign_rule_matching_signs_pass():
    assert failures([de_record(lfc=1.25)], cell_type_claims=[_de_claim(
        "APOE was computed in microglial cells with log2 fold change 1.25.")]) == []
    assert failures([de_record(lfc=-1.25)], cell_type_claims=[_de_claim(
        "APOE was computed in microglial cells with log2 fold change -1.25.")]) == []


def test_sign_rule_an_age_range_is_not_a_negative_number():
    statement = "APOE was computed in microglial cells with age modelled in bands such as 60-69."
    assert failures([de_record()], cell_type_claims=[_de_claim(statement)]) == []


# ---------------------------------------------------- contract 18.34, decided for agent 9 and pinned here
#
# The same `_number_in` exists in four agents and the decision is NOT the same in all of them. Agent 9 keeps
# a range's right-hand side readable, because its OWN output carries the age bands as free text
# (`AGE_BAND_NOTE`, "age band 2: 60-69") and the test above requires a statement quoting one to be accepted.
# So it cannot take agent 5's and agent 6's fail-closed direction; the identifier fix is narrowed instead.
# Agent 9 has TWO readers of a result's numbers -- `_number_in` and `_result_numbers` behind `_rounds_to` --
# and fixing only the first leaves the hole fully open through the second, so both are pinned here.
# Do not flatten this into agent 5's decision.

UUID_IN_OUTPUT = '{"collection_id": "1ca90a2d-2943-483d-b678-b809bf464c30"}'  # the real SEA-AD collection id


@pytest.mark.parametrize(
    "number,haystack",
    [
        ("2943", UUID_IN_OUTPUT),
        ("483", UUID_IN_OUTPUT),
        ("678", UUID_IN_OUTPUT),
        ("2222", '{"dataset_id": "11111111-2222-4333-8444-555555555555"}'),
        ("4333", '{"dataset_id": "11111111-2222-4333-8444-555555555555"}'),
        ("6", '{"gene_name": "IL-6"}'),
        ("11", '{"x": "2026-11-06"}'),
    ],
)
def test_a_hyphenated_identifier_in_agent_9_output_donates_no_number_to_number_in(number, haystack):
    assert sa._number_in(number, haystack) is False, (number, haystack)


@pytest.mark.parametrize("number,haystack", [("2943", UUID_IN_OUTPUT), ("483", UUID_IN_OUTPUT)])
def test_a_hyphenated_identifier_donates_no_number_through_result_numbers_either(number, haystack):
    """The second reader: `_rounds_to` reads a result's numbers through `_result_numbers`.

    A fix applied only to `_number_in` would leave this path wide open, which is why 18.34 is one function
    in four files PLUS a second variant inside this one.
    """
    assert sa._result_numbers(haystack) == []
    assert sa._rounds_to(number, sa._result_numbers(haystack)) is False


def test_agent_9_keeps_a_range_right_hand_side_readable_because_its_age_bands_are_free_text():
    assert sa._number_in("69", f'{{"notes": ["{AGE_BAND_NOTE}"]}}') is True
    assert sa._number_in("60", f'{{"notes": ["{AGE_BAND_NOTE}"]}}') is True
    assert sa._number_in("-69", f'{{"notes": ["{AGE_BAND_NOTE}"]}}') is False  # never a negative value
    assert sa._result_numbers('"age band 2: 60-69"') == [Decimal("2"), Decimal("60"), Decimal("69")]


def test_the_sign_rule_survives_the_identifier_fix():
    assert sa._number_in("-1.25", '{"log2_fold_change": -1.25}') is True
    assert sa._number_in("1.25", '{"log2_fold_change": -1.25}') is False
    assert sa._result_numbers('{"log2_fold_change": -1.25, "n": 12}') == [Decimal("-1.25"), Decimal("12")]
