"""Agent 8 display rounding (contract 17.8 piece 5.11 item 3 applied to agent 8; 17.6's number rule).

The model sees every float of a transcript-tool result at 4 significant figures; ints, bools, strings, ids and
provenance are exact; the recorded outputs (submit_report checks, findings, report) keep full precision; a number
copied from the display matches, but the row scoping and the statistic-tier rule still hold.

Attacks:
1. through the real loop (FakeLLMClient, fake transcript tools): what reaches the model and the step log is the
   rounded copy, the stored output is the same object the tool returned and is never mutated, findings and the
   report keep full precision;
2. the number check: rounded and full-precision forms accepted, neighbours and sign flips rejected, the whole-number
   rule, coordinates exact, exponents, another row's displayed value, statistics copied in rounded form;
3. edge values: 0.0, -0.0, 1e-300, 9.9995 / 9.99951, NaN and inf, nested lists and tuples, a large output;
4. gene_profile still gets full precision (it calls the tools directly, never through `_capturing`);
5. the 54-tissue GTEx ranking still fits the registry budget after the wrapper.

No network, no database, no API key, no real LLM.
"""
from __future__ import annotations

import copy
import itertools
import json
import math
import socket
from typing import Any

import httpx
import pytest
from pydantic import BaseModel, ConfigDict, Field

from bioagents.agents import transcript_analyst as ta
from bioagents.config import Settings
from bioagents.genomics.cache import GenomicsHTTPClient
from bioagents.llm.fake import FakeLLMClient, text_response, tool_call_response
from bioagents.llm.types import ToolCall
from bioagents.retrieval.embedder import FakeEmbedder
from bioagents.retrieval.session import RetrievalSession
from bioagents.steplog import MemorySink, StepLogger
from bioagents.tools import Tool, ToolContext, ToolRegistry
from bioagents.tools.registry import MAX_CONTENT_CHARS, TRUNCATION_MARKER
from tests.retrieval.helpers import FakeConnectionFactory, make_row
from tests.transcripts.conftest import (  # noqa: F401 - fixtures used by the budget test
    background,
    background_dir,
    fake_time,
    make_client,
    make_identity_client,
)
from tests.transcripts.helpers import Router, hgnc_routes, tst1_hgnc
from tests.transcripts.piece59_helpers import (
    GTEX_GENE,
    GTEX_REF,
    GTEX_TX,
    build_registry,
    gene_medians,
    gtex_ref,
    transcript_medians,
)

HGNC = "HGNC:1111"
TS = "2026-11-07T10:00:00+00:00"
FULL = 6.935416957743869  # displayed 6.935
ENST_A = "ENST00000000001.3"
GTEX_A = "ENST00000000001.2"
ENST_B = "ENST00000000012.1"
_ids = itertools.count(1)


@pytest.fixture(autouse=True)
def _forbid_real_network(monkeypatch: pytest.MonkeyPatch) -> None:
    def deny(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("real network access attempted in an agent-8 rounding test")

    monkeypatch.setattr(socket.socket, "connect", deny)
    monkeypatch.setattr(socket, "create_connection", deny)
    monkeypatch.setattr(socket, "getaddrinfo", deny)


# ------------------------------------------------------------------------------ outputs


def provenance(**parameters: Any) -> dict[str, Any]:
    return {"source": "fake GTEx", "tool_version": "bioagents.transcripts/test", "timestamp": TS,
            "data_release": "v10", "parameters": {"hgnc_id": HGNC, "min_tpm": 0.123456789, **parameters}}


def isoform_output() -> dict[str, Any]:
    return {
        "status": "ok", "hgnc_id": HGNC, "dataset_id": "gtex_v10", "evidence_tier": "database",
        "commercial_use_ok": True, "provenance": provenance(),
        "n_tissues": 54, "chrom_start": 27269932,
        "isoforms": [
            {"transcript_id": GTEX_A, "ensembl_current_id": ENST_A, "median_tpm_max": FULL, "n_dominant": 2},
            {"transcript_id": ENST_B, "ensembl_current_id": None, "median_tpm_max": 3.14159265358979,
             "n_dominant": 0},
        ],
        "dominant_by_tissue": [
            {"tissue": "Brain_Cortex", "dominant": GTEX_A, "dominant_ensembl_current_id": ENST_A,
             "dominant_fraction": 0.7500000001},
            {"tissue": "Liver", "dominant": GTEX_A, "dominant_ensembl_current_id": ENST_A,
             "dominant_fraction": 0.66666666667},
        ],
        "tau": 0.4567891234,
        "nested": {"pair": (1.23456789, 2), "deep": [[1234.5678, -0.000123456789]], "flag": True},
        "p_like": 1.23456e-07,
    }


def regions_output() -> dict[str, Any]:
    return {
        "status": "ok", "hgnc_id": HGNC, "transcript_id": ENST_A, "mane_status": "MANE Select",
        "refseq_match": "NM_000001.1", "gene_model_version": "Ensembl 113",
        "lengths": {"utr5_nt": 16, "cds_nt": 18, "utr3_nt": 10, "cds_fraction": 0.40909090909090906},
        "provenance": provenance(),
    }


def ranking_output() -> dict[str, Any]:
    return {
        "status": "ok", "hgnc_id": HGNC, "dataset_id": "gtex_v10", "provenance": provenance(),
        "tissues": [{"tissue": "Brain_Cortex", "median_tpm": FULL, "rank": 1, "fraction_of_top": 0.123456789},
                    {"tissue": "Liver", "median_tpm": 0.8, "rank": 2, "fraction_of_top": 0.11535}],
        "ranking_statistics": {"tau": 0.87654321},
    }


# ------------------------------------------------------------------------------ 1. _for_model


def test_for_model_rounds_floats_and_keeps_ints_bools_strings_ids_exact():
    shown = ta._for_model(isoform_output())
    assert shown["isoforms"][0]["median_tpm_max"] == 6.935
    assert shown["isoforms"][1]["median_tpm_max"] == 3.142
    assert shown["tau"] == 0.4568
    assert shown["p_like"] == 1.235e-07
    assert shown["n_tissues"] == 54 and type(shown["n_tissues"]) is int
    assert shown["chrom_start"] == 27269932 and type(shown["chrom_start"]) is int
    assert shown["commercial_use_ok"] is True and shown["nested"]["flag"] is True
    assert shown["isoforms"][0]["transcript_id"] == GTEX_A and shown["hgnc_id"] == HGNC
    assert shown["nested"]["pair"] == [1.235, 2] and type(shown["nested"]["pair"][1]) is int
    assert shown["nested"]["deep"] == [[1235.0, -0.0001235]]


def test_for_model_passes_provenance_through_unrounded():
    out = isoform_output()
    shown = ta._for_model(out)
    assert shown["provenance"] == provenance()
    assert shown["provenance"]["parameters"]["min_tpm"] == 0.123456789


def test_for_model_never_mutates_its_input():
    out = isoform_output()
    pristine = copy.deepcopy(out)
    shown = ta._for_model(out)
    assert out == pristine
    assert out["isoforms"][0]["median_tpm_max"] == FULL
    assert shown["isoforms"] is not out["isoforms"] and shown["isoforms"][0] is not out["isoforms"][0]
    assert isinstance(out["nested"]["pair"], tuple)  # the input tuple is not replaced by the list copy


def test_for_model_on_a_non_dict_result():
    assert ta._for_model([FULL, 2, "x", (FULL,)]) == [6.935, 2, "x", [6.935]]
    assert ta._for_model(FULL) == 6.935
    assert ta._for_model("6.935416957743869") == "6.935416957743869"  # strings are never touched
    assert ta._for_model(None) is None


@pytest.mark.parametrize("value, shown", [
    (0.0, 0.0), (1e-300, 1e-300), (9.99951, 10.0), (9.9995, 9.999), (1234.5678, 1235.0),
    (-0.000123456789, -0.0001235), (123456789.0, 123500000.0),
])
def test_for_model_edge_values(value, shown):
    assert ta._for_model({"v": value})["v"] == shown


def test_negative_zero_keeps_its_sign():
    shown = ta._for_model({"v": -0.0})["v"]
    assert shown == 0.0 and math.copysign(1.0, shown) == -1.0


def test_nan_and_inf_are_left_as_is():
    shown = ta._for_model({"nan": float("nan"), "inf": float("inf"), "ninf": [float("-inf")]})
    assert math.isnan(shown["nan"]) and shown["inf"] == math.inf and shown["ninf"] == [-math.inf]


def test_a_large_output_is_rounded_everywhere_and_keeps_its_shape():
    out = {"status": "ok", "rows": [{"i": i, "v": i + 0.123456789} for i in range(5000)]}
    shown = ta._for_model(out)
    assert len(shown["rows"]) == 5000
    assert shown["rows"][4321] == {"i": 4321, "v": 4321.0}
    assert shown["rows"][7] == {"i": 7, "v": 7.123}
    assert out["rows"][7]["v"] == 7.123456789


# ------------------------------------------------------------------------------ 1. the real loop


class GeneIn(BaseModel):
    model_config = ConfigDict(extra="forbid")
    hgnc_id: str = Field(pattern=r"^HGNC:\d+$")


def call(name: str, **arguments: Any) -> ToolCall:
    return ToolCall(id=f"call_r{next(_ids)}", name=name, input=arguments)


def stmt(tool: str, statement: str, tier: str = "database", target: str = HGNC) -> dict[str, Any]:
    return {"tool": tool, "target": target, "statement": statement, "evidence_tier": tier}


def corpus(sql: str, params: Any) -> list[dict[str, Any]]:
    row = make_row(1, text="Two TST1 isoforms are expressed in the human brain.")
    if "<=>" in sql:
        return [dict(row)]
    if isinstance(params, dict) and params.get("chunk_id") == 1:
        return [dict(row)]
    return []


class LoopRun:
    """One analyse_transcripts call with fake transcript tools; keeps what each tool returned and recorded."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Any, results: list[dict[str, Any]]) -> None:
        self.returned: dict[str, list[dict[str, Any]]] = {}
        self.recorders: list[ta.ToolOutputs] = []
        recorders = self.recorders

        class SpyOutputs(ta.ToolOutputs):
            def __init__(self) -> None:
                super().__init__()
                recorders.append(self)

        def fake(name: str, make: Any) -> Tool:
            def fn(args: BaseModel, ctx: ToolContext) -> Any:
                out = make()
                self.returned.setdefault(name, []).append(out)
                return out
            return Tool(name=name, description=f"fake {name}", input_model=GeneIn, fn=fn)

        tools = [fake("isoform_usage_gtex", isoform_output), fake("get_transcript_regions", regions_output),
                 fake("tissue_expression_ranking", ranking_output)]
        monkeypatch.setattr(ta, "make_transcript_tools", lambda *a, **k: tools)
        monkeypatch.setattr(ta, "ToolOutputs", SpyOutputs)

        self.iso_call = call("isoform_usage_gtex", hgnc_id=HGNC)
        self.reg_call = call("get_transcript_regions", hgnc_id=HGNC)
        self.rank_call = call("tissue_expression_ranking", hgnc_id=HGNC)
        script = [
            tool_call_response(call("vector_search", query="TST1 isoforms")),
            tool_call_response(self.iso_call, self.reg_call, self.rank_call),
            tool_call_response(call("submit_report", status="ok", message="", results=results, claims=[])),
            text_response("Done."),
        ]
        self.fake = FakeLLMClient(script)
        self.sink = MemorySink()
        identity_http = GenomicsHTTPClient(
            None, transport=httpx.MockTransport(Router(hgnc_routes(tst1_hgnc()))), min_interval_s=0.0,
            sleep=lambda s: None, clock=lambda: 0.0, rng=lambda: 0.5)
        try:
            self.report = ta.analyse_transcripts(
                self.fake, FakeConnectionFactory(corpus), FakeEmbedder(), identity_http, identity_http,
                "Describe the isoforms of TST1.", gene="TST1", settings=Settings(), session=RetrievalSession(),
                cache_dir=tmp_path, logger=StepLogger("run-rounding", [self.sink]))
        finally:
            identity_http.close()

    def content_for(self, tool_call: ToolCall) -> str:
        for message in self.fake.requests[-1].messages:
            if message.role == "user" and isinstance(message.content, list):
                for block in message.content:
                    if block.get("type") == "tool_result" and block.get("tool_use_id") == tool_call.id:
                        return block["content"]
        raise AssertionError(f"no tool_result for {tool_call.name}")

    def submissions(self) -> list[dict[str, Any]]:
        found = []
        for message in self.fake.requests[-1].messages:
            if message.role == "user" and isinstance(message.content, list):
                for block in message.content:
                    if block.get("type") != "tool_result":
                        continue
                    try:
                        payload = json.loads(block["content"])
                    except (TypeError, ValueError):
                        continue
                    if isinstance(payload, dict) and "accepted" in payload:
                        found.append(payload)
        return found


LOOP_RESULTS = [
    stmt("isoform_usage_gtex", "GTEx lists a highest median of 6.935 TPM for this isoform.", target=ENST_A),
    stmt("isoform_usage_gtex", "GTEx lists a highest median of 6.935416957743869 TPM for this isoform.",
         target=ENST_A),
    stmt("tissue_expression_ranking", "Brain cortex has a GTEx median of 6.94 TPM."),
    stmt("tissue_expression_ranking", "The computed fraction of the top tissue for Liver is 0.1154.",
         tier="computational_prediction"),
    stmt("get_transcript_regions", "The MANE Select transcript has a CDS of 18 nt.", target=ENST_A),
]


@pytest.fixture
def loop_run(monkeypatch, tmp_path) -> LoopRun:
    return LoopRun(monkeypatch, tmp_path, LOOP_RESULTS)


def test_loop_accepts_numbers_copied_from_the_display_and_at_full_precision(loop_run):
    assert loop_run.submissions()[-1]["accepted"] is True, loop_run.submissions()
    assert loop_run.report.status == "ok", loop_run.report.message
    assert [r.statement for r in loop_run.report.results] == [r["statement"] for r in LOOP_RESULTS]
    assert "6.935416957743869" in loop_run.report.results[1].statement


def test_the_model_receives_floats_at_4_significant_figures_with_ids_counts_and_provenance_exact(loop_run):
    content = loop_run.content_for(loop_run.iso_call)
    seen = json.loads(content)
    assert "6.935416957743869" not in content and "3.14159265358979" not in content
    assert seen["isoforms"][0]["median_tpm_max"] == 6.935
    assert seen["isoforms"][1]["median_tpm_max"] == 3.142
    assert seen["dominant_by_tissue"][1]["dominant_fraction"] == 0.6667
    assert seen["tau"] == 0.4568 and seen["p_like"] == 1.235e-07
    assert seen["nested"] == {"pair": [1.235, 2], "deep": [[1235.0, -0.0001235]], "flag": True}
    assert seen["n_tissues"] == 54 and seen["chrom_start"] == 27269932
    assert seen["isoforms"][0]["transcript_id"] == GTEX_A and seen["isoforms"][0]["ensembl_current_id"] == ENST_A
    assert seen["provenance"] == provenance()  # 0.123456789 kept: provenance is passed through
    ranking = json.loads(loop_run.content_for(loop_run.rank_call))
    assert ranking["tissues"][0]["median_tpm"] == 6.935 and ranking["tissues"][0]["fraction_of_top"] == 0.1235
    assert ranking["tissues"][0]["rank"] == 1 and ranking["ranking_statistics"]["tau"] == 0.8765


def test_the_step_log_records_the_rounded_copy(loop_run):
    steps = [r for r in loop_run.sink.records if r.kind == "tool" and r.name == "isoform_usage_gtex"]
    assert len(steps) == 1
    logged = steps[0].output
    assert isinstance(logged, str) and "6.935416957743869" not in logged
    assert logged == loop_run.content_for(loop_run.iso_call)
    assert json.loads(logged)["isoforms"][0]["median_tpm_max"] == 6.935


def test_stored_outputs_are_the_full_precision_objects_the_tool_returned_and_are_not_mutated(loop_run):
    assert len(loop_run.recorders) == 1
    recorded = loop_run.recorders[0].ok("isoform_usage_gtex")
    assert len(recorded) == 1
    args, stored = recorded[0]
    assert args == {"hgnc_id": HGNC}
    assert stored is loop_run.returned["isoform_usage_gtex"][0]  # the same dict, shared with the tool
    assert stored == isoform_output()  # and still full precision after rounding and the checks ran
    assert stored["isoforms"][0]["median_tpm_max"] == FULL
    assert isinstance(stored["nested"]["pair"], tuple)


def test_findings_keep_full_precision(loop_run):
    facts = {f.payload["fact"]: f for f in loop_run.report.findings}
    assert set(facts) == {"mane_regions", "gtex_dominant_isoform"}
    regions = facts["mane_regions"]
    assert regions.payload["lengths"]["cds_fraction"] == 0.40909090909090906
    assert regions.provenance.parameters["min_tpm"] == 0.123456789
    for finding in loop_run.report.findings:
        assert finding.evidence_tier == "database"


def test_loop_rejects_a_neighbour_of_the_displayed_value(monkeypatch, tmp_path):
    run = LoopRun(monkeypatch, tmp_path, [
        stmt("isoform_usage_gtex", "GTEx lists a highest median of 6.936 TPM for this isoform.", target=ENST_A)])
    assert run.report.status == "error"
    failures = run.submissions()[-1]["failures"]
    assert any("6.936" in f for f in failures), failures


# ------------------------------------------------------------------------------ 2. the number check


def num_output() -> dict[str, Any]:
    return {
        "status": "ok", "hgnc_id": HGNC, "dataset_id": "gtex_v10",
        "provenance": provenance(secret=5.55555555),
        "summary": {"median_tpm": FULL, "big": 1234.5678, "near_ten": 9.99951, "below_ten": 9.9995, "zero": 0.0,
                    "tiny": 1e-300, "small_neg": -0.000123456789, "p_like": 1.23456e-07, "chrom_start": 27269932,
                    "double_round": 2.4449, "n_tissues": 54, "nested": [[(4.56789123,)]]},
        "tau": 0.4567891234,
        "isoforms": [
            {"transcript_id": GTEX_A, "ensembl_current_id": ENST_A, "median_tpm_max": 3.14159265358979},
            {"transcript_id": ENST_B, "ensembl_current_id": None, "median_tpm_max": 8.24681357},
        ],
    }


def failures(statement: str, *, tool: str = "isoform_usage_gtex", target: str = HGNC, tier: str = "database",
             output: dict[str, Any] | None = None) -> list[str]:
    outputs = ta.ToolOutputs()
    outputs.record(tool, {"hgnc_id": HGNC}, output if output is not None else num_output())
    item = ta.ToolStatement(tool=tool, target=target, statement=statement, evidence_tier=tier)
    return ta._result_failures([item], outputs)


def number_failures(statement: str, **kw: Any) -> list[str]:
    return [f for f in failures(statement, **kw) if "number(s)" in f and "do not appear" in f]


@pytest.mark.parametrize("written", ["6.935", "6.94", "6.9", "6.935416957743869", "6.9354"])
def test_rounded_forms_of_the_value_are_accepted(written):
    assert number_failures(f"The median is {written} TPM.") == []


@pytest.mark.parametrize("written", ["6.936", "6.93", "7", "6.934", "-6.935", "−6.935", "6.8"])
def test_neighbours_whole_numbers_and_sign_flips_are_rejected(written):
    assert number_failures(f"The median is {written} TPM.") != []


@pytest.mark.parametrize("written, ok", [
    ("1235", True),  # displayed 1235.0, a whole number equal to the display
    ("1,235", True),
    ("1235.0", True),
    ("1234.6", True),  # full precision at one decimal
    ("1234.57", True),
    ("1234", False),  # neither the value nor the display
    ("1236", False),
    ("1234.5", False),
])
def test_a_four_digit_value_follows_the_whole_number_rule_against_the_display(written, ok):
    assert (number_failures(f"The value is {written} here.") == []) is ok


@pytest.mark.parametrize("written, ok", [("27269932", True), ("27270000", False), ("27269930", False),
                                         ("2.727e7", False), ("27,269,932", True)])
def test_coordinates_are_exact(written, ok):
    assert (number_failures(f"The start is at position {written} on the chromosome.") == []) is ok


@pytest.mark.parametrize("written, ok", [("1.235e-07", True), ("1.23456e-07", True), ("1.24e-07", False),
                                         ("1.234e-07", False), ("-1.235e-07", False)])
def test_exponent_forms_must_equal_the_value_or_the_display(written, ok):
    assert (number_failures(f"The value is {written} here.") == []) is ok


@pytest.mark.parametrize("written, ok", [("-0.0001235", True), ("-0.000123456789", True), ("0.0001235", False),
                                         ("-0.0001234", False)])
def test_small_negative_values_keep_the_sign_rule(written, ok):
    assert (number_failures(f"The value is {written} here.") == []) is ok


@pytest.mark.parametrize("written, ok", [("0", True), ("0.0", True), ("1e-300", True), ("54", True),
                                         ("4.568", True), ("4.56789123", True)])
def test_zero_tiny_counts_and_nested_tuples(written, ok):
    assert (number_failures(f"The value is {written} here.") == []) is ok


@pytest.mark.parametrize("written, ok", [
    ("10", True),  # 9.99951 displays as 10.0: a whole display, so the whole number is the displayed value
    ("10.0", True),
    ("10.00", True),
    ("9.9995", True),  # either value at four decimals
    ("9.999", True),  # 9.9995 is displayed as 9.999 (binary 9.99949999...)
    ("10.01", False),
    ("9.998", False),
])
def test_values_next_to_ten(written, ok):
    assert (number_failures(f"The value is {written} here.") == []) is ok


def test_ten_is_not_accepted_when_the_only_value_near_it_displays_as_a_non_whole_number():
    out = {"status": "ok", "hgnc_id": HGNC, "summary": {"below_ten": 9.9995}}
    assert ta._for_model(out)["summary"]["below_ten"] == 9.999
    assert number_failures("The value is 10 here.", output=out) != []
    assert number_failures("The value is 10.00 here.", output=out) == []  # 9.9995 at two decimals, 17.6


def test_negative_zero_as_displayed_is_accepted():
    out = {"status": "ok", "hgnc_id": HGNC, "summary": {"v": -0.0}}
    assert number_failures("The value is -0.0 here.", output=out) == []


def test_provenance_numbers_never_back_a_statement_in_either_form():
    assert number_failures("The value is 5.556 here.") != []
    assert number_failures("The value is 5.55555555 here.") != []


def test_double_rounding_through_the_display_is_not_a_match():
    # 2.4449 is displayed as 2.445; 17.6 (unchanged by 17.8 item 3) matches "a value that rounds to it at the
    # statement's own decimal places". 2.4449 at two decimals is 2.44, so "2.45" is a rounding of the display, not
    # of the value, and must be refused. "2.445" (the display itself) and "2.44" (the value) are fine.
    assert number_failures("The value is 2.445 here.") == []
    assert number_failures("The value is 2.44 here.") == []
    assert number_failures("The value is 2.45 here.") != []


# row scoping with rounded leaves


def test_a_displayed_value_of_another_row_is_rejected():
    assert number_failures("The isoform median is 3.142 TPM.", target=ENST_A) == []
    assert number_failures("The isoform median is 3.142 TPM.", target="ENST00000000012") != []
    assert number_failures("The isoform median is 8.247 TPM.", target="ENST00000000012") == []
    assert number_failures("The isoform median is 8.247 TPM.", target=ENST_A) != []
    assert number_failures("The isoform median is 8.24681357 TPM.", target=ENST_A) != []


def test_a_gene_level_statement_cannot_quote_a_row_value_in_either_form():
    assert number_failures("The isoform median is 3.142 TPM.") != []
    assert number_failures("The isoform median is 3.14159265358979 TPM.") != []


def test_a_displayed_value_from_another_target_s_result_is_rejected():
    outputs = ta.ToolOutputs()
    other = num_output()
    other["hgnc_id"] = "HGNC:2222"
    other["summary"]["median_tpm"] = 1.98765432
    outputs.record("isoform_usage_gtex", {"hgnc_id": "HGNC:2222"}, other)
    mine = num_output()
    outputs.record("isoform_usage_gtex", {"hgnc_id": HGNC}, mine)
    item = ta.ToolStatement(tool="isoform_usage_gtex", target=HGNC, statement="The median is 1.988 TPM.",
                            evidence_tier="database")
    found = ta._result_failures([item], outputs)
    assert any("do not appear" in f for f in found), found


# statistic tier with rounded leaves


def test_a_statistic_copied_in_its_rounded_form_is_still_a_statistic():
    found = failures("The value for this gene is 0.4568.")
    assert any("quotes a statistic" in f for f in found), found
    found = failures("The value for this gene is 0.4567891234.")
    assert any("quotes a statistic" in f for f in found), found
    assert failures("The computed value for this gene is 0.4568.", tier="computational_prediction") == []


def test_a_ranking_statistic_in_rounded_form_needs_the_prediction_tier():
    found = failures("Brain cortex has a fraction of 0.1235.", tool="tissue_expression_ranking",
                     output=ranking_output())
    assert any("quotes a statistic" in f for f in found), found
    assert failures("Brain cortex has a computed fraction of 0.1235.", tool="tissue_expression_ranking",
                    output=ranking_output(), tier="computational_prediction") == []
    # the GTEx median in the same row is a database value, in either form
    assert failures("Brain cortex has a GTEx median of 6.935 TPM.", tool="tissue_expression_ranking",
                    output=ranking_output()) == []


def test_view_failures_does_not_mutate_the_recorded_output():
    out = num_output()
    pristine = copy.deepcopy(out)
    failures("The median is 6.935 TPM.", output=out)
    assert out == pristine


# ------------------------------------------------------------------------------ 4. gene_profile: full precision


def test_gene_profile_gets_full_precision_from_both_transcript_tools(monkeypatch, tmp_path):
    from tests.agents.gene_profile_helpers import V1, World, run_profile

    world = World()
    world.gtex["tissues"][0]["median_tpm"] = 3015.4271828
    world.gtex["tissues"][1]["fraction_of_top"] = 0.414765432
    world.isoforms[V1]["hit_fraction"] = 0.428571428571
    run = run_profile(monkeypatch, tmp_path, world)
    sections = run.profile.sections
    tissues = sections.tissue_ranking.data["tissues"]
    assert tissues[0]["median_tpm"] == 3015.4271828
    assert tissues[1]["fraction_of_top"] == 0.414765432
    assert sections.variants[0].isoform_map.data["hit_fraction"] == 0.428571428571
    steps = [r for r in run.sink.records if r.kind == "tool" and r.name == "tissue_expression_ranking"]
    assert steps and steps[0].output["tissues"][0]["median_tpm"] == 3015.4271828


def test_the_real_ranking_tool_returns_full_precision_and_a_4_figure_message(build, ctx):
    # The GTEx layer already gives medians at 3 decimals (pre-existing), so 1234.567 is the full value here.
    medians = {"Brain_Cortex": 1234.567, "Liver": 3.142}
    isoforms = {"Brain_Cortex": {GTEX_A: 900.123, ENST_B: 334.444}, "Liver": {GTEX_A: 1.0, ENST_B: 2.142}}
    registry, _, _ = build(routes=_routes(medians, isoforms))
    result = registry.execute("tissue_expression_ranking", RANK_ARGS, ctx)
    assert result.ok is True, result.content
    rows = {r["tissue"]: r for r in result.data["tissues"]}
    assert rows["Brain_Cortex"]["median_tpm"] == 1234.567  # unwrapped (gene_profile's path): not display-rounded
    assert "1234.567" in result.content
    assert "(1235 TPM)" in result.data["message"]  # the summary sentence uses :.4g


# ------------------------------------------------------------------------------ 5. the 54-tissue budget

RANK_ARGS = {"hgnc_id": HGNC, "dataset_id": "gtex_v10"}
GTEX_54 = (
    "Adipose_Subcutaneous Adipose_Visceral_Omentum Adrenal_Gland Artery_Aorta Artery_Coronary Artery_Tibial Bladder "
    "Brain_Amygdala Brain_Anterior_cingulate_cortex_BA24 Brain_Caudate_basal_ganglia Brain_Cerebellar_Hemisphere "
    "Brain_Cerebellum Brain_Cortex Brain_Frontal_Cortex_BA9 Brain_Hippocampus Brain_Hypothalamus "
    "Brain_Nucleus_accumbens_basal_ganglia Brain_Putamen_basal_ganglia Brain_Spinal_cord_cervical_c-1 "
    "Brain_Substantia_nigra Breast_Mammary_Tissue Cells_Cultured_fibroblasts Cells_EBV-transformed_lymphocytes "
    "Cervix_Ectocervix Cervix_Endocervix Colon_Sigmoid Colon_Transverse Esophagus_Gastroesophageal_Junction "
    "Esophagus_Mucosa Esophagus_Muscularis Fallopian_Tube Heart_Atrial_Appendage Heart_Left_Ventricle Kidney_Cortex "
    "Kidney_Medulla Liver Lung Minor_Salivary_Gland Muscle_Skeletal Nerve_Tibial Ovary Pancreas Pituitary Prostate "
    "Skin_Not_Sun_Exposed_Suprapubic Skin_Sun_Exposed_Lower_leg Small_Intestine_Terminal_Ileum Spleen Stomach Testis "
    "Thyroid Uterus Vagina Whole_Blood"
).split()


def _routes(medians: dict[str, float], isoforms: dict[str, dict[str, float]]) -> dict[str, Any]:
    return {GTEX_REF: gtex_ref(symbol="TST1"), GTEX_GENE: gene_medians(medians, symbol="TST1"),
            GTEX_TX: transcript_medians(isoforms, symbol="TST1")}


@pytest.fixture
def ctx() -> ToolContext:
    return ToolContext(run_id="run-rounding-budget")


@pytest.fixture
def build(make_client, make_identity_client, background_dir):  # noqa: F811 - fixtures imported above
    def _build(**kw: Any):
        return build_registry(make_client, make_identity_client, background_dir, **kw)

    return _build


def test_54_ranked_tissues_still_fit_whole_through_the_capturing_wrapper(build, ctx):
    assert len(GTEX_54) == 54
    tissues = {name: 1000.0 - i - 0.123 for i, name in enumerate(GTEX_54)}  # GTEx layer keeps 3 decimals
    isoforms = {t: {GTEX_A: round(v * 0.712345678, 3), ENST_B: round(v * 0.287654321, 3)} for t, v in tissues.items()}
    raw, _, _ = build(routes=_routes(tissues, isoforms))
    plain = raw.execute("tissue_expression_ranking", RANK_ARGS, ctx)
    assert plain.ok is True, plain.content

    registry, _, _ = build(routes=_routes(tissues, isoforms))
    outputs = ta.ToolOutputs()
    wrapped = ToolRegistry()
    wrapped.register(ta._capturing(registry.get("tissue_expression_ranking"), outputs, lambda: 0.0))
    result = wrapped.execute("tissue_expression_ranking", RANK_ARGS, ctx)
    assert result.ok is True and len(result.content) <= MAX_CONTENT_CHARS
    assert TRUNCATION_MARKER not in result.content
    assert len(result.content) <= len(plain.content)  # rounding only shortens
    parsed = json.loads(result.content)
    assert len(parsed["tissues"]) == 54 and "tissues_truncated" not in parsed
    top = parsed["tissues"][0]
    assert top["median_tpm"] == 999.9 and top["rank"] == 1
    assert "999.877" not in result.content
    (_, stored), = outputs.ok("tissue_expression_ranking")
    assert stored["tissues"][0]["median_tpm"] == 999.877
    assert len(stored["tissues"]) == 54
    assert "(999.9 TPM)" in stored["message"]
    assert stored["message"] == parsed["message"]  # strings are never rounded
