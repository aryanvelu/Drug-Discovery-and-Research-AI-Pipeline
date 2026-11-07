"""Agent 9: the literature-unavailable status and rounded-number matching (contract 17.5).

Literature unavailable: `literature_status: "unavailable"` is accepted only after at least one vector_search raised
an LLMError and none completed. It is refused when vector_search was never attempted, when one completed, or when
the failure was not an LLMError. Under it, no literature claims; cell-type claims need no quote naming the gene,
but every other check (tool result, numbers, wording, citations given) still runs. The reason records the error
type only, never the provider's message. not_found is allowed after a failed attempt.

Rounded numbers: "95" matches 95.0, "0.2936" matches 0.29358, "1.3" does not match -1.25, "-69" does not match the
band "60-69", and a number that is only in provenance or only in another record never matches.

The guard is driven directly with hand-built ledger records where each case must be exact; a few cases go through
the real loop (FakeLLMClient, a raising or flaky embedder, a fake connection factory, httpx.MockTransport, a
synthetic H5AD). No network, database or API key.
"""
from __future__ import annotations

import itertools
import json
from typing import Any

import pytest
from pydantic import BaseModel

from bioagents.agents import singlecell_analyst as sa
from bioagents.agents.singlecell_analyst import SingleCellReport, analyse_single_cell
from bioagents.config import Settings
from bioagents.dossier.tools import make_dossier_lookup_tool
from bioagents.genomics.ids import GeneIdentity
from bioagents.llm.errors import LLMAuthError, LLMError, LLMRateLimitError, LLMServerError
from bioagents.llm.fake import FakeLLMClient, text_response, tool_call_response
from bioagents.llm.types import ToolCall
from bioagents.retrieval import make_document_metadata_tool, make_get_chunk_tool, make_vector_search_tool
from bioagents.retrieval.embedder import FakeEmbedder
from bioagents.retrieval.session import RetrievalSession
from bioagents.singlecell.tools import ResultLedger, ResultRecord, handle_id_for, make_singlecell_tools
from bioagents.steplog import MemorySink, StepLogger
from bioagents.tools import Tool, ToolContext, ToolRegistry
from bioagents.tools.registry import strict_budget
from tests.retrieval.helpers import FakeConnectionFactory, make_chunk, make_row
from tests.singlecell.harness import ScEnv
from tests.singlecell.helpers import APOE_ENSEMBL, DATASET_ID, VERSION_ID, cxg_record, make_dataset
from tests.singlecell.pb_helpers import standard_donors, write_donor_file

MG = "microglial cell"
H1, H2 = "sch_0123456789abcdef", "sch_fedcba9876543210"
APOE = GeneIdentity(hgnc_id="HGNC:613", symbol="APOE", ensembl_id=APOE_ENSEMBL)
CHUNK_APOE = "APOE is highly expressed in astrocytes and microglia in the human cortex."
QUOTE_APOE = "APOE is highly expressed in astrocytes and microglia"
PROVIDER_SECRET = "acct_9f8e7d-sk-proj-LEAKME"
REASON = "vector_search was attempted 1 time(s) and failed each time with an infrastructure error (LLMAuthError)"
NO_NUMBERS = "APOE had a raw count above zero in some microglial cells of this dataset."


# ------------------------------------------------------------------------------------------ builders


def gbc_record(handle: str = H1, *, frac: float = 0.42, n_cells: int = 50, n_donors: int = 6,
               labels: tuple[str, ...] = ("dementia", "normal"), **extra: Any) -> ResultRecord:
    row = {"cell_type": MG, "n_cells": n_cells, "n_donors": n_donors, "frac_expressing": frac,
           "mean_log_norm": 0.731}
    return ResultRecord(run_id="r", tool="gene_by_celltype", handle_id=handle, dataset=extra.pop("dataset",
                        make_dataset()), primary_data=True, genes=(APOE,), cell_types=(MG,), disease_labels=labels,
                        summary={"rows": [row], **extra.pop("summary_extra", {})}, **extra)


def de_record(*, lfc: float = -1.25, handle: str = H1, notes: list[str] | None = None) -> ResultRecord:
    row = {"hgnc_id": "HGNC:613", "ensembl_id": APOE_ENSEMBL, "symbol": "APOE", "measured": True,
           "log2_fold_change": lfc, "fdr": 0.031, "composition_guard": ""}
    # A cleared composition test (non-exploratory, p-value, no shift), the one case where contract 17.8 item 2
    # lifts the composition caveat, so these tests stay about rounding, signs and wording.
    summary: dict[str, Any] = {"cell_type": MG, "genes": [row], "composition_available": True,
                               "composition_exploratory": False, "composition_tested": True,
                               "composition_moved": False, "composition_caveat": ""}
    if notes is not None:
        summary["notes"] = notes
    return ResultRecord(run_id="r", tool="sc_pseudobulk_de", handle_id=handle, dataset=make_dataset(),
                        primary_data=True, genes=(APOE,), cell_types=(MG,), disease_labels=("dementia", "normal"),
                        summary=summary)


def quote(chunk_id: int = 1, text: str = QUOTE_APOE) -> dict[str, Any]:
    return {"kind": "quote", "chunk_id": chunk_id, "quote": text}


def ct(statement: str = NO_NUMBERS, *, citations: list[dict[str, Any]] | None = None, handle: str = H1,
       source_tool: str = "gene_by_celltype", gene: str = "APOE", cell_type: str = MG) -> dict[str, Any]:
    return {"statement": statement, "gene": gene, "cell_type": cell_type, "handle_id": handle,
            "source_tool": source_tool, "citations": [] if citations is None else citations}


def lit(statement: str = "A paper reports APOE expression in microglia.") -> dict[str, Any]:
    return {"statement": statement, "citations": [quote()]}


def session() -> RetrievalSession:
    s = RetrievalSession()
    s.record([make_chunk(1, text=CHUNK_APOE)])
    return s


def failures(records: list[ResultRecord], *, status: str = "ok", cell_type_claims=(), claims=(),
             literature_status: str = "available", reason: str | None = REASON, searched: bool = False,
             message: str = "Scope: one dataset.", sess: RetrievalSession | None = None) -> list[str]:
    args = sa.SubmitReportInput(status=status, message=message, claims=list(claims),
                                cell_type_claims=list(cell_type_claims), literature_status=literature_status)
    return sa._submission_failures(args, sess if sess is not None else RetrievalSession(), records,
                                   lambda: searched, None, lambda: reason)


def numbers_fail(statement: str, records: list[ResultRecord], **kw: Any) -> list[str]:
    """Failures of one cell-type claim with literature available and a verified gene-naming quote."""
    return failures(records, cell_type_claims=[ct(statement, citations=[quote()], **kw)], sess=session(),
                    searched=True, reason=None)


# ------------------------------------------------------------------------------------------ the state


def test_no_attempt_gives_no_unavailable_reason():
    assert sa._LiteratureState().unavailable_reason() is None


def test_one_failed_attempt_gives_a_reason_naming_the_error_type_only():
    state = sa._LiteratureState()
    state.failed(LLMAuthError(f"credit_balance_exhausted for {PROVIDER_SECRET}"))
    reason = state.unavailable_reason()
    assert reason is not None
    assert "LLMAuthError" in reason and "1 time(s)" in reason
    assert PROVIDER_SECRET not in reason and "credit_balance" not in reason


def test_several_failures_are_counted_and_their_types_listed_once_each():
    state = sa._LiteratureState()
    for exc in (LLMRateLimitError("x"), LLMRateLimitError("y"), LLMServerError("z")):
        state.failed(exc)
    reason = state.unavailable_reason()
    assert "3 time(s)" in reason and "LLMRateLimitError, LLMServerError" in reason


@pytest.mark.parametrize("order", ["fail_then_complete", "complete_then_fail"])
def test_a_completed_search_cancels_unavailable_whatever_the_order(order):
    state = sa._LiteratureState()
    if order == "fail_then_complete":
        state.failed(LLMAuthError("x"))
        state.searched.set()
    else:
        state.searched.set()
        state.failed(LLMAuthError("x"))
    assert state.unavailable_reason() is None


def _wrapped(raises: BaseException | None) -> tuple[Tool, sa._LiteratureState]:
    class In(BaseModel):
        model_config = {"extra": "forbid"}

    def fn(args: BaseModel, ctx: ToolContext) -> Any:
        if raises is not None:
            raise raises
        return []

    state = sa._LiteratureState()
    tool = Tool(name="vector_search", description="d", input_model=In, fn=fn)
    return sa._marking_search_tool(tool, state.searched, state), state


def test_the_search_wrapper_records_an_llm_error_and_still_raises_it():
    tool, state = _wrapped(LLMAuthError(PROVIDER_SECRET))
    with pytest.raises(LLMAuthError):
        tool.fn(None, ToolContext(run_id="r"))
    assert not state.searched.is_set()
    assert "LLMAuthError" in state.unavailable_reason()
    assert PROVIDER_SECRET not in state.unavailable_reason()


@pytest.mark.parametrize("exc", [RuntimeError("database connection failed"), ValueError("bad"),
                                 TimeoutError("vector_search ran out of time")])
def test_a_failure_that_is_not_an_llm_error_never_justifies_unavailable(exc):
    tool, state = _wrapped(exc)
    with pytest.raises(type(exc)):
        tool.fn(None, ToolContext(run_id="r"))
    assert state.unavailable_reason() is None and not state.searched.is_set()


def test_a_completed_search_through_the_wrapper_marks_searched():
    tool, state = _wrapped(None)
    assert tool.fn(None, ToolContext(run_id="r")) == []
    assert state.searched.is_set() and state.unavailable_reason() is None


# ------------------------------------------------------------------------------------------ the gate


def test_unavailable_without_any_failed_attempt_is_refused():
    found = failures([gbc_record()], cell_type_claims=[ct()], literature_status="unavailable", reason=None)
    assert len(found) == 1 and "only after vector_search was attempted" in found[0]


def test_unavailable_after_a_completed_search_is_refused_through_the_state():
    state = sa._LiteratureState()
    state.failed(LLMAuthError("x"))
    state.searched.set()
    args = sa.SubmitReportInput(status="ok", message="", claims=[], cell_type_claims=[ct()],
                                literature_status="unavailable")
    found = sa._submission_failures(args, RetrievalSession(), [gbc_record()], state.searched.is_set, None,
                                    state.unavailable_reason)
    assert found and "only after vector_search was attempted" in found[0]


def test_unavailable_with_a_literature_claim_is_refused():
    found = failures([gbc_record()], claims=[lit()], cell_type_claims=[ct()], literature_status="unavailable")
    assert found == ['literature_status "unavailable" must not carry literature claims']


def test_unavailable_accepts_a_tool_backed_cell_type_claim_with_no_citation():
    assert failures([gbc_record()], cell_type_claims=[ct()], literature_status="unavailable") == []


def test_unavailable_still_checks_the_numbers_against_the_named_result():
    found = failures([gbc_record(frac=0.42)], cell_type_claims=[ct("APOE had counts in 0.97 of microglial cells.")],
                     literature_status="unavailable")
    assert any("0.97" in f and "do not appear" in f for f in found), found


def test_unavailable_still_needs_a_matching_tool_result():
    found = failures([gbc_record(H1)], cell_type_claims=[ct(handle=H2)], literature_status="unavailable")
    assert any(f"no gene_by_celltype result for handle {H2}" in f for f in found), found


def test_unavailable_still_refuses_a_claim_with_no_tool_result_at_all():
    found = failures([], cell_type_claims=[ct()], literature_status="unavailable")
    assert found and "was returned in this run" in found[0]


@pytest.mark.parametrize("statement,needle", [
    ("APOE expression in microglial cells proves a role in disease.", "proves"),
    ("APOE is absent from these microglial cells.", "absent"),
    ("APOE had counts in microglial cells of Alzheimer donors.", "Alzheimer"),
    ("APOE was higher in microglial cells of case donors.", "case"),
])
def test_unavailable_still_applies_every_wording_rule(statement, needle):
    found = failures([gbc_record()], cell_type_claims=[ct(statement)], literature_status="unavailable")
    assert found and any(needle.lower() in f.lower() for f in found), found


def test_unavailable_still_checks_the_message_wording():
    found = failures([gbc_record()], cell_type_claims=[ct()], literature_status="unavailable",
                     message="This confirms the AD signal.")
    assert any(f.startswith("message:") for f in found), found


def test_unavailable_still_rejects_a_citation_to_a_chunk_that_was_not_retrieved():
    found = failures([gbc_record()], cell_type_claims=[ct(citations=[quote(chunk_id=99)])],
                     literature_status="unavailable")
    assert any("chunk_id 99 was not retrieved" in f for f in found), found


def test_unavailable_still_refuses_a_pseudobulk_claim_without_predicted_wording():
    found = failures([de_record(lfc=-1.25)],
                     cell_type_claims=[ct("APOE log2 fold change was -1.25 in microglial cells.",
                                          source_tool="sc_pseudobulk_de")],
                     literature_status="unavailable")
    # Contract 17.8 item 4: the error now asks for "computed" only.
    assert any("say 'computed'" in f and "computed statistic" in f for f in found), found


def test_unavailable_with_ok_and_no_claims_is_refused():
    found = failures([gbc_record()], literature_status="unavailable")
    assert found == ["ok needs at least one claim or cell_type_claim"]


def test_not_found_is_allowed_after_a_failed_attempt_with_unavailable():
    assert failures([], status="not_found", literature_status="unavailable", searched=False) == []


def test_not_found_without_unavailable_and_without_a_completed_search_is_refused_with_a_hint():
    found = failures([], status="not_found", literature_status="available", searched=False)
    assert len(found) == 1 and "none has completed" in found[0] and 'literature_status "unavailable"' in found[0]


def test_not_found_with_unavailable_but_no_failed_attempt_is_refused():
    found = failures([], status="not_found", literature_status="unavailable", reason=None)
    assert found and "only after vector_search was attempted" in found[0]


def test_not_found_with_unavailable_must_not_carry_claims():
    found = failures([gbc_record()], status="not_found", literature_status="unavailable", cell_type_claims=[ct()])
    assert found == ["not_found must not carry claims"]


def test_with_literature_available_a_claim_without_citations_still_fails_with_a_hint():
    found = failures([gbc_record()], cell_type_claims=[ct()], literature_status="available")
    assert len(found) == 1 and "needs at least one citation" in found[0]
    assert 'set literature_status "unavailable"' in found[0]


# ------------------------------------------------------------------------------------------ rounded numbers


def test_95_matches_95_point_0():
    assert numbers_fail("APOE had counts in 95 microglial cells.", [gbc_record(n_cells=95.0)]) == []


def test_0_2936_matches_0_29358():
    assert numbers_fail("APOE had counts in 0.2936 of microglial cells.", [gbc_record(frac=0.29358)]) == []


@pytest.mark.parametrize("written", ["0.29", "0.294", "0.2936", "0.29358"])
def test_every_rounding_of_the_value_matches(written):
    assert numbers_fail(f"APOE had counts in {written} of microglial cells.", [gbc_record(frac=0.29358)]) == []


@pytest.mark.parametrize("written", ["0.3", "0.30", "0.2935", "0.28", "0.293581", "29.358", "0.4"])  # "0.3": one significant digit (17.6)
def test_a_number_that_is_not_a_rounding_of_the_value_is_rejected(written):
    found = numbers_fail(f"APOE had counts in {written} of microglial cells.", [gbc_record(frac=0.29358)])
    assert any(written in f and "do not appear" in f for f in found), found


def test_1_3_does_not_match_minus_1_25():
    found = numbers_fail("A computed log2 fold change of 1.3 for APOE in microglial cells.", [de_record(lfc=-1.25)],
                         source_tool="sc_pseudobulk_de")
    assert any("1.3" in f and "do not appear" in f for f in found), found


@pytest.mark.parametrize("written", ["-1.3", "−1.3", "-1.25"])
def test_minus_1_3_matches_minus_1_25(written):
    found = numbers_fail(f"A computed log2 fold change of {written} for APOE in microglial cells.",
                         [de_record(lfc=-1.25)], source_tool="sc_pseudobulk_de")
    assert found == [], found


def test_minus_1_3_does_not_match_plus_1_25():
    found = numbers_fail("A computed log2 fold change of -1.3 for APOE in microglial cells.", [de_record(lfc=1.25)],
                         source_tool="sc_pseudobulk_de")
    assert any("-1.3" in f for f in found), found


def test_minus_69_does_not_match_the_age_band_60_69():
    record = de_record(lfc=0.5, notes=["donors aged 60-69 were banded"])
    found = numbers_fail("A computed log2 fold change of -69 for APOE in microglial cells.", [record],
                         source_tool="sc_pseudobulk_de")
    assert any("-69" in f and "do not appear" in f for f in found), found


def test_minus_69_point_4_does_not_round_onto_the_age_band_either():
    record = de_record(lfc=0.5, notes=["donors aged 60-69 were banded"])
    found = numbers_fail("A computed log2 fold change of -69.0 for APOE in microglial cells.", [record],
                         source_tool="sc_pseudobulk_de")
    assert any("-69.0" in f for f in found), found


@pytest.mark.parametrize("statement_number,where", [
    ("95", {"sha256": "95.04"}),
    ("77", {"dataset": make_dataset(title="SEA-AD batch 77.4")}),
    ("2026", {"timestamp": "2026.2-11-04T09:31:00+00:00"}),
])
def test_a_number_only_in_provenance_never_matches_even_rounded(statement_number, where):
    record = gbc_record(**where)
    found = numbers_fail(f"APOE had counts in {statement_number} microglial cells.", [record])
    assert any(statement_number in f and "do not appear" in f for f in found), found


def test_a_number_only_in_another_record_never_matches_even_rounded():
    records = [gbc_record(H1, frac=0.29358), gbc_record(H2, frac=0.5)]
    statement = "APOE had counts in 0.29 of microglial cells."
    found = numbers_fail(statement, records, handle=H2)
    assert any("0.29" in f and "do not appear" in f for f in found), found
    assert numbers_fail(statement, records, handle=H1) == []


def test_rounds_to_directly():
    from decimal import Decimal

    values = [Decimal("95.0"), Decimal("0.29358"), Decimal("-1.25")]
    assert sa._rounds_to("95", values)
    assert sa._rounds_to("0.2936", values)
    assert sa._rounds_to("-1.3", values)
    assert not sa._rounds_to("1.3", [Decimal("-1.25")])
    assert not sa._rounds_to("-1.3", [Decimal("1.25")])
    assert not sa._rounds_to("not-a-number", values)


# ------------------------------------------------------------------------------------------ through the real loop


_ids = itertools.count(1)


def call(name: str, **arguments: Any) -> ToolCall:
    return ToolCall(id=f"call_{next(_ids)}", name=name, input=arguments)


def handle() -> str:
    s = Settings()
    return handle_id_for(VERSION_ID, [APOE_ENSEMBL], None, s.sc_max_cells, s.random_seed)


def submit(status: str = "ok", *, literature_status: str = "available", claims=None, cell_type_claims=None):
    return call("submit_report", status=status, message="Scope: one dataset.", claims=claims or [],
                cell_type_claims=cell_type_claims or [], literature_status=literature_status)


class RaisingEmbedder(FakeEmbedder):
    """Fails the first `fail` calls with an LLM error carrying a provider message, then works."""

    def __init__(self, fail: int = 10**6, exc: type[LLMError] = LLMAuthError) -> None:
        super().__init__()
        self.remaining = fail
        self.exc = exc
        self.calls = 0

    def embed(self, texts: list[str]) -> list[list[float]]:
        self.calls += 1
        if self.remaining > 0:
            self.remaining -= 1
            raise self.exc(f"credit_balance_exhausted on account {PROVIDER_SECRET}")
        return super().embed(texts)


def corpus(sql: str, params: Any) -> list[dict[str, Any]]:
    row = make_row(1, text=CHUNK_APOE)
    if "<=>" in sql:
        return [dict(row)]
    if isinstance(params, dict) and params.get("chunk_id") == 1:
        return [dict(row)]
    return []


class LoopRun:
    def __init__(self, tmp_path, script: list[Any], *, embedder: Any) -> None:
        body = write_donor_file(tmp_path / "src" / "f.h5ad", standard_donors(4, 4)).read_bytes()
        env = ScEnv(tmp_path, records=[cxg_record(filesize=len(body))], files={VERSION_ID: body})
        self.sink = MemorySink()
        self.fake = FakeLLMClient(script)
        self.embedder = embedder
        try:
            self.report: SingleCellReport = analyse_single_cell(
                self.fake, FakeConnectionFactory(corpus), embedder, env.http, env.cxg_http,
                "Which brain cell types express APOE?", settings=env.settings, session=RetrievalSession(),
                cache_dir=env.cache_dir, logger=StepLogger("run-lit", [self.sink]),
                download_kwargs=env.support.download_kwargs,
            )
        finally:
            env.close()

    def submissions(self) -> list[dict[str, Any]]:
        out = []
        for message in self.fake.requests[-1].messages:
            if message.role == "user" and isinstance(message.content, list):
                for block in message.content:
                    if block.get("type") != "tool_result":
                        continue
                    try:
                        payload = json.loads(block["content"])
                    except (ValueError, TypeError):
                        continue
                    if isinstance(payload, dict) and "accepted" in payload:
                        out.append(payload)
        return out


def loop_script(*searches: ToolCall, final: ToolCall) -> list[Any]:
    return [*(tool_call_response(s) for s in searches),
            tool_call_response(call("load_sc_dataset", dataset_id=DATASET_ID, genes=["APOE"])),
            tool_call_response(call("gene_by_celltype", handle_id=handle(), gene="APOE")),
            tool_call_response(final), text_response("Finished.")]


def test_loop_a_failed_search_then_unavailable_gives_an_ok_report_with_the_error_type_recorded(tmp_path):
    claim = ct(handle=handle())
    run = LoopRun(tmp_path, loop_script(call("vector_search", query="APOE microglia"),
                                        final=submit(literature_status="unavailable", cell_type_claims=[claim])),
                  embedder=RaisingEmbedder())
    report = run.report
    assert report.status == "ok", (report.message, run.submissions())
    assert report.literature_status == "unavailable"
    assert "LLMAuthError" in report.literature_note and "1 time(s)" in report.literature_note
    assert PROVIDER_SECRET not in report.literature_note and PROVIDER_SECRET not in report.message
    assert report.claims == [] and len(report.cell_type_claims) == 1
    assert report.findings and all(f.evidence_tier == "database" for f in report.findings)


def test_loop_unavailable_without_any_search_attempt_is_refused(tmp_path):
    claim = ct(handle=handle())
    run = LoopRun(tmp_path, loop_script(final=submit(literature_status="unavailable", cell_type_claims=[claim])),
                  embedder=RaisingEmbedder())
    assert run.report.status == "error"
    assert run.report.cell_type_claims == [] and run.report.findings == []
    subs = run.submissions()
    assert subs and subs[-1]["accepted"] is False
    assert "only after vector_search was attempted" in subs[-1]["failures"][0]
    assert run.embedder.calls == 0


def test_loop_unavailable_after_one_failed_and_one_completed_search_is_refused(tmp_path):
    claim = ct(handle=handle())
    run = LoopRun(tmp_path, loop_script(call("vector_search", query="APOE microglia"),
                                        call("vector_search", query="APOE microglia single cell"),
                                        final=submit(literature_status="unavailable", cell_type_claims=[claim])),
                  embedder=RaisingEmbedder(fail=1))
    assert run.embedder.calls == 2
    assert run.report.status == "error"
    assert run.submissions()[-1]["accepted"] is False
    assert run.report.literature_status == "available"


def test_loop_not_found_after_a_failed_search_is_allowed_with_unavailable(tmp_path):
    run = LoopRun(tmp_path, loop_script(call("vector_search", query="APOE microglia"),
                                        final=submit("not_found", literature_status="unavailable")),
                  embedder=RaisingEmbedder(exc=LLMRateLimitError))
    assert run.report.status == "not_found", run.submissions()
    assert run.report.literature_status == "unavailable"
    assert "LLMRateLimitError" in run.report.literature_note
    assert run.report.findings == []


def test_loop_not_found_after_a_failed_search_without_unavailable_is_refused(tmp_path):
    run = LoopRun(tmp_path, loop_script(call("vector_search", query="APOE microglia"),
                                        final=submit("not_found")),
                  embedder=RaisingEmbedder())
    assert run.report.status == "error"
    failure = run.submissions()[-1]["failures"][0]
    assert "none has completed" in failure and 'literature_status "unavailable"' in failure


def test_loop_every_search_attempt_is_logged_even_when_it_fails(tmp_path):
    claim = ct(handle=handle())
    run = LoopRun(tmp_path, loop_script(call("vector_search", query="APOE microglia"),
                                        final=submit(literature_status="unavailable", cell_type_claims=[claim])),
                  embedder=RaisingEmbedder())
    searches = [r for r in run.sink.records if r.name == "vector_search"]
    assert len(searches) == 1
    assert searches[0].inputs.get("query") == "APOE microglia" and searches[0].duration_ms >= 0


# ------------------------------------------------------------------------------------------ agent 9's registry


def test_agent_nine_registry_sends_the_new_tools_strict_within_the_budget(tmp_path):
    env = ScEnv(tmp_path, records=[])
    try:
        session_ = RetrievalSession()
        factory = FakeConnectionFactory(corpus)
        registry = ToolRegistry()
        for tool in make_singlecell_tools(env.support):
            registry.register(tool)
        registry.register(sa._marking_search_tool(make_vector_search_tool(factory, FakeEmbedder(), session_),
                                                  sa._LiteratureState().searched))
        registry.register(make_get_chunk_tool(factory, session_))
        registry.register(make_document_metadata_tool(factory, session_))
        registry.register(make_dossier_lookup_tool(factory))
        registry.register(sa.make_submit_report_tool(session_, ResultLedger(), []))
        specs = registry.specs()
    finally:
        env.close()
    by_name = {s.name: s for s in specs}
    assert by_name["submit_report"].strict is True
    # Contract 18.24: the compiled-grammar ceiling may send compare_cell_types and expression_across_body
    # non-strict (find_sc_datasets' required filters made its schema larger); their arguments are still validated
    # in code before the body runs (rule 4), so only API-side schema enforcement is lost.
    assert "compare_cell_types" in by_name
    assert "expression_across_body" in by_name
    assert strict_budget(specs).fits
    literature_status = by_name["submit_report"].input_schema["properties"]["literature_status"]
    assert set(literature_status["enum"]) == {"available", "unavailable"}
