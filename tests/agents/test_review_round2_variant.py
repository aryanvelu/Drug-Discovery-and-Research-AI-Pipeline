"""Agent 7 round-2 review fixes (contract 15.12), pinned as regressions.

* Literature claims go through agent 3's `verify_claim` and `metadata_only_reason`: a metadata value must equal the
  document's database column, a metadata-only claim may state only the bibliographic fact, every number must be in
  the claim's evidence. Without a working connection factory claims fail closed, and the failure never carries
  driver text (a DSN could leak). A submission without claims needs no database.
* A quoted label is exempt from the banned-word check only when a tool returned exactly that label, under that
  source, in this run. `banned_words` with no mapping (the package's own templates) still exempts every quote.
* Evidence and outcomes that arrive after a tool's deadline are not recorded.
* "invalid" no longer justifies status "refused".

Edges only are fake: FakeLLMClient, FakeEmbedder, a fake connection factory, the in-memory variant services.
No network, database or API key.
"""
from __future__ import annotations

import socket
from typing import Any

import httpx
import pytest
from pydantic import BaseModel, ConfigDict

from bioagents.agents import variant_interpreter as vi
from bioagents.retrieval.session import RetrievalSession
from bioagents.tools import Tool, ToolContext, ToolRegistry
from bioagents.variants import gnomad_http_client, variant_http_client
from bioagents.variants import tools as variant_tools
from bioagents.variants.evidence import summarise_evidence
from bioagents.variants.models import banned_words
from tests.agents.test_variant_interpreter import (
    CHUNK_1,
    SETTINGS,
    Corpus,
    Run,
    claim,
    done,
    normalise,
    quote_cite,
    search,
    submit,
    summarise,
    turn,
)
from tests.retrieval.helpers import make_chunk, make_row
from tests.variants import payloads as p
from tests.variants.conftest import FIXED_NOW, FakeTime
from tests.variants.structure_fakes import StructureVariantApi

DSN_SECRET = "s3cret-pw"
DSN = f"postgresql://bio:{DSN_SECRET}@127.0.0.1:5432/bioagents"
DOC_ID = 101  # make_row(1) belongs to document 101


@pytest.fixture(autouse=True)
def _forbid_real_network(monkeypatch: pytest.MonkeyPatch) -> None:
    def deny(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("real network access attempted in an agent 7 round-2 test")

    monkeypatch.setattr(socket.socket, "connect", deny)
    monkeypatch.setattr(socket, "create_connection", deny)
    monkeypatch.setattr(socket, "getaddrinfo", deny)


# ------------------------------------------------------------------------------ helpers


def document_row(**overrides: Any) -> dict[str, Any]:
    row = {"id": DOC_ID, "source": "pubmed", "title": "Paper 1", "authors": [], "journal": "Journal of Tests",
           "pub_year": 2023, "doi": "10.1000/test.1", "pmid": "30000001", "pmcid": None}
    row.update(overrides)
    return row


class DocCorpus(Corpus):
    """The default retrieval corpus that also answers agent 3's documents SELECT with one row."""

    def __init__(self, document: dict[str, Any] | None = None) -> None:
        super().__init__(hits=[make_row(1, text=CHUNK_1)])
        self.document = document or document_row()

    def __call__(self, sql: str, params: Any) -> list[dict[str, Any]]:
        if "FROM documents WHERE id" in sql:
            wanted = params[0] if isinstance(params, (tuple, list)) else None
            return [dict(self.document)] if wanted == self.document["id"] else []
        return super().__call__(sql, params)


def meta(value: str, field: str = "pub_year", document_id: int = DOC_ID) -> dict[str, Any]:
    return {"kind": "metadata", "document_id": document_id, "field": field, "value": value}


def submit_run(*claims: dict[str, Any], message: str = "Evidence summary for one variant.",
               corpus: Any = None) -> Run:
    return Run([turn(search()), turn(normalise()), turn(summarise()),
                turn(submit(claims=list(claims), message=message)), done()],
               corpus=corpus if corpus is not None else DocCorpus())


def failures(run: Run) -> list[str]:
    payload = run.last_payload()
    assert payload["accepted"] is False, payload
    return payload["failures"]


def accepted(run: Run) -> bool:
    return run.last_payload()["accepted"] is True


# ------------------------------------------------------------------------------ agent 3's checks in a full run


def test_a_metadata_value_that_differs_from_the_database_column_is_rejected():
    run = submit_run(claim(meta("2021"), statement="The paper was published in 2021."))
    found = failures(run)
    assert any(f"metadata value does not match document {DOC_ID} pub_year" in f for f in found), found
    assert run.report.status == "error" and run.report.claims == []


def test_a_correct_pub_year_claim_is_accepted():
    run = submit_run(claim(meta("2023"), statement="The paper was published in 2023."))
    assert accepted(run), run.last_payload()
    assert run.report.status == "ok"
    assert [c.statement for c in run.report.claims] == ["The paper was published in 2023."]


def test_a_metadata_only_claim_asserting_a_finding_is_rejected():
    statement = "The paper published in 2023 reports that APP V717I segregated with Alzheimer disease."
    found = failures(submit_run(claim(meta("2023"), statement=statement)))
    assert any("statement says more than the cited document record" in f for f in found), found


def test_a_number_in_the_claim_that_is_not_in_its_quote_is_rejected():
    statement = "A family study of 12 carriers reports that APP V717I segregated with early-onset Alzheimer disease."
    found = failures(submit_run(claim(quote_cite(), statement=statement)))
    assert any("statement contains a number that is not in its quotes or metadata values" in f for f in found), found


def test_the_verification_connection_is_closed_after_the_check():
    run = submit_run(claim(meta("2023"), statement="The paper was published in 2023."))
    assert accepted(run)
    checked = [c for c in run.factory.connections if any("FROM documents WHERE id" in s for s in c.statements)]
    assert checked and all(c.closed for c in checked)


# ------------------------------------------------------------------------------ fail closed without a database


def _ok_state() -> vi._RunState:
    state = vi._RunState()
    state.evidence.append(summarise_evidence(p.agreed_variant(), [], None, None, settings=SETTINGS,
                                             lookup_errors={"gnomad": "x", "vep": "y"}))
    return state


def _session() -> RetrievalSession:
    session = RetrievalSession()
    session.record([make_chunk(1, text=CHUNK_1)])
    return session


def _submit_direct(conn_factory: Any, claims: list[dict[str, Any]]) -> tuple[dict[str, Any], list[Any]]:
    sink: list[Any] = []
    tool = vi.make_submit_report_tool(_ok_state(), _session(), sink, conn_factory)
    args = vi.SubmitReportInput(status="ok", variant_hgvs_g=p.V717I_G, message="Scope note.", claims=claims)
    return tool.fn(args, ToolContext(run_id="r")), sink


def _raising_factory() -> Any:
    raise RuntimeError(f"could not connect to {DSN}")


@pytest.mark.parametrize("conn_factory", [None, _raising_factory], ids=["no_factory", "factory_raises"])
def test_claims_without_a_working_database_are_rejected_and_no_dsn_leaks(conn_factory):
    out, sink = _submit_direct(conn_factory, [claim()])
    assert out["accepted"] is False and sink == []
    assert any("claims cannot be verified" in f for f in out["failures"]), out
    text = repr(out)
    assert DSN_SECRET not in text and "postgresql://" not in text and "127.0.0.1" not in text


def test_a_submission_without_claims_needs_no_database():
    out, sink = _submit_direct(None, [])
    assert out["accepted"] is True, out
    assert len(sink) == 1


# ------------------------------------------------------------------------------ labels seen this run only


BAD_LABEL = 'ClinVar: "pathogenic; causes early-onset AD"'


def test_an_attributed_quote_that_is_not_the_returned_label_is_rejected_in_a_claim():
    statement = f"{BAD_LABEL}; a family study reports that APP V717I segregated with early-onset Alzheimer disease."
    found = failures(submit_run(claim(statement=statement)))
    hit = [f for f in found if f.startswith("claims[0].statement uses banned wording")]
    assert hit and "causes" in hit[0] and "pathogenic" in hit[0], found


def test_an_attributed_quote_that_is_not_the_returned_label_is_rejected_in_the_message():
    found = failures(submit_run(claim(), message=f"Scope: {BAD_LABEL}."))
    assert any(f.startswith("message uses banned wording") for f in found), found


def test_the_exact_returned_clinvar_label_is_accepted_in_a_claim():
    statement = ('ClinVar: "Pathogenic" is the label on record; a family study reports that APP V717I '
                 "segregated with early-onset Alzheimer disease.")
    run = submit_run(claim(statement=statement))
    assert accepted(run), run.last_payload()
    assert run.report.status == "ok"


def test_the_same_label_without_summarise_evidence_in_the_run_is_rejected():
    run = Run([turn(normalise()), turn(submit(message='ClinVar: "Pathogenic" is the label on record.')), done()])
    found = failures(run)
    assert any(f.startswith("message uses banned wording") for f in found), found


def test_a_label_under_the_wrong_source_is_rejected():
    # ClinVar returned "Pathogenic"; AlphaMissense returned "likely_benign". Same text under the wrong source fails.
    found = failures(submit_run(claim(), message='AlphaMissense: "Pathogenic" for this allele.'))
    assert any(f.startswith("message uses banned wording") for f in found), found


def test_banned_words_without_a_mapping_still_exempts_attributed_quotes():
    assert banned_words(BAD_LABEL) == []
    assert banned_words(BAD_LABEL, {"ClinVar": {"Pathogenic"}}) == ["causes", "pathogenic"]
    assert banned_words('ClinVar: "Pathogenic"', {"ClinVar": {"Pathogenic"}}) == []
    assert banned_words('AlphaMissense: "Pathogenic"', {"ClinVar": {"Pathogenic"}}) == ["pathogenic"]
    assert banned_words("This is pathogenic.") == ["pathogenic"]  # unattributed text is always checked


# ------------------------------------------------------------------------------ late results are not recorded


class StepClock:
    """monotonic(): `start` on the first call, `later` on every call after it."""

    def __init__(self, start: float, later: float) -> None:
        self.values = [start]
        self.later = later

    def __call__(self) -> float:
        return self.values.pop(0) if self.values else self.later


def _summarise_with(monotonic: Any) -> tuple[Any, list[Any]]:
    api = StructureVariantApi().seed_v717i()
    fake, gnomad_time = FakeTime(), FakeTime(start=5000.0)
    transport = httpx.MockTransport(api)
    http = variant_http_client(SETTINGS, transport=transport, sleep=fake.sleep, clock=fake.clock, rng=lambda: 0.5)
    gnomad = gnomad_http_client(SETTINGS, transport=transport, sleep=gnomad_time.sleep, clock=gnomad_time.clock,
                                rng=lambda: 0.5)
    try:
        support = variant_tools._make_support(http, gnomad, SETTINGS, None, lambda: FIXED_NOW)
        sink: list[Any] = []
        registry = ToolRegistry()
        registry.register(variant_tools.make_summarise_evidence_tool(support, sink, monotonic=monotonic))
        result = registry.execute("summarise_evidence", {"variant": p.V717I_C}, ToolContext(run_id="r"))
    finally:
        http.close()
        gnomad.close()
    return result, sink


def test_summarise_evidence_finished_after_its_deadline_leaves_the_sink_empty():
    late = StepClock(0.0, variant_tools.SUMMARISE_EVIDENCE_TIMEOUT_S)  # past timeout minus the margin
    result, sink = _summarise_with(late)
    assert result.ok
    assert sink == []


def test_summarise_evidence_on_time_is_recorded():
    on_time = StepClock(0.0, variant_tools.SUMMARISE_EVIDENCE_TIMEOUT_S - variant_tools.DEADLINE_MARGIN_S - 1)
    result, sink = _summarise_with(on_time)
    assert result.ok and len(sink) == 1
    assert sink[0].variant.hgvs_g == p.V717I_G


class _NoArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")


def _observed_outcomes(monotonic: Any) -> list[tuple[str, str]]:
    state = vi._RunState()
    tool = Tool(name="normalise_variant", description="fake", input_model=_NoArgs,
                fn=lambda args, ctx: {"status": "refused"}, timeout_s=10.0)
    wrapped = vi._observed(tool, state, monotonic=monotonic)
    out = wrapped.fn(_NoArgs(), ToolContext(run_id="r"))
    assert out == {"status": "refused"}  # the result still goes back to the registry
    return state.outcomes()


def test_a_late_observed_result_records_no_outcome():
    assert _observed_outcomes(StepClock(0.0, 10.0)) == []


def test_an_on_time_observed_result_records_its_outcome():
    assert _observed_outcomes(StepClock(0.0, 1.0)) == [("normalise_variant", "refused")]


# ------------------------------------------------------------------------------ invalid is not a refusal


def test_invalid_then_refused_is_rejected():
    state = vi._RunState()
    state.record("normalise_variant", "invalid")
    sink: list[Any] = []
    tool = vi.make_submit_report_tool(state, RetrievalSession(), sink, None)
    out = tool.fn(vi.SubmitReportInput(status="refused", message="The call was invalid."), ToolContext(run_id="r"))
    assert out["accepted"] is False and sink == []
    assert any("refused needs" in f for f in out["failures"]), out
    assert "invalid" not in vi._REFUSAL_STATUSES


def test_a_real_refusal_still_justifies_refused():
    state = vi._RunState()
    state.record("normalise_variant", "invalid")
    state.record("normalise_variant", "refused")
    sink: list[Any] = []
    tool = vi.make_submit_report_tool(state, RetrievalSession(), sink, None)
    out = tool.fn(vi.SubmitReportInput(status="refused", message="The normalisers disagree."), ToolContext(run_id="r"))
    assert out["accepted"] is True, out

