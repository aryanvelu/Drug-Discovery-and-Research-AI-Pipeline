"""Agent 11, compound and medchem: adversarial tests from docs/CONTRACT.md 16, 16.0, 16.5, 16.9, 16.10, 16.13.

Everything runs through the real loop, registry, retrieval tools, citation guard and wording checks. Only the
edges are fake: `FakeLLMClient`, `FakeEmbedder`, a fake connection factory, and stubbed ChEMBL/PubChem tools
(the three round-1 tools of 16.1, which would otherwise need the network). The RDKit property tools of 16.2
are the real ones.

What these tests attack, each a guarantee whose failure would produce a confident wrong drug-discovery claim:

* a number in a claim that appears in no tool result of this run;
* a compound-target pairing stated from rows that were never read;
* a descriptor, Lipinski count or CNS MPO score reaching the dossier;
* a report with no retrieval behind it;
* "is brain penetrant" and the rest of the forbidden vocabulary;
* a status of `refused` with no tool refusal behind it;
* free model text becoming a report.
"""
from __future__ import annotations

import json
from typing import Any

import pytest
from pydantic import BaseModel, ConfigDict

from bioagents.agents import medchem
from bioagents.agents.medchem import (
    COMPOUND_TOOL_NAMES,
    MAX_STEPS,
    MedchemReport,
    analyse_compound,
)
from bioagents.compounds.models import SHARE_ALIKE_NOTE
from bioagents.config import Settings
from bioagents.retrieval.embedder import FakeEmbedder
from bioagents.retrieval.session import RetrievalSession
from bioagents.steplog import MemorySink, StepLogger
from bioagents.tools import Tool
from tests.agents.wave6_fakes import (
    accepted,
    any_rejection,
    assert_assistant_content_replayed,
    assert_claude5_rules,
    blocks,
    call,
    done,
    refusal,
    rejection,
    search,
    turn,
)
from bioagents.llm.fake import FakeLLMClient
from tests.retrieval.helpers import make_row, search_responder

# --------------------------------------------------------------------------------- fixtures of fact

ASPIRIN_KEY = "BSYNRYMUTXBXSQ-UHFFFAOYSA-N"
OTHER_KEY = "ADEBPBSSDYVVLD-UHFFFAOYSA-N"
TARGET_ID = "CHEMBL4361"
RELEASE = "ChEMBL 35"
GENE = "HGNC:620"
UNIPROT = "P05067"


class FakeIdentityHttp:
    """HGNC and UniProt, both agreeing that HGNC:620 is APP and that APP's protein is P05067.

    The pair check reads both services and only passes when they agree, so a test that wants findings
    has to supply both readings. GENE/UNIPROT below are a genuinely correct pair, verified live.
    """

    def __init__(self, *, hgnc_id: str = GENE, symbol: str = "APP", accession: str = UNIPROT) -> None:
        self.hgnc_id, self.symbol, self.accession = hgnc_id, symbol, accession
        self.urls: list[str] = []

    def get_json(self, url: str, params: Any = None, **kwargs: Any) -> dict[str, Any]:
        self.urls.append(url)
        if "genenames" in url:
            return {
                "response": {
                    "docs": [
                        {
                            "hgnc_id": self.hgnc_id,
                            "symbol": self.symbol,
                            "ensembl_gene_id": "ENSG00000142192",
                            "uniprot_ids": [self.accession],
                            "entrez_id": "351",
                        }
                    ]
                }
            }
        return {
            "primaryAccession": self.accession,
            "uniProtkbId": "A4_HUMAN",
            "organism": {"scientificName": "Homo sapiens"},
            "genes": [{"geneName": {"value": self.symbol}}],
            "uniProtKBCrossReferences": [{"database": "HGNC", "id": self.hgnc_id}],
        }

CHUNK_TEXT = (
    "Aspirin acetylates cyclooxygenase in human platelets, and the reported IC50 against the enzyme was "
    "42 nM in that assay."
)
QUOTE = "acetylates cyclooxygenase in human platelets"
ASPIRIN_SMILES = "CC(=O)Oc1ccccc1C(=O)O"

PROVENANCE: dict[str, Any] = {
    "source": "ChEMBL REST",
    "tool_version": "bioagents.compounds/0.1",
    "parameters": {},
    "timestamp": "2026-11-03T12:00:00+00:00",
    "release": RELEASE,
}


def resolve_result(
    *, inchikey: str = ASPIRIN_KEY, chembl_id: str | None = "CHEMBL25", status: str = "ok"
) -> dict[str, Any]:
    """A `resolve_compound` result in the shape piece 6.1 returns."""
    return {
        "status": status,
        "message": f"Resolved to InChIKey {inchikey}.",
        "statements": [f'ChEMBL resolves "aspirin" to InChIKey {inchikey} ({chembl_id}, match by pref_name).'],
        "evidence_tier": "database",
        "licence": "chembl: CC BY-SA 3.0; pubchem: public domain",
        "commercial_use_ok": True,
        "share_alike": SHARE_ALIKE_NOTE,
        "provenance": dict(PROVENANCE),
        "query": "aspirin",
        "match_kind": "pref_name",
        "compound": {
            "inchikey": inchikey,
            "chembl_id": chembl_id,
            "pref_name": "ASPIRIN",
            "smiles": ASPIRIN_SMILES,
            "max_phase": 4.0,
            "first_approval": 1950,
            "molecule_type": "Small molecule",
            "withdrawn_flag": False,
        },
        "pubchem": {"cids": [2244]},
    }


def targets_result(*, uniprot_id: str = UNIPROT, target_id: str = TARGET_ID) -> dict[str, Any]:
    return {
        "status": "ok",
        "message": f"1 ChEMBL target for UniProt {uniprot_id}.",
        "statements": [f"{RELEASE} lists 1 target with UniProt {uniprot_id} as a component."],
        "evidence_tier": "database",
        "licence": "chembl: CC BY-SA 3.0",
        "commercial_use_ok": True,
        "share_alike": SHARE_ALIKE_NOTE,
        "provenance": dict(PROVENANCE),
        "uniprot_id": uniprot_id,
        "n_targets": 1,
        "targets": [
            {
                "target_chembl_id": target_id,
                "target_type": "SINGLE PROTEIN",
                "organism": "Homo sapiens",
                "pref_name": "Beta-secretase 1",
            }
        ],
    }


def bioactivity_result(*, molecule_id: str = "CHEMBL25", target_id: str = TARGET_ID) -> dict[str, Any]:
    rows = [
        {
            "molecule_chembl_id": molecule_id,
            "standard_type": "IC50",
            "standard_relation": "=",
            "censored": False,
            "standard_value": 42.0,
            "standard_units": "nM",
            "pchembl_value": 7.5,
            "assay_type": "B",
            "target_organism": "Homo sapiens",
            "human_target": True,
            "data_validity_comment": None,
        },
        {
            "molecule_chembl_id": molecule_id,
            "standard_type": "Kd",
            "standard_relation": ">",
            "censored": True,
            "standard_value": 10000.0,
            "standard_units": "nM",
            "pchembl_value": None,
            "assay_type": "B",
            "target_organism": "Homo sapiens",
            "human_target": True,
            "data_validity_comment": None,
        },
        {
            # A functional row whose ChEMBL label is literally a banned word. It is here so a test can
            # prove a QUOTED database label is data rather than our claim -- which, since the review,
            # only holds when the quoted text really is in a tool result.
            "molecule_chembl_id": molecule_id,
            "standard_type": "Potency",
            "standard_relation": "=",
            "censored": False,
            "standard_value": 500.0,
            "standard_units": "nM",
            "pchembl_value": 6.3,
            "assay_type": "F",
            "target_organism": "Homo sapiens",
            "human_target": True,
            "data_validity_comment": None,
        },
    ]
    return {
        "status": "ok",
        "message": f"3 activity row(s) read for {target_id} of 120 in ChEMBL.",
        "statements": [f"{RELEASE}: read 3 activity row(s) for {target_id}."],
        "evidence_tier": "database",
        "licence": "chembl: CC BY-SA 3.0",
        "commercial_use_ok": True,
        "share_alike": SHARE_ALIKE_NOTE,
        "provenance": dict(PROVENANCE),
        "target_chembl_id": target_id,
        "rows_in_chembl": 120,
        "rows_read": 3,
        "read_truncated": True,
        "summary": {
            "target_chembl_id": target_id,
            "n_activities": 3,
            "n_compounds": 1,
            "by_type": {"B": 2, "F": 1},
            "median_pchembl": 7.5,
            "censored_excluded": 1,
            "organisms": {"Homo sapiens": 3},
        },
        "medians_human": {
            "B": {
                "label": "binding",
                "n_usable_rows": 1,
                "median_pchembl": 7.5,
                "min_pchembl": 7.5,
                "max_pchembl": 7.5,
            }
        },
        "medians_non_human": {},
        "exclusions": {"censored": 1, "non_human": 0, "data_validity_comment": 0, "no_pchembl_value": 1},
        "assay_type_filter": "all",
        "rows": rows,
        "censored_rows": [rows[1]],
        "flagged_rows": [],
    }


def refused_result() -> dict[str, Any]:
    """`resolve_compound` refusing an ambiguous name: the only thing that justifies a refused report."""
    return {
        "status": "ambiguous",
        "message": 'The name "statin" matches 7 different structures; nothing was chosen.',
        "refusal_kind": "ambiguous",
        "may_continue": False,
        "statements": [],
        "evidence_tier": "database",
        "licence": "chembl: CC BY-SA 3.0",
        "commercial_use_ok": True,
        "provenance": dict(PROVENANCE),
        "candidate_count": 7,
    }


# --------------------------------------------------------------------------------- stubbed 16.1 tools


class _TextInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    text: str


class _UniprotInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    uniprot_id: str


class _BioactivityInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    target_chembl_id: str
    assay_type: str = "all"
    max_rows: int = 100


_STUB_MODELS = {
    "resolve_compound": _TextInput,
    "find_chembl_targets": _UniprotInput,
    "target_bioactivity": _BioactivityInput,
}


def stub_compound_tools(responses: dict[str, Any]) -> list[Tool]:
    """The three ChEMBL-backed tools of 16.1, answering from a table instead of the network."""

    def build(name: str) -> Tool:
        def run(args: BaseModel, ctx: Any) -> Any:
            answer = responses.get(name)
            if isinstance(answer, list):
                assert answer, f"stub script for {name} exhausted"
                return answer.pop(0)
            if answer is None:
                raise ValueError(f"no stubbed answer for {name}")
            return answer

        return Tool(
            name=name,
            description=f"stubbed {name} (test double for contract 16.1)",
            input_model=_STUB_MODELS[name],
            fn=run,
        )

    return [build(name) for name in ("resolve_compound", "find_chembl_targets", "target_bioactivity")]


# --------------------------------------------------------------------------------- the run harness


class Run:
    """One `analyse_compound` call with everything the test needs to inspect afterwards."""

    def __init__(
        self,
        script: list[Any],
        *,
        responses: dict[str, Any] | None = None,
        monkeypatch: pytest.MonkeyPatch | None = None,
        request: str = "What does ChEMBL record for aspirin against this target?",
        gene: str | None = GENE,
        uniprot: str | None = UNIPROT,
        rows: Any = None,
        settings: Settings | None = None,
        logger: StepLogger | None = None,
    ) -> None:
        if monkeypatch is not None:
            table = responses if responses is not None else {}
            monkeypatch.setattr(
                medchem, "make_compound_tools", lambda *a, **k: stub_compound_tools(table)
            )
        self.script = list(script)
        self.fake = FakeLLMClient(list(script))
        self.factory = _factory(rows)
        self.session = RetrievalSession()
        self.report: MedchemReport = analyse_compound(
            self.fake,
            self.factory,
            FakeEmbedder(),
            object(),
            request,
            settings=settings or Settings(),
            session=self.session,
            gene_hgnc_id=gene,
            gene_uniprot_id=uniprot,
            identity_http=FakeIdentityHttp(),
            logger=logger,
        )

    @property
    def requests(self) -> list[Any]:
        return self.fake.requests

    def blocks(self) -> list[dict[str, Any]]:
        return blocks(self.requests)


def _factory(rows: Any = None) -> Any:
    from tests.retrieval.helpers import FakeConnectionFactory

    hits = [make_row(1, text=CHUNK_TEXT)] if rows is None else rows
    return FakeConnectionFactory(search_responder(vector_rows=list(hits)))


def quote_cite(chunk_id: int = 1, quote: str = QUOTE) -> dict[str, Any]:
    return {"kind": "quote", "chunk_id": chunk_id, "quote": quote}


def compound_claim(
    statement: str,
    *,
    source_tool: str = "target_bioactivity",
    inchikey: str | None = None,
    target_chembl_id: str | None = TARGET_ID,
    citations: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    claim: dict[str, Any] = {"statement": statement, "source_tool": source_tool}
    if inchikey is not None:
        claim["inchikey"] = inchikey
    if target_chembl_id is not None:
        claim["target_chembl_id"] = target_chembl_id
    if citations is not None:
        claim["citations"] = citations
    return claim


def submit(
    status: str = "ok",
    *,
    claims: list[dict[str, Any]] | None = None,
    compound_claims: list[dict[str, Any]] | None = None,
    message: str = "scope note",
) -> Any:
    return call(
        "submit_report",
        status=status,
        message=message,
        claims=claims or [],
        compound_claims=compound_claims or [],
    )


def read_rows(**kwargs: Any) -> list[Any]:
    """The usual three ChEMBL calls of a run, in the order the prompt asks for them."""
    return [
        call("resolve_compound", text="aspirin"),
        call("find_chembl_targets", uniprot_id=UNIPROT),
        call("target_bioactivity", target_chembl_id=TARGET_ID, **kwargs),
    ]


FULL_RESPONSES: dict[str, Any] = {
    "resolve_compound": resolve_result(),
    "find_chembl_targets": targets_result(),
    "target_bioactivity": bioactivity_result(),
}


def full_run(
    monkeypatch: pytest.MonkeyPatch,
    *,
    claims: list[dict[str, Any]] | None = None,
    compound_claims: list[dict[str, Any]] | None = None,
    status: str = "ok",
    message: str = "scope note",
    responses: dict[str, Any] | None = None,
    gene: str | None = GENE,
    uniprot: str | None = UNIPROT,
) -> Run:
    """Retrieve, read ChEMBL, retrieve again, submit, end the turn."""
    return Run(
        [
            turn(search()),
            turn(*read_rows()),
            turn(submit(status, claims=claims, compound_claims=compound_claims, message=message)),
            done(),
        ],
        responses=dict(responses or FULL_RESPONSES),
        monkeypatch=monkeypatch,
        gene=gene,
        uniprot=uniprot,
    )


# ============================================================================== the registry (16.5)


class TestRegistry:
    def test_registry_holds_exactly_the_tools_the_contract_lists(self) -> None:
        run = Run([done()])  # real factories: no network is touched because no tool is called
        names = {spec.name for spec in run.requests[0].tools}
        assert names == {
            *COMPOUND_TOOL_NAMES,
            "vector_search",
            "get_chunk",
            "dossier_lookup",
            "submit_report",
        }

    def test_no_document_metadata_tool_so_metadata_citations_are_unreachable(self) -> None:
        """Contract 16.13 records this as a known open item; the fail-closed branch must stay."""
        run = Run([done()])
        assert "get_document_metadata" not in {spec.name for spec in run.requests[0].tools}

    def test_the_six_round_one_tool_names_are_the_fixed_ones(self) -> None:
        assert COMPOUND_TOOL_NAMES == (
            "resolve_compound",
            "find_chembl_targets",
            "target_bioactivity",
            "standardise_smiles",
            "compute_properties",
            "cns_mpo_approx",
        )


# ============================================================================== Claude 5.x and the loop


class TestLoopRules:
    def test_requests_carry_no_sampling_knobs_no_forced_tools_and_no_prefill(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        run = full_run(monkeypatch, compound_claims=[_supported_claim()])
        assert_claude5_rules(run.requests)
        assert run.requests[0].model == Settings().agent_model

    def test_assistant_content_is_appended_back_unchanged(self, monkeypatch: pytest.MonkeyPatch) -> None:
        run = full_run(monkeypatch, compound_claims=[_supported_claim()])
        assert_assistant_content_replayed(run.requests, run.script)

    def test_a_refusal_is_a_status_not_an_error_and_carries_no_claims(self) -> None:
        run = Run([refusal("I will not help with that.")])
        assert run.report.status == "refused"
        assert run.report.claims == [] and run.report.compound_claims == []
        assert run.report.findings == []

    def test_max_steps_is_respected(self) -> None:
        run = Run([turn(search()) for _ in range(MAX_STEPS + 3)])
        assert run.report.status == "max_steps"
        assert len(run.requests) == MAX_STEPS == 14

    def test_a_run_that_never_submits_returns_a_status_not_the_model_text(self) -> None:
        run = Run([turn(search()), done("Aspirin is a potent BACE1 inhibitor.")])
        assert run.report.status == "error"
        assert "potent" not in run.report.message
        assert run.report.claims == [] and run.report.compound_claims == []

    def test_an_llm_failure_is_a_status_not_an_exception(self) -> None:
        from bioagents.llm.errors import LLMTimeoutError

        run = Run([LLMTimeoutError("timed out")])
        assert run.report.status == "error"
        assert "LLMTimeoutError" in run.report.message

    @pytest.mark.parametrize("request_text", ["", "   ", "x" * 2001])
    def test_an_unusable_request_never_reaches_the_model(self, request_text: str) -> None:
        run = Run([done()], request=request_text)
        assert run.report.status == "error"
        assert run.requests == []

    def test_a_gene_without_its_accession_is_refused_before_the_run(self) -> None:
        run = Run([done()], gene=GENE, uniprot=None)
        assert run.report.status == "error"
        assert run.requests == []

    def test_every_step_is_logged_against_the_runs_own_id(self, monkeypatch: pytest.MonkeyPatch) -> None:
        sink = MemorySink()
        logger = StepLogger("3f8c9e42-0000-4000-8000-000000000011", [sink])
        run = Run(
            [turn(search()), turn(submit("not_found")), done()],
            responses={},
            monkeypatch=monkeypatch,
            logger=logger,
        )
        assert run.report.run_id == logger.run_id
        assert sink.records, "a run must log its steps (rule 6)"
        assert {record.run_id for record in sink.records} == {logger.run_id}
        assert [record.step_index for record in sink.records] == list(range(len(sink.records)))
        tools = [record for record in sink.records if record.kind == "tool"]
        # The pair check is a real step and rule 6 wants it logged: a finding filed under a gene
        # rests on it, so a reader of the log must be able to see that it ran.
        assert {record.name for record in tools} == {
            "verify_gene_protein_pair", "vector_search", "submit_report"
        }
        for record in tools:
            assert isinstance(record.inputs, dict) and record.inputs
            assert record.duration_ms >= 0
            assert record.output is not None
        llm_steps = [record for record in sink.records if record.kind == "llm"]
        assert llm_steps and all(step.meta.get("model") for step in llm_steps)


# ============================================================================== retrieval is mandatory


class TestRetrievalFirst:
    def test_a_report_with_no_vector_search_is_rejected(self, monkeypatch: pytest.MonkeyPatch) -> None:
        run = Run(
            [turn(*read_rows()), turn(submit("ok", compound_claims=[_supported_claim()])), done()],
            responses=dict(FULL_RESPONSES),
            monkeypatch=monkeypatch,
        )
        failures = rejection(run.blocks()[-1])
        assert any("vector_search" in failure for failure in failures)
        assert run.report.status == "error"

    def test_not_found_also_needs_a_search(self, monkeypatch: pytest.MonkeyPatch) -> None:
        run = Run([turn(submit("not_found")), done()], responses={}, monkeypatch=monkeypatch)
        assert any("vector_search" in failure for failure in rejection(run.blocks()[0]))

    def test_a_failed_search_does_not_count_as_retrieval(self, monkeypatch: pytest.MonkeyPatch) -> None:
        from tests.retrieval.helpers import FakeConnectionFactory

        broken = FakeConnectionFactory(execute_error=RuntimeError("database down"))
        monkeypatch.setattr(medchem, "make_compound_tools", lambda *a, **k: stub_compound_tools({}))
        fake = FakeLLMClient([turn(search()), turn(submit("not_found")), done()])
        report = analyse_compound(
            fake,
            broken,
            FakeEmbedder(),
            object(),
            "aspirin",
            settings=Settings(),
            session=RetrievalSession(),
        )
        assert report.status == "error"
        assert any("vector_search" in failure for failure in rejection(blocks(fake.requests)[1]))

    def test_an_empty_search_result_still_counts_as_a_completed_search(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        run = Run(
            [turn(search()), turn(submit("not_found")), done()],
            responses={},
            monkeypatch=monkeypatch,
            rows=[],
        )
        accepted(run.blocks()[-1])
        assert run.report.status == "not_found"


# ============================================================================== numbers and identity


def _supported_claim() -> dict[str, Any]:
    """A compound claim whose every number comes from the `target_bioactivity` result of this run."""
    return compound_claim(
        f"ChEMBL records 120 activity row(s) for target {TARGET_ID}; 2 of them were read in this run.",
    )


class TestNumbersMustComeFromAResult:
    def test_a_supported_number_is_accepted(self, monkeypatch: pytest.MonkeyPatch) -> None:
        run = full_run(monkeypatch, compound_claims=[_supported_claim()])
        accepted(run.blocks()[-1])
        assert run.report.status == "ok"
        assert len(run.report.compound_claims) == 1

    @pytest.mark.parametrize("number", ["8.4", "999", "0.17"])
    def test_an_invented_number_is_rejected(
        self, monkeypatch: pytest.MonkeyPatch, number: str
    ) -> None:
        run = full_run(
            monkeypatch,
            compound_claims=[
                compound_claim(f"The median pChEMBL for {TARGET_ID} in this run is {number}.")
            ],
        )
        failures = rejection(run.blocks()[-1])
        assert any("do not appear in the tool result" in failure for failure in failures)
        assert run.report.status == "error"

    def test_a_claim_about_a_tool_that_did_not_run_is_rejected(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        run = Run(
            [
                turn(search()),
                turn(call("resolve_compound", text="aspirin")),
                turn(
                    submit(
                        "ok",
                        compound_claims=[
                            compound_claim(
                                f"ChEMBL holds rows for {TARGET_ID}.", target_chembl_id=TARGET_ID
                            )
                        ],
                    )
                ),
                done(),
            ],
            responses={"resolve_compound": resolve_result()},
            monkeypatch=monkeypatch,
        )
        failures = rejection(run.blocks()[-1])
        assert any("no target_bioactivity result" in failure for failure in failures)

    def test_a_number_carried_by_a_verified_quote_is_accepted(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        run = full_run(
            monkeypatch,
            compound_claims=[
                compound_claim(
                    "The paper reports 42 nM in that assay, which matches the row read here.",
                    citations=[quote_cite(1, "the reported IC50 against the enzyme was 42 nM")],
                )
            ],
        )
        accepted(run.blocks()[-1])

    def test_a_quote_that_was_never_retrieved_cannot_carry_a_number(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        run = full_run(
            monkeypatch,
            compound_claims=[
                compound_claim(
                    "The paper reports 42 nM in that assay.",
                    citations=[quote_cite(999, "the reported IC50 against the enzyme was 42 nM")],
                )
            ],
        )
        failures = rejection(run.blocks()[-1])
        assert any("not retrieved in this run" in failure for failure in failures)


class TestCompoundTargetPairing:
    def test_a_pairing_from_rows_that_were_read_is_accepted(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        run = full_run(
            monkeypatch,
            compound_claims=[
                compound_claim(
                    f"ChEMBL names molecule CHEMBL25 among the 2 rows read for {TARGET_ID}.",
                    inchikey=ASPIRIN_KEY,
                )
            ],
        )
        accepted(run.blocks()[-1])

    def test_a_pairing_whose_molecule_is_in_no_row_read_is_rejected(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        responses = dict(FULL_RESPONSES)
        responses["resolve_compound"] = resolve_result(inchikey=OTHER_KEY, chembl_id="CHEMBL502")
        run = full_run(
            monkeypatch,
            responses=responses,
            compound_claims=[
                compound_claim(
                    f"This compound appears in the rows read for {TARGET_ID}.", inchikey=OTHER_KEY
                )
            ],
        )
        failures = rejection(run.blocks()[-1])
        assert any("rows read in this run names molecule" in failure for failure in failures)

    def test_an_inchikey_no_tool_returned_is_rejected(self, monkeypatch: pytest.MonkeyPatch) -> None:
        run = full_run(
            monkeypatch,
            compound_claims=[
                compound_claim(
                    f"This compound appears in the rows read for {TARGET_ID}.", inchikey=OTHER_KEY
                )
            ],
        )
        failures = rejection(run.blocks()[-1])
        assert any("was not returned by any tool in this run" in failure for failure in failures)

    def test_a_property_claim_needs_the_inchikey_that_tool_returned(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        run = Run(
            [
                turn(search()),
                turn(call("compute_properties", smiles=ASPIRIN_SMILES)),
                turn(
                    submit(
                        "ok",
                        compound_claims=[
                            compound_claim(
                                "This molecule satisfies every Lipinski criterion at the rule's own "
                                "thresholds.",
                                source_tool="compute_properties",
                                inchikey=OTHER_KEY,
                                target_chembl_id=None,
                            )
                        ],
                    )
                ),
                done(),
            ],
            responses={},
            monkeypatch=monkeypatch,
        )
        failures = rejection(run.blocks()[-1])
        assert any("returned no ok result for InChIKey" in failure for failure in failures)


# ============================================================================== wording (16.0)


class TestWording:
    @pytest.mark.parametrize(
        "statement",
        [
            "Aspirin is brain penetrant at this dose.",
            "This compound is a potent BACE1 inhibitor.",
            "The compound is selective over the related enzyme.",
            "This molecule is orally bioavailable.",
            "The measurement confirms the mechanism.",
            "The compound is safe in this assay.",
        ],
    )
    def test_forbidden_wording_is_rejected(
        self, monkeypatch: pytest.MonkeyPatch, statement: str
    ) -> None:
        run = full_run(monkeypatch, compound_claims=[compound_claim(statement)])
        failures = rejection(run.blocks()[-1])
        assert any("may not be used" in failure for failure in failures)
        assert run.report.status == "error"

    def test_brain_penetrance_is_rejected_on_the_evidence_as_well_as_the_words(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """"is brain penetrant" has no tool result behind it either: cns_mpo_approx is not that claim."""
        run = full_run(
            monkeypatch,
            compound_claims=[
                compound_claim(
                    "CNS MPO shows this compound is brain penetrant.",
                    source_tool="cns_mpo_approx",
                    inchikey=ASPIRIN_KEY,
                    target_chembl_id=None,
                )
            ],
        )
        failures = " ".join(rejection(run.blocks()[-1]))
        assert "may not be used" in failures
        assert "cns_mpo_approx returned no ok result" in failures

    def test_a_quoted_database_label_is_not_our_wording(self, monkeypatch: pytest.MonkeyPatch) -> None:
        run = full_run(
            monkeypatch,
            compound_claims=[
                compound_claim(
                    f'ChEMBL records 1 row(s) of standard_type "Potency" style data for {TARGET_ID}.'
                )
            ],
        )
        accepted(run.blocks()[-1])

    def test_a_banned_word_in_the_message_is_rejected(self, monkeypatch: pytest.MonkeyPatch) -> None:
        run = full_run(
            monkeypatch,
            compound_claims=[_supported_claim()],
            message="This compound is potent against the target.",
        )
        failures = rejection(run.blocks()[-1])
        assert any(failure.startswith("message:") for failure in failures)

    def test_banned_wording_in_a_literature_claim_is_rejected_too(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        run = full_run(
            monkeypatch,
            claims=[
                {
                    "statement": "The paper proves the compound is potent.",
                    "citations": [quote_cite()],
                }
            ],
        )
        failures = rejection(run.blocks()[-1])
        assert any("claims[0]" in failure for failure in failures)


# ============================================================================== status honesty


class TestStatus:
    def test_refused_needs_a_tool_refusal(self, monkeypatch: pytest.MonkeyPatch) -> None:
        run = Run(
            [turn(search()), turn(submit("refused", message="nothing was refused")), done()],
            responses={},
            monkeypatch=monkeypatch,
        )
        failures = rejection(run.blocks()[-1])
        assert any("refused needs a compound tool to have refused" in failure for failure in failures)

    def test_refused_is_allowed_after_a_real_refusal(self, monkeypatch: pytest.MonkeyPatch) -> None:
        run = Run(
            [
                turn(search()),
                turn(call("resolve_compound", text="statin")),
                turn(submit("refused", message="resolve_compound refused the ambiguous name")),
                done(),
            ],
            responses={"resolve_compound": refused_result()},
            monkeypatch=monkeypatch,
        )
        accepted(run.blocks()[-1])
        assert run.report.status == "refused"
        assert run.report.findings == []

    def test_ok_needs_at_least_one_claim(self, monkeypatch: pytest.MonkeyPatch) -> None:
        run = full_run(monkeypatch)
        failures = rejection(run.blocks()[-1])
        assert any("ok needs at least one claim" in failure for failure in failures)

    def test_not_found_must_not_carry_claims(self, monkeypatch: pytest.MonkeyPatch) -> None:
        run = full_run(monkeypatch, status="not_found", compound_claims=[_supported_claim()])
        failures = rejection(run.blocks()[-1])
        assert any("not_found must not carry claims" in failure for failure in failures)

    def test_the_model_can_correct_itself_after_a_rejection(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        run = Run(
            [
                turn(search()),
                turn(*read_rows()),
                turn(submit("ok", compound_claims=[compound_claim("The median is 8.4 here.")])),
                turn(submit("ok", compound_claims=[_supported_claim()])),
                done(),
            ],
            responses=dict(FULL_RESPONSES),
            monkeypatch=monkeypatch,
        )
        assert run.report.status == "ok"
        assert len(run.report.compound_claims) == 1


# ============================================================================== dossier findings (16.5)


class TestFindings:
    def test_findings_are_database_tier_compound_kind_with_ids_and_release(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        run = full_run(monkeypatch, compound_claims=[_supported_claim()])
        assert run.report.findings, "a ChEMBL target read for the caller's gene must produce a finding"
        for finding in run.report.findings:
            assert finding.kind == "compound"  # migration 0004 added this kind (contract 16.11)
            assert finding.evidence_tier == "database"
            assert finding.hgnc_id == GENE
            assert finding.source_agent == "medchem"
            assert finding.run_id == run.report.run_id
            assert RELEASE in finding.statement
            assert finding.payload["release"] == RELEASE
            assert finding.payload["uniprot_id"] == UNIPROT
            assert finding.provenance.timestamp
            assert "ChEMBL" in finding.provenance.source
        subkinds = {finding.payload["subkind"] for finding in run.report.findings}
        assert subkinds == {"chembl_target_bioactivity_counts", "chembl_compound_target_rows"}

    def test_a_compound_finding_names_the_inchikey_and_the_censored_count(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        run = full_run(monkeypatch, compound_claims=[_supported_claim()])
        compound = next(
            finding
            for finding in run.report.findings
            if finding.payload["subkind"] == "chembl_compound_target_rows"
        )
        assert compound.payload["inchikey"] == ASPIRIN_KEY
        assert compound.payload["censored_rows_named"] == 1
        assert "censored" in compound.statement
        assert compound.edges and compound.edges[0].subject.id == ASPIRIN_KEY
        assert compound.edges[0].object.id == GENE

    @pytest.mark.parametrize(
        "word",
        ["mpo_score", "cns_mpo", "lipinski", "veber", "tpsa", "logp", "descriptors", "qed", "rule_summaries"],
    )
    def test_no_descriptor_or_mpo_finding_is_ever_emitted(
        self, monkeypatch: pytest.MonkeyPatch, word: str
    ) -> None:
        """Descriptors, Lipinski/Veber and CNS MPO go to the user and never to the dossier (16.5)."""
        run = Run(
            [
                turn(search()),
                turn(*read_rows()),
                turn(
                    call("compute_properties", smiles=ASPIRIN_SMILES),
                    call("cns_mpo_approx", smiles=ASPIRIN_SMILES),
                    call("standardise_smiles", smiles=ASPIRIN_SMILES),
                ),
                turn(submit("ok", compound_claims=[_supported_claim()])),
                done(),
            ],
            responses=dict(FULL_RESPONSES),
            monkeypatch=monkeypatch,
        )
        assert run.report.status == "ok"
        assert run.report.findings
        dumped = json.dumps([finding.model_dump() for finding in run.report.findings], default=str)
        assert word not in dumped.lower()

    def test_the_property_tools_are_returned_to_the_user_but_flagged_not_written(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        run = Run(
            [
                turn(search()),
                turn(call("compute_properties", smiles=ASPIRIN_SMILES), call("cns_mpo_approx", smiles=ASPIRIN_SMILES)),
                turn(submit("not_found")),
                done(),
            ],
            responses={},
            monkeypatch=monkeypatch,
        )
        views = {view["tool"]: view for view in run.report.results}
        assert {"compute_properties", "cns_mpo_approx"} <= set(views)
        for name in ("compute_properties", "cns_mpo_approx"):
            assert views[name]["written_to_dossier"] is False
            assert "heuristic" in views[name]["caveat"]
        assert run.report.findings == []

    def test_a_run_with_no_gene_writes_nothing_and_says_why(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        run = full_run(
            monkeypatch, compound_claims=[_supported_claim()], gene=None, uniprot=None
        )
        assert run.report.status == "ok"
        assert run.report.findings == []
        assert any("no dossier finding was written" in note for note in run.report.notes)

    def test_a_target_not_tied_to_the_callers_accession_produces_no_finding(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        responses = dict(FULL_RESPONSES)
        responses["find_chembl_targets"] = targets_result(uniprot_id="P37840")
        run = Run(
            [
                turn(search()),
                turn(call("find_chembl_targets", uniprot_id="P37840"), call("target_bioactivity", target_chembl_id=TARGET_ID)),
                turn(submit("ok", compound_claims=[_supported_claim()])),
                done(),
            ],
            responses=responses,
            monkeypatch=monkeypatch,
        )
        assert run.report.status == "ok"
        assert run.report.findings == []

    def test_a_not_found_submission_writes_no_finding(self, monkeypatch: pytest.MonkeyPatch) -> None:
        run = Run(
            [turn(search()), turn(*read_rows()), turn(submit("not_found")), done()],
            responses=dict(FULL_RESPONSES),
            monkeypatch=monkeypatch,
        )
        assert run.report.status == "not_found"
        assert run.report.findings == []


# ============================================================================== rule 4 at the boundary


class TestArgumentValidation:
    @pytest.mark.parametrize(
        "arguments",
        [
            {"status": "ranked", "message": "", "claims": [], "compound_claims": []},
            {"status": "ok", "message": "", "claims": [], "compound_claims": [], "extra": 1},
            {"status": "ok", "message": "x" * 3000, "claims": [], "compound_claims": []},
        ],
    )
    def test_a_malformed_submission_never_reaches_the_guard(
        self, monkeypatch: pytest.MonkeyPatch, arguments: dict[str, Any]
    ) -> None:
        run = Run(
            [turn(search(), call("submit_report", **arguments)), done()],
            responses={},
            monkeypatch=monkeypatch,
        )
        any_rejection(run.blocks()[-1])
        assert run.report.status == "error"

    def test_an_inchikey_that_is_not_one_is_rejected_by_the_schema(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        run = full_run(
            monkeypatch,
            compound_claims=[
                compound_claim("A statement about a compound.", inchikey="not-an-inchikey")
            ],
        )
        any_rejection(run.blocks()[-1])

    def test_find_chembl_targets_may_not_carry_an_inchikey(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        run = full_run(
            monkeypatch,
            compound_claims=[
                compound_claim(
                    "The accession maps to one ChEMBL target.",
                    source_tool="find_chembl_targets",
                    inchikey=ASPIRIN_KEY,
                )
            ],
        )
        any_rejection(run.blocks()[-1])
