"""Agent 8 round-2 review fixes (contract 15.12), pinned as regressions.

* Literature claims go through agent 3's `verify_claim` (metadata values equal to the database column, 12.8's
  metadata-only rule, numbers in the evidence) and fail closed without a working connection, with no DSN text.
* Tiers are decided per output block: a statement quoting a statistic (percentile, CAI, robust z, tau, entropy,
  q-value), by word or by a number found only in a statistic block, must be `computational_prediction`.
* Every tool statement names a target and is checked against ONE result of its tool that names that target, with
  other entities' rows removed: no pooling across genes, isoforms or seed families; ids written must be there.
* External error text with a banned word becomes "details withheld"; the MANE README is never cached.
* ENCORI refuses a gene that HGNC lists without an Ensembl id, before any ENCORI request.
* Disease isoform-usage questions are refused before the loop; GTEx tissue questions are not.
* SIGN RULE (implemented in parallel; the tests marked below fail until it lands): a number's sign must match.

Only the edges are fake (scripted FakeLLMClient, FakeEmbedder, fake connection factory, httpx.MockTransport).
No network, database or API key.
"""
from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any

import httpx
import pytest
from pydantic import ValidationError

from bioagents.agents import transcript_analyst as ta
from bioagents.agents.transcript_analyst import unsupported_reason
from bioagents.config import Settings
from bioagents.genomics.cache import GenomicsHTTPClient
from bioagents.retrieval.session import RetrievalSession
from bioagents.tools import ToolContext, ToolRegistry
from bioagents.transcripts.background import CACHE_FILE
from bioagents.transcripts.ensembl import make_transcripts_client
from bioagents.transcripts.mane import README_FILE
from bioagents.transcripts.tools import WITHHELD, make_transcript_tools
from tests.agents.test_transcript_analyst import (
    CHUNK_1,
    HGNC,
    FakeTime,
    Run,
    call,
    corpus,
    done,
    failures_of,
    happy_script,
    quote,
    search,
    stmt,
    submit,
    turn,
)
from tests.retrieval.helpers import FakeConnectionFactory, make_chunk
from tests.transcripts.conftest import standard_background
from tests.transcripts.helpers import (
    MANE_DIR,
    README_TEXT,
    FakeEnsembl,
    Router,
    hgnc_routes,
    mane_routes,
    t1,
    text_response,
    tst1_hgnc,
)
from tests.transcripts.mirna_helpers import (
    ENCORI_PATH,
    MIR15A,
    encori_by_target,
    encori_row,
    encori_tsv,
    make_test_mirna_client,
    mirbase_routes,
)

DSN_SECRET = "s3cret-pw"
DSN = f"postgresql://bio:{DSN_SECRET}@127.0.0.1:5432/bioagents"
DOC_ID = 101  # make_row(1) belongs to document 101
MANE_T = "ENST00000000001.3"
GTEX_A = "ENST00000000001.2"  # dominant in both GTEx tissues: Brain_Cortex 0.75, Liver 0.7143
GTEX_B = "ENST00000000012.1"
SIGN_RULE = "SIGN RULE (contract 15.12) is being implemented in parallel; expected to fail until it lands"


# ------------------------------------------------------------------------------ helpers


def document_row(**overrides: Any) -> dict[str, Any]:
    row = {"id": DOC_ID, "source": "pubmed", "title": "Paper 1", "authors": [], "journal": "Journal of Tests",
           "pub_year": 2023, "doi": "10.1000/test.1", "pmid": "30000001", "pmcid": None}
    row.update(overrides)
    return row


def doc_factory(document: dict[str, Any] | None = None) -> FakeConnectionFactory:
    """The standard agent-8 corpus plus agent 3's documents SELECT answered with one row."""
    base = corpus()
    doc = document or document_row()

    def respond(sql: str, params: Any) -> list[dict[str, Any]]:
        if "FROM documents WHERE id" in sql:
            wanted = params[0] if isinstance(params, (tuple, list)) else None
            return [dict(doc)] if wanted == doc["id"] else []
        return base(sql, params)

    return FakeConnectionFactory(respond)


def meta(value: str, field: str = "pub_year") -> dict[str, Any]:
    return {"kind": "metadata", "document_id": DOC_ID, "field": field, "value": value}


def run_claims(tmp_path: Path, *claims: dict[str, Any]) -> Run:
    return Run(tmp_path, happy_script(claims=list(claims)), factory=doc_factory())


def run_tool(tmp_path: Path, tool: str, *results: dict[str, Any]) -> Run:
    """search, list_transcripts, regions, one more gene-level tool call, then submit `results`."""
    # Contract 15.13: isoform_usage_gtex's defaulted fields are now required; send the stated defaults.
    extra = {"dataset_id": "gtex_v10", "max_isoforms": 30} if tool == "isoform_usage_gtex" else {}
    return Run(tmp_path, happy_script(turn(call(tool, hgnc_id=HGNC, **extra)), results=list(results)))


def accepted(run: Run) -> bool:
    subs = run.submissions()
    return bool(subs) and subs[-1]["accepted"] is True


def outputs_with(*items: tuple[str, dict[str, Any], dict[str, Any]]) -> ta.ToolOutputs:
    outputs = ta.ToolOutputs()
    for name, args, output in items:
        outputs.record(name, args, output)
    return outputs


def check(outputs: ta.ToolOutputs, tool: str, target: str, statement: str,
          tier: str = "computational_prediction") -> list[str]:
    item = ta.ToolStatement(tool=tool, target=target, statement=statement, evidence_tier=tier)
    return ta._result_failures([item], outputs)


STATS = "transcript_sequence_stats"
GTEX = "isoform_usage_gtex"


# ------------------------------------------------------------------------------ literature claims: agent 3's checks


def test_a_metadata_value_that_differs_from_the_database_column_is_rejected(tmp_path):
    run = run_claims(tmp_path, {"statement": "The paper was published in 2021.", "citations": [meta("2021")]})
    found = failures_of(run)
    assert any(f"metadata value does not match document {DOC_ID} pub_year" in f for f in found), found
    assert run.report.status == "error"


def test_a_correct_pub_year_claim_is_accepted(tmp_path):
    run = run_claims(tmp_path, {"statement": "The paper was published in 2023.", "citations": [meta("2023")]})
    assert accepted(run), run.submissions()
    assert run.report.status == "ok" and len(run.report.claims) == 1


def test_a_metadata_only_claim_asserting_a_finding_is_rejected(tmp_path):
    claim = {"statement": "The paper published in 2023 reports an upstream ATG in TST1.", "citations": [meta("2023")]}
    found = failures_of(run_claims(tmp_path, claim))
    assert any("statement says more than the cited document record" in f for f in found), found


def test_a_number_in_a_claim_that_is_not_in_its_quote_is_rejected(tmp_path):
    claim = {"statement": "A paper reports a short TST1 5' UTR with 2 upstream ATGs.", "citations": [quote()]}
    found = failures_of(run_claims(tmp_path, claim))
    assert any("statement contains a number that is not in its quotes or metadata values" in f for f in found), found


def _direct_submit(conn_factory: Any, claims: list[dict[str, Any]]) -> tuple[dict[str, Any], list[Any]]:
    session = RetrievalSession()
    session.record([make_chunk(1, text=CHUNK_1)])
    searched = threading.Event()
    searched.set()
    sink: list[Any] = []
    tool = ta.make_submit_report_tool(session, ta.ToolOutputs(), searched, sink, conn_factory)
    args = ta.SubmitReportInput(status="ok", message="Scope note.", results=[], claims=claims)
    return tool.fn(args, ToolContext(run_id="r")), sink


def _raising_factory() -> Any:
    raise RuntimeError(f"could not connect to {DSN}")


@pytest.mark.parametrize("conn_factory", [None, _raising_factory], ids=["no_factory", "factory_raises"])
def test_claims_without_a_working_database_are_rejected_and_no_dsn_leaks(conn_factory):
    claim = {"statement": "A paper reports a short TST1 5' UTR.", "citations": [quote()]}
    out, sink = _direct_submit(conn_factory, [claim])
    assert out["accepted"] is False and sink == []
    assert any("database could not be reached" in f for f in out["failures"]), out
    text = repr(out)
    assert DSN_SECRET not in text and "postgresql://" not in text and "127.0.0.1" not in text


def test_a_submission_without_claims_needs_no_database():
    out, sink = _direct_submit(None, [])
    # No claim and no result: rejected only for having nothing, never for the missing database.
    assert out["failures"] == ["ok needs at least one result or claim"], out
    outputs = outputs_with(("list_transcripts", {"hgnc_id": HGNC},
                            {"status": "ok", "hgnc_id": HGNC, "n_transcripts": 1, "transcripts": []}))
    searched = threading.Event()
    searched.set()
    tool = ta.make_submit_report_tool(RetrievalSession(), outputs, searched, sink, None)
    args = ta.SubmitReportInput(status="ok", message="", claims=[],
                                results=[stmt("list_transcripts", "Ensembl lists 1 transcript.")])
    out = tool.fn(args, ToolContext(run_id="r"))
    assert out["accepted"] is True, out


# ------------------------------------------------------------------------------ per-block tiers (stats tool)


@pytest.mark.parametrize(
    "statement",
    ["The CAI of the MANE Select transcript is 1.0.",
     "The 5' UTR length is at the 75.0th percentile.",
     "The robust z of the 5' UTR length is 0.674."],
)
def test_a_statistic_quoted_as_database_is_rejected(tmp_path, statement):
    run = run_tool(tmp_path, STATS, stmt("transcript_sequence_stats", statement))
    found = failures_of(run)
    assert any("it quotes a statistic" in f and "computational_prediction" in f for f in found), found


@pytest.mark.parametrize(
    "statement",
    ["The computed CAI of the MANE Select transcript is 1.0.",
     "The 5' UTR length is at the computed 75.0th percentile.",
     "The computed robust z of the 5' UTR length is 0.674."],
)
def test_the_same_statistic_as_a_computed_prediction_is_accepted(tmp_path, statement):
    run = run_tool(tmp_path, STATS, stmt("transcript_sequence_stats", statement, "computational_prediction"))
    assert accepted(run), run.submissions()


def test_a_number_found_only_in_a_statistic_block_is_rejected_as_database(tmp_path):
    run = run_tool(tmp_path, STATS, stmt("transcript_sequence_stats", "The 5' UTR length value is 0.674."))
    found = failures_of(run)
    assert any("it quotes a statistic (number(s) ['0.674'])" in f for f in found), found


def test_sequence_facts_lengths_pass_as_database(tmp_path):
    run = run_tool(tmp_path, STATS, stmt("transcript_sequence_stats", "The MANE Select 5' UTR is 16 nt and the 3' UTR is 10 nt."))
    assert accepted(run), run.submissions()


# ------------------------------------------------------------------------------ per-block tiers (GTEx)


@pytest.mark.parametrize(
    "statement",
    [f"{GTEX_A} has a tau of 0.1134 across GTEx tissues.",
     f"{GTEX_A} has a Shannon entropy of 0.971 bits.",
     f"{GTEX_A} scores 0.1134 across GTEx tissues."],
)
def test_gtex_tau_or_entropy_as_database_is_rejected(tmp_path, statement):
    run = run_tool(tmp_path, GTEX, stmt("isoform_usage_gtex", statement, target=GTEX_A))
    found = failures_of(run)
    assert any("it quotes a statistic" in f for f in found), found


def test_gtex_tau_as_a_computed_prediction_is_accepted(tmp_path):
    run = run_tool(tmp_path, GTEX, stmt(
        "isoform_usage_gtex", f"{GTEX_A} has a computed tau of 0.1134 across GTEx tissues.",
        "computational_prediction", target=GTEX_A))
    assert accepted(run), run.submissions()


def test_a_gtex_dominant_fraction_passes_as_database(tmp_path):
    run = run_tool(tmp_path, GTEX, stmt(
        "isoform_usage_gtex", f"In GTEx Brain_Cortex, {GTEX_A} has a dominant fraction of 0.75 of the median TPM.",
        target=GTEX_A))
    assert accepted(run), run.submissions()


def test_isoform_b_cannot_use_isoform_a_s_dominant_fraction(tmp_path):
    run = run_tool(tmp_path, GTEX, stmt(
        "isoform_usage_gtex", f"In GTEx Brain_Cortex, {GTEX_B} has a dominant fraction of 0.75.", target=GTEX_B))
    found = failures_of(run)
    assert any(f"do not appear in the isoform_usage_gtex result for {GTEX_B}" in f for f in found), found


# ------------------------------------------------------------------------------ targets


@pytest.mark.parametrize("target", ["ENST00000099999", "HGNC:2222"])
def test_a_target_no_result_names_is_rejected(tmp_path, target):
    run = Run(tmp_path, happy_script(results=[stmt("list_transcripts", "Ensembl lists 1 transcript.",
                                                   target=target)]))
    found = failures_of(run)
    assert any(f"no ok list_transcripts result in this run names {target}" in f for f in found), found


def test_an_enst_in_the_statement_that_is_not_in_the_result_is_rejected(tmp_path):
    run = Run(tmp_path, happy_script(results=[stmt(
        "list_transcripts", "Ensembl lists 1 transcript; ENST00000000099.1 is listed beside it.")]))
    found = failures_of(run)
    assert any("id(s) ['ENST00000000099.1'] are not in the list_transcripts result for HGNC:1111" in f
               for f in found), found


@pytest.mark.parametrize(
    "target",
    ["APP", "TST1", "HGNC:", "hgnc:1111", "HGNC:12345678", "ENST123", "ENST00000000001.", "ACGTACG", "ACGUAC",
     "hsa-", "mmu-miR-15a-5p", "HGNC:1111; DROP TABLE", f"{MANE_T} extra", ""],
)
def test_a_malformed_target_fails_validation(target):
    with pytest.raises(ValidationError):
        ta.ToolStatement(tool="list_transcripts", target=target, statement="x", evidence_tier="database")


@pytest.mark.parametrize("target", [HGNC, MANE_T, "ENST00000000001", "AGCAGCA", "hsa-miR-15a-5p", "hsa-let-7a-5p"])
def test_well_formed_targets_pass_validation(target):
    ta.ToolStatement(tool="list_transcripts", target=target, statement="x", evidence_tier="database")


def test_a_submission_with_a_malformed_target_is_never_stored(tmp_path):
    bad = {**stmt("list_transcripts", "Ensembl lists 1 transcript."), "target": "TST1"}
    run = Run(tmp_path, happy_script(results=[bad]))
    assert run.report.status == "error" and run.report.results == []
    assert run.submissions() == []  # rejected by argument validation before submit_report ran
    assert any(block.get("is_error") for block in run.blocks())


# Hand-built outputs make the cross-entity cases exact.
FAMILIES = outputs_with(("mirna_seed_enrichment", {"hgnc_id": HGNC}, {
    "status": "ok", "transcript_id": MANE_T, "enriched": [],
    "lowest_p": [
        {"seed": "UGCGCGC", "members": ["hsa-miR-t1-5p"], "q_bh": 0.0123, "fold": 3.5},
        {"seed": "UUUGCGC", "members": ["hsa-miR-t2-5p"], "q_bh": 0.5, "fold": 1.1},
    ],
}))


def test_family_a_s_q_value_cannot_back_a_statement_about_family_b():
    found = check(FAMILIES, "mirna_seed_enrichment", "UUUGCGC", "The computed q-value of this family is 0.0123.")
    assert any("do not appear in the mirna_seed_enrichment result for UUUGCGC" in f for f in found), found


@pytest.mark.parametrize("target", ["UGCGCGC", "hsa-miR-t1-5p"])
def test_family_a_s_q_value_backs_a_statement_about_family_a(target):
    assert check(FAMILIES, "mirna_seed_enrichment", target, "The computed q-value of this family is 0.0123.") == []


GENES = outputs_with(
    ("list_transcripts", {"hgnc_id": "HGNC:613"},
     {"status": "ok", "hgnc_id": "HGNC:613", "symbol": "APOE", "n_transcripts": 7, "transcripts": []}),
    ("list_transcripts", {"hgnc_id": "HGNC:620"},
     {"status": "ok", "hgnc_id": "HGNC:620", "symbol": "APP", "n_transcripts": 12, "transcripts": []}),
)


def test_an_apoe_result_cannot_back_an_app_targeted_statement():
    found = check(GENES, "list_transcripts", "HGNC:620", "Ensembl lists 7 transcripts for APP.", "database")
    assert any("do not appear in the list_transcripts result for HGNC:620" in f for f in found), found


def test_numbers_are_never_pooled_across_two_results():
    found = check(GENES, "list_transcripts", "HGNC:620", "Ensembl lists 12 transcripts for APP and 7 for APOE.",
                  "database")
    assert found, "7 is only in APOE's result; it may not back an APP statement"


def test_each_gene_s_own_result_backs_its_own_statement():
    assert check(GENES, "list_transcripts", "HGNC:613", "Ensembl lists 7 transcripts for APOE.", "database") == []
    assert check(GENES, "list_transcripts", "HGNC:620", "Ensembl lists 12 transcripts for APP.", "database") == []


# ------------------------------------------------------------------------------ SIGN RULE (15.12, in parallel)


def _z(value: float) -> ta.ToolOutputs:
    return outputs_with(("transcript_sequence_stats", {"hgnc_id": HGNC},
                         {"status": "ok", "transcript_id": MANE_T, "robust_z": {"utr5_len": value}}))


def test_sign_rule_minus_in_the_statement_against_a_positive_result_is_rejected():
    found = check(_z(1.25), "transcript_sequence_stats", HGNC, "The computed robust z of the UTR length is -1.25.")
    assert found, f"-1.25 accepted against +1.25. {SIGN_RULE}"


def test_sign_rule_positive_statement_against_a_negative_result_is_rejected():
    found = check(_z(-1.25), "transcript_sequence_stats", HGNC, "The computed robust z of the UTR length is 1.25.")
    assert found, f"1.25 accepted against -1.25. {SIGN_RULE}"


def test_sign_rule_unicode_minus_matches_a_negative_result():
    assert check(_z(-1.25), "transcript_sequence_stats", HGNC,
                 "The computed robust z of the UTR length is −1.25.") == []


def test_sign_rule_matching_signs_pass():
    assert check(_z(1.25), "transcript_sequence_stats", HGNC, "The computed robust z of the UTR length is 1.25.") == []
    assert check(_z(-1.25), "transcript_sequence_stats", HGNC, "The computed robust z of the UTR length is -1.25.") == []


# ------------------------------------------------------------------------------ tool level: README and ENCORI


class _Tools:
    """The eight transcript tools on fake hosts, with an on-disk HTTP cache so 'not cached' means something."""

    def __init__(self, tmp_path: Path, *, readme: Any = None, hgnc_doc: dict[str, Any] | None = None) -> None:
        time = FakeTime()
        bg_dir = tmp_path / "bg"
        bg_dir.mkdir(parents=True, exist_ok=True)
        (bg_dir / CACHE_FILE).write_text(standard_background().model_dump_json(), encoding="utf-8")
        routes = FakeEnsembl(t1()).routes()
        routes.update(mane_routes())
        if readme is not None:
            routes[MANE_DIR + README_FILE] = readme
        self.ens = Router(routes)
        self.hgnc = Router(hgnc_routes(hgnc_doc if hgnc_doc is not None else tst1_hgnc()))
        mirna = dict(mirbase_routes())
        mirna[ENCORI_PATH] = encori_by_target({"TST1": encori_tsv(
            [encori_row(MIR15A.accession, MIR15A.name, gene_id="ENSG00000000001", gene_name="TST1")])})
        self.mirna = Router(mirna)
        self.clients = [
            make_transcripts_client(tmp_path / "http-cache", transport=httpx.MockTransport(self.ens),
                                    sleep=time.sleep, clock=time.clock, rng=lambda: 0.5),
            GenomicsHTTPClient(None, transport=httpx.MockTransport(self.hgnc), min_interval_s=0.0, sleep=time.sleep,
                               clock=time.clock, rng=lambda: 0.5),
            make_test_mirna_client(self.mirna, time),
        ]
        http, identity_http, mirna_http = self.clients
        self.registry = ToolRegistry()
        for tool in make_transcript_tools(http, identity_http, bg_dir, settings=Settings(fold_shuffles=5,
                                          mirna_shuffles=7), mirna_http=mirna_http):
            self.registry.register(tool)
        self.ctx = ToolContext(run_id="run-r2", settings=Settings(fold_shuffles=5, mirna_shuffles=7))

    def run(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        result = self.registry.execute(name, args, self.ctx)
        assert result.ok is True, result.content
        return result.data

    def close(self) -> None:
        for client in self.clients:
            client.close()


class _Readmes:
    """Serves a README with a banned word first, then the pinned one."""

    def __init__(self) -> None:
        self.bodies = [README_TEXT.replace("MANE Version\t1.5", "MANE Version\tproven")]
        self.calls = 0

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.calls += 1
        return text_response(self.bodies.pop(0) if self.bodies else README_TEXT)


def test_a_mane_readme_with_a_banned_word_is_refused_with_details_withheld_and_never_cached(tmp_path):
    readmes = _Readmes()
    tools = _Tools(tmp_path, readme=readmes)
    try:
        first = tools.run("get_transcript_regions", {"hgnc_id": HGNC})
        calls_after_first = readmes.calls
        second = tools.run("get_transcript_regions", {"hgnc_id": HGNC})
    finally:
        tools.close()
    assert first["status"] == "refused", first
    assert first["message"].startswith(WITHHELD), first["message"]
    assert "proven" not in first["message"].lower()
    assert "'proven'" not in json.dumps(first)  # the README's text never reaches the model ("provenance" is a key)
    assert second["status"] == "ok", second  # the good README was fetched again, not the cached bad one
    assert second["transcript_id"] == MANE_T
    assert calls_after_first >= 1 and readmes.calls > calls_after_first  # fetched again on the next call


def test_a_gene_with_no_ensembl_id_is_refused_by_clip_interactions_before_encori(tmp_path):
    tools = _Tools(tmp_path, hgnc_doc=tst1_hgnc(ensembl_id=None))
    try:
        out = tools.run("mirna_clip_interactions", {"hgnc_id": HGNC, "clip_min_experiments": 1, "max_rows": 50})
    finally:
        tools.close()
    assert out["status"] == "refused", out
    assert "no Ensembl gene id" in out["message"]
    assert not any(ENCORI_PATH in target for target in tools.mirna.targets), tools.mirna.targets
    assert "mirnas" not in out or out["mirnas"] == []


# ------------------------------------------------------------------------------ out of scope (15.4, 15.12)


@pytest.mark.parametrize(
    "question",
    ["How does APP isoform usage change in Alzheimer's patients?",
     "Does TST1 transcript usage differ between ALS cases and controls?",
     "Describe APP isoform usage in the cortex of Huntington patients."],
)
def test_disease_isoform_usage_questions_are_refused(question):
    assert unsupported_reason(question) is not None


@pytest.mark.parametrize(
    "question",
    ["How does APP isoform usage vary across GTEx tissues?",
     "Does TST1 isoform usage differ between brain and liver?",
     "Which TST1 isoform usage pattern is seen in brain tissues?"],
)
def test_tissue_isoform_usage_questions_are_not_refused(question):
    assert unsupported_reason(question) is None


# ------------------------------------------------------------------------------ guard against helper drift


def test_the_helpers_use_the_real_submit_path(tmp_path):
    run = Run(tmp_path, [turn(search()), turn(submit("not_found")), done()])
    assert run.report.status == "not_found"
