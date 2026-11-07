"""The CLI's HGNC check before curation (docs/CONTRACT.md 18.43.4, piece 8.5).

`cli._hgnc_verified_gene` turns HGNC's own record for one HGNC id into a `VerifiedGene`, or a sentence saying
why there is none; `cli._verify_unregistered_genes` asks it only for genes the gene table lacks, one logged
`tool:hgnc_identity` step each; `cli.curate_findings` hands the result to the real curator.

`genomics.ids.resolve_gene_identity` runs unmodified on `FakeHgncHttp`, which answers HGNC REST URLs from
canned documents. No network, database or API key.
"""
from __future__ import annotations

from typing import Any

import pytest

from bioagents import cli
from bioagents.agents.claims import Finding, Provenance
from bioagents.agents.curator import VerifiedGene
from bioagents.llm.errors import LLMTimeoutError
from bioagents.retrieval.embedder import FakeEmbedder
from bioagents.steplog import MemorySink, StepLogger
from tests.agents.curator_fakes import APOE
from tests.agents.gene_registry_fakes import (
    GBA1,
    GBA1_DOC,
    GBA1_ENSEMBL,
    MYH7,
    MYH7_DOC,
    MYH7_ENSEMBL,
    FakeHgncHttp,
    GeneRegistryConn,
    GeneRegistryDB,
    hgnc_for,
)

PROVENANCE = Provenance(source="fake-agent", tool_version="0", parameters={}, timestamp="2026-11-07T00:00:00Z")


def _logger() -> tuple[StepLogger, MemorySink]:
    sink = MemorySink()
    return StepLogger("run-hgnc-tests", [sink]), sink


def _finding(hgnc_id: str, run_id: str, statement: str = "A database fact about the gene.") -> Finding:
    return Finding(hgnc_id=hgnc_id, kind="other", evidence_tier="database", statement=statement, payload={},
                   source_agent="fake-agent", run_id=run_id, provenance=PROVENANCE)


# ===================================================================== _hgnc_verified_gene


def test_hgncs_record_for_myh7_becomes_a_verified_gene() -> None:
    http = hgnc_for(MYH7_DOC)
    gene = cli._hgnc_verified_gene(http, MYH7)
    assert isinstance(gene, VerifiedGene)
    assert gene.model_dump() == {
        "source": "hgnc", "hgnc_id": MYH7, "symbol": "MYH7", "ensembl_id": MYH7_ENSEMBL,
        "uniprot_ids": ["P12883"], "name": "",  # HGNC's aliases CMH1/MPD1 are not carried (18.45.1)
    }
    # a deterministic lookup by id: exactly one HGNC fetch, by hgnc_id
    assert http.urls == ["https://rest.genenames.org/fetch/hgnc_id/HGNC%3A7577"]


def test_hgnc_4177_registers_as_gba1_never_the_previous_symbol_gba() -> None:
    gene = cli._hgnc_verified_gene(hgnc_for(GBA1_DOC), GBA1)
    assert isinstance(gene, VerifiedGene)
    assert gene.symbol == "GBA1" and gene.ensembl_id == GBA1_ENSEMBL
    dumped = gene.model_dump()
    assert "aliases" not in dumped  # symbol only: neither prev_symbol GBA nor alias GLUC is carried
    assert "GBA" not in dumped.values() and "GLUC" not in str(dumped)


# ----------------------------------------------------- contract 18.45: exact HGNC id only, no fallback

_EXACT_ID_ONLY_URL = "https://rest.genenames.org/fetch/hgnc_id/"


@pytest.mark.parametrize("bad", [
    pytest.param("HGNC:", id="no-digits"),
    pytest.param("hgnc:613x", id="lower-case-and-trailing-letter"),
    pytest.param("hgnc:613", id="lower-case-prefix"),
    pytest.param("613", id="bare-number"),
    pytest.param("HGNC:613 ", id="trailing-space-not-stripped"),
    pytest.param(" HGNC:613", id="leading-space-not-stripped"),
    pytest.param("HGNC:613\n", id="trailing-newline"),
    pytest.param("HGNC:613x", id="trailing-letter"),
    pytest.param("HGNC: 613", id="inner-space"),
    pytest.param("APOE", id="a-symbol"),
    pytest.param("ENSG00000130203", id="an-ensembl-id"),
    pytest.param("", id="empty"),
])
def test_a_malformed_hgnc_id_is_refused_before_any_http_call(bad: str) -> None:
    http = hgnc_for({**MYH7_DOC, "hgnc_id": "HGNC:613", "symbol": "APOE"})
    reason = cli._hgnc_verified_gene(http, bad)
    assert reason == f"{bad!r} is not an HGNC id such as HGNC:620"
    assert http.urls == []


@pytest.mark.parametrize("bad", [None, 613, ["HGNC:613"]])
def test_a_non_string_hgnc_id_is_refused_before_any_http_call(bad: Any) -> None:
    http = FakeHgncHttp()
    assert cli._hgnc_verified_gene(http, bad) == f"{bad!r} is not an HGNC id such as HGNC:620"
    assert http.urls == []


def test_twin_a_well_formed_hgnc_id_is_accepted_and_fetched_by_id() -> None:
    """Accepted twin of the malformed ids above: exactly "HGNC:<digits>"."""
    apoe_doc = {"hgnc_id": "HGNC:613", "symbol": "APOE", "ensembl_gene_id": "ENSG00000130203",
                "alias_symbol": ["AD2"], "prev_symbol": [], "uniprot_ids": ["P02649"], "entrez_id": "348"}
    http = hgnc_for(apoe_doc)
    gene = cli._hgnc_verified_gene(http, "HGNC:613")
    assert isinstance(gene, VerifiedGene) and gene.hgnc_id == "HGNC:613" and gene.symbol == "APOE"
    assert http.urls == [_EXACT_ID_ONLY_URL + "HGNC%3A613"]


def test_an_id_hgnc_does_not_hold_never_falls_back_to_a_symbol_or_alias_search() -> None:
    """resolve_gene_identity would go on to fetch/symbol and search/prev_symbol, search/alias_symbol; this does not."""
    http = FakeHgncHttp({
        # documents a symbol, previous-symbol or alias lookup WOULD find, were one made
        ("symbol", "HGNC%3A7577"): [MYH7_DOC],
        ("prev_symbol", "HGNC%3A7577"): [MYH7_DOC],
        ("alias_symbol", "HGNC%3A7577"): [MYH7_DOC],
    })
    assert cli._hgnc_verified_gene(http, MYH7) == f"HGNC holds no gene {MYH7}"
    assert http.urls == [_EXACT_ID_ONLY_URL + "HGNC%3A7577"]
    assert not any("/search/" in url or "/fetch/symbol" in url for url in http.urls)


def test_every_lookup_is_by_exact_id_even_when_the_record_is_found() -> None:
    for doc, hgnc_id in ((MYH7_DOC, MYH7), (GBA1_DOC, GBA1)):
        http = hgnc_for(doc)
        assert isinstance(cli._hgnc_verified_gene(http, hgnc_id), VerifiedGene)
        assert http.urls == [_EXACT_ID_ONLY_URL + hgnc_id.replace(":", "%3A")]


def test_hgnc_answering_a_different_id_is_refused() -> None:
    other = {**MYH7_DOC, "hgnc_id": "HGNC:7576", "symbol": "MYH6"}
    http = FakeHgncHttp({("hgnc_id", "HGNC%3A7577"): [other]})
    assert cli._hgnc_verified_gene(http, MYH7) == f"HGNC answered HGNC:7576 when asked for {MYH7}"


def test_hgnc_holding_no_such_gene_says_so() -> None:
    assert cli._hgnc_verified_gene(FakeHgncHttp(), MYH7) == f"HGNC holds no gene {MYH7}"


@pytest.mark.parametrize("error", [LLMTimeoutError("timed out"), ValueError("not json"),
                                   RuntimeError("socket closed")])
def test_hgnc_unreadable_gives_the_error_type_only(error: Exception) -> None:
    reason = cli._hgnc_verified_gene(FakeHgncHttp(error=error), MYH7)
    assert reason == f"HGNC could not be read ({type(error).__name__})"
    assert str(error) not in reason


def test_a_record_without_an_ensembl_id_is_refused() -> None:
    doc = {**MYH7_DOC, "ensembl_gene_id": None}
    reason = cli._hgnc_verified_gene(hgnc_for(doc), MYH7)
    assert reason == "HGNC lists no Ensembl gene id for it, and the gene table requires one"


@pytest.mark.parametrize(("overrides", "field"), [
    ({"symbol": "MYH 7"}, "symbol"),
    ({"ensembl_gene_id": "ENST00000355349"}, "ensembl_id"),
])
def test_a_record_that_does_not_fit_the_gene_table_names_the_field(overrides: dict[str, Any], field: str) -> None:
    reason = cli._hgnc_verified_gene(hgnc_for({**MYH7_DOC, **overrides}), MYH7)
    assert reason == f"HGNC's record for it does not fit the gene table ({field})"


# ===================================================================== _verify_unregistered_genes


def test_only_unregistered_genes_are_looked_up_once_each_and_logged() -> None:
    conn = GeneRegistryConn(GeneRegistryDB())
    http = hgnc_for(MYH7_DOC)
    built: list[int] = []

    def factory() -> Any:
        built.append(1)
        return http

    logger, sink = _logger()
    findings = [_finding(APOE, "r"), _finding(MYH7, "r"), _finding(MYH7, "r", "Another fact.")]
    genes = cli._verify_unregistered_genes(conn, findings, factory, logger)

    assert set(genes) == {MYH7} and isinstance(genes[MYH7], VerifiedGene)
    assert built == [1]
    assert len(http.urls) == 1
    (step,) = sink.records
    assert (step.kind, step.name, step.inputs) == ("tool", "hgnc_identity", {"hgnc_id": MYH7})
    assert step.output == {"outcome": "verified", "symbol": "MYH7", "ensembl_id": MYH7_ENSEMBL}
    assert conn.events[-1] == "rollback"  # the read transaction is ended before the curator runs


def test_all_genes_registered_means_no_client_is_built_and_nothing_logged() -> None:
    conn = GeneRegistryConn(GeneRegistryDB())

    def factory() -> Any:
        raise AssertionError("the HGNC client factory must not be called when every gene is registered")

    logger, sink = _logger()
    assert cli._verify_unregistered_genes(conn, [_finding(APOE, "r")], factory, logger) == {}
    assert sink.records == []


def test_an_unverified_gene_is_logged_with_its_reason() -> None:
    conn = GeneRegistryConn(GeneRegistryDB())
    logger, sink = _logger()
    genes = cli._verify_unregistered_genes(conn, [_finding(MYH7, "r")], FakeHgncHttp, logger)
    assert genes == {MYH7: f"HGNC holds no gene {MYH7}"}
    (step,) = sink.records
    assert step.output == {"outcome": "unverified", "reason": f"HGNC holds no gene {MYH7}"}


# ===================================================================== curate_findings end to end


def _curate(db: GeneRegistryDB, findings: list[Finding], identity_http: Any) -> tuple[Any, MemorySink]:
    logger, sink = _logger()
    result = cli.curate_findings(lambda: GeneRegistryConn(db), FakeEmbedder(), findings, logger,
                                 identity_http=identity_http)
    return result, sink


def test_curate_findings_registers_a_hgnc_verified_gene_and_files_its_finding() -> None:
    db = GeneRegistryDB()
    run_id = db.add_run()
    result, sink = _curate(db, [_finding(MYH7, run_id)], lambda: hgnc_for(MYH7_DOC))

    assert result is not None and len(result.accepted) == 1 and result.rejected == []
    assert db.genes[MYH7]["symbol"] == "MYH7" and db.genes[MYH7]["ensembl_id"] == MYH7_ENSEMBL
    assert [(r.kind, r.name) for r in sink.records] == [
        ("tool", "hgnc_identity"), ("guard", "register_gene"), ("guard", "curate")]


def test_curate_findings_without_identity_http_registers_nothing() -> None:
    db = GeneRegistryDB()
    run_id = db.add_run()
    result, sink = _curate(db, [_finding(MYH7, run_id)], None)
    assert result is not None and result.rejected[0][1] == f"unknown gene: {MYH7}"
    assert MYH7 not in db.genes
    assert [(r.kind, r.name) for r in sink.records] == [("guard", "curate")]


def test_hgnc_answering_another_id_leaves_the_finding_refused_with_that_reason() -> None:
    db = GeneRegistryDB()
    run_id = db.add_run()
    other = {**MYH7_DOC, "hgnc_id": "HGNC:7576", "symbol": "MYH6", "ensembl_gene_id": "ENSG00000197616"}
    http = FakeHgncHttp({("hgnc_id", "HGNC%3A7577"): [other]})
    result, _ = _curate(db, [_finding(MYH7, run_id)], lambda: http)

    assert result is not None and result.accepted == []
    assert result.rejected[0][1] == (
        f"unknown gene: {MYH7} (not registered: HGNC answered HGNC:7576 when asked for {MYH7})")
    assert MYH7 not in db.genes and "HGNC:7576" not in db.genes


def test_a_client_factory_that_raises_still_curates_and_refuses_unknown_genes(caplog: Any) -> None:
    db = GeneRegistryDB()
    run_id = db.add_run()

    def factory() -> Any:
        raise RuntimeError("no client today")

    result, _ = _curate(db, [_finding(MYH7, run_id), _finding(APOE, run_id, "APOE database fact.")], factory)
    assert result is not None
    assert len(result.accepted) == 1  # the registered starter is still filed
    assert result.rejected[0][1] == (
        f"unknown gene: {MYH7} (not registered: no HGNC-verified identity was supplied for it)")
    assert "verifying unregistered genes failed: RuntimeError" in caplog.text
