"""Gene registration by the curator from an HGNC-verified identity (docs/CONTRACT.md 18.43.4, piece 8.5).

`curate(genes=...)` may insert a row into `genes` only from a `VerifiedGene` (built from HGNC's own answer),
insert-only, once per gene per call, logged as one `guard:register_gene` step. These tests pin both
directions -- the accepted twin for every refusal:

* accepted: a non-starter (MYH7, HGNC:7577) is inserted with the right columns and its database finding filed;
  starters need nothing and log nothing; HGNC:4177 registers under its current symbol GBA1;
* refused, nothing written: no identity, a caller's reason, a dict / bare symbol / GeneIdentity in place of a
  VerifiedGene, an identity for another HGNC id, a symbol or Ensembl id held by another row;
* never updated: an existing row stays exactly as it was whatever identity is offered for it;
* `VerifiedGene` validation, the symbol-only row (no aliases, contract 18.45.1) and the single-UniProt rule;
* contract 18.45: a gene is registered only when at least one of its findings passes the content and run
  checks; otherwise nothing is inserted, each finding keeps its own reason and a skipped step is logged.

Everything runs on `GeneRegistryConn` (tests/agents/gene_registry_fakes.py), which raises on any statement
it does not know -- an UPDATE of `genes` included. No database, network or API key.
"""
from __future__ import annotations

import copy
import uuid
from typing import Any

import pytest
from pydantic import ValidationError

from bioagents.agents.claims import Finding, Provenance
from bioagents.agents.curator import VerifiedGene, curate
from bioagents.genomics.ids import GeneIdentity
from bioagents.retrieval.embedder import FakeEmbedder
from bioagents.steplog import MemorySink, StepLogger
from tests.agents.curator_fakes import APOE, SNCA
from tests.agents.gene_registry_fakes import (
    GBA1,
    GBA1_ENSEMBL,
    MYH7,
    MYH7_DOC,
    MYH7_ENSEMBL,
    GeneRegistryConn,
    GeneRegistryDB,
    hgnc_for,
)

PROVENANCE = Provenance(source="fake-agent", tool_version="0", parameters={}, timestamp="2026-11-07T00:00:00Z")
UNKNOWN = "HGNC:99999"


def myh7(**overrides: Any) -> VerifiedGene:
    values: dict[str, Any] = {
        "source": "hgnc", "hgnc_id": MYH7, "symbol": "MYH7", "ensembl_id": MYH7_ENSEMBL,
        "uniprot_ids": ["P12883"],
    }
    values.update(overrides)
    return VerifiedGene(**values)


class Env:
    def __init__(self) -> None:
        self.db = GeneRegistryDB()
        self.conn = GeneRegistryConn(self.db)
        self.run_id = self.db.add_run()
        self.sink = MemorySink()
        self.logger = StepLogger(self.run_id, [self.sink])

    def finding(self, hgnc_id: str = MYH7, statement: str = "MYH7 is listed in the database record.") -> Finding:
        return Finding(
            hgnc_id=hgnc_id, kind="other", evidence_tier="database", statement=statement, payload={},
            source_agent="fake-agent", run_id=self.run_id, provenance=PROVENANCE,
        )

    def curate(self, findings: list[Finding], genes: Any, *, logged: bool = True) -> Any:
        return curate(self.conn, FakeEmbedder(), findings, genes=genes,
                      step_logger=self.logger if logged else None)

    def register_steps(self) -> list[Any]:
        return [r for r in self.sink.records if (r.kind, r.name) == ("guard", "register_gene")]


@pytest.fixture
def env() -> Env:
    return Env()


def only_reason(result: Any) -> str:
    assert result.accepted == []
    assert len(result.rejected) == 1, result.rejected
    return result.rejected[0][1]


# ================================================================================== accepted


def test_a_verified_non_starter_is_inserted_with_the_right_columns_and_its_finding_filed(env: Env) -> None:
    result = env.curate([env.finding()], {MYH7: myh7(ensembl_id=f"{MYH7_ENSEMBL}.12")})

    assert result.rejected == [] and len(result.accepted) == 1
    assert env.db.genes[MYH7] == {
        "hgnc_id": MYH7, "symbol": "MYH7", "ensembl_id": MYH7_ENSEMBL,  # the version is cut off
        "uniprot_id": "P12883", "name": "", "aliases": [],  # symbol only (contract 18.45.1)
    }
    (stored,) = env.db.findings.values()
    assert stored["hgnc_id"] == MYH7 and stored["evidence_tier"] == "database"
    assert stored["chunk_id"] is not None  # a database fact gets its write-back chunk


def test_exactly_one_register_step_per_gene_per_call(env: Env) -> None:
    findings = [env.finding(statement=f"MYH7 database fact {i}.") for i in range(3)]
    result = env.curate(findings, {MYH7: myh7()})

    assert len(result.accepted) == 3
    (step,) = env.register_steps()
    assert step.inputs == {"hgnc_id": MYH7, "identity_source": "hgnc", "symbol": "MYH7"}
    assert step.output == {"outcome": "inserted", "reason": None}
    assert step.duration_ms >= 0
    assert len(env.conn.gene_inserts) == 1


def test_one_step_per_gene_when_two_genes_are_registered_in_one_call(env: Env) -> None:
    other = VerifiedGene(source="hgnc", hgnc_id="HGNC:7576", symbol="MYH6", ensembl_id="ENSG00000197616")
    findings = [env.finding(), env.finding("HGNC:7576", "MYH6 is listed in the database record."),
                env.finding(statement="MYH7 second fact.")]
    result = env.curate(findings, {MYH7: myh7(), "HGNC:7576": other})

    assert len(result.accepted) == 3
    assert sorted(s.inputs["hgnc_id"] for s in env.register_steps()) == ["HGNC:7576", MYH7]


def test_starters_need_no_identity_and_log_no_register_step(env: Env) -> None:
    result = env.curate([env.finding(APOE, "APOE is listed in the database record."),
                         env.finding(SNCA, "SNCA is listed in the database record.")], {})

    assert len(result.accepted) == 2 and result.rejected == []
    assert env.register_steps() == []
    assert env.conn.gene_inserts == []


def test_without_genes_nothing_is_registered_as_before_18_43(env: Env) -> None:
    reason = only_reason(env.curate([env.finding()], None))
    assert reason == f"unknown gene: {MYH7}"  # the old reason, no registration attempted
    assert MYH7 not in env.db.genes and env.register_steps() == []


def test_registration_works_without_a_step_logger(env: Env) -> None:
    result = env.curate([env.finding()], {MYH7: myh7()}, logged=False)
    assert len(result.accepted) == 1 and MYH7 in env.db.genes


def test_gba1_registers_under_its_current_symbol(env: Env) -> None:
    # The fake table seeds only APOE, SNCA and MAPT; migration 0002 seeds GBA1, so this path is fake-only.
    assert GBA1 not in env.db.genes
    gene = VerifiedGene(source="hgnc", hgnc_id=GBA1, symbol="GBA1", ensembl_id=GBA1_ENSEMBL,
                        uniprot_ids=["P04062"])
    result = env.curate([env.finding(GBA1, "GBA1 is listed in the database record.")], {GBA1: gene})

    assert len(result.accepted) == 1
    assert env.db.genes[GBA1]["symbol"] == "GBA1"
    assert all(g["symbol"] != "GBA" for g in env.db.genes.values())


# ================================================================================== refused


def test_no_identity_offered_is_refused_with_the_reason(env: Env) -> None:
    reason = only_reason(env.curate([env.finding()], {}))
    assert reason == f"unknown gene: {MYH7} (not registered: no HGNC-verified identity was supplied for it)"
    assert MYH7 not in env.db.genes and env.db.findings == {}
    (step,) = env.register_steps()
    assert step.inputs == {"hgnc_id": MYH7, "identity_source": None, "symbol": None}
    assert step.output["outcome"] == "refused"


def test_a_callers_string_reason_is_passed_through(env: Env) -> None:
    why = "HGNC could not be read (LLMTimeoutError)"
    reason = only_reason(env.curate([env.finding()], {MYH7: why}))
    assert reason == f"unknown gene: {MYH7} (not registered: {why})"
    assert env.conn.gene_inserts == []


@pytest.mark.parametrize("offered", [
    pytest.param({"source": "hgnc", "hgnc_id": MYH7, "symbol": "MYH7", "ensembl_id": MYH7_ENSEMBL}, id="dict"),
    pytest.param(GeneIdentity(hgnc_id=MYH7, symbol="MYH7", ensembl_id=MYH7_ENSEMBL), id="GeneIdentity"),
])
def test_anything_but_a_verified_gene_is_refused_and_nothing_inserted(env: Env, offered: Any) -> None:
    reason = only_reason(env.curate([env.finding()], {MYH7: offered}))
    assert reason.endswith("(not registered: what was supplied is not an HGNC-verified identity)")
    assert env.conn.gene_inserts == [] and MYH7 not in env.db.genes


def test_a_symbol_from_model_text_is_never_an_identity(env: Env) -> None:
    """A bare string is a reason, never an identity: "MYH7" from model text registers nothing."""
    reason = only_reason(env.curate([env.finding()], {MYH7: "MYH7"}))
    assert reason == f"unknown gene: {MYH7} (not registered: MYH7)"
    assert env.conn.gene_inserts == [] and MYH7 not in env.db.genes


def test_an_identity_for_another_id_is_refused_and_nothing_inserted(env: Env) -> None:
    before = copy.deepcopy(env.db.genes)
    reason = only_reason(env.curate([env.finding(APOE, "APOE is listed in the database record.")],
                                    {APOE: myh7()}))
    assert reason == f"unknown gene: {APOE} (not registered: the identity supplied is for {MYH7}, not {APOE})"
    assert env.db.genes == before and env.conn.gene_inserts == []


def test_an_identity_for_another_id_under_an_unknown_key_is_refused(env: Env) -> None:
    reason = only_reason(env.curate([env.finding(UNKNOWN, "A database fact.")], {UNKNOWN: myh7()}))
    assert f"the identity supplied is for {MYH7}, not {UNKNOWN}" in reason
    assert MYH7 not in env.db.genes and UNKNOWN not in env.db.genes


def test_a_symbol_held_by_another_row_is_refused_naming_that_row(env: Env) -> None:
    gene = VerifiedGene(source="hgnc", hgnc_id=UNKNOWN, symbol="APOE", ensembl_id="ENSG00000999999")
    reason = only_reason(env.curate([env.finding(UNKNOWN, "A database fact.")], {UNKNOWN: gene}))
    assert reason == f"unknown gene: {UNKNOWN} (not registered: symbol APOE already belongs to {APOE} in the gene table)"
    assert UNKNOWN not in env.db.genes and env.db.findings == {}


def test_an_ensembl_id_held_by_another_row_is_refused_naming_that_row(env: Env) -> None:
    gene = VerifiedGene(source="hgnc", hgnc_id=UNKNOWN, symbol="NEWGENE1", ensembl_id="ENSG00000130203")
    reason = only_reason(env.curate([env.finding(UNKNOWN, "A database fact.")], {UNKNOWN: gene}))
    assert reason.endswith(f"Ensembl id ENSG00000130203 already belongs to {APOE} in the gene table)")
    assert UNKNOWN not in env.db.genes


def test_the_register_step_records_a_refusal_reason(env: Env) -> None:
    gene = VerifiedGene(source="hgnc", hgnc_id=UNKNOWN, symbol="APOE", ensembl_id="ENSG00000999999")
    env.curate([env.finding(UNKNOWN, "A database fact.")], {UNKNOWN: gene})
    (step,) = env.register_steps()
    assert step.output == {"outcome": "refused",
                           "reason": f"symbol APOE already belongs to {APOE} in the gene table"}


# ================================================================================== never updated


def test_an_existing_row_is_never_updated_whatever_identity_is_offered(env: Env) -> None:
    before = copy.deepcopy(env.db.genes[APOE])
    changed = VerifiedGene(source="hgnc", hgnc_id=APOE, symbol="APOE2", ensembl_id="ENSG00000130203",
                           uniprot_ids=["Q99999"], name="a different name")
    result = env.curate([env.finding(APOE, "APOE is listed in the database record.")], {APOE: changed})

    assert env.db.genes[APOE] == before
    assert len(result.accepted) == 1  # the gene is known, so its finding is still filed
    (step,) = env.register_steps()
    assert step.output == {"outcome": "already present", "reason": None}


def test_a_gene_registered_in_one_call_is_already_present_in_the_next(env: Env) -> None:
    env.curate([env.finding()], {MYH7: myh7()})
    stored = copy.deepcopy(env.db.genes[MYH7])
    env.curate([env.finding(statement="Another MYH7 fact.")], {MYH7: myh7(symbol="MYH7B", name="other")})

    assert env.db.genes[MYH7] == stored
    assert [s.output["outcome"] for s in env.register_steps()] == ["inserted", "already present"]


# ================================================================================== VerifiedGene


@pytest.mark.parametrize("overrides", [
    pytest.param({"source": "model"}, id="source-model"),
    pytest.param({"ensembl_id": ""}, id="empty-ensembl"),
    pytest.param({"ensembl_id": "ENST00000355349"}, id="transcript-not-gene"),
    pytest.param({"symbol": "MYH 7"}, id="symbol-with-space"),
    pytest.param({"symbol": ""}, id="empty-symbol"),
    pytest.param({"hgnc_id": "7577"}, id="bare-number-id"),
    pytest.param({"name": "x" * 401}, id="name-too-long"),
    pytest.param({"extra": 1}, id="extra-field"),
])
def test_verified_gene_refuses_malformed_identities(overrides: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        myh7(**overrides)


def test_verified_gene_accepts_the_shapes_hgnc_really_uses() -> None:
    """Accepted twins: hyphen, dot, '@' and lower-case letters are real HGNC symbol characters."""
    for symbol in ("HLA-DRB1", "C4orf3", "IGH@", "MT-ND1"):
        assert myh7(symbol=symbol).symbol == symbol
    assert myh7(ensembl_id=f" {MYH7_ENSEMBL}.9 ").ensembl_id == MYH7_ENSEMBL
    assert myh7().name == ""


def test_verified_gene_is_frozen() -> None:
    gene = myh7()
    with pytest.raises(ValidationError):
        gene.symbol = "OTHER"  # type: ignore[misc]


# ================================================================================== aliases and UniProt


def test_verified_gene_has_no_aliases_field() -> None:
    """Contract 18.45.1: aliases are added only by hand, so the model refuses them (extra fields forbidden)."""
    assert "aliases" not in VerifiedGene.model_fields
    assert "aliases" not in myh7().model_dump()
    with pytest.raises(ValidationError):
        myh7(aliases=["CMH1"])
    with pytest.raises(ValidationError):
        myh7(aliases=[])


def test_the_registered_row_has_no_aliases_even_when_hgnc_returns_some(env: Env) -> None:
    """HGNC's record for MYH7 lists CMH1 and MPD1; the row the curator writes is symbol only."""
    from bioagents.cli import _hgnc_verified_gene

    assert MYH7_DOC["alias_symbol"]  # the fixture really carries aliases
    gene = _hgnc_verified_gene(hgnc_for(MYH7_DOC), MYH7)
    assert isinstance(gene, VerifiedGene)
    result = env.curate([env.finding()], {MYH7: gene})

    assert len(result.accepted) == 1
    assert env.db.genes[MYH7]["aliases"] == []
    (insert,) = env.conn.gene_inserts
    assert insert["aliases"] == []


def test_registration_issues_no_taken_terms_read(env: Env) -> None:
    """The alias filter (and its read of every other gene's terms) is gone with the aliases."""
    env.curate([env.finding()], {MYH7: myh7()})
    assert MYH7 in env.db.genes
    assert env.conn.statements  # the fake really records what ran
    assert not any("SELECT symbol, aliases FROM genes" in text for text in env.conn.statements)


# ================================================================================== register only if a finding can pass (18.45)

FORBIDDEN = "MYH7 is confirmed in the database record."  # 'confirmed' is banned for a database-tier statement
FORBIDDEN_REASON = "database finding uses forbidden wording: 'confirmed'"
SKIPPED_OUTPUT = {"outcome": "skipped", "reason": "no finding for this gene passes the content and run checks"}


def test_a_gene_whose_only_finding_fails_content_is_not_registered(env: Env) -> None:
    result = env.curate([env.finding(statement=FORBIDDEN)], {MYH7: myh7()})

    assert only_reason(result) == FORBIDDEN_REASON  # its own reason, not "unknown gene"
    assert env.conn.gene_inserts == [] and MYH7 not in env.db.genes
    assert env.db.findings == {}
    (step,) = env.register_steps()
    assert step.inputs == {"hgnc_id": MYH7, "identity_source": "hgnc", "symbol": "MYH7"}
    assert step.output == SKIPPED_OUTPUT


def test_twin_one_passing_finding_registers_the_gene_once_with_no_aliases(env: Env) -> None:
    findings = [env.finding(statement=FORBIDDEN), env.finding(), env.finding(statement="MYH7 second fact.")]
    result = env.curate(findings, {MYH7: myh7()})

    assert len(env.conn.gene_inserts) == 1
    assert env.db.genes[MYH7]["aliases"] == []
    assert len(result.accepted) == 2
    assert [(f.statement, why) for f, why in result.rejected] == [(FORBIDDEN, FORBIDDEN_REASON)]
    (step,) = env.register_steps()
    assert step.output == {"outcome": "inserted", "reason": None}


def test_twin_the_passing_finding_may_come_after_the_failing_one(env: Env) -> None:
    """Registration looks ahead over the whole call, not only at the first finding of the gene."""
    result = env.curate([env.finding(statement=FORBIDDEN), env.finding()], {MYH7: myh7()})
    assert len(result.accepted) == 1 and len(env.conn.gene_inserts) == 1


def test_a_gene_whose_only_finding_names_an_unknown_run_is_not_registered(env: Env) -> None:
    missing_run = str(uuid.uuid4())
    finding = env.finding().model_copy(update={"run_id": missing_run})
    result = env.curate([finding], {MYH7: myh7()})

    assert only_reason(result) == f"unknown run: {missing_run}"
    assert env.conn.gene_inserts == [] and MYH7 not in env.db.genes
    (step,) = env.register_steps()
    assert step.output == SKIPPED_OUTPUT


def test_each_failing_finding_keeps_its_own_reason_when_the_gene_is_skipped(env: Env) -> None:
    missing_run = str(uuid.uuid4())
    bad_run = env.finding(statement="MYH7 other fact.").model_copy(update={"run_id": missing_run})
    result = env.curate([env.finding(statement=FORBIDDEN), bad_run], {MYH7: myh7()})

    assert result.accepted == []
    assert [why for _, why in result.rejected] == [FORBIDDEN_REASON, f"unknown run: {missing_run}"]
    assert env.conn.gene_inserts == []
    assert len(env.register_steps()) == 1  # skipped once per gene per call, not once per finding


def test_a_skip_with_no_verified_gene_offered_logs_no_register_step(env: Env) -> None:
    """The skipped step is logged only when a VerifiedGene was offered; the finding still gets its own reason."""
    result = env.curate([env.finding(statement=FORBIDDEN)], {MYH7: "HGNC could not be read (TimeoutError)"})
    assert only_reason(result) == FORBIDDEN_REASON
    assert env.register_steps() == [] and env.conn.gene_inserts == []


def test_a_skip_without_a_step_logger_still_refuses_with_the_reason(env: Env) -> None:
    result = env.curate([env.finding(statement=FORBIDDEN)], {MYH7: myh7()}, logged=False)
    assert only_reason(result) == FORBIDDEN_REASON and env.conn.gene_inserts == []


def test_a_skipped_gene_does_not_block_another_genes_registration(env: Env) -> None:
    other = VerifiedGene(source="hgnc", hgnc_id="HGNC:7576", symbol="MYH6", ensembl_id="ENSG00000197616")
    findings = [env.finding(statement=FORBIDDEN), env.finding("HGNC:7576", "MYH6 is listed in the database record.")]
    result = env.curate(findings, {MYH7: myh7(), "HGNC:7576": other})

    assert len(result.accepted) == 1
    assert [f["hgnc_id"] for f in env.db.findings.values()] == ["HGNC:7576"]
    assert [why for _, why in result.rejected] == [FORBIDDEN_REASON]
    assert "HGNC:7576" in env.db.genes and MYH7 not in env.db.genes
    assert {s.inputs["hgnc_id"]: s.output["outcome"] for s in env.register_steps()} == {
        MYH7: "skipped", "HGNC:7576": "inserted",
    }


@pytest.mark.parametrize(("accessions", "stored"), [
    (["P12883"], "P12883"),
    ([" p12883 "], "P12883"),
    (["P12883", "P12883"], "P12883"),
    (["P12883", "Q14896"], None),
    ([], None),
    (["not-an-accession"], None),
])
def test_only_a_single_valid_uniprot_accession_is_stored(env: Env, accessions: list[str],
                                                         stored: str | None) -> None:
    env.curate([env.finding()], {MYH7: myh7(uniprot_ids=accessions)})
    assert env.db.genes[MYH7]["uniprot_id"] == stored
