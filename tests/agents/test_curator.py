"""Agent 4, the dossier curator (docs/CONTRACT.md sections 12.1, 12.5 and 12.7).

`curate` is the only writer of the compounding knowledge base, so the property under test is that
nothing gets in without traceable evidence: a known gene, a run that exists, citations that exist and
point at literature, a write-back chunk of its own tier for anything that is not literature, and no
wording that dresses a prediction up as a fact.

Most tests use `FakeDossierDB`/`FakeDossierConn` (tests/agents/curator_fakes.py) and `FakeEmbedder`,
so they need no database and never touch an API. The tests at the bottom are marked `db` and repeat
the write path against a real Postgres in a throw-away database, because a finding cannot be deleted.
"""
from __future__ import annotations

import os
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

import psycopg
import pytest

from bioagents.agents.claims import (
    CitedAnswer,
    Edge,
    Entity,
    Finding,
    Provenance,
    Reference,
    VerifiedClaim,
)
from bioagents.agents.curator import CurationResult, curate, findings_from_answer
from bioagents.config import EMBEDDING_DIM
from bioagents.retrieval.embedder import FakeEmbedder
from tests.agents.curator_fakes import APOE, MAPT, SNCA, FakeDBError, FakeDossierConn, FakeDossierDB

STATEMENT = "APOE is expressed in astrocytes."
PREDICTION = "The predicted distance between the two residues is 12 angstrom."
PROVENANCE = Provenance(
    source="agent-2", tool_version="1.0.0", parameters={}, timestamp="2026-10-31T00:00:00+00:00",
)
FORBIDDEN_WORDS = ["proves", "proven", "proof", "validated", "confirms", "confirmed", "established"]
NON_LITERATURE_TIERS = ["database", "computational_prediction"]


# =============================================================== fake-backed curate tests

@dataclass
class Env:
    """A fake database holding one run, one paper, one literature chunk and one quote citation."""

    db: FakeDossierDB
    conn: FakeDossierConn
    run_id: str
    document_id: int
    chunk_id: int
    citation_id: int

    def finding(self, **overrides: Any) -> Finding:
        args: dict[str, Any] = {
            "hgnc_id": APOE, "kind": "other", "evidence_tier": "literature", "statement": STATEMENT,
            "payload": {}, "source_agent": "agent-2", "run_id": self.run_id, "provenance": PROVENANCE,
            "citation_ids": [self.citation_id], "edges": [],
        }
        args.update(overrides)
        return Finding(**args)

    def non_literature(self, tier: str = "computational_prediction", **overrides: Any) -> Finding:
        args: dict[str, Any] = {
            "evidence_tier": tier, "statement": PREDICTION, "citation_ids": [],
            "payload": {"plddt": 88.5} if overrides.get("kind") == "structure" else {},
        }
        args.update(overrides)
        return self.finding(**args)

    def failing_conn(self, fail_on: str, **kw: Any) -> FakeDossierConn:
        return FakeDossierConn(self.db, fail_on=fail_on, **kw)


@pytest.fixture
def env() -> Env:
    db = FakeDossierDB()
    run_id = db.add_run()
    document_id = db.add_document()
    chunk_id = db.add_chunk(document_id, gene_ids=(APOE,))
    citation_id = db.add_citation(run_id, document_id, chunk_id=chunk_id, claim=STATEMENT)
    return Env(db, FakeDossierConn(db), run_id, document_id, chunk_id, citation_id)


def gene_edge(predicate: str = "mentioned_in", gene: str = APOE, paper: str = "31234567") -> Edge:
    return Edge(subject=Entity(type="gene", id=gene), predicate=predicate, object=Entity(type="paper", id=paper))


def reason(result: CurationResult) -> str:
    assert result.accepted == [], f"expected a rejection, got {result.accepted}"
    assert len(result.rejected) == 1
    return result.rejected[0][1]


# ------------------------------------------------------------------------------------ happy path

def test_a_literature_finding_is_appended(env: Env) -> None:
    result = curate(env.conn, FakeEmbedder(), [env.finding(edges=[gene_edge()])])
    assert result.rejected == []
    assert len(result.accepted) == 1
    assert result.edges == 1
    assert result.chunks == 0  # literature never writes a chunk: the system must not cite itself

    (stored,) = env.db.findings.values()
    assert stored["hgnc_id"] == APOE
    assert stored["statement"] == STATEMENT
    assert stored["chunk_id"] is None
    assert stored["citation_ids"] == [env.citation_id]
    assert stored["run_id"] == env.run_id
    assert stored["provenance"]["source"] == "agent-2"
    assert [edge["predicate"] for edge in env.db.edges_of(stored["id"])] == ["mentioned_in"]


def test_an_empty_batch_does_nothing(env: Env) -> None:
    result = curate(env.conn, FakeEmbedder(), [])
    assert result == CurationResult(accepted=[], rejected=[], edges=0, chunks=0)
    assert env.db.findings == {}


def test_the_callers_work_is_committed_before_anything_is_validated(env: Env) -> None:
    curate(env.conn, FakeEmbedder(), [])
    assert env.conn.events[0] == "commit"


def test_several_findings_each_get_their_own_commit(env: Env) -> None:
    second = env.db.add_citation(env.run_id, env.document_id, chunk_id=env.chunk_id, claim="A second claim.")
    findings = [env.finding(), env.finding(statement="A second claim.", citation_ids=[second])]
    result = curate(env.conn, FakeEmbedder(), findings)
    assert len(result.accepted) == 2
    assert env.conn.events.count("commit") >= 3  # the opening commit plus one per finding


def test_the_same_edge_listed_twice_is_stored_once(env: Env) -> None:
    result = curate(env.conn, FakeEmbedder(), [env.finding(edges=[gene_edge(), gene_edge()])])
    assert result.edges == 1
    assert len(env.db.edges) == 1


def test_different_edges_are_all_stored(env: Env) -> None:
    edges = [gene_edge(), gene_edge(paper="doc:9"), gene_edge(predicate="mentioned_with")]
    result = curate(env.conn, FakeEmbedder(), [env.finding(edges=edges)])
    assert result.edges == 3
    assert len(env.db.edges) == 3


def test_a_finding_without_edges_is_fine(env: Env) -> None:
    result = curate(env.conn, FakeEmbedder(), [env.finding()])
    assert len(result.accepted) == 1
    assert result.edges == 0


# ------------------------------------------------------------------------- the write-back chunk

@pytest.mark.parametrize("tier", NON_LITERATURE_TIERS)
def test_a_non_literature_finding_gets_a_write_back_chunk_of_its_own_tier(env: Env, tier: str) -> None:
    result = curate(env.conn, FakeEmbedder(), [env.non_literature(tier)])
    assert len(result.accepted) == 1
    assert result.chunks == 1

    (document,) = env.db.agent_documents()
    assert document["title"] == f"Gene dossier: APOE ({APOE})"
    (chunk,) = env.db.chunks_of(document["id"])
    assert chunk["evidence_tier"] == tier          # never 'literature': it must not be retrievable as one
    assert chunk["gene_ids"] == [APOE]
    assert chunk["section"] == "other"
    assert chunk["text"] == PREDICTION
    assert chunk["chunk_index"] == 0
    assert len(chunk["embedding"]) == EMBEDDING_DIM
    assert chunk["token_count"] == round(len(PREDICTION.split()) * 1.3)

    (stored,) = env.db.findings.values()
    assert stored["chunk_id"] == chunk["id"]


def test_a_second_prediction_reuses_the_genes_dossier_document(env: Env) -> None:
    findings = [env.non_literature(), env.non_literature(statement="A second predicted statement.")]
    result = curate(env.conn, FakeEmbedder(), findings)
    assert len(result.accepted) == 2
    assert result.chunks == 2
    (document,) = env.db.agent_documents()
    assert [chunk["chunk_index"] for chunk in env.db.chunks_of(document["id"])] == [0, 1]


def test_each_gene_gets_its_own_dossier_document(env: Env) -> None:
    findings = [
        env.non_literature(),
        env.non_literature(hgnc_id=SNCA, statement="A predicted statement about SNCA."),
    ]
    result = curate(env.conn, FakeEmbedder(), findings)
    assert len(result.accepted) == 2
    titles = sorted(doc["title"] for doc in env.db.agent_documents())
    assert titles == [f"Gene dossier: APOE ({APOE})", f"Gene dossier: SNCA ({SNCA})"]


def test_the_dossier_document_uses_the_injected_current_year(env: Env) -> None:
    curate(env.conn, FakeEmbedder(), [env.non_literature()], now=lambda: datetime(2031, 5, 1, tzinfo=UTC))
    (document,) = env.db.agent_documents()
    assert document["pub_year"] == 2031


def test_the_write_back_chunk_is_embedded_from_the_statement(env: Env) -> None:
    embedder = FakeEmbedder()
    curate(env.conn, embedder, [env.non_literature()])
    (document,) = env.db.agent_documents()
    (chunk,) = env.db.chunks_of(document["id"])
    assert chunk["embedding"] == pytest.approx(embedder.embed([PREDICTION])[0])


def test_a_literature_finding_is_never_embedded(env: Env) -> None:
    class ExplodingEmbedder:
        dim = EMBEDDING_DIM

        def embed(self, texts: list[str]) -> list[list[float]]:
            raise AssertionError("a literature finding must not be embedded")

    result = curate(env.conn, ExplodingEmbedder(), [env.finding()])
    assert len(result.accepted) == 1


# ---------------------------------------------------------------------------- rejection reasons

def test_unknown_gene_is_rejected(env: Env) -> None:
    assert reason(curate(env.conn, FakeEmbedder(), [env.finding(hgnc_id="HGNC:999999")])) == (
        "unknown gene: HGNC:999999"
    )


def test_a_blank_statement_is_rejected(env: Env) -> None:
    """`Finding` already requires an alphanumeric character, so this needs an unvalidated object."""
    blank = Finding.model_construct(
        hgnc_id=APOE, kind="other", evidence_tier="literature", statement="   ",
        payload={}, source_agent="agent-2", run_id=env.run_id, provenance=PROVENANCE,
        citation_ids=[env.citation_id], edges=[],
    )
    assert reason(curate(env.conn, FakeEmbedder(), [blank])) == "blank statement"
    assert env.db.findings == {}


@pytest.mark.parametrize("tier", NON_LITERATURE_TIERS)
def test_a_literature_claim_from_another_tier_is_rejected(env: Env, tier: str) -> None:
    finding = env.finding(kind="literature_claim", evidence_tier=tier, citation_ids=[])
    assert reason(curate(env.conn, FakeEmbedder(), [finding])) == "literature_claim from a non-literature tier"


def test_a_literature_finding_without_citation_ids_is_rejected(env: Env) -> None:
    finding = env.finding(kind="other", citation_ids=[])
    assert reason(curate(env.conn, FakeEmbedder(), [finding])) == "literature finding without citation ids"


def test_a_non_uuid_run_id_is_rejected(env: Env) -> None:
    assert reason(curate(env.conn, FakeEmbedder(), [env.finding(run_id="not-a-uuid")])).startswith(
        "invalid run id"
    )


def test_a_non_uuid_run_id_does_not_abort_the_rest_of_the_batch(env: Env) -> None:
    second = env.db.add_citation(env.run_id, env.document_id, chunk_id=env.chunk_id, claim="A good claim.")
    findings = [
        env.finding(run_id="not-a-uuid"),
        env.finding(statement="A good claim.", citation_ids=[second]),
        env.finding(run_id=""),
    ]
    result = curate(env.conn, FakeEmbedder(), findings)
    assert len(result.accepted) == 1
    assert [r[1].split(":")[0] for r in result.rejected] == ["invalid run id", "invalid run id"]
    assert [f["statement"] for f in env.db.findings.values()] == ["A good claim."]


def test_an_unknown_run_is_rejected(env: Env) -> None:
    missing = str(uuid.uuid4())
    assert reason(curate(env.conn, FakeEmbedder(), [env.finding(run_id=missing)])) == f"unknown run: {missing}"


@pytest.mark.parametrize("citation_ids", [[999_999], [0], [-1], [2**63]])
def test_a_citation_id_that_does_not_exist_is_rejected(env: Env, citation_ids: list[int]) -> None:
    finding = env.finding(citation_ids=citation_ids)
    assert reason(curate(env.conn, FakeEmbedder(), [finding])).startswith("citation id does not exist")


def test_one_bad_citation_id_among_good_ones_is_rejected(env: Env) -> None:
    finding = env.finding(citation_ids=[env.citation_id, 999_999])
    assert reason(curate(env.conn, FakeEmbedder(), [finding])) == "citation id does not exist: [999999]"


def test_a_citation_on_one_of_our_own_dossier_documents_is_rejected(env: Env) -> None:
    """12.1: a prediction must not become literature by being cited; the system must not cite itself."""
    agent_document = env.db.add_document(source="agent", title=f"Gene dossier: APOE ({APOE})")
    agent_chunk = env.db.add_chunk(agent_document, evidence_tier="computational_prediction")
    citation = env.db.add_citation(env.run_id, agent_document, chunk_id=agent_chunk, claim=STATEMENT)
    finding = env.finding(citation_ids=[citation])
    assert reason(curate(env.conn, FakeEmbedder(), [finding])) == (
        f"citation {citation} does not point at literature"
    )


@pytest.mark.parametrize("tier", NON_LITERATURE_TIERS)
def test_a_literature_finding_citing_a_non_literature_chunk_is_rejected(env: Env, tier: str) -> None:
    chunk = env.db.add_chunk(env.document_id, evidence_tier=tier)
    citation = env.db.add_citation(env.run_id, env.document_id, chunk_id=chunk, claim=STATEMENT)
    finding = env.finding(citation_ids=[citation])
    assert reason(curate(env.conn, FakeEmbedder(), [finding])) == (
        f"citation {citation} does not point at literature"
    )


def test_a_literature_finding_cited_only_by_metadata_is_rejected(env: Env) -> None:
    """A metadata citation evidences a bibliographic fact, so nothing ties the gene to the statement. Contract
    12.7 requires a cited chunk tagged with the finding's gene, and such a finding has no cited chunk at all."""
    citation = env.db.add_citation(env.run_id, env.document_id, chunk_id=None, kind="metadata", quote=None)
    result = curate(env.conn, FakeEmbedder(), [env.finding(citation_ids=[citation])])
    assert result.accepted == []
    assert "gene" in reason(result)


def test_an_edge_naming_an_unknown_gene_is_rejected(env: Env) -> None:
    finding = env.finding(edges=[gene_edge(gene="HGNC:999999")])
    assert reason(curate(env.conn, FakeEmbedder(), [finding])) == "edge names unknown gene: ['HGNC:999999']"


def test_an_edge_naming_a_non_gene_node_is_not_checked_against_genes(env: Env) -> None:
    edge = Edge(
        subject=Entity(type="gene", id=APOE), predicate="mentioned_with",
        object=Entity(type="disease", id="alzheimers_disease"),
    )
    assert len(curate(env.conn, FakeEmbedder(), [env.finding(edges=[edge])]).accepted) == 1


def test_a_gene_to_gene_edge_checks_both_ends(env: Env) -> None:
    edge = Edge(
        subject=Entity(type="gene", id=APOE), predicate="interacts_with",
        object=Entity(type="gene", id="HGNC:999998"),
    )
    assert reason(curate(env.conn, FakeEmbedder(), [env.finding(edges=[edge])])) == (
        "edge names unknown gene: ['HGNC:999998']"
    )


# ------------------------------------------------------------------------------------ duplicates

def test_re_curating_the_same_finding_is_a_duplicate(env: Env) -> None:
    first = curate(env.conn, FakeEmbedder(), [env.finding()])
    assert len(first.accepted) == 1
    second = curate(env.conn, FakeEmbedder(), [env.finding()])
    assert reason(second) == "duplicate"
    assert len(env.db.findings) == 1


def test_a_duplicate_in_the_same_batch_is_caught(env: Env) -> None:
    result = curate(env.conn, FakeEmbedder(), [env.finding(), env.finding()])
    assert len(result.accepted) == 1
    assert [r[1] for r in result.rejected] == ["duplicate"]


def test_citation_order_does_not_make_a_new_finding(env: Env) -> None:
    second = env.db.add_citation(env.run_id, env.document_id, chunk_id=env.chunk_id, claim=STATEMENT)
    curate(env.conn, FakeEmbedder(), [env.finding(citation_ids=[env.citation_id, second])])
    again = curate(env.conn, FakeEmbedder(), [env.finding(citation_ids=[second, env.citation_id])])
    assert reason(again) == "duplicate"


def test_a_different_statement_is_not_a_duplicate(env: Env) -> None:
    other = env.db.add_citation(env.run_id, env.document_id, chunk_id=env.chunk_id, claim="Another claim.")
    curate(env.conn, FakeEmbedder(), [env.finding()])
    result = curate(env.conn, FakeEmbedder(), [env.finding(statement="Another claim.", citation_ids=[other])])
    assert len(result.accepted) == 1


def test_a_different_agent_is_not_a_duplicate(env: Env) -> None:
    curate(env.conn, FakeEmbedder(), [env.finding()])
    result = curate(env.conn, FakeEmbedder(), [env.finding(source_agent="agent-5")])
    assert len(result.accepted) == 1


def test_a_different_citation_set_is_not_a_duplicate(env: Env) -> None:
    other = env.db.add_citation(env.run_id, env.document_id, chunk_id=env.chunk_id, claim=STATEMENT)
    curate(env.conn, FakeEmbedder(), [env.finding()])
    result = curate(env.conn, FakeEmbedder(), [env.finding(citation_ids=[other])])
    assert len(result.accepted) == 1


# ------------------------------------------------------------- wording that overstates evidence

@pytest.mark.parametrize("tier", NON_LITERATURE_TIERS)
@pytest.mark.parametrize("word", FORBIDDEN_WORDS)
def test_forbidden_wording_is_rejected_in_both_non_literature_tiers(env: Env, tier: str, word: str) -> None:
    """12.7 fixes the check as `\\b(prov(e|es|ed|en|ing)|proof|validat\\w*|confirm\\w*|establish\\w*)\\b`,
    case-insensitive, for the `computational_prediction` AND `database` tiers."""
    statement = f"The model {word} that APOE binds the receptor."
    finding = env.non_literature(tier, statement=statement)
    assert "forbidden wording" in reason(curate(env.conn, FakeEmbedder(), [finding]))


@pytest.mark.parametrize("word", ["Proves", "PROVEN", "Validated", "CONFIRMS", "Established"])
def test_the_word_check_ignores_case(env: Env, word: str) -> None:
    finding = env.non_literature(statement=f"This {word} the mechanism for APOE.")
    assert "forbidden wording" in reason(curate(env.conn, FakeEmbedder(), [finding]))


@pytest.mark.parametrize("word", ["proves", "confirmed", "validated"])
def test_an_invisible_character_cannot_hide_a_forbidden_word(env: Env, word: str) -> None:
    """A soft hyphen (category Cf) inside the word must not get it past the check."""
    hidden = word[:3] + "­" + word[3:]
    finding = env.non_literature(statement=f"The model {hidden} that APOE binds the receptor.")
    assert "forbidden wording" in reason(curate(env.conn, FakeEmbedder(), [finding]))


@pytest.mark.parametrize("word", ["prover", "proofing", "approves", "disproves", "unvalidated"])
def test_only_whole_words_are_banned(env: Env, word: str) -> None:
    """The check is a word match, so a longer word that merely contains a stem is not a violation."""
    finding = env.non_literature(statement=f"The {word} tool scored APOE highly.")
    assert len(curate(env.conn, FakeEmbedder(), [finding]).accepted) == 1


def test_a_literature_statement_may_use_those_words(env: Env) -> None:
    """The check is tier-specific: a published paper is allowed to say a result was validated."""
    statement = "The authors report that the finding was validated in a second cohort."
    citation = env.db.add_citation(env.run_id, env.document_id, chunk_id=env.chunk_id, claim=statement)
    result = curate(env.conn, FakeEmbedder(), [env.finding(statement=statement, citation_ids=[citation])])
    assert len(result.accepted) == 1


def test_neutral_prediction_wording_is_accepted(env: Env) -> None:
    statement = "The measured distance is consistent with the distance reported in the paper."
    result = curate(env.conn, FakeEmbedder(), [env.non_literature(statement=statement)])
    assert len(result.accepted) == 1


# -------------------------------------------------------------- structure confidence metrics

@pytest.mark.parametrize(
    "payload",
    [
        {"plddt": 88.5},
        {"pLDDT": 88.5},
        {"iptm": 0.0},
        {"pae": [[1.0, 2.0], [2.0, 1.0]]},
        {"model": {"confidence": {"ipTM": 0.71}}},
        {"models": [{"plddt": 70}]},
    ],
)
def test_a_structure_prediction_with_a_confidence_metric_is_accepted(env: Env, payload: dict[str, Any]) -> None:
    finding = env.non_literature(kind="structure", payload=payload)
    assert len(curate(env.conn, FakeEmbedder(), [finding]).accepted) == 1


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"distance_angstrom": 12.0},
        {"plddt": None},
        {"plddt": "high"},
        {"plddt": -1.0},
        {"plddt": True},
        {"plddt": float("nan")},
        {"plddt": float("inf")},
        {"pae": []},
        {"resolution": 1.8},  # says nothing about a predicted model
    ],
)
def test_a_structure_prediction_without_a_usable_metric_is_rejected(env: Env, payload: dict[str, Any]) -> None:
    finding = env.non_literature(kind="structure", payload=payload)
    assert reason(curate(env.conn, FakeEmbedder(), [finding])) == (
        "structure finding has no confidence metric in its payload"
    )


def test_an_experimental_structure_may_report_a_resolution(env: Env) -> None:
    finding = env.non_literature("database", kind="structure", payload={"resolution": 1.8})
    assert len(curate(env.conn, FakeEmbedder(), [finding]).accepted) == 1


def test_only_structure_findings_need_a_confidence_metric(env: Env) -> None:
    finding = env.non_literature(kind="expression_result", payload={})
    assert len(curate(env.conn, FakeEmbedder(), [finding]).accepted) == 1


# ------------------------------------------------------------- the gene must be on the evidence

def test_a_literature_finding_whose_gene_is_not_tagged_on_a_cited_chunk_is_rejected(env: Env) -> None:
    """12.7: "curate also rejects a literature finding whose gene is not tagged on a cited chunk"."""
    chunk = env.db.add_chunk(env.document_id, gene_ids=(SNCA,), text="SNCA aggregates in Lewy bodies.")
    citation = env.db.add_citation(env.run_id, env.document_id, chunk_id=chunk, claim=STATEMENT)
    finding = env.finding(hgnc_id=APOE, citation_ids=[citation])
    result = curate(env.conn, FakeEmbedder(), [finding])
    assert result.accepted == [], "a claim about APOE was stored on evidence tagged only for SNCA"


def test_a_literature_finding_whose_gene_is_tagged_is_accepted(env: Env) -> None:
    chunk = env.db.add_chunk(env.document_id, gene_ids=(APOE, MAPT))
    citation = env.db.add_citation(env.run_id, env.document_id, chunk_id=chunk, claim=STATEMENT)
    result = curate(env.conn, FakeEmbedder(), [env.finding(citation_ids=[citation])])
    assert len(result.accepted) == 1


# ----------------------------------------------------------------------- embedding failures

def test_an_embedder_failure_becomes_a_rejection(env: Env) -> None:
    class BrokenEmbedder:
        dim = EMBEDDING_DIM

        def embed(self, texts: list[str]) -> list[list[float]]:
            raise TimeoutError("embedding service timed out")

    assert reason(curate(env.conn, BrokenEmbedder(), [env.non_literature()])) == "embedding failed: TimeoutError"
    assert env.db.findings == {}
    assert env.db.agent_documents() == []


def test_an_embedding_of_the_wrong_length_becomes_a_rejection(env: Env) -> None:
    class ShortEmbedder:
        dim = 3

        def embed(self, texts: list[str]) -> list[list[float]]:
            return [[0.1, 0.2, 0.3] for _ in texts]

    assert reason(curate(env.conn, ShortEmbedder(), [env.non_literature()])) == "embedding failed: ValueError"


def test_an_embedder_failure_does_not_stop_the_batch(env: Env) -> None:
    class OnceBrokenEmbedder:
        dim = EMBEDDING_DIM

        def __init__(self) -> None:
            self.calls = 0
            self._real = FakeEmbedder()

        def embed(self, texts: list[str]) -> list[list[float]]:
            self.calls += 1
            if self.calls == 1:
                raise ConnectionError("no route to host")
            return self._real.embed(texts)

    findings = [env.non_literature(), env.non_literature(statement="A second predicted statement.")]
    result = curate(env.conn, OnceBrokenEmbedder(), findings)
    assert len(result.accepted) == 1
    assert result.rejected[0][1] == "embedding failed: ConnectionError"


# ----------------------------------------------------- all or nothing, and no leaked details

def test_a_failure_inserting_the_edges_rolls_back_the_finding_and_its_chunk(env: Env) -> None:
    conn = env.failing_conn("INSERT INTO graph_edges")
    result = curate(conn, FakeEmbedder(), [env.non_literature(edges=[gene_edge()])])
    assert reason(result) == "write failed: FakeDBError"
    assert env.db.findings == {}
    assert env.db.edges == []
    assert env.db.agent_documents() == []  # the dossier document was created in the same transaction


def test_a_failure_inserting_the_finding_rolls_back_its_chunk(env: Env) -> None:
    conn = env.failing_conn("INSERT INTO dossier_findings")
    before = set(env.db.chunks)
    assert reason(curate(conn, FakeEmbedder(), [env.non_literature()])) == "write failed: FakeDBError"
    assert set(env.db.chunks) == before  # the write-back chunk went with the finding
    assert env.db.agent_documents() == []


def test_a_failure_inserting_the_chunk_leaves_no_finding(env: Env) -> None:
    conn = env.failing_conn("INSERT INTO chunks")
    assert reason(curate(conn, FakeEmbedder(), [env.non_literature()])) == "write failed: FakeDBError"
    assert env.db.findings == {}


def test_a_write_failure_does_not_stop_the_other_findings(env: Env) -> None:
    conn = env.failing_conn("INSERT INTO chunks")  # only the non-literature finding needs a chunk
    findings = [env.finding(), env.non_literature()]
    result = curate(conn, FakeEmbedder(), findings)
    assert len(result.accepted) == 1
    assert result.rejected[0][1] == "write failed: FakeDBError"


def test_the_rejection_reason_never_carries_the_driver_message(env: Env) -> None:
    secret = "postgresql://postgres:sup3rsecret@127.0.0.1:5432/bioagents"
    conn = env.failing_conn("INSERT INTO dossier_findings", error=FakeDBError(f"failed on {secret}"))
    text = reason(curate(conn, FakeEmbedder(), [env.non_literature()]))
    assert text == "write failed: FakeDBError"
    assert "sup3rsecret" not in text


def test_a_broken_connection_is_re_raised_rather_than_swallowed(env: Env) -> None:
    conn = env.failing_conn("INSERT INTO dossier_findings", break_connection=True)
    with pytest.raises(FakeDBError):
        curate(conn, FakeEmbedder(), [env.non_literature()])


def test_a_rejected_finding_is_returned_with_the_finding_itself(env: Env) -> None:
    bad = env.finding(hgnc_id="HGNC:999999")
    result = curate(env.conn, FakeEmbedder(), [bad])
    assert result.rejected[0][0] == bad


# =============================================================== findings_from_answer (no DB)

def answer(**overrides: Any) -> CitedAnswer:
    args: dict[str, Any] = {
        "run_id": str(uuid.uuid4()),
        "question": "Where is APOE expressed?",
        "status": "answered",
        "claims": [
            VerifiedClaim(
                statement=STATEMENT, ref_numbers=[1], citation_ids=[11], gene_ids=[APOE], document_ids=[5],
            )
        ],
        "references": [
            Reference(number=1, document_id=5, text="Smith, A. A. Title. Journal (2023).",
                      url="https://pubmed.ncbi.nlm.nih.gov/31234567/"),
        ],
    }
    args.update(overrides)
    return CitedAnswer(**args)


@pytest.mark.parametrize("status", ["not_found", "refused", "error", "max_steps"])
def test_an_answer_that_is_not_answered_yields_no_findings(status: str) -> None:
    """Rule 5: when nothing relevant was found, nothing may enter the dossier."""
    result = findings_from_answer(answer(status=status), provenance=PROVENANCE)
    assert result == []


def test_an_answer_with_no_claims_yields_no_findings() -> None:
    assert findings_from_answer(answer(claims=[]), provenance=PROVENANCE) == []


def test_one_literature_claim_becomes_one_finding() -> None:
    reply = answer()
    (finding,) = findings_from_answer(reply, provenance=PROVENANCE)
    assert finding.hgnc_id == APOE
    assert finding.kind == "literature_claim"
    assert finding.evidence_tier == "literature"
    assert finding.statement == STATEMENT
    assert finding.citation_ids == [11]
    assert finding.run_id == reply.run_id
    assert finding.source_agent == PROVENANCE.source
    assert finding.provenance == PROVENANCE
    assert finding.payload == {"question": reply.question, "ref_numbers": [1], "document_ids": [5]}


def test_the_paper_edge_uses_the_pmid_from_the_reference_url() -> None:
    (finding,) = findings_from_answer(answer(), provenance=PROVENANCE)
    assert [(e.subject.id, e.predicate, e.object.type, e.object.id) for e in finding.edges] == [
        (APOE, "mentioned_in", "paper", "31234567"),
    ]


def test_a_reference_without_a_pubmed_url_falls_back_to_the_document_id() -> None:
    reply = answer(references=[Reference(number=1, document_id=5, text="t", url="https://doi.org/10.1/x")])
    (finding,) = findings_from_answer(reply, provenance=PROVENANCE)
    assert [e.object.id for e in finding.edges] == ["doc:5"]


def test_a_reference_with_no_url_falls_back_to_the_document_id() -> None:
    reply = answer(references=[Reference(number=1, document_id=5, text="t", url=None)])
    (finding,) = findings_from_answer(reply, provenance=PROVENANCE)
    assert [e.object.id for e in finding.edges] == ["doc:5"]


def test_each_cited_paper_gets_one_edge_without_duplicates() -> None:
    reply = answer(
        claims=[VerifiedClaim(
            statement=STATEMENT, ref_numbers=[1, 2], citation_ids=[11, 12], gene_ids=[APOE],
            document_ids=[5, 6, 5],
        )],
        references=[
            Reference(number=1, document_id=5, text="t", url="https://pubmed.ncbi.nlm.nih.gov/31234567/"),
            Reference(number=2, document_id=6, text="t", url=None),
        ],
    )
    (finding,) = findings_from_answer(reply, provenance=PROVENANCE)
    assert [e.object.id for e in finding.edges] == ["31234567", "doc:6"]


def test_one_finding_per_tagged_gene() -> None:
    reply = answer(claims=[VerifiedClaim(
        statement=STATEMENT, ref_numbers=[1], citation_ids=[11], gene_ids=[APOE, SNCA], document_ids=[5],
    )])
    findings = findings_from_answer(reply, provenance=PROVENANCE)
    assert [f.hgnc_id for f in findings] == [APOE, SNCA]
    assert all(f.statement == STATEMENT for f in findings)


def test_a_repeated_gene_tag_makes_one_finding() -> None:
    reply = answer(claims=[VerifiedClaim(
        statement=STATEMENT, ref_numbers=[1], citation_ids=[11], gene_ids=[APOE, APOE], document_ids=[5],
    )])
    assert len(findings_from_answer(reply, provenance=PROVENANCE)) == 1


@pytest.mark.parametrize("tag", ["APOE", "ENSG00000130203", "hgnc:613", "HGNC:", "HGNC:613x", "", "HGNC:abc"])
def test_a_gene_tag_that_is_not_an_hgnc_id_is_skipped(tag: str) -> None:
    """Stable IDs only: a bare symbol would split one gene across several dossier records."""
    reply = answer(claims=[VerifiedClaim(
        statement=STATEMENT, ref_numbers=[1], citation_ids=[11], gene_ids=[tag], document_ids=[5],
    )])
    assert findings_from_answer(reply, provenance=PROVENANCE) == []


def test_an_untagged_claim_yields_no_finding() -> None:
    reply = answer(claims=[VerifiedClaim(
        statement=STATEMENT, ref_numbers=[1], citation_ids=[11], gene_ids=[], document_ids=[5],
    )])
    assert findings_from_answer(reply, provenance=PROVENANCE) == []


@pytest.mark.parametrize(
    ("statement", "disease"),
    [
        ("APOE4 raises the risk of Alzheimer's disease.", "alzheimers_disease"),
        ("APOE is studied in Alzheimer disease cohorts.", "alzheimers_disease"),
        ("The variant is common in Parkinson's disease.", "parkinsons_disease"),
        ("Huntington disease brains show the same pattern.", "huntingtons_disease"),
        ("Carriers are over-represented in ALS.", "amyotrophic_lateral_sclerosis"),
        ("Carriers are over-represented in amyotrophic lateral sclerosis.", "amyotrophic_lateral_sclerosis"),
    ],
)
def test_a_scope_disease_named_in_the_statement_adds_an_edge(statement: str, disease: str) -> None:
    reply = answer(claims=[VerifiedClaim(
        statement=statement, ref_numbers=[1], citation_ids=[11], gene_ids=[APOE], document_ids=[5],
    )])
    (finding,) = findings_from_answer(reply, provenance=PROVENANCE)
    disease_edges = [e for e in finding.edges if e.object.type == "disease"]
    assert [(e.predicate, e.object.id) for e in disease_edges] == [("mentioned_with", disease)]


def test_the_disease_edge_is_mentioned_with_not_associated_with() -> None:
    """A statement can name a disease to say there is *no* link, so the predicate must stay neutral."""
    reply = answer(claims=[VerifiedClaim(
        statement="APOE4 is not associated with Parkinson's disease in this cohort.",
        ref_numbers=[1], citation_ids=[11], gene_ids=[APOE], document_ids=[5],
    )])
    (finding,) = findings_from_answer(reply, provenance=PROVENANCE)
    assert [e.predicate for e in finding.edges if e.object.type == "disease"] == ["mentioned_with"]


@pytest.mark.parametrize(
    "statement",
    [
        "APOE is expressed in astrocytes.",                     # no disease named
        "The cohort excluded non-Alzheimer dementias.",         # "non-Alzheimer" must not count
        "Die Probanden waren als Kontrollen eingestuft.",       # lower-case "als" is not ALS
        "Balsamic signals were removed.",                       # "als" inside a word
    ],
)
def test_no_disease_edge_when_no_scope_disease_is_named(statement: str) -> None:
    reply = answer(claims=[VerifiedClaim(
        statement=statement, ref_numbers=[1], citation_ids=[11], gene_ids=[APOE], document_ids=[5],
    )])
    (finding,) = findings_from_answer(reply, provenance=PROVENANCE)
    assert [e for e in finding.edges if e.object.type == "disease"] == []


def test_two_diseases_in_one_statement_give_two_edges() -> None:
    reply = answer(claims=[VerifiedClaim(
        statement="Risk differs between Alzheimer's disease and Parkinson's disease.",
        ref_numbers=[1], citation_ids=[11], gene_ids=[APOE], document_ids=[5],
    )])
    (finding,) = findings_from_answer(reply, provenance=PROVENANCE)
    assert sorted(e.object.id for e in finding.edges if e.object.type == "disease") == [
        "alzheimers_disease", "parkinsons_disease",
    ]


def test_a_ref_number_with_no_matching_reference_is_skipped() -> None:
    reply = answer(claims=[VerifiedClaim(
        statement=STATEMENT, ref_numbers=[1, 99], citation_ids=[11], gene_ids=[APOE], document_ids=[],
    )])
    (finding,) = findings_from_answer(reply, provenance=PROVENANCE)
    assert [e.object.id for e in finding.edges] == ["31234567"]


def test_findings_from_answer_can_be_curated(env: Env) -> None:
    """The two halves of the contract fit together: what agent 3 returns is what agent 4 accepts."""
    reply = answer(
        run_id=env.run_id,
        claims=[VerifiedClaim(
            statement=STATEMENT, ref_numbers=[1], citation_ids=[env.citation_id], gene_ids=[APOE],
            document_ids=[env.document_id],
        )],
        references=[Reference(number=1, document_id=env.document_id, text="t", url=None)],
    )
    findings = findings_from_answer(reply, provenance=PROVENANCE)
    result = curate(env.conn, FakeEmbedder(), findings)
    assert result.rejected == []
    assert len(result.accepted) == 1


# =============================================================== the same write path, in Postgres

needs_postgres = pytest.mark.skipif(
    os.environ.get("RUN_DB_TESTS") != "1", reason="set RUN_DB_TESTS=1 to run Postgres tests"
)


@pytest.fixture
def real(migrated_conn: psycopg.Connection[Any]) -> dict[str, Any]:
    from tests.dossier.helpers import new_chunk, new_citation, new_document, new_run

    conn = migrated_conn
    run_id = new_run(conn)
    document_id = new_document(conn)
    chunk_id = new_chunk(conn, document_id, gene_ids=(APOE,))
    citation_id = new_citation(conn, run_id, document_id, chunk_id=chunk_id, claim=STATEMENT)
    conn.commit()
    return {
        "conn": conn, "run_id": run_id, "document_id": document_id,
        "chunk_id": chunk_id, "citation_id": citation_id,
    }


def real_finding(real: dict[str, Any], **overrides: Any) -> Finding:
    args: dict[str, Any] = {
        "hgnc_id": APOE, "kind": "other", "evidence_tier": "literature", "statement": STATEMENT,
        "payload": {}, "source_agent": "agent-2", "run_id": real["run_id"], "provenance": PROVENANCE,
        "citation_ids": [real["citation_id"]], "edges": [],
    }
    args.update(overrides)
    return Finding(**args)


@pytest.mark.db
@needs_postgres
def test_curate_appends_a_literature_finding_in_postgres(real: dict[str, Any], fake_embedder: Any) -> None:
    conn = real["conn"]
    finding = real_finding(real, edges=[gene_edge()])
    result = curate(conn, fake_embedder, [finding])
    assert result.rejected == []
    assert result.edges == 1
    assert result.chunks == 0

    row = conn.execute(
        "SELECT hgnc_id, statement, chunk_id, citation_ids, run_id::text AS run_id, source_agent "
        "FROM dossier_findings WHERE id = %s", (result.accepted[0],)
    ).fetchone()
    assert row == {
        "hgnc_id": APOE, "statement": STATEMENT, "chunk_id": None,
        "citation_ids": [real["citation_id"]], "run_id": real["run_id"], "source_agent": "agent-2",
    }
    edge = conn.execute("SELECT * FROM graph_edges WHERE finding_id = %s", (result.accepted[0],)).fetchone()
    assert (edge["subject_type"], edge["subject_id"], edge["predicate"]) == ("gene", APOE, "mentioned_in")


@pytest.mark.db
@needs_postgres
def test_curate_writes_a_real_write_back_chunk_with_its_own_tier(real: dict[str, Any], fake_embedder: Any) -> None:
    conn = real["conn"]
    finding = real_finding(real, evidence_tier="database", statement=PREDICTION, citation_ids=[])
    result = curate(conn, fake_embedder, [finding], now=lambda: datetime(2031, 5, 1, tzinfo=UTC))
    assert result.rejected == []
    assert result.chunks == 1

    row = conn.execute(
        "SELECT c.evidence_tier, c.gene_ids, c.section, c.text, c.chunk_index, c.token_count, "
        "       d.source, d.title, d.pub_year, (c.embedding IS NOT NULL) AS has_embedding "
        "FROM dossier_findings f JOIN chunks c ON c.id = f.chunk_id "
        "JOIN documents d ON d.id = c.document_id WHERE f.id = %s", (result.accepted[0],)
    ).fetchone()
    assert row["evidence_tier"] == "database"
    assert row["gene_ids"] == [APOE]
    assert row["section"] == "other"
    assert row["text"] == PREDICTION
    assert row["chunk_index"] == 0
    assert row["has_embedding"] is True
    assert row["source"] == "agent"
    assert row["title"] == f"Gene dossier: APOE ({APOE})"
    assert row["pub_year"] == 2031


@pytest.mark.db
@needs_postgres
def test_a_database_rejection_does_not_abort_the_batch_in_postgres(
    real: dict[str, Any], fake_embedder: Any
) -> None:
    """The citation belongs to another run, which only migration 0003's trigger can catch. 12.7 says
    such an insert error becomes a rejection and the rest of the batch still commits."""
    from tests.dossier.helpers import new_run

    conn = real["conn"]
    other_run = new_run(conn)
    conn.commit()
    doomed = real_finding(real, run_id=other_run)
    good = real_finding(real)

    result = curate(conn, fake_embedder, [doomed, good])

    assert len(result.accepted) == 1
    assert len(result.rejected) == 1
    # Only the exception type: a driver message can repeat the data or name the DSN.
    assert result.rejected[0][1] == "write failed: RaiseException"
    assert "citation_ids must exist" not in result.rejected[0][1]
    rows = conn.execute("SELECT run_id::text AS run_id FROM dossier_findings").fetchall()
    assert [row["run_id"] for row in rows] == [real["run_id"]]


@pytest.mark.db
@needs_postgres
def test_curate_rejects_a_duplicate_in_postgres(real: dict[str, Any], fake_embedder: Any) -> None:
    conn = real["conn"]
    assert len(curate(conn, fake_embedder, [real_finding(real)]).accepted) == 1
    again = curate(conn, fake_embedder, [real_finding(real)])
    assert [r[1] for r in again.rejected] == ["duplicate"]
    assert conn.execute("SELECT count(*) AS n FROM dossier_findings").fetchone()["n"] == 1


@pytest.mark.db
@needs_postgres
def test_rejected_findings_leave_nothing_behind_in_postgres(real: dict[str, Any], fake_embedder: Any) -> None:
    conn = real["conn"]
    findings = [
        real_finding(real, hgnc_id="HGNC:999999"),
        real_finding(real, citation_ids=[999_999]),
        real_finding(real, run_id="not-a-uuid"),
        real_finding(real, evidence_tier="computational_prediction", kind="structure",
                     statement="A predicted distance.", citation_ids=[], payload={}),
    ]
    result = curate(conn, fake_embedder, findings)
    assert result.accepted == []
    assert len(result.rejected) == 4
    for table in ("dossier_findings", "graph_edges"):
        assert conn.execute(f"SELECT count(*) AS n FROM {table}").fetchone()["n"] == 0  # noqa: S608
    assert conn.execute("SELECT count(*) AS n FROM documents WHERE source = 'agent'").fetchone()["n"] == 0
