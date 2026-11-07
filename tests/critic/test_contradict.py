"""Adversarial tests for `bioagents.critic.contradict` (contract 19.2). `hybrid_search` is replaced by a
stub; the document count comes from a fake connection. No database, no embedder call."""
from __future__ import annotations

from typing import Any

import pytest

from bioagents.critic import contradict as cd
from bioagents.critic.contradict import (
    NOTHING_FOUND,
    build_contradiction_queries,
    find_contradicting_evidence,
    flip_direction,
)
from bioagents.retrieval.embedder import FakeEmbedder
from tests.critic.helpers import FakeConn, chunk

ALL_TIERS = ["computational_prediction", "database", "literature"]


class SearchStub:
    """Stands in for hybrid_search: returns a scripted list per call and records every call."""

    def __init__(self, per_query: list[list[Any]] | None = None) -> None:
        self.per_query = per_query or []
        self.calls: list[dict[str, Any]] = []

    def __call__(self, conn, embedder, query, *, k, evidence_tiers, gene_id=None, min_score=None):
        self.calls.append({"query": query, "k": k, "tiers": list(evidence_tiers), "gene_id": gene_id,
                           "min_score": min_score})
        index = len(self.calls) - 1
        return list(self.per_query[index]) if index < len(self.per_query) else []


@pytest.fixture
def stub(monkeypatch):
    search = SearchStub()
    monkeypatch.setattr(cd, "hybrid_search", search)
    return search


# ------------------------------------------------------------------------- flip_direction


@pytest.mark.parametrize("text, expected", [
    ("APOE4 increases amyloid", "APOE4 decreases amyloid"),
    ("TREM2 is upregulated in AD microglia", "TREM2 is downregulated in AD microglia"),
    ("GBA1 lowers GCase", None),  # 'lowers' is not in the table
    ("GBA1 loss lowers GCase", "GBA1 gain lowers GCase"),  # 'loss' is, so it is the word flipped
    ("Higher tau in AD", "lower tau in AD"),
    ("LRRK2 kinase activity promotes neurodegeneration", "LRRK2 kinase activity inhibits neurodegeneration"),
])
def test_flip_direction_cases(text, expected):
    assert flip_direction(text) == expected


def test_flip_direction_flips_only_the_first_direction_word():
    """Flipping both words in 'increases ... risk' would restore the original meaning."""
    assert flip_direction("APOE4 increases Alzheimer's disease risk") == "APOE4 decreases Alzheimer's disease risk"
    assert flip_direction("higher expression and more plaques") == "lower expression and more plaques"
    assert flip_direction("decreased, increased") == "increased, increased"


def test_flip_direction_matches_whole_words_only():
    assert flip_direction("Furthermore the gainsay was noted") is None  # 'more' and 'gain' inside words
    assert flip_direction("The riskiest moreover") is None


def test_flip_direction_none_without_a_direction_word():
    assert flip_direction("APOE4 is associated with Alzheimer's disease") is None


# ------------------------------------------------------------------------- queries


def test_at_most_four_queries_with_a_direction_word():
    queries = build_contradiction_queries("APOE4 increases amyloid deposition.")
    assert len(queries) == 4
    assert [q.kind for q in queries] == ["opposing", "opposing", "null_result", "null_result"]
    assert queries[0].query == "APOE4 decreases amyloid deposition"  # trailing punctuation removed


def test_three_queries_without_a_direction_word():
    queries = build_contradiction_queries("APOE4 is associated with Alzheimer's disease")
    assert len(queries) == 3
    assert all("APOE4 is associated with Alzheimer's disease" in q.query for q in queries)


@pytest.mark.parametrize("claim", ["", "   ", ".;!?", "x" * 501, None, 5])
def test_bad_claims_are_rejected(claim):
    with pytest.raises(ValueError):
        build_contradiction_queries(claim)  # type: ignore[arg-type]


def test_long_whitespace_collapses_before_the_length_check():
    claim = "APOE4   " + "word " * 99  # 500 chars of words after collapsing
    assert len(" ".join(claim.split())) <= 500
    assert build_contradiction_queries(claim)


# ------------------------------------------------------------------------- the search


def test_nothing_found_wording_uses_n_from_the_index(stub):
    result = find_contradicting_evidence("APOE4 increases amyloid", conn=FakeConn(137), embedder=FakeEmbedder())
    assert result.status == "nothing_found"
    assert result.message == "no contradicting evidence found in the indexed corpus of 137 documents."
    assert result.message.rstrip(".") == NOTHING_FOUND.format(n=137)
    assert result.n_documents_indexed == 137
    assert "none exists" not in result.message.lower()
    assert result.candidates == [] and result.retrieved == []


def test_nothing_found_with_an_empty_index_says_zero(stub):
    result = find_contradicting_evidence("APOE4 increases amyloid", conn=FakeConn(0), embedder=FakeEmbedder())
    assert result.message == "no contradicting evidence found in the indexed corpus of 0 documents."


def test_every_query_searches_all_three_tiers_and_tier_is_shown(stub):
    stub.per_query = [[chunk(1, tier="computational_prediction")], [chunk(2, tier="database")],
                      [chunk(3, tier="literature")], []]
    result = find_contradicting_evidence("APOE4 increases amyloid", conn=FakeConn(50), embedder=FakeEmbedder(),
                                         min_score=0.68)
    assert len(stub.calls) == 4
    assert all(call["tiers"] == ALL_TIERS for call in stub.calls)
    assert all(call["min_score"] == 0.68 for call in stub.calls)
    assert result.tiers_searched == ALL_TIERS
    assert {c.chunk_id: c.evidence_tier for c in result.candidates} == {
        1: "computational_prediction", 2: "database", 3: "literature"}
    assert result.status == "candidates"
    assert "50 documents" in result.message


def test_the_four_queries_sent_are_the_built_ones(stub):
    find_contradicting_evidence("APOE4 increases amyloid", conn=FakeConn(1), embedder=FakeEmbedder(), k=3)
    assert [c["query"] for c in stub.calls] == [q.query for q in build_contradiction_queries("APOE4 increases amyloid")]
    assert all(c["k"] == 3 for c in stub.calls)


def test_candidates_are_deduplicated_and_ranked_by_how_many_queries_found_them(stub):
    stub.per_query = [[chunk(1, score=0.9), chunk(2, score=0.1)], [chunk(2, score=0.3)], [chunk(2, score=0.2)], []]
    result = find_contradicting_evidence("APOE4 increases amyloid", conn=FakeConn(9), embedder=FakeEmbedder())
    assert [c.chunk_id for c in result.candidates] == [2, 1]
    assert result.candidates[0].found_by == ["opposing#0", "opposing#1", "null_result#2"]
    assert result.candidates[0].score == pytest.approx(0.3)  # best score kept
    assert [c.chunk_id for c in result.retrieved] == [2, 1]  # same order as candidates


def test_candidates_are_capped_at_thirty(stub):
    stub.per_query = [[chunk(q * 10 + i) for i in range(10)] for q in range(4)]
    result = find_contradicting_evidence("APOE4 increases amyloid", conn=FakeConn(9), embedder=FakeEmbedder(), k=10)
    assert len(result.candidates) == 30
    assert len(result.retrieved) == 30


def test_retrieved_is_not_serialised(stub):
    stub.per_query = [[chunk(1)]]
    result = find_contradicting_evidence("APOE4 increases amyloid", conn=FakeConn(9), embedder=FakeEmbedder())
    assert "retrieved" not in result.model_dump()


def test_null_result_cues_are_hints(stub):
    stub.per_query = [[chunk(1, text="APOE4 did not alter amyloid; no significant association was found.")]]
    result = find_contradicting_evidence("APOE4 increases amyloid", conn=FakeConn(9), embedder=FakeEmbedder())
    assert result.candidates[0].null_result_cues == ["did not", "no significant"]


@pytest.mark.parametrize("k", [0, 21, True, 2.5])
def test_bad_k_is_rejected_before_searching(stub, k):
    with pytest.raises(ValueError):
        find_contradicting_evidence("APOE4 increases amyloid", conn=FakeConn(1), embedder=FakeEmbedder(), k=k)
    assert stub.calls == []
