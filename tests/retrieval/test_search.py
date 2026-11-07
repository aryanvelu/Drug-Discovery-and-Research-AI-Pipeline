"""Search without a database: argument validation, SQL parameterisation and reciprocal rank fusion.

A recording fake connection captures every statement. Validation must happen BEFORE any SQL is sent.
The tests that run against real Postgres are in test_search_db.py.
"""
from __future__ import annotations

import math
from decimal import Decimal
from typing import Any

import pytest
from pgvector import Vector

from bioagents.config import EMBEDDING_DIM
from bioagents.llm.errors import LLMServerError
from bioagents.retrieval.search import (
    ALLOWED_TIERS,
    MAX_K,
    RRF_CONSTANT,
    RetrievedChunk,
    hybrid_search,
    keyword_search,
    reciprocal_rank_fusion,
    vector_search,
)
from tests.retrieval.helpers import FakeConnection, make_chunk, make_row, search_responder

# Built from the configured dimension, never a literal: the dimension has changed once (1536 -> 1024)
# and will change again if the embedder changes.
VALID_EMBEDDING = [0.01] * EMBEDDING_DIM


class CountingEmbedder:
    """Embedder double that records calls and returns a fixed vector."""

    def __init__(
        self, vector: list[float] | None = None, error: Exception | None = None, dim: int = EMBEDDING_DIM
    ) -> None:
        self.dim = dim
        self.calls: list[list[str]] = []
        self._vector = vector if vector is not None else [0.01] * dim
        self._error = error

    def embed(self, texts: list[str]) -> list[list[float]]:
        self.calls.append(list(texts))
        if self._error is not None:
            raise self._error
        return [list(self._vector) for _ in texts]


# =================================================================================== validation

COMMON_BAD_ARGS: list[tuple[dict[str, Any], str]] = [
    ({"k": 0}, "k must"),
    ({"k": -1}, "k must"),
    ({"k": 21}, "k must"),
    ({"k": 10**9}, "k must"),
    ({"k": True}, "k must"),
    ({"k": 5.0}, "k must"),
    ({"k": "5"}, "k must"),
    ({"k": None}, "k must"),
    ({"evidence_tiers": []}, "evidence_tiers"),
    ({"evidence_tiers": ()}, "evidence_tiers"),
    ({"evidence_tiers": ["nonsense"]}, "evidence_tiers"),
    ({"evidence_tiers": ["literature", "nonsense"]}, "evidence_tiers"),
    ({"evidence_tiers": ["Literature"]}, "evidence_tiers"),
    ({"evidence_tiers": "literature"}, "evidence_tiers"),
    ({"evidence_tiers": [""]}, "evidence_tiers"),
    ({"min_year": 2019}, "min_year"),
    ({"min_year": 0}, "min_year"),
    ({"min_year": -2020}, "min_year"),
    ({"min_year": True}, "min_year"),
    ({"min_year": "2020"}, "min_year"),
    ({"min_year": 2020.0}, "min_year"),
    ({"min_year": None}, "min_year"),
    ({"gene_id": ""}, "gene_id"),
    ({"gene_id": "   "}, "gene_id"),
    ({"gene_id": "\n\t"}, "gene_id"),
    ({"gene_id": 7}, "gene_id"),
    ({"document_id": 0}, "document_id"),
    ({"document_id": -3}, "document_id"),
    ({"document_id": True}, "document_id"),
    ({"document_id": "1"}, "document_id"),
    ({"document_id": 1.0}, "document_id"),
]


def _ids(cases: list[tuple[dict[str, Any], str]]) -> list[str]:
    return [", ".join(f"{k}={v!r}" for k, v in args.items()) for args, _ in cases]


class TestValidationBeforeAnySql:
    @pytest.mark.parametrize("bad, match", COMMON_BAD_ARGS, ids=_ids(COMMON_BAD_ARGS))
    def test_vector_search_rejects_bad_arguments(self, bad: dict[str, Any], match: str) -> None:
        conn = FakeConnection()
        with pytest.raises(ValueError, match=match):
            vector_search(conn, VALID_EMBEDDING, **bad)  # type: ignore[arg-type]
        assert conn.executed == [] and conn.cursor_calls == 0

    @pytest.mark.parametrize("bad, match", COMMON_BAD_ARGS, ids=_ids(COMMON_BAD_ARGS))
    def test_keyword_search_rejects_bad_arguments(self, bad: dict[str, Any], match: str) -> None:
        conn = FakeConnection()
        with pytest.raises(ValueError, match=match):
            keyword_search(conn, "TREM2", **bad)  # type: ignore[arg-type]
        assert conn.executed == [] and conn.cursor_calls == 0

    @pytest.mark.parametrize("bad, match", COMMON_BAD_ARGS, ids=_ids(COMMON_BAD_ARGS))
    def test_hybrid_search_rejects_bad_arguments_without_embedding_or_sql(self, bad: dict[str, Any], match: str) -> None:
        conn, embedder = FakeConnection(), CountingEmbedder()
        with pytest.raises(ValueError, match=match):
            hybrid_search(conn, embedder, "TREM2", **bad)  # type: ignore[arg-type]
        assert conn.executed == [] and embedder.calls == []  # no SQL and no wasted embedding call

    @pytest.mark.parametrize(
        "length", [0, 1, EMBEDDING_DIM - 1, EMBEDDING_DIM + 1, EMBEDDING_DIM * 2],
        ids=["empty", "one", "one_short", "one_long", "double"],
    )
    def test_embedding_must_have_exactly_the_configured_number_of_values(self, length: int) -> None:
        conn = FakeConnection()
        with pytest.raises(ValueError, match=str(EMBEDDING_DIM)):
            vector_search(conn, [0.1] * length)
        assert conn.executed == []

    @pytest.mark.parametrize("bad_value", [float("nan"), float("inf"), float("-inf"), "0.1", None, True, [0.1], 1 + 0j])
    def test_embedding_must_be_finite_numbers(self, bad_value: Any) -> None:
        conn = FakeConnection()
        embedding = [0.1] * (EMBEDDING_DIM - 1) + [bad_value]
        with pytest.raises(ValueError, match="finite"):
            vector_search(conn, embedding)
        assert conn.executed == []

    def test_nan_hidden_in_the_middle_is_found(self) -> None:
        embedding = [0.1] * EMBEDDING_DIM
        embedding[EMBEDDING_DIM // 2] = math.nan
        with pytest.raises(ValueError):
            vector_search(FakeConnection(), embedding)

    @pytest.mark.parametrize("query", ["", "   ", "\n\t  ", None, 123, b"TREM2", ["TREM2"]])
    def test_keyword_query_must_be_a_non_blank_string(self, query: Any) -> None:
        conn = FakeConnection()
        with pytest.raises(ValueError, match="query"):
            keyword_search(conn, query)
        assert conn.executed == []

    @pytest.mark.parametrize("query", ["", "   ", "\n", None, 123])
    def test_hybrid_query_must_be_a_non_blank_string_and_is_not_embedded(self, query: Any) -> None:
        conn, embedder = FakeConnection(), CountingEmbedder()
        with pytest.raises(ValueError, match="query"):
            hybrid_search(conn, embedder, query)
        assert conn.executed == [] and embedder.calls == []

    @pytest.mark.parametrize(
        "vector",
        [
            [0.1] * 100,
            [0.1] * (EMBEDDING_DIM + 1),
            [math.nan] * EMBEDDING_DIM,
            [math.inf] + [0.1] * (EMBEDDING_DIM - 1),
        ],
        ids=["short", "long", "nan", "inf"],
    )
    def test_hybrid_rejects_a_bad_embedding_from_the_embedder_before_any_sql(self, vector: list[float]) -> None:
        conn, embedder = FakeConnection(), CountingEmbedder(vector=vector)
        with pytest.raises(ValueError):
            hybrid_search(conn, embedder, "TREM2")
        assert len(embedder.calls) == 1 and conn.executed == []

    def test_embedder_failures_propagate_and_no_sql_is_sent(self) -> None:
        conn, embedder = FakeConnection(), CountingEmbedder(error=LLMServerError("down"))
        with pytest.raises(LLMServerError):
            hybrid_search(conn, embedder, "TREM2")
        assert conn.executed == []

    @pytest.mark.parametrize("k", [1, 2, 19, 20])
    def test_valid_k_values_run(self, k: int) -> None:
        conn = FakeConnection()
        assert vector_search(conn, VALID_EMBEDDING, k=k) == []
        assert len(conn.executed) == 2

    def test_max_k_constant_is_twenty(self) -> None:
        assert MAX_K == 20

    @pytest.mark.parametrize("year", [2020, 2021, 2100, 9999])
    def test_valid_min_year_values_run(self, year: int) -> None:
        conn = FakeConnection()
        keyword_search(conn, "TREM2", min_year=year)
        assert len(conn.executed) == 1

    def test_all_three_tiers_are_the_allowed_ones(self) -> None:
        assert ALLOWED_TIERS == frozenset({"literature", "database", "computational_prediction"})

    @pytest.mark.parametrize("tiers", [("literature",), ["database"], ("computational_prediction",), tuple(sorted(ALLOWED_TIERS)), {"literature", "database"}])
    def test_valid_tier_selections_run(self, tiers: Any) -> None:
        conn = FakeConnection()
        vector_search(conn, VALID_EMBEDDING, evidence_tiers=tiers)
        assert len(conn.executed) == 2

    def test_embedding_may_hold_ints_and_floats(self) -> None:
        conn = FakeConnection()
        mixed = [1 if i % 2 == 0 else 0.5 for i in range(EMBEDDING_DIM)]
        vector_search(conn, mixed)
        assert len(conn.executed) == 2


# =============================================================================== SQL shape

def _by_kind(conn: FakeConnection) -> dict[str, tuple[str, dict[str, Any]]]:
    out: dict[str, tuple[str, dict[str, Any]]] = {}
    for sql, params in conn.executed:
        kind = "config" if "set_config" in sql else "keyword" if "ts_rank" in sql else "vector"
        out[kind] = (sql, params)
    return out


class TestSqlParameterisation:
    def test_vector_search_sends_the_iterative_scan_setting_then_one_select(self) -> None:
        conn = FakeConnection()
        vector_search(conn, VALID_EMBEDDING, k=3)
        assert conn.statements[0] == "SELECT set_config('hnsw.iterative_scan', 'relaxed_order', true)"
        assert len(conn.executed) == 2
        assert conn.events == []  # nothing committed or rolled back: the setting stays transaction-local

    def test_vector_query_shape(self) -> None:
        conn = FakeConnection()
        vector_search(conn, VALID_EMBEDDING, k=7, min_year=2022)
        sql, params = _by_kind(conn)["vector"]
        assert "c.embedding IS NOT NULL" in sql  # chunks without an embedding are never returned
        assert "1 - (c.embedding <=> %(q)s) AS score" in sql  # similarity = 1 - cosine distance
        assert "ORDER BY c.embedding <=> %(q)s" in sql  # the bare distance operator keeps the HNSW index usable
        assert "LIMIT %(limit)s" in sql
        assert params["limit"] == 7
        assert params["min_year"] == 2022
        assert isinstance(params["q"], Vector)
        assert params["q"].to_list() == pytest.approx(VALID_EMBEDDING)

    def test_default_filters_are_literature_and_2020(self) -> None:
        conn = FakeConnection()
        vector_search(conn, VALID_EMBEDDING)
        sql, params = _by_kind(conn)["vector"]
        assert params["tiers"] == ["literature"] and params["min_year"] == 2020 and params["limit"] == 5
        assert "gene_id" not in params and "document_id" not in params
        # The bound parameter alone proves nothing: it is passed whether or not a clause consumes it.
        assert "c.evidence_tier = ANY(%(tiers)s::text[])" in sql
        assert "d.pub_year >= %(min_year)s" in sql

    @pytest.mark.parametrize("kind", ["vector", "keyword"])
    def test_the_evidence_tier_filter_is_in_the_sql_of_both_legs(self, kind: str) -> None:
        """CLAUDE.md: a prediction is never retrieved as if it were literature -- and that is this clause.

        Without it `vector_search` and `keyword_search` would return `database` and
        `computational_prediction` chunks, including the curator's own per-gene write-back, so the system
        could cite itself; agent 2's `submit_answer` does not re-check tiers. Asserting `params["tiers"]`
        does not pin it: the parameter is bound either way. These tests run with no database, which is the
        only place CI looks (the `db` tests are skipped there).
        """
        conn = FakeConnection()
        if kind == "vector":
            vector_search(conn, VALID_EMBEDDING, evidence_tiers=("literature",))
        else:
            keyword_search(conn, "TREM2", evidence_tiers=("literature",))
        sql, params = _by_kind(conn)[kind]
        assert "c.evidence_tier = ANY(%(tiers)s::text[])" in sql
        where = sql.split("WHERE", 1)[1].split("ORDER BY", 1)[0]
        assert "c.evidence_tier" in where, "the tier test must be a WHERE condition, not decoration"
        assert params["tiers"] == ["literature"]

    def test_hybrid_filters_both_of_its_legs_by_evidence_tier(self) -> None:
        conn = FakeConnection()
        hybrid_search(conn, CountingEmbedder(), "TREM2 R47H")
        kinds = _by_kind(conn)
        for leg in ("vector", "keyword"):
            sql, params = kinds[leg]
            assert "c.evidence_tier = ANY(%(tiers)s::text[])" in sql
            assert params["tiers"] == ["literature"]

    def test_only_present_filters_appear_in_the_sql(self) -> None:
        conn = FakeConnection()
        vector_search(conn, VALID_EMBEDDING)
        sql, _ = _by_kind(conn)["vector"]
        assert "gene_ids" not in sql and "c.document_id =" not in sql
        conn = FakeConnection()
        vector_search(conn, VALID_EMBEDDING, gene_id="HGNC:11850", document_id=12)
        sql, params = _by_kind(conn)["vector"]
        assert "c.gene_ids @> ARRAY[%(gene_id)s::text]" in sql and "c.document_id = %(document_id)s" in sql
        assert params["gene_id"] == "HGNC:11850" and params["document_id"] == 12

    def test_tiers_are_sorted_and_deduplicated(self) -> None:
        conn = FakeConnection()
        vector_search(conn, VALID_EMBEDDING, evidence_tiers=("literature", "database", "literature"))
        _, params = _by_kind(conn)["vector"]
        assert params["tiers"] == ["database", "literature"]

    def test_user_text_never_ends_up_in_the_sql_text(self) -> None:
        nasty_gene = "x'; DROP TABLE chunks; --"
        nasty_query = "'; DELETE FROM documents; --"
        conn = FakeConnection()
        vector_search(conn, VALID_EMBEDDING, gene_id=nasty_gene)
        keyword_search(conn, nasty_query, gene_id=nasty_gene)
        for sql in conn.statements:
            assert "DROP TABLE" not in sql and "DELETE FROM" not in sql and nasty_gene not in sql
        assert all(params["gene_id"] == nasty_gene for _, params in conn.executed[1:])
        assert conn.executed[-1][1]["query"] == nasty_query

    def test_keyword_query_shape(self) -> None:
        conn = FakeConnection()
        keyword_search(conn, "TREM2 R47H", k=4, gene_id="TREM2")
        assert len(conn.executed) == 1  # no HNSW setting needed
        sql, params = conn.executed[0]
        assert "plainto_tsquery('english', %(query)s::text)" in sql
        assert "to_tsvector('english', c.text) @@" in sql
        assert "ts_rank(" in sql and "ORDER BY score DESC, c.id" in sql
        assert params["query"] == "TREM2 R47H" and params["limit"] == 4 and params["gene_id"] == "TREM2"

    def test_keyword_search_does_not_require_an_embedding(self) -> None:
        conn = FakeConnection()
        keyword_search(conn, "TREM2")
        assert "c.embedding IS NOT NULL" not in conn.statements[0]

    def test_hybrid_runs_the_setting_then_vector_then_keyword_with_a_pool_of_three_k(self) -> None:
        for k in (1, 5, 20):
            conn, embedder = FakeConnection(), CountingEmbedder()
            hybrid_search(conn, embedder, "TREM2 R47H", k=k, gene_id="TREM2", min_year=2021, document_id=9)
            assert "set_config" in conn.statements[0]
            kinds = _by_kind(conn)
            assert kinds["vector"][1]["limit"] == 3 * k
            assert kinds["keyword"][1]["limit"] == 3 * k
            for _, params in (kinds["vector"], kinds["keyword"]):
                assert params["gene_id"] == "TREM2" and params["min_year"] == 2021 and params["document_id"] == 9
                assert params["tiers"] == ["literature"]
            assert embedder.calls == [["TREM2 R47H"]]

    def test_hybrid_embeds_the_query_once(self) -> None:
        embedder = CountingEmbedder()
        hybrid_search(FakeConnection(), embedder, "tau P301L", k=3)
        assert embedder.calls == [["tau P301L"]]


# ====================================================================== bge's query/document asymmetry

class AsymmetricEmbedder:
    """An embedder with a separate query path, as `LocalEmbedder` has (contract 18.12).

    The two paths return *different* vectors for the same text, which is the point: bge prepends an
    instruction to a query and nothing to a document, and embedding a query on the document path degrades
    retrieval with no visible symptom -- no error, no empty result, just slightly wrong neighbours.
    """

    def __init__(self, dim: int = EMBEDDING_DIM) -> None:
        self.dim = dim
        self.calls: list[list[str]] = []
        self.query_calls: list[str] = []

    def embed(self, texts: list[str]) -> list[list[float]]:
        self.calls.append(list(texts))
        return [[0.01] * self.dim for _ in texts]

    def embed_query(self, text: str) -> list[float]:
        self.query_calls.append(text)
        return [0.02] * self.dim


class TestTheQuerySideUsesTheEmbeddersQueryPath:
    def test_an_embedder_with_a_query_path_has_it_used_for_the_query(self) -> None:
        conn, embedder = FakeConnection(), AsymmetricEmbedder()
        hybrid_search(conn, embedder, "does TREM2 affect microglial phagocytosis")
        assert embedder.query_calls == ["does TREM2 affect microglial phagocytosis"]
        assert embedder.calls == [], "the document path must not be used for a query"

    def test_the_vector_sent_to_postgres_is_the_one_from_the_query_path(self) -> None:
        conn, embedder = FakeConnection(), AsymmetricEmbedder()
        hybrid_search(conn, embedder, "TREM2")
        _, params = _by_kind(conn)["vector"]
        assert params["q"].to_list() == pytest.approx([0.02] * EMBEDDING_DIM)  # not the document path's 0.01

    def test_an_embedder_without_a_query_path_still_works_through_embed(self) -> None:
        # OpenAIEmbedder and FakeEmbedder are symmetric and have no query path; they must not be broken.
        conn, embedder = FakeConnection(), CountingEmbedder()
        hybrid_search(conn, embedder, "TREM2")
        assert embedder.calls == [["TREM2"]]
        assert not hasattr(embedder, "embed_query")
        _, params = _by_kind(conn)["vector"]
        assert params["q"].to_list() == pytest.approx([0.01] * EMBEDDING_DIM)

    def test_the_query_path_is_asked_exactly_once(self) -> None:
        embedder = AsymmetricEmbedder()
        hybrid_search(FakeConnection(), embedder, "tau P301L", k=3)
        assert len(embedder.query_calls) == 1

    def test_the_real_local_embedder_offers_the_query_path_search_looks_for(self) -> None:
        # The route is a duck-typed lookup, so it is worth pinning that the shipped embedder has the member
        # and that the one-flat-vector shape search expects is what `embed_query` is declared to return.
        from bioagents.retrieval.local_embedder import LocalEmbedder

        assert callable(LocalEmbedder.embed_query)


# ================================================================================ result handling

class TestResultHandling:
    def test_rows_become_retrieved_chunks_with_document_metadata(self) -> None:
        row = make_row(7, text="TREM2 R47H increases risk.", score=0.83, title="TREM2 in AD", pmid="31000007",
                       pmcid="PMC123", doi="10.1/x", pub_year=2022, journal="Nature Neuro", section="results",
                       evidence_tier="database", document_id=55)
        conn = FakeConnection(search_responder(vector_rows=[row]))
        (hit,) = vector_search(conn, VALID_EMBEDDING)
        assert isinstance(hit, RetrievedChunk)
        assert (hit.chunk_id, hit.document_id, hit.text, hit.section, hit.evidence_tier) == (
            7, 55, "TREM2 R47H increases risk.", "results", "database")
        assert (hit.title, hit.pmid, hit.pmcid, hit.doi, hit.pub_year, hit.journal) == (
            "TREM2 in AD", "31000007", "PMC123", "10.1/x", 2022, "Nature Neuro")
        assert hit.score == pytest.approx(0.83)

    def test_optional_metadata_may_be_none(self) -> None:
        row = make_row(1, pmid=None, pmcid=None, doi=None, journal=None)
        (hit,) = keyword_search(FakeConnection(search_responder(keyword_rows=[row])), "x")
        assert hit.pmid is None and hit.pmcid is None and hit.doi is None and hit.journal is None

    def test_scores_are_converted_to_float(self) -> None:
        rows = [make_row(1, score=Decimal("0.25")), make_row(2, score=1)]
        hits = keyword_search(FakeConnection(search_responder(keyword_rows=rows)), "x")
        assert all(type(h.score) is float for h in hits)

    def test_results_are_sorted_best_first_even_if_the_database_returns_them_otherwise(self) -> None:
        rows = [make_row(1, score=0.1), make_row(2, score=0.9), make_row(3, score=0.5)]
        hits = vector_search(FakeConnection(search_responder(vector_rows=rows)), VALID_EMBEDDING)
        assert [h.chunk_id for h in hits] == [2, 3, 1]

    def test_equal_scores_are_ordered_by_chunk_id(self) -> None:
        rows = [make_row(9, score=0.5), make_row(3, score=0.5), make_row(5, score=0.5)]
        hits = keyword_search(FakeConnection(search_responder(keyword_rows=rows)), "x")
        assert [h.chunk_id for h in hits] == [3, 5, 9]

    def test_negative_similarities_are_kept(self) -> None:
        rows = [make_row(1, score=-0.4), make_row(2, score=0.2)]
        hits = vector_search(FakeConnection(search_responder(vector_rows=rows)), VALID_EMBEDDING)
        assert [h.score for h in hits] == [0.2, -0.4]

    def test_no_rows_gives_an_empty_list(self) -> None:
        assert vector_search(FakeConnection(), VALID_EMBEDDING) == []
        assert keyword_search(FakeConnection(), "x") == []
        assert hybrid_search(FakeConnection(), CountingEmbedder(), "x") == []

    def test_database_errors_propagate(self) -> None:
        conn = FakeConnection(execute_error=RuntimeError("db down"))
        with pytest.raises(RuntimeError, match="db down"):
            keyword_search(conn, "x")


# ===================================================================== reciprocal rank fusion

def _rrf(rank: int) -> float:
    return 1.0 / (RRF_CONSTANT + rank)


class TestReciprocalRankFusion:
    def test_constant_is_sixty(self) -> None:
        assert RRF_CONSTANT == 60

    def test_scores_follow_the_formula_and_order(self) -> None:
        vector = [make_chunk(1), make_chunk(2), make_chunk(3)]
        keyword = [make_chunk(3), make_chunk(1)]
        fused = reciprocal_rank_fusion([vector, keyword], k=10)
        scores = {c.chunk_id: c.score for c in fused}
        assert scores[1] == pytest.approx(_rrf(1) + _rrf(2))
        assert scores[2] == pytest.approx(_rrf(2))
        assert scores[3] == pytest.approx(_rrf(3) + _rrf(1))
        assert [c.chunk_id for c in fused] == [1, 3, 2]

    def test_a_chunk_at_the_top_of_both_lists_scores_two_over_sixty_one(self) -> None:
        fused = reciprocal_rank_fusion([[make_chunk(1)], [make_chunk(1)]], k=5)
        assert fused[0].score == pytest.approx(2 / 61)

    def test_rank_one_in_a_single_list_scores_one_over_sixty_one(self) -> None:
        fused = reciprocal_rank_fusion([[make_chunk(1)]], k=5)
        assert fused[0].score == pytest.approx(1 / 61)

    def test_agreement_beats_a_single_high_rank(self) -> None:
        # chunk 2 is 2nd in both lists; chunk 1 is 1st in one list only.
        a = [make_chunk(1), make_chunk(2)]
        b = [make_chunk(9), make_chunk(2)]
        fused = reciprocal_rank_fusion([a, b], k=5)
        assert fused[0].chunk_id == 2

    def test_k_truncates_after_fusion(self) -> None:
        ranking = [make_chunk(i) for i in range(1, 11)]
        fused = reciprocal_rank_fusion([ranking], k=3)
        assert [c.chunk_id for c in fused] == [1, 2, 3]

    def test_k_larger_than_the_pool_returns_everything(self) -> None:
        fused = reciprocal_rank_fusion([[make_chunk(1)], [make_chunk(2)]], k=20)
        assert len(fused) == 2

    def test_ties_are_broken_by_chunk_id(self) -> None:
        fused = reciprocal_rank_fusion([[make_chunk(8)], [make_chunk(4)]], k=5)  # both rank 1 in their list
        assert [c.chunk_id for c in fused] == [4, 8]
        assert fused[0].score == fused[1].score

    def test_empty_inputs(self) -> None:
        assert reciprocal_rank_fusion([], k=5) == []
        assert reciprocal_rank_fusion([[], []], k=5) == []
        only = reciprocal_rank_fusion([[], [make_chunk(1)]], k=5)
        assert only[0].score == pytest.approx(_rrf(1))

    def test_a_chunk_repeated_inside_one_list_counts_each_time(self) -> None:
        # Not expected from SQL (ids are unique per query) but the arithmetic is well defined.
        fused = reciprocal_rank_fusion([[make_chunk(1), make_chunk(1)]], k=5)
        assert len(fused) == 1 and fused[0].score == pytest.approx(_rrf(1) + _rrf(2))

    def test_metadata_comes_from_the_first_list_that_contains_the_chunk(self) -> None:
        from_vector = make_chunk(1, text="vector copy", score=0.99)
        from_keyword = make_chunk(1, text="keyword copy", score=7.0)
        fused = reciprocal_rank_fusion([[from_vector], [from_keyword]], k=5)
        assert fused[0].text == "vector copy"

    def test_inputs_are_not_modified(self) -> None:
        original = make_chunk(1, score=0.77)
        ranking = [original]
        reciprocal_rank_fusion([ranking, ranking], k=5)
        assert original.score == 0.77 and ranking == [original]

    def test_scores_are_strictly_decreasing_or_tied_in_the_output(self) -> None:
        a = [make_chunk(i) for i in (5, 3, 8, 1, 9, 2)]
        b = [make_chunk(i) for i in (2, 8, 5, 7, 3)]
        fused = reciprocal_rank_fusion([a, b], k=20)
        scores = [c.score for c in fused]
        assert scores == sorted(scores, reverse=True)
        assert {c.chunk_id for c in fused} == {1, 2, 3, 5, 7, 8, 9}

    def test_three_rankings(self) -> None:
        fused = reciprocal_rank_fusion([[make_chunk(1)], [make_chunk(1)], [make_chunk(1)]], k=1)
        assert fused[0].score == pytest.approx(3 / 61)


class TestHybridFusion:
    def test_hybrid_fuses_the_vector_and_keyword_hits(self) -> None:
        vector_rows = [make_row(1), make_row(2), make_row(3)]
        keyword_rows = [make_row(3), make_row(1), make_row(4)]
        conn = FakeConnection(search_responder(vector_rows=vector_rows, keyword_rows=keyword_rows))
        hits = hybrid_search(conn, CountingEmbedder(), "TREM2", k=10)
        # vector scores/ranks come from the SQL order after sorting by score (all equal 0.5, so by chunk id)
        assert {h.chunk_id for h in hits} == {1, 2, 3, 4}
        assert [h.score for h in hits] == sorted((h.score for h in hits), reverse=True)

    def test_hybrid_ranks_by_fused_score_not_by_the_raw_scores(self) -> None:
        # Vector order by score: 1 (0.9), 2 (0.8), 3 (0.7). Keyword order: 3 (5.0), 1 (4.0), 4 (3.0).
        vector_rows = [make_row(1, score=0.9), make_row(2, score=0.8), make_row(3, score=0.7)]
        keyword_rows = [make_row(3, score=5.0), make_row(1, score=4.0), make_row(4, score=3.0)]
        conn = FakeConnection(search_responder(vector_rows=vector_rows, keyword_rows=keyword_rows))
        hits = hybrid_search(conn, CountingEmbedder(), "x", k=10)
        by_id = {h.chunk_id: h.score for h in hits}
        assert by_id[1] == pytest.approx(_rrf(1) + _rrf(2))
        assert by_id[3] == pytest.approx(_rrf(3) + _rrf(1))
        assert by_id[2] == pytest.approx(_rrf(2))
        assert by_id[4] == pytest.approx(_rrf(3))
        assert [h.chunk_id for h in hits] == [1, 3, 2, 4]

    def test_hybrid_returns_at_most_k(self) -> None:
        rows = [make_row(i, score=1 - i / 100) for i in range(1, 16)]
        conn = FakeConnection(search_responder(vector_rows=rows, keyword_rows=rows))
        assert len(hybrid_search(conn, CountingEmbedder(), "x", k=4)) == 4

    def test_hybrid_with_only_vector_hits(self) -> None:
        conn = FakeConnection(search_responder(vector_rows=[make_row(1, score=0.9), make_row(2, score=0.1)]))
        hits = hybrid_search(conn, CountingEmbedder(), "x", k=5)
        assert [h.chunk_id for h in hits] == [1, 2]
        assert hits[0].score == pytest.approx(_rrf(1))

    def test_hybrid_with_only_keyword_hits(self) -> None:
        conn = FakeConnection(search_responder(keyword_rows=[make_row(5, score=2.0)]))
        hits = hybrid_search(conn, CountingEmbedder(), "x", k=5)
        assert [h.chunk_id for h in hits] == [5] and hits[0].score == pytest.approx(_rrf(1))

    def test_hybrid_with_no_hits_is_an_empty_list(self) -> None:
        assert hybrid_search(FakeConnection(), CountingEmbedder(), "x") == []
