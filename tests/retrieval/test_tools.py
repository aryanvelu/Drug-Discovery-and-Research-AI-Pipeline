"""Retrieval tools (vector_search, get_chunk, get_document_metadata) registered in a real ToolRegistry.

Uses fake connection factories (no database). End-to-end tests against Postgres are in test_tools_db.py.
"""
from __future__ import annotations

import json
import logging
from datetime import date
from typing import Any

import psycopg
import pytest

from bioagents.config import EMBEDDING_DIM
from bioagents.llm.errors import LLMServerError
from bioagents.retrieval.embedder import FakeEmbedder
from bioagents.retrieval.guard import check_cited_ids
from bioagents.retrieval.session import RetrievalSession
from bioagents.retrieval.tools import (
    MAX_TEXT_CHARS,
    make_document_metadata_tool,
    make_get_chunk_tool,
    make_vector_search_tool,
)
from bioagents.tools import ToolContext, ToolRegistry
from bioagents.tools.registry import MAX_CONTENT_CHARS
from tests.retrieval.helpers import FakeConnectionFactory, make_row, search_responder
from tests.tools.strict_helpers import assert_strict_within_budget

PASSWORD = "S3cr3tPassw0rd!xyz"
CHUNK_KEYS = {"chunk_id", "title", "pmid", "doi", "pub_year", "section", "evidence_tier", "score", "text"}
METADATA_KEYS = {"document_id", "title", "authors", "journal", "pub_year", "pub_date", "doi", "pmid", "pmcid", "license", "url"}
CTX = ToolContext(run_id="test-run")


class RecordingEmbedder:
    def __init__(self, error: Exception | None = None, dim: int = EMBEDDING_DIM) -> None:
        self.dim = dim
        self.calls: list[list[str]] = []
        self._inner = FakeEmbedder(dim)
        self._error = error

    def embed(self, texts: list[str]) -> list[list[float]]:
        self.calls.append(list(texts))
        if self._error is not None:
            raise self._error
        return self._inner.embed(texts)


def metadata_row(**overrides: Any) -> dict[str, Any]:
    row: dict[str, Any] = {
        "document_id": 12, "title": "TREM2 variants in Alzheimer's disease", "authors": [{"family": "Smith", "given": "A"}],
        "journal": "Nature Neuroscience", "pub_year": 2023, "pub_date": date(2023, 5, 17), "doi": "10.1038/x",
        "pmid": "36000001", "pmcid": "PMC999", "license": "CC BY", "url": "https://example.org/p",
    }
    row.update(overrides)
    return row


def setup_search(rows_vector: list[dict[str, Any]] | None = None, rows_keyword: list[dict[str, Any]] | None = None, **factory_kwargs: Any):
    factory = FakeConnectionFactory(search_responder(vector_rows=rows_vector, keyword_rows=rows_keyword), **factory_kwargs)
    session = RetrievalSession()
    embedder = RecordingEmbedder()
    registry = ToolRegistry()
    registry.register(make_vector_search_tool(factory, embedder, session))
    return registry, session, factory, embedder


def setup_chunk(rows: list[dict[str, Any]] | None = None, **factory_kwargs: Any):
    factory = FakeConnectionFactory(search_responder(single_rows=rows), **factory_kwargs)
    session = RetrievalSession()
    registry = ToolRegistry()
    registry.register(make_get_chunk_tool(factory, session))
    return registry, session, factory


def setup_metadata(rows: list[dict[str, Any]] | None = None, **factory_kwargs: Any):
    factory = FakeConnectionFactory(search_responder(single_rows=rows), **factory_kwargs)
    registry = ToolRegistry()
    registry.register(make_document_metadata_tool(factory))
    return registry, factory


# ======================================================================================== registration

class TestRegistration:
    def test_all_three_tools_register_and_advertise_strict_schemas(self) -> None:
        registry = ToolRegistry()
        factory, session = FakeConnectionFactory(), RetrievalSession()
        registry.register(make_vector_search_tool(factory, RecordingEmbedder(), session))
        registry.register(make_get_chunk_tool(factory, session))
        registry.register(make_document_metadata_tool(factory))
        specs = {s.name: s for s in registry.specs()}
        assert set(specs) == {"vector_search", "get_chunk", "get_document_metadata"}
        for spec in specs.values():
            assert spec.input_schema["additionalProperties"] is False
            assert spec.description.strip()
        # Contract 15.13: strict only within the API's limits (all strict when the whole registry fits).
        assert_strict_within_budget(list(specs.values()))
        assert set(specs["vector_search"].input_schema["properties"]) == {"query", "k", "gene_id", "year_from"}
        assert specs["vector_search"].input_schema["required"] == ["query"]
        assert set(specs["get_chunk"].input_schema["properties"]) == {"chunk_id"}
        assert set(specs["get_document_metadata"].input_schema["properties"]) == {"document_id", "pmid"}

    def test_factories_do_not_touch_the_database_or_embedder(self) -> None:
        factory, embedder = FakeConnectionFactory(), RecordingEmbedder()
        make_vector_search_tool(factory, embedder, RetrievalSession())
        make_get_chunk_tool(factory, RetrievalSession())
        make_document_metadata_tool(factory)
        assert factory.calls == 0 and embedder.calls == []

    def test_each_factory_call_builds_an_independent_tool(self) -> None:
        a = make_get_chunk_tool(FakeConnectionFactory(), RetrievalSession())
        b = make_get_chunk_tool(FakeConnectionFactory(), RetrievalSession())
        assert a is not b and a.fn is not b.fn

    def test_tool_timeouts_are_positive(self) -> None:
        factory = FakeConnectionFactory()
        for tool in (make_vector_search_tool(factory, RecordingEmbedder(), RetrievalSession()),
                     make_get_chunk_tool(factory, RetrievalSession()), make_document_metadata_tool(factory)):
            assert tool.timeout_s > 0


# ============================================================================== argument validation

def _bad(args: Any) -> Any:
    return pytest.param(args, id=repr(args)[:60])


VECTOR_SEARCH_BAD_ARGS = [
    _bad({}),
    _bad({"query": ""}),
    _bad({"query": "   "}),
    _bad({"query": "\n\t"}),
    _bad({"query": "x" * 501}),
    _bad({"query": 123}),
    _bad({"query": None}),
    _bad({"query": ["TREM2"]}),
    _bad({"query": "TREM2", "k": 0}),
    _bad({"query": "TREM2", "k": 11}),
    _bad({"query": "TREM2", "k": -5}),
    _bad({"query": "TREM2", "k": "7"}),
    _bad({"query": "TREM2", "k": 5.0}),
    _bad({"query": "TREM2", "k": True}),
    _bad({"query": "TREM2", "k": None}),
    _bad({"query": "TREM2", "gene_id": ""}),
    _bad({"query": "TREM2", "gene_id": "   "}),
    _bad({"query": "TREM2", "gene_id": "G" * 65}),
    _bad({"query": "TREM2", "gene_id": 7}),
    _bad({"query": "TREM2", "year_from": 2019}),
    _bad({"query": "TREM2", "year_from": 2101}),
    _bad({"query": "TREM2", "year_from": "2024"}),
    _bad({"query": "TREM2", "year_from": 2024.0}),
    _bad({"query": "TREM2", "year_from": True}),
    _bad({"query": "TREM2", "evidence_tiers": ["database"]}),  # not an allowed argument
    _bad({"query": "TREM2", "min_year": 2021}),
    _bad({"query": "TREM2", "surprise": 1}),
]


class TestVectorSearchArguments:
    @pytest.mark.parametrize("args", VECTOR_SEARCH_BAD_ARGS)
    def test_bad_arguments_are_rejected_before_anything_runs(self, args: Any) -> None:
        registry, session, factory, embedder = setup_search()
        result = registry.execute("vector_search", args, CTX)
        assert not result.ok and result.error_kind == "invalid_arguments"
        assert factory.calls == 0 and embedder.calls == [] and session.all() == []

    @pytest.mark.parametrize("args", [None, "TREM2", ["TREM2"], 5])
    def test_arguments_must_be_an_object(self, args: Any) -> None:
        registry, _, factory, _ = setup_search()
        result = registry.execute("vector_search", args, CTX)
        assert not result.ok and result.error_kind == "invalid_arguments" and factory.calls == 0

    @pytest.mark.parametrize(
        "args",
        [
            {"query": "x"},
            {"query": "x" * 500},
            {"query": "\U0001f9ec" * 500},
            {"query": "TREM2", "k": 1},
            {"query": "TREM2", "k": 10},
            {"query": "TREM2", "gene_id": "G" * 64},
            {"query": "TREM2", "gene_id": None, "year_from": None},
            {"query": "TREM2", "year_from": 2020},
            {"query": "TREM2", "year_from": 2100},
        ],
    )
    def test_boundary_values_are_accepted(self, args: Any) -> None:
        registry, *_ = setup_search()
        result = registry.execute("vector_search", args, CTX)
        assert result.ok, result.content

    def test_validation_error_message_names_the_field_and_has_no_traceback(self) -> None:
        registry, *_ = setup_search()
        result = registry.execute("vector_search", {"query": "TREM2", "k": 99}, CTX)
        assert "k:" in result.content and "Traceback" not in result.content

    def test_arguments_are_passed_to_the_search(self) -> None:
        registry, _, factory, embedder = setup_search()
        registry.execute("vector_search", {"query": "tau P301L", "k": 4, "gene_id": "HGNC:6893", "year_from": 2022}, CTX)
        (conn,) = factory.connections
        vector_sql, vector_params = next(e for e in conn.executed if "<=>" in e[0])
        keyword_sql, keyword_params = next(e for e in conn.executed if "ts_rank" in e[0])
        for params in (vector_params, keyword_params):
            assert params["gene_id"] == "HGNC:6893" and params["min_year"] == 2022
            assert params["limit"] == 12  # hybrid pool of 3 * k
        assert embedder.calls == [["tau P301L"]]

    def test_defaults_are_k_five_and_year_2020(self) -> None:
        registry, _, factory, _ = setup_search()
        registry.execute("vector_search", {"query": "tau"}, CTX)
        params = next(p for s, p in factory.connections[0].executed if "<=>" in s)
        assert params["limit"] == 15 and params["min_year"] == 2020 and "gene_id" not in params

    def test_the_tool_only_searches_the_literature_tier(self) -> None:
        # Predictions and database entries are never retrieved as if they were literature.
        registry, _, factory, _ = setup_search()
        registry.execute("vector_search", {"query": "docking pose"}, CTX)
        filtered = [params for _, params in factory.connections[0].executed if params and "tiers" in params]
        assert len(filtered) == 2  # the vector and the keyword statement
        assert all(params["tiers"] == ["literature"] for params in filtered)


class TestGetChunkArguments:
    @pytest.mark.parametrize(
        "args",
        [{}, {"chunk_id": 0}, {"chunk_id": -1}, {"chunk_id": "7"}, {"chunk_id": 7.0}, {"chunk_id": 7.5}, {"chunk_id": True},
         {"chunk_id": None}, {"chunk_id": [7]}, {"chunk_id": 7, "extra": 1}, {"id": 7}],
    )
    def test_bad_arguments_are_rejected_before_the_database_is_touched(self, args: Any) -> None:
        registry, session, factory = setup_chunk([make_row(7)])
        result = registry.execute("get_chunk", args, CTX)
        assert not result.ok and result.error_kind == "invalid_arguments"
        assert factory.calls == 0 and session.all() == []

    def test_chunk_id_one_is_accepted(self) -> None:
        registry, _, _ = setup_chunk([make_row(1)])
        assert registry.execute("get_chunk", {"chunk_id": 1}, CTX).ok


class TestDocumentMetadataArguments:
    @pytest.mark.parametrize(
        "args",
        [
            {},
            {"document_id": None, "pmid": None},
            {"document_id": 5, "pmid": "123"},
            {"document_id": 0},
            {"document_id": -2},
            {"document_id": "5"},
            {"document_id": 5.0},
            {"document_id": True},
            {"pmid": ""},
            {"pmid": " 123"},
            {"pmid": "123 "},
            {"pmid": "123\n"},
            {"pmid": "abc"},
            {"pmid": "12.5"},
            {"pmid": "-5"},
            {"pmid": 12345},
            {"pmid": "1" * 13},
            {"pmid": "١٢٣"},  # Arabic-Indic digits
            {"pmid": "123", "extra": 1},
            {"doi": "10.1/x"},
        ],
        ids=lambda a: repr(a)[:60],
    )
    def test_bad_arguments_are_rejected_before_the_database_is_touched(self, args: Any) -> None:
        registry, factory = setup_metadata([metadata_row()])
        result = registry.execute("get_document_metadata", args, CTX)
        assert not result.ok and result.error_kind == "invalid_arguments"
        assert factory.calls == 0

    def test_zero_and_two_identifiers_get_a_clear_message(self) -> None:
        registry, _ = setup_metadata()
        for args in ({}, {"document_id": 1, "pmid": "2"}):
            result = registry.execute("get_document_metadata", args, CTX)
            assert "exactly one of document_id or pmid" in result.content

    @pytest.mark.parametrize("args", [{"document_id": 1}, {"document_id": 10**12}, {"pmid": "1"}, {"pmid": "9" * 12}, {"document_id": 3, "pmid": None}, {"document_id": None, "pmid": "36000001"}])
    def test_exactly_one_identifier_is_accepted(self, args: Any) -> None:
        registry, _ = setup_metadata([metadata_row()])
        assert registry.execute("get_document_metadata", args, CTX).ok

    def test_lookup_by_document_id_and_by_pmid_use_the_right_column_and_parameter(self) -> None:
        registry, factory = setup_metadata([metadata_row()])
        registry.execute("get_document_metadata", {"document_id": 12}, CTX)
        registry.execute("get_document_metadata", {"pmid": "36000001"}, CTX)
        by_id, by_pmid = factory.connections[0].executed[0], factory.connections[1].executed[0]
        assert "WHERE id = %(value)s" in by_id[0] and by_id[1] == {"value": 12}
        assert "WHERE pmid = %(value)s" in by_pmid[0] and by_pmid[1] == {"value": "36000001"}


# ========================================================================================== results

class TestVectorSearchResults:
    def test_returns_dicts_with_exactly_the_contract_keys(self) -> None:
        rows = [make_row(1, score=0.9), make_row(2, score=0.75)]  # both above the 0.68 default floor
        registry, *_ = setup_search(rows_vector=rows)
        result = registry.execute("vector_search", {"query": "TREM2"}, CTX)
        assert result.ok and isinstance(result.data, list) and len(result.data) == 2
        for item in result.data:
            assert set(item) == CHUNK_KEYS
        assert json.loads(result.content) == result.data

    def test_dict_fields_come_from_the_chunk(self) -> None:
        row = make_row(7, title="TREM2 R47H", pmid="31000007", doi="10.1/abc", pub_year=2022, section="results",
                       evidence_tier="literature", score=0.75, text="The text.")
        registry, *_ = setup_search(rows_vector=[row])
        (item,) = registry.execute("vector_search", {"query": "x"}, CTX).data
        assert item == {"chunk_id": 7, "title": "TREM2 R47H", "pmid": "31000007", "doi": "10.1/abc", "pub_year": 2022,
                        "section": "results", "evidence_tier": "literature", "score": pytest.approx(1 / 61), "text": "The text."}

    def test_empty_result_is_an_empty_list_not_an_error(self) -> None:
        registry, session, factory, _ = setup_search()
        result = registry.execute("vector_search", {"query": "something nobody studied"}, CTX)
        assert result.ok and result.error_kind is None
        assert result.data == [] and result.content == "[]"
        assert session.retrieved_ids == frozenset()
        assert factory.connections[0].closed

    def test_every_returned_chunk_is_recorded_in_the_session(self) -> None:
        rows = [make_row(i, score=1 - i / 10) for i in (3, 1, 2)]
        registry, session, *_ = setup_search(rows_vector=rows, rows_keyword=[make_row(9)])
        result = registry.execute("vector_search", {"query": "x", "k": 10}, CTX)
        returned = {item["chunk_id"] for item in result.data}
        assert returned == {1, 2, 3, 9}
        assert session.retrieved_ids == frozenset(returned)

    def test_only_the_returned_k_are_recorded_not_the_whole_pool(self) -> None:
        rows = [make_row(i, score=1 - i / 100) for i in range(1, 16)]
        registry, session, *_ = setup_search(rows_vector=rows)
        result = registry.execute("vector_search", {"query": "x", "k": 2}, CTX)
        assert len(result.data) == 2 and len(session.retrieved_ids) == 2

    def test_results_are_best_first(self) -> None:
        # All above the 0.68 default floor, so this tests ordering only (the floor has its own tests).
        rows = [make_row(1, score=0.7), make_row(2, score=0.95), make_row(3, score=0.8)]
        registry, *_ = setup_search(rows_vector=rows)
        result = registry.execute("vector_search", {"query": "x"}, CTX)
        assert [i["chunk_id"] for i in result.data] == [2, 3, 1]
        assert [i["score"] for i in result.data] == sorted((i["score"] for i in result.data), reverse=True)

    def test_repeated_searches_accumulate_in_the_session(self) -> None:
        registry, session, factory, _ = setup_search(rows_vector=[make_row(1)])
        registry.execute("vector_search", {"query": "a"}, CTX)
        factory._responder = search_responder(vector_rows=[make_row(2)])  # type: ignore[attr-defined]
        registry.execute("vector_search", {"query": "b"}, CTX)
        assert session.retrieved_ids == frozenset({1, 2})

    def test_citation_guard_accepts_retrieved_ids_and_rejects_others(self) -> None:
        registry, session, *_ = setup_search(rows_vector=[make_row(4), make_row(5)])
        registry.execute("vector_search", {"query": "x"}, CTX)
        assert check_cited_ids([4, 5], session.retrieved_ids).ok
        rejected = check_cited_ids([4, 6], session.retrieved_ids)
        assert not rejected.ok and rejected.missing == [6]

    def test_nothing_retrieved_means_nothing_can_be_cited(self) -> None:
        registry, session, *_ = setup_search()
        registry.execute("vector_search", {"query": "x"}, CTX)
        assert not check_cited_ids([1], session.retrieved_ids).ok

    def test_failed_searches_record_nothing(self) -> None:
        registry, session, *_ = setup_search(execute_error=psycopg.OperationalError("down"))
        assert not registry.execute("vector_search", {"query": "x"}, CTX).ok
        assert session.retrieved_ids == frozenset()


class TestTextCap:
    def test_tool_output_text_is_capped_but_the_session_keeps_everything(self) -> None:
        full = "TREM2 R47H increases risk. " * 400  # 10,800 characters
        registry, session, *_ = setup_search(rows_vector=[make_row(1, text=full)])
        (item,) = registry.execute("vector_search", {"query": "x"}, CTX).data
        assert len(item["text"]) == MAX_TEXT_CHARS == 2000
        assert item["text"].endswith("...[truncated]")
        assert item["text"].startswith(full[:100])
        stored = session.get(1)
        assert stored is not None and stored.text == full

    @pytest.mark.parametrize("length, capped", [(1, False), (1999, False), (2000, False), (2001, True), (2002, True)])
    def test_cap_boundary(self, length: int, capped: bool) -> None:
        text = "a" * length
        registry, session, *_ = setup_search(rows_vector=[make_row(1, text=text)])
        (item,) = registry.execute("vector_search", {"query": "x"}, CTX).data
        assert (item["text"] != text) is capped
        assert len(item["text"]) == min(length, 2000)
        assert session.get(1).text == text  # type: ignore[union-attr]

    def test_the_marker_is_visible_so_the_model_knows_text_was_cut(self) -> None:
        registry, *_ = setup_search(rows_vector=[make_row(1, text="b" * 5000)])
        (item,) = registry.execute("vector_search", {"query": "x"}, CTX).data
        assert "[truncated]" in item["text"]

    def test_short_text_is_not_marked(self) -> None:
        registry, *_ = setup_search(rows_vector=[make_row(1, text="short")])
        (item,) = registry.execute("vector_search", {"query": "x"}, CTX).data
        assert item["text"] == "short"

    def test_a_quote_from_the_capped_part_still_verifies_against_the_full_session_text(self) -> None:
        from bioagents.retrieval.guard import verify_quote

        full = "Alpha beta gamma. " * 300 + "The final sentence about tau P301L."
        registry, session, *_ = setup_search(rows_vector=[make_row(1, text=full)])
        registry.execute("vector_search", {"query": "x"}, CTX)
        stored = session.get(1)
        assert stored is not None
        assert verify_quote("The final sentence about tau P301L.", stored.text).ok  # beyond the 2000-char cap

    def test_ten_large_chunks_are_cut_to_what_fits_and_only_those_are_recorded(self) -> None:
        # 10 chunks of 2000 characters of text do not fit in the registry's 20,000 characters, so the tool returns the
        # best-ranked prefix that fits in 19,000 and records only that prefix (the model never sees the rest).
        rows = [make_row(i, text="z" * 5000, score=1 - i / 100) for i in range(1, 11)]
        registry, session, *_ = setup_search(rows_vector=rows)
        result = registry.execute("vector_search", {"query": "x", "k": 10}, CTX)
        assert result.ok and 0 < len(result.data) < 10
        assert all(len(item["text"]) == 2000 for item in result.data)
        assert len(result.content) <= 19_000 and json.loads(result.content) == result.data  # valid, uncut JSON
        assert session.retrieved_ids == frozenset(item["chunk_id"] for item in result.data)
        assert all(len(c.text) == 5000 for c in session.all())  # what is recorded keeps its full text


class TestGetChunkResults:
    def test_returns_the_chunk_and_records_it(self) -> None:
        registry, session, factory = setup_chunk([make_row(5, text="Full chunk text.", score=0.0)])
        result = registry.execute("get_chunk", {"chunk_id": 5}, CTX)
        assert result.ok and set(result.data) == CHUNK_KEYS
        assert result.data["chunk_id"] == 5 and result.data["text"] == "Full chunk text." and result.data["score"] == 0.0
        assert session.retrieved_ids == frozenset({5})
        assert session.get(5).text == "Full chunk text."  # type: ignore[union-attr]

    def test_the_chunk_id_is_sent_as_a_parameter(self) -> None:
        registry, _, factory = setup_chunk([make_row(5)])
        registry.execute("get_chunk", {"chunk_id": 5}, CTX)
        sql, params = factory.connections[0].executed[0]
        assert params == {"chunk_id": 5} and "%(chunk_id)s" in sql and "5" not in sql.replace("%(chunk_id)s", "")

    def test_text_is_capped_in_the_output_but_the_session_keeps_it_all(self) -> None:
        registry, session, _ = setup_chunk([make_row(5, text="c" * 7000)])
        result = registry.execute("get_chunk", {"chunk_id": 5}, CTX)
        assert len(result.data["text"]) == 2000 and result.data["text"].endswith("...[truncated]")
        assert len(session.get(5).text) == 7000  # type: ignore[union-attr]

    def test_unknown_chunk_is_a_clean_error_result(self) -> None:
        registry, session, factory = setup_chunk([])
        result = registry.execute("get_chunk", {"chunk_id": 999}, CTX)
        assert not result.ok and result.error_kind == "exception"
        assert "chunk not found" in result.content
        assert "Traceback" not in result.content and result.data is None
        assert session.retrieved_ids == frozenset()
        assert factory.connections[0].closed

    def test_get_chunk_makes_a_chunk_citable(self) -> None:
        registry, session, _ = setup_chunk([make_row(5)])
        assert not check_cited_ids([5], session.retrieved_ids).ok
        registry.execute("get_chunk", {"chunk_id": 5}, CTX)
        assert check_cited_ids([5], session.retrieved_ids).ok

    def test_a_later_get_chunk_does_not_overwrite_the_search_hit(self) -> None:
        registry, session, _ = setup_chunk([make_row(5, text="from get_chunk", score=0.0)])
        session.record([make_row_chunk(5, "from search", 0.9)])
        registry.execute("get_chunk", {"chunk_id": 5}, CTX)
        assert session.get(5).text == "from search" and session.get(5).score == 0.9  # type: ignore[union-attr]


def make_row_chunk(chunk_id: int, text: str, score: float):  # noqa: ANN201 - tiny local helper
    from tests.retrieval.helpers import make_chunk

    return make_chunk(chunk_id, text=text, score=score)


class TestDocumentMetadataResults:
    def test_returns_exactly_the_contract_keys(self) -> None:
        registry, _ = setup_metadata([metadata_row()])
        result = registry.execute("get_document_metadata", {"document_id": 12}, CTX)
        assert result.ok and set(result.data) == METADATA_KEYS
        assert result.data["pub_year"] == 2023 and result.data["title"].startswith("TREM2")
        assert result.data["authors"] == [{"family": "Smith", "given": "A"}]
        assert json.loads(result.content) == result.data

    def test_publication_date_is_an_iso_string(self) -> None:
        registry, _ = setup_metadata([metadata_row(pub_date=date(2023, 5, 17))])
        assert registry.execute("get_document_metadata", {"pmid": "36000001"}, CTX).data["pub_date"] == "2023-05-17"

    def test_missing_optional_fields_are_none(self) -> None:
        row = metadata_row(pub_date=None, journal=None, doi=None, pmcid=None, license=None, url=None, authors=[])
        registry, _ = setup_metadata([row])
        data = registry.execute("get_document_metadata", {"document_id": 12}, CTX).data
        assert all(data[k] is None for k in ("pub_date", "journal", "doi", "pmcid", "license", "url")) and data["authors"] == []

    def test_unknown_document_is_a_clean_error_result(self) -> None:
        registry, factory = setup_metadata([])
        for args in ({"document_id": 999}, {"pmid": "999"}):
            result = registry.execute("get_document_metadata", args, CTX)
            assert not result.ok and result.error_kind == "exception"
            assert "document not found" in result.content and "Traceback" not in result.content
        assert all(c.closed for c in factory.connections)


# ======================================================================== connections and secrets

class TestConnectionHandling:
    def test_each_call_opens_its_own_connection_and_closes_it(self) -> None:
        registry, _, factory, _ = setup_search(rows_vector=[make_row(1)])
        for _ in range(3):
            assert registry.execute("vector_search", {"query": "x"}, CTX).ok
        assert factory.calls == 3 and len(factory.connections) == 3
        assert len({id(c) for c in factory.connections}) == 3
        assert all(c.closed and c.close_calls == 1 for c in factory.connections)

    def test_get_chunk_and_metadata_close_their_connections(self) -> None:
        registry, _, factory = setup_chunk([make_row(1)])
        registry.execute("get_chunk", {"chunk_id": 1}, CTX)
        registry2, factory2 = setup_metadata([metadata_row()])
        registry2.execute("get_document_metadata", {"document_id": 1}, CTX)
        assert factory.connections[0].closed and factory2.connections[0].closed

    def test_the_connection_is_closed_when_the_query_fails(self) -> None:
        registry, _, factory, _ = setup_search(execute_error=psycopg.OperationalError("down"))
        result = registry.execute("vector_search", {"query": "x"}, CTX)
        assert not result.ok and factory.connections[0].closed

    def test_the_connection_is_closed_when_the_embedder_fails(self) -> None:
        factory, session = FakeConnectionFactory(), RetrievalSession()
        registry = ToolRegistry()
        registry.register(make_vector_search_tool(factory, RecordingEmbedder(error=LLMServerError("embedding service down")), session))
        result = registry.execute("vector_search", {"query": "x"}, CTX)
        assert not result.ok and result.error_kind == "exception" and "LLMServerError" in result.content
        assert factory.connections[0].closed and session.retrieved_ids == frozenset()

    def test_a_failing_close_does_not_break_the_result(self) -> None:
        registry, _, factory, _ = setup_search(rows_vector=[make_row(1)], close_error=RuntimeError("close failed"))
        result = registry.execute("vector_search", {"query": "x"}, CTX)
        assert result.ok and len(result.data) == 1 and factory.connections[0].close_calls == 1

    def test_wrong_dimension_embedder_fails_cleanly_without_sql(self) -> None:
        factory, session = FakeConnectionFactory(), RetrievalSession()
        registry = ToolRegistry()
        registry.register(make_vector_search_tool(factory, RecordingEmbedder(dim=8), session))
        result = registry.execute("vector_search", {"query": "x"}, CTX)
        assert not result.ok and str(EMBEDDING_DIM) in result.content
        assert factory.connections[0].executed == [] and factory.connections[0].closed


class TestSecretsNeverLeak:
    DSN_TEXT = f"connection to server at postgresql://postgres:{PASSWORD}@127.0.0.1:5432/bioagents failed: password authentication failed"

    def _assert_clean(self, result: Any, caplog: pytest.LogCaptureFixture) -> None:
        assert not result.ok
        assert PASSWORD not in result.content and "postgresql://" not in result.content
        assert PASSWORD not in repr(result)
        assert PASSWORD not in caplog.text and "postgresql://" not in caplog.text

    def test_connection_failure_vector_search(self, caplog: pytest.LogCaptureFixture) -> None:
        registry, session, factory, _ = setup_search(factory_error=psycopg.OperationalError(self.DSN_TEXT))
        with caplog.at_level(logging.DEBUG):
            result = registry.execute("vector_search", {"query": "x"}, CTX)
        self._assert_clean(result, caplog)
        assert result.content == "RuntimeError: database connection failed"

    def test_connection_failure_get_chunk(self, caplog: pytest.LogCaptureFixture) -> None:
        registry, _, _ = setup_chunk(factory_error=ValueError(self.DSN_TEXT))
        with caplog.at_level(logging.DEBUG):
            result = registry.execute("get_chunk", {"chunk_id": 1}, CTX)
        self._assert_clean(result, caplog)
        assert result.content == "RuntimeError: database connection failed"

    def test_connection_failure_metadata(self, caplog: pytest.LogCaptureFixture) -> None:
        registry, _ = setup_metadata(factory_error=psycopg.OperationalError(self.DSN_TEXT))
        with caplog.at_level(logging.DEBUG):
            result = registry.execute("get_document_metadata", {"pmid": "1"}, CTX)
        self._assert_clean(result, caplog)

    @pytest.mark.parametrize("tool", ["vector_search", "get_chunk", "get_document_metadata"])
    def test_query_failure(self, tool: str, caplog: pytest.LogCaptureFixture) -> None:
        error = psycopg.OperationalError(self.DSN_TEXT)
        args = {"vector_search": {"query": "x"}, "get_chunk": {"chunk_id": 1}, "get_document_metadata": {"document_id": 1}}[tool]
        if tool == "vector_search":
            registry, *_ = setup_search(execute_error=error)
        elif tool == "get_chunk":
            registry, _, _ = setup_chunk(execute_error=error)
        else:
            registry, _ = setup_metadata(execute_error=error)
        with caplog.at_level(logging.DEBUG):
            result = registry.execute(tool, args, CTX)
        self._assert_clean(result, caplog)
        assert result.content == "RuntimeError: database query failed (OperationalError)"

    def test_the_error_is_not_chained_to_the_original(self) -> None:
        # Direct call of the tool function: the raised error must not carry the driver message as its cause.
        factory = FakeConnectionFactory(factory_error=psycopg.OperationalError(self.DSN_TEXT))
        tool = make_get_chunk_tool(factory, RetrievalSession())
        with pytest.raises(RuntimeError) as info:
            tool.fn(tool.input_model(chunk_id=1), CTX)
        assert info.value.__cause__ is None and info.value.__suppress_context__
        assert PASSWORD not in str(info.value)
