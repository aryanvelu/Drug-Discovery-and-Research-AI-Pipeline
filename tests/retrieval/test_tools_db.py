"""End-to-end retrieval tools against REAL Postgres (database `bioagents_test`). Skipped unless RUN_DB_TESTS=1.

Rows are created and removed by the `seeder` fixture (see conftest.py); every search is restricted to the
seeder's unique gene ID, so nothing else in the database affects the assertions.
"""
from __future__ import annotations

import json
import uuid
from datetime import date
from typing import Any

import pytest

from bioagents.db import connect
from bioagents.retrieval.embedder import FakeEmbedder
from bioagents.retrieval.guard import check_cited_ids, verify_quote
from bioagents.retrieval.session import RetrievalSession
from bioagents.retrieval.tools import make_document_metadata_tool, make_get_chunk_tool, make_vector_search_tool
from bioagents.tools import ToolContext, ToolRegistry

pytestmark = pytest.mark.db

CTX = ToolContext(run_id="db-test-run")
CHUNK_KEYS = {"chunk_id", "title", "pmid", "doi", "pub_year", "section", "evidence_tier", "score", "text"}
METADATA_KEYS = {"document_id", "title", "authors", "journal", "pub_year", "pub_date", "doi", "pmid", "pmcid", "license", "url"}


class TrackingFactory:
    """A real conn_factory that remembers every connection it opened."""

    def __init__(self, dsn: str) -> None:
        self._dsn = dsn
        self.connections: list[Any] = []

    def __call__(self) -> Any:
        conn = connect(dsn=self._dsn)
        self.connections.append(conn)
        return conn


@pytest.fixture
def factory(migrated_dsn: str) -> TrackingFactory:
    return TrackingFactory(migrated_dsn)


def test_vector_search_tool_end_to_end(seeder, factory) -> None:
    texts = [
        "The TREM2 R47H variant impairs microglial phagocytosis in Alzheimer disease models.",
        "Tau P301L transgenic mice develop neurofibrillary tangles in the cortex.",
        "Amyloid beta 42 aggregates in the hippocampus of aged mice.",
    ]
    doc = seeder.add_document(title="TREM2 and tau", doi="10.1000/e2e", pub_year=2024)
    ids = [seeder.add_chunk(doc, i, t) for i, t in enumerate(texts)]
    session = RetrievalSession()
    registry = ToolRegistry()
    registry.register(make_vector_search_tool(factory, FakeEmbedder(), session, min_score=-1.0))

    result = registry.execute("vector_search", {"query": texts[0], "k": 3, "gene_id": seeder.gene}, CTX)

    assert result.ok, result.content
    assert [item["chunk_id"] for item in result.data][0] == ids[0]
    assert {item["chunk_id"] for item in result.data} == set(ids)
    for item in result.data:
        assert set(item) == CHUNK_KEYS
        assert item["title"] == "TREM2 and tau" and item["doi"] == "10.1000/e2e" and item["pub_year"] == 2024
        assert item["evidence_tier"] == "literature"
    assert json.loads(result.content) == result.data
    assert session.retrieved_ids == frozenset(ids)
    assert check_cited_ids([ids[0], ids[2]], session.retrieved_ids).ok
    assert not check_cited_ids([ids[0], max(ids) + 1000], session.retrieved_ids).ok
    assert verify_quote("TREM2 R47H variant impairs", session.get(ids[0]).text).ok
    assert len(factory.connections) == 1 and factory.connections[0].closed


def test_vector_search_tool_filters_and_empty_result(seeder, factory) -> None:
    old = seeder.add_document(pub_year=2020)
    new = seeder.add_document(pub_year=2024)
    seeder.add_chunk(old, 0, "microglia in an older paper")
    seeder.add_chunk(new, 0, "microglia in a newer paper")
    session = RetrievalSession()
    registry = ToolRegistry()
    registry.register(make_vector_search_tool(factory, FakeEmbedder(), session, min_score=-1.0))

    recent = registry.execute("vector_search", {"query": "microglia", "gene_id": seeder.gene, "year_from": 2023}, CTX)
    assert recent.ok and [i["pub_year"] for i in recent.data] == [2024]

    nothing = registry.execute("vector_search", {"query": "microglia", "gene_id": f"T06NONE{seeder.token}"}, CTX)
    assert nothing.ok and nothing.data == [] and nothing.content == "[]"
    assert len(session.retrieved_ids) == 1  # only the first call recorded anything
    assert all(c.closed for c in factory.connections) and len(factory.connections) == 2


def test_vector_search_tool_never_returns_predictions_or_database_entries(seeder, factory) -> None:
    doc = seeder.add_document()
    lit = seeder.add_chunk(doc, 0, "published microglia result")
    seeder.add_chunk(doc, 1, "predicted microglia structure", tier="computational_prediction")
    seeder.add_chunk(doc, 2, "curated microglia record", tier="database")
    registry = ToolRegistry()
    registry.register(make_vector_search_tool(factory, FakeEmbedder(), RetrievalSession(), min_score=-1.0))
    result = registry.execute("vector_search", {"query": "microglia", "k": 10, "gene_id": seeder.gene}, CTX)
    assert [i["chunk_id"] for i in result.data] == [lit]


def test_vector_search_tool_caps_text_but_the_session_keeps_it_all(seeder, factory) -> None:
    full = "TREM2 R47H increases risk of Alzheimer disease. " * 100  # 4,800 characters
    doc = seeder.add_document()
    cid = seeder.add_chunk(doc, 0, full)
    session = RetrievalSession()
    registry = ToolRegistry()
    registry.register(make_vector_search_tool(factory, FakeEmbedder(), session, min_score=-1.0))
    result = registry.execute("vector_search", {"query": "TREM2 R47H", "gene_id": seeder.gene}, CTX)
    (item,) = result.data
    assert item["chunk_id"] == cid and len(item["text"]) == 2000 and item["text"].endswith("...[truncated]")
    assert session.get(cid).text == full


def test_vector_search_tool_validation_failure_does_not_open_a_connection(seeder, factory) -> None:
    registry = ToolRegistry()
    registry.register(make_vector_search_tool(factory, FakeEmbedder(), RetrievalSession(), min_score=-1.0))
    result = registry.execute("vector_search", {"query": "x", "k": "5"}, CTX)
    assert not result.ok and result.error_kind == "invalid_arguments" and factory.connections == []


def test_get_chunk_tool_end_to_end(seeder, factory) -> None:
    doc = seeder.add_document(title="Chunk paper", pub_year=2022)
    text = "Tau P301L mice develop tangles. " * 120  # about 3,800 characters
    cid = seeder.add_chunk(doc, 0, text, section="results")
    session = RetrievalSession()
    registry = ToolRegistry()
    registry.register(make_get_chunk_tool(factory, session))

    result = registry.execute("get_chunk", {"chunk_id": cid}, CTX)

    assert result.ok, result.content
    assert set(result.data) == CHUNK_KEYS
    assert result.data["chunk_id"] == cid and result.data["title"] == "Chunk paper" and result.data["section"] == "results"
    assert result.data["pub_year"] == 2022 and result.data["score"] == 0.0
    assert len(result.data["text"]) == 2000 and result.data["text"].endswith("...[truncated]")
    assert session.get(cid).text == text  # the session has the whole chunk
    assert session.retrieved_ids == frozenset({cid})
    assert check_cited_ids([cid], session.retrieved_ids).ok
    assert len(factory.connections) == 1 and factory.connections[0].closed


def test_get_chunk_tool_works_for_chunks_without_an_embedding(seeder, factory) -> None:
    doc = seeder.add_document()
    cid = seeder.add_chunk(doc, 0, "not embedded yet", embedding=None)
    registry = ToolRegistry()
    registry.register(make_get_chunk_tool(factory, RetrievalSession()))
    assert registry.execute("get_chunk", {"chunk_id": cid}, CTX).data["text"] == "not embedded yet"


def test_get_chunk_tool_unknown_id_is_a_clean_error(seeder, factory) -> None:
    doc = seeder.add_document()
    cid = seeder.add_chunk(doc, 0, "exists")
    session = RetrievalSession()
    registry = ToolRegistry()
    registry.register(make_get_chunk_tool(factory, session))
    for missing in (cid + 10_000_000, 10**15):
        result = registry.execute("get_chunk", {"chunk_id": missing}, CTX)
        assert not result.ok and result.error_kind == "exception" and "chunk not found" in result.content
    assert session.retrieved_ids == frozenset()
    assert all(c.closed for c in factory.connections)


def test_get_chunk_tool_id_beyond_bigint_fails_cleanly(seeder, factory) -> None:
    registry = ToolRegistry()
    registry.register(make_get_chunk_tool(factory, RetrievalSession()))
    result = registry.execute("get_chunk", {"chunk_id": 10**30}, CTX)
    assert not result.ok and "Traceback" not in result.content
    assert "postgresql://" not in result.content
    assert all(c.closed for c in factory.connections)


def test_document_metadata_tool_end_to_end_by_document_id(seeder, factory) -> None:
    doc = seeder.add_document(
        title="TREM2 R47H in microglia", pub_year=2023, doi="10.1000/meta", journal="Journal of Metadata",
        authors=[{"family": "Smith", "given": "Ada"}, {"family": "Okafor", "given": "Ngozi"}],
        pub_date=date(2023, 5, 17), license="CC BY 4.0", url="https://example.org/meta", pmcid=f"PMCT06{seeder.token}",
    )
    registry = ToolRegistry()
    registry.register(make_document_metadata_tool(factory))
    result = registry.execute("get_document_metadata", {"document_id": doc}, CTX)
    assert result.ok, result.content
    assert set(result.data) == METADATA_KEYS
    assert result.data == {
        "document_id": doc, "title": "TREM2 R47H in microglia", "journal": "Journal of Metadata", "pub_year": 2023,
        "pub_date": "2023-05-17", "doi": "10.1000/meta", "pmid": None, "pmcid": f"PMCT06{seeder.token}",
        "license": "CC BY 4.0", "url": "https://example.org/meta",
        "authors": [{"family": "Smith", "given": "Ada"}, {"family": "Okafor", "given": "Ngozi"}],
    }
    assert json.loads(result.content) == result.data
    assert len(factory.connections) == 1 and factory.connections[0].closed


def test_document_metadata_tool_by_pmid_and_with_empty_optionals(seeder, factory) -> None:
    pmid = f"99{uuid.uuid4().int % 10**8:08d}"  # digits only: the tool only accepts numeric PMIDs
    doc = seeder.add_document(pmid=pmid, title="Sparse record", pub_year=2021, journal=None)
    registry = ToolRegistry()
    registry.register(make_document_metadata_tool(factory))
    result = registry.execute("get_document_metadata", {"pmid": pmid}, CTX)
    assert result.ok, result.content
    assert result.data["document_id"] == doc and result.data["pmid"] == pmid and result.data["pub_year"] == 2021
    assert result.data["journal"] is None and result.data["pub_date"] is None and result.data["doi"] is None
    assert result.data["authors"] == []


def test_document_metadata_tool_unknown_document_is_a_clean_error(seeder, factory) -> None:
    registry = ToolRegistry()
    registry.register(make_document_metadata_tool(factory))
    unknown_pmid = f"98{uuid.uuid4().int % 10**8:08d}"
    for args in ({"document_id": 10**15}, {"pmid": unknown_pmid}):
        result = registry.execute("get_document_metadata", args, CTX)
        assert not result.ok and result.error_kind == "exception" and "document not found" in result.content
    assert all(c.closed for c in factory.connections) and len(factory.connections) == 2


def test_all_three_tools_share_one_session_and_make_chunks_citable(seeder, factory) -> None:
    doc = seeder.add_document()
    found = seeder.add_chunk(doc, 0, "microglia surveillance of amyloid plaques")
    other = seeder.add_chunk(doc, 1, "completely different dopamine content", genes=[seeder.gene2])
    session = RetrievalSession()
    registry = ToolRegistry()
    registry.register(make_vector_search_tool(factory, FakeEmbedder(), session, min_score=-1.0))
    registry.register(make_get_chunk_tool(factory, session))
    registry.register(make_document_metadata_tool(factory))

    registry.execute("vector_search", {"query": "microglia surveillance of amyloid plaques", "gene_id": seeder.gene}, CTX)
    assert session.retrieved_ids == frozenset({found})
    assert not check_cited_ids([found, other], session.retrieved_ids).ok  # `other` was never retrieved
    registry.execute("get_chunk", {"chunk_id": other}, CTX)
    assert check_cited_ids([found, other], session.retrieved_ids).ok
    registry.execute("get_document_metadata", {"document_id": doc}, CTX)
    assert session.retrieved_ids == frozenset({found, other})  # metadata lookups do not add chunks
    assert all(c.closed for c in factory.connections) and len(factory.connections) == 3
