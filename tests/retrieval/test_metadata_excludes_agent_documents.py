"""get_document_metadata must not serve the synthetic per-gene dossier documents (contract 12.1).

Recording one in the session would make it citable: a metadata citation of "Gene dossier: APOE (HGNC:613)" would pass
`check_cited_documents` and the value check, and the system would then cite its own write-back document as a paper.
"""
from __future__ import annotations

import pytest

from bioagents.retrieval.session import RetrievalSession
from bioagents.retrieval.tools import make_document_metadata_tool
from bioagents.tools import ToolContext, ToolRegistry
from tests.retrieval.helpers import FakeConnectionFactory, search_responder

CTX = ToolContext(run_id="test-run")


@pytest.mark.parametrize("args", [{"document_id": 7}, {"pmid": "123"}])
def test_the_query_excludes_agent_documents(args: dict[str, object]) -> None:
    factory = FakeConnectionFactory(search_responder(single_rows=[]))
    registry = ToolRegistry()
    registry.register(make_document_metadata_tool(factory, RetrievalSession()))
    registry.execute("get_document_metadata", args, CTX)
    sql, _ = factory.connections[0].executed[-1]
    assert "source <> 'agent'" in sql


@pytest.mark.db
def test_agent_document_is_not_found_and_not_recorded(seeder, migrated_dsn: str) -> None:
    from bioagents.db import connect

    doc = seeder.add_document(source="agent", title="Gene dossier: APOE (HGNC:613)", pub_year=2026)
    session = RetrievalSession()
    registry = ToolRegistry()
    registry.register(make_document_metadata_tool(lambda: connect(dsn=migrated_dsn), session))
    result = registry.execute("get_document_metadata", {"document_id": doc}, CTX)
    assert not result.ok
    assert "document not found" in result.content
    assert doc not in session.retrieved_document_ids
