"""The only part of agent 5's first half that needs Postgres: the dossier fallback (contract 13.1).

When HGNC cannot be reached and a dossier connection is given, `resolve_gene_identity` answers from the
local `genes` table instead of guessing. These tests use the throw-away database of `tests/db/conftest.py`
(created and dropped per test), are marked `db`, and are skipped unless RUN_DB_TESTS=1. Everything else in
this package runs with no database at all.
"""
from __future__ import annotations

import httpx
import pytest

from bioagents.genomics.ids import resolve_gene_identity, source_symbol
from bioagents.genomics.tools import make_genomics_tools
from bioagents.llm.errors import LLMServerError
from bioagents.llm.retry import RetryPolicy
from bioagents.tools import ToolContext
from bioagents.tools.registry import ToolRegistry
from tests.genomics.helpers import json_response

MYGENE_ONLY = {
    "mygene.info": json_response(
        {"hits": [{"symbol": "GBA1", "entrezgene": 2629, "ensembl": {"gene": "ENSG00000177628"}, "HGNC": "4177"}]}
    ),
}

pytestmark = pytest.mark.db

HGNC_DOWN = {"rest.genenames.org": httpx.Response(503)}
ONE_ATTEMPT = RetryPolicy(max_attempts=1)


def test_the_local_gene_table_answers_when_hgnc_is_down(make_http, migrated_conn):
    http, router = make_http(HGNC_DOWN, retry=ONE_ATTEMPT)
    identity = resolve_gene_identity(http, "GBA1", dossier_conn=migrated_conn)

    assert identity is not None
    assert identity.hgnc_id == "HGNC:4177"
    assert identity.symbol == "GBA1"
    assert identity.ensembl_id == "ENSG00000177628"
    assert source_symbol(identity, "gtex") == "GBA"  # the override survives the fallback
    assert source_symbol(identity, "gdc") == "GBA"
    assert source_symbol(identity, "geo") == "GBA1"
    assert len(router.requests) == 1


def test_the_previous_symbol_resolves_through_the_local_alias_list(make_http, migrated_conn):
    """The seeded gene row lists `GBA` as an alias, so the rename trap is survivable offline too."""
    http, _ = make_http(HGNC_DOWN, retry=ONE_ATTEMPT)
    identity = resolve_gene_identity(http, "GBA", dossier_conn=migrated_conn)
    assert identity is not None
    assert identity.symbol == "GBA1"
    assert identity.aliases == ["GBA", "glucocerebrosidase"]


def test_an_unknown_gene_is_still_not_found_rather_than_guessed(make_http, migrated_conn):
    http, _ = make_http(HGNC_DOWN, retry=ONE_ATTEMPT)
    assert resolve_gene_identity(http, "NOTAGENE", dossier_conn=migrated_conn) is None


def test_the_fallback_also_runs_when_hgnc_simply_has_no_hit(make_http, migrated_conn):
    """A 200 with no documents is "not found in HGNC", and the local table is asked next."""
    http, _ = make_http({"rest.genenames.org": json_response({"response": {"docs": []}})})
    identity = resolve_gene_identity(http, "APOE", dossier_conn=migrated_conn)
    assert identity is not None
    assert identity.hgnc_id == "HGNC:613"


def test_without_a_connection_the_hgnc_failure_is_raised(make_http):
    http, _ = make_http(HGNC_DOWN, retry=ONE_ATTEMPT)
    with pytest.raises(LLMServerError):
        resolve_gene_identity(http, "GBA1")


def test_the_resolve_gene_tool_uses_the_connection_factory(make_http, migrated_conn, cache_dir):
    """The tool opens its own connection from the factory and still answers while HGNC is down."""
    # The tool also runs the MyGene cross-check after the fallback answers, so that route must exist too.
    http, _ = make_http({**HGNC_DOWN, **MYGENE_ONLY}, retry=ONE_ATTEMPT)
    opened: list[object] = []

    class Handle:
        """A connection handle that records closing but leaves the real connection open for the test."""

        def __init__(self, conn):
            self._conn = conn
            self.closed = False

        def cursor(self, *args, **kwargs):
            return self._conn.cursor(*args, **kwargs)

        def close(self):
            self.closed = True

    def factory():
        handle = Handle(migrated_conn)
        opened.append(handle)
        return handle

    registry = ToolRegistry()
    for tool in make_genomics_tools(http, cache_dir, dossier_conn_factory=factory):
        registry.register(tool)
    result = registry.execute("resolve_gene", {"gene": "GBA1"}, ToolContext(run_id="run-1"))

    assert result.ok is True
    assert result.data["hgnc_id"] == "HGNC:4177"
    assert result.data["source_symbols"]["gtex"] == "GBA"
    assert [handle.closed for handle in opened] == [True]
