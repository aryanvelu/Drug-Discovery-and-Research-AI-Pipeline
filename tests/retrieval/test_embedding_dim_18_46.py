"""Contract 18.46 (open item): Settings.embedding_dim is the dimension the checks use, not the module constant.

What is attacked here:
  * vector_search / hybrid_search / the vector_search tool accept a 768-dimensional setup end to end when
    embedding_dim=768 is passed (the old EMBEDDING_DIM-constant check refused exactly this, so the tests are not
    vacuous), and refuse every mismatch BEFORE any SQL (the fake connection raises on any execute) and, for
    hybrid_search, before the embedder is even called;
  * embedding_dim True / 0 / -1 (and other non-ints) are refused; True is tried with a 1-value vector, where a
    bool treated as the int 1 would otherwise have passed the length check;
  * insert_chunks accepts exactly embedding_dim and refuses dim +/- 1 with the unchanged message;
  * the ingest pipeline passes embedder.dim (a dim-8 fake embedder runs end to end);
  * default callers (no embedding_dim) use config's EMBEDDING_DIM;
  * cli._chunk_embedding_column_dim parses vector(N) and returns None for anything else;
  * cmd_doctor reports [ok]/[XX] for column-vs-setting and embedder-vs-setting, with an embedder that has no
    `embed_documents` (like OpenAIEmbedder);
  * one DB test (RUN_DB_TESTS=1) reads the real column dimension from bioagents_test.

No LLM, no network, no real embedder model.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import httpx
import pytest

from bioagents import cli
from bioagents.config import EMBEDDING_DIM, Settings
from bioagents.ingest import ingest_query
from bioagents.ingest import pipeline as pipeline_module
from bioagents.ingest.chunker import ChunkDraft
from bioagents.ingest.store import insert_chunks
from bioagents.literature.ncbi import NCBIClient
from bioagents.retrieval.embedder import FakeEmbedder
from bioagents.retrieval.search import hybrid_search, vector_search
from bioagents.retrieval.session import RetrievalSession
from bioagents.retrieval.tools import make_vector_search_tool
from bioagents.tools import ToolContext, ToolRegistry
from tests.ingest.helpers import BadLengthEmbedder, CountingEmbedder, FakeNCBI, FakeStore, paper
from tests.literature.helpers import pubmed_set
from tests.retrieval.helpers import FakeConnection, FakeConnectionFactory, make_row, search_responder

CTX = ToolContext(run_id="test-18-46")
QUERY = "TREM2 microglia"
OTHER_DIM = 768
SQL_FORBIDDEN = AssertionError("SQL was executed")
BAD_DIMS = [True, False, 0, -1, -1024, 1.0, 768.0, "768", None]


class RecordingEmbedder:
    """FakeEmbedder vectors plus a call log; `length` lets a test make the vectors disagree with `dim`."""

    def __init__(self, dim: int, length: int | None = None) -> None:
        self.dim = dim
        self.length = dim if length is None else length
        self.calls: list[list[str]] = []
        self._inner = FakeEmbedder(self.length)

    def embed(self, texts: list[str]) -> list[list[float]]:
        self.calls.append(list(texts))
        return self._inner.embed(texts)


class QueryPathEmbedder(RecordingEmbedder):
    """An embedder with a bge-style query path, so the dim check must also come before embed_query."""

    def __init__(self, dim: int) -> None:
        super().__init__(dim)
        self.query_calls: list[str] = []

    def embed_query(self, text: str) -> list[float]:
        self.query_calls.append(text)
        return self._inner.embed([text])[0]


class NoDimEmbedder:
    def __init__(self) -> None:
        self.calls = 0

    def embed(self, texts: list[str]) -> list[list[float]]:
        self.calls += 1
        return FakeEmbedder(EMBEDDING_DIM).embed(texts)


def no_sql() -> FakeConnection:
    return FakeConnection(execute_error=SQL_FORBIDDEN)


def answering() -> FakeConnection:
    return FakeConnection(search_responder(vector_rows=[make_row(1)], keyword_rows=[make_row(2)]))


def vector_param_lengths(conn: FakeConnection) -> list[int]:
    return [len(params["q"].to_list()) for sql, params in conn.executed if "<=>" in sql]


# ====================================================================================== vector_search


def test_vector_search_accepts_a_768_vector_when_embedding_dim_is_768() -> None:
    conn = answering()
    chunks = vector_search(conn, [0.1] * OTHER_DIM, embedding_dim=OTHER_DIM)
    assert [c.chunk_id for c in chunks] == [1]
    assert vector_param_lengths(conn) == [OTHER_DIM]


def test_the_same_768_vector_is_refused_at_the_default_dimension() -> None:
    """Non-vacuity: what embedding_dim=768 allows is exactly what the constant-based check refused."""
    conn = no_sql()
    with pytest.raises(ValueError, match=f"query_embedding must have {EMBEDDING_DIM} values, got {OTHER_DIM}"):
        vector_search(conn, [0.1] * OTHER_DIM)
    assert conn.executed == []


def test_a_default_dimension_vector_is_refused_when_embedding_dim_is_768() -> None:
    conn = no_sql()
    with pytest.raises(ValueError, match=f"query_embedding must have {OTHER_DIM} values, got {EMBEDDING_DIM}"):
        vector_search(conn, [0.1] * EMBEDDING_DIM, embedding_dim=OTHER_DIM)
    assert conn.executed == []


@pytest.mark.parametrize("delta", [-1, 1])
def test_vector_search_refuses_one_value_off_the_configured_dimension(delta: int) -> None:
    conn = no_sql()
    with pytest.raises(ValueError, match="query_embedding must have"):
        vector_search(conn, [0.1] * (OTHER_DIM + delta), embedding_dim=OTHER_DIM)
    assert conn.executed == []


@pytest.mark.parametrize("bad", BAD_DIMS, ids=repr)
def test_vector_search_refuses_an_embedding_dim_that_is_not_a_positive_int(bad: Any) -> None:
    # A one-value vector: if True were read as the int 1, the length check alone would pass it.
    conn = no_sql()
    with pytest.raises(ValueError, match="embedding_dim must be a positive integer"):
        vector_search(conn, [0.5], embedding_dim=bad)
    assert conn.executed == []


def test_vector_search_default_still_accepts_the_configured_dimension() -> None:
    conn = answering()
    assert [c.chunk_id for c in vector_search(conn, [0.1] * EMBEDDING_DIM)] == [1]
    assert vector_param_lengths(conn) == [EMBEDDING_DIM]


def test_vector_search_default_still_refuses_one_value_short_with_the_old_message() -> None:
    conn = no_sql()
    with pytest.raises(ValueError, match=f"^query_embedding must have {EMBEDDING_DIM} values, got {EMBEDDING_DIM - 1}$"):
        vector_search(conn, [0.1] * (EMBEDDING_DIM - 1))
    assert conn.executed == []


def test_vector_search_still_refuses_non_finite_values_at_a_custom_dimension() -> None:
    conn = no_sql()
    with pytest.raises(ValueError, match="finite"):
        vector_search(conn, [float("nan")] * OTHER_DIM, embedding_dim=OTHER_DIM)
    assert conn.executed == []


# ====================================================================================== hybrid_search


def test_hybrid_search_accepts_a_768_embedder_when_embedding_dim_is_768() -> None:
    conn, embedder = answering(), RecordingEmbedder(OTHER_DIM)
    chunks = hybrid_search(conn, embedder, QUERY, embedding_dim=OTHER_DIM)
    assert {c.chunk_id for c in chunks} == {1, 2}
    assert embedder.calls == [[QUERY]]
    assert vector_param_lengths(conn) == [OTHER_DIM]


def test_hybrid_search_refuses_a_768_embedder_at_the_default_dimension_before_embedding_or_sql() -> None:
    conn, embedder = no_sql(), RecordingEmbedder(OTHER_DIM)
    with pytest.raises(ValueError) as info:
        hybrid_search(conn, embedder, QUERY)
    message = str(info.value)
    assert re.search(rf"\b{OTHER_DIM}\b", message) and re.search(rf"\b{EMBEDDING_DIM}\b", message), message
    assert f"makes {OTHER_DIM}-dimensional vectors" in message
    assert f"embedding_dim is {EMBEDDING_DIM}" in message
    assert embedder.calls == []
    assert conn.executed == []


def test_hybrid_search_refuses_a_default_dim_embedder_when_embedding_dim_is_768_before_embedding_or_sql() -> None:
    conn, embedder = no_sql(), RecordingEmbedder(EMBEDDING_DIM)
    with pytest.raises(ValueError) as info:
        hybrid_search(conn, embedder, QUERY, embedding_dim=OTHER_DIM)
    message = str(info.value)
    assert f"makes {EMBEDDING_DIM}-dimensional vectors" in message, message
    assert f"embedding_dim is {OTHER_DIM}" in message, message
    assert embedder.calls == []
    assert conn.executed == []


def test_hybrid_search_dim_check_precedes_the_query_path_too() -> None:
    conn, embedder = no_sql(), QueryPathEmbedder(OTHER_DIM)
    with pytest.raises(ValueError, match="768-dimensional"):
        hybrid_search(conn, embedder, QUERY)
    assert embedder.query_calls == [] and embedder.calls == []
    assert conn.executed == []


def test_hybrid_search_refuses_an_embedder_without_a_dim() -> None:
    conn, embedder = no_sql(), NoDimEmbedder()
    with pytest.raises(ValueError, match="None-dimensional"):
        hybrid_search(conn, embedder, QUERY)
    assert embedder.calls == 0
    assert conn.executed == []


def test_hybrid_search_refuses_an_embedder_whose_vectors_disagree_with_its_dim() -> None:
    """dim says 768, vectors come out 1024: the length check after embedding still refuses, before SQL."""
    conn, embedder = no_sql(), RecordingEmbedder(OTHER_DIM, length=EMBEDDING_DIM)
    with pytest.raises(ValueError, match=f"query_embedding must have {OTHER_DIM} values, got {EMBEDDING_DIM}"):
        hybrid_search(conn, embedder, QUERY, embedding_dim=OTHER_DIM)
    assert embedder.calls == [[QUERY]]
    assert conn.executed == []


@pytest.mark.parametrize("bad", BAD_DIMS, ids=repr)
def test_hybrid_search_refuses_an_embedding_dim_that_is_not_a_positive_int(bad: Any) -> None:
    # A dim-1 embedder: `1 != True` is False, so only the bool refusal stops embedding_dim=True here.
    conn, embedder = no_sql(), RecordingEmbedder(1)
    with pytest.raises(ValueError, match="embedding_dim must be a positive integer"):
        hybrid_search(conn, embedder, QUERY, embedding_dim=bad)
    assert embedder.calls == []
    assert conn.executed == []


def test_hybrid_search_default_still_works_at_the_configured_dimension() -> None:
    conn, embedder = answering(), RecordingEmbedder(EMBEDDING_DIM)
    assert {c.chunk_id for c in hybrid_search(conn, embedder, QUERY)} == {1, 2}
    assert vector_param_lengths(conn) == [EMBEDDING_DIM]


# ====================================================================================== the vector_search tool


def run_tool(embedder: Any, settings: Settings | None) -> tuple[Any, FakeConnectionFactory, RetrievalSession]:
    factory = FakeConnectionFactory(search_responder(vector_rows=[make_row(1)], keyword_rows=[make_row(2)]))
    session = RetrievalSession()
    registry = ToolRegistry()
    registry.register(make_vector_search_tool(factory, embedder, session, settings=settings))
    return registry.execute("vector_search", {"query": QUERY}, CTX), factory, session


def test_the_tool_uses_settings_embedding_dim_768_end_to_end() -> None:
    result, factory, session = run_tool(RecordingEmbedder(OTHER_DIM), Settings(embedding_dim=OTHER_DIM))
    assert result.ok, result.content
    assert {item["chunk_id"] for item in result.data} == {1, 2}
    assert {c.chunk_id for c in session.all()} == {1, 2}
    assert vector_param_lengths(factory.connections[0]) == [OTHER_DIM]


def test_the_tool_refuses_a_768_embedder_with_default_settings_before_sql() -> None:
    embedder = RecordingEmbedder(OTHER_DIM)
    result, factory, session = run_tool(embedder, Settings())
    assert not result.ok
    assert str(OTHER_DIM) in result.content and str(EMBEDDING_DIM) in result.content, result.content
    assert embedder.calls == []
    assert all(conn.executed == [] for conn in factory.connections)
    assert session.all() == []


def test_the_tool_refuses_a_default_dim_embedder_when_settings_say_768_before_sql() -> None:
    embedder = RecordingEmbedder(EMBEDDING_DIM)
    result, factory, session = run_tool(embedder, Settings(embedding_dim=OTHER_DIM))
    assert not result.ok
    assert f"makes {EMBEDDING_DIM}-dimensional vectors" in result.content, result.content
    assert f"embedding_dim is {OTHER_DIM}" in result.content, result.content
    assert embedder.calls == []
    assert all(conn.executed == [] for conn in factory.connections)
    assert session.all() == []


def test_the_tool_without_settings_still_uses_the_configured_dimension() -> None:
    result, factory, _ = run_tool(RecordingEmbedder(EMBEDDING_DIM), None)
    assert result.ok, result.content
    assert vector_param_lengths(factory.connections[0]) == [EMBEDDING_DIM]
    refused, _, _ = run_tool(RecordingEmbedder(OTHER_DIM), None)
    assert not refused.ok and "768" in refused.content


# ====================================================================================== insert_chunks


def drafts(n: int = 2) -> list[ChunkDraft]:
    return [ChunkDraft(chunk_index=i, section="abstract", text=f"Chunk {i} text.", token_count=3) for i in range(n)]


def ids_responder(sql: str, params: Any) -> list[dict[str, Any]]:
    return [{"id": 11}] if sql.strip().startswith("INSERT INTO chunks") else []


@pytest.mark.parametrize("dim", [1, 8, OTHER_DIM, EMBEDDING_DIM])
def test_insert_chunks_accepts_exactly_embedding_dim(dim: int) -> None:
    conn = FakeConnection(ids_responder)
    ids = insert_chunks(conn, 5, drafts(), [[0.0] * dim, [0.0] * dim], [[], []], embedding_dim=dim)
    assert ids == [11, 11]
    assert [len(params["embedding"].to_list()) for _, params in conn.executed] == [dim, dim]


@pytest.mark.parametrize("dim", [8, OTHER_DIM, EMBEDDING_DIM])
@pytest.mark.parametrize("delta", [-1, 1])
def test_insert_chunks_refuses_one_off_with_the_unchanged_message(dim: int, delta: int) -> None:
    conn = FakeConnection(execute_error=SQL_FORBIDDEN)
    n = dim + delta
    with pytest.raises(ValueError, match=f"^an embedding has {n} values, expected {dim}$"):
        insert_chunks(conn, 5, drafts(), [[0.0] * dim, [0.0] * n], [[], []], embedding_dim=dim)
    assert conn.executed == []  # checked for every embedding before the first INSERT


def test_insert_chunks_default_is_still_the_configured_dimension() -> None:
    ok = FakeConnection(ids_responder)
    insert_chunks(ok, 5, drafts(1), [[0.0] * EMBEDDING_DIM], [[]])
    refused = FakeConnection(execute_error=SQL_FORBIDDEN)
    with pytest.raises(ValueError, match=f"^an embedding has 8 values, expected {EMBEDDING_DIM}$"):
        insert_chunks(refused, 5, drafts(1), [[0.0] * 8], [[]])
    assert refused.executed == []


@pytest.mark.parametrize("bad", BAD_DIMS, ids=repr)
def test_insert_chunks_refuses_an_embedding_dim_that_is_not_a_positive_int(bad: Any) -> None:
    conn = FakeConnection(execute_error=SQL_FORBIDDEN)
    with pytest.raises(ValueError, match="embedding_dim must be a positive integer"):
        insert_chunks(conn, 5, drafts(1), [[0.5]], [[]], embedding_dim=bad)
    assert conn.executed == []


def test_insert_chunks_embedding_dim_is_keyword_only() -> None:
    with pytest.raises(TypeError):
        insert_chunks(FakeConnection(ids_responder), 5, drafts(1), [[0.0] * 8], [[]], 8)  # type: ignore[misc]


# ====================================================================================== ingest pipeline


ABSTRACT = "LRRK2 levels were elevated in patient cerebrospinal fluid samples."


def ingest_with(embedder: Any, store: FakeStore | None = None) -> tuple[Any, FakeStore]:
    store = store if store is not None else FakeStore()
    service = FakeNCBI(search_ids=["40000001"], articles=pubmed_set(paper("40000001", abstract=ABSTRACT)))
    client = NCBIClient(
        "tester@example.org", transport=httpx.MockTransport(service), min_interval_s=0.0,
        sleep=lambda seconds: None, clock=lambda: 0.0, rng=lambda: 0.5,
    )
    try:
        report = ingest_query(FakeConnection(store), client, embedder, '("LRRK2"[Title/Abstract])', max_results=1)
    finally:
        client.close()
    return report, store


def test_the_pipeline_stores_dim_8_embeddings_from_a_dim_8_embedder() -> None:
    """Non-vacuous: before 18.46 insert_chunks compared against 1024 and this paper failed."""
    report, store = ingest_with(CountingEmbedder(dim=8))
    assert report.failures == []
    assert report.new_documents == 1 and report.chunks == 1
    assert [len(c["embedding"].to_list()) for c in store.chunks] == [8]


def test_the_pipeline_passes_embedder_dim_to_insert_chunks(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[Any] = []
    real = pipeline_module.insert_chunks

    def spy(*args: Any, **kwargs: Any) -> Any:
        seen.append(kwargs.get("embedding_dim"))
        return real(*args, **kwargs)

    monkeypatch.setattr(pipeline_module, "insert_chunks", spy)
    ingest_with(CountingEmbedder(dim=8))
    assert seen == [8]


@pytest.mark.parametrize("length,dim", [(8, EMBEDDING_DIM), (EMBEDDING_DIM, 8), (9, 8)])
def test_the_pipeline_still_refuses_vectors_that_disagree_with_embedder_dim(length: int, dim: int) -> None:
    report, store = ingest_with(BadLengthEmbedder(length=length, dim=dim))
    assert report.new_documents == 0 and store.chunks == []
    assert len(report.failures) == 1
    assert f"an embedding has {length} values, expected {dim}" in report.failures[0]


# ====================================================================================== _chunk_embedding_column_dim


class FakeCursor:
    def __init__(self, row: Any) -> None:
        self.row = row
        self.sql: list[str] = []

    def execute(self, sql: str, params: Any = None) -> None:
        self.sql.append(sql)

    def fetchone(self) -> Any:
        return self.row


@pytest.mark.parametrize(
    "row,expected",
    [
        ({"t": "vector(1024)"}, 1024),
        ({"t": "vector(768)"}, 768),
        (("vector(1536)",), 1536),  # a tuple row (no dict_row factory)
        ({"t": "vector"}, None),     # undimensioned column
        (None, None),                # no such column
        ({"t": None}, None),
        ({"t": ""}, None),
        ({"t": "integer"}, None),
        ({"t": "halfvec(1024)"}, None),
        ({"t": "vector(1024) "}, None),
        ({"t": " vector(1024)"}, None),
        ({"t": "vector(-5)"}, None),
        ({"t": "vector(1024)[]"}, None),
        ({"t": "vector(abc)"}, None),
    ],
    ids=repr,
)
def test_chunk_embedding_column_dim_parses_only_vector_n(row: Any, expected: int | None) -> None:
    cur = FakeCursor(row)
    assert cli._chunk_embedding_column_dim(cur) == expected
    assert len(cur.sql) == 1 and "pg_attribute" in cur.sql[0] and "'chunks'::regclass" in cur.sql[0]
    assert "attname = 'embedding'" in cur.sql[0]


@pytest.mark.db
def test_chunk_embedding_column_dim_on_the_real_test_database_matches_config(migrated_dsn: str) -> None:
    from bioagents.db import connect

    conn = connect(dsn=migrated_dsn)
    try:
        with conn.cursor() as cur:
            assert cli._chunk_embedding_column_dim(cur) == EMBEDDING_DIM
    finally:
        conn.rollback()
        conn.close()


# ====================================================================================== cmd_doctor


def shipped_migrations() -> list[str]:
    from bioagents.db.migrate import DEFAULT_MIGRATIONS_DIR

    return sorted(p.stem for p in Path(DEFAULT_MIGRATIONS_DIR).glob("*.sql"))


class DoctorCursor:
    def __init__(self, column_type: str | None) -> None:
        self.column_type = column_type
        self._rows: list[dict[str, Any]] = []

    def __enter__(self) -> DoctorCursor:
        return self

    def __exit__(self, *exc: object) -> None:
        return None

    def execute(self, sql: str, params: Any = None) -> None:
        if "version()" in sql:
            self._rows = [{"v": "PostgreSQL 16 (fake)"}]
        elif "schema_migrations" in sql:
            self._rows = [{"version": v} for v in shipped_migrations()]
        elif "pg_attribute" in sql:
            self._rows = [{"t": self.column_type}]
        elif "count(*)" in sql:
            self._rows = [{"n": 0}]
        else:
            raise AssertionError(f"unexpected doctor SQL: {sql}")

    def fetchone(self) -> dict[str, Any] | None:
        return self._rows[0] if self._rows else None

    def fetchall(self) -> list[dict[str, Any]]:
        return list(self._rows)


class DoctorConn:
    def __init__(self, column_type: str | None) -> None:
        self.column_type = column_type

    def __enter__(self) -> DoctorConn:
        return self

    def __exit__(self, *exc: object) -> None:
        return None

    def cursor(self) -> DoctorCursor:
        return DoctorCursor(self.column_type)


class OpenAILikeEmbedder:
    """Has `dim` and `embed` only, like OpenAIEmbedder: no `embed_documents`, no `max_tokens`."""

    def __init__(self, dim: int, length: int | None = None) -> None:
        self.dim = dim
        self._inner = FakeEmbedder(dim if length is None else length)
        self.calls = 0

    def embed(self, texts: list[str]) -> list[list[float]]:
        self.calls += 1
        return self._inner.embed(texts)


class EmbedDocumentsTrap(OpenAILikeEmbedder):
    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        raise AssertionError("doctor called embed_documents")


def run_doctor(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str], *,
               setting: int = EMBEDDING_DIM, column: str | None = f"vector({EMBEDDING_DIM})",
               embedder: Any = None) -> tuple[int, dict[str, str], str]:
    import bioagents.db.connection as connection

    embedder = embedder if embedder is not None else OpenAILikeEmbedder(setting)
    monkeypatch.setattr(connection, "connect", lambda *a, **k: DoctorConn(column))
    monkeypatch.setattr(cli, "_embedder", lambda settings: embedder)
    vina = tmp_path / "vina"
    vina.write_text("not a real binary")
    settings = Settings(
        ncbi_email="doctor-tests@example.invalid", vina_binary=vina, embedding_dim=setting,
        anthropic_api_key="not-a-real-key",  # presence only; obviously fake
    )
    deps = cli.Deps(settings=settings, cache_dir=tmp_path / "cache", work_dir=tmp_path / "work")
    args = cli.build_parser().parse_args(["doctor"])
    code = args.func(args, deps)
    out = capsys.readouterr().out
    status: dict[str, str] = {}
    for line in out.splitlines():
        match = re.match(r"^\s*\[(ok|XX)\] (.+?)\s{2,}", line + "  ")
        if match:
            status[match.group(2).strip()] = match.group(1)
    return code, status, out


def test_doctor_all_matching_is_ok_and_exits_zero(monkeypatch, tmp_path, capsys) -> None:
    code, status, out = run_doctor(monkeypatch, tmp_path, capsys)
    assert status["embedding column"] == "ok", out
    assert status["embedder dim"] == "ok", out
    assert status["embed"] == "ok", out
    assert f"chunks.embedding is vector({EMBEDDING_DIM}), EMBEDDING_DIM is {EMBEDDING_DIM}" in out
    assert "must match" not in out
    assert code == 0, out


def test_doctor_768_setting_768_embedder_on_a_default_dimension_column(monkeypatch, tmp_path, capsys) -> None:
    code, status, out = run_doctor(monkeypatch, tmp_path, capsys, setting=OTHER_DIM)
    assert status["embedding column"] == "XX", out
    assert f"chunks.embedding is vector({EMBEDDING_DIM}), EMBEDDING_DIM is {OTHER_DIM}" in out
    assert "they must match (`reembed --yes`" in out  # the command that moves the column and re-embeds
    assert status["embedder dim"] == "ok" and status["embed"] == "ok", out
    assert code != 0


def test_doctor_768_column_with_the_default_setting(monkeypatch, tmp_path, capsys) -> None:
    code, status, out = run_doctor(monkeypatch, tmp_path, capsys, column=f"vector({OTHER_DIM})")
    assert status["embedding column"] == "XX", out
    assert f"chunks.embedding is vector({OTHER_DIM}), EMBEDDING_DIM is {EMBEDDING_DIM}" in out
    assert code != 0


@pytest.mark.parametrize("column", ["vector", None, "text"])
def test_doctor_an_undimensioned_or_unexpected_column_fails(monkeypatch, tmp_path, capsys, column) -> None:
    code, status, out = run_doctor(monkeypatch, tmp_path, capsys, column=column)
    assert status["embedding column"] == "XX", out
    assert "vector(None)" in out
    assert code != 0


def test_doctor_embedder_dim_mismatch(monkeypatch, tmp_path, capsys) -> None:
    code, status, out = run_doctor(monkeypatch, tmp_path, capsys, embedder=OpenAILikeEmbedder(OTHER_DIM))
    assert status["embedding column"] == "ok", out
    assert status["embedder dim"] == "XX", out
    assert f"embedder.dim {OTHER_DIM}, EMBEDDING_DIM {EMBEDDING_DIM}; they must match" in out
    assert status["embed"] == "XX", out
    assert f"{OTHER_DIM} dims, expected EMBEDDING_DIM {EMBEDDING_DIM}" in out
    assert code != 0


def test_doctor_embedder_whose_vectors_disagree_with_its_dim(monkeypatch, tmp_path, capsys) -> None:
    code, status, out = run_doctor(monkeypatch, tmp_path, capsys,
                                   embedder=OpenAILikeEmbedder(EMBEDDING_DIM, length=OTHER_DIM))
    assert status["embedder dim"] == "ok", out
    assert status["embed"] == "XX", out
    assert code != 0


def test_doctor_uses_embed_not_embed_documents(monkeypatch, tmp_path, capsys) -> None:
    embedder = OpenAILikeEmbedder(EMBEDDING_DIM)
    assert not hasattr(embedder, "embed_documents")
    code, status, out = run_doctor(monkeypatch, tmp_path, capsys, embedder=embedder)
    assert embedder.calls == 1
    assert "AttributeError" not in out
    assert status["embed"] == "ok" and code == 0, out

    trap = EmbedDocumentsTrap(EMBEDDING_DIM)
    code, status, out = run_doctor(monkeypatch, tmp_path, capsys, embedder=trap)
    assert status["embed"] == "ok" and code == 0, out


def test_doctor_embedder_without_dim_fails_the_dim_line(monkeypatch, tmp_path, capsys) -> None:
    code, status, out = run_doctor(monkeypatch, tmp_path, capsys, embedder=NoDimEmbedder())
    assert status["embedder dim"] == "XX", out
    assert "embedder.dim None" in out
    assert code != 0
