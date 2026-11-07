"""Fixes from the code review of piece 0.6 (all protect rule 5: an answer may use only what was retrieved).

1. vector_search timeout 300 s and a self-imposed deadline: nothing is recorded after the model was told the tool failed.
2. Tool output stays within 19,000 characters; only the chunks actually in the output are recorded.
3. Relevance floor `min_score` for the vector leg ("nothing relevant found" can happen).
4. Citation guard: word joiners, punctuation-only quotes, invisible format characters, non-iterable `cited`.
5. get_chunk returns literature chunks only.
6. The session also tracks document IDs; `check_cited_documents`.
7. Retry-After above policy.max_delay_s is not waited for (embedder; the NCBI client is in tests/literature).

Tests marked `db` need the local Postgres and are skipped unless RUN_DB_TESTS=1.
"""
from __future__ import annotations

import json
import threading
from datetime import date
from typing import Any

import pytest
from pydantic_core import to_json

from bioagents.config import DEFAULT_RETRIEVAL_MIN_SCORE, EMBEDDING_DIM, Settings
from bioagents.llm.errors import LLMRateLimitError, LLMServerError
from bioagents.llm.retry import RetryPolicy
from bioagents.retrieval import (
    IdCheck,
    check_cited_documents,
    check_cited_ids,
    hybrid_search,
    vector_search,
)
from bioagents.retrieval.embedder import FakeEmbedder
from bioagents.retrieval.guard import QuoteCheck, normalize_text, verify_quote
from bioagents.retrieval.session import RetrievalSession
from bioagents.retrieval.tools import (
    MAX_OUTPUT_CHARS,
    make_document_metadata_tool,
    make_get_chunk_tool,
    make_vector_search_tool,
)
from bioagents.tools import ToolContext, ToolRegistry
from tests.retrieval.helpers import FakeConnection, FakeConnectionFactory, make_chunk, make_row, search_responder
from tests.retrieval.test_embedder import make_embedder, status_error, timeout_error

CTX = ToolContext(run_id="review-fixes")
EMBEDDING = [0.01] * EMBEDDING_DIM  # the configured dimension, never a literal
METADATA_KEYS = {"document_id", "title", "authors", "journal", "pub_year", "pub_date", "doi", "pmid", "pmcid", "license", "url"}


class FakeClock:
    """An injectable monotonic clock that only moves when a test (or a fake embedder) moves it."""

    def __init__(self, now: float = 1000.0) -> None:
        self.now = now

    def __call__(self) -> float:
        return self.now


class ClockEmbedder:
    """Embeds like FakeEmbedder; can advance a FakeClock and/or wait on a gate while 'embedding'."""

    dim = EMBEDDING_DIM

    def __init__(self, clock: FakeClock | None = None, advance_s: float = 0.0, gate: threading.Event | None = None) -> None:
        self._clock = clock
        self._advance_s = advance_s
        self._gate = gate
        self.entered = threading.Event()
        self._inner = FakeEmbedder()

    def embed(self, texts: list[str]) -> list[list[float]]:
        self.entered.set()
        if self._gate is not None:
            assert self._gate.wait(10), "the test never opened the gate"
        if self._clock is not None:
            self._clock.now += self._advance_s
        return self._inner.embed(texts)


def search_registry(
    vector_rows: list[dict[str, Any]] | None = None,
    keyword_rows: list[dict[str, Any]] | None = None,
    *,
    embedder: Any = None,
    session: RetrievalSession | None = None,
    **tool_kwargs: Any,
) -> tuple[ToolRegistry, RetrievalSession]:
    session = session if session is not None else RetrievalSession()
    factory = FakeConnectionFactory(search_responder(vector_rows=vector_rows, keyword_rows=keyword_rows))
    registry = ToolRegistry()
    registry.register(make_vector_search_tool(factory, embedder or FakeEmbedder(), session, **tool_kwargs))
    return registry, session


def chunk_registry(rows: list[dict[str, Any]], **tool_kwargs: Any) -> tuple[ToolRegistry, RetrievalSession, FakeConnectionFactory]:
    factory = FakeConnectionFactory(search_responder(single_rows=rows))
    session = RetrievalSession()
    registry = ToolRegistry()
    registry.register(make_get_chunk_tool(factory, session, **tool_kwargs))
    return registry, session, factory


def metadata_registry(rows: list[dict[str, Any]], session: RetrievalSession | None, **tool_kwargs: Any) -> ToolRegistry:
    factory = FakeConnectionFactory(search_responder(single_rows=rows))
    registry = ToolRegistry()
    registry.register(make_document_metadata_tool(factory, session, **tool_kwargs))
    return registry


def metadata_row(**overrides: Any) -> dict[str, Any]:
    row: dict[str, Any] = {
        "document_id": 12, "title": "TREM2 variants", "authors": [{"family": "Smith", "given": "A"}],
        "journal": "Nature Neuroscience", "pub_year": 2023, "pub_date": date(2023, 5, 17), "doi": "10.1038/x",
        "pmid": "36000001", "pmcid": "PMC999", "license": "CC BY", "url": "https://example.org/p",
    }
    row.update(overrides)
    return row


# =========================================================================== 1. timeout and deadline

class TestToolTimeoutAndDeadline:
    def test_vector_search_timeout_is_300_seconds(self) -> None:
        # The embedder alone can take ~250 s in the worst case; 120 s abandoned the thread while it kept running.
        registry, _ = search_registry()
        assert registry.get("vector_search").timeout_s == 300.0  # type: ignore[union-attr]

    def test_a_search_finishing_in_time_is_recorded(self) -> None:
        clock = FakeClock()
        registry, session = search_registry([make_row(1)], embedder=ClockEmbedder(clock, advance_s=297.0), monotonic=clock)
        result = registry.execute("vector_search", {"query": "x"}, CTX)  # deadline is 300 - 2 = 298 s after the start
        assert result.ok and session.retrieved_ids == frozenset({1})

    def test_a_search_past_its_deadline_records_nothing_and_fails(self) -> None:
        clock = FakeClock()
        registry, session = search_registry([make_row(1)], embedder=ClockEmbedder(clock, advance_s=299.0), monotonic=clock)
        result = registry.execute("vector_search", {"query": "x"}, CTX)
        assert not result.ok and result.error_kind == "exception" and "TimeoutError" in result.content
        assert result.data is None
        assert session.retrieved_ids == frozenset() and session.retrieved_document_ids == frozenset()

    def test_the_deadline_is_exactly_the_timeout_minus_two_seconds(self) -> None:
        for advance, ok in ((297.99, True), (298.0, False)):
            clock = FakeClock()
            registry, session = search_registry([make_row(1)], embedder=ClockEmbedder(clock, advance_s=advance), monotonic=clock)
            assert registry.execute("vector_search", {"query": "x"}, CTX).ok is ok
            assert bool(session.retrieved_ids) is ok

    def test_an_abandoned_thread_that_finishes_late_cannot_record(self) -> None:
        # The real failure: the registry gives up on the tool (the model is told it failed), the thread keeps running,
        # finishes later and used to record chunks the model never saw.
        clock = FakeClock()
        gate = threading.Event()
        embedder = ClockEmbedder(clock, gate=gate)
        session = RetrievalSession()
        factory = FakeConnectionFactory(search_responder(vector_rows=[make_row(1)]))
        tool = make_vector_search_tool(factory, embedder, session, monotonic=clock).model_copy(update={"timeout_s": 0.2})
        registry2 = ToolRegistry()
        registry2.register(tool)

        result = registry2.execute("vector_search", {"query": "x"}, CTX)
        assert not result.ok and result.error_kind == "timeout"
        clock.now += 400.0  # the worker is still blocked inside the embedder; now it wakes up far too late
        gate.set()
        for thread in threading.enumerate():
            if thread.name == "tool-vector_search":
                thread.join(10)
        assert session.retrieved_ids == frozenset()

    def test_get_chunk_past_its_deadline_records_nothing(self) -> None:
        clock = FakeClock()

        class SlowFactory(FakeConnectionFactory):
            def __call__(self) -> Any:
                clock.now += 29.0  # a slow database: the 30 s tool budget minus the 2 s margin is gone
                return super().__call__()

        factory = SlowFactory(search_responder(single_rows=[make_row(5)]))
        session = RetrievalSession()
        registry = ToolRegistry()
        registry.register(make_get_chunk_tool(factory, session, monotonic=clock))
        result = registry.execute("get_chunk", {"chunk_id": 5}, CTX)
        assert not result.ok and "TimeoutError" in result.content
        assert session.retrieved_ids == frozenset() and session.retrieved_document_ids == frozenset()

    def test_get_chunk_within_its_deadline_records(self) -> None:
        clock = FakeClock()
        registry, session, _ = chunk_registry([make_row(5)], monotonic=clock)
        assert registry.execute("get_chunk", {"chunk_id": 5}, CTX).ok
        assert session.retrieved_ids == frozenset({5})

    def test_metadata_past_its_deadline_records_no_document(self) -> None:
        clock = FakeClock()

        class SlowFactory(FakeConnectionFactory):
            def __call__(self) -> Any:
                clock.now += 29.0
                return super().__call__()

        session = RetrievalSession()
        registry = ToolRegistry()
        registry.register(make_document_metadata_tool(SlowFactory(search_responder(single_rows=[metadata_row()])), session, monotonic=clock))
        result = registry.execute("get_document_metadata", {"document_id": 12}, CTX)
        assert not result.ok and "TimeoutError" in result.content
        assert session.retrieved_document_ids == frozenset()

    def test_all_tool_timeouts_leave_room_for_the_two_second_margin(self) -> None:
        factory = FakeConnectionFactory()
        for tool in (make_get_chunk_tool(factory, RetrievalSession()), make_document_metadata_tool(factory)):
            assert tool.timeout_s > 2.0


# =============================================================================== 2. output budget

class TestOutputBudget:
    def test_the_budget_is_19000_characters(self) -> None:
        assert MAX_OUTPUT_CHARS == 19_000

    def test_ten_large_chunks_return_the_best_prefix_that_fits_and_record_only_it(self) -> None:
        rows = [make_row(i, text="z" * 5000, score=1 - i / 100) for i in range(1, 11)]
        registry, session = search_registry(rows)
        result = registry.execute("vector_search", {"query": "x", "k": 10}, CTX)
        assert result.ok
        ids = [item["chunk_id"] for item in result.data]
        assert ids == list(range(1, len(ids) + 1)) and 0 < len(ids) < 10  # a prefix, best first
        assert len(result.content) <= MAX_OUTPUT_CHARS
        assert json.loads(result.content) == result.data  # valid JSON: the registry did not cut it
        assert session.retrieved_ids == frozenset(ids)
        # Maximal: one more chunk would have gone over the budget.
        next_item = {**result.data[-1], "chunk_id": len(ids) + 1}
        assert len(to_json([*result.data, next_item]).decode()) > MAX_OUTPUT_CHARS
        assert all(len(item["text"]) == 2000 for item in result.data)  # the per-chunk cap is unchanged

    def test_the_budget_counts_json_escaping_not_raw_characters(self) -> None:
        rows = [make_row(i, text='"' * 1900, score=1 - i / 100) for i in range(1, 11)]  # each quote becomes 2 characters
        registry, session = search_registry(rows)
        result = registry.execute("vector_search", {"query": "x", "k": 10}, CTX)
        assert result.ok and 0 < len(result.data) < 10
        assert len(result.content) <= MAX_OUTPUT_CHARS and json.loads(result.content) == result.data
        assert session.retrieved_ids == frozenset(item["chunk_id"] for item in result.data)

    def test_small_results_are_all_returned_and_all_recorded(self) -> None:
        rows = [make_row(i, score=1 - i / 100) for i in range(1, 6)]
        registry, session = search_registry(rows)
        result = registry.execute("vector_search", {"query": "x"}, CTX)
        assert len(result.data) == 5 and session.retrieved_ids == frozenset(range(1, 6))

    def test_a_first_chunk_that_alone_is_too_large_is_an_error_not_an_empty_list(self) -> None:
        # [] would tell the model "nothing relevant was found", which is false.
        registry, session = search_registry([make_row(1, title="T" * 25_000)])
        result = registry.execute("vector_search", {"query": "x"}, CTX)
        assert not result.ok and "too large" in result.content and result.content != "[]"
        assert session.retrieved_ids == frozenset()

    def test_get_chunk_that_is_too_large_is_an_error_and_not_recorded(self) -> None:
        registry, session, _ = chunk_registry([make_row(5, title="T" * 25_000)])
        result = registry.execute("get_chunk", {"chunk_id": 5}, CTX)
        assert not result.ok and "too large" in result.content
        assert session.retrieved_ids == frozenset() and session.retrieved_document_ids == frozenset()

    def test_metadata_with_thousands_of_authors_is_trimmed_to_fit(self) -> None:
        authors = [{"family": f"Family{i}", "given": "Given"} for i in range(5000)]
        session = RetrievalSession()
        registry = metadata_registry([metadata_row(authors=authors)], session)
        result = registry.execute("get_document_metadata", {"document_id": 12}, CTX)
        assert result.ok and set(result.data) == METADATA_KEYS
        assert 0 < len(result.data["authors"]) < 5000 and result.data["authors"] == authors[: len(result.data["authors"])]
        assert len(result.content) <= MAX_OUTPUT_CHARS and json.loads(result.content) == result.data
        assert result.data["title"] == "TREM2 variants" and result.data["pub_year"] == 2023  # the facts are intact
        assert session.retrieved_document_ids == frozenset({12})

    def test_metadata_that_cannot_be_made_to_fit_is_an_error_and_not_recorded(self) -> None:
        session = RetrievalSession()
        registry = metadata_registry([metadata_row(title="T" * 25_000)], session)
        result = registry.execute("get_document_metadata", {"document_id": 12}, CTX)
        assert not result.ok and "too large" in result.content
        assert session.retrieved_document_ids == frozenset()

    def test_normal_metadata_is_not_touched(self) -> None:
        registry = metadata_registry([metadata_row()], RetrievalSession())
        result = registry.execute("get_document_metadata", {"document_id": 12}, CTX)
        assert result.data["authors"] == [{"family": "Smith", "given": "A"}]


# ============================================================================= 3. relevance floor

def rows_with_scores(*scores: float) -> list[dict[str, Any]]:
    return [make_row(i, score=s) for i, s in enumerate(scores, start=1)]


class TestSearchMinScore:
    def test_vector_search_drops_hits_below_the_floor(self) -> None:
        conn = FakeConnection(search_responder(vector_rows=rows_with_scores(0.9, 0.5, 0.49)))
        assert [c.chunk_id for c in vector_search(conn, EMBEDDING, k=5, min_score=0.5)] == [1, 2]  # 0.5 itself stays

    def test_without_min_score_nothing_is_dropped(self) -> None:
        conn = FakeConnection(search_responder(vector_rows=rows_with_scores(0.9, -0.4)))
        assert len(vector_search(conn, EMBEDDING, k=5)) == 2
        assert len(vector_search(conn, EMBEDDING, k=5, min_score=None)) == 2

    def test_nothing_passing_gives_an_empty_list(self) -> None:
        conn = FakeConnection(search_responder(vector_rows=rows_with_scores(0.1, 0.2)))
        assert vector_search(conn, EMBEDDING, k=5, min_score=0.3) == []

    def test_hybrid_floor_applies_to_the_vector_leg_only(self) -> None:
        vector_rows = rows_with_scores(0.9, 0.2)  # chunk 2 is below the floor
        keyword_rows = [make_row(10, score=0.001), make_row(2, score=0.001)]  # keyword hits ignore the floor
        conn = FakeConnection(search_responder(vector_rows=vector_rows, keyword_rows=keyword_rows))
        ids = {c.chunk_id for c in hybrid_search(conn, FakeEmbedder(), "q", k=5, min_score=0.5)}
        assert ids == {1, 10, 2}  # chunk 2 survives, but only through the keyword leg

    def test_hybrid_floor_removes_a_vector_only_hit(self) -> None:
        conn = FakeConnection(search_responder(vector_rows=rows_with_scores(0.9, 0.2), keyword_rows=[]))
        assert [c.chunk_id for c in hybrid_search(conn, FakeEmbedder(), "q", k=5, min_score=0.5)] == [1]

    def test_a_dropped_vector_hit_no_longer_adds_to_the_fused_score(self) -> None:
        both = [make_row(1, score=0.2)]
        conn = FakeConnection(search_responder(vector_rows=both, keyword_rows=[make_row(1, score=0.5)]))
        fused_all = hybrid_search(conn, FakeEmbedder(), "q", k=5)[0].score
        fused_floor = hybrid_search(conn, FakeEmbedder(), "q", k=5, min_score=0.5)[0].score
        assert fused_all == pytest.approx(2 / 61) and fused_floor == pytest.approx(1 / 61)

    def test_hybrid_without_min_score_is_unchanged(self) -> None:
        conn = FakeConnection(search_responder(vector_rows=rows_with_scores(0.01, -0.5)))
        assert len(hybrid_search(conn, FakeEmbedder(), "q", k=5)) == 2

    @pytest.mark.parametrize("bad", [True, False, 1.5, -1.01, float("nan"), float("inf"), "0.5", [0.5]])
    def test_bad_min_score_is_rejected_before_any_sql(self, bad: Any) -> None:
        conn = FakeConnection()
        with pytest.raises(ValueError, match="min_score"):
            vector_search(conn, EMBEDDING, k=5, min_score=bad)
        with pytest.raises(ValueError, match="min_score"):
            hybrid_search(conn, FakeEmbedder(), "q", k=5, min_score=bad)
        assert conn.executed == []

    @pytest.mark.parametrize("ok", [-1.0, 0, 0.0, 0.25, 1, 1.0])
    def test_boundary_min_scores_are_accepted(self, ok: float) -> None:
        conn = FakeConnection()
        assert vector_search(conn, EMBEDDING, k=5, min_score=ok) == []


class TestSettingsFloor:
    def test_default_is_0_68(self) -> None:
        # Contract 18.43 item 1: measured for BAAI/bge-large-en-v1.5 (was the 0.25 placeholder).
        assert Settings().retrieval_min_score == 0.68 == DEFAULT_RETRIEVAL_MIN_SCORE

    def test_it_can_be_set(self) -> None:
        assert Settings(retrieval_min_score=0.4).retrieval_min_score == 0.4


class TestToolMinScore:
    ROWS = rows_with_scores(0.9, 0.68, 0.6799, 0.1)

    def test_the_default_floor_is_applied(self) -> None:
        registry, session = search_registry(self.ROWS)
        result = registry.execute("vector_search", {"query": "x"}, CTX)
        assert [i["chunk_id"] for i in result.data] == [1, 2]  # 0.68 exactly stays, 0.6799 goes
        assert session.retrieved_ids == frozenset({1, 2})  # only what the model saw

    def test_the_floor_boundary_is_inclusive_at_exactly_0_68(self) -> None:
        registry, session = search_registry(rows_with_scores(0.68))
        result = registry.execute("vector_search", {"query": "x"}, CTX)
        assert [i["chunk_id"] for i in result.data] == [1] and session.retrieved_ids == frozenset({1})

    def test_a_hit_just_under_the_floor_is_dropped(self) -> None:
        registry, session = search_registry(rows_with_scores(0.6799))
        result = registry.execute("vector_search", {"query": "x"}, CTX)
        assert result.ok and result.data == [] and session.retrieved_ids == frozenset()

    def test_a_retrieval_settings_floor_of_0_68_matches_the_default(self) -> None:
        registry, _ = search_registry(self.ROWS, settings=Settings(retrieval_min_score=0.68))
        assert [i["chunk_id"] for i in registry.execute("vector_search", {"query": "x"}, CTX).data] == [1, 2]

    def test_nothing_relevant_returns_an_empty_list_and_records_nothing(self) -> None:
        registry, session = search_registry(rows_with_scores(0.1, 0.05))
        result = registry.execute("vector_search", {"query": "unrelated"}, CTX)
        assert result.ok and result.data == [] and result.content == "[]"
        assert session.retrieved_ids == frozenset() and session.retrieved_document_ids == frozenset()

    def test_keyword_hits_are_not_subject_to_the_floor(self) -> None:
        registry, session = search_registry(rows_with_scores(0.1), keyword_rows=[make_row(7, score=0.001)])
        result = registry.execute("vector_search", {"query": "x"}, CTX)
        assert [i["chunk_id"] for i in result.data] == [7] and session.retrieved_ids == frozenset({7})

    def test_the_min_score_argument_overrides_the_default(self) -> None:
        registry, _ = search_registry(self.ROWS, min_score=0.85)  # stricter than the 0.68 default
        assert [i["chunk_id"] for i in registry.execute("vector_search", {"query": "x"}, CTX).data] == [1]
        registry, _ = search_registry(self.ROWS, min_score=0.5)  # looser than the default: 0.6799 now kept
        assert [i["chunk_id"] for i in registry.execute("vector_search", {"query": "x"}, CTX).data] == [1, 2, 3]

    def test_minus_one_switches_the_floor_off(self) -> None:
        registry, _ = search_registry(self.ROWS, min_score=-1.0)
        assert len(registry.execute("vector_search", {"query": "x"}, CTX).data) == 4

    def test_the_floor_comes_from_settings_when_given(self) -> None:
        registry, _ = search_registry(self.ROWS, settings=Settings(retrieval_min_score=0.85))
        assert [i["chunk_id"] for i in registry.execute("vector_search", {"query": "x"}, CTX).data] == [1]

    def test_an_explicit_min_score_beats_settings(self) -> None:
        registry, _ = search_registry(self.ROWS, min_score=0.0, settings=Settings(retrieval_min_score=0.85))
        assert len(registry.execute("vector_search", {"query": "x"}, CTX).data) == 4

    def test_a_bad_floor_is_reported_as_a_tool_error_not_a_crash(self) -> None:
        registry, session = search_registry(self.ROWS, min_score=5.0)
        result = registry.execute("vector_search", {"query": "x"}, CTX)
        assert not result.ok and "min_score" in result.content and session.retrieved_ids == frozenset()

    def test_the_model_cannot_set_the_floor(self) -> None:
        registry, _ = search_registry(self.ROWS)
        result = registry.execute("vector_search", {"query": "x", "min_score": -1.0}, CTX)
        assert not result.ok and result.error_kind == "invalid_arguments"

    def test_the_description_says_an_empty_list_means_nothing_relevant(self) -> None:
        registry, _ = search_registry()
        spec = next(s for s in registry.specs() if s.name == "vector_search")
        assert "empty list means nothing relevant was found" in spec.description


# ============================================================================== 4. citation guard

class TestWordJoinerBoundaries:
    @pytest.mark.parametrize(
        "quote, chunk",
        [
            ("significant", "The effect was non-significant."),
            ("5 mg", "a dose of 0.5 mg daily"),
            ("5 mg", "a dose of 0,5 mg daily"),
            ("can", "the cells can't divide"),
            ("can", "the cells can’t divide"),  # typographic apostrophe
            ("and", "and/or both"),
            ("or", "and/or both"),
            ("1", "a total of 1,234 cells"),
            ("tau", "tau-positive neurons"),
            ("positive", "tau-positive neurons"),
            ("tau", "the tau.protein fraction"),
            ("protein", "tau/protein ratio"),
        ],
    )
    def test_a_joiner_followed_by_a_letter_or_digit_means_a_partial_word(self, quote: str, chunk: str) -> None:
        result = verify_quote(quote, chunk)
        assert not result.ok and result.reason == "not_found"

    @pytest.mark.parametrize(
        "quote, chunk",
        [
            ("significant", "The effect was significant."),
            ("significant", "The effect was significant, but small."),
            ("significant", "The effect was (significant)."),
            ("5 mg", "a dose of 5 mg, then 10 mg"),
            ("can", "the cells can. Then they"),
            ("tau", "tau, which is"),
            ("tau", "tau - which is"),
            ("tau", "tau-"),
            ("-tau", "a -tau signal"),
            ("significant", "significant"),
            ("non-significant", "The effect was non-significant."),
            ("0.5 mg", "a dose of 0.5 mg daily"),
            ("can't", "the cells can't divide"),
            ("1,234", "a total of 1,234 cells"),
            ("and/or", "and/or both"),
        ],
    )
    def test_a_joiner_with_a_space_or_the_text_edge_behind_it_is_a_boundary(self, quote: str, chunk: str) -> None:
        assert verify_quote(quote, chunk).ok

    def test_a_later_valid_occurrence_still_verifies(self) -> None:
        assert verify_quote("significant", "non-significant, then significant").ok

    def test_the_first_character_of_the_text_never_reads_the_last_one(self) -> None:
        # Index -1 would wrap around: a chunk that ends in a letter must not block a match at index 0.
        assert verify_quote("tau", "tau and tau").ok
        assert verify_quote("tau", "tau x-tau").ok
        assert verify_quote("tau", "tau x.tau").ok

    def test_a_quote_edge_that_is_not_alphanumeric_is_not_checked(self) -> None:
        assert verify_quote("(p < 0.05)", "was reduced (p < 0.05) after").ok
        assert verify_quote("-significant", "non-significant").ok  # starts with "-": only the end is checked


class TestNoText:
    @pytest.mark.parametrize("quote", ["-", "---", "()", "%", "< >", "!?", "$", "—", "−", '"-"', "'()'", "/ /"])
    def test_punctuation_only_quotes_fail(self, quote: str) -> None:
        chunk = "A chunk with (many) marks - like % and < > and !? and $ and — and − and / / signs."
        result = verify_quote(quote, chunk)
        assert not result.ok and result.reason == "no_text"

    def test_the_reason_is_part_of_the_result_type(self) -> None:
        assert QuoteCheck(ok=False, reason="no_text", word_count=1).reason == "no_text"

    def test_word_count_is_reported(self) -> None:
        assert verify_quote("- -", "x - - y").word_count == 2

    def test_a_quote_with_a_single_digit_is_text(self) -> None:
        assert verify_quote("5", "n = 5 mice").ok

    def test_existing_reasons_keep_their_priority(self) -> None:
        assert verify_quote("   ", "x").reason == "empty"
        assert verify_quote("...", "x").reason == "ellipsis"
        assert verify_quote("…", "x").reason == "ellipsis"
        assert verify_quote(" ".join(["-"] * 41), "x").reason == "too_long"
        assert verify_quote("​", "x").reason == "empty"  # only an invisible character

    def test_wrapping_marks_do_not_count_as_text(self) -> None:
        assert verify_quote('""', "x").reason == "empty"
        assert verify_quote('"-"', "a - b").reason == "no_text"


class TestInvisibleCharacters:
    @pytest.mark.parametrize("invisible", ["​", "‌", "‍", "­", "﻿", "‎", "‏", "⁠"])
    def test_normalize_text_removes_them(self, invisible: str) -> None:
        assert normalize_text(f"in{invisible}significant") == "insignificant"
        assert normalize_text(f"{invisible}x{invisible}") == "x"

    def test_a_soft_hyphen_cannot_make_significant_match_insignificant(self) -> None:
        chunk = "The difference was in­significant here."
        assert normalize_text(chunk) == "The difference was insignificant here."
        assert verify_quote("significant", chunk).reason == "not_found"
        assert verify_quote("insignificant", chunk).ok
        assert verify_quote("in­significant", "an insignificant change").ok

    def test_an_invisible_character_cannot_split_a_word_into_a_match(self) -> None:
        assert verify_quote("signif​icant", "a significant result").ok  # the same word once the character is gone
        assert verify_quote("signif​icant", "a insignificant result").reason == "not_found"

    def test_an_invisible_character_does_not_join_words(self) -> None:
        # Removed, not replaced by a space: "a​b" is "ab". A real space stays a space.
        assert normalize_text("a​b") == "ab" and normalize_text("a ​ b") == "a b"

    def test_ordinary_text_is_untouched(self) -> None:
        text = "Plain ASCII, with “curly” quotes and α-synuclein, 5′ UTR."
        assert normalize_text(text) == normalize_text(normalize_text(text))
        assert "α-synuclein" in normalize_text(text)

    def test_is_idempotent_with_invisible_characters(self) -> None:
        text = "x​ y­⁠ z"
        assert normalize_text(normalize_text(text)) == normalize_text(text)


class _Exploding:
    def __iter__(self) -> Any:
        raise RuntimeError("boom")


def _explode() -> Any:
    yield 1
    raise RuntimeError("boom")


class TestCheckCitedIdsNeverRaises:
    @pytest.mark.parametrize("cited", [None, 5, 5.0, True, object(), _Exploding()], ids=["None", "int", "float", "bool", "object", "exploding"])
    def test_a_non_iterable_cited_is_not_ok_and_reported_by_repr(self, cited: Any) -> None:
        result = check_cited_ids(cited, {1, 2})
        assert isinstance(result, IdCheck) and not result.ok and result.missing == []
        assert result.invalid == [repr(cited)]

    def test_a_generator_that_fails_midway_is_not_ok(self) -> None:
        result = check_cited_ids(_explode(), {1})
        assert not result.ok and len(result.invalid) == 1

    def test_the_documented_semantics_are_unchanged(self) -> None:
        assert check_cited_ids([1, 2], {1, 2, 3}).ok
        assert check_cited_ids([], {1}).ok is False
        assert check_cited_ids([2, 9, 9, 4], {1, 2}).missing == [4, 9]
        assert check_cited_ids([True, "1", None, 1.0], {1}).invalid == ["True", "'1'", "None", "1.0"]
        assert check_cited_ids((i for i in [1, 2]), [1, 2]).ok  # generators are fine

    @pytest.mark.parametrize("retrieved", [None, 5])
    def test_a_non_iterable_retrieved_means_nothing_was_retrieved(self, retrieved: Any) -> None:
        result = check_cited_ids([1], retrieved)
        assert not result.ok and result.missing == [1]

    def test_a_string_is_a_sequence_of_invalid_items(self) -> None:
        result = check_cited_ids("12", {1, 2})
        assert not result.ok and result.invalid == ["'1'", "'2'"]


class TestCheckCitedDocuments:
    def test_same_semantics_for_document_ids(self) -> None:
        assert check_cited_documents([10, 11], {10, 11, 12}).ok
        result = check_cited_documents([10, 99], {10})
        assert not result.ok and result.missing == [99] and result.invalid == []

    def test_empty_bool_and_other_types_are_invalid(self) -> None:
        assert not check_cited_documents([], {1}).ok
        assert check_cited_documents([True, "3", None], {1, 3}).invalid == ["True", "'3'", "None"]

    @pytest.mark.parametrize("cited", [None, 7, object()])
    def test_never_raises(self, cited: Any) -> None:
        result = check_cited_documents(cited, {7})
        assert not result.ok and result.invalid == [repr(cited)]

    def test_works_with_the_session(self) -> None:
        session = RetrievalSession()
        session.record_document(12)
        assert check_cited_documents([12], session.retrieved_document_ids).ok
        assert not check_cited_documents([13], session.retrieved_document_ids).ok

    def test_chunk_ids_and_document_ids_are_checked_separately(self) -> None:
        session = RetrievalSession()
        session.record([make_chunk(5, document_id=50)])
        assert check_cited_ids([5], session.retrieved_ids).ok and not check_cited_ids([50], session.retrieved_ids).ok
        assert check_cited_documents([50], session.retrieved_document_ids).ok
        assert not check_cited_documents([5], session.retrieved_document_ids).ok


# ============================================================================= 5. get_chunk tier

class TestGetChunkLiteratureOnly:
    def test_the_sql_restricts_to_the_literature_tier(self) -> None:
        registry, _, factory = chunk_registry([make_row(5)])
        registry.execute("get_chunk", {"chunk_id": 5}, CTX)
        sql, params = factory.connections[0].executed[0]
        assert "evidence_tier = 'literature'" in sql and params == {"chunk_id": 5}

    def test_another_tier_behaves_as_not_found(self) -> None:
        # The database filters by tier, so a prediction comes back as "no row": same error as an unknown ID.
        registry, session, _ = chunk_registry([])
        result = registry.execute("get_chunk", {"chunk_id": 5}, CTX)
        assert not result.ok and "chunk not found" in result.content
        assert session.retrieved_ids == frozenset() and session.retrieved_document_ids == frozenset()

    def test_a_literature_chunk_is_still_returned_and_recorded(self) -> None:
        registry, session, _ = chunk_registry([make_row(5, evidence_tier="literature")])
        result = registry.execute("get_chunk", {"chunk_id": 5}, CTX)
        assert result.ok and result.data["evidence_tier"] == "literature" and session.retrieved_ids == frozenset({5})


# ======================================================================== 6. document tracking

class TestSessionDocuments:
    def test_a_new_session_has_seen_no_documents(self) -> None:
        assert RetrievalSession().retrieved_document_ids == frozenset()

    def test_record_adds_the_document_ids_of_the_chunks(self) -> None:
        session = RetrievalSession()
        session.record([make_chunk(1, document_id=10), make_chunk(2, document_id=10), make_chunk(3, document_id=11)])
        assert session.retrieved_document_ids == frozenset({10, 11})

    def test_record_document_adds_one_id(self) -> None:
        session = RetrievalSession()
        session.record_document(7)
        session.record_document(7)
        assert session.retrieved_document_ids == frozenset({7}) and session.retrieved_ids == frozenset()

    def test_the_property_is_a_frozenset_copy(self) -> None:
        session = RetrievalSession()
        session.record_document(7)
        seen = session.retrieved_document_ids
        assert isinstance(seen, frozenset)
        session.record_document(8)
        assert seen == frozenset({7})

    def test_it_is_safe_to_use_from_many_threads(self) -> None:
        session = RetrievalSession()

        def work(base: int) -> None:
            for i in range(200):
                session.record_document(base + i)
                session.record([make_chunk(base + i, document_id=base + i)])

        threads = [threading.Thread(target=work, args=(n * 1000,)) for n in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        assert len(session.retrieved_document_ids) == 800 and len(session.retrieved_ids) == 800


class TestToolsRecordDocuments:
    def test_vector_search_records_the_documents_of_the_returned_chunks(self) -> None:
        registry, session = search_registry([make_row(1, document_id=10), make_row(2, document_id=11)])
        registry.execute("vector_search", {"query": "x"}, CTX)
        assert session.retrieved_document_ids == frozenset({10, 11})

    def test_documents_of_chunks_that_were_cut_or_filtered_are_not_recorded(self) -> None:
        rows = [make_row(i, document_id=100 + i, text="z" * 5000, score=1 - i / 100) for i in range(1, 11)]
        registry, session = search_registry(rows + [make_row(50, document_id=150, score=0.01)])
        result = registry.execute("vector_search", {"query": "x", "k": 10}, CTX)
        shown = {item["chunk_id"] for item in result.data}
        assert session.retrieved_document_ids == frozenset(100 + c for c in shown)
        assert 150 not in session.retrieved_document_ids

    def test_get_chunk_records_the_document(self) -> None:
        registry, session, _ = chunk_registry([make_row(5, document_id=55)])
        registry.execute("get_chunk", {"chunk_id": 5}, CTX)
        assert session.retrieved_document_ids == frozenset({55})

    def test_the_metadata_tool_records_the_document_when_found(self) -> None:
        session = RetrievalSession()
        registry = metadata_registry([metadata_row(document_id=12)], session)
        assert registry.execute("get_document_metadata", {"document_id": 12}, CTX).ok
        assert session.retrieved_document_ids == frozenset({12}) and session.retrieved_ids == frozenset()

    def test_the_metadata_tool_also_records_when_looked_up_by_pmid(self) -> None:
        session = RetrievalSession()
        registry = metadata_registry([metadata_row(document_id=13, pmid="36000002")], session)
        assert registry.execute("get_document_metadata", {"pmid": "36000002"}, CTX).ok
        assert session.retrieved_document_ids == frozenset({13})

    def test_the_metadata_tool_records_nothing_when_not_found(self) -> None:
        session = RetrievalSession()
        registry = metadata_registry([], session)
        result = registry.execute("get_document_metadata", {"document_id": 12}, CTX)
        assert not result.ok and "document not found" in result.content
        assert session.retrieved_document_ids == frozenset()

    def test_the_metadata_tool_works_without_a_session(self) -> None:
        registry = metadata_registry([metadata_row()], None)
        assert registry.execute("get_document_metadata", {"document_id": 12}, CTX).ok

    def test_the_session_argument_is_optional_and_positional(self) -> None:
        factory = FakeConnectionFactory()
        make_document_metadata_tool(factory)
        make_document_metadata_tool(factory, RetrievalSession())
        make_document_metadata_tool(factory, session=RetrievalSession())


# =============================================================================== 7. embedder retry cap

class TestEmbedderRetryAfterCap:
    def test_retry_after_above_the_cap_is_raised_at_once(self) -> None:
        sleeps: list[float] = []
        embedder, client = make_embedder([status_error(429, headers={"retry-after": "31"})], sleeps=sleeps)  # cap is 30 s
        with pytest.raises(LLMRateLimitError) as info:
            embedder.embed(["x"])
        assert info.value.retry_after_s == 31.0 and sleeps == [] and len(client.calls) == 1

    def test_retry_after_at_the_cap_is_honoured(self) -> None:
        sleeps: list[float] = []
        embedder, client = make_embedder([status_error(429, headers={"retry-after": "30"})], sleeps=sleeps)
        embedder.embed(["x"])
        assert sleeps == [30.0] and len(client.calls) == 2

    def test_a_server_error_with_a_huge_retry_after_is_raised_at_once(self) -> None:
        sleeps: list[float] = []
        embedder, client = make_embedder([status_error(503, headers={"retry-after": "3600"})], sleeps=sleeps)
        with pytest.raises(LLMServerError):
            embedder.embed(["x"])
        assert sleeps == [] and len(client.calls) == 1

    def test_the_cap_is_the_policy_max_delay(self) -> None:
        policy = RetryPolicy(max_attempts=4, base_delay_s=0.5, max_delay_s=5.0, jitter=0.0)
        sleeps: list[float] = []
        embedder, client = make_embedder(
            [status_error(429, headers={"retry-after": "5"}), status_error(429, headers={"retry-after": "6"})],
            sleeps=sleeps, retry=policy,
        )
        with pytest.raises(LLMRateLimitError):
            embedder.embed(["x"])
        assert sleeps == [5.0] and len(client.calls) == 2

    def test_a_big_retry_after_on_a_later_attempt_stops_there(self) -> None:
        sleeps: list[float] = []
        embedder, client = make_embedder([timeout_error(), status_error(429, headers={"retry-after": "100"})], sleeps=sleeps)
        with pytest.raises(LLMRateLimitError):
            embedder.embed(["x"])
        assert sleeps == [1.0] and len(client.calls) == 2

    @pytest.mark.parametrize("header", ["inf", "nan", "-5", "-0.5"])
    def test_non_finite_or_negative_retry_after_is_ignored(self, header: str) -> None:
        sleeps: list[float] = []
        embedder, client = make_embedder([status_error(429, headers={"retry-after": header})], sleeps=sleeps)
        embedder.embed(["x"])
        assert sleeps == [1.0] and len(client.calls) == 2

    def test_a_later_batch_is_not_attempted_after_giving_up(self) -> None:
        embedder, client = make_embedder([status_error(429, headers={"retry-after": "99"})], batch_size=1)
        with pytest.raises(LLMRateLimitError):
            embedder.embed(["a", "b"])
        assert len(client.calls) == 1


# ======================================================================================= db tests

@pytest.fixture
def conn_factory(migrated_dsn: str):  # noqa: ANN201 - a plain callable returning a new connection per call
    from bioagents.db import connect

    return lambda: connect(dsn=migrated_dsn)


@pytest.mark.db
def test_db_get_chunk_hides_other_evidence_tiers(seeder, conn_factory) -> None:
    doc = seeder.add_document()
    literature = seeder.add_chunk(doc, 0, "published microglia result")
    prediction = seeder.add_chunk(doc, 1, "predicted structure of the protein", tier="computational_prediction")
    database = seeder.add_chunk(doc, 2, "curated database entry about microglia", tier="database")
    session = RetrievalSession()
    registry = ToolRegistry()
    registry.register(make_get_chunk_tool(conn_factory, session))

    assert registry.execute("get_chunk", {"chunk_id": literature}, CTX).ok
    for hidden in (prediction, database):
        result = registry.execute("get_chunk", {"chunk_id": hidden}, CTX)
        assert not result.ok and "chunk not found" in result.content
    assert session.retrieved_ids == frozenset({literature})


@pytest.mark.db
def test_db_vector_search_default_floor_drops_unrelated_chunks(seeder, conn_factory) -> None:
    doc = seeder.add_document()
    match = seeder.add_chunk(doc, 0, "TREM2 R47H impairs microglial phagocytosis")
    seeder.add_chunk(doc, 1, "dopamine D2 receptor signalling in the striatum")  # random vector: similarity near 0
    session = RetrievalSession()
    registry = ToolRegistry()
    registry.register(make_vector_search_tool(conn_factory, FakeEmbedder(), session))

    found = registry.execute("vector_search", {"query": "TREM2 R47H impairs microglial phagocytosis", "k": 10, "gene_id": seeder.gene}, CTX)
    assert found.ok and [i["chunk_id"] for i in found.data] == [match]
    assert session.retrieved_ids == frozenset({match})

    nothing = registry.execute("vector_search", {"query": "zzqx unrelated words", "k": 10, "gene_id": seeder.gene}, CTX)
    assert nothing.ok and nothing.data == [] and nothing.content == "[]"
    assert session.retrieved_ids == frozenset({match})  # the empty search recorded nothing


@pytest.mark.db
def test_db_search_functions_apply_min_score(seeder, db_conn) -> None:
    doc = seeder.add_document()
    text = "TREM2 R47H impairs microglial phagocytosis"
    match = seeder.add_chunk(doc, 0, text)
    other = seeder.add_chunk(doc, 1, "dopamine D2 receptor signalling in the striatum")
    query = seeder.vector(text)

    everything = vector_search(db_conn, query, k=10, gene_id=seeder.gene)
    assert {c.chunk_id for c in everything} == {match, other}
    floored = vector_search(db_conn, query, k=10, gene_id=seeder.gene, min_score=0.9)
    assert [c.chunk_id for c in floored] == [match] and floored[0].score == pytest.approx(1.0, abs=1e-6)
    assert vector_search(db_conn, seeder.vector("something else entirely"), k=10, gene_id=seeder.gene, min_score=0.9) == []

    hybrid = hybrid_search(db_conn, FakeEmbedder(), text, k=10, gene_id=seeder.gene, min_score=0.9)
    assert [c.chunk_id for c in hybrid] == [match]


@pytest.mark.db
def test_db_metadata_tool_records_the_document(seeder, conn_factory) -> None:
    doc = seeder.add_document(title="Metadata paper", pub_year=2022)
    session = RetrievalSession()
    registry = ToolRegistry()
    registry.register(make_document_metadata_tool(conn_factory, session))
    assert registry.execute("get_document_metadata", {"document_id": doc}, CTX).ok
    assert registry.execute("get_document_metadata", {"document_id": doc + 10_000_000}, CTX).ok is False
    assert session.retrieved_document_ids == frozenset({doc})
