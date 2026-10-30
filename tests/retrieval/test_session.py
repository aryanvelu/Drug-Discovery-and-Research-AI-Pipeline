"""RetrievalSession: the record of what a run actually retrieved (the source of truth for rule 5)."""
from __future__ import annotations

import threading
from collections.abc import Iterator

import pytest

from bioagents.retrieval.guard import check_cited_ids
from bioagents.retrieval.session import RetrievalSession
from tests.retrieval.helpers import make_chunk


class TestBasics:
    def test_new_session_is_empty(self) -> None:
        session = RetrievalSession()
        assert session.retrieved_ids == frozenset()
        assert session.all() == []
        assert session.get(1) is None

    def test_record_then_read_back(self) -> None:
        session = RetrievalSession()
        a, b = make_chunk(1), make_chunk(2)
        session.record([a, b])
        assert session.retrieved_ids == frozenset({1, 2})
        assert session.get(1) == a
        assert session.get(2) == b
        assert session.all() == [a, b]

    def test_all_is_in_first_retrieved_order_not_id_order(self) -> None:
        session = RetrievalSession()
        session.record([make_chunk(30), make_chunk(10)])
        session.record([make_chunk(20)])
        assert [c.chunk_id for c in session.all()] == [30, 10, 20]

    def test_recording_in_several_calls_accumulates(self) -> None:
        session = RetrievalSession()
        session.record([make_chunk(1)])
        session.record([make_chunk(2)])
        session.record([])
        assert session.retrieved_ids == frozenset({1, 2})

    def test_recording_nothing_is_fine(self) -> None:
        session = RetrievalSession()
        session.record([])
        session.record(iter(()))
        assert session.all() == []

    def test_record_accepts_any_iterable(self) -> None:
        session = RetrievalSession()
        session.record(make_chunk(i) for i in (3, 1, 2))
        session.record(tuple([make_chunk(9)]))
        assert [c.chunk_id for c in session.all()] == [3, 1, 2, 9]

    def test_get_unknown_id_returns_none(self) -> None:
        session = RetrievalSession()
        session.record([make_chunk(1)])
        for unknown in (0, 2, -1, 10**18):
            assert session.get(unknown) is None

    def test_full_text_is_kept_exactly(self) -> None:
        session = RetrievalSession()
        text = "TREM2 R47H " * 50_000  # about 550 KB
        session.record([make_chunk(1, text=text)])
        got = session.get(1)
        assert got is not None and got.text == text

    def test_retrieved_ids_can_feed_the_citation_guard(self) -> None:
        session = RetrievalSession()
        session.record([make_chunk(5), make_chunk(6)])
        assert check_cited_ids([5, 6], session.retrieved_ids).ok
        result = check_cited_ids([5, 7], session.retrieved_ids)
        assert not result.ok and result.missing == [7]


class TestDeduplication:
    def test_repeated_id_keeps_the_first_entry(self) -> None:
        session = RetrievalSession()
        first = make_chunk(1, text="first text", score=0.9)
        later = make_chunk(1, text="later text", score=0.1)
        session.record([first])
        session.record([later])
        got = session.get(1)
        assert got is not None and got.text == "first text" and got.score == 0.9
        assert len(session.all()) == 1

    def test_repeated_id_inside_one_call_keeps_the_first_entry(self) -> None:
        session = RetrievalSession()
        session.record([make_chunk(1, text="one"), make_chunk(1, text="two")])
        got = session.get(1)
        assert got is not None and got.text == "one"

    def test_repeated_id_keeps_its_original_position(self) -> None:
        session = RetrievalSession()
        session.record([make_chunk(1), make_chunk(2)])
        session.record([make_chunk(3), make_chunk(1, text="again")])
        assert [c.chunk_id for c in session.all()] == [1, 2, 3]

    def test_same_id_in_different_documents_is_still_one_chunk(self) -> None:
        session = RetrievalSession()
        session.record([make_chunk(1, document_id=10), make_chunk(1, document_id=20)])
        got = session.get(1)
        assert got is not None and got.document_id == 10


class TestCopies:
    def test_changing_the_original_after_record_does_not_change_the_record(self) -> None:
        session = RetrievalSession()
        chunk = make_chunk(1, text="as retrieved")
        session.record([chunk])
        chunk.text = "tampered"
        chunk.title = "tampered"
        got = session.get(1)
        assert got is not None and got.text == "as retrieved" and got.title == "Paper 1"

    def test_changing_a_chunk_returned_by_get_does_not_change_the_record(self) -> None:
        session = RetrievalSession()
        session.record([make_chunk(1, text="as retrieved")])
        got = session.get(1)
        assert got is not None
        got.text = "tampered"
        again = session.get(1)
        assert again is not None and again.text == "as retrieved"
        assert again is not got

    def test_changing_chunks_returned_by_all_does_not_change_the_record(self) -> None:
        session = RetrievalSession()
        session.record([make_chunk(1, text="as retrieved")])
        listing = session.all()
        listing[0].text = "tampered"
        listing.append(make_chunk(99))
        listing.clear()
        assert session.get(1) is not None and session.get(1).text == "as retrieved"  # type: ignore[union-attr]
        assert session.retrieved_ids == frozenset({1})

    def test_each_call_returns_fresh_objects(self) -> None:
        session = RetrievalSession()
        session.record([make_chunk(1)])
        assert session.all()[0] is not session.all()[0]
        assert session.get(1) is not session.get(1)

    def test_retrieved_ids_is_an_immutable_snapshot(self) -> None:
        session = RetrievalSession()
        session.record([make_chunk(1)])
        snapshot = session.retrieved_ids
        assert isinstance(snapshot, frozenset)
        session.record([make_chunk(2)])
        assert snapshot == frozenset({1})
        assert session.retrieved_ids == frozenset({1, 2})
        assert not hasattr(snapshot, "add")


class TestAtomicity:
    def test_a_failing_input_iterator_records_nothing(self) -> None:
        session = RetrievalSession()

        def broken() -> Iterator[object]:
            yield make_chunk(1)
            raise RuntimeError("stream broke")

        with pytest.raises(RuntimeError):
            session.record(broken())  # type: ignore[arg-type]
        assert session.retrieved_ids == frozenset()

    def test_a_non_chunk_item_records_nothing(self) -> None:
        session = RetrievalSession()
        with pytest.raises(AttributeError):
            session.record([make_chunk(1), "not a chunk"])  # type: ignore[list-item]
        assert session.retrieved_ids == frozenset()


class TestThreadSafety:
    def test_concurrent_records_lose_nothing(self) -> None:
        session = RetrievalSession()
        n_threads, per_thread = 16, 200
        barrier = threading.Barrier(n_threads)
        errors: list[BaseException] = []

        def worker(n: int) -> None:
            try:
                barrier.wait()
                for i in range(per_thread):
                    session.record([make_chunk(n * per_thread + i)])
            except BaseException as exc:  # pragma: no cover - only on failure
                errors.append(exc)

        threads = [threading.Thread(target=worker, args=(n,)) for n in range(n_threads)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(30)
        assert not errors
        assert session.retrieved_ids == frozenset(range(n_threads * per_thread))
        assert len(session.all()) == n_threads * per_thread

    def test_concurrent_duplicate_ids_keep_exactly_one_consistent_entry(self) -> None:
        session = RetrievalSession()
        n_threads, ids = 12, 150
        barrier = threading.Barrier(n_threads)

        def worker(n: int) -> None:
            barrier.wait()
            # Every thread records the same ids, each with its own text and section.
            session.record([make_chunk(i, text=f"writer-{n}-chunk-{i}", section=f"writer-{n}") for i in range(ids)])

        threads = [threading.Thread(target=worker, args=(n,)) for n in range(n_threads)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(30)
        chunks = session.all()
        assert sorted(c.chunk_id for c in chunks) == list(range(ids))  # no duplicates, nothing lost
        for chunk in chunks:
            writer = chunk.section.removeprefix("writer-")
            # The text and the section come from the same writer: the first entry was kept as a whole.
            assert chunk.text == f"writer-{writer}-chunk-{chunk.chunk_id}"
        # One record() call is atomic, so one writer won every id.
        assert len({c.section for c in chunks}) == 1

    def test_readers_see_consistent_snapshots_while_writers_write(self) -> None:
        session = RetrievalSession()
        stop = threading.Event()
        problems: list[str] = []

        def writer() -> None:
            for i in range(1, 2001):
                session.record([make_chunk(i)])
            stop.set()

        def reader() -> None:
            while not stop.is_set():
                listing = session.all()
                ids = [c.chunk_id for c in listing]
                if ids != list(range(1, len(ids) + 1)):  # first-retrieved order is insertion order here
                    problems.append("listing is not a prefix of the insertion order")
                    return
                snapshot = session.retrieved_ids
                if not snapshot >= set(ids):  # taken later, so can only be larger
                    problems.append("retrieved_ids lost ids that all() had already shown")
                    return
                if session.get(10**9) is not None:
                    problems.append("get returned a chunk that was never recorded")
                    return

        readers = [threading.Thread(target=reader) for _ in range(4)]
        w = threading.Thread(target=writer)
        for t in readers:
            t.start()
        w.start()
        w.join(60)
        for t in readers:
            t.join(60)
        assert not problems, problems
        assert len(session.all()) == 2000
