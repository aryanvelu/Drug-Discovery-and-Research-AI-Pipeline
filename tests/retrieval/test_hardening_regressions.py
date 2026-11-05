"""Regression tests for the citation-guard and vector-search hardening (CONTRACT section 9.1)."""
from __future__ import annotations

import os
from pathlib import Path

import pytest
from pgvector import Vector
from psycopg.conninfo import make_conninfo

from bioagents.config import EMBEDDING_DIM, load_settings
from bioagents.retrieval.embedder import FakeEmbedder
from bioagents.retrieval.guard import check_cited_ids, normalize_text, verify_quote
from bioagents.retrieval.search import vector_search

REPO_ROOT = Path(__file__).resolve().parents[2]


# ------------------------------------------------------------------------- word boundaries

def test_significant_does_not_verify_against_insignificant() -> None:
    result = verify_quote("significant", "The effect was insignificant.")
    assert not result.ok
    assert result.reason == "not_found"


def test_significant_verifies_inside_a_phrase() -> None:
    assert verify_quote("significant", "We saw a significant effect.").ok


def test_prefix_and_suffix_inside_words_are_rejected() -> None:
    assert not verify_quote("effect", "side effects were noted").ok  # ends mid-word
    assert not verify_quote("ffect", "the effect was large").ok  # starts mid-word


def test_quote_ending_in_punctuation_only_checks_the_start() -> None:
    assert verify_quote("significant.", "It was significant. Then more.").ok
    assert not verify_quote("significant.", "It was insignificant.").ok
    # The character after a trailing "." is not checked, because "." is not a letter or digit.
    assert verify_quote("significant.", "It was significant.Then more.").ok


def test_quote_starting_with_non_alphanumeric_only_checks_the_end() -> None:
    assert verify_quote("(p < 0.05)", "differences (p < 0.05) remained").ok
    assert verify_quote("(p < 0.05)", "differences x(p < 0.05) remained").ok  # "(" start: before is not checked
    assert not verify_quote("(p < 0.05", "differences (p < 0.055) remained").ok  # a digit follows the last "5"


def test_second_occurrence_that_is_boundary_valid_is_accepted() -> None:
    chunk = "It was insignificant at first, but significant later."
    assert verify_quote("significant", chunk).ok


def test_all_occurrences_invalid_is_rejected() -> None:
    assert not verify_quote("significant", "insignificant and insignificantly so").ok


def test_unstripped_quote_is_still_tried() -> None:
    chunk = 'He said "a" and "b" were equal.'
    assert verify_quote('"a" and "b"', chunk).ok


def test_check_order_is_unchanged() -> None:
    assert verify_quote("   ", "text").reason == "empty"
    assert verify_quote("a b", "a b c", max_words=1).reason == "too_long"
    assert verify_quote("a ... b", "a ... b").reason == "ellipsis"
    assert verify_quote("zzz", "text").reason == "not_found"


# ------------------------------------------------------------------ superscripts and primes

def test_normalize_makes_super_and_subscripts_explicit() -> None:
    assert normalize_text("10²") == "10^2"
    assert normalize_text("10⁻⁶") == "10^-6"
    assert normalize_text("H₂O") == "H_2O"
    assert normalize_text("Aβ₄₂") == "Aβ_42"


def test_superscript_quote_does_not_verify_against_plain_digits_and_vice_versa() -> None:
    assert not verify_quote("10²", "the value was 102 here").ok
    assert not verify_quote("102", "the value was 10² here").ok


def test_superscript_quote_verifies_against_itself() -> None:
    assert verify_quote("10²", "the value was 10² here").ok
    assert verify_quote("10⁻⁶ M", "at 10⁻⁶ M the effect vanished").ok


def test_subscript_quote_does_not_verify_against_plain_digits() -> None:
    assert not verify_quote("Aβ₄₂", "levels of Aβ42 rose").ok
    assert verify_quote("Aβ₄₂", "levels of Aβ₄₂ rose").ok


def test_prime_marks_map_to_straight_quotes() -> None:
    assert normalize_text("5′ UTR") == "5' UTR"
    assert normalize_text("5″") == '5"'
    assert verify_quote("5' UTR", "variants in the 5′ UTR of the gene").ok
    assert verify_quote("5′ UTR", "variants in the 5' UTR of the gene").ok


def test_other_normalisation_is_unchanged() -> None:
    assert normalize_text("  “a”  ‘b’\n c  ") == "\"a\" 'b' c"
    assert normalize_text("a–b −1") == "a–b −1"  # dashes and minus signs untouched


# ------------------------------------------------------------------------- check_cited_ids

def test_check_cited_ids_all_valid() -> None:
    result = check_cited_ids([1, 2], [1, 2, 3])
    assert result.ok and result.missing == [] and result.invalid == []


def test_check_cited_ids_missing_valid_ints() -> None:
    result = check_cited_ids([5, 1, 5], [1])
    assert not result.ok
    assert result.missing == [5]
    assert result.invalid == []


def test_check_cited_ids_duplicates_are_fine() -> None:
    assert check_cited_ids([1, 1, 2], [1, 2]).ok


def test_check_cited_ids_empty_is_not_ok() -> None:
    result = check_cited_ids([], [1, 2])
    assert not result.ok and result.missing == [] and result.invalid == []


@pytest.mark.parametrize("bad", [True, False, None, "7", 7.0, [7]])
def test_check_cited_ids_never_raises_and_lists_invalid(bad: object) -> None:
    result = check_cited_ids([bad], [1, 7, True])
    assert not result.ok
    assert result.invalid == [repr(bad)]
    assert result.missing == []


def test_check_cited_ids_mixed_valid_and_invalid() -> None:
    result = check_cited_ids([1, True, None, "7", 9], [1, 2])
    assert not result.ok
    assert result.invalid == ["True", "None", "'7'"]
    assert result.missing == [9]


def test_check_cited_ids_invalid_makes_ok_false_even_if_ints_are_retrieved() -> None:
    assert not check_cited_ids([1, None], [1]).ok


def test_check_cited_ids_accepts_a_generator() -> None:
    assert check_cited_ids((i for i in [1, 2]), iter([1, 2])).ok


# --------------------------------------------------------------------------- HNSW setting

class _RecordingCursor:
    def __init__(self, log: list[str]) -> None:
        self._log = log

    def __enter__(self) -> _RecordingCursor:
        return self

    def __exit__(self, *exc: object) -> None:
        return None

    def execute(self, sql: str, params: object = None) -> None:
        self._log.append(sql)

    def fetchall(self) -> list[dict[str, object]]:
        return []


class _RecordingConnection:
    def __init__(self) -> None:
        self.statements: list[str] = []
        self.events: list[str] = []

    def cursor(self) -> _RecordingCursor:
        return _RecordingCursor(self.statements)

    def commit(self) -> None:
        self.events.append("commit")

    def rollback(self) -> None:
        self.events.append("rollback")


def test_vector_search_sets_iterative_scan_before_the_select_without_ending_the_transaction() -> None:
    conn = _RecordingConnection()
    vector_search(conn, [0.0] * EMBEDDING_DIM, k=3)  # type: ignore[arg-type]
    assert len(conn.statements) == 2
    assert conn.statements[0] == "SELECT set_config('hnsw.iterative_scan', 'relaxed_order', true)"
    assert conn.statements[1].lstrip().startswith("SELECT")
    assert conn.events == []


@pytest.mark.db
@pytest.mark.skipif(os.environ.get("RUN_DB_TESTS") != "1", reason="set RUN_DB_TESTS=1 to run Postgres tests")
def test_filtered_vector_search_returns_k_hits_with_the_hnsw_index() -> None:
    from bioagents.db import apply_migrations, connect

    settings = load_settings(REPO_ROOT / ".env")
    conn = connect(dsn=make_conninfo(settings.dsn(), dbname="bioagents_test"))
    try:
        apply_migrations(conn)  # idempotent; commits
        embedder = FakeEmbedder()
        texts = [f"temporary regression chunk number {i}" for i in range(30)]
        vectors = embedder.embed(texts)
        doc_id = conn.execute(
            "INSERT INTO documents (source, pmid, title, pub_year) VALUES ('pubmed', %s, 'hnsw regression', 2024) "
            "RETURNING id",
            (f"hnsw-regression-{os.getpid()}",),
        ).fetchone()["id"]
        tagged: set[int] = set()
        for i, (text, vec) in enumerate(zip(texts, vectors, strict=True)):
            genes = ["HGNC:1"] if i in (7, 15, 23) else []
            chunk_id = conn.execute(
                "INSERT INTO chunks (document_id, chunk_index, section, text, evidence_tier, gene_ids, embedding) "
                "VALUES (%s, %s, 'abstract', %s, 'literature', %s, %s) RETURNING id",
                (doc_id, i, text, genes, Vector(vec)),
            ).fetchone()["id"]
            if genes:
                tagged.add(chunk_id)
        # A tiny ef_search makes the index scan return few candidates, so only the iterative scan can fill k.
        conn.execute("SELECT set_config('hnsw.ef_search', '1', true)")
        query = embedder.embed(["a query unrelated to every chunk"])[0]
        hits = vector_search(conn, query, k=3, gene_id="HGNC:1", min_year=2020)
        assert len(hits) == 3
        assert {h.chunk_id for h in hits} == tagged
    finally:
        conn.rollback()  # drops the uncommitted temp rows (the document cascades to its chunks)
        conn.close()
