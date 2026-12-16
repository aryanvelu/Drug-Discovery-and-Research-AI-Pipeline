"""Search against REAL Postgres (database `bioagents_test`). Skipped unless RUN_DB_TESTS=1.

Every test creates its own documents and chunks (pmid "T06-<token>-n", gene IDs containing the token) through the
`seeder` fixture, restricts every search to those rows with the token gene, and deletes exactly those documents
afterwards. Nothing else in the database is read for assertions or modified.
"""
from __future__ import annotations

import math

import pytest

from bioagents.config import EMBEDDING_DIM
from bioagents.retrieval.embedder import FakeEmbedder
from bioagents.retrieval.search import hybrid_search, keyword_search, vector_search

pytestmark = pytest.mark.db


def unit_vector(cosine: float) -> list[float]:
    """A unit vector of the configured dimension whose cosine similarity with E0 is exactly `cosine`."""
    vec = [0.0] * EMBEDDING_DIM
    vec[0] = cosine
    vec[1] = math.sqrt(max(0.0, 1.0 - cosine * cosine))
    return vec


E0 = [1.0] + [0.0] * (EMBEDDING_DIM - 1)


def dot(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b, strict=True))


# =================================================================================== vector_search

def test_vector_search_orders_by_cosine_similarity_and_score_is_the_similarity(seeder, db_conn) -> None:
    doc = seeder.add_document()
    similarities = {0.9: "near", 0.5: "mid", 0.0: "orthogonal", -0.5: "opposite-ish", -1.0: "antipode"}
    ids = {}
    for i, (cos, label) in enumerate(similarities.items()):
        ids[label] = seeder.add_chunk(doc, i, f"chunk {label}", embedding=unit_vector(cos))
    hits = vector_search(db_conn, E0, k=10, gene_id=seeder.gene)
    assert [h.chunk_id for h in hits] == [ids["near"], ids["mid"], ids["orthogonal"], ids["opposite-ish"], ids["antipode"]]
    assert [h.score for h in hits] == pytest.approx([0.9, 0.5, 0.0, -0.5, -1.0], abs=1e-5)  # score = 1 - cosine distance
    assert all(-1.0 - 1e-6 <= h.score <= 1.0 + 1e-6 for h in hits)


def test_vector_search_exact_text_match_is_top_with_similarity_one(seeder, db_conn) -> None:
    texts = [
        "TREM2 R47H variant impairs microglial phagocytosis",
        "Tau P301L mice develop neurofibrillary tangles",
        "Amyloid beta 42 aggregation in the hippocampus",
        "Alpha-synuclein inclusions in dopaminergic neurons",
        "LRRK2 G2019S increases kinase activity",
    ]
    doc = seeder.add_document()
    ids = [seeder.add_chunk(doc, i, t) for i, t in enumerate(texts)]
    query = seeder.vector(texts[2])
    hits = vector_search(db_conn, query, k=5, gene_id=seeder.gene)
    assert hits[0].chunk_id == ids[2]
    assert hits[0].score == pytest.approx(1.0, abs=1e-4)
    by_id = dict(zip(ids, texts, strict=True))
    for hit in hits:
        assert hit.score == pytest.approx(dot(query, seeder.vector(by_id[hit.chunk_id])), abs=1e-4)
    assert [h.score for h in hits] == sorted((h.score for h in hits), reverse=True)


def test_vector_search_respects_k(seeder, db_conn) -> None:
    doc = seeder.add_document()
    for i in range(6):
        seeder.add_chunk(doc, i, f"chunk number {i}", embedding=unit_vector(0.9 - 0.1 * i))
    for k in (1, 2, 5, 6, 20):
        assert len(vector_search(db_conn, E0, k=k, gene_id=seeder.gene)) == min(k, 6)
    top2 = vector_search(db_conn, E0, k=2, gene_id=seeder.gene)
    assert [h.score for h in top2] == pytest.approx([0.9, 0.8], abs=1e-5)


def test_vector_search_results_carry_document_metadata(seeder, db_conn) -> None:
    doc = seeder.add_document(
        title="TREM2 R47H and microglial function", pub_year=2023, doi="10.1000/t06.metadata",
        journal="Journal of T06", pmcid=f"PMCT06{seeder.token}",
    )
    chunk_id = seeder.add_chunk(doc, 0, "The TREM2 R47H variant.", embedding=unit_vector(0.7), section="results")
    (hit,) = vector_search(db_conn, E0, gene_id=seeder.gene)
    assert hit.chunk_id == chunk_id and hit.document_id == doc
    assert hit.text == "The TREM2 R47H variant." and hit.section == "results" and hit.evidence_tier == "literature"
    assert hit.title == "TREM2 R47H and microglial function"
    assert hit.pmid is None and hit.pmcid == f"PMCT06{seeder.token}"  # seeder gives a PMID only when no PMCID is passed
    assert hit.doi == "10.1000/t06.metadata" and hit.pub_year == 2023 and hit.journal == "Journal of T06"


def test_missing_optional_metadata_comes_back_as_none(seeder, db_conn) -> None:
    doc = seeder.add_document(doi=None, journal=None)
    seeder.add_chunk(doc, 0, "bare chunk", embedding=unit_vector(0.5))
    (hit,) = vector_search(db_conn, E0, gene_id=seeder.gene)
    assert hit.doi is None and hit.journal is None and hit.pmcid is None


def test_evidence_tier_filter(seeder, db_conn) -> None:
    doc = seeder.add_document()
    lit = seeder.add_chunk(doc, 0, "published finding", tier="literature", embedding=unit_vector(0.9))
    dbase = seeder.add_chunk(doc, 1, "curated database entry", tier="database", embedding=unit_vector(0.8))
    pred = seeder.add_chunk(doc, 2, "AlphaFold-style prediction", tier="computational_prediction", embedding=unit_vector(0.7))
    ids = lambda **kw: {h.chunk_id for h in vector_search(db_conn, E0, k=20, gene_id=seeder.gene, **kw)}  # noqa: E731
    assert ids() == {lit}  # default: literature only; predictions are never retrieved as literature
    assert ids(evidence_tiers=("computational_prediction",)) == {pred}
    assert ids(evidence_tiers=("database",)) == {dbase}
    assert ids(evidence_tiers=("literature", "database")) == {lit, dbase}
    assert ids(evidence_tiers=("literature", "database", "computational_prediction")) == {lit, dbase, pred}
    assert ids(evidence_tiers=["literature", "literature"]) == {lit}
    tiers = {h.chunk_id: h.evidence_tier for h in vector_search(
        db_conn, E0, k=20, gene_id=seeder.gene, evidence_tiers=("literature", "database", "computational_prediction"))}
    assert tiers == {lit: "literature", dbase: "database", pred: "computational_prediction"}


def test_min_year_filter(seeder, db_conn) -> None:
    old = seeder.add_document(pub_year=2020)
    mid = seeder.add_document(pub_year=2022)
    new = seeder.add_document(pub_year=2025)
    c_old = seeder.add_chunk(old, 0, "from 2020", embedding=unit_vector(0.9))
    c_mid = seeder.add_chunk(mid, 0, "from 2022", embedding=unit_vector(0.8))
    c_new = seeder.add_chunk(new, 0, "from 2025", embedding=unit_vector(0.7))
    ids = lambda year: [h.chunk_id for h in vector_search(db_conn, E0, k=20, gene_id=seeder.gene, min_year=year)]  # noqa: E731
    assert ids(2020) == [c_old, c_mid, c_new]  # 2020 is included
    assert ids(2021) == [c_mid, c_new]
    assert ids(2022) == [c_mid, c_new]  # the boundary year is included
    assert ids(2025) == [c_new]
    assert ids(2026) == []
    assert [h.pub_year for h in vector_search(db_conn, E0, k=20, gene_id=seeder.gene)] == [2020, 2022, 2025]


def test_gene_filter(seeder, db_conn) -> None:
    doc = seeder.add_document()
    only_a = seeder.add_chunk(doc, 0, "about gene A", genes=[seeder.gene], embedding=unit_vector(0.9))
    both = seeder.add_chunk(doc, 1, "about genes A and B", genes=[seeder.gene, seeder.gene2], embedding=unit_vector(0.8))
    only_b = seeder.add_chunk(doc, 2, "about gene B", genes=[seeder.gene2], embedding=unit_vector(0.7))
    none = seeder.add_chunk(doc, 3, "no genes at all", genes=[], embedding=unit_vector(0.6))

    def ids(gene: str | None) -> set[int]:
        return {h.chunk_id for h in vector_search(db_conn, E0, k=20, gene_id=gene)
                if h.chunk_id in {only_a, both, only_b, none}}

    assert ids(seeder.gene) == {only_a, both}
    assert ids(seeder.gene2) == {both, only_b}
    assert ids(f"T06X{seeder.token}") == set()
    assert none not in ids(seeder.gene) | ids(seeder.gene2)


def test_gene_filter_matches_whole_gene_ids_only(seeder, db_conn) -> None:
    doc = seeder.add_document()
    seeder.add_chunk(doc, 0, "prefix gene", genes=[seeder.gene + "X"], embedding=unit_vector(0.9))
    assert vector_search(db_conn, E0, k=20, gene_id=seeder.gene) == []


def test_document_filter(seeder, db_conn) -> None:
    d1, d2 = seeder.add_document(), seeder.add_document()
    c1a = seeder.add_chunk(d1, 0, "doc one first", embedding=unit_vector(0.9))
    c1b = seeder.add_chunk(d1, 1, "doc one second", embedding=unit_vector(0.5))
    c2 = seeder.add_chunk(d2, 0, "doc two", embedding=unit_vector(0.95))
    assert [h.chunk_id for h in vector_search(db_conn, E0, k=20, gene_id=seeder.gene, document_id=d1)] == [c1a, c1b]
    assert [h.chunk_id for h in vector_search(db_conn, E0, k=20, gene_id=seeder.gene, document_id=d2)] == [c2]
    assert vector_search(db_conn, E0, k=20, gene_id=seeder.gene, document_id=max(d1, d2) + 10**6) == []
    assert {h.chunk_id for h in vector_search(db_conn, E0, k=20, gene_id=seeder.gene)} == {c1a, c1b, c2}


def test_filters_combine(seeder, db_conn) -> None:
    d_old = seeder.add_document(pub_year=2020)
    d_new = seeder.add_document(pub_year=2024)
    seeder.add_chunk(d_old, 0, "old literature", embedding=unit_vector(0.9))
    keep = seeder.add_chunk(d_new, 0, "new literature", embedding=unit_vector(0.8))
    seeder.add_chunk(d_new, 1, "new prediction", tier="computational_prediction", embedding=unit_vector(0.7))
    seeder.add_chunk(d_new, 2, "other gene", genes=[seeder.gene2], embedding=unit_vector(0.6))
    hits = vector_search(db_conn, E0, k=20, gene_id=seeder.gene, min_year=2023, document_id=d_new)
    assert [h.chunk_id for h in hits] == [keep]


def test_chunks_with_a_null_embedding_are_never_returned(seeder, db_conn) -> None:
    doc = seeder.add_document()
    with_vec = seeder.add_chunk(doc, 0, "has an embedding", embedding=unit_vector(0.1))
    seeder.add_chunk(doc, 1, "no embedding yet", embedding=None)
    seeder.add_chunk(doc, 2, "no embedding either", embedding=None)
    hits = vector_search(db_conn, E0, k=20, gene_id=seeder.gene)
    assert [h.chunk_id for h in hits] == [with_vec]


def test_no_matching_rows_gives_an_empty_list(seeder, db_conn) -> None:
    assert vector_search(db_conn, E0, k=5, gene_id=f"T06NONE{seeder.token}") == []


def test_vector_search_does_not_change_session_settings_for_later_statements(seeder, db_conn) -> None:
    # Compare with the value before the call, not a hard-coded default: pgvector 0.8 defaults to "off",
    # pgvector 1.0 to "strict_order" (CI pulls the latest image; contract 19.18).
    setting = "SELECT current_setting('hnsw.iterative_scan', true) AS v"
    before = db_conn.execute(setting).fetchone()["v"]
    db_conn.rollback()
    vector_search(db_conn, E0, k=1, gene_id=seeder.gene)
    # Commit, not rollback: Postgres undoes any set_config on rollback, so a rollback here would pass even
    # if the setting were session-wide. The search wrote nothing, so the commit changes no data.
    db_conn.commit()
    after = db_conn.execute(setting).fetchone()["v"]
    assert after != "relaxed_order"  # the value vector_search sets must not outlive its transaction
    assert after == before or (before in (None, "") and after in ("off", "strict_order"))


# ================================================================================== keyword_search

def _seed_keyword_corpus(seeder) -> dict[str, int]:
    doc = seeder.add_document()
    texts = {
        "three": "TREM2 TREM2 TREM2 R47H variant in microglia",
        "one": "TREM2 is expressed in microglia",
        "other": "APOE4 is the strongest genetic risk factor",
        "stem": "The variants were genotyped in all cohorts",
    }
    return {name: seeder.add_chunk(doc, i, text) for i, (name, text) in enumerate(texts.items())}


def test_keyword_search_finds_gene_symbols_and_ranks_with_ts_rank(seeder, db_conn) -> None:
    ids = _seed_keyword_corpus(seeder)
    hits = keyword_search(db_conn, "TREM2", k=10, gene_id=seeder.gene)
    assert [h.chunk_id for h in hits] == [ids["three"], ids["one"]]  # more mentions rank higher
    assert hits[0].score > hits[1].score > 0
    assert all(type(h.score) is float for h in hits)


def test_keyword_search_requires_all_terms(seeder, db_conn) -> None:
    ids = _seed_keyword_corpus(seeder)
    assert [h.chunk_id for h in keyword_search(db_conn, "TREM2 R47H", gene_id=seeder.gene)] == [ids["three"]]
    assert keyword_search(db_conn, "TREM2 APOE4", gene_id=seeder.gene) == []


def test_keyword_search_variant_symbol_and_stemming(seeder, db_conn) -> None:
    ids = _seed_keyword_corpus(seeder)
    assert [h.chunk_id for h in keyword_search(db_conn, "R47H", gene_id=seeder.gene)] == [ids["three"]]
    assert ids["stem"] in {h.chunk_id for h in keyword_search(db_conn, "variant", gene_id=seeder.gene)}  # variants -> variant
    assert ids["stem"] in {h.chunk_id for h in keyword_search(db_conn, "genotyping", gene_id=seeder.gene)}


def test_keyword_search_is_case_insensitive(seeder, db_conn) -> None:
    ids = _seed_keyword_corpus(seeder)
    assert {h.chunk_id for h in keyword_search(db_conn, "trem2", gene_id=seeder.gene)} == {ids["three"], ids["one"]}


def test_keyword_search_respects_k_and_filters(seeder, db_conn) -> None:
    d_old = seeder.add_document(pub_year=2020)
    d_new = seeder.add_document(pub_year=2024)
    old = seeder.add_chunk(d_old, 0, "microglia in 2020")
    new = seeder.add_chunk(d_new, 0, "microglia in 2024")
    pred = seeder.add_chunk(d_new, 1, "microglia predicted", tier="computational_prediction")
    other_gene = seeder.add_chunk(d_new, 2, "microglia elsewhere", genes=[seeder.gene2])
    q = "microglia"
    assert {h.chunk_id for h in keyword_search(db_conn, q, k=20, gene_id=seeder.gene)} == {old, new}  # literature only
    assert len(keyword_search(db_conn, q, k=1, gene_id=seeder.gene)) == 1
    assert {h.chunk_id for h in keyword_search(db_conn, q, k=20, gene_id=seeder.gene, min_year=2021)} == {new}
    assert {h.chunk_id for h in keyword_search(db_conn, q, k=20, gene_id=seeder.gene, document_id=d_old)} == {old}
    assert {h.chunk_id for h in keyword_search(db_conn, q, k=20, gene_id=seeder.gene, evidence_tiers=("computational_prediction",))} == {pred}
    assert {h.chunk_id for h in keyword_search(db_conn, q, k=20, gene_id=seeder.gene2)} == {other_gene}


def test_keyword_search_results_carry_document_metadata(seeder, db_conn) -> None:
    doc = seeder.add_document(title="A keyword paper", doi="10.1000/kw", journal="KW Journal", pub_year=2021)
    seeder.add_chunk(doc, 0, "unique token zq7wxv appears here", section="discussion")
    (hit,) = keyword_search(db_conn, "zq7wxv", gene_id=seeder.gene)
    assert (hit.title, hit.doi, hit.journal, hit.pub_year, hit.section) == ("A keyword paper", "10.1000/kw", "KW Journal", 2021, "discussion")
    assert hit.pmid == f"T06-{seeder.token}-1"


def test_keyword_search_with_only_stop_words_matches_nothing(seeder, db_conn) -> None:
    _seed_keyword_corpus(seeder)
    assert keyword_search(db_conn, "the of and", gene_id=seeder.gene) == []


def test_keyword_search_treats_sql_and_tsquery_syntax_as_plain_text(seeder, db_conn) -> None:
    _seed_keyword_corpus(seeder)
    for nasty in ("'; DROP TABLE chunks; --", "TREM2 & | ! ( ) :*", "\\", "'", "TREM2:*", "\x01\x02"):
        keyword_search(db_conn, nasty, gene_id=seeder.gene)  # must not raise
        db_conn.rollback()
    assert db_conn.execute("SELECT count(*) AS n FROM chunks WHERE document_id = ANY(%s::bigint[])", (seeder.document_ids,)).fetchone()["n"] == 4


def test_keyword_search_unicode_query(seeder, db_conn) -> None:
    doc = seeder.add_document()
    cid = seeder.add_chunk(doc, 0, "Aβ42 and α-synuclein were measured")
    hits = keyword_search(db_conn, "α-synuclein", gene_id=seeder.gene)
    assert [h.chunk_id for h in hits] == [cid]


# =================================================================================== hybrid_search

HYBRID_TEXTS = [
    "TREM2 R47H variant impairs microglial phagocytosis in Alzheimer disease models",
    "Tau P301L mice develop neurofibrillary tangles in the cortex",
    "Amyloid beta 42 aggregation in the hippocampus of aged mice",
    "Alpha-synuclein inclusions in dopaminergic neurons of the substantia nigra",
    "LRRK2 G2019S increases kinase activity in cultured neurons",
]


def _seed_hybrid(seeder) -> list[int]:
    doc = seeder.add_document()
    return [seeder.add_chunk(doc, i, t) for i, t in enumerate(HYBRID_TEXTS)]


def test_hybrid_search_fuses_vector_and_keyword_rankings(seeder, db_conn) -> None:
    ids = _seed_hybrid(seeder)
    embedder = FakeEmbedder()
    # The query is the exact text of chunk 0: first by vector similarity AND the only keyword match (all terms).
    hits = hybrid_search(db_conn, embedder, HYBRID_TEXTS[0], k=5, gene_id=seeder.gene)
    assert hits[0].chunk_id == ids[0]
    assert hits[0].score == pytest.approx(2 / 61)  # rank 1 in both lists
    assert len(hits) == 5
    rest = hits[1:]
    # The others appear in the vector list only, at ranks 2..5, so their scores are 1 / (60 + rank).
    assert [h.score for h in rest] == pytest.approx([1 / (60 + r) for r in range(2, 6)])
    assert [h.score for h in hits] == sorted((h.score for h in hits), reverse=True)
    # The order of the rest is the vector-similarity order.
    query = embedder.embed([HYBRID_TEXTS[0]])[0]
    sims = {ids[i]: dot(query, seeder.vector(HYBRID_TEXTS[i])) for i in range(1, 5)}
    assert [h.chunk_id for h in rest] == sorted(sims, key=lambda cid: -sims[cid])


def test_hybrid_search_respects_k(seeder, db_conn) -> None:
    _seed_hybrid(seeder)
    embedder = FakeEmbedder()
    for k in (1, 2, 3, 5, 20):
        assert len(hybrid_search(db_conn, embedder, HYBRID_TEXTS[2], k=k, gene_id=seeder.gene)) == min(k, 5)


def test_hybrid_search_brings_in_keyword_only_matches(seeder, db_conn) -> None:
    doc = seeder.add_document()
    embedded = seeder.add_chunk(doc, 0, "an unrelated embedded sentence about dopamine")
    keyword_only = seeder.add_chunk(doc, 1, "zq7wxv lives only in the text index", embedding=None)
    hits = hybrid_search(db_conn, FakeEmbedder(), "zq7wxv", k=5, gene_id=seeder.gene)
    ids = [h.chunk_id for h in hits]
    assert keyword_only in ids and embedded in ids
    assert hits[0].chunk_id in (keyword_only, embedded)


def test_hybrid_search_applies_all_filters(seeder, db_conn) -> None:
    d_old = seeder.add_document(pub_year=2020)
    d_new = seeder.add_document(pub_year=2024)
    text = "microglia respond to amyloid plaques"
    old = seeder.add_chunk(d_old, 0, text)
    new = seeder.add_chunk(d_new, 0, text + " in vivo")
    pred = seeder.add_chunk(d_new, 1, text + " in silico", tier="computational_prediction")
    other = seeder.add_chunk(d_new, 2, text + " elsewhere", genes=[seeder.gene2])
    embedder = FakeEmbedder()
    ids = lambda **kw: {h.chunk_id for h in hybrid_search(db_conn, embedder, text, k=20, **kw)}  # noqa: E731
    assert ids(gene_id=seeder.gene) == {old, new}
    assert ids(gene_id=seeder.gene, min_year=2021) == {new}
    assert ids(gene_id=seeder.gene, document_id=d_old) == {old}
    assert ids(gene_id=seeder.gene, evidence_tiers=("computational_prediction",)) == {pred}
    assert ids(gene_id=seeder.gene2) == {other}


def test_hybrid_search_results_carry_document_metadata(seeder, db_conn) -> None:
    doc = seeder.add_document(title="Hybrid paper", doi="10.1000/h", journal="H Journal", pub_year=2022)
    seeder.add_chunk(doc, 0, "hybrid retrieval of microglia biology")
    (hit,) = hybrid_search(db_conn, FakeEmbedder(), "hybrid retrieval of microglia biology", k=3, gene_id=seeder.gene)
    assert (hit.title, hit.doi, hit.journal, hit.pub_year) == ("Hybrid paper", "10.1000/h", "H Journal", 2022)
    assert hit.pmid == f"T06-{seeder.token}-1" and hit.text == "hybrid retrieval of microglia biology"


def test_hybrid_search_with_nothing_found_is_empty(seeder, db_conn) -> None:
    assert hybrid_search(db_conn, FakeEmbedder(), "anything at all", k=5, gene_id=f"T06NONE{seeder.token}") == []
