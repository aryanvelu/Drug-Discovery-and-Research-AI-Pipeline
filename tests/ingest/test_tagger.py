"""Gene tagging (contract 12.2): case-sensitive, whole-word matching of a gene's symbol and aliases."""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import pytest

import bioagents
from bioagents.ingest.tagger import (
    COMMON_WORD_SYMBOLS,
    HAND_CURATED_HGNC_IDS,
    MAX_UNTAGGED_SYMBOL_CHARS,
    GeneTerm,
    load_gene_terms,
    symbol_tags_text,
    tag_genes,
)
from tests.ingest.helpers import GENE_ROWS, GENES
from tests.retrieval.helpers import FakeConnection

APOE = GeneTerm(hgnc_id="HGNC:613", terms=["APOE", "ApoE", "APOE4"])
LRRK2 = GeneTerm(hgnc_id="HGNC:18618", terms=["LRRK2", "PARK8"])
MAPT = GeneTerm(hgnc_id="HGNC:6893", terms=["MAPT", "tau protein"])
ONLY_APOE = [GeneTerm(hgnc_id="HGNC:613", terms=["APOE"])]


def tag(text: str, title: str = "An untagged title", genes=GENES) -> list[str]:
    return tag_genes(text, title, genes)


# ------------------------------------------------------------------ the normal path


def test_a_symbol_in_the_text_tags_the_chunk() -> None:
    assert tag("LRRK2 kinase activity was elevated.") == ["HGNC:18618"]


def test_an_alias_in_the_text_tags_the_gene() -> None:
    assert tag("The PARK8 locus was sequenced.") == ["HGNC:18618"]
    assert tag("tau protein accumulates in neurons.") == ["HGNC:6893"]


def test_several_genes_are_returned_once_each() -> None:
    # Two genes, each named twice (symbol and alias): the ids appear once, sorted as text.
    assert tag("APOE, LRRK2, APOE4 and PARK8 were measured.") == ["HGNC:18618", "HGNC:613"]


def test_sorted_by_hgnc_id_as_text() -> None:
    assert tag("MAPT and LRRK2 and APOE.") == sorted(["HGNC:6893", "HGNC:18618", "HGNC:613"])


def test_a_gene_named_only_in_the_title_tags_every_chunk() -> None:
    assert tag("This passage mentions no gene at all.", title="LRRK2 in Parkinson disease") == ["HGNC:18618"]


def test_text_and_title_mentions_are_merged_once() -> None:
    assert tag("LRRK2 again.", title="LRRK2 study") == ["HGNC:18618"]


def test_no_mention_means_no_tags() -> None:
    assert tag("A paper about microglia and inflammation.") == []


def test_no_genes_configured_means_no_tags() -> None:
    assert tag_genes("APOE and LRRK2", "APOE", []) == []


# ------------------------------------------------------------------ case sensitivity


@pytest.mark.parametrize("text", ["apoe", "Apoe", "apoE", "aPOE"])
def test_matching_is_case_sensitive(text) -> None:
    assert tag_genes(f"The {text} allele was typed.", "", ONLY_APOE) == []


def test_the_exact_case_of_an_alias_is_required() -> None:
    assert tag_genes("The ApoE protein was measured.", "", ONLY_APOE) == []  # alias "ApoE" not configured here
    assert tag_genes("The ApoE protein was measured.", "", [APOE]) == ["HGNC:613"]


def test_case_sensitivity_also_applies_to_the_title() -> None:
    assert tag_genes("No gene here.", "lrrk2 in disease", [LRRK2]) == []


# ------------------------------------------------------------------ whole-word matching


@pytest.mark.parametrize("text", ["APOE4", "APOEx", "xAPOE", "preAPOE", "APOEs", "APOE_tail", "xxAPOExx"])
def test_a_symbol_inside_a_longer_word_is_not_a_match(text) -> None:
    assert tag_genes(f"We studied {text} here.", "", ONLY_APOE) == []


@pytest.mark.parametrize(
    "text",
    [
        "APOE.",
        "(APOE)",
        "APOE,",
        "APOE-ε4",
        "APOE's",
        "[APOE]",
        "APOE/TREM2",
        '"APOE"',
        "APOE:",
        "APOE–related",
    ],
)
def test_punctuation_around_a_symbol_still_matches(text) -> None:
    assert tag_genes(f"We studied {text} here.", "", ONLY_APOE) == ["HGNC:613"]


def test_a_symbol_at_the_very_start_and_end_of_the_text_matches() -> None:
    assert tag_genes("APOE", "", ONLY_APOE) == ["HGNC:613"]
    assert tag_genes("the gene APOE", "", ONLY_APOE) == ["HGNC:613"]


def test_a_longer_alias_is_matched_as_a_whole_word_too() -> None:
    assert tag_genes("the APOE4 carriers", "", [APOE]) == ["HGNC:613"]
    assert tag_genes("the APOE44 carriers", "", [APOE]) == []


def test_a_multi_word_term_may_be_separated_by_any_whitespace_run() -> None:
    assert tag_genes("tau\n\n  protein deposits", "", [MAPT]) == ["HGNC:6893"]
    assert tag_genes("tau\tprotein deposits", "", [MAPT]) == ["HGNC:6893"]
    assert tag_genes("tau proteins deposits", "", [MAPT]) == []  # "proteins" is a different word
    assert tag_genes("mutant-tau protein", "", [MAPT]) == ["HGNC:6893"]  # the hyphen is a boundary


def test_a_term_is_not_treated_as_a_regular_expression() -> None:
    gene = GeneTerm(hgnc_id="HGNC:1", terms=["A.B", "C+D"])
    assert tag_genes("AxB and CD", "", [gene]) == []
    assert tag_genes("A.B here", "", [gene]) == ["HGNC:1"]


@pytest.mark.parametrize("term", ["", " ", "\t"])
def test_blank_terms_never_match_anything(term) -> None:
    gene = GeneTerm(hgnc_id="HGNC:1", terms=[term])
    assert tag_genes("any text at all", "any title", [gene]) == []


def test_a_gene_with_no_terms_never_matches() -> None:
    assert tag_genes("APOE", "APOE", [GeneTerm(hgnc_id="HGNC:1", terms=[])]) == []


def test_empty_text_and_title_are_safe() -> None:
    assert tag_genes("", "", GENES) == []


def test_a_huge_chunk_is_tagged_once() -> None:
    text = ("filler words " * 20000) + "LRRK2"
    assert tag_genes(text, "", [LRRK2]) == ["HGNC:18618"]


# ------------------------------------------------------------------ load_gene_terms


def test_load_gene_terms_builds_symbol_plus_aliases_in_order() -> None:
    conn = FakeConnection(lambda sql, params: [dict(row) for row in GENE_ROWS])
    terms = load_gene_terms(conn)
    assert terms == GENES
    assert "ORDER BY hgnc_id" in conn.statements[0]


def test_load_gene_terms_handles_a_gene_without_aliases() -> None:
    # Four characters and no English word, so the symbol tags (a 3-character "XYZ" no longer would, 18.45.2).
    conn = FakeConnection(lambda sql, params: [{"hgnc_id": "HGNC:1", "symbol": "XYZW", "aliases": []}])
    assert load_gene_terms(conn) == [GeneTerm(hgnc_id="HGNC:1", terms=["XYZW"])]


def test_load_gene_terms_treats_null_aliases_as_none() -> None:
    conn = FakeConnection(lambda sql, params: [{"hgnc_id": "HGNC:1", "symbol": "XYZW", "aliases": None}])
    assert load_gene_terms(conn) == [GeneTerm(hgnc_id="HGNC:1", terms=["XYZW"])]


def test_load_gene_terms_on_an_empty_table_gives_an_empty_list() -> None:
    assert load_gene_terms(FakeConnection(lambda sql, params: [])) == []


# ------------------------------------------------------------------ short and common-word symbols (18.45.2)

NOT_SEEDED = "HGNC:99999"


def _seeded_rows() -> list[dict[str, Any]]:
    """The gene rows migration 0002 seeds, read from the migration itself (so the list is not hand-copied)."""
    sql = (Path(bioagents.__file__).parent / "db" / "migrations" / "0002_genes_dossier.sql").read_text()
    block = sql.split("INSERT INTO genes", 1)[1].split(";", 1)[0]
    rows = []
    for hgnc_id, symbol, aliases in re.findall(r"\('(HGNC:[0-9]+)',\s*'([^']+)',.*?ARRAY\[([^\]]*)\]\)", block):
        rows.append({"hgnc_id": hgnc_id, "symbol": symbol, "aliases": re.findall(r"'([^']*)'", aliases)})
    return rows


SEEDED = _seeded_rows()


def test_the_seeded_rows_were_read_from_the_migration() -> None:
    assert len(SEEDED) == 7
    assert {r["symbol"] for r in SEEDED} == {"APOE", "TREM2", "MAPT", "APP", "SNCA", "LRRK2", "GBA1"}


def test_the_hand_curated_ids_are_exactly_the_genes_migration_0002_seeds() -> None:
    assert {r["hgnc_id"] for r in SEEDED} == HAND_CURATED_HGNC_IDS


def test_the_length_limit_is_three_characters() -> None:
    assert MAX_UNTAGGED_SYMBOL_CHARS == 3


@pytest.mark.parametrize("row", SEEDED, ids=lambda r: r["symbol"])
def test_every_seeded_symbol_tags_app_included(row: dict[str, Any]) -> None:
    assert symbol_tags_text(row["hgnc_id"], row["symbol"]) is True
    (term,) = load_gene_terms(FakeConnection(lambda sql, params: [dict(row)]))
    assert term.terms == [row["symbol"], *row["aliases"]]  # symbol first, then the hand-checked aliases
    assert tag_genes(f"We measured {row['symbol']} in cortex.", "", [term]) == [row["hgnc_id"]]


@pytest.mark.parametrize("row", SEEDED, ids=lambda r: r["symbol"])
def test_no_seeded_symbol_is_on_the_common_word_list(row: dict[str, Any]) -> None:
    """A seeded gene whose symbol is on no list tags; were one ever added to the list, this would say so."""
    assert row["symbol"].upper() not in COMMON_WORD_SYMBOLS


def test_app_under_a_non_seeded_hgnc_id_does_not_tag() -> None:
    """Refused twin of APP (HGNC:620): the exemption is keyed by HGNC id, never by symbol."""
    assert symbol_tags_text("HGNC:620", "APP") is True
    assert symbol_tags_text(NOT_SEEDED, "APP") is False
    row = {"hgnc_id": NOT_SEEDED, "symbol": "APP", "aliases": []}
    (term,) = load_gene_terms(FakeConnection(lambda sql, params: [row]))
    assert term.terms == []
    assert tag_genes("APP processing was measured.", "", [term]) == []


@pytest.mark.parametrize("word", sorted(COMMON_WORD_SYMBOLS))
def test_every_common_word_symbol_is_excluded_in_any_case(word: str) -> None:
    for variant in {word, word.lower(), word.title(), word.swapcase()}:
        assert symbol_tags_text(NOT_SEEDED, variant) is False, variant
        # the seeded-gene exemption is from the length rule only, never from the word list
        assert symbol_tags_text("HGNC:620", variant) is False, variant


@pytest.mark.parametrize("word", sorted(COMMON_WORD_SYMBOLS))
def test_twin_a_symbol_that_only_starts_with_a_common_word_still_tags(word: str) -> None:
    """Accepted twin: the list is matched whole (STARD1 is not STAR, CLOCK1 is not CLOCK)."""
    longer = f"{word}D1"
    assert longer.upper() not in COMMON_WORD_SYMBOLS
    assert symbol_tags_text(NOT_SEEDED, longer) is True


def test_a_common_word_symbol_row_keeps_no_symbol_term_in_load_gene_terms() -> None:
    rows = [{"hgnc_id": f"HGNC:{900000 + i}", "symbol": word, "aliases": []}
            for i, word in enumerate(sorted(COMMON_WORD_SYMBOLS))]
    terms = load_gene_terms(FakeConnection(lambda sql, params: [dict(r) for r in rows]))
    assert [t.terms for t in terms] == [[] for _ in rows]


@pytest.mark.parametrize(("hgnc_id", "symbol"), [("HGNC:9508", "PSEN1"), ("HGNC:17761", "TREM2"),
                                                 ("HGNC:1", "ABCD"), ("HGNC:1", "XYZW")])
def test_twin_ordinary_symbols_of_four_or_more_characters_tag(hgnc_id: str, symbol: str) -> None:
    assert symbol_tags_text(hgnc_id, symbol) is True


@pytest.mark.parametrize("symbol", ["A", "AB", "ABC", "C4A", "F2"])
def test_a_symbol_of_three_characters_or_fewer_does_not_tag_unless_seeded(symbol: str) -> None:
    assert symbol_tags_text(NOT_SEEDED, symbol) is False


@pytest.mark.parametrize("hgnc_id", sorted(HAND_CURATED_HGNC_IDS))
def test_a_short_symbol_tags_under_any_seeded_id(hgnc_id: str) -> None:
    """The length exemption is the id's, whatever the symbol (it is the same row the migration wrote)."""
    assert symbol_tags_text(hgnc_id, "ABC") is True


@pytest.mark.parametrize("symbol", ["", " ", "\t"])
def test_a_blank_symbol_never_tags_even_for_a_seeded_gene(symbol: str) -> None:
    assert symbol_tags_text("HGNC:620", symbol) is False
    assert symbol_tags_text(NOT_SEEDED, symbol) is False


def test_aliases_of_a_short_symbol_gene_still_become_terms() -> None:
    row = {"hgnc_id": "HGNC:10760", "symbol": "SET", "aliases": ["TAF-I", "I2PP2A"]}
    (term,) = load_gene_terms(FakeConnection(lambda sql, params: [dict(row)]))
    assert term == GeneTerm(hgnc_id="HGNC:10760", terms=["TAF-I", "I2PP2A"])
    assert tag_genes("The SET of samples was large.", "", [term]) == []
    assert tag_genes("TAF-I was measured.", "", [term]) == ["HGNC:10760"]


def test_aliases_of_a_short_non_word_symbol_gene_still_become_terms() -> None:
    row = {"hgnc_id": NOT_SEEDED, "symbol": "XYZ", "aliases": ["XYZ-like protein"]}
    (term,) = load_gene_terms(FakeConnection(lambda sql, params: [dict(row)]))
    assert term.terms == ["XYZ-like protein"]


def test_a_mixed_table_keeps_tagging_symbols_only_where_allowed() -> None:
    rows = [*SEEDED, {"hgnc_id": "HGNC:9508", "symbol": "PSEN1", "aliases": []},
            {"hgnc_id": "HGNC:6913", "symbol": "MAX", "aliases": []},
            {"hgnc_id": NOT_SEEDED, "symbol": "APP", "aliases": []}]
    terms = load_gene_terms(FakeConnection(lambda sql, params: [dict(r) for r in rows]))
    text = "APP, PSEN1, MAX and TREM2 were measured."
    assert tag_genes(text, "", terms) == sorted(["HGNC:620", "HGNC:9508", "HGNC:17761"])
