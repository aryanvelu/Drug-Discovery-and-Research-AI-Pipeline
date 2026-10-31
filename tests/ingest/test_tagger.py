"""Gene tagging (contract 12.2): case-sensitive, whole-word matching of a gene's symbol and aliases."""
from __future__ import annotations

import pytest

from bioagents.ingest.tagger import GeneTerm, load_gene_terms, tag_genes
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
    conn = FakeConnection(lambda sql, params: [{"hgnc_id": "HGNC:1", "symbol": "XYZ", "aliases": []}])
    assert load_gene_terms(conn) == [GeneTerm(hgnc_id="HGNC:1", terms=["XYZ"])]


def test_load_gene_terms_on_an_empty_table_gives_an_empty_list() -> None:
    assert load_gene_terms(FakeConnection(lambda sql, params: [])) == []
