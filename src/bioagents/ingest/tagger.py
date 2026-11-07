"""Tag chunks with the genes they mention: case-sensitive word-boundary match (contract section 12.2)."""
from __future__ import annotations

import logging
import re
from collections.abc import Sequence
from functools import lru_cache
from typing import Any

from psycopg import Connection
from pydantic import BaseModel

logger = logging.getLogger(__name__)

# Contract 18.45.2: a symbol this short, or one that is an ordinary English word, would tag chunks that do not
# mean the gene ("SET", "MAX", an "IMPACT" trial), and a tag is what lets the curator file a quote under that
# gene. Such a gene is still registered and curated; only its symbol is not used to tag. Its hand-added aliases
# (if any) still tag. Applies to every row of `genes`.
MAX_UNTAGGED_SYMBOL_CHARS = 3
# Fixed and short on purpose: HGNC symbols (or retired dated ones, MARCH/SEPT) that are common English words,
# compared case-insensitively. The short ones are already caught by the length rule; they are listed so the
# list still holds for a hand-curated row, which is exempt from the length rule only.
COMMON_WORD_SYMBOLS: frozenset[str] = frozenset({
    "SET", "MAX", "CAT", "WAS", "SHE", "HR",
    "REST", "CAMP", "CAPS", "IMPACT", "PIGS", "MARCH", "SEPT", "CLOCK",
    "CAST", "TANK", "STAR", "PALM", "COIL",
})
# The 7 starter genes seeded by migration 0002 (rows written by hand, with hand-checked aliases), keyed by HGNC
# id, never by symbol, since an id cannot be taken by another row. Exempt from the length rule only: APP
# (HGNC:620) is exactly 3 characters and must keep tagging. The word stoplist still applies (none is a word).
HAND_CURATED_HGNC_IDS: frozenset[str] = frozenset({
    "HGNC:613",    # APOE
    "HGNC:17761",  # TREM2
    "HGNC:6893",   # MAPT
    "HGNC:620",    # APP
    "HGNC:11138",  # SNCA
    "HGNC:18618",  # LRRK2
    "HGNC:4177",   # GBA1
})


class GeneTerm(BaseModel):
    """One gene and the terms that identify it in text (symbol plus aliases)."""

    hgnc_id: str
    terms: list[str]


@lru_cache(maxsize=1024)
def _term_pattern(term: str) -> re.Pattern[str]:
    """Regex for `term` as a whole word; any whitespace run may stand in for a space inside the term."""
    body = r"\s+".join(re.escape(part) for part in term.split())
    return re.compile(rf"(?<!\w){body}(?!\w)")


def _mentions(text: str, terms: Sequence[str]) -> bool:
    return any(term.strip() and _term_pattern(term).search(text) for term in terms)


def tag_genes(text: str, title: str, genes: Sequence[GeneTerm]) -> list[str]:
    """Sorted HGNC ids of the genes named in `text` or `title` (a title mention tags every chunk of the paper)."""
    return sorted({g.hgnc_id for g in genes if _mentions(text, g.terms) or _mentions(title, g.terms)})


def symbol_tags_text(hgnc_id: str, symbol: str) -> bool:
    """Whether a gene's symbol may tag chunks (contract 18.45.2).

    No when it is a common English word; no when it has 3 or fewer characters, unless the row is a
    hand-curated seeded gene (`HAND_CURATED_HGNC_IDS`).
    """
    text = symbol.strip()
    if not text or text.upper() in COMMON_WORD_SYMBOLS:
        return False
    return len(text) > MAX_UNTAGGED_SYMBOL_CHARS or hgnc_id in HAND_CURATED_HGNC_IDS


def _gene_term(hgnc_id: str, symbol: str, aliases: Sequence[str]) -> GeneTerm:
    """One row's tag terms: its symbol when `symbol_tags_text` allows it, then its aliases."""
    if symbol_tags_text(hgnc_id, symbol):
        return GeneTerm(hgnc_id=hgnc_id, terms=[symbol, *aliases])
    logger.debug("symbol %s (%s) does not tag chunks: too short or a common word", symbol, hgnc_id)
    return GeneTerm(hgnc_id=hgnc_id, terms=list(aliases))


def load_gene_terms(conn: Connection[Any]) -> list[GeneTerm]:
    """Every gene's tag terms from the `genes` table: its aliases, and its symbol unless too short or a word."""
    with conn.cursor() as cur:
        cur.execute("SELECT hgnc_id, symbol, aliases FROM genes ORDER BY hgnc_id")
        rows = cur.fetchall()
    return [_gene_term(row["hgnc_id"], row["symbol"], row["aliases"] or []) for row in rows]


def retag_chunks(conn: Connection[Any]) -> int:
    """Re-tag every paper chunk from the current `genes` table and commit; returns the number of rows changed.

    Chunks of synthetic dossier documents (source 'agent') are left alone: the curator sets their gene explicitly
    (contract section 12.5).
    """
    genes = load_gene_terms(conn)
    with conn.cursor() as cur:
        cur.execute(
            "SELECT c.id, c.text, c.gene_ids, d.title FROM chunks c JOIN documents d ON d.id = c.document_id "
            "WHERE d.source <> 'agent' ORDER BY c.id"
        )
        rows = cur.fetchall()
        changed = 0
        for row in rows:
            new_ids = tag_genes(row["text"], row["title"], genes)
            if new_ids != sorted(row["gene_ids"]):
                cur.execute("UPDATE chunks SET gene_ids = %s WHERE id = %s", (new_ids, row["id"]))
                changed += 1
    conn.commit()
    return changed
