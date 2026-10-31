"""Tag chunks with the genes they mention: case-sensitive word-boundary match (contract section 12.2)."""
from __future__ import annotations

import re
from collections.abc import Sequence
from functools import lru_cache
from typing import Any

from psycopg import Connection
from pydantic import BaseModel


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


def load_gene_terms(conn: Connection[Any]) -> list[GeneTerm]:
    """Read every gene's symbol and aliases from the `genes` table."""
    with conn.cursor() as cur:
        cur.execute("SELECT hgnc_id, symbol, aliases FROM genes ORDER BY hgnc_id")
        rows = cur.fetchall()
    return [GeneTerm(hgnc_id=row["hgnc_id"], terms=[row["symbol"], *row["aliases"]]) for row in rows]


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
