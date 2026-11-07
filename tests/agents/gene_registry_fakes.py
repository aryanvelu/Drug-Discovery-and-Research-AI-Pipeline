"""Fakes for gene registration (contract 18.43.4, piece 8.5): the gene table and HGNC, with no network or database.

`GeneRegistryConn` extends `FakeDossierConn` (tests/agents/curator_fakes.py) with the three statements gene
registration issues -- the "taken terms" read, the insert-only `INSERT INTO genes ... ON CONFLICT DO NOTHING`
and the "who holds this key" read. Any other statement touching `genes` (an UPDATE, say) still falls through
to `FakeDossierConn`, which raises AssertionError on anything it does not know: so a test cannot pass on a
code path that updates an existing gene row. Gene rows are part of the transaction snapshot, so a rolled
back registration really disappears.

`FakeHgncHttp` answers HGNC REST `fetch/...` URLs from a dict of documents shaped like HGNC's own JSON, so
`genomics.ids.resolve_gene_identity` runs unmodified on top of it.
"""
from __future__ import annotations

import copy
from typing import Any

from tests.agents.curator_fakes import FakeDossierConn, FakeDossierDB

MYH7 = "HGNC:7577"
MYH7_ENSEMBL = "ENSG00000092054"
GBA1 = "HGNC:4177"
GBA1_ENSEMBL = "ENSG00000177628"

# HGNC `fetch` documents, trimmed to the fields `genomics.ids` asks for (values checked live 2026-11-04, see
# the docstring of genomics/ids.py: MYH7 -> HGNC:7577 / P12883, GBA1 -> HGNC:4177 / P04062).
MYH7_DOC: dict[str, Any] = {
    "hgnc_id": MYH7, "symbol": "MYH7", "ensembl_gene_id": MYH7_ENSEMBL,
    "alias_symbol": ["CMH1", "MPD1"], "prev_symbol": [], "uniprot_ids": ["P12883"], "entrez_id": "4625",
}
GBA1_DOC: dict[str, Any] = {
    "hgnc_id": GBA1, "symbol": "GBA1", "ensembl_gene_id": GBA1_ENSEMBL,
    "alias_symbol": ["GLUC"], "prev_symbol": ["GBA"], "uniprot_ids": ["P04062"], "entrez_id": "2629",
}


class GeneRegistryDB(FakeDossierDB):
    """`FakeDossierDB` whose gene rows roll back with everything else."""

    def snapshot(self) -> Any:
        return (super().snapshot(), copy.deepcopy(self.genes))

    def restore(self, snap: Any) -> None:
        base, genes = snap
        super().restore(base)
        self.genes = copy.deepcopy(genes)


class GeneRegistryConn(FakeDossierConn):
    """`FakeDossierConn` that also understands gene registration's SQL (and nothing that updates a gene)."""

    def __init__(self, db: FakeDossierDB, **kw: Any) -> None:
        super().__init__(db, **kw)
        self.gene_inserts: list[dict[str, Any]] = []

    def _dispatch(self, text: str, params: Any) -> list[dict[str, Any]]:
        genes = self.db.genes
        if text.startswith("SELECT symbol, aliases FROM genes WHERE hgnc_id <>"):
            return [
                {"symbol": g["symbol"], "aliases": list(g["aliases"])}
                for g in genes.values() if g["hgnc_id"] != params["id"]
            ]
        if text.startswith("INSERT INTO genes"):
            assert "ON CONFLICT DO NOTHING" in text, "gene registration must be insert-only"
            assert "DO UPDATE" not in text
            self.gene_inserts.append(dict(params))
            clash = any(
                g["hgnc_id"] == params["hgnc_id"] or g["symbol"] == params["symbol"]
                or g["ensembl_id"] == params["ensembl_id"]
                for g in genes.values()
            )
            if clash:
                return []
            genes[params["hgnc_id"]] = {
                "hgnc_id": params["hgnc_id"], "symbol": params["symbol"], "ensembl_id": params["ensembl_id"],
                "uniprot_id": params["uniprot_id"], "name": params["name"], "aliases": list(params["aliases"]),
            }
            return [{"hgnc_id": params["hgnc_id"]}]
        if text.startswith("SELECT hgnc_id, symbol, ensembl_id FROM genes WHERE hgnc_id ="):
            rows = [
                {"hgnc_id": g["hgnc_id"], "symbol": g["symbol"], "ensembl_id": g["ensembl_id"]}
                for g in genes.values()
                if g["hgnc_id"] == params["id"] or g["symbol"] == params["symbol"]
                or g["ensembl_id"] == params["ensembl"]
            ]
            return sorted(rows, key=lambda row: row["hgnc_id"])
        return super()._dispatch(text, params)


class FakeHgncHttp:
    """Answers `https://rest.genenames.org/fetch/<field>/<value>` from `docs`; records every URL asked.

    `docs` maps (field, value) to the list of documents HGNC would return; anything else is an empty
    response ("not found"). With `error`, every call raises it instead.
    """

    def __init__(self, docs: dict[tuple[str, str], list[dict[str, Any]]] | None = None,
                 error: BaseException | None = None) -> None:
        self.docs = docs or {}
        self.error = error
        self.urls: list[str] = []

    def get_json(self, url: str, params: Any = None, *, accept: str | None = None) -> Any:
        self.urls.append(url)
        if self.error is not None:
            raise self.error
        assert url.startswith("https://rest.genenames.org/"), url
        _, _, path = url.partition("https://rest.genenames.org/")
        parts = path.split("/")
        key = (parts[1], parts[2]) if len(parts) >= 3 and parts[0] == "fetch" else ("", "")
        return {"response": {"docs": copy.deepcopy(self.docs.get(key, []))}}


def hgnc_for(*docs: dict[str, Any]) -> FakeHgncHttp:
    """A FakeHgncHttp that knows each document by its own HGNC id (the URL is percent-encoded: HGNC%3A...)."""
    table: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for doc in docs:
        table[("hgnc_id", doc["hgnc_id"].replace(":", "%3A"))] = [doc]
    return FakeHgncHttp(table)
