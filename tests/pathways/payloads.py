"""Live-shaped payloads for agent 13's enrichment and tool layers (contract 18.3, 18.4).

Every shape here is copied from what the builder recorded live on 2026-11-06, not invented:

* Reactome's `AnalysisService` answers `summary.token` **percent-encoded**, `identifiersNotFound` as a
  **count** (not a list), `pathwaysFound`, `warnings` and `pathways[].entities{found,total,pValue,fdr}`;
* `GET /AnalysisService/token/{token}/notFound` is what names the inputs that vanished;
* STRING's `/enrichment` answers one flat array covering **every** category it has - including `KEGG`,
  which the builder saw as `KEGG: 2` in a real body - with `category`, `term`, `description`,
  `number_of_genes`, `number_of_genes_in_background`, `ncbiTaxonId`, `inputGenes`, `preferredNames`,
  `p_value` and `fdr`.

The mixed body below deliberately carries one legitimate row per allow-listed category *and* one row per
category that must be dropped. A fixture whose keys were wrong would drop everything, and "no KEGG row
survived" would then be true and worthless, so `ALLOWED_ROW_TERMS` pins what has to come through.
"""
from __future__ import annotations

from typing import Any

from bioagents.pathways.enrich import ALLOWED_STRING_CATEGORIES

RELEASE = "98"
# Reactome hands the token back percent-encoded; the client must decode it before it goes in a path.
TOKEN_ENCODED = "MjAyNjExMDYxMTUzNzA%3D"
TOKEN_DECODED = "MjAyNjExMDYxMTUzNzA="

VERSION_ROUTE = "/data/database/version"
MAPPING_ROUTE = "/data/mapping/UniProt"
ANALYSIS_ROUTE = "/AnalysisService/identifiers/projection"
NOT_FOUND_ROUTE = "/AnalysisService/token/"
RESOLVE_ROUTE = "/api/json/get_string_ids"
PARTNERS_ROUTE = "/api/json/interaction_partners"
ENRICHMENT_ROUTE = "/api/json/enrichment"

PLATELET_ST_ID = "R-HSA-114608"
PLATELET_NAME = "Platelet degranulation"
# A real Reactome pathway name that contains two banned verbs. It must stay sayable (contract 18.17 item 3
# is the same shape: a guard that refuses correct output).
CDK5_NAME = "Deregulated CDK5 triggers multiple neurodegenerative pathways in Alzheimer's disease models"

APP_IDS = ("9606.ENSP00000284981", "9606.ENSP00000252519", "9606.ENSP00000298910")


# --------------------------------------------------------------- Reactome AnalysisService


def analysis_pathway(
    *,
    st_id: str = PLATELET_ST_ID,
    name: str = PLATELET_NAME,
    p_value: float = 0.000417,
    fdr: float = 0.00123,
    found: int = 4,
    total: int = 130,
    in_disease: bool = False,
    tax_id: Any = "9606",
    **over: Any,
) -> dict[str, Any]:
    """One row of the `pathways` array `/identifiers/projection` returns."""
    record: dict[str, Any] = {
        "stId": st_id,
        "name": name,
        "species": {"taxId": tax_id, "name": "Homo sapiens"},
        "inDisease": in_disease,
        "llp": True,
        "entities": {
            "found": found,
            "total": total,
            "ratio": 0.0051,
            "pValue": p_value,
            "fdr": fdr,
        },
    }
    record.update(over)
    return record


def analysis_body(
    pathways: list[dict[str, Any]] | None = None,
    *,
    token: str = TOKEN_ENCODED,
    identifiers_not_found: int = 0,
    pathways_found: int | None = None,
    warnings: tuple[str, ...] = (),
) -> dict[str, Any]:
    """The whole `/identifiers/projection` answer, in the live shape."""
    rows = [analysis_pathway()] if pathways is None else list(pathways)
    return {
        "summary": {"token": token, "projection": True, "interactors": False, "species": None},
        "identifiersNotFound": identifiers_not_found,
        "pathwaysFound": len(rows) if pathways_found is None else pathways_found,
        "warnings": list(warnings),
        "resourceSummary": [{"resource": "TOTAL", "pathways": len(rows)}],
        "speciesSummary": [],
        "pathways": rows,
    }


def not_found_body(*names: str) -> list[dict[str, Any]]:
    """`/token/{token}/notFound`: the identifiers Reactome could not map, by name."""
    return [{"id": name, "resource": "UNIPROT"} for name in names]


# ------------------------------------------------------------------- STRING /enrichment


def enrichment_row(
    *,
    category: str = "Process",
    term: str = "GO:0061900",
    description: str = "glial cell activation",
    p_value: float = 1.07e-06,
    fdr: float = 0.00031,
    n_genes: int = 4,
    n_background: int = 130,
    taxon: Any = 9606,
    genes: tuple[str, ...] = ("APP", "APOE", "PSEN1", "TREM2"),
    **over: Any,
) -> dict[str, Any]:
    """One row of STRING's `/enrichment` array."""
    row: dict[str, Any] = {
        "category": category,
        "term": term,
        "description": description,
        "number_of_genes": n_genes,
        "number_of_genes_in_background": n_background,
        "ncbiTaxonId": taxon,
        "inputGenes": list(genes),
        "preferredNames": list(genes),
        "p_value": p_value,
        "fdr": fdr,
    }
    row.update(over)
    return row


# One legitimate row per allow-listed category. These are the control rows: if the fixture were wrong they
# would be dropped too, and every "nothing bad survived" assertion would be vacuous.
ALLOWED_ROWS: list[dict[str, Any]] = [
    enrichment_row(category="Process", term="GO:0061900", description="glial cell activation"),
    enrichment_row(category="Function", term="GO:0005515", description="protein binding", fdr=0.00044),
    enrichment_row(category="Component", term="GO:0005886", description="plasma membrane", fdr=0.0021),
    enrichment_row(category="RCTM", term="HSA-114608", description=PLATELET_NAME, fdr=0.0032),
    enrichment_row(category="WikiPathways", term="WP5124", description="Alzheimer's disease", fdr=0.0041),
]
ALLOWED_ROW_TERMS = tuple(row["term"] for row in ALLOWED_ROWS)

# Everything else the live service answers with, KEGG included (the builder measured `KEGG: 2`).
DROPPED_ROWS: list[dict[str, Any]] = [
    enrichment_row(category="KEGG", term="hsa05010", description="Alzheimer disease", fdr=0.0001),
    enrichment_row(category="KEGG", term="hsa04210", description="Apoptosis", fdr=0.0002),
    enrichment_row(category="COMPARTMENTS", term="GOCC:0005886", description="Plasma membrane"),
    enrichment_row(category="TISSUES", term="BTO:0000142", description="Brain"),
    enrichment_row(category="DISEASES", term="DOID:10652", description="Alzheimer's disease"),
    enrichment_row(category="Keyword", term="KW-0677", description="Repeat"),
    enrichment_row(category="PMID", term="21791617", description="A paper about APP"),
    enrichment_row(category="HPO", term="HP:0002511", description="Alzheimer disease"),
    enrichment_row(category="GWAS", term="EFO:0000249", description="Alzheimer disease"),
    enrichment_row(category="Monarch", term="MONDO:0004975", description="dementia"),
]
DROPPED_COUNTS = {
    "KEGG": 2,
    "COMPARTMENTS": 1,
    "TISSUES": 1,
    "DISEASES": 1,
    "Keyword": 1,
    "PMID": 1,
    "HPO": 1,
    "GWAS": 1,
    "Monarch": 1,
}


def mixed_enrichment_body() -> list[dict[str, Any]]:
    """Every category STRING answers with, interleaved so no ordering assumption can hide a bug."""
    rows: list[dict[str, Any]] = []
    for index in range(max(len(ALLOWED_ROWS), len(DROPPED_ROWS))):
        if index < len(DROPPED_ROWS):
            rows.append(DROPPED_ROWS[index])
        if index < len(ALLOWED_ROWS):
            rows.append(ALLOWED_ROWS[index])
    return rows


def assert_fixture_is_not_vacuous() -> None:
    """The fixture carries a control row for each allow-listed category and at least two KEGG rows."""
    assert {row["category"] for row in ALLOWED_ROWS} == set(ALLOWED_STRING_CATEGORIES)
    assert sum(1 for row in DROPPED_ROWS if row["category"] == "KEGG") == 2
    assert len(mixed_enrichment_body()) == len(ALLOWED_ROWS) + len(DROPPED_ROWS)
