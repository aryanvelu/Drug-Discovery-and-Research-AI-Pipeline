"""Agent 13, round 1: the Reactome Content Service client (contract 18.1).

Reactome tells us which curated events a protein participates in. The rule the whole package is built
around (contract 18.0): **a pathway membership is not a mechanism**. "Reactome v98 lists APP in
R-HSA-114608 (Platelet degranulation)" is allowed; "APP drives platelet degranulation" is not.

Two absences are kept apart, because confusing them is the bug class this project keeps finding:
Reactome answering "no pathway for this protein" is `status="not_found"`, a real answer, and it arrives as
an HTTP 404 with Reactome's own `reason: NOT_FOUND` body; any transport or HTTP failure raises instead, so
a failure can never be read as an empty result. Human only (taxon 9606), one request per second, bodies
cached on disk, and every result carries the Reactome release, `evidence_tier="database"`, the CC0 licence,
`commercial_use_ok=True` and a retrieval timestamp.

Not built here: STRING (`pathways/string.py`, contract 18.2), enrichment (`pathways/enrich.py`, 18.3), the
tools (`pathways/tools.py`, 18.4) and agent 13's agentic layer (`agents/pathway_analyst.py`, 18.5).
"""
from __future__ import annotations

from bioagents.pathways.reactome import (
    CONTENT_SERVICE,
    DATABASE_TIER,
    DEFAULT_MIN_INTERVAL_S,
    DISEASE_NOTE,
    EVENT_ANCESTORS_URL,
    EVENT_QUERY_URL,
    HUMAN_SPECIES_NAME,
    HUMAN_TAXON_ID,
    INFERRED_NOTE,
    MAX_ANCESTOR_BRANCHES,
    MAX_CHILD_EVENTS,
    MEMBERSHIP_NOTE,
    NOT_FOUND_NOTE,
    REACTOME_CACHE_TTL_S,
    REACTOME_COMMERCIAL_USE_OK,
    REACTOME_HOST,
    REACTOME_HOSTS,
    REACTOME_LICENCE,
    REACTOME_SOURCE,
    RELEASE_NOTE,
    UNIPROT_PATHWAYS_URL,
    VERSION_URL,
    EventRef,
    Pathway,
    PathwayDetail,
    PathwayLookup,
    ReactomeAnswer,
    ReactomeHTTPClient,
    check_species,
    check_stable_id,
    check_uniprot_accession,
    membership_statement,
    not_found_statement,
    pathway_detail,
    pathways_for_uniprot,
    reactome_absence_messages,
    reactome_http_client,
    reactome_version,
    uniprot_pathways,
)

__all__ = [
    "CONTENT_SERVICE", "DATABASE_TIER", "DEFAULT_MIN_INTERVAL_S", "DISEASE_NOTE", "EVENT_ANCESTORS_URL",
    "EVENT_QUERY_URL", "HUMAN_SPECIES_NAME", "HUMAN_TAXON_ID", "INFERRED_NOTE", "MAX_ANCESTOR_BRANCHES",
    "MAX_CHILD_EVENTS", "MEMBERSHIP_NOTE", "NOT_FOUND_NOTE", "REACTOME_CACHE_TTL_S",
    "REACTOME_COMMERCIAL_USE_OK", "REACTOME_HOST", "REACTOME_HOSTS", "REACTOME_LICENCE", "REACTOME_SOURCE",
    "RELEASE_NOTE", "UNIPROT_PATHWAYS_URL", "VERSION_URL", "EventRef", "Pathway", "PathwayDetail",
    "PathwayLookup", "ReactomeAnswer", "ReactomeHTTPClient", "check_species", "check_stable_id",
    "check_uniprot_accession", "membership_statement", "not_found_statement", "pathway_detail",
    "pathways_for_uniprot", "reactome_absence_messages", "reactome_http_client", "reactome_version",
    "uniprot_pathways",
]
