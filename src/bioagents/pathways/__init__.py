"""Agent 13: pathway and network context for a gene (contract 18.0, 18.1-18.5).

Three rules hold this package together, and all three are enforced in code, not in prose:

1. **A pathway membership is not a mechanism.** "Reactome v98 lists APP in R-HSA-114608 (Platelet
   degranulation)" is allowed; "APP drives platelet degranulation" is not. Membership is tier
   `database`; enrichment is `computational_prediction`.
2. **A STRING combined score never travels without its channel scores.** There is no accessor that
   returns the combined number alone. An edge carried mainly by text mining says so, because text
   mining measures co-mention in papers, not biology.
3. **Absence and failure are kept apart**, because confusing them is the bug class this project keeps
   finding. Reactome answering "no pathway for this protein" is `status="not_found"`, a real answer —
   and it arrives as an HTTP 404 carrying Reactome's own `reason: NOT_FOUND` body, not as an empty 200
   array, so the shared client's "every 4xx is an error" rule had to be overridden deliberately. A
   genuine transport or HTTP failure still raises, so a failure can never be read as an empty result.

Human only (taxon 9606), one request per second to each host, bodies cached on disk, and every result
carries its source version, `evidence_tier`, licence, `commercial_use_ok` and a retrieval timestamp.

Reactome's names are re-exported here for convenience. STRING is imported directly
(`from bioagents.pathways.string_db import network`) — it is `string_db.py`, never `string.py`, which
would shadow the standard library.

Enrichment (`pathways/enrich.py`, contract 18.3) and the model-callable tools (`pathways/tools.py`, 18.4)
are imported directly as well, because they need `config` and the tool registry and this module must stay
importable without them. Agent 13's agentic layer is `bioagents.agents.pathway_analyst` (18.5).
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
