"""PubMed + PMC open-access fetcher/parser (piece 1.1). Pure fetch-and-parse: no database writes."""
from __future__ import annotations

from bioagents.literature.models import Article, Author, OAInfo, Section
from bioagents.literature.ncbi import NCBIClient
from bioagents.literature.pmc import fetch_pmc_fulltext, fetch_pmc_sections, pmc_open_access_info
from bioagents.literature.pubmed import fetch_articles, search_pubmed

__all__ = [
    "Article",
    "Author",
    "NCBIClient",
    "OAInfo",
    "Section",
    "fetch_articles",
    "fetch_pmc_fulltext",
    "fetch_pmc_sections",
    "pmc_open_access_info",
    "search_pubmed",
]
