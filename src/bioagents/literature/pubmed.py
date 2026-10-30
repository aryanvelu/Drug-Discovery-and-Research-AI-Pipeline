"""PubMed search and metadata/abstract fetch through E-utilities (contract section 9.3).

NCBI documentation relied on (read 2026-10-29):
* esearch parameters db, term, retmax, retmode, datetype=pdat, mindate, maxdate (both are required for a
  range; "YYYY" is allowed): https://www.nlm.nih.gov/dataguide/eutilities/utilities.html
* efetch db=pubmed with retmode=xml returns "PubMed XML": same page, EFetch section.
* A live check showed esearch translating mindate=2020&maxdate=3000&datetype=pdat into
  `2020/01/01:3000/12/31[Date - Publication]`. PubMed's own help uses 3000 as "no upper bound":
  https://pubmed.ncbi.nlm.nih.gov/help/ (search by date, `[dp]` / `[pdat]`).
* Result XML shape (PubmedArticleSet/PubmedArticle/MedlineCitation/Article, PubmedData/ArticleIdList) was
  confirmed against real responses.
"""
from __future__ import annotations

import logging
import re
import xml.etree.ElementTree as ET
from collections.abc import Sequence
from datetime import date

from bioagents.config import MIN_PUB_YEAR
from bioagents.literature.models import Article, Author, Section
from bioagents.literature.ncbi import NCBIClient, xml_text

logger = logging.getLogger(__name__)

MAX_RESULTS_CAP = 10  # the owner's cap on papers per ingest call
_MAX_DATE = "3000"  # upper end of the publication-date range: effectively "up to now and beyond"
_FETCH_BATCH = 50  # PMIDs per efetch request (keeps the GET URL short)
_MAX_QUERY_CHARS = 1000

_PMID_RE = re.compile(r"[0-9]{1,10}")  # always used with fullmatch; ASCII digits only
_PMCID_RE = re.compile(r"PMC[0-9]{1,10}")
_DOI_RE = re.compile(r"^10\.\d{4,9}/\S+$")
_YEAR_RE = re.compile(r"\b(19|20)\d{2}\b")
_MONTHS = {m: i for i, m in enumerate(
    ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"], start=1)}


def search_pubmed(client: NCBIClient, query: str, *, max_results: int = 10, min_year: int = MIN_PUB_YEAR) -> list[str]:
    """Return up to `max_results` (1..10) PMIDs matching `query`, published in `min_year` (>= 2020) or later."""
    _check_int("max_results", max_results, 1, MAX_RESULTS_CAP)
    _check_int("min_year", min_year, MIN_PUB_YEAR, 3000)
    if not isinstance(query, str) or not query.strip():
        raise ValueError("query must be a non-empty string")
    query = query.strip()
    if len(query) > _MAX_QUERY_CHARS:
        raise ValueError(f"query is longer than {_MAX_QUERY_CHARS} characters")
    response = client.get("esearch.fcgi", {
        "db": "pubmed",
        "term": query,
        "retmode": "xml",
        "retmax": str(max_results),
        "datetype": "pdat",  # publication date
        "mindate": str(min_year),
        "maxdate": _MAX_DATE,
    })
    root = _parse_xml(response.content)
    _raise_on_error(root)
    ids = [(el.text or "").strip() for el in root.findall("./IdList/Id")]
    return [i for i in ids if _PMID_RE.fullmatch(i)][:max_results]


def fetch_articles(client: NCBIClient, pmids: Sequence[str], *, min_year: int = MIN_PUB_YEAR) -> list[Article]:
    """Fetch and parse PubMed records for `pmids`; articles published before `min_year` (>= 2020) are dropped."""
    _check_int("min_year", min_year, MIN_PUB_YEAR, 3000)
    wanted: list[str] = []
    for pmid in pmids:
        if not isinstance(pmid, str) or not _PMID_RE.fullmatch(pmid):
            raise ValueError(f"not a PMID: {pmid!r}")
        if pmid not in wanted:
            wanted.append(pmid)
    articles: dict[str, Article] = {}
    for start in range(0, len(wanted), _FETCH_BATCH):
        batch = wanted[start:start + _FETCH_BATCH]
        response = client.get("efetch.fcgi", {"db": "pubmed", "id": ",".join(batch), "retmode": "xml"})
        for article in parse_pubmed_xml(response.content, min_year=min_year):
            if article.pmid in batch:
                articles[article.pmid] = article
    return [articles[p] for p in wanted if p in articles]


def parse_pubmed_xml(xml: str | bytes, *, min_year: int = MIN_PUB_YEAR) -> list[Article]:
    """Parse an efetch PubmedArticleSet into Articles; unusable or too-old records are skipped (and logged)."""
    root = _parse_xml(xml)
    _raise_on_error(root)
    articles: list[Article] = []
    for element in root.findall("PubmedArticle"):
        article = _parse_article(element)
        if article is None:
            continue
        if article.pub_year < min_year:
            logger.info("dropping PMID %s: published %d, before %d", article.pmid, article.pub_year, min_year)
            continue
        articles.append(article)
    return articles


# ---------------------------------------------------------------- parsing helpers

def _check_int(name: str, value: object, low: int, high: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or not low <= value <= high:
        raise ValueError(f"{name} must be an integer from {low} to {high}, got {value!r}")


def _child_text(parent: ET.Element, path: str) -> str:
    """Flattened text of the first element at `path`, or "" if it is missing."""
    node = parent.find(path)
    return xml_text(node) if node is not None else ""


def _parse_xml(data: str | bytes) -> ET.Element:
    try:
        return ET.fromstring(data)
    except ET.ParseError:
        raise ValueError("NCBI returned malformed XML") from None


def _raise_on_error(root: ET.Element) -> None:
    """NCBI sometimes answers HTTP 200 with an <ERROR> element; surface it."""
    for error in root.iter("ERROR"):
        message = " ".join((error.text or "").split()) or "unspecified"
        raise ValueError(f"NCBI reported an error: {message[:200]}")


def _parse_article(element: ET.Element) -> Article | None:
    citation = element.find("MedlineCitation")
    article = citation.find("Article") if citation is not None else None
    if citation is None or article is None:
        return None
    pmid = (citation.findtext("PMID") or "").strip()
    pmid = pmid if _PMID_RE.fullmatch(pmid) else ""
    title = _child_text(article, "ArticleTitle")
    if not pmid or not title:
        logger.warning("skipping a PubMed record without PMID or title (PMID=%r)", pmid)
        return None
    pub_year, pub_date = _publication_date(article)
    if pub_year is None:
        logger.warning("skipping PMID %s: no usable publication year", pmid)
        return None
    pmcid = _article_id(element, "pmc")
    pmcid = pmcid.upper() if pmcid and _PMCID_RE.fullmatch(pmcid.upper()) else None
    return Article(
        pmid=pmid,
        pmcid=pmcid,
        doi=_doi(element, article),
        title=title,
        authors=_authors(article),
        journal=_journal(article),
        pub_year=pub_year,
        pub_date=pub_date,
        abstract_sections=_abstract_sections(article),
        url=f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/",
    )


def _article_id(element: ET.Element, id_type: str) -> str | None:
    for node in element.findall("PubmedData/ArticleIdList/ArticleId"):
        if node.get("IdType") == id_type and (node.text or "").strip():
            return (node.text or "").strip()
    return None


def _doi(element: ET.Element, article: ET.Element) -> str | None:
    """DOI exactly as the record states it (ArticleId first, then ELocationID); None if absent or malformed."""
    candidates = [_article_id(element, "doi")]
    for node in article.findall("ELocationID"):
        if node.get("EIdType") == "doi" and node.get("ValidYN", "Y") != "N":
            candidates.append((node.text or "").strip())
    for raw in candidates:
        if not raw:
            continue
        doi = re.sub(r"^https?://(dx\.)?doi\.org/", "", raw.strip(), flags=re.IGNORECASE)
        if _DOI_RE.match(doi):
            return doi
    return None


def _authors(article: ET.Element) -> list[Author]:
    authors: list[Author] = []
    for node in article.findall("AuthorList/Author"):
        collective = _child_text(node, "CollectiveName")
        family = _child_text(node, "LastName")
        given = _child_text(node, "ForeName") or _child_text(node, "Initials")
        if family:
            authors.append(Author(family=family, given=given))
        elif collective:
            authors.append(Author(family=collective))  # a consortium: whole name in `family`
    return authors


def _journal(article: ET.Element) -> str | None:
    return _child_text(article, "Journal/Title") or _child_text(article, "Journal/ISOAbbreviation") or None


def _abstract_sections(article: ET.Element) -> list[Section]:
    """One Section per AbstractText. Labelled (structured) parts keep their label as the name."""
    sections: list[Section] = []
    for node in article.findall("Abstract/AbstractText"):
        text = xml_text(node)
        if not text:
            continue
        label = " ".join((node.get("Label") or "").split())
        sections.append(Section(name=label or "abstract", text=text))
    return sections


def _month_number(text: str | None) -> int | None:
    if not text:
        return None
    text = text.strip().lower()
    if text.isdigit():
        return int(text) if 1 <= int(text) <= 12 else None
    return _MONTHS.get(text[:3])


def _complete_date(node: ET.Element | None) -> date | None:
    """A date only when year, month and day are all present and valid; nothing is filled in."""
    if node is None:
        return None
    year, day = node.findtext("Year"), node.findtext("Day")
    month = _month_number(node.findtext("Month"))
    if not (year and year.strip().isdigit() and day and day.strip().isdigit() and month):
        return None
    try:
        return date(int(year), month, int(day))
    except ValueError:
        return None


def _publication_date(article: ET.Element) -> tuple[int | None, date | None]:
    """(year, full date) from the journal-issue PubDate, with ArticleDate as a fallback.

    PubDate can hold a plain Year/Month/Day or a free-text MedlineDate such as "2020 Nov-Dec"; for the latter
    only the first four-digit year is used and no full date is claimed.
    """
    pub_date_node = article.find("Journal/JournalIssue/PubDate")
    year: int | None = None
    full: date | None = None
    if pub_date_node is not None:
        year_text = (pub_date_node.findtext("Year") or "").strip()
        if year_text.isdigit():
            year = int(year_text)
            full = _complete_date(pub_date_node)
        else:
            match = _YEAR_RE.search(pub_date_node.findtext("MedlineDate") or "")
            year = int(match.group(0)) if match else None
    electronic = article.find("ArticleDate")
    if year is None and electronic is not None:
        year_text = (electronic.findtext("Year") or "").strip()
        year = int(year_text) if year_text.isdigit() else None
        full = _complete_date(electronic)
    elif full is None:
        e_date = _complete_date(electronic)
        if e_date is not None and e_date.year == year:
            full = e_date
    return year, full
