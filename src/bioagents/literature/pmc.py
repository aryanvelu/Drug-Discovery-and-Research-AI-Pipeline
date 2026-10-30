"""PubMed Central open-access check and JATS full-text parsing (contract section 9.3).

What NCBI's live documentation says (read 2026-10-29), and how this module follows it:

* The PMC "OA Web Service API" (oa.fcgi) that the contract assumed is RETIRED: "As part of the PMC Article
  Dataset Changes announced on February 12, 2026, the PMC OA Web Service is no longer available."
  https://pmc.ncbi.nlm.nih.gov/tools/oa-service/
* Automated retrieval of PMC content is allowed only through the PMC Cloud Service, the OAI-PMH service,
  E-utilities and the BioC API; the Open Access subset can be selected in E-utilities with the filter
  `open access[filter]`, and "License terms vary. Please refer to the license statement in each article".
  https://pmc.ncbi.nlm.nih.gov/tools/openftlist/
* Licence filters (`"cc by license"[filter]` ... `"cc0 license"[filter]`) and the note that "not all articles
  in the Open Access Subset have a CC license": https://pmc.ncbi.nlm.nih.gov/about/userguide/
* The replacement dataset (S3 bucket pmc-oa-opendata) selects articles with `open_access[Filter]` and exposes
  the licence as `license_code`; its README: https://pmc-oa-opendata.s3.amazonaws.com/README.txt and
  https://pmc.ncbi.nlm.nih.gov/tools/pmcaws/
* efetch db=pmc, retmode=xml returns JATS full text (checked against real responses):
  https://www.nlm.nih.gov/dataguide/eutilities/utilities.html. IMPORTANT: efetch also returns the full body
  of articles that are NOT in the Open Access subset (for example author manuscripts whose licence text is
  only "available for text mining ... fair use"). The Open Access membership check below is therefore
  mandatory, not decoration.

So reuse is allowed only when BOTH hold: (1) esearch db=pmc `<uid>[uid] AND open access[filter]` finds the
article, and (2) the JATS `<permissions>` machine-readable licence (`ali:license_ref`, or an xlink:href on
`<license>`) is a Creative Commons licence or CC0. The licence prose in `<license-p>` is never used because
it can mention other licences (a CC BY article may quote the CC0 waiver).
"""
from __future__ import annotations

import logging
import re
import xml.etree.ElementTree as ET

from bioagents.literature.models import OAInfo, Section
from bioagents.literature.ncbi import NCBIClient, local_name, xml_text

logger = logging.getLogger(__name__)

_PMCID_RE = re.compile(r"(?:PMC)?([0-9]{1,10})", re.IGNORECASE)
_XLINK_HREF = "{http://www.w3.org/1999/xlink}href"
_CC_URL_RE = re.compile(
    # Anchored at the start: the host must be exactly (www.)creativecommons.org, so look-alike hosts and URLs that
    # merely contain the CC path in a query string or subdomain never count (this is the reuse gate: fail closed).
    r"https?://(?:www\.)?creativecommons\.org/"
    r"(?:licenses/(?P<kind>[a-z-]+)/(?P<ver>[0-9](?:\.[0-9])?)|publicdomain/zero/(?P<zero>[0-9](?:\.[0-9])?))",
    re.IGNORECASE,
)
_CC_KINDS = frozenset({"by", "by-sa", "by-nd", "by-nc", "by-nc-sa", "by-nc-nd"})

# Elements inside the body that are not running text.
_SKIP_TAGS = frozenset({
    "fig", "fig-group", "table-wrap", "table-wrap-group", "graphic", "media", "supplementary-material",
    "disp-formula", "disp-formula-group", "object-id", "label", "alternatives",
})
_NOT_CONTENT = _SKIP_TAGS | {"title", "sec-meta"}


def pmc_open_access_info(client: NCBIClient, pmcid: str) -> OAInfo | None:
    """Licence facts for a PMC article, or None if it is not in the PMC Open Access subset."""
    return _load(client, pmcid, want_sections=False)[0]


def fetch_pmc_sections(client: NCBIClient, pmcid: str) -> list[Section]:
    """Parsed JATS body sections, but only for Open Access articles with a recognised CC/CC0 licence; else []."""
    return _load(client, pmcid, want_sections=True)[1]


def fetch_pmc_fulltext(client: NCBIClient, pmcid: str) -> tuple[OAInfo | None, list[Section]]:
    """Both results of the two functions above for the price of one esearch plus one efetch."""
    return _load(client, pmcid, want_sections=True)


# ---------------------------------------------------------------- network

def _load(client: NCBIClient, pmcid: str, *, want_sections: bool) -> tuple[OAInfo | None, list[Section]]:
    uid = _numeric_id(pmcid)
    if not _is_open_access(client, uid):
        logger.info("PMC%s is not in the Open Access subset; no full text", uid)
        return None, []
    article = _fetch_article(client, uid)
    info = parse_license(article, f"PMC{uid}")
    if not info.reuse_allowed:
        logger.info("PMC%s is Open Access but has no recognised CC licence; no full text", uid)
        return info, []
    return info, (parse_jats_sections(article) if want_sections else [])


def _numeric_id(pmcid: str) -> str:
    match = _PMCID_RE.fullmatch(pmcid.strip()) if isinstance(pmcid, str) else None
    if match is None:
        raise ValueError(f"not a PMCID: {pmcid!r}")
    return match.group(1)


def _is_open_access(client: NCBIClient, uid: str) -> bool:
    """True if PMC's own Open Access filter matches this article."""
    response = client.get("esearch.fcgi", {
        "db": "pmc",
        "term": f"{uid}[uid] AND open access[filter]",
        "retmode": "xml",
        "retmax": "1",
    })
    root = _parse(response.content)
    return uid in [(el.text or "").strip() for el in root.findall("./IdList/Id")]


def _fetch_article(client: NCBIClient, uid: str) -> ET.Element:
    response = client.get("efetch.fcgi", {"db": "pmc", "id": uid, "retmode": "xml"})
    article = _parse(response.content).find("article")
    if article is None:
        raise ValueError(f"PMC{uid}: efetch returned no <article>")
    found = article.findtext("front/article-meta/article-id[@pub-id-type='pmcid']")
    if found and found.strip().upper() != f"PMC{uid}":
        raise ValueError(f"PMC{uid}: efetch returned a different article ({found.strip()})")
    return article


def _parse(data: bytes) -> ET.Element:
    try:
        return ET.fromstring(data)
    except ET.ParseError:
        raise ValueError("NCBI returned malformed XML") from None


# ---------------------------------------------------------------- licence

def parse_license(article: ET.Element, pmcid: str) -> OAInfo:
    """Build OAInfo from a JATS <article>, assuming it already passed the Open Access membership check."""
    url = _license_url(article)
    label, noncommercial = _recognise_cc(url)
    return OAInfo(
        pmcid=pmcid,
        license=label,
        license_url=url,
        reuse_allowed=label is not None,
        commercial_use_allowed=label is not None and not noncommercial,
    )


def _license_url(article: ET.Element) -> str | None:
    """Machine-readable licence URL: ali:license_ref text first, then xlink:href on <license>."""
    for permissions in article.findall("front/article-meta/permissions"):
        for lic in permissions.findall("license"):
            for child in lic:
                if local_name(str(child.tag)) == "license_ref" and (child.text or "").strip():
                    return child.text.strip()
            href = (lic.get(_XLINK_HREF) or "").strip()
            if href:
                return href
    return None


def _recognise_cc(url: str | None) -> tuple[str | None, bool]:
    """(label such as "CC BY-NC 4.0", is_noncommercial); (None, False) for anything not a CC licence/CC0."""
    match = _CC_URL_RE.match((url or "").strip())
    if match is None:
        return None, False
    if match.group("zero"):
        return f"CC0 {match.group('zero')}", False
    kind = match.group("kind").lower()
    if kind not in _CC_KINDS:
        return None, False
    return f"CC {kind.upper()} {match.group('ver')}", "nc" in kind.split("-")


# ---------------------------------------------------------------- body sections

def parse_jats_sections(article: ET.Element) -> list[Section]:
    """Turn the JATS <body> into Sections, one per top-level <sec> (nested subsections are folded in)."""
    body = article.find("body")
    if body is None:
        return []
    sections: list[Section] = []
    loose: list[str] = []  # paragraphs sitting directly in <body>

    def flush_loose() -> None:
        if loose:
            sections.append(Section(name="other", text="\n\n".join(loose)))
            loose.clear()

    for child in body:
        name = local_name(str(child.tag))
        if name == "sec":
            flush_loose()
            text = "\n\n".join(_section_blocks(child))
            if text:
                sections.append(Section(name=_section_name(child), text=text))
        elif name not in _NOT_CONTENT:
            text = xml_text(child, _SKIP_TAGS)
            if text:
                loose.append(text)
    flush_loose()
    return sections


def _section_blocks(sec: ET.Element) -> list[str]:
    """Paragraph-level text of a <sec>; each nested subsection contributes its title line, then its text."""
    blocks: list[str] = []
    # Iterative depth-first walk (hostile documents can nest thousands of levels deep).
    stack = [iter(sec)]
    while stack:
        child = next(stack[-1], None)
        if child is None:
            stack.pop()
            continue
        name = local_name(str(child.tag))
        if name == "sec":
            title = _title(child)
            if title:
                blocks.append(title)
            stack.append(iter(child))
        elif name not in _NOT_CONTENT:
            text = xml_text(child, _SKIP_TAGS)
            if text:
                blocks.append(text)
    return blocks


def _title(sec: ET.Element) -> str:
    node = sec.find("title")
    return xml_text(node, _SKIP_TAGS) if node is not None else ""


_RESULTS = frozenset({"result", "results", "findings"})
_DISCUSSION = frozenset({"discussion", "conclusion", "conclusions"})
_METHODS = frozenset({"method", "methods", "materials", "procedures", "experimental"})
_INTRO = frozenset({"intro", "introduction", "background"})


def _section_name(sec: ET.Element) -> str:
    """Map a <sec> to one of introduction, methods, results, discussion or other (sec-type first, then title)."""
    for words in (sec.get("sec-type") or "", _title(sec)):
        tokens = set(re.findall(r"[a-z]+", words.lower()))
        if tokens & {"supplementary", "supplemental"}:
            return "other"
        for names, label in ((_RESULTS, "results"), (_DISCUSSION, "discussion"),
                             (_METHODS, "methods"), (_INTRO, "introduction")):
            if tokens & names:
                return label
    return "other"
