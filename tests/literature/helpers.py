"""Small synthetic-XML builders for the literature tests (the real NCBI samples live in fixtures/)."""
from __future__ import annotations

LICENSE_CC_BY = "https://creativecommons.org/licenses/by/4.0/"


def pubmed_article(
    pmid: str | None = "12345678",
    *,
    title: str | None = "A title",
    pub_date: str | None = "<Year>2023</Year><Month>Mar</Month><Day>05</Day>",
    medline_date: str | None = None,
    article_date: str | None = None,
    abstract: str | None = None,
    authors: str | None = None,
    journal_title: str | None = "Journal of Tests",
    iso_abbrev: str | None = None,
    elocation: str = "",
    article_ids: str = "",
    extra: str = "",
) -> str:
    """One <PubmedArticle>. Pass raw XML fragments for the optional parts; None omits the element."""
    parts = ["<PubmedArticle><MedlineCitation>"]
    if pmid is not None:
        parts.append(f"<PMID Version=\"1\">{pmid}</PMID>")
    parts.append("<Article><Journal><JournalIssue>")
    if medline_date is not None:
        parts.append(f"<PubDate><MedlineDate>{medline_date}</MedlineDate></PubDate>")
    elif pub_date is not None:
        parts.append(f"<PubDate>{pub_date}</PubDate>")
    parts.append("</JournalIssue>")
    if journal_title is not None:
        parts.append(f"<Title>{journal_title}</Title>")
    if iso_abbrev is not None:
        parts.append(f"<ISOAbbreviation>{iso_abbrev}</ISOAbbreviation>")
    parts.append("</Journal>")
    if title is not None:
        parts.append(f"<ArticleTitle>{title}</ArticleTitle>")
    parts.append(elocation)
    if abstract is not None:
        parts.append(f"<Abstract>{abstract}</Abstract>")
    if authors is not None:
        parts.append(f"<AuthorList>{authors}</AuthorList>")
    if article_date is not None:
        parts.append(f"<ArticleDate DateType=\"Electronic\">{article_date}</ArticleDate>")
    parts.append(f"{extra}</Article></MedlineCitation>")
    parts.append(f"<PubmedData><ArticleIdList>{article_ids}</ArticleIdList></PubmedData></PubmedArticle>")
    return "".join(parts)


def pubmed_set(*articles: str) -> str:
    return "<?xml version=\"1.0\" ?><PubmedArticleSet>" + "".join(articles) + "</PubmedArticleSet>"


def esearch_xml(ids: list[str], *, extra: str = "") -> str:
    id_xml = "".join(f"<Id>{i}</Id>" for i in ids)
    return (
        "<?xml version=\"1.0\" encoding=\"UTF-8\" ?><eSearchResult><Count>%d</Count><RetMax>%d</RetMax>"
        "<RetStart>0</RetStart><IdList>%s</IdList>%s</eSearchResult>" % (len(ids), len(ids), id_xml, extra)
    )


def jats_article(
    *,
    pmcid: str | None = "PMC777",
    permissions: str | None = None,
    body: str | None = "",
    ns: str = "xmlns:ali=\"http://www.niso.org/schemas/ali/1.0/\" xmlns:xlink=\"http://www.w3.org/1999/xlink\"",
) -> str:
    """A <pmc-articleset> with one JATS <article>; `permissions` is the inner XML of <permissions>."""
    meta = ""
    if pmcid is not None:
        meta += f"<article-id pub-id-type=\"pmcid\">{pmcid}</article-id>"
    if permissions is not None:
        meta += f"<permissions>{permissions}</permissions>"
    body_xml = f"<body>{body}</body>" if body is not None else ""
    return (
        f"<?xml version=\"1.0\" ?><pmc-articleset {ns}><article><front><article-meta>{meta}"
        f"</article-meta></front>{body_xml}</article></pmc-articleset>"
    )


def license_block(url: str | None = LICENSE_CC_BY, prose: str = "Open access.") -> str:
    """<license> with a machine-readable ali:license_ref (when url is given) and licence prose."""
    ref = f"<ali:license_ref>{url}</ali:license_ref>" if url else ""
    return f"<license>{ref}<license-p>{prose}</license-p></license>"
