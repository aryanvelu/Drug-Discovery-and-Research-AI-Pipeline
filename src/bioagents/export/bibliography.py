"""The references of a cited answer as BibTeX and RIS, for a reference manager.

A `Reference` carries the Nature-style text agent 3 formatted, its document id and a DOI, PubMed or
PMC link -- not the separate author, title and journal fields a bibliography record has. Splitting
that text back into fields would have to guess where a journal abbreviation's full stops end and the
title's begin, so nothing is guessed here: the formatted reference is exported whole as the record's
title, and the identifiers that *are* unambiguous (the DOI or PMID in the link, and a four-digit
year in parentheses at the end of the text) are exported as their own fields. A manager can then
resolve the record by DOI.
"""
from __future__ import annotations

from urllib.parse import unquote

import re
from collections.abc import Iterator, Sequence

from bioagents.agents.claims import CitedAnswer, Reference

#: The year `bioagents.agents.citation.format_reference` puts in parentheses at the end of the text.
_YEAR = re.compile(r"\((\d{4})\)\.?\s*$")
_DOI_URL = "https://doi.org/"
_PUBMED_URL = "https://pubmed.ncbi.nlm.nih.gov/"

#: Characters that have a meaning of their own inside a BibTeX field value.
_BIBTEX_ESCAPES = {
    "\\": r"\textbackslash{}", "{": r"\{", "}": r"\}", "$": r"\$", "&": r"\&",
    "%": r"\%", "#": r"\#", "_": r"\_", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}",
}


def _one_line(text: str) -> str:
    """Text as a single line, so one field value cannot spill into the next."""
    return " ".join(str(text or "").split())


def _bibtex_value(text: str) -> str:
    """One field value with the characters BibTeX reads as syntax escaped."""
    return "".join(_BIBTEX_ESCAPES.get(char, char) for char in _one_line(text))


def _year(reference: Reference) -> str:
    """The publication year from the end of the formatted reference, or "" when it carries none."""
    match = _YEAR.search(_one_line(reference.text))
    return match.group(1) if match else ""


def _doi(reference: Reference) -> str:
    """The DOI from a doi.org link, or "" when the reference links elsewhere or nowhere."""
    url = _one_line(reference.url or "")
    return unquote(url[len(_DOI_URL):]) if url.startswith(_DOI_URL) else ""


def _pmid(reference: Reference) -> str:
    """The PMID from a PubMed link, or "" when the reference links elsewhere or nowhere."""
    url = _one_line(reference.url or "")
    return unquote(url[len(_PUBMED_URL):]).strip("/") if url.startswith(_PUBMED_URL) else ""


def bibtex_keys(references: Sequence[Reference]) -> dict[int, str]:
    """A stable, unique BibTeX key per reference number, keyed on the document it cites.

    The key follows the document id rather than the reference number, so the same paper keeps the same
    key across runs that number their references differently. Two references to one document would
    collide, so the second and later get a numbered suffix.
    """
    keys: dict[int, str] = {}
    used: set[str] = set()
    for reference in references:
        key = f"bioagents-doc{reference.document_id}"
        if key in used:
            suffix = 2
            while f"{key}-{suffix}" in used:
                suffix += 1
            key = f"{key}-{suffix}"
        used.add(key)
        keys[reference.number] = key
    return keys


def _note(answer: CitedAnswer, reference: Reference) -> str:
    """Where the record came from: this run, this reference number, this document."""
    run_id = _one_line(answer.run_id)
    return f"Reference {reference.number} of run {run_id}, document {reference.document_id}."


def _bibtex_entry(answer: CitedAnswer, reference: Reference, key: str) -> str:
    """One @article entry; fields the reference does not carry are left out rather than filled in."""
    fields = [("title", _one_line(reference.text)), ("year", _year(reference)), ("doi", _doi(reference))]
    if pmid := _pmid(reference):
        fields.append(("pmid", pmid))
    fields += [("url", _one_line(reference.url or "")), ("note", _note(answer, reference))]
    body = ",\n".join(f"  {name} = {{{_bibtex_value(value)}}}" for name, value in fields if value)
    return f"@article{{{key},\n{body}\n}}"


def to_bibtex(answer: CitedAnswer) -> str:
    """Every reference of the answer as a BibTeX bibliography, in reference order."""
    keys = bibtex_keys(answer.references)
    entries = [_bibtex_entry(answer, reference, keys[reference.number]) for reference in answer.references]
    return "\n\n".join(entries) + ("\n" if entries else "")


def _ris_fields(answer: CitedAnswer, reference: Reference) -> Iterator[tuple[str, str]]:
    """The RIS tags of one reference, in the order a record lists them."""
    yield "TY", "JOUR"
    yield "TI", _one_line(reference.text)
    if year := _year(reference):
        yield "PY", year
    if doi := _doi(reference):
        yield "DO", _one_line(doi)
    if pmid := _pmid(reference):
        yield "AN", _one_line(pmid)
    if reference.url:
        yield "UR", _one_line(reference.url)
    yield "N1", _note(answer, reference)


def to_ris(answer: CitedAnswer) -> str:
    """Every reference of the answer as RIS records, in reference order."""
    lines: list[str] = []
    for reference in answer.references:
        lines += [f"{tag}  - {value}" for tag, value in _ris_fields(answer, reference)]
        lines += ["ER  - ", ""]
    return "\n".join(lines)
