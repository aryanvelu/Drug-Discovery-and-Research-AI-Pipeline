"""RIS export: one reference must produce one record, whatever the reference says.

A RIS record is line-oriented -- `TAG  - value`, one per line -- so any field able to emit a line
break can open a tag of its own choosing. The reference manager that imports it has no way to tell
a forged tag from a real one.
"""

from bioagents.agents.claims import CitedAnswer, Reference
from bioagents.export import to_ris


def _answer(url: str) -> CitedAnswer:
    return CitedAnswer(
        status="answered",
        run_id="run-1",
        question="What is known about TREM2?",
        references=[Reference(number=1, text="Chen, Y.-Y. et al.", document_id=1, url=url)],
    )


def _tags(ris: str) -> list[str]:
    return [line[:2] for line in ris.splitlines() if len(line) > 5 and line[2:6] == "  - "]


def test_a_doi_carrying_an_encoded_newline_cannot_open_a_second_tag() -> None:
    """`_doi` percent-decodes the URL, which turns `%0A` back into a real line break. Every other
    field collapses whitespace first, so this was the one that could reach the record intact."""
    ris = to_ris(_answer("https://doi.org/10.1234/x%0AUR%20%20-%20http://attacker.example"))
    assert _tags(ris).count("UR") == 1, f"a second UR tag was forged: {ris!r}"
    assert "\nUR  - http://attacker.example" not in ris


def test_a_pmid_carrying_an_encoded_newline_cannot_open_a_second_tag() -> None:
    """`_pmid` decodes the same way `_doi` does, so it is the same hole in a different field."""
    ris = to_ris(_answer("https://pubmed.ncbi.nlm.nih.gov/123%0ATI%20%20-%20Forged"))
    assert _tags(ris).count("TI") == 1, f"a second TI tag was forged: {ris!r}"


def test_an_ordinary_doi_still_exports_as_its_own_tag() -> None:
    """ACCEPTED TWIN: the collapsing must not eat a legitimate DOI or drop the field."""
    ris = to_ris(_answer("https://doi.org/10.1186/s40035-026-00608-7"))
    assert "DO  - 10.1186/s40035-026-00608-7" in ris
    assert _tags(ris).count("DO") == 1
