"""Export one cited answer in the formats a researcher takes away: markdown, BibTeX and RIS.

Everything here reads a `CitedAnswer` and returns text. No file is written, nothing is fetched, and
no claim is re-checked: the answer's prose was already composed from its verified claims, and the
references are the ones agent 3 built for the documents those claims cite.
"""
from __future__ import annotations

from bioagents.export.bibliography import bibtex_keys, to_bibtex, to_ris
from bioagents.export.markdown import to_markdown

__all__ = ["bibtex_keys", "to_bibtex", "to_markdown", "to_ris"]
