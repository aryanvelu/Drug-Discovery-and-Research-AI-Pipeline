"""Write the answer's prose from its verified claims, in code and with no model call.

Every sentence of the composed markdown is one `VerifiedClaim.statement` that already passed the
citation check in `bioagents.agents.citation`, followed by the numbered markers of the references
it cites. Nothing else is written here: the wording is the claim's own, a dropped claim has no text
in the output, and the model is never asked to phrase anything, so a sentence that traces to no
verified claim cannot exist.

Markers are the Nature-style numbers of `Reference.number`, so `[2]` in the prose and `2.` in the
reference list always name the same document.
"""
from __future__ import annotations

import logging
import re

from bioagents.agents.claims import CitedAnswer, Reference, VerifiedClaim

_log = logging.getLogger(__name__)

#: Characters that would otherwise turn a statement into markdown or HTML when the answer is rendered.
_MD_SPECIAL = re.compile(r"([\\`*_\[\]<>#|~])")

_NO_CLAIMS = "No claim in this run could be verified against its sources, so there is nothing to report."
_TERMINATORS = ".!?"


def _escaped(text: str) -> str:
    """One line of text with the markdown and HTML characters backslash-escaped."""
    return _MD_SPECIAL.sub(r"\\\1", " ".join(text.split()))


def _marker(claim: VerifiedClaim, numbers: set[int]) -> str:
    """The reference marker for one claim, naming only numbers the reference list actually carries."""
    cited = sorted({number for number in claim.ref_numbers if number in numbers})
    return f" [{','.join(str(number) for number in cited)}]" if cited else ""


def _sentence(claim: VerifiedClaim, numbers: set[int]) -> str:
    """One claim as a sentence: its statement, closed with a full stop, then its reference marker."""
    statement = _escaped(claim.statement)
    if statement and statement[-1] not in _TERMINATORS:
        statement += "."
    return statement + _marker(claim, numbers)


def _no_claims_body(answer: CitedAnswer) -> str:
    """What the Answer section says when no claim was verified.

    Only a run that reached the citation check and lost every claim there failed source verification.
    A refused, errored or otherwise unanswered run carries its own reason in `message`, and saying
    anything else would state a cause that did not happen.
    """
    if answer.status == "answered":
        return _NO_CLAIMS
    return _escaped(answer.message) or _NO_CLAIMS


def _dropped_note(count: int) -> str:
    """The one line that accounts for claims the citation check dropped, without repeating their text."""
    return f"{count} claim(s) were dropped; their wording is not part of this answer."


def _reference_line(reference: Reference) -> str:
    """One numbered reference, with its DOI or PubMed link when the record has one."""
    text = _escaped(reference.text) or f"Document {reference.document_id} (no reference text on record)."
    return f"{reference.number}. {text}" + (f" {reference.url}" if reference.url else "")


def compose_answer(answer: CitedAnswer) -> str:
    """The answer as markdown, built only from its verified claims and their references.

    Pure: it reads the answer, calls nothing and returns text. A claim whose reference numbers are
    all missing from the reference list is left out, because there would be no way to cite it.
    """
    numbers = {reference.number for reference in answer.references}
    sentences = [_sentence(claim, numbers) for claim in answer.claims if _marker(claim, numbers)]
    untraceable = len(answer.claims) - len(sentences)
    if untraceable:
        _log.warning("%d verified claim(s) cite no numbered reference and are not composed", untraceable)

    lines = ["## Question", "", _escaped(answer.question) or "(no question was recorded)", "", "## Answer", ""]
    lines.append(" ".join(sentences) if sentences else _no_claims_body(answer))
    if answer.dropped:
        lines += ["", _dropped_note(len(answer.dropped))]
    if untraceable:
        lines += ["", f"{untraceable} verified claim(s) cite no numbered reference and are not shown."]
    if answer.references:
        lines += ["", "## References", ""]
        lines += [_reference_line(reference) for reference in answer.references]
    return "\n".join(lines) + "\n"


def with_composed_answer(answer: CitedAnswer) -> CitedAnswer:
    """A copy of the answer carrying its composed prose in `answer_markdown`."""
    return answer.model_copy(update={"answer_markdown": compose_answer(answer)})
