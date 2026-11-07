"""What a recorded tool result may stand for in the model's prose: the one copy of the quoted-span guard.

Every agent that lets the model write prose runs a wording guard over the model's sentences and exempts a
double-quoted span when that span "is in this run's evidence" -- the rule of contract 16.14. The evidence is
whole serialised tool results, so the question "is this span source material?" has to be asked of the result's
data and asked precisely. Two ways of asking it wrongly were both shipped, in four copies of the same code:

1. **A plain substring test over the serialised JSON.** `"proven"` is a substring of `"provenance"` and
   `"safe"` is a substring of `"safety_liabilities_count"`, and every tool result in this project carries a
   `provenance` key, so ONE tool call -- any tool call -- exempted those words. `Open Targets records no
   liability, so APP is "safe" to pursue.` was accepted by agent 12, which is the exact sentence contract
   16.4 exists to refuse. So a span now has to match a string VALUE of the result as a WHOLE value, not any
   substring of its JSON text.
2. **Results echo the model's own arguments.** A result's `provenance.parameters`, and bodies such as
   compounds' `body["query"]`, carry the text the model passed in, so the model could author its own
   evidence: `resolve_compound(text="a potent, selective inhibitor with IC50 0.4 nM")` planted that phrase in
   the run's evidence and then quoted it back. A result's provenance and the caller's own arguments are
   therefore dropped before anything is collected. They are a record of how the answer was obtained, never of
   what was found -- the same exclusion contract 17.5/17.6 already make for the number checks.

This module is in `bioagents.tools` because its subject is a recorded **tool result**: the provenance envelope
and the echoed arguments it strips are the shape the tool layer defines (`Tool`, `ToolResult` here, and each
package's `provenance()` built on them). `retrieval.guard` is the other home it could have had -- it holds the
citation guard, which is the same idea applied to a quote -- but that guard's subject is a chunk retrieved
from the RAG index, keyed by chunk id, and nothing here touches the index.

It is deliberately ONE copy. The four agents (11, 12, 13, 14) had four copies that had already diverged, which
is the pattern of contract 18.19, 18.27 and 18.34. Each agent keeps its own banned-word list and its own local
exemptions (agent 13's vetted notes and retrieved term names, agent 14's searched conditions, agent 12's
"Open Targets" attribution rule) and calls in here for the span check alone.

**Modelled on agent 7**, which had the only copy of this guard that was already right:
`variants.models.banned_words` exempts an attributed quote only when the span EQUALS one of the whole label
values its tools returned (`variant_interpreter.labels()`), which is why agent 7 never had the
`proven`-inside-`provenance` hole. Three deliberate differences:

* agent 7's allowed set is keyed **per source**, and its `_ATTRIBUTED_QUOTE_RE` requires the source's name
  immediately before the quote, so a ClinVar label cannot license a span attributed to VEP. That is stronger,
  and it is not available here without changing how agents 11-14 record evidence (`agents/medchem.py` and
  `agents/target_prioritiser.py` hand this guard a flat list of serialised results) and without requiring a
  `Source: "value"` grammar in the model's prose for three more agents. The set here is flat, as it was
  before this fix; nothing that was per-source has been flattened.
* agent 7 collects values from named fields of typed models; here the shape of a result is not known in
  advance, so every string value is collected and the envelope and echoes are removed instead. Agent 13 does
  the narrower, field-allow-listed version for its unquoted term-name route (`_TERM_NAME_KEYS`).
* agent 7's `allowed_labels=None` exempts every attributed quote, which is sound for its own code-written
  templates. Nothing here has that door: no evidence means no exemption, an empty span is never evidence,
  and there is no default that opens the guard.
"""
from __future__ import annotations

import json
import re
from collections.abc import Sequence
from typing import Any, Final

#: A double-quoted span in the model's prose. Newlines are excluded so a "quote" cannot run over a line break
#: and swallow a sentence; all four agents used this exact pattern, and they now share it.
QUOTED_SPAN_RE: Final = re.compile(r"\"[^\"\n]*\"")

#: Keys whose whole subtree is dropped: the envelope of a result, not its findings. `provenance` holds the
#: tool version, the endpoint, the run's own clock and -- the reason this matters for wording -- the
#: parameters the model supplied.
NON_EVIDENCE_KEYS: Final = frozenset({"provenance", "parameters", "query_sent"})

#: Keys whose STRING value is dropped because it echoes an argument the caller passed: compounds'
#: `body["query"]` is the model's `text`, and `gene` is the term it asked about. Containers under these keys
#: are still read, so `body["gene"]` -- the HGNC-resolved identity dict of agents 12 and 13, which is data --
#: keeps contributing its own values.
ECHOED_ARGUMENT_KEYS: Final = frozenset({"query", "text", "gene"})


def _normalise(text: str) -> str:
    """The text with every run of whitespace collapsed to one space, so line wrapping is not a difference."""
    return " ".join(text.split())


def _collect_values(value: Any, out: set[str]) -> None:
    """Every string VALUE of a recorded tool result, however deeply nested, minus envelope and echoes."""
    if isinstance(value, dict):
        for key, item in value.items():
            if key in NON_EVIDENCE_KEYS:
                continue
            if key in ECHOED_ARGUMENT_KEYS and isinstance(item, str):
                continue
            _collect_values(item, out)
    elif isinstance(value, (list, tuple)):
        for item in value:
            _collect_values(item, out)
    elif isinstance(value, str):
        normalised = _normalise(value)
        if normalised:
            out.add(normalised)
    # Numbers and booleans are deliberately not collected. A quoted span that is only a number must stay
    # visible to each agent's number check, which asks the stronger question: does that number appear in the
    # result of the tool the statement names?


def evidence_values(evidence: Sequence[str]) -> tuple[frozenset[str], tuple[str, ...]]:
    """Split `evidence` into the string values of recorded tool results and the texts that are not results.

    A recorded tool result is an evidence text that parses as a JSON object or array -- that is how all four
    agents serialise what their tools returned. Anything else (a quote already verified against its chunk, a
    fixed note) is free text and is returned unparsed, because a verified quote is prose the model may quote
    part of, not a field with a value.
    """
    values: set[str] = set()
    free_text: list[str] = []
    for text in evidence:
        if not isinstance(text, str) or not text.strip():
            continue
        try:
            payload = json.loads(text)
        except (TypeError, ValueError):
            free_text.append(text)
            continue
        if isinstance(payload, (dict, list)):
            _collect_values(payload, values)
        else:  # a bare JSON scalar is not a tool result; treat it as the text it is
            free_text.append(text)
    return frozenset(values), tuple(free_text)


def _occurs_as_a_whole_word(span: str, text: str) -> bool:
    """True when `span` occurs in `text` with a non-word character (or nothing) on each side.

    This is what makes free text safe to search by substring: `proven` does not occur as a whole word inside
    `provenance`, and `safe` does not inside `safety_liabilities`, which is the whole defect.
    """
    pattern = rf"(?<![0-9A-Za-z_]){re.escape(span)}(?![0-9A-Za-z_])"
    return re.search(pattern, _normalise(text)) is not None


def _is_evidence(span: str, values: frozenset[str], free_text: Sequence[str]) -> bool:
    """The span check against evidence already split, so one statement parses the results once."""
    wanted = _normalise(span)
    if not wanted:
        return False
    if wanted in values:
        return True
    return any(_occurs_as_a_whole_word(wanted, text) for text in free_text)


def span_is_evidence(span: str, evidence: Sequence[str]) -> bool:
    """True when a quoted span really is source material from this run rather than the model's own words.

    Two routes, both verbatim and case-sensitive (a phrase retyped rather than copied is not evidence that
    the source said it):

    * it EQUALS a string value of a tool result this run recorded, whitespace aside -- a ChEMBL
      `standard_type` such as "Potency", a disease name such as "benign prostatic hyperplasia", a sponsor's
      `whyStopped` text, a Reactome pathway name. Those are the exemptions in use, and all of them are whole
      values; the one case in the suite that was not (agent 13 quoting half of its own vetted caveat) is
      refused now, because half a sentence cut out of a denial is the model's selection, not the source's
      words -- see `tests/agents/test_pathway_analyst.py`;
    * or it occurs as a whole word inside a piece of free-text evidence, which is a quote already verified
      against its chunk. A verified quote is prose, so a phrase of it is still the source's words.
    """
    values, free_text = evidence_values(evidence)
    return _is_evidence(span, values, free_text)


def blank_verified_quotes(statement: str, evidence: Sequence[str]) -> str:
    """The statement with only its *verified* quoted spans blanked out, ready for a banned-word check.

    A span that is source material (see `span_is_evidence`) becomes a space, so the words inside it are not
    read as the writer's own. Every other quoted span is left exactly where it is and checked like the rest
    of the sentence: quotation marks are not a way to say a banned word (contract 16.14).
    """

    values, free_text = evidence_values(evidence)

    def replace(match: re.Match[str]) -> str:
        if _is_evidence(match.group(0)[1:-1], values, free_text):
            return " "
        return match.group(0)

    return QUOTED_SPAN_RE.sub(replace, statement or "")
