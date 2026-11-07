"""Pure-code audits of statements and evidence (contract 19.2): tier and wording, and evidence independence.

`tier_and_wording_audit` flags, by rule and without a model:

* `overclaim`: a certainty word ("proves", "established", "definitively", ...) in any statement, unless
  "not", "no", "cannot" or "never" is within the three words before it ("could not confirm").
* `causal_language`: a causal verb ("causes", "drives", "leads to", ...); worth checking against the
  cited design, which is often observational.
* `prediction_unlabelled`: a `computational_prediction` statement without "predicted" / "computed" (or
  "computational", "in silico", "modelled", "estimated", "simulated").
* `prediction_as_fact`: a statement claiming the `literature` or `database` tier while citing
  `computational_prediction` evidence, or a prediction stated with a certainty word.

`check_independence` flags two evidence items as not independent **only** when they share an exact DOI,
PMID, dataset accession or cohort name (after normalising case and spacing). It does not guess at overlap
from authors, institutions or similar titles; two items it does not flag may still overlap.

All findings are evidence tier `computational_prediction` (rule output), and they are flags for a reader,
not verdicts on a paper.
"""
from __future__ import annotations

import re
from collections.abc import Sequence
from itertools import combinations
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from bioagents.critic.retraction import BLANK_IDS, normalise_doi, normalise_pmid

PREDICTION_TIER = "computational_prediction"
TOOL_VERSION = "bioagents.critic.audit/0.1"
EvidenceTier = Literal["literature", "database", "computational_prediction"]
FlagKind = Literal["overclaim", "causal_language", "prediction_unlabelled", "prediction_as_fact"]

# "validation cohort/set/dataset/study/sample" names a design element, not a claim, so it is not matched.
OVERCLAIM_RE = re.compile(
    r"\b(prov(?:e|es|ed|en|ing)|proof|establish(?:es|ed|ing)?|"
    r"validat(?!ion\s+(?:cohorts?|sets?|datasets?|stud(?:y|ies)|samples?)\b)\w*|confirm(?:s|ed|ing)?|"
    r"definitive(?:ly)?|conclusive(?:ly)?|undoubtedly|unequivocal(?:ly)?|indisputabl[ey]|irrefutabl[ey]|"
    r"beyond (?:any |all )?doubt|clearly (?:shows?|demonstrates?)|certainly|guarantee[sd]?|cures?|breakthrough)\b",
    re.IGNORECASE,
)
# Not matched: "induced pluripotent" (a cell type), and the noun "results in" ("the results in our cohort",
# "results in Table 2"). "X results in the loss of Y" is still matched: a following "the" is ambiguous.
CAUSAL_RE = re.compile(
    r"\b(caus(?:e|es|ed|ing|al|ally|ation)|leads? to|led to|drives?|driven by|driving|"
    r"(?<!\bthe )(?<!\bour )(?<!\bthese )(?<!\bthose )(?<!\btheir )"
    r"results? in(?!\s+(?:tables?|fig(?:ure)?s?|supplementary|our|this|these)\b)|"
    r"resulted in|responsible for|induc(?:e|es|ing|ed(?!\s+pluripotent))|triggers?|triggered|determines?|"
    r"underlies|is the mechanism)\b",
    re.IGNORECASE,
)
# A certainty word with one of these within the three words before it is negated ("could not confirm").
_NEGATORS = frozenset({"not", "no", "cannot", "never"})
_NEGATION_WINDOW = 3
PREDICTION_LABEL_RE = re.compile(
    r"\b(predict\w*|comput\w*|in silico|model(?:l)?ed|estimated?|simulat\w*)\b", re.IGNORECASE
)
_MAX_STATEMENTS = 200
_MAX_ITEMS = 100


class AuditStatement(BaseModel):
    """One statement to audit: its text, the tier it claims, and the tiers of the evidence it cites."""

    model_config = ConfigDict(extra="forbid")

    text: str = Field(min_length=1, max_length=4_000)
    evidence_tier: EvidenceTier
    cited_tiers: list[EvidenceTier] = Field(default_factory=list, max_length=50)


class AuditFlag(BaseModel):
    """One rule that fired on one statement, with the words that triggered it."""

    statement_index: int
    kind: FlagKind
    matched: list[str]
    finding: str


class AuditResult(BaseModel):
    """Every flag over a list of statements, plus counts; the result of a rule pass, not a verdict."""

    flags: list[AuditFlag]
    n_statements: int
    n_flagged_statements: int
    counts: dict[str, int]
    notes: list[str]
    evidence_tier: str = PREDICTION_TIER
    tool_version: str = TOOL_VERSION


def _negated(text: str, start: int) -> bool:
    """True when one of `_NEGATORS` is among the three words before position `start`.

    A negator that negates doubt ("no doubt", "not doubt") affirms the claim instead, so it does not count:
    "There is no doubt this proves X" is an overclaim, "could not confirm" is not.
    """
    words = re.findall(r"\w+", text[:start].lower())
    first = max(len(words) - _NEGATION_WINDOW, 0)
    return any(
        words[i] in _NEGATORS and not (i + 1 < len(words) and words[i + 1].startswith("doubt"))
        for i in range(first, len(words))
    )


def _matches(pattern: re.Pattern[str], text: str, *, skip_negated: bool = False) -> list[str]:
    """Distinct matched phrases, lower-cased, in order of first appearance; optionally minus negated ones."""
    seen: list[str] = []
    for match in pattern.finditer(text):
        if skip_negated and _negated(text, match.start()):
            continue
        phrase = match.group(0).lower()
        if phrase not in seen:
            seen.append(phrase)
    return seen


def _flags_for(index: int, statement: AuditStatement) -> list[AuditFlag]:
    """All rule flags for one statement."""
    flags: list[AuditFlag] = []
    overclaim = _matches(OVERCLAIM_RE, statement.text, skip_negated=True)
    causal = _matches(CAUSAL_RE, statement.text)
    is_prediction = statement.evidence_tier == PREDICTION_TIER
    if overclaim:
        flags.append(AuditFlag(
            statement_index=index, kind="overclaim", matched=overclaim,
            finding="Certainty wording; evidence supports 'consistent with' or 'suggests' at most.",
        ))
    if causal:
        flags.append(AuditFlag(
            statement_index=index, kind="causal_language", matched=causal,
            finding="Causal wording; check that the cited design (not an association) supports causation.",
        ))
    if is_prediction and not PREDICTION_LABEL_RE.search(statement.text):
        flags.append(AuditFlag(
            statement_index=index, kind="prediction_unlabelled", matched=[],
            finding="A computational_prediction statement that does not say 'predicted' or 'computed'.",
        ))
    if not is_prediction and PREDICTION_TIER in statement.cited_tiers:
        flags.append(AuditFlag(
            statement_index=index, kind="prediction_as_fact", matched=[PREDICTION_TIER],
            finding=(f"Claims the {statement.evidence_tier} tier but cites computational_prediction "
                     "evidence; a prediction is being presented as observed fact."),
        ))
    elif is_prediction and overclaim:
        flags.append(AuditFlag(
            statement_index=index, kind="prediction_as_fact", matched=overclaim,
            finding="A computational prediction stated with certainty wording.",
        ))
    return flags


def tier_and_wording_audit(statements: Sequence[AuditStatement | dict]) -> AuditResult:
    """Flag overclaiming, causal wording and predictions presented as fact, by rule (no model)."""
    if isinstance(statements, (str, bytes)) or len(statements) > _MAX_STATEMENTS:
        raise ValueError(f"statements must be a list of at most {_MAX_STATEMENTS} items")
    parsed = [s if isinstance(s, AuditStatement) else AuditStatement.model_validate(s) for s in statements]
    flags = [flag for index, statement in enumerate(parsed) for flag in _flags_for(index, statement)]
    counts: dict[str, int] = {}
    for flag in flags:
        counts[flag.kind] = counts.get(flag.kind, 0) + 1
    return AuditResult(
        flags=flags,
        n_statements=len(parsed),
        n_flagged_statements=len({flag.statement_index for flag in flags}),
        counts=counts,
        notes=["Word rules only: a flag marks wording to check, and an unflagged statement is not thereby sound."],
    )


# ------------------------------------------------------------------------------- independence


class EvidenceItem(BaseModel):
    """One piece of evidence and the identifiers that would make it share data with another."""

    model_config = ConfigDict(extra="forbid")

    label: str = Field(min_length=1, max_length=200)
    dois: list[str] = Field(default_factory=list, max_length=20)
    pmids: list[str] = Field(default_factory=list, max_length=20)
    accessions: list[str] = Field(default_factory=list, max_length=20)
    cohorts: list[str] = Field(default_factory=list, max_length=20)


class SharedIdentifier(BaseModel):
    """One identifier two items both carry."""

    kind: Literal["doi", "pmid", "accession", "cohort"]
    value: str


class DependentPair(BaseModel):
    """Two evidence items that share at least one exact identifier, so they are not independent."""

    first: int
    second: int
    first_label: str
    second_label: str
    shared: list[SharedIdentifier]


class IndependenceResult(BaseModel):
    """Pairs flagged as not independent, by exact shared identifier only."""

    pairs: list[DependentPair]
    n_items: int
    n_independent_groups: int
    ignored_identifiers: list[str]
    notes: list[str]
    evidence_tier: str = PREDICTION_TIER
    tool_version: str = TOOL_VERSION


# Placeholders GEO and paper metadata use for a missing cohort or accession, on top of BLANK_IDS.
_TEXT_PLACEHOLDERS = BLANK_IDS | frozenset({
    "not applicable", "not reported", "not specified", "not provided", "missing", "tbd", "none reported",
})


def _clean_text_id(value: str) -> str | None:
    """Case-folded, whitespace-collapsed identifier text, or None when blank or a placeholder ('n/a')."""
    text = " ".join(str(value).split()).casefold()
    # Two items both saying "unavailable" share no data; a placeholder must never make a pair.
    return None if text in _TEXT_PLACEHOLDERS else text


def _is_placeholder(raw: str) -> bool:
    """A blank or placeholder value, dropped without being reported as unusable."""
    return " ".join(str(raw).split()).casefold() in BLANK_IDS


def _keys(item: EvidenceItem, ignored: list[str]) -> set[tuple[str, str]]:
    """The normalised (kind, value) identifiers of one item; unusable ones are listed in `ignored`."""
    keys: set[tuple[str, str]] = set()
    for raw in item.dois:
        doi = normalise_doi(raw)
        if doi:
            keys.add(("doi", doi))
        elif not _is_placeholder(raw):
            ignored.append(f"{item.label}: doi {str(raw)[:60]!r} is not a DOI")
    for raw in item.pmids:
        pmid = normalise_pmid(raw)
        if pmid:
            keys.add(("pmid", pmid))
        elif not _is_placeholder(raw):
            ignored.append(f"{item.label}: pmid {str(raw)[:60]!r} is not a PMID")
    for kind, values in (("accession", item.accessions), ("cohort", item.cohorts)):
        for raw in values:
            text = _clean_text_id(raw)
            if text:
                keys.add((kind, text))
    return keys


def _groups(n: int, pairs: list[DependentPair]) -> int:
    """How many connected groups the items form when every flagged pair is joined (union-find)."""
    parent = list(range(n))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for pair in pairs:
        parent[find(pair.first)] = find(pair.second)
    return len({find(i) for i in range(n)})


def check_independence(items: Sequence[EvidenceItem | dict]) -> IndependenceResult:
    """Flag evidence pairs that share an exact DOI, PMID, dataset accession or cohort name; nothing else."""
    if isinstance(items, (str, bytes)) or len(items) > _MAX_ITEMS:
        raise ValueError(f"items must be a list of at most {_MAX_ITEMS} entries")
    parsed = [i if isinstance(i, EvidenceItem) else EvidenceItem.model_validate(i) for i in items]
    ignored: list[str] = []
    keys = [_keys(item, ignored) for item in parsed]
    pairs: list[DependentPair] = []
    for a, b in combinations(range(len(parsed)), 2):
        shared = sorted(keys[a] & keys[b])
        if shared:
            pairs.append(DependentPair(
                first=a, second=b, first_label=parsed[a].label, second_label=parsed[b].label,
                shared=[SharedIdentifier(kind=kind, value=value) for kind, value in shared],  # type: ignore[arg-type]
            ))
    return IndependenceResult(
        pairs=pairs,
        n_items=len(parsed),
        n_independent_groups=_groups(len(parsed), pairs),
        ignored_identifiers=ignored,
        notes=[
            "Flagged only on an exact shared DOI, PMID, dataset accession or cohort name (case and spacing "
            "normalised). Items not flagged may still share samples, authors or data under other names."
        ],
    )
