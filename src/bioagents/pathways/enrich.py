"""Over-representation analysis for agent 13: Reactome and STRING enrichment (contract 18.3).

Enrichment is **not** membership. A Reactome membership is a curated fact about one protein (`database`
tier, piece 7.1); an enrichment result is a statistic this code asked a service to compute over a gene list
we chose, so everything here is tier `computational_prediction` and says so. The wording rules of 18.0 and
18.3 are enforced in code, not in prose:

* **FDR always travels with p** (`EnrichedTerm` requires both) and nothing is called enriched on a raw
  p-value: `enrichment_statement` prints the FDR, and `fdr_claimed_without_fdr` refuses any generated
  sentence that says "enriched" without naming an FDR.
* **A pathway membership is not a mechanism**, so `banned_words` refuses "drives", "acts through", "is
  responsible for", "dysregulated" and their relatives in anything we or the model write. Source material
  inside double quotes is exempt, because real Reactome pathway names contain exactly those words
  ("Deregulated CDK5 triggers multiple neurodegenerative pathways in Alzheimer's disease models", verified
  live) - but for text the *model* wrote a quoted span counts only when it is verbatim in a recorded tool
  result (the wave 6 rule, contract 16.14). A term NAME the run retrieved is data whether or not the model
  put quotation marks round it, because a membership answer has to be able to name the pathway it found:
  `blank_retrieved_term_names` blanks whole names read from the `name` fields of this run's recorded tool
  results. Whole names only, and never a name's substring, so the database's parts cannot be reassembled
  into a mechanism claim in the model's own voice.
* **A list of fewer than 3 genes is refused**, and a list under 10 carries a "too small to be reliable"
  caveat (18.3).
* **A background is required when the list came from agent 5's statistics**: a differential-expression list
  measured against the whole genome inflates every term. STRING takes a background; **Reactome's
  AnalysisService does not**, so a statistics-derived list is refused there by name instead of being
  analysed against the wrong reference.
* **KEGG can never arrive.** STRING's `/enrichment` answers with every category it has, KEGG included
  (verified live: 4 KEGG rows in a 675-row answer), so the allow-list is applied here in code: `Process`,
  `Function`, `Component`, `RCTM`, `WikiPathways` and nothing else. Dropped categories are counted and
  named in a caveat; no code path asks for or returns a KEGG row.

Verified live on 2026-11-06 from this machine, not from memory:

* `POST https://reactome.org/AnalysisService/identifiers/projection` with a `text/plain` newline-separated
  list answers 200 with `summary.token` (percent-encoded: `...MTUzNzA%3D`), `identifiersNotFound` (a
  **count**, not a list), `pathwaysFound`, `warnings`, `resourceSummary`, `speciesSummary` and `pathways`.
  Each pathway carries `stId`, `name`, `species.taxId`, `inDisease`, `llp` and
  `entities{found,total,ratio,pValue,fdr}`.
* Without a first line Reactome answers `warnings: ["Missing header. Using a default one."]`; the header is
  **not** taken from the identifiers (the same list with and without an explicit header gave the same
  `pathwaysFound` 125 and `identifiersNotFound` 1), but an explicit `#bioagents_gene_list` line is sent so
  the behaviour cannot drift under us.
* `GET /AnalysisService/token/{token}/notFound` names the unmapped inputs (`[{"id":"NOTAGENE123",...}]`),
  which is how a refusal can list them. The token must be **percent-decoded** before it goes in a path.
* **The AnalysisService has no background parameter.** Read from its own OpenAPI document
  (`/AnalysisService/v3/api-docs`): `/identifiers/projection` accepts only `interactors`, `pageSize`,
  `page`, `sortBy`, `order`, `resource`, `pValue`, `includeDisease`, `min`, `max`, `importableOnly`. This
  contradicts 18.3's shared `background=None` signature; see the build report.
* `GET https://version-12-5.string-db.org/api/json/enrichment` answers a JSON array whose rows carry
  `category`, `term`, `description`, `number_of_genes`, `number_of_genes_in_background`, `ncbiTaxonId`,
  `inputGenes`, `preferredNames`, `p_value` and `fdr`. `background_string_identifiers` works and changes
  the answer (10 Alzheimer genes against a 20-gene background: 675 rows down to 3, none of them in an
  allow-listed category). With a background `inputGenes` holds STRING **ids**; without one it holds
  symbols, so `preferredNames` is what is displayed either way.

Both services are rate-limited to one request per second by their clients (18.0). Reactome data is CC0,
STRING data CC BY 4.0 with attribution.
"""
from __future__ import annotations

import json
import logging
import random
import re
import time
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime
from typing import Any, Literal
from urllib.parse import unquote

import httpx
from pydantic import BaseModel, ConfigDict, Field, model_validator

from bioagents.genomics.cache import MAX_BODY_BYTES, HttpCache, sha256_hex
from bioagents.llm.errors import (
    LLMAuthError,
    LLMBadRequestError,
    LLMConnectionError,
    LLMRateLimitError,
    LLMServerError,
    LLMTimeoutError,
    RetryableLLMError,
)
from bioagents.llm.retry import RetryPolicy
from bioagents.pathways.reactome import (
    CONTENT_SERVICE,
    DEFAULT_MIN_INTERVAL_S,
    DISEASE_NOTE,
    HUMAN_SPECIES_NAME,
    HUMAN_TAXON_ID,
    MEMBERSHIP_NOTE,
    REACTOME_COMMERCIAL_USE_OK,
    REACTOME_HOSTS,
    REACTOME_LICENCE,
    ReactomeHTTPClient,
    reactome_version,
)
from bioagents.pathways.string_db import (
    HUB_BIAS_NOTE,
    IDENTIFIER_SEPARATOR,
    SCORE_NOTE,
    TEXT_MINING_NOTE,
    MAX_IDENTIFIERS,
    STRING_API_BASE,
    STRING_LICENCE,
    STRING_VERSION,
    StringHTTPClient,
    check_identifiers,
    check_species,
    check_string_ids,
)
from bioagents.tools.evidence import QUOTED_SPAN_RE
from bioagents.tools.evidence import blank_verified_quotes as shared_blank_verified_quotes

logger = logging.getLogger(__name__)

PREDICTION_TIER = "computational_prediction"

# Reactome's analysis service lives on the same host as its content service (one allow-list, one rate slot).
ANALYSIS_SERVICE = CONTENT_SERVICE.replace("/ContentService", "/AnalysisService")
ANALYSIS_URL = f"{ANALYSIS_SERVICE}/identifiers/projection"
ANALYSIS_NOT_FOUND_URL = f"{ANALYSIS_SERVICE}/token/{{token}}/notFound"
# Where a human re-opens the analysis this token belongs to (the token is the whole point of keeping it).
ANALYSIS_BROWSER_URL = "https://reactome.org/PathwayBrowser/#/ANALYSIS={token}"
STRING_ENRICHMENT_URL = f"{STRING_API_BASE}/enrichment"

REACTOME_ANALYSIS_SOURCE = f"Reactome AnalysisService ({ANALYSIS_URL})"
STRING_ENRICHMENT_SOURCE = f"STRING v{STRING_VERSION} enrichment ({STRING_ENRICHMENT_URL})"

# The first line of the posted list. Reactome reads line 1 as a header; sending one explicitly means no
# identifier can ever be consumed as a header if that behaviour changes.
ANALYSIS_HEADER = "#bioagents_gene_list"

# Contract 18.3's source allow-list. KEGG is excluded by the owner's decision and is not in this set, so no
# code path can request or return it; anything outside the set is dropped and named in a caveat.
ALLOWED_STRING_CATEGORIES: tuple[str, ...] = ("Process", "Function", "Component", "RCTM", "WikiPathways")
STRING_CATEGORY_LABELS: dict[str, str] = {
    "Process": "GO biological process",
    "Function": "GO molecular function",
    "Component": "GO cellular component",
    "RCTM": "Reactome pathway (through STRING)",
    "WikiPathways": "WikiPathways pathway",
}
KEGG_CATEGORY = "KEGG"

MIN_LIST_SIZE = 3  # contract 18.3
SMALL_LIST_SIZE = 10  # below this, the result carries the "too small to be reliable" caveat
MAX_LIST_SIZE = MAX_IDENTIFIERS  # 100: both APIs are for occasional access, not bulk work
DEFAULT_FDR_THRESHOLD = 0.05  # the conventional figure; UNCALIBRATED, and stated on every result
DEFAULT_MAX_TERMS = 25
MAX_TERMS = 100
MAX_GENES_PER_TERM = 25
MAX_NOT_FOUND_NAMED = 50
MAX_TEXT = 300

_TOKEN_RE = re.compile(r"^[A-Za-z0-9+/=_-]{8,128}$")

# ------------------------------------------------------------------------------------------- notes

ENRICHMENT_NOTE = (
    "An enrichment result is a computational prediction over the gene list that was submitted, not a "
    "curated fact about any gene. It says that the genes in this list overlap a term more than the "
    "reference set would suggest; it does not say the genes drive, mediate or are required for it."
)
FDR_NOTE = (
    "Every term is reported with its FDR (false discovery rate) next to its raw p-value. A term is never "
    "called enriched on a raw p-value: hundreds of terms are tested at once, so the raw p-value alone is "
    "expected to be small for some of them by chance."
)
BACKGROUND_NOTE = (
    "No background gene list was supplied, so the service's own reference set (its whole annotated genome) "
    "was used. For a list that came out of a statistical test - differential expression, for example - that "
    "reference is wrong and inflates every term: the background must be the set of genes the test could "
    "have returned."
)
BACKGROUND_USED_NOTE = (
    "A background gene list was supplied and the service computed against it, so the reference set is the "
    "genes that could have been returned rather than the whole genome."
)
SMALL_LIST_NOTE = (
    "This gene list is too small to be reliable: with fewer than "
    f"{SMALL_LIST_SIZE} genes a single gene moves every term's p-value, and an enrichment result over such "
    "a list should be read as a pointer to look at, not as a finding."
)
CATEGORY_NOTE = (
    "Only these STRING categories are returned: "
    + ", ".join(ALLOWED_STRING_CATEGORIES)
    + ". Everything else STRING answered with was dropped and is counted in dropped_categories. KEGG is "
    "excluded by the project owner's decision (its REST terms restrict the API to academic users) and is "
    "never requested or returned."
)
NOT_ENRICHED_NOTE = (
    "A term the service does not report, or one whose FDR is above the stated threshold, is not evidence "
    "that the genes have nothing to do with it. Absence here is absence from this analysis."
)
TOKEN_NOTE = (
    "Reactome's analysis token is recorded so a human can re-open this exact analysis on Reactome's site. "
    "Tokens expire after a few days."
)
MEMBERSHIP_VS_ENRICHMENT_NOTE = (
    "A membership (Reactome lists this protein in this pathway) is a curated database fact; an enrichment "
    "(this gene list overlaps this term more than the reference set) is a statistic computed over a list we "
    "chose. They are different kinds of evidence and are never reported in the same sentence."
)

DISCLAIMER = (
    "Research use only. The p-values and FDRs here were computed by Reactome's AnalysisService or by "
    "STRING, over the gene list this run submitted; they are not curated facts about any gene."
)

# ------------------------------------------------------------------------------------------- wording

# The project's shared overclaim vocabulary (contract 12.7, 15.0, 16.0) plus agent 13's own: the verbs that
# turn a membership or an enrichment into a mechanism. Deliberately NOT banned, with reasons:
#   * "driven" and "driven by text mining" - contract 18.0 *requires* the label "text-mining driven";
#     "drives", "driving" and "drove" are banned instead;
#   * "binding" as a noun - the notes have to be able to say "not a probability of physical binding", so
#     only the assertive forms "binds", "bind" and "bound to" are banned;
#   * "mechanism" - the mandatory caveat is "a membership is not a mechanism";
#   * "enriched" - it is the correct word for this analysis, and the FDR check below is what keeps it honest.
# `mediated` IS banned (the past participle was missing until 2026-11-06): "APP-mediated platelet
# degranulation" is the same mechanism claim as "APP mediates platelet degranulation", in our own voice.
# Real term names contain it, which is what `blank_retrieved_term_names` below exists for.
BANNED_WORDS_RE = re.compile(
    r"\b("
    r"prov(e|es|ed|en|ing)|proof|validat\w*|confirm\w*|establish\w*"
    r"|caus(e|es|ed|al|ing)|pathogenic|benign|damaging"
    r"|regulat(e|es|ing)|dysregulat\w*|deregulat\w*"
    r"|drives|driving|drove|mediat(e|es|ed|ing)|trigger(s|ed|ing)"
    r"|responsible\s+for|acts?\s+through|acting\s+through|is\s+required\s+for|are\s+required\s+for"
    r"|binds?|bound\s+to|physically\s+interacts?"
    r"|safe|non-?toxic"
    r")\b",
    re.IGNORECASE,
)
# Statements this package writes attribute themselves to a source and quote its own strings (a pathway name,
# a GO term description). Those spans are the source's words, not ours, so they are exempt - without this,
# the real Reactome pathway "Deregulated CDK5 triggers multiple neurodegenerative pathways in Alzheimer's
# disease models" could not be named at all.
_ATTRIBUTION_RE = re.compile(r"\b(Reactome|STRING)\b", re.IGNORECASE)
_QUOTED_SPAN_RE = QUOTED_SPAN_RE
# What makes a sentence an enrichment claim, and what makes it name its FDR.
# "over-represented" is the same claim as "enriched" and must carry its FDR too.
_ENRICHED_RE = re.compile(
    r"\b(enrich(ed|ment|es)|over-?represent(ed|ation|s))\b", re.IGNORECASE
)
_FDR_RE = re.compile(r"\b(fdr|false\s+discovery\s+rate|q[-\s]?value)\b", re.IGNORECASE)
# Wording that belongs to a literature claim, never to a database or enrichment statement (18.5: what a
# database LISTS and what papers REPORT are separate sentences). Narrow on purpose: only words that can
# only mean "a publication". "reports", "shows" and "observed" are left out because a correct database
# sentence uses them ("STRING v12.5 reports FDR 0.003"), and a guard that refuses correct output is the
# defect of contract 18.17 item 3 and 18.21 item 2.
_PAPER_WORDS_RE = re.compile(
    r"\b(papers?|publications?|published|literature|stud(y|ies)|authors?|et\s+al|pmid|pmcid|doi|preprint)\b",
    re.IGNORECASE,
)
# Three phrases name papers while saying nothing about what any paper found, and all three are wording this
# project REQUIRES: the text-mining label of 18.0 ("co-mention in papers", because that is what text mining
# measures), and STRING's hub-and-literature-bias caveat. Without this exemption the separation rule and the
# text-mining rule contradict each other - found by running the guard, not by reading it.
_ALLOWED_LITERATURE_PHRASES_RE = re.compile(
    r"co[-\s]?mention(ed|s)?(\s+(of|in|together\s+in))?(\s+(the\s+)?(literature|papers|publications))?"
    r"|mention(ed|s)?\s+together\s+in\s+(the\s+)?(literature|papers|publications)"
    r"|text[-\s]?min(ing|ed)[^.]{0,40}?(literature|papers|publications)"
    r"|(hub\s+and\s+)?literature\s+bias",
    re.IGNORECASE,
)


def quoted(value: Any) -> str:
    """A verbatim source string wrapped in double quotes (its own quotes flattened), ready for a statement."""
    text = str(value).replace('"', "'")
    return f'"{text}"'


# The caveats of this package exist in order to DENY the banned verbs: piece 7.1's membership note says "it
# does not say the protein drives the pathway, acts through it, or is required for it", and the enrichment
# note says "does not say the genes drive, mediate or are required for it". Checking them word by word made
# `reactome_pathways_for_gene` raise on its own mandatory caveat - found by running it, not by reading it,
# and the same shape as contract 18.17 item 3 and 18.21 item 2 (a guard that refuses correct output). These
# exact fixed strings are therefore blanked before the check. They are code, not model text, and a model
# that copies one verbatim is repeating our vetted wording, which is allowed.
VETTED_NOTES: tuple[str, ...] = (
    MEMBERSHIP_NOTE,
    DISEASE_NOTE,
    ENRICHMENT_NOTE,
    MEMBERSHIP_VS_ENRICHMENT_NOTE,
    NOT_ENRICHED_NOTE,
    SCORE_NOTE,
    TEXT_MINING_NOTE,
    HUB_BIAS_NOTE,
)


def blank_vetted_notes(text: str) -> str:
    """The text with this package's own fixed caveats removed, so they are not checked as new claims."""
    stripped = text
    for note in VETTED_NOTES:
        if note in stripped:
            stripped = stripped.replace(note, " ")
    return stripped


def banned_words(statement: str) -> list[str]:
    """Banned words in a statement WE wrote, ignoring our vetted caveats and spans quoted from a source."""
    stripped = blank_vetted_notes(statement)
    if _ATTRIBUTION_RE.search(stripped):
        stripped = _QUOTED_SPAN_RE.sub(" ", stripped)
    return sorted({" ".join(match.group(0).lower().split()) for match in BANNED_WORDS_RE.finditer(stripped)})


def blank_verified_quotes(statement: str, evidence: Sequence[str]) -> str:
    """The statement with only its *verified* quoted spans blanked out (the one shared span check).

    A span counts as source material when it is a whole string VALUE of a tool result recorded in this run
    (provenance and the model's own arguments removed first), or a whole word of a quote already checked
    against its chunk. Anything else inside quotation marks stays and is checked as the writer's own words,
    so quotation marks are not a way to say "drives" (contract 16.14, the wave 6 double-quote fix). The
    rules live in `bioagents.tools.evidence`, shared with agents 11, 12 and 14.

    The two exemptions above this one are agent 13's own and stay local: `blank_vetted_notes` (this
    package's mandatory caveats, which deny the banned verbs in order to state them) and
    `blank_retrieved_term_names` (a Reactome or GO name the run really retrieved, quoted or not).
    """
    return shared_blank_verified_quotes(statement, evidence)


# A term NAME is the database's words, not ours, and a pathway-membership answer MUST be able to name the
# pathway it found. Reactome and GO name real human pathways with the banned verbs - "Clathrin-mediated
# endocytosis" (R-HSA-8856828), "Chaperone Mediated Autophagy", "WNT mediated activation of DVL",
# GO:0006898 "receptor-mediated endocytosis", and the whole "Defective CHSY1 causes TPBS" disease sub-tree,
# all verified live on 2026-11-06 - so banning `mediated` and `causes` without this exemption would refuse
# correct output, which is the failure this project has now shipped seven times (contract 18.32).
#
# Only these keys are read, and the two obvious extras are excluded on purpose: `annotation` is STRING's
# UniProt function blurb, which is saturated with "mediates" and "regulates" and would hand the model a
# mechanism-phrase donor, and `statement` is prose this package already vetted. Neither is a term name.
_TERM_NAME_KEYS: frozenset[str] = frozenset({"name", "display_name", "term_name"})
# A name shorter than this is not a term name worth exempting; it keeps a stray short value from blanking
# a verb the model wrote itself.
MIN_TERM_NAME_LENGTH = 8


def _collect_term_names(value: Any, out: list[str]) -> None:
    """Every term name in a recorded tool result, however deeply nested, from the allow-listed keys only."""
    if isinstance(value, dict):
        for key, item in value.items():
            if key in _TERM_NAME_KEYS and isinstance(item, str):
                out.append(item.strip())
            else:
                _collect_term_names(item, out)
    elif isinstance(value, (list, tuple)):
        for item in value:
            _collect_term_names(item, out)


def _names_a_term(name: str) -> bool:
    """True when a name really is a term name whose own words include a banned verb.

    A name that is ONLY a banned word (a term called "binds") may not blank the model's own verb, so a
    non-banned word has to survive the check. A name with no banned verb in it exempts nothing anyway.
    """
    if BANNED_WORDS_RE.search(name) is None:
        return False
    return bool(re.search(r"[A-Za-z]", BANNED_WORDS_RE.sub(" ", name)))


def retrieved_term_names(evidence: Sequence[str]) -> list[str]:
    """The term names this run really retrieved, read out of the recorded tool results in `evidence`.

    Provenance is what makes a name data: the same mechanism as the verbatim-quote rule of contract 16.14,
    applied to a name the model writes in prose rather than inside quotation marks. Evidence that is not a
    recorded tool result (a verified quote, say) parses as nothing here and keeps the quoted-span route.
    """
    names: list[str] = []
    for text in evidence:
        try:
            payload = json.loads(text)
        except (TypeError, ValueError):
            continue
        _collect_term_names(payload, names)
    return [name for name in names if len(name) >= MIN_TERM_NAME_LENGTH and _names_a_term(name)]


def blank_retrieved_term_names(statement: str, evidence: Sequence[str]) -> str:
    """The statement with WHOLE retrieved term names removed; the sentence around them is still checked.

    Whole names only, and that is the load-bearing part a future reader will want to undo: matching any
    substring of a retrieved name would accept "APP triggers multiple neurodegenerative pathways", because
    that phrase is a substring of the real Reactome name "Deregulated CDK5 triggers multiple
    neurodegenerative pathways in Alzheimer's disease models". The model would then be making the mechanism
    claim in its own voice out of the database's parts. Matching is verbatim and case-sensitive for the same
    reason: a name retyped rather than copied is not evidence that it is the name.
    """
    stripped = statement
    for name in sorted(set(retrieved_term_names(evidence)), key=len, reverse=True):
        if name in stripped:
            stripped = stripped.replace(name, " ")
    return stripped


def banned_words_in_model_text(statement: str, evidence: Sequence[str] = ()) -> list[str]:
    """Banned words in text the MODEL wrote; a quoted span is data only if it is verbatim in `evidence`.

    A term name the run retrieved is data too, quoted or not, so that the pathway found can be named.
    """
    stripped = blank_verified_quotes(blank_vetted_notes(statement), evidence)
    stripped = blank_retrieved_term_names(stripped, evidence)
    return sorted({" ".join(match.group(0).lower().split()) for match in BANNED_WORDS_RE.finditer(stripped)})


def checked_statement(statement: str) -> str:
    """Return the statement unchanged, or raise ValueError when it uses a banned word outside a quote."""
    found = banned_words(statement)
    if found:
        raise ValueError(f"generated statement uses banned wording {found}: {statement!r}")
    return statement


def enriched_without_fdr(statement: str, evidence: Sequence[str] = ()) -> bool:
    """True when a sentence calls something enriched without naming an FDR (contract 18.3's p-value rule)."""
    stripped = blank_verified_quotes(statement, evidence)
    return bool(_ENRICHED_RE.search(stripped)) and not _FDR_RE.search(stripped)


def paper_words(statement: str, evidence: Sequence[str] = ()) -> list[str]:
    """Literature-report wording in a sentence that is supposed to report only what a database lists.

    The vetted caveats and the required text-mining and hub-bias phrases are removed first: they mention
    papers in order to explain what a score measures, which is not a report of what any paper found.
    """
    stripped = blank_verified_quotes(blank_vetted_notes(statement), evidence)
    stripped = _ALLOWED_LITERATURE_PHRASES_RE.sub(" ", stripped)
    return sorted({match.group(0).lower() for match in _PAPER_WORDS_RE.finditer(stripped)})


# ------------------------------------------------------------------------------------------- refusals


class EnrichmentRefused(ValueError):
    """The analysis was not run, because running it would produce a misleading number."""


class GeneListTooSmall(EnrichmentRefused):
    """Fewer than three genes were submitted, so no over-representation analysis was run."""


class BackgroundRequired(EnrichmentRefused):
    """The gene list came out of a statistical test and no background was supplied."""


class BackgroundNotSupported(EnrichmentRefused):
    """A background was asked for on a service whose API cannot take one (Reactome's AnalysisService)."""


class UnmappedInputs(EnrichmentRefused):
    """Too many submitted identifiers did not map, so the analysed list was not the list asked about."""

    def __init__(self, message: str, *, unmapped: Sequence[str] = ()) -> None:
        super().__init__(message)
        self.unmapped = list(unmapped)


# --------------------------------------------------------------------------------- argument checks


def check_gene_list(values: Sequence[str]) -> list[str]:
    """Clean, de-duplicated identifiers for an enrichment call; raises for fewer than three (18.3).

    `check_identifiers` (piece 7.2) does the character and length work, so a value that could smuggle in a
    second identifier is refused here too rather than repaired.
    """
    cleaned = check_identifiers(values)
    if len(cleaned) < MIN_LIST_SIZE:
        raise GeneListTooSmall(
            f"Refused: an over-representation analysis needs at least {MIN_LIST_SIZE} genes and "
            f"{len(cleaned)} were given. With fewer, the statistic says nothing."
        )
    if len(cleaned) > MAX_LIST_SIZE:  # `check_identifiers` caps too; this says the limit in these terms
        raise EnrichmentRefused(
            f"Refused: {len(cleaned)} genes were given and this client submits at most {MAX_LIST_SIZE} per "
            "analysis, because both services are for occasional access rather than bulk work."
        )
    return cleaned


def check_fdr_threshold(value: float) -> float:
    """The FDR at or below which a term may be called enriched; raises ValueError outside 0 < x <= 1."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"fdr_threshold must be a number between 0 and 1, got {value!r}")
    number = float(value)
    if not 0.0 < number <= 1.0:
        raise ValueError(f"fdr_threshold must be between 0 (exclusive) and 1, got {number}")
    return number


def check_max_terms(value: int) -> int:
    """How many terms one result may carry: 1 to 100; raises ValueError otherwise."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"max_terms must be an integer between 1 and {MAX_TERMS}, got {value!r}")
    if not 1 <= value <= MAX_TERMS:
        raise ValueError(f"max_terms must be between 1 and {MAX_TERMS}, got {value}")
    return value


def check_analysis_token(value: str) -> str:
    """A Reactome analysis token, percent-decoded, safe to put in a URL path; raises ValueError otherwise."""
    cleaned = unquote((value or "").strip())
    if not _TOKEN_RE.fullmatch(cleaned):
        raise ValueError(f"not a Reactome analysis token: {value!r}")
    return cleaned


def require_background_for_statistics(
    *, from_differential_expression: bool, background: Sequence[str] | None, service: str
) -> None:
    """Refuse a statistics-derived list with no background (contract 18.3's background rule).

    A differential-expression list tested against the whole annotated genome inflates every term, because
    the genes that could have been returned are only the genes the experiment measured.
    """
    if not from_differential_expression:
        return
    if background:
        return
    raise BackgroundRequired(
        f"Refused: this gene list came out of a statistical test, and {service} was asked to compare it "
        "against its whole annotated genome. That inflates every term. Supply the background - the genes "
        "the test could have returned (every gene that passed the expression filter) - and ask again."
    )


# ----------------------------------------------------------------------------------------- the models


class EnrichedTerm(BaseModel):
    """One over-represented term, with its FDR beside its p-value; tier `computational_prediction`.

    Both `p_value` and `fdr` are required fields: a term cannot exist in this code without the FDR that
    makes it readable (contract 18.3).
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    source: Literal["reactome", "string"]
    term_id: str = Field(min_length=1, max_length=64)
    name: str = Field(min_length=1, max_length=400)
    category: str = Field(min_length=1, max_length=64)
    p_value: float = Field(ge=0.0, le=1.0)
    fdr: float = Field(ge=0.0, le=1.0)
    genes_found: int = Field(ge=0)
    genes_in_term: int = Field(ge=0)
    genes: tuple[str, ...] = ()  # the submitted genes this term matched, as the service named them
    in_disease: bool = False
    source_version: str = Field(min_length=1, max_length=32)
    evidence_tier: str = PREDICTION_TIER

    def significant(self, fdr_threshold: float = DEFAULT_FDR_THRESHOLD) -> bool:
        """True when this term's FDR is at or below the threshold the caller stated."""
        return self.fdr <= fdr_threshold


class Enrichment(BaseModel):
    """One over-representation analysis: the terms, what was submitted, and every caveat that applies.

    `status` is `"not_found"` when the service ran the analysis and reported no term in an allowed category
    - a real answer. A refusal raises an `EnrichmentRefused`, and a transport or HTTP failure raises too, so
    neither can be read here as "nothing was enriched".
    """

    model_config = ConfigDict(extra="forbid")

    status: Literal["ok", "not_found"] = "ok"
    source: str
    source_version: str = Field(min_length=1, max_length=32)
    terms: list[EnrichedTerm] = Field(default_factory=list)
    terms_total: int = Field(default=0, ge=0)  # how many the service reported before truncation
    genes_submitted: tuple[str, ...] = ()
    genes_unmapped: tuple[str, ...] = ()
    n_genes_unmapped: int = Field(default=0, ge=0)
    background_size: int | None = None  # None means the service's own whole-genome reference was used
    fdr_threshold: float = DEFAULT_FDR_THRESHOLD
    # How many of the terms THIS OBJECT holds reach the threshold. For STRING that is every allow-listed
    # row the service returned; for Reactome the service was asked for the lowest-FDR page only, so it
    # counts that page and `terms_total` is the number Reactome reported. The caveats say which.
    n_significant: int = Field(default=0, ge=0)
    dropped_categories: dict[str, int] = Field(default_factory=dict)
    analysis_token: str = ""
    analysis_url: str = ""
    statements: list[str] = Field(default_factory=list)
    caveats: list[str] = Field(default_factory=list)
    reasons: list[str] = Field(default_factory=list)
    retrieved_at: datetime
    evidence_tier: str = PREDICTION_TIER
    licence: str
    commercial_use_ok: bool
    disclaimer: str = DISCLAIMER

    @model_validator(mode="after")
    def _caveats_are_present(self) -> Enrichment:
        """An enrichment result without its mandatory caveats is not a result (contract 18.0, 18.3)."""
        joined = " ".join(self.caveats)
        if "FDR" not in joined:
            raise ValueError("an Enrichment must carry the FDR caveat")
        if "computational prediction" not in joined:
            raise ValueError("an Enrichment must carry the prediction-tier caveat")
        return self


# ------------------------------------------------------------------------------------------- wording


def enrichment_statement(term: EnrichedTerm, *, fdr_threshold: float = DEFAULT_FDR_THRESHOLD) -> str:
    """One term as a fixed-template sentence: FDR beside p, with the prediction caveat attached.

    The sentence can only be built with the FDR in it, and a term above the threshold is written as "is NOT
    enriched at this threshold" rather than quietly presented alongside the ones that are.
    """
    service = "Reactome's AnalysisService" if term.source == "reactome" else f"STRING v{term.source_version}"
    verdict = (
        f"is enriched in this gene list (FDR {term.fdr:.3g}, raw p {term.p_value:.3g})"
        if term.significant(fdr_threshold)
        else (
            f"is NOT enriched at FDR {fdr_threshold:g} (FDR {term.fdr:.3g}, raw p {term.p_value:.3g})"
        )
    )
    return checked_statement(
        f"{service} reports that {quoted(term.name)} ({term.term_id}, {term.category}) {verdict}; "
        f"{term.genes_found} of the {term.genes_in_term} genes it annotates are in the submitted list. "
        "This is a computational prediction over the list that was submitted, not a curated fact about any "
        "of its genes."
    )


def not_found_statement(service: str, version: str, n_genes: int, fdr_threshold: float) -> str:
    """The sentence for a real absence: the analysis ran and reported no term in an allowed category."""
    return checked_statement(
        f"{service} {version} ran the over-representation analysis on the {n_genes} submitted gene(s) and "
        f"reports no term in an allowed category at FDR {fdr_threshold:g} or below. {NOT_ENRICHED_NOTE}"
    )


def base_caveats(
    *,
    n_genes: int,
    background_size: int | None,
    fdr_threshold: float,
    dropped_categories: Mapping[str, int] | None = None,
) -> list[str]:
    """Every caveat that must travel with an enrichment result, in the order a reader needs them."""
    caveats = [
        ENRICHMENT_NOTE,
        FDR_NOTE,
        f"Terms are called enriched at FDR {fdr_threshold:g} or below. That threshold is the conventional "
        "figure and is UNCALIBRATED for this project.",
        MEMBERSHIP_VS_ENRICHMENT_NOTE,
        BACKGROUND_USED_NOTE if background_size else BACKGROUND_NOTE,
        NOT_ENRICHED_NOTE,
    ]
    if n_genes < SMALL_LIST_SIZE:
        caveats.insert(0, SMALL_LIST_NOTE)
    if dropped_categories is not None:
        caveats.append(CATEGORY_NOTE)
        if dropped_categories:
            named = ", ".join(f"{name} ({count})" for name, count in sorted(dropped_categories.items()))
            caveats.append(f"Rows dropped because their category is not in the allow-list: {named}.")
    return caveats


# ------------------------------------------------------------------------- Reactome's analysis client


def _retry_after_seconds(response: httpx.Response) -> float | None:
    """A numeric Retry-After in seconds, or None (the same rule as the shared GET client)."""
    raw = response.headers.get("retry-after")
    try:
        value = float(raw) if raw is not None else None
    except ValueError:
        return None
    return value if value is not None and value >= 0 else None


class ReactomeAnalysisHTTPClient(ReactomeHTTPClient):
    """Piece 7.1's Reactome client plus the one `text/plain` POST the AnalysisService needs.

    The analysis POST is deliberately **not cached**: its answer carries a token that expires, and serving a
    stale token as the provenance of a fresh analysis would point a reader at an analysis they cannot open.
    Spacing, retries, the error mapping and the host allow-list all come from the parent (18.0).
    """

    def post_text(self, url: str, body: str, params: Mapping[str, Any] | None = None) -> Any:
        """POST a `text/plain` body to an allow-listed Reactome URL and parse the JSON answer."""
        host = self._check_url(url)
        payload = body.encode("utf-8")
        if len(payload) > MAX_BODY_BYTES:
            raise ValueError("the submitted list is larger than this client sends")
        request_params = self._request_params(host, params)
        attempt = 1
        while True:
            try:
                raw = self._post_once(host, url, payload, request_params)
                break
            except RetryableLLMError as exc:
                attempt = self._sleep_before_retry(host, exc, attempt)
        logger.debug("posted %d identifier bytes to %s (sha256 %s)", len(payload), host, sha256_hex(payload)[:12])
        try:
            return json.loads(raw)
        except ValueError:
            raise ValueError(f"{host} returned a body that is not valid JSON") from None

    def _post_once(self, host: str, url: str, body: bytes, params: Mapping[str, str]) -> bytes:
        """One spaced POST; every failure mapped exactly as the parent maps a GET."""
        self._wait_for_slot(host)
        headers = {"Content-Type": "text/plain", "Accept": "application/json"}
        try:
            response = self._http.post(url, params=dict(params), content=body, headers=headers)
        except httpx.TimeoutException as exc:
            raise LLMTimeoutError(f"{host} request timed out ({type(exc).__name__})") from None
        except httpx.TransportError as exc:
            raise LLMConnectionError(f"{host} connection failed ({type(exc).__name__})") from None
        status = response.status_code
        logger.debug("POST %s -> %d", host, status)
        if status == 429:
            raise LLMRateLimitError(f"{host} rate limit (HTTP 429)", retry_after_s=_retry_after_seconds(response))
        if status >= 500:
            raise LLMServerError(f"{host} server error (HTTP {status})", retry_after_s=_retry_after_seconds(response))
        if status in (401, 403):
            raise LLMAuthError(f"{host} refused the request (HTTP {status})")
        if status >= 400:
            # Our URL and parameters are fixed, so a 4xx means the service moved under us.
            raise LLMBadRequestError(f"{host} rejected the analysis request (HTTP {status})")
        if len(response.content) > MAX_BODY_BYTES:
            raise LLMBadRequestError(f"{host} returned {len(response.content)} bytes, more than this client accepts")
        return response.content


def reactome_analysis_client(
    cache: HttpCache | None = None,
    *,
    transport: httpx.BaseTransport | None = None,
    timeout_s: float = 60.0,
    retry: RetryPolicy = RetryPolicy(),
    min_interval_s: float = DEFAULT_MIN_INTERVAL_S,
    sleep: Callable[[float], None] = time.sleep,
    clock: Callable[[], float] = time.monotonic,
    rng: Callable[[], float] = random.random,
) -> ReactomeAnalysisHTTPClient:
    """Reactome's client for both services: that host only, one request a second, retries, disk cache."""
    return ReactomeAnalysisHTTPClient(
        cache,
        transport=transport,
        timeout_s=timeout_s,
        retry=retry,
        min_interval_s=min_interval_s,
        allowed_hosts=REACTOME_HOSTS,
        sleep=sleep,
        clock=clock,
        rng=rng,
    )


# ------------------------------------------------------------------------------------------- parsing


def _utcnow() -> datetime:
    """Current UTC time (injectable, so a test can fix the retrieval timestamp)."""
    return datetime.now(UTC)


def _text(value: Any, *, limit: int = MAX_TEXT) -> str:
    """A service string field, whitespace-collapsed and length-capped ("" when absent)."""
    if value is None or isinstance(value, (dict, list, bool)):
        return ""
    return " ".join(str(value).split())[:limit]


def _probability(value: Any) -> float | None:
    """A p-value or FDR as a float in [0, 1], or None when it is missing or not a probability.

    A value outside [0, 1] is not clamped: it would mean the field is not the one we think it is, and a
    term whose statistic cannot be read is dropped and logged rather than reported with a repaired number.
    """
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = float(value)
    if number != number or number < 0.0:  # NaN or negative: not a probability
        return None
    if number > 1.0:
        if number <= 1.0 + 1e-9:  # float noise in a value the service meant as exactly 1
            return 1.0
        logger.warning("a p-value or FDR of %r is not a probability; the term was dropped", number)
        return None
    return number


def _count(value: Any) -> int:
    """A JSON count as a non-negative int (0 when absent or not a number)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return 0
    return max(0, int(value))


def _names(value: Any, limit: int = MAX_GENES_PER_TERM) -> tuple[str, ...]:
    """A service's list of gene names, cleaned and capped."""
    if not isinstance(value, list):
        return ()
    return tuple(name for name in (_text(item, limit=64) for item in value[:limit]) if name)


def _by_fdr(term: EnrichedTerm) -> tuple[float, float, str]:
    """Sort key: FDR ascending, then the raw p-value, then the id so the order is deterministic."""
    return (term.fdr, term.p_value, term.term_id)


# ------------------------------------------------------------------------- Reactome over-representation


def _reactome_term(record: Any, release: str) -> EnrichedTerm | None:
    """One Reactome pathway row as an `EnrichedTerm`, or None when it carries no p-value and FDR."""
    if not isinstance(record, dict):
        return None
    st_id = _text(record.get("stId"), limit=32).upper()
    name = _text(record.get("name"), limit=400)
    entities = record.get("entities") if isinstance(record.get("entities"), dict) else {}
    p_value = _probability(entities.get("pValue"))
    fdr = _probability(entities.get("fdr"))
    if not st_id or not name or p_value is None or fdr is None:
        return None
    species = record.get("species") if isinstance(record.get("species"), dict) else {}
    taxon = _text(species.get("taxId"), limit=16)
    if taxon and taxon != str(HUMAN_TAXON_ID):  # human only (CLAUDE.md scope)
        logger.info("dropping Reactome enrichment row %s: species %s", st_id, taxon)
        return None
    return EnrichedTerm(
        source="reactome",
        term_id=st_id,
        name=name,
        category="Reactome pathway",
        p_value=p_value,
        fdr=fdr,
        genes_found=_count(entities.get("found")),
        genes_in_term=_count(entities.get("total")),
        in_disease=record.get("inDisease") is True,
        source_version=release,
    )


def _reactome_not_found(http: ReactomeAnalysisHTTPClient, token: str) -> tuple[str, ...]:
    """The identifiers Reactome could not map, by name, for one analysis token ([] when it mapped all).

    One extra request, made only when the analysis reported a non-zero count, because naming the inputs that
    vanished is the difference between a refusal a reader can act on and a silently shortened list (18.0).
    """
    answer = http.get_json_or_absence(
        ANALYSIS_NOT_FOUND_URL.format(token=token),
        {"pageSize": MAX_NOT_FOUND_NAMED, "page": 1},
        use_cache=False,
    )
    if not answer.found or not isinstance(answer.payload, list):
        return ()
    return tuple(
        name
        for name in (_text(row.get("id"), limit=64) for row in answer.payload if isinstance(row, dict))
        if name
    )


def reactome_overrepresentation(
    http: ReactomeAnalysisHTTPClient,
    symbols: Sequence[str],
    *,
    background: Sequence[str] | None = None,
    from_differential_expression: bool = False,
    fdr_threshold: float = DEFAULT_FDR_THRESHOLD,
    max_terms: int = DEFAULT_MAX_TERMS,
    max_unmapped_fraction: float = 0.1,
    now: Callable[[], datetime] = _utcnow,
) -> Enrichment:
    """Reactome's over-representation analysis for one gene list, with its token kept for re-opening.

    Refuses rather than mislead: fewer than three genes (`GeneListTooSmall`); a list that came out of a
    statistical test (`BackgroundRequired`, because this service cannot take a background); a `background`
    argument at all (`BackgroundNotSupported` - the AnalysisService has no such parameter, verified against
    its own OpenAPI document on 2026-11-06); more than `max_unmapped_fraction` of the inputs unmapped
    (`UnmappedInputs`, naming them). An HTTP failure raises. `status="not_found"` means the analysis ran and
    found nothing, which is an answer.
    """
    if not isinstance(http, ReactomeAnalysisHTTPClient):
        raise TypeError("Reactome enrichment needs a ReactomeAnalysisHTTPClient (see reactome_analysis_client)")
    genes = check_gene_list(symbols)
    threshold = check_fdr_threshold(fdr_threshold)
    limit = check_max_terms(max_terms)
    if background:
        raise BackgroundNotSupported(
            "Refused: Reactome's AnalysisService takes no background gene list (its /identifiers/projection "
            "endpoint accepts only interactors, pageSize, page, sortBy, order, resource, pValue, "
            "includeDisease, min, max and importableOnly), so a background cannot be honoured here. Use "
            "string_enrichment, which does take one, for a list that needs a background."
        )
    require_background_for_statistics(
        from_differential_expression=from_differential_expression,
        background=background,
        service="Reactome's AnalysisService",
    )
    release = reactome_version(http)
    payload = http.post_text(
        ANALYSIS_URL,
        "\n".join([ANALYSIS_HEADER, *genes]),
        {
            "interactors": "false",
            "pageSize": limit,
            "page": 1,
            "sortBy": "ENTITIES_FDR",
            "order": "ASC",
            "resource": "TOTAL",
            "pValue": 1,
            "includeDisease": "true",
        },
    )
    retrieved_at = now()
    if not isinstance(payload, dict):
        raise ValueError("Reactome's AnalysisService returned a body that is not a JSON object")
    summary = payload.get("summary") if isinstance(payload.get("summary"), dict) else {}
    token = _text(summary.get("token"), limit=128)
    n_unmapped = _count(payload.get("identifiersNotFound"))
    unmapped: tuple[str, ...] = ()
    if n_unmapped and token:
        try:
            unmapped = _reactome_not_found(http, check_analysis_token(token))
        except (ValueError, LLMBadRequestError) as exc:  # naming them is best-effort; the count is not
            logger.warning("Reactome's notFound list could not be read (%s)", type(exc).__name__)
    if n_unmapped and n_unmapped / len(genes) > max_unmapped_fraction:
        raise UnmappedInputs(
            f"Refused: Reactome mapped only {len(genes) - n_unmapped} of {len(genes)} submitted "
            f"identifiers. Unmapped: {', '.join(unmapped) or 'not named by the service'}. Correct or drop "
            "them and ask again; the remaining identifiers were not analysed.",
            unmapped=unmapped,
        )
    rows = payload.get("pathways") if isinstance(payload.get("pathways"), list) else []
    terms = sorted(
        (term for term in (_reactome_term(row, release) for row in rows) if term is not None), key=_by_fdr
    )[:limit]
    significant = [term for term in terms if term.significant(threshold)]
    caveats = base_caveats(
        n_genes=len(genes), background_size=None, fdr_threshold=threshold, dropped_categories=None
    )
    caveats.append(TOKEN_NOTE)
    caveats.append(MEMBERSHIP_NOTE)
    caveats.append(
        f"Reactome reported {_count(payload.get('pathwaysFound'))} pathway(s) for this list and the "
        f"{len(terms)} with the lowest FDR were retrieved; a pathway not in this list was not looked at, "
        f"not ruled out, and n_significant ({len(significant)}) counts this retrieved page rather than "
        "every pathway below the threshold."
    )
    for warning in payload.get("warnings") if isinstance(payload.get("warnings"), list) else []:
        text = _text(warning)
        if text:
            caveats.append(f"Reactome's own warning: {quoted(text)}.")
    statements = [enrichment_statement(term, fdr_threshold=threshold) for term in significant[:10]]
    logger.info(
        "Reactome v%s over-representation: %d pathway(s) reported, %d at FDR <= %g, %d identifier(s) unmapped",
        release, _count(payload.get("pathwaysFound")), len(significant), threshold, n_unmapped,
    )
    return Enrichment(
        status="ok" if significant else "not_found",
        source=REACTOME_ANALYSIS_SOURCE,
        source_version=release,
        terms=terms,
        terms_total=_count(payload.get("pathwaysFound")),
        genes_submitted=tuple(genes),
        genes_unmapped=unmapped,
        n_genes_unmapped=n_unmapped,
        background_size=None,
        fdr_threshold=threshold,
        n_significant=len(significant),
        analysis_token=token,
        analysis_url=ANALYSIS_BROWSER_URL.format(token=token) if token else "",
        statements=statements,
        caveats=caveats,
        reasons=[]
        if significant
        else [not_found_statement("Reactome", f"v{release}", len(genes), threshold)],
        retrieved_at=retrieved_at,
        licence=REACTOME_LICENCE,
        commercial_use_ok=REACTOME_COMMERCIAL_USE_OK,
    )


# ------------------------------------------------------------------------------- STRING enrichment


def allowed_category(category: str) -> bool:
    """True for the five categories 18.3 permits; False for everything else, KEGG included."""
    return category in ALLOWED_STRING_CATEGORIES


def _string_term(row: Mapping[str, Any]) -> EnrichedTerm | None:
    """One STRING enrichment row as an `EnrichedTerm`, or None when it is unusable or not allow-listed."""
    category = _text(row.get("category"), limit=64)
    if not allowed_category(category):
        return None
    term_id = _text(row.get("term"), limit=64)
    name = _text(row.get("description"), limit=400) or term_id
    p_value = _probability(row.get("p_value"))
    fdr = _probability(row.get("fdr"))
    if not term_id or p_value is None or fdr is None:
        return None
    taxon = _text(row.get("ncbiTaxonId"), limit=16)
    if taxon and taxon != str(HUMAN_TAXON_ID):
        logger.info("dropping STRING enrichment row %s: taxon %s", term_id, taxon)
        return None
    return EnrichedTerm(
        source="string",
        term_id=term_id,
        name=name,
        category=f"{category} ({STRING_CATEGORY_LABELS.get(category, category)})",
        p_value=p_value,
        fdr=fdr,
        genes_found=_count(row.get("number_of_genes")),
        genes_in_term=_count(row.get("number_of_genes_in_background")),
        # `preferredNames` is used rather than `inputGenes`, which holds STRING ids when a background was
        # supplied and symbols when it was not (verified live).
        genes=_names(row.get("preferredNames")),
        source_version=STRING_VERSION,
    )


def _dropped_categories(rows: Sequence[Mapping[str, Any]]) -> dict[str, int]:
    """How many rows each non-allow-listed category contributed, so the drop is reported, not hidden."""
    dropped: dict[str, int] = {}
    for row in rows:
        category = _text(row.get("category"), limit=64) or "(no category)"
        if not allowed_category(category):
            dropped[category] = dropped.get(category, 0) + 1
    return dropped


def string_enrichment(
    http: StringHTTPClient,
    string_ids: Sequence[str],
    *,
    background: Sequence[str] | None = None,
    from_differential_expression: bool = False,
    species: int = HUMAN_TAXON_ID,
    fdr_threshold: float = DEFAULT_FDR_THRESHOLD,
    max_terms: int = DEFAULT_MAX_TERMS,
    now: Callable[[], datetime] = _utcnow,
) -> Enrichment:
    """STRING's functional enrichment for a list of resolved STRING ids, allow-listed to five categories.

    `background` is a list of STRING ids (the genes the analysis could have returned); it is **required**
    when `from_differential_expression` is true (`BackgroundRequired`). Fewer than three ids raises
    `GeneListTooSmall`. KEGG and every other category outside 18.3's allow-list is dropped here and counted
    in `dropped_categories`. `status="not_found"` means STRING ran the analysis and reports no allow-listed
    term at or below the threshold; an HTTP failure raises.
    """
    if not isinstance(http, StringHTTPClient):
        raise TypeError("STRING enrichment needs a StringHTTPClient (see string_db.string_http_client)")
    ids = check_string_ids(check_gene_list(string_ids))
    taxon = check_species(species)
    threshold = check_fdr_threshold(fdr_threshold)
    limit = check_max_terms(max_terms)
    require_background_for_statistics(
        from_differential_expression=from_differential_expression,
        background=background,
        service=f"STRING v{STRING_VERSION}",
    )
    background_ids = check_string_ids(background) if background else []
    params: dict[str, Any] = {
        "identifiers": IDENTIFIER_SEPARATOR.join(ids),
        "species": taxon,
    }
    if background_ids:
        params["background_string_identifiers"] = IDENTIFIER_SEPARATOR.join(background_ids)
    payload, not_found = http.get_json_or_not_found(STRING_ENRICHMENT_URL, params)
    retrieved_at = now()
    rows: list[Mapping[str, Any]] = []
    if not_found is None:
        if not isinstance(payload, list):
            raise ValueError("STRING enrichment returned a body that is not a JSON array")
        rows = [row for row in payload if isinstance(row, dict)]
    else:
        logger.info("STRING recognised none of the %d submitted id(s): %s", len(ids), not_found)
    terms = sorted((term for term in (_string_term(row) for row in rows) if term is not None), key=_by_fdr)
    significant = [term for term in terms if term.significant(threshold)]
    dropped = _dropped_categories(rows)
    caveats = base_caveats(
        n_genes=len(ids),
        background_size=len(background_ids) or None,
        fdr_threshold=threshold,
        dropped_categories=dropped,
    )
    caveats.append(HUB_BIAS_NOTE)
    caveats.append(
        f"STRING answered with {len(rows)} row(s); {len(terms)} are in an allowed category, "
        f"{len(significant)} of those reach FDR {threshold:g} or below, and the {len(terms[:limit])} with "
        "the lowest FDR are returned."
    )
    reasons: list[str] = []
    if not_found is not None:
        reasons.append(
            f"STRING v{STRING_VERSION} recognises none of the submitted identifiers "
            f"({quoted(not_found)}), so no analysis was run. That is an absence in STRING, not a result."
        )
    elif not significant:
        reasons.append(not_found_statement("STRING", f"v{STRING_VERSION}", len(ids), threshold))
    logger.info(
        "STRING v%s enrichment: %d row(s), %d allow-listed, %d at FDR <= %g, %d row(s) dropped by category",
        STRING_VERSION, len(rows), len(terms), len(significant), threshold, sum(dropped.values()),
    )
    return Enrichment(
        status="ok" if significant else "not_found",
        source=STRING_ENRICHMENT_SOURCE,
        source_version=STRING_VERSION,
        terms=terms[:limit],
        terms_total=len(terms),
        genes_submitted=tuple(ids),
        background_size=len(background_ids) or None,
        fdr_threshold=threshold,
        n_significant=len(significant),
        dropped_categories=dropped,
        statements=[enrichment_statement(term, fdr_threshold=threshold) for term in significant[:10]],
        caveats=caveats,
        reasons=reasons,
        retrieved_at=retrieved_at,
        licence=STRING_LICENCE.licence,
        commercial_use_ok=STRING_LICENCE.commercial_use_ok,
    )


# ------------------------------------------------------------------- network metrics (our own code)


class NodeMetric(BaseModel):
    """Degree, weighted degree and local clustering for one protein, computed here over the edge list."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str = Field(min_length=1, max_length=64)
    string_id: str = Field(min_length=1, max_length=64)
    degree: int = Field(ge=0)
    weighted_degree: float = Field(ge=0.0)
    local_clustering: float = Field(ge=0.0, le=1.0)
    text_mining_driven_edges: int = Field(default=0, ge=0)
    experimental_edges: int = Field(default=0, ge=0)


class NetworkMetrics(BaseModel):
    """Graph statistics over the edges one run retrieved; tier `computational_prediction`.

    The hub-bias caveat is structural: a `NetworkMetrics` cannot be built without it, because a degree read
    without it is read as biology when it is partly a measure of how well studied a protein is.
    """

    model_config = ConfigDict(extra="forbid")

    status: Literal["ok", "not_found"] = "ok"
    n_nodes: int = Field(ge=0)
    n_edges: int = Field(ge=0)
    nodes: list[NodeMetric] = Field(default_factory=list)
    nodes_shown: int = Field(default=0, ge=0)
    required_scores: tuple[int, ...] = ()
    string_version: str = Field(min_length=1, max_length=32)
    caveats: list[str] = Field(default_factory=list)
    reasons: list[str] = Field(default_factory=list)
    evidence_tier: str = PREDICTION_TIER
    licence: str = STRING_LICENCE.licence
    commercial_use_ok: bool = STRING_LICENCE.commercial_use_ok

    @model_validator(mode="after")
    def _hub_bias_is_stated(self) -> NetworkMetrics:
        if not any("hub and literature bias" in caveat for caveat in self.caveats):
            raise ValueError("NetworkMetrics must carry the STRING hub-bias caveat")
        return self


METRICS_NOTE = (
    "Degree, weighted degree and local clustering are computed by this agent over the edges it retrieved, "
    "at the score thresholds those calls used. They are a computational prediction about this subgraph, not "
    "a property of the proteins: a different threshold or one more query changes every number."
)
CLUSTERING_NOTE = (
    "Local clustering is the share of a node's neighbour pairs that are themselves connected in this "
    "retrieved subgraph. A node with fewer than two neighbours has no pairs, and its value is reported as 0."
)


def network_metrics(
    edges: Sequence[Any],
    *,
    top_n: int = 10,
    string_version: str = STRING_VERSION,
    required_scores: Sequence[int] = (),
) -> NetworkMetrics:
    """Degree, weighted degree and local clustering over a STRING edge list, in our own code.

    No graph library: the edge list is small (STRING's API is for occasional access) and a dependency for
    three arithmetic operations is not worth it. Every edge must carry the same STRING version - mixing
    versions raises (contract 18.0) - and the result cannot exist without the hub-bias caveat.
    """
    if isinstance(edges, str) or not isinstance(edges, Sequence):
        raise TypeError("edges must be a sequence of Edge objects")
    if isinstance(top_n, bool) or not isinstance(top_n, int) or not 1 <= top_n <= 50:
        raise ValueError(f"top_n must be an integer between 1 and 50, got {top_n!r}")
    versions = {str(getattr(edge, "string_version", string_version)) for edge in edges}
    if len(versions) > 1:
        raise ValueError(f"edges from more than one STRING version cannot be combined: {sorted(versions)}")
    version = versions.pop() if versions else string_version
    neighbours: dict[str, set[str]] = {}
    names: dict[str, str] = {}
    weights: dict[str, float] = {}
    mined: dict[str, int] = {}
    experimental: dict[str, int] = {}
    seen: set[frozenset[str]] = set()
    for edge in edges:
        a, b = str(edge.string_id_a), str(edge.string_id_b)
        if not a or not b or a == b:
            continue
        pair = frozenset({a, b})
        if pair in seen:  # one undirected edge, however many times a query returned it
            continue
        seen.add(pair)
        names.setdefault(a, str(edge.preferred_name_a) or a)
        names.setdefault(b, str(edge.preferred_name_b) or b)
        neighbours.setdefault(a, set()).add(b)
        neighbours.setdefault(b, set()).add(a)
        for node in (a, b):
            weights[node] = weights.get(node, 0.0) + float(edge.score)
            if getattr(edge, "text_mining_driven", False):
                mined[node] = mined.get(node, 0) + 1
            if float(getattr(edge, "escore", 0.0)) > 0.0:
                experimental[node] = experimental.get(node, 0) + 1
    rows = [
        NodeMetric(
            name=names.get(node, node),
            string_id=node,
            degree=len(linked),
            weighted_degree=round(weights.get(node, 0.0), 4),
            local_clustering=_local_clustering(node, neighbours),
            text_mining_driven_edges=mined.get(node, 0),
            experimental_edges=experimental.get(node, 0),
        )
        for node, linked in neighbours.items()
    ]
    rows.sort(key=lambda row: (-row.degree, -row.weighted_degree, row.name))
    caveats = [METRICS_NOTE, HUB_BIAS_NOTE, CLUSTERING_NOTE]
    return NetworkMetrics(
        status="ok" if rows else "not_found",
        n_nodes=len(rows),
        n_edges=len(seen),
        nodes=rows[:top_n],
        nodes_shown=len(rows[:top_n]),
        required_scores=tuple(sorted({int(score) for score in required_scores})),
        string_version=version,
        caveats=caveats,
        reasons=[]
        if rows
        else [
            "No STRING edge has been retrieved in this run, so there is no network to measure. Run "
            "string_neighbours first; an empty network is not a statement that these proteins have no "
            "partners."
        ],
    )


def _local_clustering(node: str, neighbours: Mapping[str, set[str]]) -> float:
    """The share of a node's neighbour pairs that are connected to each other (0 for fewer than two)."""
    linked = sorted(neighbours.get(node, set()))
    if len(linked) < 2:
        return 0.0
    pairs = len(linked) * (len(linked) - 1) / 2
    connected = sum(
        1
        for index, first in enumerate(linked)
        for second in linked[index + 1 :]
        if second in neighbours.get(first, set())
    )
    return round(connected / pairs, 4)


HUMAN_ONLY_NOTE = f"Human only: every call is made for {HUMAN_SPECIES_NAME} (taxon {HUMAN_TAXON_ID})."
