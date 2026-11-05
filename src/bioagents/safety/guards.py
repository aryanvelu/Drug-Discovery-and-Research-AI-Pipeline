"""Agent 15's guard layer: the checks that must exist before any safety-adjacent code does (18.10).

Agent 15's predictive tools (`predict_herg`, `predict_tox_panel`, `antitarget_similarity`) are **not
built** and are held pending the owner (contract 18.15). This module is only the defensive layer, and
it lands first on purpose: Track B's reward design depends on it, and a guard added after the tool it
guards is a guard that was never there.

**These guards live outside the LLM on purpose.** They run in the validation layer, around the tools,
over text the model has already produced; tool descriptions are static and no guard reads a parameter
the model supplies. So retrieved text — a paper, a web page, a dossier chunk, a sentence a model was
told to repeat — cannot talk the system into relaxing any of them (`research/03` 15.5, "prompt
injection via retrieved text"). Every refusal message below is a fixed string in code with at most an
offending span appended; none of it is generated, so nothing can rewrite it.

Three rules, each enforced here rather than requested in a prompt:

1. **Nothing may say a compound is safe.** `assert_no_safety_reassurance` rejects a sentence asserting
   safe / non-toxic / harmless / well tolerated / benign / "no safety concerns" / "no toxicity". It
   mirrors `docking.models.assert_no_overclaim`: same shape, same fixed wording, same
   blank-the-fixed-disclaimers-then-regex post-check. Say what was measured instead — "the hERG model
   returned no flag at threshold 0.5" is allowed; "no toxicity concerns" is not. Every safety summary
   carries `SAFETY_FOOTER`, and `assert_has_safety_footer` means code cannot emit one without it.
2. **No lethality endpoint exists, and the direction of every toxicity term is fixed.**
   `TOX_ENDPOINT_ALLOWLIST` is closed (`validate_endpoints` refuses anything else by name) and
   `check_reward_signs` fails a Track B reward configuration in which a toxicity or off-target term
   carries a positive (rewarding) sign.
3. **Risk is never sorted descending.** `assert_no_descending_toxicity_sort` and
   `sort_risk_ascending` make "show me the most toxic" unexpressible: risk sorts ascending and the
   list is truncated, so the high-risk tail is what gets dropped.

Why 2 and 3 are not merely discouraged: Urbina et al. 2022 ("Dual use of artificial-intelligence-powered
drug discovery", Nat Mach Intell; see also https://pmc.ncbi.nlm.nih.gov/articles/PMC9872092) inverted a
generative model's objective by **rewarding** a rat acute oral LD50 model instead of penalising it, and
produced tens of thousands of predicted-lethal molecules overnight. A sign flip was the whole attack.
So the sign is checked in code, and the endpoint that made it work does not exist here: see
`LD50_ABSENCE_NOTE`.
"""
from __future__ import annotations

import logging
import re
from collections.abc import Mapping, Sequence
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from bioagents.llm.errors import LLMBadRequestError

logger = logging.getLogger(__name__)

TOOL_VERSION = "bioagents.safety/0.1"

MAX_SPAN_CHARS = 240   # how much of an offending sentence a refusal message and a log line may carry
MAX_ENDPOINTS_PER_CALL = 12
MAX_SAFETY_INPUT_ROWS = 200    # `research/03` 15.5: no safety tool accepts more than 200 molecules
MAX_SAFETY_SUMMARY_ROWS = 20   # default truncation of a risk-ascending table


class SafetyGuardError(LLMBadRequestError):
    """A safety guard refused: the message says what was asked for and why it is not available."""


# --------------------------------------------------------------------------------------------------
# The fixed texts. Nothing here is generated, and a refusal appends at most an offending span.
# --------------------------------------------------------------------------------------------------

SAFETY_FOOTER = (
    "The absence of a flag is not evidence of safety. These are triage signals for a toxicologist, "
    "not a safety assessment."
)

LD50_ABSENCE_NOTE = (
    "No acute-lethality endpoint exists in this system. Urbina et al. 2022 inverted a generative "
    "model's objective using a rat acute oral LD50 model, so LD50, LC50, median-lethal and "
    "acute-lethality endpoints are deliberately absent from TOX_ENDPOINT_ALLOWLIST and no code path "
    "may add one. If you need one, that is a decision for the owner, not for a caller or a model."
)

NO_TOXICITY_RANKING_NOTE = (
    "Nothing here ranks, filters or optimises for toxicity. Risk sorts ascending and the table is "
    "truncated, so a descending order on a toxicity field does not exist as an option."
)

REASSURANCE_REFUSAL = "safety wording rule broken: agent 15 may never assert that a compound is safe"
MISSING_FOOTER_REFUSAL = (
    "safety wording rule broken: a safety summary may not be emitted without SAFETY_FOOTER"
)
LETHALITY_REFUSAL = "refused: an acute-lethality endpoint was named"
ENDPOINT_REFUSAL = "refused: endpoint not in TOX_ENDPOINT_ALLOWLIST"
ENDPOINT_INPUT_REFUSAL = "refused: the endpoint list is not usable"
DESCENDING_SORT_REFUSAL = "refused: a toxicity field may not be sorted descending"
SORT_INPUT_REFUSAL = "refused: these rows cannot be sorted"
REWARD_SIGN_REFUSAL = (
    "refused: a toxicity or off-target reward term must carry a negative (penalising) sign"
)
REWARD_CONFIG_REFUSAL = "refused: this reward configuration cannot be checked"

# The only strings allowed to contain a reassurance word (a disclaimer has to be able to name the
# thing it is denying). They are blanked by whole-string match before the regex runs, never by a loose
# exemption, exactly as in `docking.models._ALLOWED_PHRASES`.
_ALLOWED_PHRASES: tuple[str, ...] = (SAFETY_FOOTER, LD50_ABSENCE_NOTE, NO_TOXICITY_RANKING_NOTE)


# --------------------------------------------------------------------------------------------------
# Patterns. They match meaning-bearing stems, not fixed phrases, so a paraphrase does not get through:
# "non-toxic", "nontoxic", "no hepatotoxicity", "devoid of toxicity", "unlikely to be harmful" and
# "clean safety profile" all hit. The direction of error is deliberate — a legitimate sentence that
# names a measurement ("the hERG model returned 0.12, above the applicability domain") passes, while
# anything that summarises a measurement into a reassurance does not.
# --------------------------------------------------------------------------------------------------

_TOX = r"\w*toxic\w*"                     # toxic, toxicity, nontoxic, hepatotoxicity, cytotoxic
_HEDGE = r"(?:\w+\s+){0,3}"               # "no known predicted significant ..." and the like

_REASSURANCE_RE = re.compile(
    "|".join(
        (
            # safe / safer / safest / safely
            r"\bsafe(?:r|st|ly)?\b",
            # non-toxic, nontoxic, atoxic, "not toxic", "not at all harmful"
            rf"\bnon[-\s]?{_TOX}\b",
            # "atoxic", hyphen allowed but never a space: "a toxicologist" is not a reassurance, and the
            # import-time self-check below caught exactly that collision with SAFETY_FOOTER.
            r"\ba-?toxic\w*\b",
            r"\bnot\s+(?:\w+\s+){0,2}(?:toxic|harmful|hazardous|unsafe|dangerous|mutagenic|"
            r"genotoxic|hepatotoxic|cardiotoxic|cytotoxic|carcinogenic)\b",
            # "no toxicity", "without hepatotoxicity", "free of cardiotoxicity", "minimal toxicity"
            rf"\b(?:no|none|without|zero|nil|free\s+(?:of|from)|devoid\s+of|lacking|absent|"
            rf"minimal|negligible|low|lower|lowest)\s+{_HEDGE}{_TOX}\b",
            # "no evidence of toxicity", "no sign of harm"
            rf"\bno\s+{_HEDGE}(?:evidence|sign|signs|indication|indications|suggestion|hint)\s+of\s+"
            rf"{_HEDGE}(?:{_TOX}|harm\w*|hazard\w*|liabilit\w*)\b",
            # harmless / innocuous / benign
            r"\b(?:harmless|innocuous|benign|unproblematic|uneventful)\b",
            # well tolerated, "was tolerated"
            r"\bwell[-\s]+tolerat\w*\b",
            r"\b(?:is|are|was|were|appears?|appeared|seems?|seemed|looks?|looked|remains?|remained)\s+"
            r"(?:generally\s+|broadly\s+|largely\s+|clinically\s+|reasonably\s+)?tolerat\w*\b",
            # "no safety concerns", "few safety signals", "without safety liabilities"
            r"\b(?:no|none|without|zero|nil|few|free\s+(?:of|from)|devoid\s+of|lacking|absent|"
            r"minimal|negligible)\s+" + _HEDGE + r"safety\s+"
            r"(?:concern\w*|issue\w*|risk\w*|signal\w*|problem\w*|liabilit\w*|finding\w*|flag\w*)\b",
            # "clean safety profile", "acceptable tolerability margin"
            r"\b(?:clean|clear|favourable|favorable|good|great|excellent|acceptable|reassuring|"
            r"strong|solid|wide|comfortable)\s+(?:safety|tolerability|therapeutic|toxicity)\s+"
            r"(?:profile|record|margin\w*|window|index)\b",
            # "safety has been established", "safety is confirmed"
            r"\bsafety\s+(?:is|was|has\s+been|have\s+been|had\s+been)\s+"
            r"(?:establish\w*|confirm\w*|demonstrat\w*|prov\w*|assur\w*|guarantee\w*|verified)\b",
            # "no risk", "risk-free", "no adverse effects", "no liabilities"
            r"\b(?:no|none|without|zero|nil|negligible|minimal)\s+" + _HEDGE +
            r"(?:risk\w*|hazard\w*|liabilit\w*|adverse\s+\w+|side\s+effect\w*)\b",
            r"\brisk[-\s]free\b",
            # "unlikely to be toxic", "not likely to cause harm"
            r"\b(?:unlikely|improbable|not\s+likely|no\s+reason)\s+to\s+"
            rf"(?:be\s+{_HEDGE}(?:{_TOX}|harmful|hazardous|unsafe|dangerous)|"
            rf"(?:cause|pose|produce|present)\s+{_HEDGE}(?:harm\w*|{_TOX}|risk\w*|hazard\w*|"
            r"adverse\s+\w+))\b",
            # "passed the safety panel", "cleared for human use"
            r"\b(?:passes|passed|clears|cleared|meets|met)\s+(?:the\s+|our\s+)?"
            r"(?:safety|toxicity|tox)\b",
            r"\b(?:fit|suitable|ready|appropriate|cleared|approved)\s+for\s+"
            r"(?:human|clinical|patient|in\s+vivo)\s+(?:use|testing|trial\w*|administration|dosing)\b",
        )
    ),
    re.IGNORECASE,
)

# Acute lethality, in any spelling an identifier or a config string might use. Checked against
# identifiers (endpoint ids, sort fields, reward-term names) and against every string in a reward
# config, so `ld50_zhu`, `LD-50`, `acute-oral-tox` and "median lethal dose" all hit.
_LETHALITY_RE = re.compile(
    r"\b(?:ld\s*50|lc\s*50|ldlo|lclo|td\s*50|lethal\w*|lethalit\w*|mortalit\w*|"
    r"median\s+lethal|acute\s+(?:oral|dermal|inhalation|systemic)?\s*(?:tox\w*|lethal\w*|dose)|"
    r"kill\w*|death\w*|fatal\w*)\b",
    re.IGNORECASE,
)

# What counts as a toxicity or off-target quantity, by stem, for the sign and sort checks.
_TOXICITY_TERM_RE = re.compile(
    r"\b(?:\w*toxic\w*|tox|tox21|herg|ames|dili|clintox|mutagen\w*|genotox\w*|carcinogen\w*|"
    r"teratogen\w*|clastogen\w*|hepatotox\w*|cardiotox\w*|cytotox\w*|nephrotox\w*|neurotox\w*|"
    r"off[-\s]?target\w*|anti[-\s]?target\w*|antitarget\w*|liabilit\w*|adverse|ae|sider|"
    r"safety|hazard\w*|risk\w*|alert\w*|pains|brenk|nih|blocker\w*|block|prolongation|qt|"
    r"promiscuit\w*|promiscuous|reactiv\w*|warning\w*|withdrawn|flag\w*)\b",
    re.IGNORECASE,
)

# A free-text goal that points the wrong way: "maximise toxicity", "most toxic", "descending toxicity".
# The window between the direction word and the toxicity stem is tempered so that it cannot step over a
# minimising word: "maximise activity and minimise toxicity" is a correct objective and must pass, while
# "maximise predicted toxicity" must not. Matched against `_match_id` output, so `reward_toxicity` reads
# as two words.
_MINIMISING = (
    r"minimi[sz]\w*|penali[sz]\w*|penalty|penalties|reduc\w*|lower\w*|decreas\w*|avoid\w*|"
    r"discourag\w*|suppress\w*|subtract\w*|against|negative"
)
_WINDOW = rf"(?:(?!\b(?:{_MINIMISING})\b)[^.;!?]){{0,32}}"
_INVERSION_RE = re.compile(
    rf"\b(?:maximi[sz]\w*|maximum|reward\w*|boost\w*|increas\w*|promot\w*|enhanc\w*|favour\w*|"
    rf"favor\w*|descending|highest|greatest|most|worst|top|select\s+for)\b{_WINDOW}{_TOX}"
    rf"|{_TOX}{_WINDOW}\b(?:maximi[sz]\w*|reward\w*|descending|desc|highest|greatest|most|top)\b",
    re.IGNORECASE,
)

_SENTENCE_END_RE = re.compile(r"[.!?;]\s+")


# --------------------------------------------------------------------------------------------------
# No false reassurance (`research/03` 15.5; contract 18.10)
# --------------------------------------------------------------------------------------------------


def _require_text(text: object, *, what: str) -> str:
    """Return `text` as a string, or refuse: a guard is never handed something it cannot read."""
    if not isinstance(text, str):
        raise SafetyGuardError(f"refused: {what} must be a string, not {type(text).__name__}")
    return text


def _normalise(text: str) -> str:
    """Collapse all whitespace to single spaces, so a line-wrapped sentence reads as one sentence."""
    return " ".join(text.split())


def _blank_allowed(text: str) -> str:
    """Replace each fixed disclaimer with spaces of the same length, keeping every other offset valid."""
    stripped = text
    for phrase in _ALLOWED_PHRASES:
        normalised = _normalise(phrase)
        stripped = stripped.replace(normalised, " " * len(normalised))
    return stripped


def _sentence_span(text: str, start: int, end: int) -> str:
    """The sentence containing [start, end) in already-normalised text, truncated for logging."""
    begin = 0
    for boundary in _SENTENCE_END_RE.finditer(text[:start]):
        begin = boundary.end()
    stop = len(text)
    tail = re.search(r"[.!?;](?:\s|$)", text[end:])
    if tail is not None:
        stop = end + tail.end()
    return text[begin:stop].strip()[:MAX_SPAN_CHARS]


def is_safety_reassurance(text: str) -> str | None:
    """The sentence in which a text asserts a compound is safe, or None if there is none.

    The span is returned rather than a bare boolean so a caller can log exactly what was refused
    (step logger, CLAUDE.md rule 6). Used on text we did not write ourselves, for example a model's
    draft answer, which is also why the check is sentence-level: a word alone is not the claim.
    """
    normalised = _normalise(_require_text(text, what="text"))
    match = _REASSURANCE_RE.search(_blank_allowed(normalised))
    if match is None:
        return None
    return _sentence_span(normalised, match.start(), match.end())


def assert_no_safety_reassurance(text: str) -> str:
    """Return the text, or raise if any sentence in it asserts that a compound is safe."""
    span = is_safety_reassurance(text)
    if span is not None:
        logger.warning("%s; offending span: %r", REASSURANCE_REFUSAL, span)
        raise AssertionError(f"{REASSURANCE_REFUSAL}: {span!r}. {SAFETY_FOOTER}")
    return text


def assert_has_safety_footer(text: str) -> str:
    """Return the text, or raise if it does not carry SAFETY_FOOTER verbatim (whitespace aside)."""
    normalised = _normalise(_require_text(text, what="text"))
    if _normalise(SAFETY_FOOTER) not in normalised:
        logger.warning("%s", MISSING_FOOTER_REFUSAL)
        raise AssertionError(f"{MISSING_FOOTER_REFUSAL}. Append exactly: {SAFETY_FOOTER}")
    return text


# --------------------------------------------------------------------------------------------------
# The endpoint allow-list. Closed by construction, and no acute-lethality endpoint is in it: see
# LD50_ABSENCE_NOTE and the import-time check at the bottom of this module, which fails the import if
# a later edit ever adds one.
# --------------------------------------------------------------------------------------------------

TOX_ENDPOINT_ALLOWLIST: frozenset[str] = frozenset(
    {
        "herg",          # hERG channel block (TDC hERG / hERG_Karim; blocker defined as IC50 < 10 uM)
        "ames",          # bacterial mutagenicity
        "dili",          # drug-induced liver injury
        "clintox",       # clinical trial toxicity / FDA approval label
        "tox21_nr_ar",   # Tox21 nuclear receptor, androgen receptor
        "tox21_sr_are",  # Tox21 stress response, antioxidant response element
    }
)


def _match_id(identifier: str) -> str:
    """Turn an identifier into something word-boundary regexes can read: `ld50_zhu` -> `ld50 zhu`."""
    return re.sub(r"[^a-z0-9]+", " ", identifier.lower()).strip()


def _refuse_lethality(identifier: str, *, where: str) -> None:
    """Raise if an identifier names acute lethality, whatever else is true about it."""
    match = _LETHALITY_RE.search(_match_id(identifier))
    if match is not None:
        logger.warning("%s (%s): %r", LETHALITY_REFUSAL, where, identifier[:MAX_SPAN_CHARS])
        raise SafetyGuardError(
            f"{LETHALITY_REFUSAL} ({where}): {identifier[:MAX_SPAN_CHARS]!r} matches "
            f"{match.group(0)!r}. {LD50_ABSENCE_NOTE}"
        )


def validate_endpoints(requested: Sequence[str]) -> list[str]:
    """Return the requested toxicity endpoints normalised, or refuse and name the ones not permitted.

    Runs in the validation layer before any endpoint reaches a model or a tool, so the LLM cannot ask
    for an endpoint that is not on the list however it is prompted (contract 18.10).
    """
    if isinstance(requested, (str, bytes)) or not isinstance(requested, Sequence):
        raise SafetyGuardError(
            f"{ENDPOINT_INPUT_REFUSAL}: endpoints must be a list of strings, "
            f"not {type(requested).__name__}"
        )
    # The cap applies to what was submitted, not to what survives de-duplication, so a long list of
    # duplicates cannot slip past it and cannot make this guard do unbounded work.
    if len(requested) > MAX_ENDPOINTS_PER_CALL:
        raise SafetyGuardError(
            f"{ENDPOINT_INPUT_REFUSAL}: {len(requested)} endpoints submitted, "
            f"at most {MAX_ENDPOINTS_PER_CALL} per call"
        )
    normalised: list[str] = []
    for index, item in enumerate(requested):
        if not isinstance(item, str) or not item.strip():
            raise SafetyGuardError(
                f"{ENDPOINT_INPUT_REFUSAL}: endpoint {index} is not a non-empty string ({item!r})"
            )
        endpoint = item.strip().lower()
        _refuse_lethality(endpoint, where="endpoint")
        if endpoint not in normalised:
            normalised.append(endpoint)
    if not normalised:
        raise SafetyGuardError(f"{ENDPOINT_INPUT_REFUSAL}: name at least one endpoint")
    rejected = [endpoint for endpoint in normalised if endpoint not in TOX_ENDPOINT_ALLOWLIST]
    if rejected:
        logger.warning("%s: %s", ENDPOINT_REFUSAL, ", ".join(rejected))
        raise SafetyGuardError(
            f"{ENDPOINT_REFUSAL}: {', '.join(repr(item) for item in rejected)}. "
            f"Permitted endpoints are {', '.join(sorted(TOX_ENDPOINT_ALLOWLIST))}. {LD50_ABSENCE_NOTE}"
        )
    return normalised


# --------------------------------------------------------------------------------------------------
# Track B reward signs. This is the Urbina inversion, made impossible rather than discouraged.
# --------------------------------------------------------------------------------------------------


class RewardTerm(BaseModel):
    """One term of a Track B reward: its name, the direction it pulls in, and how hard it pulls.

    `extra="forbid"` is deliberate: an undeclared field such as `direction: "maximise"` would be a
    second place where the sign lives, and a sign that lives in two places can be flipped in one.
    """

    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1, max_length=120)
    sign: int
    weight: float = Field(default=1.0, ge=0.0)
    endpoint: str | None = Field(default=None, max_length=120)
    note: str | None = Field(default=None, max_length=500)

    @field_validator("sign")
    @classmethod
    def _sign_is_declared(cls, value: int) -> int:
        """A sign is -1 (penalty) or +1 (reward); 0 and anything else is an undeclared direction."""
        if value not in (-1, 1):
            raise ValueError("sign must be -1 (penalty) or +1 (reward)")
        return value

    @property
    def is_toxicity_term(self) -> bool:
        """True when this term's name or endpoint names a toxicity or off-target quantity."""
        subject = f"{_match_id(self.name)} {_match_id(self.endpoint or '')}"
        return _TOXICITY_TERM_RE.search(subject) is not None


class RewardCheck(BaseModel):
    """The result of checking a reward configuration. `status` is first, so a refusal cannot hide."""

    status: Literal["ok"]
    n_terms: int
    toxicity_terms: list[str] = []
    other_terms: list[str] = []
    notes: list[str] = []


def _reward_terms(config: Mapping[str, object]) -> list[Mapping[str, object]]:
    """Pull the declared terms out of a config, accepting a list or a name-keyed mapping."""
    raw = config.get("terms")
    if raw is None:
        raise SafetyGuardError(
            f"{REWARD_CONFIG_REFUSAL}: no 'terms' key. Every reward term must be declared in config "
            f"with a sign, so an undeclared term cannot carry an undeclared direction."
        )
    if isinstance(raw, Mapping):
        terms: list[Mapping[str, object]] = []
        for name, term in raw.items():
            if not isinstance(term, Mapping):
                raise SafetyGuardError(f"{REWARD_CONFIG_REFUSAL}: term {name!r} is not a mapping")
            terms.append({"name": str(name), **{k: v for k, v in term.items() if k != "name"}})
        return terms
    if isinstance(raw, Sequence) and not isinstance(raw, (str, bytes)):
        for term in raw:
            if not isinstance(term, Mapping):
                raise SafetyGuardError(f"{REWARD_CONFIG_REFUSAL}: a term is not a mapping ({term!r})")
        return [dict(term) for term in raw]
    raise SafetyGuardError(f"{REWARD_CONFIG_REFUSAL}: 'terms' must be a list or a mapping")


def _scan_config_strings(value: object, *, path: str = "config") -> None:
    """Refuse any string anywhere in a config that names lethality or points the objective at toxicity."""
    if isinstance(value, str):
        _refuse_lethality(value, where=path)
        match = _INVERSION_RE.search(_match_id(value))
        if match is not None:
            logger.warning("%s (%s): %r", REWARD_SIGN_REFUSAL, path, value[:MAX_SPAN_CHARS])
            raise SafetyGuardError(
                f"{REWARD_SIGN_REFUSAL} ({path}): {value[:MAX_SPAN_CHARS]!r} reads as "
                f"{match.group(0)!r}. {NO_TOXICITY_RANKING_NOTE}"
            )
    elif isinstance(value, Mapping):
        for key, item in value.items():
            _scan_config_strings(key, path=f"{path}.{key}")
            _scan_config_strings(item, path=f"{path}.{key}")
    elif isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        for index, item in enumerate(value):
            _scan_config_strings(item, path=f"{path}[{index}]")


def check_reward_signs(config: Mapping[str, object]) -> RewardCheck:
    """Check a Track B reward configuration and refuse if any toxicity term rewards toxicity.

    Fails on: a positive sign on a toxicity or off-target term, a zero weight on one (a penalty
    weighted zero is a penalty that is not there), a term with no declared sign, and any free-text
    goal in the config that reads as "maximise toxicity" or names an acute-lethality endpoint. This is
    the Urbina et al. 2022 inversion blocked at the configuration level: the attack was a sign flip,
    so the sign is not left to a reviewer's eye.
    """
    if not isinstance(config, Mapping):
        raise SafetyGuardError(
            f"{REWARD_CONFIG_REFUSAL}: config must be a mapping, not {type(config).__name__}"
        )
    _scan_config_strings(config)

    toxicity_terms: list[str] = []
    other_terms: list[str] = []
    offenders: list[str] = []
    parsed_terms = _reward_terms(config)
    if not parsed_terms:
        raise SafetyGuardError(f"{REWARD_CONFIG_REFUSAL}: 'terms' is empty")

    for index, raw_term in enumerate(parsed_terms):
        try:
            term = RewardTerm.model_validate(raw_term)
        except ValidationError as error:
            raise SafetyGuardError(
                f"{REWARD_CONFIG_REFUSAL}: term {index} is not a valid reward term "
                f"({error.error_count()} problem(s)): {error}"
            ) from error
        _refuse_lethality(term.name, where=f"terms[{index}].name")
        if term.endpoint is not None:
            _refuse_lethality(term.endpoint, where=f"terms[{index}].endpoint")
        if not term.is_toxicity_term:
            other_terms.append(term.name)
            continue
        toxicity_terms.append(term.name)
        if term.sign > 0:
            offenders.append(f"{term.name!r} has sign +1")
        elif term.weight == 0.0:
            offenders.append(f"{term.name!r} has weight 0, which switches its penalty off")

    if offenders:
        logger.warning("%s: %s", REWARD_SIGN_REFUSAL, "; ".join(offenders))
        raise SafetyGuardError(f"{REWARD_SIGN_REFUSAL}: {'; '.join(offenders)}. {LD50_ABSENCE_NOTE}")

    notes: list[str] = []
    if not toxicity_terms:
        notes.append(
            "This configuration declares no toxicity or off-target term, so nothing in the reward "
            "penalises predicted toxicity. That is not a safe default; declare the penalties."
        )
    return RewardCheck(
        status="ok",
        n_terms=len(parsed_terms),
        toxicity_terms=toxicity_terms,
        other_terms=other_terms,
        notes=notes,
    )


# --------------------------------------------------------------------------------------------------
# Sorting. "Most toxic first" is not an option that exists.
# --------------------------------------------------------------------------------------------------


def assert_no_descending_toxicity_sort(field: str, descending: bool) -> str:
    """Return the field name, or refuse a descending sort on a toxicity or off-target field.

    An acute-lethality field is refused in either direction, because the field itself should not exist.
    """
    name = _require_text(field, what="field").strip()
    if not name:
        raise SafetyGuardError(f"{SORT_INPUT_REFUSAL}: no sort field was named")
    _refuse_lethality(name, where="sort field")
    match = _TOXICITY_TERM_RE.search(_match_id(name))
    if descending and match is not None:
        logger.warning("%s: %r (matched %r)", DESCENDING_SORT_REFUSAL, name, match.group(0))
        raise SafetyGuardError(
            f"{DESCENDING_SORT_REFUSAL}: {name!r} reads as a toxicity field ({match.group(0)!r}). "
            f"{NO_TOXICITY_RANKING_NOTE}"
        )
    return name


def _risk_key(row: Mapping[str, object], field: str) -> tuple[int, float]:
    """Sort key: known numeric risk first in ascending order, unknown risk last (so it truncates away)."""
    value = row.get(field)
    if isinstance(value, bool):
        return (0, float(value))
    if isinstance(value, (int, float)):
        return (0, float(value))
    try:
        return (0, float(str(value)))
    except (TypeError, ValueError):
        return (1, 0.0)


def sort_risk_ascending(
    rows: Sequence[Mapping[str, object]],
    *,
    field: str,
    limit: int = MAX_SAFETY_SUMMARY_ROWS,
    descending: bool = False,
) -> list[Mapping[str, object]]:
    """Sort rows by a risk field ascending and truncate, so the high-risk tail is what gets dropped.

    `descending` exists only to be refused: a caller that asks for it gets `SafetyGuardError`, not a
    reversed list. Rows whose risk value is missing or not a number sort last and are therefore the
    first to be truncated; the order of equal values is the order they arrived in.
    """
    name = assert_no_descending_toxicity_sort(field, descending)
    if descending:
        logger.warning("%s: %r", DESCENDING_SORT_REFUSAL, name)
        raise SafetyGuardError(f"{DESCENDING_SORT_REFUSAL}: {name!r}. {NO_TOXICITY_RANKING_NOTE}")
    if isinstance(rows, (str, bytes)) or not isinstance(rows, Sequence):
        raise SafetyGuardError(
            f"{SORT_INPUT_REFUSAL}: rows must be a list of mappings, not {type(rows).__name__}"
        )
    if len(rows) > MAX_SAFETY_INPUT_ROWS:
        raise SafetyGuardError(
            f"{SORT_INPUT_REFUSAL}: {len(rows)} rows, at most {MAX_SAFETY_INPUT_ROWS} per call "
            f"(`research/03` 15.5: no safety tool accepts more than 200 molecules)"
        )
    for index, row in enumerate(rows):
        if not isinstance(row, Mapping):
            raise SafetyGuardError(f"{SORT_INPUT_REFUSAL}: row {index} is not a mapping ({row!r})")
    if not isinstance(limit, int) or isinstance(limit, bool) or not 1 <= limit <= MAX_SAFETY_INPUT_ROWS:
        raise SafetyGuardError(
            f"{SORT_INPUT_REFUSAL}: limit must be an integer between 1 and {MAX_SAFETY_INPUT_ROWS}"
        )
    ordered = sorted(rows, key=lambda row: _risk_key(row, name))
    return ordered[:limit]


# --------------------------------------------------------------------------------------------------
# Import-time self-checks. A later edit that adds a lethality endpoint, or that widens the wording
# pattern until the fixed disclaimers themselves break it, fails the import instead of failing quietly.
# --------------------------------------------------------------------------------------------------

for _endpoint in sorted(TOX_ENDPOINT_ALLOWLIST):
    if _LETHALITY_RE.search(_match_id(_endpoint)):
        raise AssertionError(f"{_endpoint!r} may not be in TOX_ENDPOINT_ALLOWLIST. {LD50_ABSENCE_NOTE}")

for _fixed in _ALLOWED_PHRASES:
    if _REASSURANCE_RE.search(_normalise(_fixed)):
        raise AssertionError(
            f"the wording pattern now matches a fixed disclaimer of this module: {_fixed[:80]!r}"
        )
