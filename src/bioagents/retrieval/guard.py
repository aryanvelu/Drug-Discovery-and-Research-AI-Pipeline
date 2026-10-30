"""Citation guard (project rule 5): pure functions that check cited chunk IDs and verbatim quotes."""
from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterable
from typing import Any, Literal

from pydantic import BaseModel

# Curly / low / reversed quotation marks and apostrophes mapped to their straight forms.
# NFKC already maps full-width quotes (U+FF02, U+FF07) to straight ones; it does not touch these.
_QUOTE_MAP = str.maketrans(
    {
        "‘": "'",  # left single quotation mark
        "’": "'",  # right single quotation mark / typographic apostrophe
        "‚": "'",  # single low-9 quotation mark
        "‛": "'",  # single high-reversed-9 quotation mark
        "“": '"',  # left double quotation mark
        "”": '"',  # right double quotation mark
        "„": '"',  # double low-9 quotation mark
        "‟": '"',  # double high-reversed-9 quotation mark
    }
)
# Superscripts and subscripts: NFKC folds them into plain digits/letters ("10²" -> "102"), which would make a
# power of ten indistinguishable from a different number. They are rewritten to explicit forms first.
_SUPERSCRIPT_CHARS = "⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻⁼⁽⁾ⁿⁱ"
_SUBSCRIPT_CHARS = "₀₁₂₃₄₅₆₇₈₉₊₋₌₍₎"
_PLAIN_FOR_SUPERSCRIPT = "0123456789+-=()ni"
_PLAIN_FOR_SUBSCRIPT = "0123456789+-=()"
_SUPERSCRIPT_TABLE = str.maketrans(_SUPERSCRIPT_CHARS, _PLAIN_FOR_SUPERSCRIPT)
_SUBSCRIPT_TABLE = str.maketrans(_SUBSCRIPT_CHARS, _PLAIN_FOR_SUBSCRIPT)
_SUPERSCRIPT_RUN = re.compile(f"[{_SUPERSCRIPT_CHARS}]+")
_SUBSCRIPT_RUN = re.compile(f"[{_SUBSCRIPT_CHARS}]+")
# Prime marks. NFKC turns U+2033 into two U+2032, so these must be mapped before NFKC.
_PRIME_MAP = str.maketrans({"′": "'", "″": '"'})
_WHITESPACE_RUN = re.compile(r"\s+")  # str patterns are Unicode-aware: also matches NBSP, tabs, newlines
_WRAPPING_MARKS = {'"', "'"}
# NFKC turns U+2026 into "...", so by the time we look, "…" is already "...". U+22EF (midline
# ellipsis) is not changed by NFKC, so it is listed explicitly.
_ELLIPSIS_MARKERS = ("...", "…", "⋯")


def normalize_text(s: str) -> str:
    """Super/subscripts made explicit ("10²" -> "10^2", "H₂O" -> "H_2O"), primes to quotes, NFKC, curly quotes
    to straight, whitespace runs collapsed to one space, stripped; dashes untouched."""
    s = _SUPERSCRIPT_RUN.sub(lambda m: "^" + m.group().translate(_SUPERSCRIPT_TABLE), s)
    s = _SUBSCRIPT_RUN.sub(lambda m: "_" + m.group().translate(_SUBSCRIPT_TABLE), s)
    s = s.translate(_PRIME_MAP)
    s = unicodedata.normalize("NFKC", s)
    s = s.translate(_QUOTE_MAP)
    return _WHITESPACE_RUN.sub(" ", s).strip()


class IdCheck(BaseModel):
    """Result of checking cited chunk IDs against the retrieved set."""

    ok: bool
    missing: list[int]
    invalid: list[str] = []  # repr of every cited item that is not a plain int (bool counts as invalid)


def check_cited_ids(cited: Iterable[Any], retrieved: Iterable[int]) -> IdCheck:
    """Never raises. ok only if `cited` is non-empty, every item is a plain int and every ID was retrieved.

    `missing` lists the valid ints that were not retrieved (sorted); `invalid` lists the other items by repr.
    """
    cited_list = list(cited)
    valid: list[int] = []
    invalid: list[str] = []
    for item in cited_list:
        # bool is an int subclass: True would silently match chunk 1, so it is invalid too.
        if isinstance(item, int) and not isinstance(item, bool):
            valid.append(item)
        else:
            invalid.append(repr(item))
    retrieved_set = {r for r in retrieved if isinstance(r, int) and not isinstance(r, bool)}
    missing = sorted({c for c in valid if c not in retrieved_set})
    return IdCheck(ok=bool(cited_list) and not invalid and not missing, missing=missing, invalid=invalid)


class QuoteCheck(BaseModel):
    """Result of verifying one quote against its chunk text."""

    ok: bool
    reason: Literal["ok", "empty", "too_long", "ellipsis", "not_found"]
    word_count: int


def _strip_wrapping_marks(text: str) -> str:
    """Remove quote marks wrapped around the whole text (input is already normalised, so marks are straight)."""
    while len(text) >= 2 and text[0] in _WRAPPING_MARKS and text[-1] in _WRAPPING_MARKS:
        text = text[1:-1].strip()
    return text


def _on_word_boundaries(needle: str, haystack: str) -> bool:
    """True if some occurrence of `needle` in `haystack` does not start or end in the middle of a word.

    The side is only checked when the quote's own edge character is a letter or digit.
    """
    check_before = needle[0].isalnum()
    check_after = needle[-1].isalnum()
    start = haystack.find(needle)
    while start != -1:
        end = start + len(needle)
        before_ok = not (check_before and start > 0 and haystack[start - 1].isalnum())
        after_ok = not (check_after and end < len(haystack) and haystack[end].isalnum())
        if before_ok and after_ok:
            return True
        start = haystack.find(needle, start + 1)  # step by one so overlapping occurrences are seen too
    return False


def verify_quote(quote: str, chunk_text: str, max_words: int = 40) -> QuoteCheck:
    """Check that `quote` is a short, contiguous, case-sensitive piece of `chunk_text` (both normalised alike).

    The match must start and end on word boundaries, so "significant" does not verify against "insignificant".
    """
    if max_words < 1:
        raise ValueError("max_words must be >= 1")
    normalized = normalize_text(quote)
    cleaned = _strip_wrapping_marks(normalized)
    words = len(cleaned.split())
    if not cleaned:
        return QuoteCheck(ok=False, reason="empty", word_count=0)
    if words > max_words:
        return QuoteCheck(ok=False, reason="too_long", word_count=words)
    if any(marker in cleaned for marker in _ELLIPSIS_MARKERS):
        return QuoteCheck(ok=False, reason="ellipsis", word_count=words)
    haystack = normalize_text(chunk_text)
    # Fall back to the unstripped text: a quote such as `"a" and "b"` only looks wrapped but is not.
    if not any(_on_word_boundaries(candidate, haystack) for candidate in dict.fromkeys((cleaned, normalized))):
        return QuoteCheck(ok=False, reason="not_found", word_count=words)
    return QuoteCheck(ok=True, reason="ok", word_count=words)
