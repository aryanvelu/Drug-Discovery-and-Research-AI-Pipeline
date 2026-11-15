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
# Characters that can join two alphanumerics into one token ("non-significant", "0.5", "can't", "and/or").
# By the time they are checked the text is normalised, so the typographic apostrophe is already "'" and the
# non-breaking hyphen U+2011 is already U+2010 (NFKC), but all the Unicode hyphens and dashes are listed anyway:
# U+2010 hyphen, U+2011 non-breaking hyphen, U+2012 figure dash, U+2013 en dash, U+2014 em dash,
# U+2015 horizontal bar, and U+2212 minus sign ("non\u2013significant", "non\u2212significant").
_WORD_JOINERS = frozenset("-.,'/’\u2010\u2011\u2012\u2013\u2014\u2015\u2212")
# A number must not be cut out of a signed or compared value: "5 mV" is not "\u22125 mV", "0.05" is not "p < 0.05".
# Checked against the character before a quote that starts with a digit (skipping one space).
_SIGN_CHARS = frozenset("-+\u2212\u00b1<>\u2264\u2265~\u2248")
# NFKC turns U+2026 into "...", so by the time we look, "…" is already "...". U+22EF (midline
# ellipsis) is not changed by NFKC, so it is listed explicitly.
_ELLIPSIS_MARKERS = ("...", "…", "⋯")


def _strip_format_chars(s: str) -> str:
    """Remove invisible format characters (Unicode category Cf: zero-width space/joiner, soft hyphen, BOM, ...)."""
    return "".join(ch for ch in s if unicodedata.category(ch) != "Cf")


def normalize_text(s: str) -> str:
    """Invisible format characters (category Cf) removed, super/subscripts made explicit ("10²" -> "10^2",
    "H₂O" -> "H_2O"), primes to quotes, NFKC, curly quotes to straight, whitespace runs collapsed to one
    space, stripped; dashes untouched."""
    s = _strip_format_chars(s)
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


def _check_ids(cited: Any, known: Any) -> IdCheck:
    """Shared by the chunk and document checks. Never raises, whatever `cited` or `known` is."""
    try:
        cited_list = list(cited)
    except Exception:  # None, an int, an object whose iteration fails: nothing usable was cited
        return IdCheck(ok=False, missing=[], invalid=[repr(cited)])
    valid: list[int] = []
    invalid: list[str] = []
    for item in cited_list:
        # bool is an int subclass: True would silently match chunk 1, so it is invalid too.
        if isinstance(item, int) and not isinstance(item, bool):
            valid.append(item)
        else:
            invalid.append(repr(item))
    try:
        known_set = {r for r in known if isinstance(r, int) and not isinstance(r, bool)}
    except Exception:  # a non-iterable `known` knows nothing, so every cited ID is missing
        known_set = set()
    missing = sorted({c for c in valid if c not in known_set})
    return IdCheck(ok=bool(cited_list) and not invalid and not missing, missing=missing, invalid=invalid)


def check_cited_ids(cited: Iterable[Any], retrieved: Iterable[int]) -> IdCheck:
    """Never raises. ok only if `cited` is non-empty, every item is a plain int and every ID was retrieved.

    `missing` lists the valid ints that were not retrieved (sorted); `invalid` lists the other items by repr.
    A `cited` that is not iterable at all (None, an int, ...) gives ok=False with its repr in `invalid`.
    """
    return _check_ids(cited, retrieved)


def check_cited_documents(cited: Iterable[Any], known: Iterable[int]) -> IdCheck:
    """Same semantics as `check_cited_ids`, for document IDs (metadata citations) against the documents seen."""
    return _check_ids(cited, known)


class QuoteCheck(BaseModel):
    """Result of verifying one quote against its chunk text."""

    ok: bool
    reason: Literal["ok", "empty", "too_long", "ellipsis", "no_text", "not_found"]
    word_count: int


def _strip_wrapping_marks(text: str) -> str:
    """Remove quote marks wrapped around the whole text (input is already normalised, so marks are straight)."""
    while len(text) >= 2 and text[0] in _WRAPPING_MARKS and text[-1] in _WRAPPING_MARKS:
        text = text[1:-1].strip()
    return text


def _continues_word(haystack: str, neighbour: int, beyond: int) -> bool:
    """True if the character at `neighbour` belongs to the same word as the match edge next to it.

    That is the case for a letter or digit, and for a joiner (- . , ' / and the Unicode hyphens, dashes and minus
    sign) with a letter or digit right behind it: "non-significant", "0.5", "can't". A joiner followed by a space
    or the end of the text does not join.
    """
    if not 0 <= neighbour < len(haystack):
        return False
    char = haystack[neighbour]
    if char.isalnum():
        return True
    return char in _WORD_JOINERS and 0 <= beyond < len(haystack) and haystack[beyond].isalnum()


def _preceded_by_sign(haystack: str, start: int) -> bool:
    """True if the text just before `start` (skipping one space) is a sign or comparison character."""
    i = start - 1
    if i >= 0 and haystack[i] == " ":
        i -= 1
    return i >= 0 and haystack[i] in _SIGN_CHARS


def _reference_number_follows(haystack: str, end: int) -> bool:
    """True for a full stop or comma with a digit right behind it at `end`, as in "factors.9" or "risk,12".

    After a word ending in a letter (not a lone letter) this is a citation number flattened into the text.
    """
    return end + 1 < len(haystack) and haystack[end] in ".," and haystack[end + 1].isdigit()


def _cuts_number(needle: str, haystack: str, start: int, end: int) -> bool:
    """True if the match keeps a number's "." or "," at its edge but cuts off the digits beyond it.

    "1," inside "1,234" or "p = 0." inside "p = 0.05" at the end, ",234 patients" or ".05" at the start. The
    edge character is not a letter or digit, so the ordinary boundary check skips that side, and the number
    check would then read a different number ("1") from the quote than the chunk states.
    """
    cut_at_end = (
        len(needle) >= 2 and needle[-1] in ".," and needle[-2].isdigit()
        and end < len(haystack) and haystack[end].isdigit()
    )
    cut_at_start = (
        len(needle) >= 2 and needle[0] in ".," and needle[1].isdigit()
        and start > 0 and haystack[start - 1].isdigit()
    )
    return cut_at_end or cut_at_start


def _on_word_boundaries(needle: str, haystack: str) -> bool:
    """True if some occurrence of `needle` in `haystack` does not start or end in the middle of a word.

    The side is only checked when the quote's own edge character is a letter or digit. A quote that starts with
    a digit must also not be preceded by a sign or comparison character (see `_SIGN_CHARS`). A quote that ends in a
    word (not a lone letter) may stop before a citation number such as the ".9" of "factors.9"; one ending in a digit
    may not ("0.5").
    """
    check_before = needle[0].isalnum()
    check_sign = needle[0].isdigit()
    check_after = needle[-1].isalnum()
    # Not a lone letter, so a one-letter HGVS prefix ("c" of "c.388T>C") is not taken for a word before a citation;
    # "TNF-α" and "Aβ" still are words.
    ends_in_word = needle[-1].isalpha() and len(needle) >= 2 and not needle[-2].isspace()
    start = haystack.find(needle)
    while start != -1:
        end = start + len(needle)
        before_ok = not (check_before and _continues_word(haystack, start - 1, start - 2))
        before_ok = before_ok and not (check_sign and _preceded_by_sign(haystack, start))
        after_ok = not (check_after and _continues_word(haystack, end, end + 1))
        after_ok = after_ok or (ends_in_word and _reference_number_follows(haystack, end))
        if before_ok and after_ok and not _cuts_number(needle, haystack, start, end):
            return True
        start = haystack.find(needle, start + 1)  # step by one so overlapping occurrences are seen too
    return False


def verify_quote(quote: str, chunk_text: str, max_words: int = 40) -> QuoteCheck:
    """Check that `quote` is a short, contiguous, case-sensitive piece of `chunk_text` (both normalised alike).

    The match must start and end on word boundaries, so "significant" does not verify against "insignificant" or
    "non-significant", and "5 mg" does not verify against "0.5 mg" or "\u22125 mg". A quote needs at least one letter or digit.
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
    if not any(ch.isalnum() for ch in cleaned):
        return QuoteCheck(ok=False, reason="no_text", word_count=words)  # punctuation only: would match almost anywhere
    haystack = normalize_text(chunk_text)
    # Fall back to the unstripped text: a quote such as `"a" and "b"` only looks wrapped but is not.
    if not any(_on_word_boundaries(candidate, haystack) for candidate in dict.fromkeys((cleaned, normalized))):
        return QuoteCheck(ok=False, reason="not_found", word_count=words)
    return QuoteCheck(ok=True, reason="ok", word_count=words)
