"""Citation guard (project rule 5): pure functions that check cited chunk IDs and verbatim quotes."""
from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterable
from typing import Literal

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
_WHITESPACE_RUN = re.compile(r"\s+")  # str patterns are Unicode-aware: also matches NBSP, tabs, newlines
_WRAPPING_MARKS = {'"', "'"}
# NFKC turns U+2026 into "...", so by the time we look, "…" is already "...". U+22EF (midline
# ellipsis) is not changed by NFKC, so it is listed explicitly.
_ELLIPSIS_MARKERS = ("...", "…", "⋯")


def normalize_text(s: str) -> str:
    """NFKC, curly quotes to straight, whitespace runs collapsed to one space, stripped; dashes untouched."""
    s = unicodedata.normalize("NFKC", s)
    s = s.translate(_QUOTE_MAP)
    return _WHITESPACE_RUN.sub(" ", s).strip()


class IdCheck(BaseModel):
    """Result of checking cited chunk IDs against the retrieved set."""

    ok: bool
    missing: list[int]


def check_cited_ids(cited: Iterable[int], retrieved: Iterable[int]) -> IdCheck:
    """ok only if `cited` is non-empty and every cited ID was retrieved; `missing` lists the others, sorted."""
    cited_list = list(cited)
    for item in cited_list:
        # bool is an int subclass: True would silently match chunk 1, so it is refused too.
        if isinstance(item, bool) or not isinstance(item, int):
            raise TypeError(f"cited chunk IDs must be int, got {type(item).__name__}")
    retrieved_set = {r for r in retrieved if isinstance(r, int) and not isinstance(r, bool)}
    missing = sorted({c for c in cited_list if c not in retrieved_set})
    return IdCheck(ok=bool(cited_list) and not missing, missing=missing)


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


def verify_quote(quote: str, chunk_text: str, max_words: int = 40) -> QuoteCheck:
    """Check that `quote` is a short, contiguous, case-sensitive piece of `chunk_text` (both normalised alike)."""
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
    if cleaned not in haystack and normalized not in haystack:
        return QuoteCheck(ok=False, reason="not_found", word_count=words)
    return QuoteCheck(ok=True, reason="ok", word_count=words)
