"""Section-aware chunking by words (contract section 12.2).

A chunk is always a contiguous run of a section's whitespace-separated words joined by single spaces, so its text
is an exact slice of the source apart from whitespace collapsing. Verbatim quote checks depend on this: nothing in
this module may rewrite, lowercase or strip a character.
"""
from __future__ import annotations

import re
from collections.abc import Sequence

from pydantic import BaseModel

from bioagents.literature.models import Section

_TOKENS_PER_WORD = 1.3
_WORD_RE = re.compile(r"\S+")  # same notion of whitespace as the citation guard's normalize_text
_PARAGRAPH_BREAK_RE = re.compile(r"\n\s*\n")
_SENTENCE_END_RE = re.compile(r"[.!?][\"'”’)\]]*$")
_LEADING_PUNCTUATION = "([{\"'“‘"
_SINGLE_INITIAL_RE = re.compile(r"[A-Z]\.$")
# A full stop after these does not end a sentence.
_ABBREVIATIONS = frozenset({
    "al.", "approx.", "ca.", "cf.", "dr.", "e.g.", "eq.", "eqs.", "fig.", "figs.", "i.e.", "inc.", "ltd.", "mr.",
    "mrs.", "ms.", "no.", "nos.", "prof.", "ref.", "refs.", "sp.", "spp.", "st.", "tab.", "vs.",
})


class ChunkDraft(BaseModel):
    """One chunk ready to embed and store; `chunk_index` is unique within the document."""

    chunk_index: int
    section: str
    text: str
    token_count: int


def _is_sentence_end(word: str, next_word: str) -> bool:
    """True if `word` ends a sentence; a following lowercase word means it does not (e.g. "approx. five")."""
    if not _SENTENCE_END_RE.search(word) or next_word[0].islower():
        return False
    bare = word.lstrip(_LEADING_PUNCTUATION)
    return bare.lower() not in _ABBREVIATIONS and not _SINGLE_INITIAL_RE.fullmatch(bare)


def _sentence_units(text: str) -> tuple[list[str], list[tuple[int, int]]]:
    """The section's words, and sentences as (start, end) word ranges that cover every word in order."""
    matches = list(_WORD_RE.finditer(text))
    words = [m.group(0) for m in matches]
    units: list[tuple[int, int]] = []
    start = 0
    for i in range(1, len(words)):
        gap = text[matches[i - 1].end() : matches[i].start()]
        if _PARAGRAPH_BREAK_RE.search(gap) or _is_sentence_end(words[i - 1], words[i]):
            units.append((start, i))
            start = i
    if words:
        units.append((start, len(words)))
    return words, units


def _hard_split(units: list[tuple[int, int]], max_words: int, piece_words: int) -> list[tuple[int, int]]:
    """Cut every sentence longer than `max_words` into runs of `piece_words` words."""
    result: list[tuple[int, int]] = []
    for start, end in units:
        if end - start <= max_words:
            result.append((start, end))
            continue
        result.extend((i, min(i + piece_words, end)) for i in range(start, end, piece_words))
    return result


def _word_spans(units: list[tuple[int, int]], target: int, overlap: int, max_words: int) -> list[tuple[int, int]]:
    """Fill chunks greedily with whole units; each repeats up to `overlap` words of the previous chunk's end."""
    spans: list[tuple[int, int]] = []
    previous_start = 0
    i = 0
    while i < len(units):
        fresh_start, end = units[i]
        i += 1
        start = max(fresh_start - overlap, previous_start)
        start = max(start, end - max_words)  # max_words wins over the overlap
        while i < len(units) and units[i][1] - start <= target:
            end = units[i][1]
            i += 1
        spans.append((start, end))
        previous_start = start
    return spans


def _check_sizes(target_words: int, overlap_words: int, max_words: int) -> None:
    for value in (target_words, overlap_words, max_words):
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError("target_words, overlap_words and max_words must be integers")
    if not 0 <= overlap_words < target_words <= max_words:
        raise ValueError("need 0 <= overlap_words < target_words <= max_words")


def chunk_sections(
    sections: Sequence[Section], *, target_words: int = 300, overlap_words: int = 50, max_words: int = 400
) -> list[ChunkDraft]:
    """Split sections into overlapping chunks of about `target_words` words; chunks never cross a section."""
    _check_sizes(target_words, overlap_words, max_words)
    drafts: list[ChunkDraft] = []
    for section in sections:
        words, sentences = _sentence_units(section.text)
        # Pieces leave room for the overlap, so a chunk made from one piece still fits in max_words.
        units = _hard_split(sentences, max_words, max_words - overlap_words)
        for start, end in _word_spans(units, target_words, overlap_words, max_words):
            drafts.append(
                ChunkDraft(
                    chunk_index=len(drafts),
                    section=section.name,
                    text=" ".join(words[start:end]),
                    token_count=round((end - start) * _TOKENS_PER_WORD),
                )
            )
    return drafts
