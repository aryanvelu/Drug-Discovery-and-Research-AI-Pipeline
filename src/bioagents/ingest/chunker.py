"""Section-aware chunking by words, sized to the embedder's token limit (contract 12.2 and 18.18).

A chunk is always a contiguous run of a section's whitespace-separated words joined by single spaces, so its text
is an exact slice of the source apart from whitespace collapsing. Verbatim quote checks depend on this: nothing in
this module may rewrite, lowercase or strip a character.

**Tokens, not words, decide the size.** The embedder refuses text longer than its context window (512 tokens for
bge-large-en-v1.5) rather than embedding a silently truncated prefix (contract 18.12), so the producer has to
respect that limit. The word sizes below only choose a first split; every candidate chunk is then measured by
calling the embedder's own tokenizer and split again until it fits.

A words-per-token constant can never do that job, which is why it is only ever an estimate here. Measured with
the real bge tokenizer on 2026-11-05: 300 words of ordinary biomedical prose is 512-560 tokens, not the 390 the
old 1.3 constant predicted, and 300 words of variant-and-number notation ("p.Arg273His (c.817C>T, rs1042522),
2.3-fold, 95% CI 1.4-3.1") is about 4.1 tokens per word. One constant cannot cover both, so the tokenizer is
asked.
"""
from __future__ import annotations

import logging
import re
from collections.abc import Callable, Sequence
from typing import Protocol

from pydantic import BaseModel

from bioagents.literature.models import Section

logger = logging.getLogger(__name__)

# Measured with the bge-large-en-v1.5 tokenizer on biomedical prose (2026-11-05). An ESTIMATE: it picks the
# first split point of an over-long span and sizes the defaults below. It is never the authority on whether a
# chunk fits -- only `count_tokens` is.
ESTIMATED_TOKENS_PER_WORD = 1.7
DEFAULT_MAX_TOKENS = 512  # bge-large-en-v1.5's window; a real embedder's `max_tokens` replaces it
# Word sizes are a first cut chosen so that, at the estimate above, an ordinary chunk is already inside
# DEFAULT_MAX_TOKENS (280 words ~ 476 tokens) and the token check seldom has to split.
DEFAULT_TARGET_WORDS = 240
DEFAULT_OVERLAP_WORDS = 50
DEFAULT_MAX_WORDS = 280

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

TokenCounter = Callable[[str], int]


class TokenLimitedEmbedder(Protocol):
    """An embedder that counts tokens with its own tokenizer and reports its hard limit (e.g. `LocalEmbedder`)."""

    @property
    def max_tokens(self) -> int:
        """The model's hard input limit in tokens."""
        ...

    def count_tokens(self, text: str) -> int:
        """The number of tokens the model would see for `text`, including its special tokens."""
        ...


class ChunkDraft(BaseModel):
    """One chunk ready to embed and store; `chunk_index` is unique within the document."""

    chunk_index: int
    section: str
    text: str
    token_count: int


def estimate_tokens(text: str) -> int:
    """Estimate `text`'s token count from its word count. An estimate only -- never a fitness test."""
    return round(len(_WORD_RE.findall(text)) * ESTIMATED_TOKENS_PER_WORD)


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


def _join(words: list[str], start: int, end: int) -> str:
    """The chunk text for a word range: the section's own words joined by single spaces, nothing rewritten."""
    return " ".join(words[start:end])


def _estimated_words_for(limit: int) -> int:
    """How many words are expected to fit in `limit` tokens; the first probe of the search, nothing more."""
    return max(1, int(limit / ESTIMATED_TOKENS_PER_WORD))


def _longest_fitting_prefix(
    words: list[str], start: int, end: int, counter: TokenCounter, limit: int
) -> tuple[int, int]:
    """The end index of the longest prefix of `words[start:end]` that fits `limit`, with its token count.

    Binary search over the word count, measured with `counter` every time; the word estimate only supplies the
    first probe. A single word over the limit cannot be split without dropping text, so it raises.
    """
    whole = counter(_join(words, start, end))
    if whole <= limit:
        return end, whole
    best, best_count = start + 1, None
    low, high = start + 1, end - 1
    probe = min(max(start + _estimated_words_for(limit), low), high)
    while low <= high:
        count = counter(_join(words, start, probe))
        if count <= limit:
            best, best_count = probe, count
            low = probe + 1
        else:
            high = probe - 1
        probe = (low + high) // 2
    if best_count is None:  # nothing above one word fitted; check that one word on its own does
        best_count = counter(_join(words, start, best))
        if best_count > limit:
            raise ValueError(
                f"one word is {best_count} tokens, over the {limit}-token chunk limit, and splitting it would "
                f"break the text it came from: {words[start][:120]!r}"
            )
    return best, best_count


def _fit_span(
    words: list[str], span: tuple[int, int], counter: TokenCounter, limit: int
) -> list[tuple[tuple[int, int], int]]:
    """Split one word span into consecutive pieces that each fit `limit`, with each piece's token count.

    The pieces cover the span exactly and in order, so no text is dropped or duplicated. A forced split carries
    no overlap of its own: the overlap of `_word_spans` is a chunking choice, this is the model's hard limit.
    """
    pieces: list[tuple[tuple[int, int], int]] = []
    start, end = span
    while start < end:
        stop, count = _longest_fitting_prefix(words, start, end, counter, limit)
        pieces.append(((start, stop), count))
        start = stop
    if len(pieces) > 1:
        logger.debug(
            "split a %d-word span into %d pieces to fit the %d-token limit", span[1] - span[0], len(pieces), limit
        )
    return pieces


def _check_sizes(target_words: int, overlap_words: int, max_words: int) -> None:
    for value in (target_words, overlap_words, max_words):
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError("target_words, overlap_words and max_words must be integers")
    if not 0 <= overlap_words < target_words <= max_words:
        raise ValueError("need 0 <= overlap_words < target_words <= max_words")


def _checked_limit(max_tokens: int) -> int:
    if isinstance(max_tokens, bool) or not isinstance(max_tokens, int) or max_tokens < 1:
        raise ValueError("max_tokens must be an integer >= 1")
    return max_tokens


def _resolve_counter(
    embedder: object | None,  # a TokenLimitedEmbedder if it has a tokenizer; any Embedder is accepted
    count_tokens: TokenCounter | None,
    max_tokens: int | None,
) -> tuple[TokenCounter, int]:
    """The token counter and limit to chunk against: the embedder's own tokenizer when it has one, else the estimate."""
    if embedder is not None and (count_tokens is not None or max_tokens is not None):
        raise ValueError("pass either embedder or count_tokens/max_tokens, not both")
    if embedder is not None:
        counter = getattr(embedder, "count_tokens", None)
        limit = getattr(embedder, "max_tokens", None)
        if callable(counter) and isinstance(limit, int) and not isinstance(limit, bool):
            return counter, _checked_limit(limit)
        # OpenAIEmbedder and the test fakes report no limit: they have no tokenizer here, and OpenAI's window
        # is 8,191 tokens, far above DEFAULT_MAX_TOKENS, so sizing by the estimate is safe for them.
        logger.debug(
            "%s reports no token limit; chunking with the word estimate instead", type(embedder).__name__
        )
    if count_tokens is not None and not callable(count_tokens):
        raise ValueError("count_tokens must be callable")
    limit = DEFAULT_MAX_TOKENS if max_tokens is None else _checked_limit(max_tokens)
    return (count_tokens or estimate_tokens), limit


def chunk_sections(
    sections: Sequence[Section],
    *,
    embedder: object | None = None,  # a `TokenLimitedEmbedder` ideally; any `Embedder` is accepted
    count_tokens: TokenCounter | None = None,
    max_tokens: int | None = None,
    target_words: int = DEFAULT_TARGET_WORDS,
    overlap_words: int = DEFAULT_OVERLAP_WORDS,
    max_words: int = DEFAULT_MAX_WORDS,
) -> list[ChunkDraft]:
    """Split sections into overlapping chunks that fit the embedder's token limit; chunks never cross a section.

    Pass the `embedder` that will embed the chunks and the limit is the model's own: every candidate chunk is
    measured with its tokenizer (`count_tokens`) and split until it fits, so no chunk can be produced that the
    embedder would refuse, and nothing is truncated or dropped. Tests and the OpenAI path may instead pass a
    `count_tokens` callable with `max_tokens`, or neither -- then sizing falls back to `estimate_tokens`, a
    guess from the word count that is **not authoritative**: on dense notation it was measured 2.4x low, so
    chunks sized by it alone can still be refused. A single word longer than the limit raises, naming the word.
    """
    _check_sizes(target_words, overlap_words, max_words)
    counter, limit = _resolve_counter(embedder, count_tokens, max_tokens)
    drafts: list[ChunkDraft] = []
    for section in sections:
        words, sentences = _sentence_units(section.text)
        # Pieces leave room for the overlap, so a chunk made from one piece still fits in max_words.
        units = _hard_split(sentences, max_words, max_words - overlap_words)
        for span in _word_spans(units, target_words, overlap_words, max_words):
            for (start, end), count in _fit_span(words, span, counter, limit):
                drafts.append(
                    ChunkDraft(
                        chunk_index=len(drafts),
                        section=section.name,
                        text=_join(words, start, end),
                        token_count=count,
                    )
                )
    return drafts
