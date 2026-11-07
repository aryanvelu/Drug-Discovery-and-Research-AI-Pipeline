"""Chunking (contract 12.2): a chunk is an exact word-slice of its section apart from collapsed whitespace.

The property that matters most is verbatim quotability: agent 3 verifies every quote with
`bioagents.retrieval.guard.verify_quote` against the stored chunk text, and a chunk that rewrote, dropped or
re-ordered a character would make a real quote unverifiable (or a fabricated one verifiable). The tests below
take windows out of every chunk the chunker produces from text full of soft hyphens, zero-width spaces,
non-breaking spaces, ligatures, curly quotes, super/subscripts, primes, tabs and blank lines, and check that
the real guard accepts each window against both the chunk and the untouched source section.
"""
from __future__ import annotations

import re

import pytest

from bioagents.ingest.chunker import (
    ESTIMATED_TOKENS_PER_WORD,
    ChunkDraft,
    chunk_sections,
    estimate_tokens,
)
from bioagents.literature.models import Section
from bioagents.retrieval.guard import normalize_text, verify_quote

WORD_RE = re.compile(r"\S+")  # the chunker's notion of a word
MAX_QUOTE_WORDS = 40  # the guard's limit (contract 12.4)
# A quote starting with a digit is rejected when a sign or comparison character stands in front of it; that is
# the guard's own rule (see 9.1), not a chunking fault, so such windows are not used as test quotes.
SIGN_CHARS = set("-+−±<>≤≥~≈")
ELLIPSIS = ("...", "…", "⋯")

# Every hostile feature named in the contract's "exact slice" rule, in one section of prose.
# Deliberately free of "..." so no window is rejected for being non-contiguous.
HOSTILE = (
    "The soft­hyphen­ated form of in­significant must stay one word.\t"
    "Zero​width​spaces and word⁠joiners and a ﻿byte order mark hide inside tokens.\n"
    "A non breaking space separates these words, and so do tabs\tand\t\tdouble  spaces.\n\n"
    "Ligatures ﬁnd the ﬂow of aﬀect, while curly quotes “wrap” the author’s own phrasing.\n"
    "Superscripts such as 10² copies and 10⁻³ molar sit beside subscripts H₂O and Aβ₄₂ peptides.\n\n"
    "Cohort values read 72.62 ± 7.34 years, a 2.5 fold change, and 0.001 as a bare number.\r\n"
    "Dashes – en and em — plus the minus sign − and the α‐synuclein hyphen are left alone.\n"
    "Primes mark the 3′ and 5′ ends, a 12″ ruler, and μg per mL units.\n\n"
    "One very long sentence now runs on: "
    + " ".join(f"token{i}" for i in range(140))
    + " before it finally stops.\n\n"
    "Final paragraph after a blank line, with trailing whitespace. \n \n"
)
SIZES = [
    (300, 50, 400),  # the defaults
    (20, 5, 25),  # many chunks, so nearly every boundary is exercised
    (8, 7, 60),  # maximum overlap
    (5, 0, 5),  # no overlap, tiny chunks
]


# ------------------------------------------------------------------------------ helpers


def words_of(text: str) -> list[str]:
    return WORD_RE.findall(text)


def find_slice(words: list[str], piece: list[str], start: int) -> int | None:
    """Index of the first occurrence of `piece` in `words` at or after `start`."""
    for i in range(start, len(words) - len(piece) + 1):
        if words[i : i + len(piece)] == piece:
            return i
    return None


def spans_of(section: Section, drafts: list[ChunkDraft]) -> tuple[list[str], list[tuple[int, int]]]:
    """Word ranges each chunk covers in its section; proves every chunk is a contiguous word slice."""
    words = words_of(section.text)
    spans: list[tuple[int, int]] = []
    search_from = 0
    for draft in drafts:
        piece = draft.text.split(" ")
        start = find_slice(words, piece, search_from)
        assert start is not None, f"chunk {draft.chunk_index} is not a contiguous word slice of {section.name!r}"
        spans.append((start, start + len(piece)))
        search_from = start  # the chunker never moves a chunk's start backwards
    return words, spans


def quotable_windows(words: list[str], span: tuple[int, int], sizes: tuple[int, ...] = (1, 2, 3, 5, 9, 17, 40)):
    """Word windows inside `span` that the guard should accept, with their absolute start index."""
    start, end = span
    for size in sizes:
        for i in range(start, end - size + 1):
            window = words[i : i + size]
            text = normalize_text(" ".join(window))
            if not text or not any(ch.isalnum() for ch in text):
                continue  # the guard rejects punctuation-only quotes by design
            if any(marker in text for marker in ELLIPSIS) or len(text.split()) > MAX_QUOTE_WORDS:
                continue
            if text[0].isdigit() and i > 0:
                before = normalize_text(words[i - 1])
                if before and before[-1] in SIGN_CHARS:
                    continue  # the guard's sign rule, not a chunking question
            yield i, " ".join(window)


# ============================================================================== the verbatim property


@pytest.mark.parametrize("target, overlap, maximum", SIZES)
@pytest.mark.parametrize("name", ["abstract", "results"])
def test_every_window_of_every_chunk_verifies_against_the_chunk_and_the_source(name, target, overlap, maximum) -> None:
    section = Section(name=name, text=HOSTILE)
    drafts = chunk_sections([section], target_words=target, overlap_words=overlap, max_words=maximum)
    assert drafts, "hostile text must still produce chunks"
    words, spans = spans_of(section, drafts)
    checked = 0
    for draft, span in zip(drafts, spans, strict=True):
        for _, quote in quotable_windows(words, span):
            stored = verify_quote(quote, draft.text)
            assert stored.ok, f"quote {quote!r} does not verify against its own chunk: {stored.reason}"
            source = verify_quote(quote, section.text)
            assert source.ok, f"quote {quote!r} from chunk {draft.chunk_index} is not verbatim in the source: {source.reason}"
            checked += 1
    assert checked > 50, "the property was barely exercised"


@pytest.mark.parametrize("target, overlap, maximum", SIZES)
def test_chunk_text_is_the_normalised_source_slice_character_for_character(target, overlap, maximum) -> None:
    """Normalising a chunk must give exactly the normalised source text for the words it covers."""
    section = Section(name="results", text=HOSTILE)
    drafts = chunk_sections([section], target_words=target, overlap_words=overlap, max_words=maximum)
    words, spans = spans_of(section, drafts)
    for draft, (start, end) in zip(drafts, spans, strict=True):
        assert normalize_text(draft.text) == normalize_text(" ".join(words[start:end]))
        assert normalize_text(draft.text) in normalize_text(section.text)


@pytest.mark.parametrize(
    "text",
    [
        "in­significant findings",  # soft hyphen
        "zero​width split",  # zero-width space
        "non breaking spaces",  # NBSP
        "the ﬁnal ﬂourish",  # ligatures
        "“curly” quotes and the author’s apostrophe",
        "10² and H₂O and Aβ₄₂",  # super/subscripts
        "tabs\tand\n\nblank lines",
        "primes 3′ and 12″",
        "α‐synuclein with a unicode hyphen",
    ],
)
def test_single_hostile_feature_round_trips_through_a_chunk(text) -> None:
    (draft,) = chunk_sections([Section(name="abstract", text=text)])
    assert verify_quote(draft.text, text).ok
    assert normalize_text(draft.text) == normalize_text(text)


def test_a_quote_spanning_the_overlap_verifies_against_both_neighbouring_chunks() -> None:
    """The overlap exists so a sentence cut in two is still quotable; both copies must be verbatim."""
    section = Section(name="results", text=HOSTILE)
    drafts = chunk_sections([section], target_words=20, overlap_words=5, max_words=25)
    words, spans = spans_of(section, drafts)
    pairs = 0
    for i in range(1, len(drafts)):
        shared = words[spans[i][0] : spans[i - 1][1]]  # the words both chunks hold
        if len(shared) < 2:
            continue
        quote = " ".join(shared)
        assert verify_quote(quote, drafts[i - 1].text).ok, quote
        assert verify_quote(quote, drafts[i].text).ok, quote
        pairs += 1
    assert pairs > 3


def test_a_fabricated_quote_is_not_accepted_by_any_chunk() -> None:
    """The slice property must not be achieved by storing more than the source (a guard sanity check)."""
    drafts = chunk_sections([Section(name="results", text=HOSTILE)], target_words=20, overlap_words=5, max_words=25)
    for draft in drafts:
        assert not verify_quote("LRRK2 cures Alzheimer disease", draft.text).ok


# ============================================================================== coverage, sizes, overlap


@pytest.mark.parametrize("target, overlap, maximum", SIZES)
def test_chunks_cover_the_whole_section_with_no_gaps(target, overlap, maximum) -> None:
    section = Section(name="results", text=HOSTILE)
    drafts = chunk_sections([section], target_words=target, overlap_words=overlap, max_words=maximum)
    words, spans = spans_of(section, drafts)
    assert spans[0][0] == 0, "the first chunk must start at the first word"
    assert spans[-1][1] == len(words), "the last chunk must end at the last word"
    covered: set[int] = set()
    for (prev_start, prev_end), (start, end) in zip(spans, spans[1:], strict=False):
        assert start <= prev_end, "a gap between two chunks loses text"
        assert end > prev_end, "a chunk that adds nothing new would loop forever"
        assert start >= prev_start
    for start, end in spans:
        covered.update(range(start, end))
    assert covered == set(range(len(words)))


@pytest.mark.parametrize("target, overlap, maximum", SIZES)
def test_no_chunk_is_longer_than_max_words(target, overlap, maximum) -> None:
    drafts = chunk_sections([Section(name="results", text=HOSTILE)], target_words=target, overlap_words=overlap, max_words=maximum)
    for draft in drafts:
        assert 1 <= len(draft.text.split(" ")) <= maximum


def uniform_section(sentences: int, words_per_sentence: int, name: str = "results") -> Section:
    """`sentences` sentences of `words_per_sentence` distinct words each, every sentence ending in a full stop."""
    parts = []
    index = 0
    for _ in range(sentences):
        sentence = [f"W{index}"] + [f"w{index + i}" for i in range(1, words_per_sentence)]
        index += words_per_sentence
        parts.append(" ".join(sentence) + ".")
    return Section(name=name, text=" ".join(parts))


def test_consecutive_chunks_overlap_by_exactly_overlap_words() -> None:
    section = uniform_section(10, 10)
    drafts = chunk_sections([section], target_words=30, overlap_words=10, max_words=40)
    words, spans = spans_of(section, drafts)
    assert spans == [(0, 30), (20, 50), (40, 70), (60, 90), (80, 100)]
    for (_, prev_end), (start, _) in zip(spans, spans[1:], strict=False):
        assert prev_end - start == 10
    assert words[20:30] == drafts[1].text.split(" ")[:10]  # the repeated words are the previous chunk's tail


def test_zero_overlap_chunks_are_disjoint_and_still_cover_everything() -> None:
    section = uniform_section(8, 10)
    drafts = chunk_sections([section], target_words=20, overlap_words=0, max_words=20)
    _, spans = spans_of(section, drafts)
    assert spans == [(0, 20), (20, 40), (40, 60), (60, 80)]


def test_chunk_indexes_run_in_order_from_zero_across_sections() -> None:
    sections = [uniform_section(4, 10, "abstract"), uniform_section(4, 10, "methods"), uniform_section(4, 10, "results")]
    drafts = chunk_sections(sections, target_words=20, overlap_words=5, max_words=25)
    assert [d.chunk_index for d in drafts] == list(range(len(drafts)))
    # The sections keep their input order and each one's chunks stay together.
    seen = [name for i, name in enumerate(d.section for d in drafts) if i == 0 or name != drafts[i - 1].section]
    assert seen == ["abstract", "methods", "results"]


def test_no_chunk_ever_crosses_a_section_boundary() -> None:
    sections = [
        Section(name="abstract", text=uniform_section(1, 6).text),
        Section(name="methods", text=uniform_section(1, 6).text),
        Section(name="results", text=HOSTILE),
    ]
    drafts = chunk_sections(sections, target_words=300, overlap_words=50, max_words=400)
    by_section: dict[str, list[ChunkDraft]] = {}
    for draft in drafts:
        by_section.setdefault(draft.section, []).append(draft)
    assert set(by_section) == {"abstract", "methods", "results"}
    for section in sections:
        words, spans = spans_of(section, by_section[section.name])
        assert spans[0][0] == 0 and spans[-1][1] == len(words)
    # Chunking each section alone gives the same texts: sections never influence each other.
    alone = [d.text for s in sections for d in chunk_sections([s], target_words=300, overlap_words=50, max_words=400)]
    assert [d.text for d in drafts] == alone


def test_two_sections_with_identical_text_are_chunked_separately() -> None:
    text = uniform_section(5, 10).text
    drafts = chunk_sections([Section(name="abstract", text=text), Section(name="results", text=text)], target_words=20, overlap_words=5, max_words=25)
    abstract = [d.text for d in drafts if d.section == "abstract"]
    results = [d.text for d in drafts if d.section == "results"]
    assert abstract == results and len(abstract) >= 2


# ============================================================================== hard split


def test_a_single_sentence_longer_than_max_words_is_hard_split() -> None:
    long_sentence = " ".join(f"w{i}" for i in range(50)) + "."
    section = Section(name="results", text=long_sentence)
    drafts = chunk_sections([section], target_words=10, overlap_words=3, max_words=12)
    words, spans = spans_of(section, drafts)
    assert len(drafts) > 1, "a sentence over max_words must be split"
    assert all(len(d.text.split(" ")) <= 12 for d in drafts)
    assert spans[0][0] == 0 and spans[-1][1] == len(words)
    for (_, prev_end), (start, end) in zip(spans, spans[1:], strict=False):
        assert start <= prev_end and end > prev_end
    for draft in drafts:  # every piece is still verbatim
        assert verify_quote(draft.text, long_sentence).ok


def test_one_enormous_word_still_becomes_one_chunk() -> None:
    word = "a" * 5000
    (draft,) = chunk_sections([Section(name="abstract", text=word)], target_words=5, overlap_words=2, max_words=10)
    assert draft.text == word
    # One word, but not one token: the estimate rounds 1 * 1.7 up to 2. The count is an estimate here
    # because no embedder was passed. With one, a run this long is refused outright -- bge reduces any
    # unbroken run over ~100 characters to a single [UNK], so its content never reaches the model
    # (contract 18.20).
    assert draft.token_count == estimate_tokens(word)


def test_a_sentence_with_no_punctuation_at_all_is_split_by_max_words() -> None:
    text = " ".join(f"w{i}" for i in range(100))  # no full stops, no paragraph breaks
    drafts = chunk_sections([Section(name="results", text=text)], target_words=20, overlap_words=5, max_words=25)
    assert len(drafts) > 1
    assert all(len(d.text.split(" ")) <= 25 for d in drafts)
    _, spans = spans_of(Section(name="results", text=text), drafts)
    assert spans[0][0] == 0 and spans[-1][1] == 100


def test_abbreviations_and_initials_do_not_end_a_sentence() -> None:
    text = "Levels rose by approx. five percent in Fig. 2 as J. R. Smith et al. reported. A new sentence starts here."
    drafts = chunk_sections([Section(name="results", text=text)], target_words=12, overlap_words=0, max_words=40)
    # The first sentence is kept whole: no chunk may start in the middle of "approx. five" or "J. R. Smith".
    assert drafts[0].text.startswith("Levels rose by approx. five percent")
    assert verify_quote("approx. five percent", drafts[0].text).ok


# ================================================== the embedder's token limit decides the size (18.18)


class TokenLimitedEmbedder:
    """An embedder that counts tokens with its own tokenizer and reports a hard limit, like `LocalEmbedder`.

    Deliberately nothing like `ESTIMATED_TOKENS_PER_WORD`: four tokens per word against a 40-token window,
    so a chunk sized by the word estimate is ten times over the limit and only a real `count_tokens` call
    can keep a chunk inside it. `embed` refuses over-long text the way the local bge embedder does
    (contract 18.12) instead of silently embedding a truncated prefix.
    """

    TOKENS_PER_WORD = 4

    def __init__(self, max_tokens: int = 40, dim: int = 8) -> None:
        self.dim = dim
        self._max_tokens = max_tokens
        self.counted: list[str] = []

    @property
    def max_tokens(self) -> int:
        return self._max_tokens

    def count_tokens(self, text: str) -> int:
        self.counted.append(text)
        return len(WORD_RE.findall(text)) * self.TOKENS_PER_WORD

    def embed(self, texts: list[str]) -> list[list[float]]:
        for index, text in enumerate(texts):
            count = self.count_tokens(text)
            if count > self._max_tokens:
                raise ValueError(f"texts[{index}] is {count} tokens, over the {self._max_tokens}-token limit")
        return [[0.0] * self.dim for _ in texts]


def test_every_chunk_is_measured_with_the_embedders_own_tokenizer_and_fits_its_limit() -> None:
    """Contract 18.18: with an embedder present, the size is its tokenizer's answer, not a words-per-token guess.

    bge's window is 512 tokens, a sixteenth of OpenAI's, and `LocalEmbedder` refuses an over-long chunk
    rather than embedding its first 512 tokens, so a producer that sized chunks by the 1.7 estimate would
    hand the embedder text it rejects: the paper fails, the index stays empty, and nothing looks broken.
    """
    embedder = TokenLimitedEmbedder()
    section = uniform_section(20, 12)  # 240 words: at 4 tokens each, 24 times the 40-token window
    drafts = chunk_sections([section], embedder=embedder)
    assert len(drafts) > 1, "the embedder's limit must force a split the word sizes would not"
    assert embedder.counted, "the chunker must ask the embedder's tokenizer, not estimate"
    for draft in drafts:
        assert draft.token_count == embedder.count_tokens(draft.text), "the count stored is the tokenizer's own"
        assert draft.token_count <= embedder.max_tokens, f"chunk {draft.chunk_index} would be refused"


def test_no_chunk_is_produced_that_the_embedder_would_refuse() -> None:
    embedder = TokenLimitedEmbedder()
    drafts = chunk_sections([Section(name="results", text=HOSTILE)], embedder=embedder)
    assert embedder.embed([d.text for d in drafts])  # raises if any chunk is over the limit


def test_an_over_long_span_is_split_into_pieces_covering_its_words_exactly_once() -> None:
    """A forced split may not drop or duplicate a word: the chunk text is still an exact slice of the source."""
    embedder = TokenLimitedEmbedder()
    section = uniform_section(1, 60)  # one 60-word sentence = 240 tokens, six times the window
    drafts = chunk_sections([section], embedder=embedder, target_words=240, overlap_words=0, max_words=280)
    assert len(drafts) > 1, "one span over the token limit must become several chunks"
    words, spans = spans_of(section, drafts)
    assert [w for draft in drafts for w in draft.text.split(" ")] == words  # every word once, in order
    assert spans[0][0] == 0 and spans[-1][1] == len(words)
    assert all(draft.token_count <= embedder.max_tokens for draft in drafts)
    for draft in drafts:
        assert verify_quote(draft.text, section.text).ok


def test_a_single_word_over_the_token_limit_raises_and_names_the_word() -> None:
    """Splitting a word would break the text it came from, so the run stops instead of losing it."""
    embedder = TokenLimitedEmbedder(max_tokens=3)  # one word is 4 tokens: no split can help
    with pytest.raises(ValueError) as exc:
        chunk_sections([Section(name="results", text="Hippocampal neurodegeneration advanced.")], embedder=embedder)
    message = str(exc.value)
    assert "Hippocampal" in message  # the owner can find the offending text
    assert "4 tokens" in message and "3-token" in message


def test_passing_both_an_embedder_and_a_counter_is_refused() -> None:
    with pytest.raises(ValueError, match="not both"):
        chunk_sections([Section(name="results", text="Some text.")], embedder=TokenLimitedEmbedder(), max_tokens=40)


# ============================================================================== edge cases and validation


def test_no_sections_gives_no_chunks() -> None:
    assert chunk_sections([]) == []


@pytest.mark.parametrize("text", ["", " ", "\n\n\t  \n", "\t\n \r\n"])
def test_sections_without_words_produce_no_chunks(text) -> None:
    assert chunk_sections([Section(name="abstract", text=text)]) == []


def test_a_section_of_only_invisible_characters_still_becomes_one_chunk() -> None:
    """Documented behaviour: invisible format characters (category Cf) are not whitespace, so they count as a
    word. The chunk is still an exact slice of the source, but it normalises to nothing, so no quote can ever
    verify against it. Harmless but wasteful: such a chunk gets embedded and stored."""
    (draft,) = chunk_sections([Section(name="abstract", text="​­")])
    assert draft.text == "​­"
    assert normalize_text(draft.text) == ""


def test_empty_sections_do_not_disturb_the_indexes_of_the_others() -> None:
    sections = [Section(name="abstract", text=""), Section(name="results", text="One sentence here."), Section(name="other", text="  ")]
    drafts = chunk_sections(sections)
    assert [(d.chunk_index, d.section) for d in drafts] == [(0, "results")]


def test_token_count_uses_the_estimate_only_when_no_tokenizer_is_available() -> None:
    """Contract 18.18 repudiated the 1.3 constant: measured on real biomedical prose the ratio is ~1.7.

    300 words of a PMC paper is 560 real tokens, not the 390 that 1.3 predicted, so the old defaults
    emitted chunks over bge's 512-token limit. The estimate survives only as a fallback for callers with
    no tokenizer (OpenAIEmbedder, test fakes) and only to choose a first split; with an embedder present
    every count here is a real `count_tokens` call. This test pins the fallback, not a truth about text.
    """
    section = uniform_section(3, 10)
    drafts = chunk_sections([section], target_words=10, overlap_words=0, max_words=10)
    for draft in drafts:
        assert draft.token_count == estimate_tokens(draft.text)
    assert [d.token_count for d in drafts] == [round(10 * ESTIMATED_TOKENS_PER_WORD)] * 3


def test_chunking_is_deterministic() -> None:
    first = chunk_sections([Section(name="results", text=HOSTILE)], target_words=20, overlap_words=5, max_words=25)
    second = chunk_sections([Section(name="results", text=HOSTILE)], target_words=20, overlap_words=5, max_words=25)
    assert [d.model_dump() for d in first] == [d.model_dump() for d in second]


def test_a_very_long_section_is_chunked_without_losing_a_word() -> None:
    text = " ".join(f"Sentence {i} has a few words." for i in range(2000))
    section = Section(name="results", text=text)
    drafts = chunk_sections([section])
    words, spans = spans_of(section, drafts)
    assert len(drafts) > 40
    assert spans[0][0] == 0 and spans[-1][1] == len(words)
    assert all(len(d.text.split(" ")) <= 400 for d in drafts)


@pytest.mark.parametrize(
    "target, overlap, maximum",
    [
        (0, 0, 10),  # target must be > overlap and >= 1
        (10, 10, 20),  # overlap == target
        (10, 11, 20),  # overlap > target
        (10, -1, 20),  # negative overlap
        (500, 50, 400),  # target > max
        (True, 50, 400),  # bool is not an acceptable integer
        (300.0, 50, 400),  # float
        ("300", 50, 400),
        (300, None, 400),
    ],
)
def test_impossible_sizes_are_rejected(target, overlap, maximum) -> None:
    with pytest.raises(ValueError):
        chunk_sections([Section(name="abstract", text="Some text here.")], target_words=target, overlap_words=overlap, max_words=maximum)


def test_sizes_are_checked_before_any_work_is_done() -> None:
    with pytest.raises(ValueError):
        chunk_sections([], target_words=10, overlap_words=10, max_words=10)
