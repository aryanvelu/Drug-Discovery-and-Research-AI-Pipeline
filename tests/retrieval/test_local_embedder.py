"""The local bge embedder (contract 18.12) with an injected fake model: no torch, no 1.3 GB, no network.

`LocalEmbedder` takes `model` and `loader` precisely so the real SentenceTransformer never has to be loaded
in a test (project rule 7). The fake below mimics only what the class touches: `tokenizer(...)`,
`max_seq_length`, `get_sentence_embedding_dimension()` and `encode(...)`.

The three dangerous properties of this model, and what is tested here:

1. **512 tokens, not 8,191.** sentence-transformers truncates longer input silently, so a chunk sized for
   OpenAI would be embedded from its first 512 tokens while the whole chunk stayed stored and citable --
   retrieval quietly wrong, with every row looking embedded. Over-long text must RAISE, never return a
   vector (contract 18.12, rule 5).
2. **bge is asymmetric.** Queries carry an instruction prefix, documents carry none; mixing them degrades
   retrieval with no visible symptom. The prefix also costs tokens, so it counts towards the limit.
3. **1024 dims.** pgvector fixes the dimension in the column type, so a model whose output size disagrees
   with `LOCAL_EMBEDDING_DIM` must be refused at construction rather than halfway through an ingest. This
   is the model's own size and no longer `EMBEDDING_DIM`, which follows the default (OpenAI) embedder: a
   run that selects this embedder has to set EMBEDDING_DIM, the column and the index to 1024 as well.

The fake returns UNNORMALISED vectors unless `normalize_embeddings=True` is passed, exactly as
sentence-transformers does, so "the vectors are unit length" really tests that the code asks for it.
"""
from __future__ import annotations

import hashlib
import math
import random
import sys
import types
from typing import Any

import pytest
from pydantic import ValidationError

from bioagents.config import EMBEDDING_DIM, Settings, load_settings
from bioagents.llm.errors import LLMError, RetryableLLMError
from bioagents.retrieval import local_embedder as le
from bioagents.retrieval.local_embedder import (
    DEFAULT_BATCH_SIZE,
    DEFAULT_DEVICE,
    LOCAL_EMBEDDING_DIM,
    MODEL_NAME,
    QUERY_PREFIX,
    LocalEmbedder,
    load_model,
)

BGE_MAX_TOKENS = 512  # the installed model's max_seq_length, verified 2026-11-05 (contract 18.12)


# ============================================================================================ the fake

# bge's own ids and its WordPiece limit, so the fake fails the way the real tokenizer does (18.20).
UNK_TOKEN_ID = 100
CLS_TOKEN_ID = 101
SEP_TOKEN_ID = 102
WORD_TOKEN_ID = 7  # any ordinary sub-word; never UNK_TOKEN_ID, or a long text would look full of unknowns
MAX_INPUT_CHARS_PER_WORD = 100  # the installed model's value, verified 2026-11-05
TRAILING_PUNCTUATION = ".,;:!?)]}\"'"


class FakeTokenizer:
    """One token per whitespace word, plus [CLS]/[SEP], and `[UNK]` for a run WordPiece cannot break up.

    Two WordPiece behaviours are modelled because the embedder's guards depend on them (contract 18.20):

    1. A whitespace run longer than `max_input_chars_per_word` (100 for this model) is **not** split into
       sub-words and is **not** counted as many tokens: the whole run collapses to one `[UNK]`. So a
       4,800-character run counts as 3 tokens, sails through every length check, and embeds -- and two
       different runs like it give the same vector, because both reduce to `[CLS] [UNK] [SEP]`.
    2. Trailing punctuation is split off first, so `"<4,800 chars>?"` is `[UNK]` plus `"?"` -- two tokens,
       with the whole payload still lost. A guard looking for *exactly one* unknown token missed that.

    A long run made of real sub-words (`immunohistochemistry` x5, 100 characters) is inside the limit and
    tokenizes normally, which is what keeps the guard from refusing legitimate biomedical text.
    """

    def __init__(self, special_tokens: int = 2) -> None:
        self.special_tokens = special_tokens
        self.unk_token_id = UNK_TOKEN_ID
        self.calls: list[dict[str, Any]] = []

    def __call__(self, text: str, **kwargs: Any) -> dict[str, list[int]]:
        self.calls.append({"text": text, **kwargs})
        ids = [token for word in text.split() for token in self._word_ids(word)]
        if kwargs.get("add_special_tokens") and self.special_tokens:
            ids = [CLS_TOKEN_ID, *ids, *([SEP_TOKEN_ID] * (self.special_tokens - 1))]
        return {"input_ids": ids, "attention_mask": [1] * len(ids)}

    def _word_ids(self, word: str) -> list[int]:
        """One ordinary token per word; a run too long for WordPiece becomes [UNK] plus its punctuation."""
        core = word.rstrip(TRAILING_PUNCTUATION)
        tail = word[len(core) :]
        if len(core) > MAX_INPUT_CHARS_PER_WORD:
            return [self.unk_token_id, *([WORD_TOKEN_ID] * len(tail))]
        return [WORD_TOKEN_ID]


class FakeModel:
    """Stands in for SentenceTransformer. `reports_dim=False` mimics a model that cannot state its size."""

    def __init__(
        self,
        dim: int = LOCAL_EMBEDDING_DIM,
        max_seq_length: Any = BGE_MAX_TOKENS,
        *,
        reports_dim: bool = True,
        output: Any = None,
        vector_length: int | None = None,
    ) -> None:
        self.tokenizer = FakeTokenizer()
        self.max_seq_length = max_seq_length
        self.dim = dim
        self.encode_calls: list[tuple[list[str], dict[str, Any]]] = []
        self._output = output
        self._vector_length = vector_length if vector_length is not None else dim
        if reports_dim:
            self.get_sentence_embedding_dimension = lambda: self.dim  # type: ignore[method-assign]

    @property
    def encoded_texts(self) -> list[str]:
        return [text for texts, _ in self.encode_calls for text in texts]

    def encode(self, texts: list[str], **kwargs: Any) -> Any:
        self.encode_calls.append((list(texts), dict(kwargs)))
        if self._output is not None:
            return self._output
        rows = [self._vector(text) for text in texts]
        if kwargs.get("normalize_embeddings"):
            rows = [_unit(row) for row in rows]
        return rows

    def _vector(self, text: str) -> list[float]:
        """Deterministic, text-dependent and NOT unit length: scaled so a missing normalise step shows."""
        seed = int.from_bytes(hashlib.sha256(text.encode("utf-8")).digest()[:8], "big")
        rng = random.Random(seed)
        return [rng.gauss(0.0, 1.0) * 7.5 for _ in range(self._vector_length)]


def _unit(values: list[float]) -> list[float]:
    norm = math.sqrt(sum(v * v for v in values))
    return [v / norm for v in values] if norm else list(values)


def norm_of(vector: list[float]) -> float:
    return math.sqrt(sum(v * v for v in vector))


def words(count: int) -> str:
    """`count` whitespace words, i.e. `count` + 2 tokens through FakeTokenizer."""
    return " ".join(f"w{i}" for i in range(count))


@pytest.fixture
def model() -> FakeModel:
    return FakeModel()


@pytest.fixture
def embedder(model: FakeModel) -> LocalEmbedder:
    return LocalEmbedder(model=model)


# ======================================================================= construction and model checks

class TestConstruction:
    def test_the_dimension_is_the_models_own_1024(self, embedder: LocalEmbedder) -> None:
        # The model's size, not config's: EMBEDDING_DIM follows the default (OpenAI) embedder, so a run
        # that selects this embedder sets EMBEDDING_DIM to 1024 itself.
        assert embedder.dim == LOCAL_EMBEDDING_DIM == 1024

    def test_the_model_name_is_the_approved_mit_licensed_bge_model(self) -> None:
        assert MODEL_NAME == "BAAI/bge-large-en-v1.5"

    def test_an_injected_model_is_used_and_no_loader_runs(self, model: FakeModel) -> None:
        calls: list[tuple[str, str]] = []
        embedder = LocalEmbedder(model=model, loader=lambda name, device: calls.append((name, device)))
        assert calls == []  # nothing loaded: a test never pulls the 1.3 GB model
        assert embedder.embed_documents(["APOE4 carriers"])

    def test_without_a_model_the_loader_runs_at_construction_not_at_first_use(self) -> None:
        # A missing cache must fail at start-up, not three steps into an agent run.
        calls: list[tuple[str, str]] = []

        def loader(name: str, device: str) -> FakeModel:
            calls.append((name, device))
            return FakeModel()

        LocalEmbedder(loader=loader)
        assert calls == [(MODEL_NAME, DEFAULT_DEVICE)]

    def test_the_loader_gets_the_requested_name_and_device(self) -> None:
        calls: list[tuple[str, str]] = []

        def loader(name: str, device: str) -> FakeModel:
            calls.append((name, device))
            return FakeModel()

        LocalEmbedder(model_name="other/model", device="mps", loader=loader)
        assert calls == [("other/model", "mps")]

    def test_a_model_whose_output_size_disagrees_with_dim_is_rejected(self) -> None:
        with pytest.raises(ValueError) as exc:
            LocalEmbedder(model=FakeModel(dim=1536))
        message = str(exc.value)
        assert "1536" in message and str(LOCAL_EMBEDDING_DIM) in message
        assert "embedding" in message  # it says which column fixes the dimension

    @pytest.mark.parametrize("model_dim", [1, 8, 768, 1536, 3072])
    def test_any_mismatch_is_refused_and_nothing_is_embedded(self, model_dim: int) -> None:
        if model_dim == LOCAL_EMBEDDING_DIM:
            pytest.skip("that is the expected dimension")
        model = FakeModel(dim=model_dim)
        with pytest.raises(ValueError):
            LocalEmbedder(model=model)
        assert model.encode_calls == []

    def test_an_explicit_dim_must_match_the_model_too(self) -> None:
        LocalEmbedder(model=FakeModel(dim=64), dim=64)  # consistent pair is fine
        with pytest.raises(ValueError):
            LocalEmbedder(model=FakeModel(dim=64), dim=LOCAL_EMBEDDING_DIM)

    @pytest.mark.parametrize("dim", [0, -1, -1024])
    def test_dim_below_one_is_rejected(self, dim: int) -> None:
        with pytest.raises(ValueError, match="dim and batch_size"):
            LocalEmbedder(model=FakeModel(), dim=dim)

    @pytest.mark.parametrize("batch_size", [0, -1])
    def test_batch_size_below_one_is_rejected(self, batch_size: int) -> None:
        with pytest.raises(ValueError, match="dim and batch_size"):
            LocalEmbedder(model=FakeModel(), batch_size=batch_size)

    def test_it_satisfies_the_embedder_interface(self, embedder: LocalEmbedder) -> None:
        assert isinstance(embedder.dim, int) and callable(embedder.embed)


class TestMaxTokensComesFromTheModel:
    @pytest.mark.parametrize("limit", [512, 256, 128, 8192])
    def test_max_tokens_is_read_from_the_model_not_hardcoded(self, limit: int) -> None:
        embedder = LocalEmbedder(model=FakeModel(max_seq_length=limit))
        assert embedder.max_tokens == limit

    def test_the_installed_bge_model_reports_512(self, embedder: LocalEmbedder) -> None:
        assert embedder.max_tokens == BGE_MAX_TOKENS

    def test_the_limit_follows_the_model_when_it_changes(self) -> None:
        # The chunker derives its maximum chunk size from max_tokens, so these must not drift apart.
        small = LocalEmbedder(model=FakeModel(max_seq_length=64))
        assert small.max_tokens == 64
        assert small.embed_documents([words(50)])  # 52 tokens, inside 64
        with pytest.raises(ValueError):
            small.embed_documents([words(70)])

    @pytest.mark.parametrize("bad", [None, 0, -1, "512", 512.0, True, False])
    def test_a_model_without_a_usable_limit_is_refused(self, bad: Any) -> None:
        with pytest.raises(ValueError, match="max_seq_length"):
            LocalEmbedder(model=FakeModel(max_seq_length=bad))

    def test_a_missing_attribute_is_refused(self) -> None:
        class NoLimit:
            tokenizer = FakeTokenizer()

            def get_sentence_embedding_dimension(self) -> int:
                return LOCAL_EMBEDDING_DIM

        with pytest.raises(ValueError, match="max_seq_length"):
            LocalEmbedder(model=NoLimit())


# ================================================================== the 512-token refusal (the whole point)

class TestOverLongTextIsRefusedNotTruncated:
    def test_an_over_long_document_raises(self, embedder: LocalEmbedder, model: FakeModel) -> None:
        with pytest.raises(ValueError):
            embedder.embed_documents([words(600)])
        assert model.encode_calls == []  # never embedded, not even partially

    def test_the_message_names_the_token_count_and_the_limit(self, embedder: LocalEmbedder) -> None:
        text = words(600)  # 602 tokens
        with pytest.raises(ValueError) as exc:
            embedder.embed_documents([text])
        message = str(exc.value)
        assert "602" in message, message                      # what the chunk actually is
        assert str(BGE_MAX_TOKENS) in message, message        # what the model accepts
        assert "texts[0]" in message                          # which item
        assert MODEL_NAME in message                          # which model's limit
        # ... and why this is a refusal rather than a warning.
        assert "silently" in message and f"first {BGE_MAX_TOKENS} tokens" in message
        assert "stored and citable" in message

    def test_the_offending_item_is_named_by_index(self, embedder: LocalEmbedder) -> None:
        with pytest.raises(ValueError, match=r"texts\[2\]"):
            embedder.embed_documents(["short one", "short two", words(600)])

    def test_no_vector_is_returned_for_an_over_long_text(self, embedder: LocalEmbedder) -> None:
        result: Any = "untouched"
        with pytest.raises(ValueError):
            result = embedder.embed_documents([words(513)])
        assert result == "untouched"

    def test_one_over_long_item_stops_the_whole_batch(self, embedder: LocalEmbedder, model: FakeModel) -> None:
        with pytest.raises(ValueError):
            embedder.embed_documents([words(5), words(600), words(5)])
        assert model.encode_calls == []  # no partial write: callers store vectors per batch

    def test_embed_is_refused_the_same_way_as_embed_documents(self, embedder: LocalEmbedder) -> None:
        with pytest.raises(ValueError, match=str(BGE_MAX_TOKENS)):
            embedder.embed([words(600)])

    @pytest.mark.parametrize("word_count, allowed", [(1, True), (509, True), (510, True), (511, False), (900, False)])
    def test_the_boundary_is_the_models_limit_including_special_tokens(
        self, embedder: LocalEmbedder, word_count: int, allowed: bool
    ) -> None:
        # FakeTokenizer adds 2 special tokens, so 510 words == 512 tokens == the limit, and 511 is over it.
        text = words(word_count)
        assert embedder.count_tokens(text) == word_count + 2
        if allowed:
            assert len(embedder.embed_documents([text])) == 1
        else:
            with pytest.raises(ValueError):
                embedder.embed_documents([text])

    def test_a_huge_text_is_refused_quickly_and_not_embedded(self, embedder: LocalEmbedder, model: FakeModel) -> None:
        huge = words(200_000)
        with pytest.raises(ValueError, match="200002"):
            embedder.embed_documents([huge])
        assert model.encode_calls == []

    def test_an_over_long_query_raises_and_says_the_prefix_is_included(self, embedder: LocalEmbedder) -> None:
        with pytest.raises(ValueError) as exc:
            embedder.embed_query(words(600))
        message = str(exc.value)
        assert "query" in message and "prefix" in message
        assert str(BGE_MAX_TOKENS) in message

    def test_a_query_that_only_the_prefix_pushes_over_the_limit_is_refused(
        self, embedder: LocalEmbedder, model: FakeModel
    ) -> None:
        # The prefix is 8 words. 505 words of query = 507 tokens on its own (fine), 515 with the prefix.
        text = words(505)
        assert embedder.count_tokens(text) <= BGE_MAX_TOKENS
        with pytest.raises(ValueError):
            embedder.embed_query(text)
        assert model.encode_calls == []

    def test_counting_a_query_includes_the_prefix(self, embedder: LocalEmbedder) -> None:
        text = "does TREM2 affect microglial phagocytosis"
        prefix_tokens = len(QUERY_PREFIX.split())
        assert embedder.count_tokens(QUERY_PREFIX + text) == embedder.count_tokens(text) + prefix_tokens
        assert prefix_tokens > 0  # the prefix is not free, and the budget has to account for it

    def test_the_tokenizer_is_never_asked_to_truncate(self, embedder: LocalEmbedder, model: FakeModel) -> None:
        embedder.count_tokens("a short chunk")
        call = model.tokenizer.calls[-1]
        assert call["truncation"] is False      # otherwise the count would be capped at the limit
        assert call["add_special_tokens"] is True  # [CLS]/[SEP] occupy part of the 512


class TestCountTokens:
    def test_it_counts_with_the_models_own_tokenizer(self, embedder: LocalEmbedder, model: FakeModel) -> None:
        assert embedder.count_tokens("one two three") == 5  # 3 words + 2 special
        assert model.tokenizer.calls[-1]["text"] == "one two three"

    def test_an_empty_string_is_countable(self, embedder: LocalEmbedder) -> None:
        assert embedder.count_tokens("") == 2

    @pytest.mark.parametrize("bad", [None, 123, b"bytes", ["a"], 1.5])
    def test_a_non_string_is_rejected(self, embedder: LocalEmbedder, bad: Any) -> None:
        with pytest.raises(ValueError, match="text must be a string"):
            embedder.count_tokens(bad)


# ================================================== runs the tokenizer throws away (contract 18.20)

LONG_RUN = "x" * 4800

# 18.20's "verified passing" list: refusing any of these would break ingestion for the papers this
# project reads, which is the failure mode an over-wide wording or length guard produces.
LEGITIMATE_TEXTS = [
    "TREM2 expression was increased 5-fold in microglia isolated from patients.",  # ordinary prose
    "immunohistochemistry" * 5,  # 100 characters, but real sub-words: 32 tokens on the installed model
    "CC(=O)Oc1ccccc1C(=O)O",  # a SMILES string
    "ENSG00000130203 / HGNC:613 / P02649",  # an identifier list
]


class TestRunsTheTokenizerDiscardsAreRefused:
    """Contract 18.20: the 512-token wall is not the only way a chunk's content can vanish.

    bge's WordPiece tokenizer discards any unbroken run over `max_input_chars_per_word` (100) as a single
    `[UNK]`. The count is *small*, so a token-length guard cannot see it: the chunk is stored, indexed and
    cited as if it had been embedded while the model never saw a character of it, and two different runs
    embed to the same vector. `FakeTokenizer` therefore models the unknown token; before it did not have
    `unk_token_id` at all, so `_reject_if_unknown_words` returned at its first line in every test and this
    guard's body never ran once.
    """

    def test_a_long_run_is_not_caught_by_any_length_check(self, embedder: LocalEmbedder) -> None:
        # The premise of the guard: 4,800 characters count as [CLS] [UNK] [SEP].
        assert embedder.count_tokens(LONG_RUN) == 3
        assert embedder.count_tokens(LONG_RUN) < embedder.max_tokens

    @pytest.mark.parametrize(
        "payload",
        [LONG_RUN, LONG_RUN + "?", "(" + LONG_RUN + ")", "y" * 200],
        ids=["bare", "trailing_punctuation", "in_brackets", "two_hundred_chars"],
    )
    def test_a_document_holding_such_a_run_is_refused(
        self, embedder: LocalEmbedder, model: FakeModel, payload: str
    ) -> None:
        text = f"Patients carried {payload} within the cohort."
        assert embedder.count_tokens(text) <= embedder.max_tokens  # not a length problem
        with pytest.raises(ValueError) as exc:
            embedder.embed_documents([text])
        message = str(exc.value)
        assert "unknown token" in message  # it says what happened
        assert "content is lost" in message  # and that this is loss, not merely over-length
        assert model.encode_calls == []  # nothing embedded, not even partially

    def test_the_punctuation_case_really_is_two_tokens(self, model: FakeModel) -> None:
        # The first version of the guard looked for a run of exactly one unknown token and missed this:
        # WordPiece splits the "?" off, so the payload is lost across two tokens.
        ids = model.tokenizer(LONG_RUN + "?", add_special_tokens=False)["input_ids"]
        assert len(ids) == 2 and UNK_TOKEN_ID in ids

    def test_a_query_holding_such_a_run_is_refused_too(self, embedder: LocalEmbedder, model: FakeModel) -> None:
        with pytest.raises(ValueError, match="unknown token"):
            embedder.embed_query(f"what does {LONG_RUN} mean")
        assert model.encode_calls == []

    def test_the_decision_comes_from_the_tokenizer_not_from_the_length(
        self, embedder: LocalEmbedder, model: FakeModel
    ) -> None:
        with pytest.raises(ValueError):
            embedder.embed_documents([LONG_RUN])
        asked = [
            call for call in model.tokenizer.calls
            if call["text"] == LONG_RUN and call.get("add_special_tokens") is False
        ]
        assert asked, "the guard must ask the tokenizer about the run itself, not read a private attribute"

    @pytest.mark.parametrize("text", LEGITIMATE_TEXTS, ids=["prose", "long_real_word", "smiles", "identifiers"])
    def test_legitimate_text_is_still_embedded(
        self, embedder: LocalEmbedder, model: FakeModel, text: str
    ) -> None:
        """The accepted twin (CLAUDE.md): an over-wide guard refuses correct output and looks like uselessness."""
        (vector,) = embedder.embed_documents([text])
        assert len(vector) == LOCAL_EMBEDDING_DIM
        assert model.encoded_texts == [text]

    @pytest.mark.parametrize("text", LEGITIMATE_TEXTS, ids=["prose", "long_real_word", "smiles", "identifiers"])
    def test_legitimate_text_is_still_accepted_as_a_query(self, embedder: LocalEmbedder, text: str) -> None:
        assert len(embedder.embed_query(text)) == LOCAL_EMBEDDING_DIM

    def test_a_run_past_the_check_threshold_but_tokenizable_is_accepted(self, embedder: LocalEmbedder) -> None:
        # 81 characters: past the 80-character trigger, inside WordPiece's 100, made of real sub-words.
        word = "immunohistochemistry" * 4 + "x"
        assert len(word) > le._UNK_WORD_CHECK_FROM_CHARS
        assert embedder.embed_documents([f"The {word} assay was repeated in triplicate."])


# ============================================================================= bge's query/document asymmetry

class TestAsymmetry:
    def test_the_query_prefix_is_bges_instruction(self) -> None:
        assert QUERY_PREFIX == "Represent this sentence for searching relevant passages: "

    def test_the_prefix_is_exposed_for_callers(self, embedder: LocalEmbedder) -> None:
        assert embedder.query_prefix == QUERY_PREFIX

    def test_a_query_is_sent_with_the_prefix(self, embedder: LocalEmbedder, model: FakeModel) -> None:
        embedder.embed_query("TREM2 and Alzheimer risk")
        assert model.encoded_texts == [QUERY_PREFIX + "TREM2 and Alzheimer risk"]

    def test_a_document_is_sent_unchanged(self, embedder: LocalEmbedder, model: FakeModel) -> None:
        embedder.embed_documents(["TREM2 and Alzheimer risk"])
        assert model.encoded_texts == ["TREM2 and Alzheimer risk"]
        assert QUERY_PREFIX not in model.encoded_texts[0]

    def test_the_same_text_gives_different_vectors_through_the_two_paths(self, embedder: LocalEmbedder) -> None:
        text = "TREM2 R47H impairs microglial phagocytosis"
        as_document = embedder.embed_documents([text])[0]
        as_query = embedder.embed_query(text)
        assert as_document != as_query  # mixing the two degrades retrieval with no visible symptom

    def test_a_query_matching_a_prefixed_document_is_not_the_same_thing(self, embedder: LocalEmbedder) -> None:
        text = "amyloid beta aggregation"
        assert embedder.embed_query(text) == embedder.embed_documents([QUERY_PREFIX + text])[0]

    def test_embed_query_returns_one_flat_vector(self, embedder: LocalEmbedder) -> None:
        vector = embedder.embed_query("APOE4")
        assert len(vector) == LOCAL_EMBEDDING_DIM
        assert all(isinstance(value, float) for value in vector)


class TestEmbedIsTheDocumentPath:
    def test_embed_agrees_with_embed_documents(self, embedder: LocalEmbedder) -> None:
        texts = ["first passage about APOE", "second passage about MAPT"]
        assert embedder.embed(texts) == embedder.embed_documents(texts)

    def test_embed_applies_no_query_prefix(self, embedder: LocalEmbedder, model: FakeModel) -> None:
        embedder.embed(["a stored passage"])
        assert model.encoded_texts == ["a stored passage"]

    def test_embed_does_not_agree_with_embed_query(self, embedder: LocalEmbedder) -> None:
        text = "a passage that is also a query"
        assert embedder.embed([text])[0] != embedder.embed_query(text)


# ====================================================================================== vectors and encoding

class TestVectors:
    def test_vectors_are_l2_normalised(self, embedder: LocalEmbedder) -> None:
        for vector in embedder.embed_documents(["one passage", "another passage", "a third one"]):
            assert norm_of(vector) == pytest.approx(1.0, abs=1e-9)
        assert norm_of(embedder.embed_query("a question")) == pytest.approx(1.0, abs=1e-9)

    def test_normalisation_is_requested_from_the_model(self, embedder: LocalEmbedder, model: FakeModel) -> None:
        # cosine and inner product then agree, as the pgvector HNSW index assumes.
        embedder.embed_documents(["x"])
        assert model.encode_calls[0][1]["normalize_embeddings"] is True

    def test_every_vector_has_the_configured_dimension(self, embedder: LocalEmbedder) -> None:
        vectors = embedder.embed_documents(["a", "b", "c"])
        assert [len(v) for v in vectors] == [LOCAL_EMBEDDING_DIM] * 3

    def test_one_vector_per_text_in_input_order(self, embedder: LocalEmbedder) -> None:
        texts = ["alpha", "beta", "gamma", "delta"]
        vectors = embedder.embed_documents(texts)
        assert len(vectors) == 4
        singles = [embedder.embed_documents([text])[0] for text in texts]
        assert vectors == singles  # position i is the vector of texts[i]

    def test_the_same_text_always_gives_the_same_vector(self, embedder: LocalEmbedder) -> None:
        assert embedder.embed_documents(["stable"]) == embedder.embed_documents(["stable"])

    def test_values_are_plain_floats_not_numpy_scalars(self, embedder: LocalEmbedder) -> None:
        vector = embedder.embed_documents(["x"])[0]
        assert all(type(value) is float for value in vector)

    def test_a_numpy_result_is_converted_to_lists(self) -> None:
        numpy = pytest.importorskip("numpy")
        rows = numpy.ones((2, LOCAL_EMBEDDING_DIM), dtype=numpy.float32) / numpy.sqrt(LOCAL_EMBEDDING_DIM)
        embedder = LocalEmbedder(model=FakeModel(output=rows))
        vectors = embedder.embed_documents(["a", "b"])
        assert isinstance(vectors, list) and all(isinstance(v, list) for v in vectors)
        assert all(type(value) is float for value in vectors[0])
        assert norm_of(vectors[0]) == pytest.approx(1.0, abs=1e-6)

    def test_the_encode_parameters_are_explicit(self, embedder: LocalEmbedder, model: FakeModel) -> None:
        embedder.embed_documents(["x"])
        _, kwargs = model.encode_calls[0]
        assert kwargs["batch_size"] == DEFAULT_BATCH_SIZE
        assert kwargs["device"] == DEFAULT_DEVICE == "cpu"
        assert kwargs["convert_to_numpy"] is True
        assert kwargs["show_progress_bar"] is False  # no progress bars in a logged agent run

    def test_a_custom_batch_size_and_device_are_passed_through(self) -> None:
        model = FakeModel()
        embedder = LocalEmbedder(model=model, batch_size=4, device="mps")
        embedder.embed_documents(["a", "b"])
        _, kwargs = model.encode_calls[0]
        assert kwargs["batch_size"] == 4 and kwargs["device"] == "mps"


class TestMalformedModelOutput:
    def test_too_few_vectors_is_an_error(self) -> None:
        model = FakeModel(output=[[0.0] * LOCAL_EMBEDDING_DIM])
        embedder = LocalEmbedder(model=model)
        with pytest.raises(ValueError, match="1 vectors for 2 texts"):
            embedder.embed_documents(["a", "b"])

    def test_too_many_vectors_is_an_error(self) -> None:
        model = FakeModel(output=[[0.0] * LOCAL_EMBEDDING_DIM] * 3)
        embedder = LocalEmbedder(model=model)
        with pytest.raises(ValueError, match="3 vectors for 1 texts"):
            embedder.embed_documents(["a"])

    @pytest.mark.parametrize("length", [1, 8, 1023, 1025, 1536])
    def test_a_vector_of_the_wrong_length_is_an_error(self, length: int) -> None:
        # A model that does not report its size still cannot slip a wrong-length vector past.
        model = FakeModel(reports_dim=False, vector_length=length)
        embedder = LocalEmbedder(model=model)
        with pytest.raises(ValueError, match=f"{length} dimensions, expected {LOCAL_EMBEDDING_DIM}"):
            embedder.embed_documents(["a"])

    @pytest.mark.parametrize("output", [[], "vector", 7, [1.0, 2.0], [[]], [["a", "b"]], {"a": 1}])
    def test_output_that_is_not_rows_of_numbers_is_an_error(self, output: Any) -> None:
        model = FakeModel(output=output)
        embedder = LocalEmbedder(model=model)
        with pytest.raises((ValueError, TypeError)):
            embedder.embed_documents(["a"])

    def test_a_model_that_cannot_report_its_size_is_still_accepted_at_construction(self) -> None:
        embedder = LocalEmbedder(model=FakeModel(reports_dim=False))
        assert len(embedder.embed_documents(["a"])[0]) == LOCAL_EMBEDDING_DIM

    def test_an_encode_failure_propagates(self) -> None:
        class Boom(FakeModel):
            def encode(self, texts: list[str], **kwargs: Any) -> Any:
                raise RuntimeError("the model exploded")

        with pytest.raises(RuntimeError, match="exploded"):
            LocalEmbedder(model=Boom()).embed_documents(["a"])


# =========================================================== the same input validation as OpenAIEmbedder

class TestInputValidation:
    @pytest.mark.parametrize("bad", [[], (), "not a list", None, 7, {}, {"a": 1}])
    def test_an_empty_list_or_a_non_list_is_rejected(self, embedder: LocalEmbedder, bad: Any) -> None:
        with pytest.raises(ValueError, match="texts must be a non-empty list"):
            embedder.embed_documents(bad)

    @pytest.mark.parametrize("bad", [None, 7, b"bytes", ["nested"], 1.5, True])
    def test_a_non_string_item_is_rejected_by_index(self, embedder: LocalEmbedder, bad: Any) -> None:
        with pytest.raises(ValueError, match=r"texts\[1\] must be a non-empty string"):
            embedder.embed_documents(["fine", bad])

    @pytest.mark.parametrize("blank", ["", " ", "\t", "\n", "   \n\t "])
    def test_a_blank_string_is_rejected(self, embedder: LocalEmbedder, blank: str) -> None:
        with pytest.raises(ValueError, match=r"texts\[0\] must be a non-empty string"):
            embedder.embed_documents([blank])

    def test_nothing_is_embedded_when_validation_fails(self, embedder: LocalEmbedder, model: FakeModel) -> None:
        for bad in ([], [""], ["ok", None], "text"):
            with pytest.raises(ValueError):
                embedder.embed_documents(bad)  # type: ignore[arg-type]
        assert model.encode_calls == []

    def test_embed_validates_like_embed_documents(self, embedder: LocalEmbedder) -> None:
        with pytest.raises(ValueError, match="non-empty list"):
            embedder.embed([])

    @pytest.mark.parametrize("bad", ["", "   ", "\n", None, 7, ["query"], b"q"])
    def test_a_query_must_be_a_non_blank_string(self, embedder: LocalEmbedder, bad: Any, model: FakeModel) -> None:
        with pytest.raises(ValueError, match="text must be a non-empty string"):
            embedder.embed_query(bad)
        assert model.encode_calls == []

    def test_unicode_and_whitespace_inside_a_text_are_kept(self, embedder: LocalEmbedder, model: FakeModel) -> None:
        text = "Aβ42 and α-synuclein were  measured\tin CSF"
        embedder.embed_documents([text])
        assert model.encoded_texts == [text]  # the embedder never rewrites the text it was given


# ========================================================================== a missing model cache (no download)

class FakeSentenceTransformers(types.ModuleType):
    """A stand-in `sentence_transformers` module: records the constructor call or raises instead of downloading."""

    def __init__(self, error: BaseException | None = None) -> None:
        super().__init__("sentence_transformers")
        self.calls: list[tuple[tuple[Any, ...], dict[str, Any]]] = []
        self._error = error
        module = self

        class SentenceTransformer:  # noqa: N801 - mirrors the real class name
            def __new__(cls, *args: Any, **kwargs: Any) -> Any:
                module.calls.append((args, kwargs))
                if module._error is not None:
                    raise module._error
                return FakeModel()

        self.SentenceTransformer = SentenceTransformer


@pytest.fixture
def fresh_cache(monkeypatch: pytest.MonkeyPatch) -> None:
    """Empty the per-process model cache so these tests cannot see each other's fakes."""
    monkeypatch.setattr(le, "_MODELS", {})


class TestLoadModel:
    def test_a_missing_cache_raises_a_clear_error_naming_the_warm_up_step(
        self, monkeypatch: pytest.MonkeyPatch, fresh_cache: None
    ) -> None:
        fake = FakeSentenceTransformers(OSError("no such file or directory"))
        monkeypatch.setitem(sys.modules, "sentence_transformers", fake)
        with pytest.raises(LLMError) as exc:
            load_model()
        message = str(exc.value)
        assert MODEL_NAME in message
        assert "local" in message and "cache" in message            # what is wrong
        assert "SentenceTransformer" in message and "python -c" in message  # the exact warm-up command

    def test_a_missing_cache_is_not_a_retryable_failure(
        self, monkeypatch: pytest.MonkeyPatch, fresh_cache: None
    ) -> None:
        # Backing off and trying again cannot put a 1.3 GB model in the cache; the owner has to.
        monkeypatch.setitem(sys.modules, "sentence_transformers", FakeSentenceTransformers(OSError("missing")))
        with pytest.raises(LLMError) as exc:
            load_model()
        assert not isinstance(exc.value, RetryableLLMError)

    def test_the_model_is_never_downloaded_inside_a_call(
        self, monkeypatch: pytest.MonkeyPatch, fresh_cache: None
    ) -> None:
        fake = FakeSentenceTransformers()
        monkeypatch.setitem(sys.modules, "sentence_transformers", fake)
        load_model()
        (args, kwargs) = fake.calls[0]
        assert args == (MODEL_NAME,)
        assert kwargs["local_files_only"] is True  # a tool call must not start a multi-gigabyte download
        assert kwargs["device"] == DEFAULT_DEVICE

    def test_the_model_is_loaded_once_per_name_and_device(
        self, monkeypatch: pytest.MonkeyPatch, fresh_cache: None
    ) -> None:
        fake = FakeSentenceTransformers()
        monkeypatch.setitem(sys.modules, "sentence_transformers", fake)
        first = load_model()
        second = load_model()
        assert first is second and len(fake.calls) == 1  # seconds and ~1.3 GB each time, otherwise
        load_model(device="mps")
        assert len(fake.calls) == 2
        load_model("other/model")
        assert len(fake.calls) == 3

    def test_a_load_failure_is_not_cached(self, monkeypatch: pytest.MonkeyPatch, fresh_cache: None) -> None:
        broken = FakeSentenceTransformers(OSError("missing"))
        monkeypatch.setitem(sys.modules, "sentence_transformers", broken)
        with pytest.raises(LLMError):
            load_model()
        working = FakeSentenceTransformers()
        monkeypatch.setitem(sys.modules, "sentence_transformers", working)
        assert load_model() is not None and len(working.calls) == 1

    def test_an_unexpected_error_from_the_library_is_not_swallowed(
        self, monkeypatch: pytest.MonkeyPatch, fresh_cache: None
    ) -> None:
        monkeypatch.setitem(sys.modules, "sentence_transformers", FakeSentenceTransformers(RuntimeError("cuda")))
        with pytest.raises(RuntimeError, match="cuda"):
            load_model()

    def test_the_constructing_embedder_surfaces_the_cache_error(
        self, monkeypatch: pytest.MonkeyPatch, fresh_cache: None
    ) -> None:
        monkeypatch.setitem(sys.modules, "sentence_transformers", FakeSentenceTransformers(OSError("missing")))
        with pytest.raises(LLMError, match="cache"):
            LocalEmbedder()


# ================================================================================= config (Settings, 18.12)

class TestSettings:
    def test_the_default_is_openai_and_local_is_still_selectable(self) -> None:
        assert Settings().embedder == "openai"
        assert Settings(embedder="local").embedder == "local"

    def test_settings_takes_its_dimension_from_config(self) -> None:
        assert Settings().embedding_dim == EMBEDDING_DIM

    @pytest.mark.parametrize("value", ["local", "openai"])
    def test_both_embedders_are_accepted(self, value: str) -> None:
        assert Settings(embedder=value).embedder == value

    @pytest.mark.parametrize(
        "value", ["Local", "LOCAL", "OpenAI", "bge", "huggingface", "", " local", "none", None, 1, True, ["local"]]
    )
    def test_anything_else_is_rejected(self, value: Any) -> None:
        with pytest.raises(ValidationError):
            Settings(embedder=value)

    @pytest.mark.parametrize("value", ["local", "openai"])
    def test_the_environment_can_select_the_embedder(self, value: str) -> None:
        settings = load_settings(env_file=None, environ={"EMBEDDER": value})
        assert settings.embedder == value

    def test_an_unknown_embedder_in_the_environment_is_refused(self) -> None:
        with pytest.raises(ValidationError):
            load_settings(env_file=None, environ={"EMBEDDER": "cohere"})

    def test_the_dimension_can_be_overridden_for_a_run(self) -> None:
        settings = load_settings(env_file=None, environ={"EMBEDDING_DIM": "768"})
        assert settings.embedding_dim == 768

    @pytest.mark.parametrize("value", ["lots", "1024.5", "1e3", " "])
    def test_a_nonsense_dimension_is_refused(self, value: str) -> None:
        with pytest.raises(ValidationError):
            load_settings(env_file=None, environ={"EMBEDDING_DIM": value})

    def test_an_empty_variable_counts_as_unset(self) -> None:
        assert load_settings(env_file=None, environ={"EMBEDDING_DIM": ""}).embedding_dim == EMBEDDING_DIM

    @pytest.mark.parametrize("value", ["0", "-1", "-1024"])
    def test_a_dimension_below_one_is_refused(self, value: str) -> None:
        """Was an xfail: `Settings.embedding_dim` had no lower bound, so a zero or negative
        EMBEDDING_DIM loaded happily and only failed much later, at an embedder's own dim check or at
        Postgres rejecting the vector -- far from the setting that caused it. `Field(gt=0)` closed it.
        """
        with pytest.raises(ValidationError):
            load_settings(env_file=None, environ={"EMBEDDING_DIM": value})
