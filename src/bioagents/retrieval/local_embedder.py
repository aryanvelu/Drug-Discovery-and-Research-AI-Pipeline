"""Local open-source embedder (BAAI/bge-large-en-v1.5) implementing the `Embedder` protocol.

Two things about this model differ from OpenAI's and are silent failures if ignored:

1. Its context window is 512 tokens, not 8,191. sentence-transformers truncates longer input without
   error or warning, so a chunk sized for OpenAI would be embedded from its first 512 tokens while the
   whole chunk is stored and cited as if it had been embedded. This class therefore counts tokens with
   the model's own tokenizer and refuses over-long text instead of embedding a prefix. Callers (the
   chunker) derive their maximum size from `max_tokens` rather than hard-coding 512.
2. bge is asymmetric: a query needs the instruction prefix, a document must not have one. Mixing the two
   degrades retrieval with no visible symptom, so documents and queries have separate methods.
"""
from __future__ import annotations

import logging
import time
from collections.abc import Callable
from typing import Any

from bioagents.llm.errors import LLMError
from bioagents.retrieval.embedder import _check_texts

logger = logging.getLogger(__name__)

MODEL_NAME = "BAAI/bge-large-en-v1.5"  # MIT licence, 1024 dims (owner approved 2026-11-05)
# Words at or under this length always tokenize into real sub-words, so the [UNK] check skips
# them. bge's WordPiece limit is 100 characters; this stays below it with room to spare.
_UNK_WORD_CHECK_FROM_CHARS = 80
LOCAL_EMBEDDING_DIM = 1024
DEFAULT_BATCH_SIZE = 16
DEFAULT_DEVICE = "cpu"

# bge retrieval models are trained with this instruction on the query side only. Documents get nothing.
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

_WARM_HINT = (
    f'warm the local HuggingFace cache once, outside any agent run, with: '
    f'python -c "from sentence_transformers import SentenceTransformer; '
    f"SentenceTransformer('{MODEL_NAME}')\""
)

# One loaded model per (name, device) per process: loading costs seconds and ~1.3 GB, and nothing about
# it is request-specific.
_MODELS: dict[tuple[str, str], Any] = {}


def load_model(model_name: str = MODEL_NAME, device: str = DEFAULT_DEVICE) -> Any:
    """Return the SentenceTransformer for (model_name, device), loading it from the local cache only once."""
    key = (model_name, device)
    cached = _MODELS.get(key)
    if cached is not None:
        return cached
    # Imported here, not at module import: sentence-transformers pulls in torch (slow), and this module is
    # imported by code that may never embed anything.
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:  # pragma: no cover - the dependency is pinned in pyproject.toml
        raise LLMError(f"sentence-transformers is not installed, so {model_name} cannot be used") from exc
    started = time.monotonic()
    try:
        # local_files_only: a tool call must never trigger a multi-gigabyte download mid-run.
        model = SentenceTransformer(model_name, device=device, local_files_only=True)
    except OSError as exc:
        raise LLMError(
            f"the embedding model {model_name!r} is not in the local HuggingFace cache; {_WARM_HINT}"
        ) from exc
    logger.info(
        "loaded embedding model %s on %s in %.1fs (max_seq_length=%s)",
        model_name, device, time.monotonic() - started, getattr(model, "max_seq_length", "?"),
    )
    _MODELS[key] = model
    return model


class LocalEmbedder:
    """Embeds texts locally with bge-large-en-v1.5: 1024 dims, L2-normalised, and refuses over-long text."""

    def __init__(
        self,
        model: Any | None = None,
        model_name: str = MODEL_NAME,
        device: str = DEFAULT_DEVICE,
        dim: int = LOCAL_EMBEDDING_DIM,
        batch_size: int = DEFAULT_BATCH_SIZE,
        loader: Callable[[str, str], Any] = load_model,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if dim < 1 or batch_size < 1:
            raise ValueError("dim and batch_size must be >= 1")
        self.dim = dim
        self._model_name = model_name
        self._device = device
        self._batch_size = batch_size
        self._clock = clock
        # Loaded now, not on first use: a missing model cache must fail at start-up, not mid-run.
        self._model = model if model is not None else loader(model_name, device)
        self._max_tokens = _read_max_tokens(self._model, model_name)
        self._check_model_dim()

    @property
    def max_tokens(self) -> int:
        """The model's hard input limit in tokens; the chunker derives its maximum chunk size from this."""
        return self._max_tokens

    @property
    def query_prefix(self) -> str:
        """The instruction prefix bge expects on queries (and never on documents)."""
        return QUERY_PREFIX

    def count_tokens(self, text: str) -> int:
        """Count the tokens the model would see, including its special tokens, using the model's tokenizer."""
        if not isinstance(text, str):
            raise ValueError("text must be a string")
        encoded = self._model.tokenizer(text, add_special_tokens=True, truncation=False, verbose=False)
        return len(encoded["input_ids"])

    def embed(self, texts: list[str]) -> list[list[float]]:
        """The `Embedder` protocol method: the *document* path (no query prefix). Same as `embed_documents`."""
        return self.embed_documents(texts)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Embed passages for storage/retrieval, with no instruction prefix; refuses any over-long text."""
        _check_texts(texts)
        for index, text in enumerate(texts):
            self._reject_if_too_long(text, label=f"texts[{index}]")
        return self._encode(list(texts))

    def embed_query(self, text: str) -> list[float]:
        """Embed one search query with bge's instruction prefix; refuses if the prefixed query is over-long."""
        if not isinstance(text, str) or not text.strip():  # same rule as _check_texts, clearer message
            raise ValueError("text must be a non-empty string")
        prefixed = QUERY_PREFIX + text
        self._reject_if_too_long(prefixed, label="query (including the query prefix)")
        return self._encode([prefixed])[0]

    def _encode(self, texts: list[str]) -> list[list[float]]:
        """Run the model over already-validated texts and return L2-normalised vectors in input order."""
        started = self._clock()
        result = self._model.encode(
            texts,
            batch_size=self._batch_size,
            normalize_embeddings=True,  # cosine and inner product then agree, as the pgvector index assumes
            convert_to_numpy=True,
            device=self._device,
            show_progress_bar=False,
        )
        vectors = _as_float_rows(result)
        if len(vectors) != len(texts):
            raise ValueError(f"the model returned {len(vectors)} vectors for {len(texts)} texts")
        for index, vector in enumerate(vectors):
            if len(vector) != self.dim:
                raise ValueError(f"vector {index} has {len(vector)} dimensions, expected {self.dim}")
        logger.debug("embedded %d text(s) with %s in %.2fs", len(texts), self._model_name, self._clock() - started)
        return vectors

    def _reject_if_too_long(self, text: str, *, label: str) -> None:
        """Refuse text the model would silently truncate, naming it, its token count and the limit."""
        count = self.count_tokens(text)
        if count > self._max_tokens:
            raise ValueError(
                f"{label} is {count} tokens, over the {self._max_tokens}-token limit of {self._model_name} "
                f"(starts: {text[:60]!r}); split it into smaller pieces. Embedding it would silently use only "
                f"the first {self._max_tokens} tokens while the whole text stayed stored and citable."
            )
        self._reject_if_unknown_words(text, label=label)

    def _reject_if_unknown_words(self, text: str, *, label: str) -> None:
        """Refuse text holding a word the tokenizer discards as `[UNK]`, which loses it without truncating.

        The 512-token ceiling is not the only way content can vanish. bge's WordPiece tokenizer has a
        `max_input_chars_per_word` (100 for this model), and any longer unbroken run collapses to a single
        `[UNK]`. Measured: a 4,800-character run counts as **3** tokens, passes every length check, and
        embeds happily -- and two *different* 4,800-character runs produce vectors with cosine 1.0000,
        because both reduce to `[CLS] [UNK] [SEP]`. The chunk would be stored and cited as if embedded
        while the model never saw a character of it. That is the same silent-loss failure as truncation,
        so it gets the same answer: refuse, and say which word.

        Detected by asking the tokenizer rather than reading a private attribute: a long word that encodes
        to exactly one unknown token is one the model cannot see.
        """
        tokenizer = getattr(self._model, "tokenizer", None)
        unk_id = getattr(tokenizer, "unk_token_id", None)
        if tokenizer is None or unk_id is None:
            return  # a stand-in model/tokenizer with no unknown token; nothing to check
        for word in text.split():
            if len(word) <= _UNK_WORD_CHECK_FROM_CHARS:
                continue
            ids = tokenizer(word, add_special_tokens=False, truncation=False,
                            verbose=False)["input_ids"]
            # Any unknown token in a long run, not just a run that is exactly one: WordPiece splits
            # trailing punctuation off, so "<4800 chars>?" tokenizes to [UNK] + "?" -- two tokens, with
            # the whole payload still lost. Checking for one token missed exactly that case.
            if unk_id in ids:
                raise ValueError(
                    f"{label} contains a {len(word)}-character unbroken run that {self._model_name} "
                    f"reduces to a single unknown token, so the model would never see it (starts: "
                    f"{word[:60]!r}). It is not too long by the token count -- it counts as one token -- "
                    f"but its content is lost, and two different runs like this embed to the same vector. "
                    f"Split or drop it before embedding."
                )

    def _check_model_dim(self) -> None:
        """Fail loudly if the loaded model's output size is not the `dim` the database column expects."""
        getter = getattr(self._model, "get_embedding_dimension", None) or getattr(
            self._model, "get_sentence_embedding_dimension", None
        )
        if getter is None:
            return  # a stand-in model that does not report its size; _encode still checks every vector
        actual = getter()
        if actual is not None and int(actual) != self.dim:
            raise ValueError(
                f"{self._model_name} produces {actual}-dimensional vectors, but {self.dim} was expected "
                "(the chunks.embedding column fixes the dimension)"
            )


def _read_max_tokens(model: Any, model_name: str) -> int:
    """Read the model's token limit; without a usable one we cannot promise no silent truncation."""
    value = getattr(model, "max_seq_length", None)
    if not isinstance(value, int) or isinstance(value, bool) or value < 1:
        raise ValueError(f"{model_name} does not report a usable max_seq_length (got {value!r})")
    return value


def _as_float_rows(result: Any) -> list[list[float]]:
    """Turn the encoder's output (numpy array or nested sequence) into plain lists of floats."""
    rows = result.tolist() if hasattr(result, "tolist") else result
    if not isinstance(rows, list) or not rows or not all(isinstance(row, (list, tuple)) for row in rows):
        raise ValueError("the model did not return one vector per text")
    return [[float(value) for value in row] for row in rows]
