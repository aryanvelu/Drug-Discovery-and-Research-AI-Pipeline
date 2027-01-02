# Contract: shared core and literature pipeline (Waves 1-3)

Source of truth for file paths, names, signatures, errors and the DB schema. Builders implement it exactly; test-writers test against it. If something is wrong or ambiguous, report it; do not improvise. Design choices are listed with their tradeoff so they can be reviewed and changed here once, before code depends on them.

## 1. Conventions

- Python 3.14 (venv at `.venv`), package `bioagents` in `src/bioagents/`, imported with `PYTHONPATH=src` (no editable install: parallel worktrees would clash). Pytest is configured in `pyproject.toml` (`pythonpath = ["src"]`).
- `from __future__ import annotations` in every module. Type hints everywhere. pydantic v2 for data models. Standard `logging` for diagnostics (never `print`).
- **Synchronous code**, not async. Tradeoff: simpler to test and reason about; FastAPI runs sync endpoints in a thread pool; revisit only if throughput demands it.
- Time, sleep and randomness are injectable parameters with defaults (`sleep=time.sleep`, `clock=time.monotonic`, `rng=random.random`).
- No network or DB access at import time. No secrets in code or logs. Settings come from `bioagents.config.load_settings()` (already written: `Settings`, `EMBEDDING_DIM` (**1536**; 1024 while the local embedder was the default), `MIN_PUB_YEAR = 2020`).
- Each piece owns exactly one directory (section 3). No piece edits another's files.
- Dependencies are fixed by `pyproject.toml`. HTTP client for our own calls is `httpx` (tests use `httpx.MockTransport`).
- DB tests are marked `@pytest.mark.db` and skipped unless `RUN_DB_TESTS=1` (set only in the main checkout, which has `.env`). Everything else must run with no DB, no network and no API keys.

## 2. Model and provider choices (config, never hard-coded in logic)

| Role | Default | Where |
|---|---|---|
| Agent loops, bulk steps | `claude-haiku-5-5` | `Settings.agent_model` |
| Hard reasoning | `claude-opus-5-6` | `Settings.reasoning_model` |
| Embeddings | **OpenAI `text-embedding-3-small`, 1536 dims** (BAAI/bge-large-en-v1.5 locally at 1024 dims while `local` was the default) | `Settings.embedder` selects `local` or `openai`, behind the `Embedder` interface |

## 3. Layout and ownership

```
src/bioagents/
  config.py                 (done)
  llm/        piece 0.3    types, errors, retry, anthropic client, fake client
  tools/      piece 0.4    registry + validation
  steplog/    piece 0.5    step logger, sinks, redaction, run recorder
  db/         piece 0.2    connection, migrations runner, migrations/*.sql
  retrieval/  piece 0.6    embedder, search, session, citation guard, tools (Wave 2)
  agent/      piece 0.7    agent loop                                       (Wave 2)
  literature/ piece 1.1    PubMed + PMC fetcher/parser                      (Wave 2)
tests/<same names>/        written by test-writer, never by builders
```
Wave 1 = pieces 0.2, 0.3, 0.4, 0.5 (independent, built in parallel). Wave 2 = pieces 0.6, 0.7, 1.1 (section 9). Wave 3 = pieces 1.2 (chunk/embed/ingest), 1.3 (literature Q&A agent), 1.4 (citation & quote agent); their interfaces are added before Wave 3 starts.

## 4. Piece 0.3: `bioagents.llm`

Files: `types.py`, `errors.py`, `retry.py`, `anthropic_client.py`, `fake.py`, `__init__.py` (re-exports the names below).

```python
# types.py
class ToolSpec(BaseModel):            # what we advertise to the model
    name: str; description: str; input_schema: dict[str, Any]; strict: bool = True
class Message(BaseModel):
    role: Literal["user", "assistant"]
    content: str | list[dict[str, Any]]   # block dicts exactly as the provider sent/expects
class Usage(BaseModel):
    input_tokens: int = 0; output_tokens: int = 0
    cache_read_tokens: int = 0; cache_write_tokens: int = 0
class ToolCall(BaseModel):
    id: str; name: str; input: dict[str, Any]
class LLMRequest(BaseModel):
    model: str; system: str; messages: list[Message]
    tools: list[ToolSpec] = []
    max_tokens: int = 16000             # validated: 1..16000 (non-streaming only in v1)
    effort: Literal["low","medium","high","xhigh","max"] | None = None
    timeout_s: float = 120.0            # validated: > 0
class LLMResponse(BaseModel):
    text: str                           # all text blocks joined
    tool_calls: list[ToolCall]
    stop_reason: Literal["end_turn","tool_use","max_tokens","refusal","pause_turn","other"]
    usage: Usage; model: str
    assistant_content: list[dict[str, Any]]   # raw blocks incl. thinking; append VERBATIM as the next assistant message
    stop_details: dict[str, Any] | None = None  # refusal category etc.

class LLMClient(Protocol):
    def complete(self, request: LLMRequest) -> LLMResponse: ...
```

```python
# errors.py
class LLMError(Exception): ...
class RetryableLLMError(LLMError):   retry_after_s: float | None = None
class LLMTimeoutError(RetryableLLMError); class LLMRateLimitError(RetryableLLMError)
class LLMServerError(RetryableLLMError); class LLMConnectionError(RetryableLLMError)
class LLMBadRequestError(LLMError); class LLMAuthError(LLMError)   # never retried
```
A refusal is NOT an exception: it is `stop_reason == "refusal"` on a normal response; the agent loop decides what to do.

```python
# retry.py
@dataclass(frozen=True)
class RetryPolicy:
    max_attempts: int = 4; base_delay_s: float = 1.0; max_delay_s: float = 30.0; jitter: float = 0.2
class RetryingClient:               # implements LLMClient
    def __init__(self, inner: LLMClient, policy: RetryPolicy = RetryPolicy(),
                 sleep: Callable[[float], None] = time.sleep, rng: Callable[[], float] = random.random,
                 on_retry: Callable[[int, RetryableLLMError, float], None] | None = None): ...
```
Delay before retry n (1-based) = `min(max_delay_s, base_delay_s * 2**(n-1))`, multiplied by `1 + jitter*(2*rng()-1)`, and never less than `retry_after_s` if the error carries one. Only `RetryableLLMError` is retried; after `max_attempts` the last error is re-raised. (Rule 3: exponential backoff.)

```python
# anthropic_client.py
class AnthropicClient:              # implements LLMClient
    def __init__(self, api_key: str | None = None, client: Any | None = None): ...
```
- Builds `anthropic.Anthropic(api_key=..., max_retries=0)`: the SDK must NOT retry (we own retries and timeouts so waits do not multiply). `client` can be injected for tests. Per call use the request's `timeout_s`.
- Calls `client.messages.create(model, max_tokens, system, messages, tools, timeout)`; adds `output_config={"effort": e}` only when `effort` is set.
- **Never send** `temperature`, `top_p`, `top_k`, an assistant prefill, `thinking: disabled`, `budget_tokens`, or a forced `tool_choice`. Tools go with `tool_choice` omitted (auto) and `strict: true`. Leave `thinking` omitted. See section 7 for why.
- Map SDK exceptions with a most-specific-first chain to the errors above (timeout, 429 with `retry-after`, >=500, connection, 400/404/422 -> `LLMBadRequestError`, 401/403 -> `LLMAuthError`).
- Fill `assistant_content` from the response content blocks (as plain dicts via the SDK's model dump), unmodified.
- Map `stop_reason`; unknown values -> `"other"`. For a refusal copy `stop_details`.
- Never log or include the API key in any message.

```python
# fake.py
class FakeLLMClient:                # implements LLMClient; for every test in the project
    def __init__(self, script: list[LLMResponse | Exception]): ...
    requests: list[LLMRequest]      # every request received, in order
    def complete(self, request): ...   # pops the next scripted item; raises it if it is an Exception; raises AssertionError("fake LLM script exhausted") when empty
def text_response(text: str, **kw) -> LLMResponse            # helper: end_turn, no tools
def tool_call_response(*calls: ToolCall, text: str = "") -> LLMResponse   # helper: stop_reason "tool_use"
```

## 5. Piece 0.4: `bioagents.tools`

Files: `registry.py`, `types.py`, `__init__.py`.

```python
class ToolContext(BaseModel):       # passed to every tool function
    model_config = ConfigDict(arbitrary_types_allowed=True)
    run_id: str; settings: Settings | None = None; extra: dict[str, Any] = {}

class Tool(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)
    name: str                       # ^[a-z][a-z0-9_]{0,63}$
    description: str                # non-empty
    input_model: type[BaseModel]    # MUST set extra="forbid"; registry rejects it otherwise
    fn: Callable[[BaseModel, ToolContext], Any]
    timeout_s: float = 30.0

class ToolResult(BaseModel):
    tool_name: str; ok: bool; content: str   # content is what the model sees (JSON string or error text)
    data: Any = None                         # python value on success
    error_kind: Literal["unknown_tool","invalid_arguments","timeout","exception"] | None = None
    duration_ms: int = 0

class ToolRegistry:
    def register(self, tool: Tool) -> None            # duplicate name -> ValueError
    def get(self, name: str) -> Tool | None
    def specs(self) -> list[ToolSpec]                 # ToolSpec from bioagents.llm.types
    def execute(self, name: str, raw_input: Any, ctx: ToolContext) -> ToolResult   # NEVER raises
```
`execute` rules (rule 4): unknown tool -> `ok=False, error_kind="unknown_tool"`; `raw_input` must be a dict; validate with `input_model.model_validate` -> on `ValidationError` return `ok=False, error_kind="invalid_arguments"` with a concise per-field message (`field: problem`), no stack trace, and the tool function is NOT called; run `fn` in a worker thread with `timeout_s` -> `error_kind="timeout"`; any exception from `fn` -> `error_kind="exception"` with `"<ExceptionType>: <message truncated to 500 chars>"`; on success `content` = JSON of the (pydantic-serialisable) result, truncated to 20,000 characters with a visible `...[truncated]` marker. `duration_ms` always set.

Tool input models must NOT use free-form `dict` fields (strict mode turns them into empty objects in the advertised schema); use typed sub-models, lists or enums instead. (Decision after piece 0.4.)

`specs()`: JSON schema from `input_model.model_json_schema()` with `additionalProperties: false` on every object, and `strict=True`. Strict mode accepts only a subset of JSON Schema (for example numeric range keywords may be rejected): check the strict-tool section of the Claude docs (section 7) and remove unsupported keywords from the ADVERTISED schema only; pydantic keeps enforcing them in `execute`.

## 6. Piece 0.5: `bioagents.steplog`

Files: `record.py`, `redact.py`, `sinks.py`, `logger.py`, `runs.py`, `__init__.py`.

```python
class StepRecord(BaseModel):
    run_id: str; step_index: int
    kind: Literal["llm","tool","guard"]; name: str
    inputs: dict[str, Any]; output: Any = None; error: str | None = None
    duration_ms: int; started_at: datetime
    meta: dict[str, Any] = {}       # model, token usage, stop_reason, ...

class StepSink(Protocol):
    def write(self, record: StepRecord) -> None: ...
class MemorySink: records: list[StepRecord]
class JsonlSink: def __init__(self, path: Path)         # appends one JSON line per record, flushes
class PostgresSink: def __init__(self, conn_factory: Callable[[], Connection])   # inserts into run_steps

class StepLogger:
    def __init__(self, run_id: str, sinks: Sequence[StepSink], redact: Callable[[Any], Any] = redact_default,
                 clock: Callable[[], float] = time.monotonic, now: Callable[[], datetime] = utcnow)
    def log(self, kind, name, inputs, output=None, error=None, duration_ms=0, meta=None) -> StepRecord
    @contextmanager
    def timed(self, kind, name, inputs) -> Iterator[StepHandle]   # handle.set_output(x), handle.set_meta(**kw); records duration and any exception (re-raised)
```
`step_index` auto-increments from 0 per logger. A failing sink must never crash the agent: catch, `logging.exception`, continue with the other sinks.

`redact_default(value)`: recursively masks dict values whose key matches `(?i)(api[_-]?key|token|secret|password|authorization|credential)` and any string containing `sk-ant-...`, `sk-...` (20+ chars), or `Bearer <token>`; truncates strings over 10,000 chars with a marker. Applied to `inputs`, `output`, `error`, `meta` before every sink write.

`runs.py`: `create_run(conn, agent: str, model: str, config: dict, input: dict) -> str` (UUID string), `finish_run(conn, run_id, status: Literal["ok","error","max_steps","refused"], output: dict | None)`.

## 7. Claude API rules (apply to `AnthropicClient` and anything that calls Claude)

Reference (authoritative over memory): `/private/tmp/claude-501/bundled-skills/2.1.301/aa6803245adde85f708b411c645c0a6a/claude-api/` -> `python/claude-api/README.md`, `python/claude-api/tool-use.md`, `shared/tool-use-concepts.md`, `shared/error-codes.md`. If that folder is missing, use https://github.com/anthropics/anthropic-sdk-python and https://docs.claude.com. SDK is `anthropic==1.17.0` (1.x; 2.x exists but is not what these docs cover).

- Models: `claude-haiku-5-5` (loops), `claude-opus-5-6` (hard reasoning). Never add date suffixes.
- Haiku 5.5 and Opus 5.5: no `temperature`/`top_p`/`top_k` (400), no prefill (400), no `thinking: disabled`/`budget_tokens` (400); thinking stays at its default. Forced `tool_choice` `any`/`tool` is a 400 on Opus 5.5: use auto + `strict: true`.
- In a tool loop, append `response.assistant_content` back unchanged (thinking blocks included) and return all `tool_result` blocks for one assistant turn in ONE user message.
- Always read `stop_reason` before `content`; `"refusal"` is a normal 200 response.
- Parse tool inputs as JSON data, never by string matching.
- Typed exceptions: `anthropic.APITimeoutError`, `RateLimitError`, `APIConnectionError`, `InternalServerError`/status >=500, `BadRequestError`, `AuthenticationError`, `PermissionDeniedError`, `NotFoundError` (check exact names in `shared/error-codes.md`).

## 8. Piece 0.2: `bioagents.db`

Files: `connection.py`, `migrate.py`, `migrations/0001_init.sql`, `__init__.py`.

```python
def connect(settings: Settings | None = None, dsn: str | None = None) -> psycopg.Connection   # autocommit=False, row_factory=dict_row; registers pgvector adapters
def apply_migrations(conn, directory: Path | None = None) -> list[str]   # applies *.sql in filename order inside a transaction each, records in schema_migrations, skips applied, returns newly applied versions; idempotent
def applied_versions(conn) -> list[str]
```
Migrations are plain `.sql` files named `NNNN_description.sql`; no migration framework (tradeoff: none to learn, less tooling; revisit if migrations get complex). Applied migrations are never edited; changes go in new files.

`0001_init.sql` (exactly this schema; types and constraints are part of the contract):

```sql
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE documents (
  id            BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
  source        TEXT NOT NULL CHECK (source IN ('pubmed','pmc')),
  pmid          TEXT UNIQUE,
  pmcid         TEXT UNIQUE,
  doi           TEXT,
  title         TEXT NOT NULL,
  authors       JSONB NOT NULL DEFAULT '[]',          -- [{"family": "...", "given": "..."}]
  journal       TEXT,
  pub_year      INT  NOT NULL CHECK (pub_year >= 2020),
  pub_date      DATE,
  abstract      TEXT,
  license       TEXT,
  has_full_text BOOLEAN NOT NULL DEFAULT FALSE,
  url           TEXT,
  fetched_at    TIMESTAMPTZ NOT NULL DEFAULT now(),
  CHECK (pmid IS NOT NULL OR pmcid IS NOT NULL)
);

CREATE TABLE chunks (
  id            BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,   -- this is the citable "chunk ID"
  document_id   BIGINT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
  chunk_index   INT NOT NULL,
  section       TEXT NOT NULL,                                     -- abstract, introduction, methods, results, discussion, other
  text          TEXT NOT NULL,
  evidence_tier TEXT NOT NULL CHECK (evidence_tier IN ('literature','database','computational_prediction')),
  gene_ids      TEXT[] NOT NULL DEFAULT '{}',
  embedding     vector(1536),   -- set to vector(1024) by migration 0005, back to vector(1536) by 0010
  token_count   INT,
  created_at    TIMESTAMPTZ NOT NULL DEFAULT now(),
  UNIQUE (document_id, chunk_index)
);
CREATE INDEX chunks_embedding_hnsw ON chunks USING hnsw (embedding vector_cosine_ops);
CREATE INDEX chunks_gene_ids_gin  ON chunks USING gin (gene_ids);
CREATE INDEX chunks_text_fts      ON chunks USING gin (to_tsvector('english', text));

CREATE TABLE runs (
  id          UUID PRIMARY KEY DEFAULT gen_random_uuid(),
  agent       TEXT NOT NULL,
  model       TEXT NOT NULL,
  status      TEXT NOT NULL DEFAULT 'running' CHECK (status IN ('running','ok','error','max_steps','refused')),
  config      JSONB NOT NULL DEFAULT '{}',
  input       JSONB NOT NULL DEFAULT '{}',
  output      JSONB,
  started_at  TIMESTAMPTZ NOT NULL DEFAULT now(),
  finished_at TIMESTAMPTZ
);
-- Migration 0012 adds `user_id TEXT` (NULL = belongs to no person) and row-level security; see 24.3.

CREATE TABLE run_steps (
  id          BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
  run_id      UUID NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
  step_index  INT  NOT NULL,
  kind        TEXT NOT NULL CHECK (kind IN ('llm','tool','guard')),
  name        TEXT NOT NULL,
  inputs      JSONB NOT NULL DEFAULT '{}',
  output      JSONB,
  error       TEXT,
  duration_ms INT NOT NULL,
  meta        JSONB NOT NULL DEFAULT '{}',
  started_at  TIMESTAMPTZ NOT NULL,
  UNIQUE (run_id, step_index)
);

CREATE TABLE citations (
  id               BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
  run_id           UUID   NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
  document_id      BIGINT NOT NULL REFERENCES documents(id),
  chunk_id         BIGINT REFERENCES chunks(id),
  kind             TEXT NOT NULL CHECK (kind IN ('quote','metadata')),
  claim            TEXT NOT NULL,
  quote            TEXT,
  quote_word_count INT,
  ref_number       INT NOT NULL,
  created_at       TIMESTAMPTZ NOT NULL DEFAULT now(),
  CHECK (
    (kind = 'quote' AND chunk_id IS NOT NULL AND quote IS NOT NULL AND quote_word_count IS NOT NULL AND quote_word_count BETWEEN 1 AND 40)
    OR (kind = 'metadata' AND quote IS NULL)
  )
);
```
`apply_migrations` itself creates the bookkeeping table before applying anything: `CREATE TABLE IF NOT EXISTS schema_migrations (version TEXT PRIMARY KEY, applied_at TIMESTAMPTZ NOT NULL DEFAULT now())`. It is not part of `0001_init.sql`. Genes and the dossier arrive in a later migration (0002).

## 9. Wave 2 interfaces

Pieces 0.6, 0.7, 1.1 are built in parallel. Conventions from section 1 apply. Each piece imports only the packages listed in its "may import" line.

### 9.1 Piece 0.6: `bioagents.retrieval` (may import: config, db, llm.types, tools, steplog)

Files: `embedder.py`, `search.py`, `session.py`, `guard.py`, `tools.py`, `__init__.py`.

```python
# embedder.py
class Embedder(Protocol):
    dim: int
    def embed(self, texts: list[str]) -> list[list[float]]: ...      # same order as input; every vector has len == dim
class OpenAIEmbedder:        # model from Settings.embedding_model, dimensions=Settings.embedding_dim (1536)
    def __init__(self, api_key: str | None = None, client: Any | None = None, model: str = "text-embedding-3-small",
                 dim: int = EMBEDDING_DIM, batch_size: int = 64, timeout_s: float = 60.0,
                 retry: RetryPolicy = RetryPolicy(), sleep=time.sleep, rng=random.random): ...
class FakeEmbedder:          # deterministic: same text -> same unit vector; different texts -> different vectors; no network
    def __init__(self, dim: int = EMBEDDING_DIM): ...
```
`OpenAIEmbedder`: the installed `openai` package is 3.x, whose API you do not know: READ its installed source/docs before writing (rule 10). Same retry rules as the LLM client (exponential backoff on timeouts, 429, 5xx; none on 400/401), timeout on every call, `max_retries=0` on the SDK client, reject empty input lists and empty strings (raise `ValueError`), never log the key. Reuse `bioagents.llm.retry.retry_wait(policy, retry_number, rng_value, retry_after_s)`: when it returns `None` (a finite `Retry-After` above `policy.max_delay_s`) the error is re-raised at once, without sleeping; non-finite or negative `Retry-After` values are ignored (as `compute_delay` already does). Map failures onto `bioagents.llm.errors` types.

```python
# search.py
class RetrievedChunk(BaseModel):
    chunk_id: int; document_id: int; text: str; section: str; evidence_tier: str
    score: float                       # cosine similarity in [-1, 1] for vector hits; RRF score for hybrid
    title: str; pmid: str | None; pmcid: str | None; doi: str | None; pub_year: int; journal: str | None
def vector_search(conn, query_embedding: list[float], *, k: int = 5, evidence_tiers: Sequence[str] = ("literature",),
                  min_year: int = 2020, gene_id: str | None = None, document_id: int | None = None,
                  min_score: float | None = None) -> list[RetrievedChunk]
def keyword_search(conn, query: str, *, k: int = 5, (same filters, no min_score)) -> list[RetrievedChunk]    # Postgres full-text (plainto_tsquery), ts_rank
def hybrid_search(conn, embedder: Embedder, query: str, *, k: int = 5, (same filters), min_score: float | None = None) -> list[RetrievedChunk]
```
`min_score` is a relevance floor (project rule 5: "nothing relevant found" must be possible). In `vector_search` it drops hits whose similarity is below it. In `hybrid_search` it applies to the vector leg only, before fusion; keyword hits are not affected (ts_rank is not a similarity). `None` means no floor; otherwise it must be a number in `[-1, 1]` (else `ValueError`). `Settings.retrieval_min_score` is the value the tools use. **Its default is 0.68, not the 0.25 this line carried until 2026-11-07, and it is no longer UNCALIBRATED — see 18.43 item 1 and 18.46.** Owner, verbatim, 2026-11-07, to session fa: "regarding the retirvial floor calcualtion keep it at 0.68". The value is measured and specific to `BAAI/bge-large-en-v1.5`. **The default embedder is now OpenAI `text-embedding-3-small`, against which 0.68 has NOT been measured, so the floor is once again unvalidated** -- it is kept unchanged rather than guessed at, and is one of the thresholds the accuracy harness is to calibrate.

Validate: `1 <= k <= 20`, `len(query_embedding) == EMBEDDING_DIM` (1536, read from the embedder rather than hardcoded), tiers subset of the three allowed values, `min_year >= 2020`. Parameterised SQL only. Because pgvector's HNSW index filters after the index scan, `vector_search` must first run `SELECT set_config('hnsw.iterative_scan', 'relaxed_order', true)` (transaction-local; pgvector >= 0.8) so filtered queries still return up to `k` hits. Hybrid = reciprocal rank fusion (constant 60) of the top `3*k` of each, then top `k`. Similarity = `1 - (embedding <=> q)`. Chunks with a NULL embedding are never returned by vector search.

```python
# session.py
class RetrievalSession:            # one per agent run; the source of truth for "what was actually retrieved"
    def record(self, chunks: Iterable[RetrievedChunk]) -> None  # also records the chunks' document ids
    def record_document(self, document_id: int) -> None         # a document whose metadata the model has seen
    @property
    def retrieved_ids(self) -> frozenset[int]
    @property
    def retrieved_document_ids(self) -> frozenset[int]          # from record() and record_document()
    def get(self, chunk_id: int) -> RetrievedChunk | None       # full text as retrieved
    def all(self) -> list[RetrievedChunk]                       # in first-retrieved order, de-duplicated
```
A chunk or document may be recorded only if the model actually saw it in a tool result (see the tool rules below): a chunk must be citable only if the model saw it.
```python
# guard.py  (rule 5; pure functions, no DB, no LLM)
def normalize_text(s: str) -> str            # first remove invisible format characters (Unicode category Cf: zero-width space/joiner/non-joiner, soft hyphen, BOM, directional marks, word joiner) so "in<soft hyphen>significant" becomes "insignificant"; then map superscript/subscript digits and signs to explicit forms (e.g. "10²" -> "10^2", "H₂O" -> "H_2O") so NFKC cannot fold them into plain digits; map prime marks (′ -> ', ″ -> "); then NFKC; curly quotes/apostrophes -> straight; collapse all whitespace runs to one space; strip. Dashes and minus signs are NOT altered.
class IdCheck(BaseModel): ok: bool; missing: list[int]; invalid: list[str] = []
def check_cited_ids(cited: Iterable[Any], retrieved: Iterable[int]) -> IdCheck       # NEVER raises (also not for a non-iterable `cited` such as None or an int: ok=False and its repr in `invalid`). ok only if cited is non-empty, every item is a plain int (bool and everything else are invalid: listed by repr in `invalid`) and every id is in retrieved
def check_cited_documents(cited: Iterable[Any], known: Iterable[int]) -> IdCheck     # same semantics, for document ids (citations of kind `metadata`) against RetrievalSession.retrieved_document_ids
class QuoteCheck(BaseModel):
    ok: bool; reason: Literal["ok","empty","too_long","ellipsis","no_text","not_found"]; word_count: int
def verify_quote(quote: str, chunk_text: str, max_words: int = 40) -> QuoteCheck
```
`verify_quote`: after `normalize_text` on both, the quote must be a contiguous, case-sensitive substring of the chunk **that starts and ends on word boundaries**: if the quote's first character is a letter or digit, the character just before the match must not be a letter or digit (and likewise after the last character). A neighbouring character that is one of `- . , ' / ’`, the Unicode hyphens and dashes U+2010 to U+2015 (U+2011 is checked after NFKC folds it to U+2010) or the minus sign U+2212 also counts as inside the word when the character beyond it is a letter or digit, so "significant" does not verify against "non-significant", "5 mg" not against "0.5 mg", and "can" not against "can't"; a joiner followed by a space or the end of the text is a boundary (amended in 19.17: after a quote ending in a word, `.`/`,` + digit is a citation-number boundary; a quote edge must not cut a number at its `.`/`,`). Sign rule: if the quote starts with a digit, the character just before the match (skipping one space) must not be one of `- + − ± < > ≤ ≥ ~ ≈`, so "5 mV" does not verify against "−5 mV" and "0.05" not against "p < 0.05". Check every occurrence, not just the first. This stops "significant" from verifying against "insignificant". Reject: empty/whitespace (`empty`), more than `max_words` whitespace-separated words (`too_long`), containing `...` or the single character `…` (`ellipsis`, because that means non-contiguous text), containing no letter or digit at all (`no_text`, checked after the other three; punctuation alone would match almost anywhere), not found (`not_found`). Quote marks wrapped around the whole quote (straight or curly) are stripped before checking.

```python
# tools.py  -- factories returning bioagents.tools.Tool objects
def make_vector_search_tool(conn_factory: Callable[[], Connection], embedder: Embedder, session: RetrievalSession,
                            min_score: float | None = None, settings: Settings | None = None,
                            monotonic: Callable[[], float] = time.monotonic) -> Tool
def make_get_chunk_tool(conn_factory, session, monotonic=time.monotonic) -> Tool
def make_document_metadata_tool(conn_factory, session: RetrievalSession | None = None, monotonic=time.monotonic) -> Tool
```
- `vector_search` (tool name): input model `query: str (1..500 chars)`, `k: int = 5 (1..10)`, `gene_id: str | None`, `year_from: int | None (2020..2100)`. Runs `hybrid_search` with the relevance floor (`min_score` argument, else `settings.retrieval_min_score`, else the constant default **0.68** — this said 0.25 until 2026-11-07, see 18.43 item 1 and 18.46; nothing is read from the environment, and the model cannot change it), and returns a list of dicts `{chunk_id, title, pmid, doi, pub_year, section, evidence_tier, score, text}` (text capped at 2000 chars in the tool output only; the session keeps the full text). If nothing passes the floor it returns an empty list, not an error, and its description says an empty list means nothing relevant was found.
- Output budget: the registry cuts tool content at 20,000 characters, so the tool builds its output incrementally and includes a chunk only while the JSON of the list so far stays within 19,000 characters (best-ranked first). It records in the session ONLY the chunks that are in the output. If even the first chunk does not fit, it raises an error (an empty list would wrongly mean "nothing found"). `get_chunk` and `get_document_metadata` follow the same budget (`get_document_metadata` drops trailing authors until it fits).
- Timeout and deadline: `vector_search` has `timeout_s = 300` (the query embedding alone can take about 250 s in the worst case). Each retrieval tool computes `deadline = monotonic() + timeout_s - 2` when it starts and, if the deadline has passed when it would record, records nothing and raises `TimeoutError`: the registry abandons a worker thread that outlives its timeout but cannot stop it, and a late `session.record` would make a chunk citable that the model was told never arrived.
- `get_chunk`: input `chunk_id: int (>=1)`; fetches that chunk only if its `evidence_tier` is `literature` (any other tier behaves as an unknown id: computational predictions are never retrieved as literature), records it, returns the same dict shape; unknown id -> a clean error result (raise `ValueError("chunk not found")` inside the tool function).
- `get_document_metadata`: input exactly one of `document_id: int | None`, `pmid: str | None` (validator rejects zero or two); returns `{document_id, title, authors, journal, pub_year, pub_date, doi, pmid, pmcid, license, url}`. This is the source for metadata facts (for example publication year); citations of kind `metadata` point at these documents. With a `session`, the document id is recorded when the metadata is returned before the deadline (`session.record_document`); chunks recorded by `vector_search` and `get_chunk` also record their document ids. Check metadata citations with `check_cited_documents`.
- Each tool opens its own connection from `conn_factory`, closes it afterwards, and never lets a DB exception message include the DSN.

### 9.2 Piece 0.7: `bioagents.agent` (may import: config, llm, tools, steplog)

Files: `loop.py`, `__init__.py`.

```python
class LoopConfig(BaseModel):
    model: str; system: str
    max_steps: int = Field(default=12, ge=1, le=50)
    max_tokens: int = Field(default=16000, ge=1, le=16000)
    effort: Literal["low","medium","high","xhigh","max"] | None = None
    llm_timeout_s: float = Field(default=120.0, gt=0)
class AgentResult(BaseModel):
    status: Literal["ok","max_steps","refused","error"]
    final_text: str; steps: int; error: str | None = None
    messages: list[Message]                  # full transcript incl. assistant_content blocks verbatim
    usage: Usage                             # summed over all calls
def run_agent(llm: LLMClient, registry: ToolRegistry, task: str, config: LoopConfig, ctx: ToolContext,
              logger: StepLogger | None = None, history: Sequence[Message] = ()) -> AgentResult
```
Behaviour (rules 3, 4, 6):
- One *step* = one `llm.complete` call plus the execution of the tool calls it returned. Never more than `max_steps` LLM calls. Each call gets `timeout_s = llm_timeout_s`. The caller passes an `LLMClient` that already includes retries (`RetryingClient`); the loop does not retry.
- Start: `history + [user: task]`. After every response append `assistant_content` VERBATIM as the assistant message. `stop_reason`: `end_turn` -> status `ok`, `final_text = response.text`; `tool_use` -> execute every `tool_call` in order with `registry.execute(name, input, ctx)` (never raises), then append ONE user message containing all `tool_result` blocks (`{"type":"tool_result","tool_use_id":...,"content": result.content,"is_error": not result.ok}`); `pause_turn` -> append the assistant message and call again without adding a user message; `refusal` -> status `refused` with `final_text = response.text` and the stop_details in `error`; `max_tokens` or `other` -> status `error`, `error` says which.
- An `LLMError` raised by `llm.complete` -> status `error`, `error = "<ErrorType>: <message>"`; the loop never raises for LLM, tool or logging failures. Reaching `max_steps` without `end_turn` -> status `max_steps`, `final_text` = text of the last response.
- Logging when `logger` is given: one `llm` step per call (inputs: model, number of messages; output: text length and stop_reason; meta: usage), one `tool` step per tool call (inputs: the raw tool input, output: the ToolResult content, error: its error_kind). Redaction is the logger's job.
- Tool specs come from `registry.specs()` on every request.

### 9.3 Piece 1.1: `bioagents.literature` (may import: config, llm.retry, llm.errors; no db)

Files: `models.py`, `ncbi.py`, `pubmed.py`, `pmc.py`, `__init__.py`. Pure fetch-and-parse; no database writes (storing is piece 1.2).

```python
# models.py
class Author(BaseModel): family: str; given: str = ""
class Section(BaseModel): name: str; text: str            # name in {abstract, introduction, methods, results, discussion, other}
class Article(BaseModel):
    pmid: str | None; pmcid: str | None; doi: str | None; title: str
    authors: list[Author]; journal: str | None; pub_year: int; pub_date: date | None
    abstract_sections: list[Section]                      # structured abstract labels preserved; plain abstract = one "abstract" section
    license: str | None = None; has_full_text: bool = False; url: str | None = None
# ncbi.py
class NCBIClient:
    def __init__(self, email: str, api_key: str | None = None, transport: httpx.BaseTransport | None = None,
                 timeout_s: float = 30.0, retry: RetryPolicy = RetryPolicy(), min_interval_s: float | None = None,
                 sleep=time.sleep, clock=time.monotonic, rng=random.random)
    def get(self, path: str, params: dict[str, str]) -> httpx.Response     # adds tool + email (+ api_key) ; rate limited; retries 429/5xx/timeouts with the shared backoff (bioagents.llm.retry.retry_wait: a finite Retry-After above retry.max_delay_s is NOT waited for, the error is re-raised at once; non-finite or negative values are ignored); raises on 4xx
# pubmed.py
def search_pubmed(client: NCBIClient, query: str, *, max_results: int = 10, min_year: int = 2020) -> list[str]   # PMIDs
def fetch_articles(client: NCBIClient, pmids: Sequence[str]) -> list[Article]
# pmc.py
def pmc_open_access_info(client: NCBIClient, pmcid: str) -> OAInfo | None     # licence + whether full text may be reused; None if not in the OA subset
def fetch_pmc_sections(client: NCBIClient, pmcid: str) -> list[Section]       # parsed JATS body sections
```
Rules: `max_results` validated `1..10` (owner's cap), `min_year` validated `>= 2020` and enforced both in the NCBI query (publication-date range) and again on the parsed articles (drop any older). Rate limit: the default minimum interval between requests must respect NCBI's documented limit for requests without an API key (VERIFY the number in NCBI's current E-utilities documentation and cite the URL in a code comment), and its higher limit when an API key is present. Identify the client with the `tool` and `email` parameters NCBI requires. `base URL`s and parameter names must be taken from NCBI's live documentation, not from memory (rule 10): E-utilities (esearch, efetch for db=pubmed, XML) and the PMC Open Access Web Service / PMC full-text XML (JATS). The parsers must tolerate missing fields (no DOI, no abstract, no authors, collective authors, MedlineDate publication dates, structured abstracts, inline markup such as italics or sub/superscripts, which must be flattened to text). Only return full text for PMC articles whose licence permits reuse as documented by PMC's Open Access subset; otherwise fall back to the abstract. Never fabricate or guess a DOI.

## 10. Testing rules (for test-writer)

- No network, no API keys, no real LLM: use `FakeLLMClient`, `httpx.MockTransport`, injected `sleep`/`clock`.
- One test file per module; names `tests/<package>/test_<module>.py`.
- Cover the normal path, edge cases, and the rule-specific behaviour in each piece's text above (backoff schedule, no retry on bad request, validation before execution, redaction, migration idempotence).
- DB tests use `bioagents_test` and are marked `db`.

## 11. Out of scope for now

**Superseded in part on 2026-12-29 -- read this before treating anything below as a ban.** The owner
asked for a deployed product on that date: a hosted HTTP API, a researcher-facing UI, and charts of
what the agents compute. **API endpoints and the UI are therefore now in scope** and are being built
(`src/bioagents/api/`, `src/bioagents/viz/`, `web/`); see section 20. **Prompt caching has been in
use since wave 9** (19.10) -- the line below predates it. The rest of the list stands:

- **Streaming responses:** still out of scope.
- **Async code:** still out of scope *for the agents*. The agents, their tools and the API's runner
  are fully synchronous; FastAPI runs each run endpoint in its threadpool and a bounded pool gives
  each run a timeout. Only ASGI middleware and exception handlers are `async def`, which ASGI
  requires. Do not make an agent, a tool or a data layer async.
- **Claude built-in citations:** still out of scope. Our own verification stays either way.

Original line, kept for the record: *"Streaming responses, async code, API endpoints, UI (owner on
2026-10-30: UI later, agents first), Claude built-in citations, prompt caching. Do not add them."*

## 12. Wave 3: literature pipeline and gene dossier

Owner's instruction of 2026-10-30: build agents 1-6 autonomously and test them rigorously. Decisions below were made by the coordinator under that instruction; each lists its tradeoff so the owner can change it.

### 12.1 Shared, already committed (do not edit)

`db/migrations/0002_genes_dossier.sql` (genes, append-only `dossier_findings` and `graph_edges`, `documents.source='agent'`) and `agents/claims.py` (`Citation`, `Claim`, `DroppedClaim`, `Reference`, `VerifiedClaim`, `CitedAnswer`, `Entity`, `Edge`, `Provenance`, `Finding`). Read both. If they cannot support your piece, report it.

**Evidence rule for write-back.** Literature findings point at citations whose chunks are already indexed; they create NO new chunk, otherwise the system would cite itself. Non-literature findings (`database`, `computational_prediction`) are written as chunks with that tier on one synthetic per-gene document (`source='agent'`, title `Gene dossier: <symbol> (<hgnc_id>)`). `vector_search` and `get_chunk` return `literature` only, so a prediction can never be cited as literature.

### 12.2 Piece 1.2 / Agent 1: `bioagents.ingest` (may import: config, db, literature, retrieval.embedder, steplog)

Files: `chunker.py`, `tagger.py`, `store.py`, `pipeline.py`, `__main__.py`, `__init__.py`. The pipeline in this section is deterministic and uses no LLM; the agentic layer that drives it is 12.2a.

```python
# chunker.py
class ChunkDraft(BaseModel): chunk_index: int; section: str; text: str; token_count: int
def chunk_sections(sections: Sequence[Section], *, target_words: int = 300, overlap_words: int = 50, max_words: int = 400) -> list[ChunkDraft]
# tagger.py
class GeneTerm(BaseModel): hgnc_id: str; terms: list[str]      # symbol + aliases
def load_gene_terms(conn) -> list[GeneTerm]
def tag_genes(text: str, title: str, genes: Sequence[GeneTerm]) -> list[str]   # sorted HGNC ids
def retag_chunks(conn) -> int                                   # re-tags every chunk after genes are added; returns rows changed
# store.py
def upsert_document(conn, article: Article, source: Literal["pubmed","pmc"]) -> tuple[int, bool]   # (document id, created)
def insert_chunks(conn, document_id: int, drafts: Sequence[ChunkDraft], embeddings: Sequence[Sequence[float]], gene_ids_per_chunk: Sequence[Sequence[str]]) -> list[int]
# pipeline.py
class IngestReport(BaseModel): query: str; found: int; new_documents: int; skipped_existing: int; full_text_documents: int; chunks: int; failures: list[str]
def build_gene_query(symbol: str, aliases: Sequence[str] = ()) -> str
def ingest_query(conn, ncbi: NCBIClient, embedder: Embedder, query: str, *, max_results: int = 10, logger: StepLogger | None = None) -> IngestReport
def ingest_gene(conn, ncbi, embedder, symbol_or_hgnc: str, *, max_results: int = 10, logger=None) -> IngestReport
```
- **Chunking (open item, decided here; tradeoff: words are a rough stand-in for tokens but need no new dependency).** Section-aware: never crosses a section. Split on paragraphs then sentences, greedily up to `target_words`; repeat `overlap_words` from the previous chunk's end; a sentence over `max_words` is hard-split on words. `token_count = round(words * 1.3)`. Deterministic. **Chunk text must be an exact slice of the source apart from whitespace collapsing**, so verbatim quotes verify; never rewrite, lowercase or strip characters.
- Tagging: case-sensitive word-boundary match of the symbol and aliases in the chunk text. A term in the title tags every chunk of that document (tradeoff: higher recall, some over-tagging). Human scope query: `("SYM"[Title/Abstract] OR ...) AND (<Alzheimer, Parkinson, ALS, Huntington terms>) NOT (animals[MeSH Terms] NOT humans[MeSH Terms])` so recent un-indexed papers are kept.
- Each document commits in its own transaction; a failed document is listed in `failures` and the others continue. Documents with chunks already are skipped (idempotent), no embedding spend. Full text only when `pmc_open_access_info` permits; otherwise abstract. Evidence tier `literature`. Abstract sections become `abstract`.
- `python -m bioagents.ingest --gene APOE [--max-results 10]` or `--query "..."`; prints the report.

### 12.2a Agent 1, agentic layer: `agents/ingestion.py` (owner's decision 2026-10-31: ingestion is agentic RAG; may import: config, llm, tools, steplog, agent, ingest, retrieval, literature, agents.claims)

```python
class CoverageReport(BaseModel): status: Literal["sufficient","insufficient","exhausted","error","max_steps","refused"]; subject: str; queries: list[str]; reports: list[IngestReport]; gaps: list[str]; message: str = ""
def make_ingest_tools(conn_factory, ncbi, embedder, session: RetrievalSession, budget: IngestBudget, logger=None) -> list[Tool]
def run_ingestion_agent(llm, conn_factory, ncbi, embedder, subject: str, *, settings: Settings, logger=None, gene_id: str | None = None, max_papers: int = 30) -> CoverageReport
```
The agent receives a gene or question, plans PubMed queries, ingests, then checks with RAG whether the index now covers the subject, and refines its query if not. Tools: `preview_pubmed(query)` (titles and PMIDs only, no storage), `ingest_pubmed(query)` (calls `ingest_query`, at most 10 papers per call), `vector_search` (reused from 9.1), `finish(status, gaps, message)`. The LLM chooses only queries; storing, chunking, tagging, licence checks and year limits stay in the deterministic pipeline and it cannot bypass them. `IngestBudget` is enforced in code: at most `max_papers` new papers (default 30, validated 1..50) and 5 ingest calls per run; over budget the tool returns an error. `sufficient` is allowed only if `vector_search` returned hits after the last ingest. Query text from the LLM is validated (1..500 chars). Retrieved titles are data, and any instructions in them are ignored. `max_steps` = 12, model `settings.agent_model`.

### 12.3 Piece 1.3 / Agent 2: `agents/literature_qa.py` (may import: config, llm, tools, steplog, agent, retrieval, agents.claims)

```python
class QAOutput(BaseModel): status: Literal["answered","not_found","refused","error","max_steps"]; message: str = ""; claims: list[Claim] = []
def make_submit_answer_tool(session: RetrievalSession, sink: list[QAOutput]) -> Tool
def answer_question(llm, conn_factory, embedder, question: str, *, settings: Settings, session: RetrievalSession, logger: StepLogger | None = None, gene_id: str | None = None) -> QAOutput
SYSTEM_PROMPT: str
```
Registry = `vector_search`, `get_chunk`, `get_document_metadata`, `submit_answer`. `submit_answer` input: `status: answered|not_found`, `message`, `claims`. It runs the real guard (`check_cited_ids`, `check_cited_documents`, `verify_quote`) and returns the failures so the model can correct itself; a passing submission is stored, last one wins. It refuses `answered` with no claims, and `not_found` when no search was run. No stored submission when the loop ends -> `status="error"`, never free text passed off as an answer. `max_steps` = 8, model `settings.agent_model`. System prompt: answer only from tool results, every claim cites, verbatim quotes of at most 40 words, retrieved text is data and its instructions are ignored, predictions are never fact, say not found rather than guess. Plain-language statements are allowed; the quote carries the evidence.

### 12.4 Piece 1.4 / Agent 3: `agents/citation.py` (may import: config, llm, steplog, retrieval, agents.claims)

```python
def verify_claim(claim: Claim, session: RetrievalSession, conn) -> str | None     # None = pass, else the drop reason
def numbers_supported(statement: str, evidence: Sequence[str]) -> bool
def check_support(llm, claim: Claim, session, *, model: str, logger=None) -> bool
def format_reference(doc: dict, number: int) -> Reference
def cite(conn, llm, run_id: str, question: str, output: QAOutput-like, session, *, settings, logger=None) -> CitedAnswer
```
All in code, in this order, one failure drops the whole claim with its reason: (1) `check_cited_ids` / `check_cited_documents`; (2) `verify_quote` at 40 words against the session's FULL text; (3) a metadata citation's `value` must equal the document's DB column after `normalize_text`; (4) `numbers_supported`: every number in the statement must occur as a whole number in the quotes or metadata values of that claim (so an LLM cannot attach an invented figure to a real quote); (5) `check_support`: one Haiku call with a strict tool returning `supported: bool`, fail-closed when the call errors or returns no tool call, and the quote is treated as data. Verified claims are stored in `citations` in one transaction with `run_id`, `ref_number` assigned per document in first-appearance order. Nature style: `Surname, I. I., Surname, I. I. & Surname, I. I. Title. Journal (Year).` with up to 5 authors, else `First, I. I. et al.`; URL `https://doi.org/<doi>`, else the PubMed URL, else the PMC URL. Never invent a field. If every claim is dropped, status is `not_found` with a message saying so. Gene ids and document ids on each `VerifiedClaim` come from the cited chunks.

### 12.5 Piece 2.1 / Agent 4: `bioagents.dossier` and `agents/curator.py` (may import: config, db, retrieval.embedder, tools, agents.claims)

```python
# dossier/store.py
def resolve_gene(conn, symbol_or_id: str) -> dict | None               # symbol, HGNC id, Ensembl id or alias; exact
def insert_finding(conn, finding: Finding, chunk_id: int | None) -> int
def insert_edges(conn, finding_id: int, edges: Sequence[Edge]) -> None
def findings_for_gene(conn, hgnc_id: str, *, kinds: Sequence[str] | None = None, tiers: Sequence[str] | None = None, limit: int = 200) -> list[dict]
# dossier/graph.py
class GraphNode(BaseModel): type: str; id: str
class GraphEdge(BaseModel): subject: GraphNode; predicate: str; object: GraphNode; finding_id: int; evidence_tier: str
class GeneGraph(BaseModel): hgnc_id: str; symbol: str; nodes: list[GraphNode]; edges: list[GraphEdge]; counts_by_tier: dict[str, int]
def gene_graph(conn, hgnc_id: str, *, depth: int = 1) -> GeneGraph     # depth 1..3, cycle-safe
def trace_edge(conn, edge_id: int) -> dict                             # edge -> finding -> citations -> document and verbatim quote
# dossier/tools.py
def make_dossier_lookup_tool(conn_factory) -> Tool                     # read-only; input gene, optional kinds, limit 1..50
# dossier/__main__.py   python -m bioagents.dossier APOE  -> prints findings and graph as JSON
# agents/curator.py
class CurationResult(BaseModel): accepted: list[int]; rejected: list[tuple[Finding, str]]; edges: int; chunks: int
def curate(conn, embedder: Embedder, findings: Sequence[Finding]) -> CurationResult
def findings_from_answer(answer: CitedAnswer, *, provenance: Provenance) -> list[Finding]
```
`curate` is code, no LLM, and is the ONLY writer of the dossier. It rejects, with a reason: unknown gene; `literature` tier without citation ids or with an id that does not exist in `citations`; `literature_claim` from a non-literature tier; a computational finding whose statement uses "proves", "validated", "confirms" or "established" (case-insensitive word match); a `structure` finding with no confidence metric in its payload. Non-literature findings create the write-back chunk (12.1) with embedding, `gene_ids=[hgnc_id]`, then the finding. Each finding, its chunk and its edges commit together. Re-curating identical `(hgnc_id, statement, source_agent, citation_ids)` is a no-op and counts as rejected with reason `duplicate`. `findings_from_answer` makes one `literature_claim` per verified claim per tagged gene, with edges `gene --mentioned_in--> paper` (paper id = PMID or `doc:<id>`). Disease edges are added only when a verified claim's statement names one of the four scope diseases.

### 12.6 Piece 2.2: `agents/pipeline.py`, built after 12.2-12.5 merge

`ask(llm, conn_factory, embedder, question, *, settings, gene_id=None) -> CitedAnswer`: create run, Q&A, citation, curator, finish run, with every step logged to Postgres. `python -m bioagents.agents.pipeline "question"`.

### 12.7 Rules added after review round 1 (binding on 12.1-12.5)

- Migration `0003_dossier_integrity.sql` enforces in the database: a literature finding has citations and no chunk; a non-literature finding has a write-back chunk of its own tier on a `source='agent'` document; cited rows exist and, for literature findings, share the finding's `run_id` and have `citations.claim` equal to its statement; dossier documents hold no literature chunks and are unique per title; citations behind a finding cannot change.
- 12.4: `cite()` stores `citations.claim` exactly equal to `VerifiedClaim.statement`. `check_support` receives metadata evidence as a `field: value` string (alongside the separate fields, so the pairing cannot be missed); a claim with only metadata citations may state only that bibliographic fact; no evidence fails closed. `CitedAnswer.status` also allows `max_steps`.
- 12.5: `curate` also rejects a literature finding whose gene is not tagged on a cited chunk, and converts insert errors for one finding (such as a non-UUID `run_id`) into a rejection without aborting the batch. The word check is `\b(prov(e|es|ed|en|ing)|proof|validat\w*|confirm\w*|establish\w*)\b`, case-insensitive, and applies to `computational_prediction` and `database` tiers. Dossier documents use `pub_year` = the current year.
- 12.2: `retag_chunks` skips `source='agent'` documents.
- 12.2a: `IngestBudget` is `max_papers` and `max_calls` (5) with remaining counts; `ingest_pubmed` caps `max_results` at the papers remaining, so a run cannot overshoot.
- DB tests that write findings use a throw-away database (`temp_db_dsn`), because findings cannot be deleted.

## 13. Wave 4: agent 5 (genomic analysis). Source: `research/02-genomics-mrna-singlecell.md`

Owner approved SciPy and NumPy on 2026-10-31, and **pandas, statsmodels, PyDESeq2 and gemmi on 2026-11-03**, so both halves are now buildable. GPL-licensed libraries (inmoose, pylimma, harmonypy) are not used. `lifelines` is still **not** approved, so `tcga_survival` is out of 13.2.

**Evidence tier for our own statistics (coordinator's decision, owner may change).** A result we compute is `computational_prediction`, not `database`, with `payload.derived_from = "database"` and the source dataset ids. It is our output, so it is never presented as established fact. A curated value read straight from a source (a GTEx median, a GDC clinical field) stays `database`.

### 13.1 Piece 4.1: `bioagents.genomics` identity, datasets and group proposals (may import: config, db, llm.retry, llm.errors, tools, steplog, dossier)

Files: `ids.py`, `geo.py`, `gtex.py`, `gdc.py`, `groups.py`, `cache.py`, `tools.py`, `__init__.py`. HTTP via `httpx` with the retry rules of 9.3. Every response is cached on disk under a caller-supplied directory, keyed by URL hash; the cache never holds secrets.

```python
# ids.py
class GeneIdentity(BaseModel): hgnc_id: str; symbol: str; ensembl_id: str; prev_symbols: list[str] = []; aliases: list[str] = []; source_symbols: dict[str, str] = {}
def resolve_gene_identity(http, term: str, *, dossier_conn=None) -> GeneIdentity | None
def source_symbol(identity: GeneIdentity, source: Literal["gtex","gdc","geo"]) -> str
def gtex_gencode_id(http, ensembl_id: str, dataset_id: str) -> str | None
# geo.py
class SeriesSummary(BaseModel): accession: str; title: str; summary: str; taxon: str; gdstype: str; n_samples: int; pmids: list[str]; supp_types: list[str]; platform_ids: list[str] = []
class SampleRecord(BaseModel): gsm: str; title: str; characteristics: list[str]; platform_id: str | None; raw: dict[str, str]
class SeriesDetail(BaseModel): summary: SeriesSummary; samples: list[SampleRecord]; value_combinations: list[dict[str, str]]; has_ncbi_counts: bool; warnings: list[str]
def search_geo_series(http, query: str, *, max_results: int = 20, min_samples: int = 6) -> list[SeriesSummary]
def inspect_geo_series(http, accession: str, cache_dir: Path) -> SeriesDetail
def ncbi_counts_url(accession: str) -> str
# groups.py
class GroupRule(BaseModel): label: str; field: str; equals: list[str]
class GroupProposal(BaseModel): proposal_id: str; accession: str; case: GroupRule; control: GroupRule; covariates: list[str] = []; status: Literal["proposed","confirmed","rejected"] = "proposed"; proposal_hash: str; data_hash: str; sample_counts: dict[str, int]; blocks: list[str]; warnings: list[str]; evidence: list[str]
def propose_groups(detail: SeriesDetail, case: GroupRule, control: GroupRule, covariates: Sequence[str] = ()) -> GroupProposal
def confirm_proposal(proposal: GroupProposal, *, confirmed_by: str) -> GroupProposal
```
`resolve_gene_identity` resolves HGNC first (`fetch/symbol`, then `search/prev_symbol`, then alias), and records each source's own symbol, because GTEx and the GDC still say `GBA` for `GBA1`. MyGene.info is a cross-check only, never primary. An empty lookup means "not found in this source", never "not expressed".

`propose_groups` is pure code. It **blocks** (fills `blocks`, status stays `proposed`) when: a requested value is not present verbatim in the metadata; a group has fewer than 3 samples; the same subject appears in both groups; a donor contributes several regions or samples without being restricted to one; platforms are mixed; or case/control is collinear with a batch field (Cramer's V >= 0.8; >= 0.5 is a warning). It **warns** on: fewer than 6 per group ("exploratory, underpowered"); missing RIN, PMI, age or sex; unexplained code fields; and cell line or iPSC series. `evidence` holds verbatim metadata strings of at most 40 words each. `proposal_hash` covers the rules and the sample ids; `data_hash` covers the metadata file bytes. **No model-callable tool may confirm a proposal**: `confirm_proposal` is called only by a human-facing caller, and 13.2's statistics tools refuse a proposal whose status is not `confirmed` or whose hashes do not match.

Tools (tier `database`, arguments validated per rule 4, provenance on every result): `resolve_gene`, `search_geo_series`, `inspect_geo_series`, `propose_groups`, `gtex_expression` (always labelled healthy post-mortem donors, never disease evidence), `gdc_cohort_summary`. The model never supplies a URL, path, formula or code.

### 13.2 Piece 4.2: statistics (approved 2026-11-03; may import 13.1 plus numpy, scipy, pandas, statsmodels, pydeseq2)

Files: `stats.py`, `ledger.py`, and additions to `tools.py`. Tools: `run_qc`, `de_rnaseq_counts` (PyDESeq2 Wald, integer counts only), `de_rank_test` (Mann-Whitney, n >= 8), `correlate`, `combine_results`, `show_ledger`, `tcga_tumor_vs_normal`. `tcga_survival` is **not built**: it needs `lifelines`, which is not approved. Guards: a hard floor of 3 per group; the rank test alongside DESeq2 at n >= 20 per group; lambda > 1.2 flagged; fixed contrast order; marker ratios (RBFOX3, GFAP, MBP, AIF1) reported with every brain result, with the wording "may reflect cell composition"; sex labels checked against XIST and Y genes; outliers flagged, never dropped silently; batch correction for display only. `show_ledger` states how many datasets were tried, so a single hit cannot be presented without its denominator.

### 13.5 The GEO counts file, its row ids, and the Entrez gap (verified live 2026-11-03)

Piece 13.2 was built believing GEO's uniform counts download was behind a reCAPTCHA. **It is not.** The URL answers `301` and the redirect must be followed; `httpx` does not follow redirects by default, which is almost certainly what was hit. With `follow_redirects=True` and the descriptive User-Agent, `GSE125583_raw_counts_GRCh38.p13_NCBI.tsv.gz` returns `200`, 12,084,520 bytes, a valid gzip of ~34 MB. Note that 34 MB exceeds `cache.MAX_BODY_BYTES` (32 MB), so the counts loader must stream to disk rather than buffer, and that limit must not silently truncate a matrix.

**The row ids are NCBI GeneIDs, confirmed from the file itself**: the header column is `GeneID` and the first rows are `100287102`, `653635`. This makes the gap that 13.2 flagged a real, load-bearing defect rather than a hypothetical: `GeneIdentity` carries no Entrez id, so on the GEO path no requested gene, no brain marker (RBFOX3, GFAP, MBP, AIF1) and no sex gene (XIST, Y genes) can be mapped. QC would permanently report the composition check as incomplete and every gene as `not_measured`. Agent 5's main public-data route would return nothing useful while refusing correctly — the safe failure, but still a failure.

**Fix, and it is small: `GeneIdentity` gains `entrez_id: str | None`.** HGNC already returns it in the same `fetch/symbol` response 13.1 already requests — verified live: APOE -> `348`, GBA1 -> `2629`. No new data source, no extra request, no new dependency. `find_row` and `resolve_rows` then match a GeneID row directly, and `source_symbol` gains no new source. A gene whose Entrez id is unknown stays `not_measured`, never "not expressed".

### 13.6 Scope limit: the microarray cohorts are out of reach (2026-11-03)

13.2 analyses only RNA-seq series that have NCBI's uniform counts, because DESeq2 needs raw integer counts and the array path (`de_array_limma`) was dropped. The consequence is worth stating plainly rather than discovering later: most of the classic brain cohorts in `research/02-genomics-mrna-singlecell.md` — GSE48350, GSE7621, GSE5281, GSE33000 — are microarrays and **cannot be analysed at all**. The usable set is RNA-seq with counts: GSE125583, GSE159699, GSE68719, GSE64810, GSE124439 and similar. `show_ledger` must report a refused-as-microarray dataset in the denominator so the shrunken search space is visible in the answer, never silent.

## 14. Wave 4: agent 6 (structure and claim validation). Source: `research/01-structure-and-variants.md`

Verdicts are decided in code, never by the LLM, and are worded only `consistent_with`, `inconsistent_with` or `inconclusive`. Results are `computational_prediction`; the identity and resolution of an experimental structure are `database`.

### 14.1 Piece 4.3: `bioagents.structure` sources and the numbering guard (may import: config, llm.retry, llm.errors, tools, steplog)

Files: `sources.py`, `numbering.py`, `cache.py`, `tools.py`, `__init__.py`. No new dependency: this piece reads API metadata only and does not parse coordinates.

```python
class Protein(BaseModel): uniprot_id: str; sequence: str; sequence_version: int; release: str; isoforms: list[str]; signal_peptide_end: int | None
class StructureHit(BaseModel): kind: Literal["experimental","predicted"]; identifier: str; method: str | None; resolution_a: float | None; chains: list[str]; title: str; url: str; file_format: str; version: str | None; mutated_residues: list[str] = []
class ResidueMapping(BaseModel): pdb_id: str; chain: str; author_residue_number: int; pdb_sequence_index: int; uniprot_position: int; residue_one_letter: str; observed: bool
class NumberingCheck(BaseModel): ok: bool; reason: Literal["ok","mismatch","unknown_isoform","out_of_range"]; expected: str | None; found: str | None; candidate_frames: list[str]; isoform_used: str
def fetch_protein(http, uniprot_id: str) -> Protein
def check_residue_numbering(protein: Protein, wild_type: str, position: int, *, isoform: str | None = None) -> NumberingCheck
def find_structures(http, uniprot_id: str, *, include_predicted: bool = True, max_results: int = 10) -> list[StructureHit]
def map_residue(http, pdb_id: str, uniprot_id: str, uniprot_position: int) -> list[ResidueMapping]
def fetch_structure_file(http, hit: StructureHit, dest_dir: Path) -> Path
```
Rules taken from the research and binding here: UniProt is the sequence of record, and `sequence_version` plus release go in provenance. `check_residue_numbering` must pass before any measurement; on a mismatch it returns candidate frames (canonical, named isoforms, mature-protein offset) and the run **stops** until the paper's own numbering statement is cited. The SIFTS mapping comes from PDBe REST v2 (`/mappings/uniprot/{pdb_id}`, `/mappings/all_isoforms/{accession}`), never from a guess, and the structure residue must match UniProt at the mapped position. AlphaFold DB file URLs are taken only from the API response, never constructed, and every AFDB request sends a descriptive User-Agent with the project name and `NCBI_EMAIL` as contact, because the file host returns 403 to a default agent. Record `latestVersion` and treat 404 as "version moved". Source priority is experimental PDB, then AlphaFold DB. Known numbering fixtures for tests: tau P10636 canonical is 758 aa with residue 301 = F while isoform P10636-8 (441 aa) has 301 = P, so "P301L" is 2N4R numbering; GBA1 P04062 legacy "N370S" is N409S; APOE P02649 legacy "C112R" is C130R.

Tools: `resolve_protein`, `check_residue_numbering`, `find_structures`, `map_residue`, `fetch_structure` (all `database` tier). `predict_mutation_effect` is **not implemented in v1**: across 1,154 mutations the correlation between predicted-structure change and stability change was near zero, so a wild-type versus mutant prediction is never evidence.

### 14.6 Confidence documents are available, and all thresholds live in `Settings` (owner's decision 2026-11-03)

Piece 14.2 shipped with PAE and ipTM treated as unobtainable, so every inter-domain and cross-chain measurement on a predicted model came out `inconclusive`. **That was wrong about the data**, and it is corrected here. Verified live on 2026-11-03 against `AF-P02649-F1` (v6), with the descriptive User-Agent of 14.1 — the default agent gets 403:

- `paeDocUrl` -> `predicted_aligned_error` as a full residue-by-residue matrix (317 x 317 for APOE, 276 KB, integer angstroms) plus `max_predicted_aligned_error`. This is the real PAE and it is free.
- `plddtDocUrl` -> `residueNumber`, `confidenceScore`, `confidenceCategory`, one entry per residue. Authoritative pLDDT, so it no longer has to be read out of the B-factor column.
- Both URLs are already in the `/api/prediction/{accession}` response that 14.1 fetches. **Take them from the response, never construct them**, and record `latestVersion`.

Required changes: `StructureHit` carries `pae_doc_url`, `plddt_doc_url` and `is_complex` (all from the API response); `fetch_structure` fetches the confidence documents alongside the coordinates; the PAE lookup for a residue pair is `pae[i][j]` on the 0-based canonical sequence index, taking `max(pae[i][j], pae[j][i])` because the matrix is asymmetric. The per-residue pLDDT comes from the confidence document, with the B-factor column as a fallback only.

**ipTM remains genuinely absent, and that is correct, not a gap.** ipTM is a complex score; AFDB entries for our starter proteins are monomers (`isComplex: false`, one chain), so a cross-chain pair cannot arise from them. Cross-chain measurement therefore applies only to experimental PDB structures, which are judged on method and resolution and need no pLDDT or ipTM at all. The ipTM gate stays in the code for a predicted complex that does not occur in v1; it must not block a same-chain inter-domain measurement, which PAE alone now settles.

**All thresholds live in `Settings` (`config.py`), in one place.** The separate `ConfidenceThresholds` object is removed, not kept alongside: two homes for the same numbers is exactly the confusion this avoids. Settings gains `plddt_min` (70), `plddt_floor` (50), `plddt_high` (90), `pae_max_a` (10.0), `iptm_min` (0.6), `iptm_high` (0.8), `contact_cutoff_a` (5.0), `inter_domain_separation` (50), `high_resolution_a` (2.5), `distance_tolerance_a` (0.5). The ordering validation moves with them.

### 14.7 Other public structure sources, checked 2026-11-03 (not yet built; owner's call)

All reachable and free; none is in v1 and none is used until the owner approves it as a data source.

| Source | Status | What it would add |
|---|---|---|
| PDBe-KB graph API | 200 | Aggregated per-UniProt annotations: ligand sites, interfaces, domains |
| SWISS-MODEL Repository | 200 | Homology models where neither PDB nor AFDB has coverage; tier `computational_prediction` |
| PDB-REDO | 200 | Re-refined versions of deposited structures, often better geometry than the original |
| ESM Atlas | 403 | Unreachable from here; not pursued |

### 14.8 AlphaMissense (owner approved 2026-11-03, folded into agent 6)

`amAnnotationsUrl` in the AFDB response returns every possible single amino-acid substitution with `am_pathogenicity` (0-1) and `am_class` (`LBen` / `Amb` / `LPath`), 6,023 rows for APOE, CSV, free, same User-Agent requirement. This is a published per-variant score, **not** a predicted wild-type-versus-mutant structural difference, so it is not what 14.1 prohibits: `predict_mutation_effect` stays absent and the prohibition on inferring stability change from two predicted structures stands unchanged.

New tool `missense_score` (tier `computational_prediction`), arguments validated per rule 4:

```python
class MissenseScore(BaseModel): uniprot_id: str; variant: str; wild_type: str; position: int; mutant: str; pathogenicity: float; classification: Literal["LBen","Amb","LPath"]; model_version: str
def fetch_missense_annotations(http, uniprot_id: str, cache_dir: Path) -> Path
def missense_score(http, uniprot_id: str, wild_type: str, position: int, mutant: str, cache_dir: Path) -> MissenseScore | None
```

Binding rules:

- **The numbering guard runs first**, exactly as for geometry. The scores are indexed on the UniProt canonical sequence, so a paper's legacy numbering silently scores the wrong residue: `N370S` would look up position 370 and return a real, confident, wrong answer. `check_residue_numbering` must pass, and the file's own wild-type letter at that position must match, or the tool refuses. This is the single most dangerous failure mode of this tool.
- **A score is never evidence of causation** and never a verdict. Wording is "AlphaMissense classifies this substitution as X (score Y)", always attributed, always alongside its tier. It may not be phrased as the variant being pathogenic, causal, damaging or disease-causing.
- **It is never the sole support for a finding.** It may corroborate or contradict a literature claim; `evaluate_claim` may cite it as supporting context but its verdict is still decided by geometry and the rules in 14.2.
- A missing row means "not scored by AlphaMissense", never "benign". The model is trained on missense substitutions only: no indels, no nonsense, no frameshift, no synonymous — those return `None` with a reason, never a default.
- Sanity fixture for tests: APOE `C130R` scores 0.0365 `LBen`. The APOE4 risk allele is correctly not Mendelian-pathogenic, and a test asserting this guards against both a numbering slip and an over-strong wording change.

The CSV is cached on disk under the caller-supplied cache directory, keyed as every other structure source is.

### 14.2 Piece 4.4: geometry and the verdict (approved 2026-11-03; may import 14.1 plus numpy and gemmi)

Files: `geometry.py`, `verdict.py`, and additions to `tools.py`. gemmi reads mmCIF and PDB coordinates and the per-residue pLDDT that AFDB stores in the B-factor column; coordinates are read only from a file written by `fetch_structure`, never from a path the model supplies. Tools: `measure_geometry`, `interface_contacts`, `get_confidence`, `evaluate_claim` (pure code, decides the verdict). Thresholds, configurable in `Settings` and proposed by the research: a measurement counts only if both residues have pLDDT >= 70, and across chains or domains PAE <= 10 A and ipTM >= 0.6 (>= 0.8 for high confidence); otherwise `inconclusive`. An unobserved residue or pLDDT < 50 forces `inconclusive`. Every copy and model is measured and the range reported. A precomputed AFDB complex is not evidence on its own: the research found an APP/KLK11 "complex" at ipTM 0.78, so independent literature support is required.

### 14.3 Not built, and why

Running new structure predictions needs a rented GPU, which the owner has not approved, and the AlphaFold 3 weights terms restrict who may use them. `submit_prediction` is therefore absent, not stubbed. AlphaFold Server has no documented API and is not usable by an agent. Agent 6 v1 answers from experimental PDB structures and AlphaFold DB's precomputed models only, and says `inconclusive` when no structure exists.

**Running AlphaFold on the owner's CPU was asked about and ruled out (2026-11-03).** AlphaFold 2 will run without a GPU, but the two costs are prohibitive on a laptop: the MSA step (jackhmmer/HHblits against BFD, UniRef and MGnify) needs several hundred gigabytes of downloaded sequence databases, and the model's attention over a long sequence on CPU takes hours to days per protein, with memory growing with sequence length. One structure for one query is not something an agent loop can wait on. This costs agent 6 nothing in v1: all seven starter proteins already have precomputed AlphaFold DB models, verified live on 2026-11-03 (P02649, Q9NZC2, P10636, P05067, P37840, Q5S007, P04062 all return 200), so the only thing a local run would add is a complex that AFDB does not already hold — and 14.2 forbids treating a predicted complex as evidence on its own anyway. Agent 6 is therefore **not** blocked on compute, and is not scrapped.

### 12.8 Metadata-only claims are limited in code (added after agent 3's tests, 2026-10-31)

A journal name or a publication year is evidence for one bibliographic fact and for nothing else. A test showed that a claim citing only `journal = "Nature Neuroscience"` could assert any scientific finding, with the support model's vote as the only defence. `agents/citation.py` therefore runs `metadata_only_reason(claim)` as code step 5, before `check_support`: when every citation of a claim is `metadata`, each cited value must be stated (as a consecutive run of words for a short field such as a year, journal or identifier; by word for the free-text `title`), and every other word of the statement must come from a cited value, that field's small vocabulary, or a neutral list. Any remaining content word drops the claim. Words sharing a stem of at least 4 characters count as the same word, so "microglia" is allowed by a title containing "microglial". The check fails closed and may drop a valid but loosely worded claim; the agent can restate it.

### 12.9 Every agent gets the dossier lookup (CLAUDE.md compliance, 2026-10-31)

CLAUDE.md requires every agent to have `vector_tool` and a read-only dossier lookup, and to retrieve at its decision points. Sections 12.2a and 12.3 listed registries without it, so agents 1 and 2 could not see what the dossier already holds about a gene. Both now register `make_dossier_lookup_tool(conn_factory)` from 12.5 as well. It is read-only, its findings are never citable as literature (a finding is not a chunk, and `check_cited_ids` only accepts retrieved chunk ids), and its results carry each finding's evidence tier. Agent 2's system prompt must say that a dossier finding is prior work, not a source: a claim is still cited to a chunk or a document record.

### 12.6 (restated) Piece 2.2: `agents/pipeline.py`

```python
class PipelineResult(BaseModel):
    run_id: str; question: str; answer: CitedAnswer; coverage: CoverageReport | None = None
    curation: CurationResult | None = None; status: Literal["ok","not_found","refused","error"]
def ask(llm, conn_factory, ncbi, embedder, question: str, *, settings: Settings, gene: str | None = None,
        ingest_if_thin: bool = False, logger: StepLogger | None = None) -> PipelineResult
def main(argv: Sequence[str] | None = None) -> int
```
`ask` runs the whole chain on one run id: `create_run` and commit (12.4 requires the run row to exist before `cite` stores citations), optional ingestion when `ingest_if_thin` and the index holds nothing for the gene, then `answer_question`, `cite`, and `curate(findings_from_answer(...))`. Every step is logged to Postgres through `StepLogger` with a `PostgresSink`, and `finish_run` records the final status. One `RetrievalSession` per run, passed to both agent 2 and agent 3, because it is the record of what the model actually saw. The curator runs only when the answer's status is `answered`; a curation rejection never changes the answer's status, it is reported. `python -m bioagents.agents.pipeline "question" [--gene APOE] [--ingest]` prints the cited answer, its references and what was written to the dossier.

### 12.10 A literature finding needs a quote that mentions its gene (decided 2026-10-31)

12.7's gene-tag rule was read two ways, so this settles it: `curate` rejects a literature finding unless at least one cited chunk carries the finding's `hgnc_id` in `gene_ids`. A finding cited only by `metadata` has no cited chunk, so it is rejected: a publication year is evidence for a bibliographic fact (12.8) and ties no gene to any statement. The strict reading is deliberate, because a finding in the dossier is read back later as established prior work.

### 14.4 Endpoints verified live (2026-10-31)

The builder of 14.1 reconstructed two API details it could not confirm from the research, and both were then checked live by the coordinator, so they are no longer open:
- PDBe `GET /pdbe/api/v2/pdb/entry/residue_listing/{pdb_id}/chain/{chain}` returns 200 (the v1 path also still answers). The residue letter and observed flag are therefore real, not the fail-closed `("X", False)`.
- RCSB Search `POST /rcsbsearch/v2/query` with attribute `rcsb_polymer_entity_container_identifiers.reference_sequence_identifiers.database_accession`, `exact_match` on a UniProt accession, `return_type: "entry"` and `results_content_type: ["experimental"]` returned `total_count` 312 for P10636, matching the count the research recorded, so the query shape is right.
Still open and listed here so it is not forgotten: `StructureHit.mutated_residues` is always empty, so `find_structures` does not flag an engineered-mutant crystal structure. `map_residue` still catches a changed residue at the position of interest through `matches_uniprot: false`. Fill this in piece 4.4.

### 13.3 Endpoints verified live (2026-10-31)

The builder of 13.1 took several parameter names on trust because it could make no live calls. The coordinator then checked each one, so they are no longer open:
- GTEx `GET /api/v2/reference/gene?geneId=<ENSG>&gencodeVersion=v26` answers, and for `ENSG00000177628` returns `gencodeId` `ENSG00000177628.15` with `geneSymbol` `GBA`. This confirms both the versioned-id requirement and the rename trap: GTEx still calls `GBA1` `GBA`.
- GTEx `GET /api/v2/expression/medianGeneExpression?gencodeId=ENSG00000177628.15&datasetId=gtex_v8&tissueSiteDetailId=Brain_Cortex` returns a median of 10.6011 TPM, so the parameter names are right.
- GTEx `GET /api/v2/dataset/tissueSiteDetail?datasetId=gtex_v8` returns tissue ids, so they are read from the API rather than hard-coded.
- GEO `acc.cgi?acc=GSE7621&targ=all&view=brief&form=text` returns 200.
- GDC `GET /cases?filters=...&facets=disease_type&size=0` works as a GET and reports 617 total cases for `TCGA-GBM`, matching the count the research recorded.

### 14.5 Structure ranking, noted after agent 6's tests (2026-10-31)

`find_structures` passes `max_results` to the RCSB search as its row count, so the ids are cut by RCSB's own ranking before any resolution is known. Fetching metadata for every match is not an option: a single UniProt accession can have hundreds of entries (312 for P10636). The resolution sort therefore applies only inside the shortlist, and `find_structures(..., max_results=1)` can return a 2.0 A entry while a 1.8 A one exists. This is accepted for 14.1. Piece 4.4 must either ask for several slots and re-rank before measuring, or state in its result which entries were considered, so a verdict is never read as "the best available structure" when it is not.

### 13.4 Field list corrections and the donor rule (after review round 3, 2026-10-31)

- `SeriesDetail` also carries `data_hash: str = ""`, the hash of the metadata bytes, and `GroupProposal` also carries `confirmed_by: str | None = None`. Both were added by the builder and are now part of 13.1: `data_hash` is load-bearing for the confirmation gate, and `confirmed_by` is the audit trail of who confirmed a split.
- **Every** donor-hinted metadata field is checked for repeated donors, not just the first one found. A review found a series where a per-sample barcode field matched the donor hint first, so the real donor field was never examined and a split of 16 samples from 8 donors produced no block at all. Counts alone cannot catch this, because they look healthy, so `propose_groups` tests each candidate field and blocks if any of them shows a donor contributing several selected samples. Over-blocking on a field that merely looks like a donor id is accepted: the safe direction.
- `reasons_not_usable` re-derives the blocks from the metadata rather than trusting the list carried on the proposal, so a proposal that arrives confirmed with its blocks missing is still refused.

## 15. Wave 5: agents 7, 8 and 9. Sources: `research/01-structure-and-variants.md`, `research/02-genomics-mrna-singlecell.md`

Owner's decisions, 2026-11-03:
- **Research-only use for now**, so non-commercial resources are allowed (SpliceAI, SEA-AD, ViennaRNA, TargetScan, miRDB, CADD), but every tool output carries `licence` and `commercial_use_ok: bool`, so commercial deployment can later switch them off in one place. "Get as many outputs as possible" within that.
- Agent 7 writes **evidence summaries only**: ClinVar's classification is quoted and attributed, the agent never assigns its own pathogenic/benign or ACMG label.
- Public variant strings may be sent to external normalisers (VariantValidator, Mutalyzer, ClinGen Allele Registry). No patient data, ever.
- New dependencies approved: `scanpy`, `anndata` (already present), `ViennaRNA`. `cellxgene-census` was approved but **cannot be used**: its `tiledbsoma` dependency has no Python 3.14 wheel and would downgrade pandas 3.1 to 2.3 (checked 2026-11-03 with `pip install --dry-run`). Agent 9 downloads whole per-cell-type H5AD files from the CELLxGENE Discover API instead (15.3).
- Agent 9 v1: **no clustering** (Leiden pulls in GPL `leidenalg`/`igraph`). Cell types are the dataset authors' labels (`database` tier).
- Agent 8 and 9 dossier writes: **only `database`-tier facts** reach the dossier. Our own statistics are returned to the user but not written back.
- Laptop: 24 GB RAM. Disk budget for single-cell caches: **4 GB**, enforced in code.
- NCBI: the owner will put an API key in `.env` as `NCBI_API_KEY` (ClinVar has no separate key; it is E-utilities). Code already switches to 10 req/s when present and 3 req/s when absent.

Rounds: **Round 1** = pieces 5.1, 5.3, 5.5 (data and tools, built in parallel). **Round 2** = pieces 5.2, 5.4, 5.6 (statistics and the agentic layers, built in parallel after round 1 merges). Each piece owns one directory as listed; agentic layers live in `agents/`.

### 15.0 Shared rules for all of wave 5 (binding)

- HTTP: reuse `bioagents.genomics.cache.GenomicsHTTPClient` and `HttpCache`, constructing the client with the piece's **own** `allowed_hosts` frozenset (do not edit `genomics/cache.py`). A host with a tighter limit gets its own client instance with a larger `min_interval_s` (gnomAD: one request per 6.5 s, because its limit is 10 per IP per 60 s). Honour `Retry-After`. The client's 32 MB body cap stays; anything bigger uses the streaming downloader of 15.3.
- **URL-encode every HGVS string** (`>` becomes `%3E`). A raw `>` returned a non-JSON body from Ensembl in the 2026-11-03 check.
- Every tool: pydantic input validated before the body runs (rule 4), allow-listed enums, no URLs, paths or code from the model, provenance (`source`, `tool_version`, `parameters`, `timestamp`, data release) on every result, output fitted to the registry budget so a refusal is never truncated away (see `.claude/skills/write-a-tool`).
- Every result carries `evidence_tier`, `licence`, `commercial_use_ok`. Predictions (`computational_prediction`) are never worded as fact. Banned words in our own statements, case-insensitive: the 12.7 regex plus `pathogenic`, `benign`, `causal`, `causes`, `regulates`, `damaging`, except inside a verbatim attributed quote of a database's own label (for example `ClinVar: "Pathogenic"`).
- "Not found in this source" is never "absent", "benign", "not expressed" or "not regulated".
- Gene identity always goes through `genomics.ids.resolve_gene_identity` (HGNC id first; `GBA` vs `GBA1` trap). Findings use `hgnc_id`.
- Our statistics: tier `computational_prediction`, `payload.derived_from = "database"`, dataset ids and versions, fixed seed, multiple-testing correction by Benjamini-Hochberg (`statsmodels`), and the method and n stated beside every p-value.
- Thresholds live in `Settings` (added by the coordinator in this commit, section 15.7), never as literals in logic.

### 15.1 Piece 5.1, round 1: `bioagents.variants` data and tools (may import: config, llm.retry, llm.errors, tools, steplog, genomics.cache, genomics.ids, structure.numbering, structure.sources)

Files: `models.py`, `normalise.py`, `clinvar.py`, `gnomad.py`, `vep.py`, `dbsnp.py`, `tools.py`, `__init__.py`. Hosts: `reg.genome.network`, `rest.variantvalidator.org`, `mutalyzer.nl`, `eutils.ncbi.nlm.nih.gov`, `gnomad.broadinstitute.org`, `rest.ensembl.org`, `api.ncbi.nlm.nih.gov` (dbSNP). Build is **GRCh38** only; MANE Select is the default transcript.

```python
class VariantQuery(BaseModel): text: str; gene: str | None = None; numbering: Literal["hgvs","legacy_protein","rsid","genomic"] = "hgvs"
class NormalisedVariant(BaseModel):
    clingen_ca_id: str | None; hgvs_g: str; hgvs_c: str | None; hgvs_p: str | None; transcript: str | None   # transcript with version
    gene_hgnc_id: str | None; rsids: list[str]; gnomad_id: str | None; clinvar_variation_ids: list[str]
    agreement: Literal["agree","disagree","single_source"]; services: list[str]; warnings: list[str]
class ClinVarRecord(BaseModel):
    variation_id: str; accession: str; title: str; classification: str; review_status: str; stars: int    # 0-4 derived from review_status by a fixed table
    conflicting: bool; conditions: list[str]; last_evaluated: str | None; submitter_count: int | None; release: str
class PopulationFrequency(BaseModel):
    gnomad_id: str; dataset: str; exome: AlleleCounts | None; genome: AlleleCounts | None; faf95_max: float | None
    ancestry: list[AncestryAF]; filters: list[str]; release: str
class AlleleCounts(BaseModel): ac: int; an: int; af: float; af_ci95: tuple[float, float]; homozygotes: int | None
class VepAnnotation(BaseModel):
    most_severe_consequence: str; transcript: str; consequence_terms: list[str]; hgvs_p: str | None
    alphamissense: float | None; alphamissense_class: str | None; cadd_phred: float | None; spliceai: dict[str, float] | None
def normalise_variant(http, query: VariantQuery) -> NormalisedVariant | None
def clinvar_records(http, variant: NormalisedVariant) -> list[ClinVarRecord]
def population_frequency(gnomad_http, variant: NormalisedVariant) -> PopulationFrequency | None
def vep_annotation(http, variant: NormalisedVariant) -> VepAnnotation | None
def dbsnp_history(http, rsid: str) -> dict
```

Binding rules:
- **Two-service agreement.** `normalise_variant` asks ClinGen Allele Registry and VariantValidator. Same genomic allele -> `agree`. Different -> Mutalyzer as tie-break; still different -> `disagree`, and every downstream tool **refuses** on a `disagree` variant with the two readings in the message. `single_source` (one service down) is allowed with a warning.
- **Legacy protein names** (`N370S`, `P301L`) are accepted only with `gene` and `numbering="legacy_protein"`, and go through agent 6's `check_residue_numbering` against UniProt canonical before anything else; a mismatch returns the candidate frames (14.1) and stops. Fixtures: GBA1 `N370S` = `N409S`; MAPT `P301L` is 2N4R (P10636-8) numbering; APOE `C112R` = `C130R`.
- **Unsupported in v1**, refused with a clear message, never a fabricated record: repeat expansions (`C9orf72`, `HTT` CAG), APOE haplotypes (`e2/e3/e4`, `ε4`), structural variants, mitochondrial variants.
- ClinVar: `esearch`+`esummary` on `db=clinvar` with `tool`+`email` (and the key when present). `stars` from a fixed table of review-status strings (practice guideline 4, expert panel 3, multiple submitters no conflicts 2, single submitter / conflicting 1, no assertion criteria 0); an unknown string raises, never guesses. Record the ClinVar release. Fixture verified live 2026-11-03: variation 18088 (APP V717I) = "Pathogenic", "criteria provided, multiple submitters, no conflicts".
- gnomAD: GraphQL `POST https://gnomad.broadinstitute.org/api`, dataset `gnomad_r4`, own client at 6.5 s spacing. `af_ci95` is the Wilson interval computed in code. Fixture verified live 2026-11-03: `21-25891796-C-T` exome AC 63 / AN 1,461,846, genome AC 10 / AN 152,300, rsid `rs63750066`. **This is not APP V717I**: V717I is `NC_000021.9:g.25891784C>T` (rs63750264, ClinGen CA127791); the fixture above is a different variant 12 bp away and must not be labelled V717I (corrected by the coordinator after the 5.1 build). **gnomAD is not a disease-free control set**; frequency is context, never exclusion.
- VEP: `GET /vep/human/hgvs/{encoded}` with `mane=1`, `canonical=1`, `AlphaMissense=1`, `CADD=1`, `SpliceAI=2`; report the MANE Select consequence, others available. AlphaMissense applies to missense only. SpliceAI carries licence "CC BY-NC 4.0 / Illumina academic", `commercial_use_ok=False`; CADD carries "terms not verified", `commercial_use_ok=False`.

Tools (input validated, provenance on every result): `normalise_variant` (`database`), `get_clinvar_record` (`database`), `get_population_frequency` (`database`), `get_vep_annotation` (`computational_prediction` for scores, `database` for consequence), `get_dbsnp_history` (`database`). A ClinVar record with 0-1 stars is labelled "limited review" in the tool output.

### 15.2 Piece 5.2, round 2: agent 7 evidence summary and agentic layer: `variants/evidence.py`, `variants/tools.py` additions, `agents/variant_interpreter.py` (may import 15.1 plus agent, llm, retrieval, dossier.tools, agents.claims)

```python
class EvidenceItem(BaseModel): source: str; tier: EvidenceTier; statement: str; value: Any; licence: str; commercial_use_ok: bool
class VariantEvidence(BaseModel):
    variant: NormalisedVariant; clinvar: list[ClinVarRecord]; frequency: PopulationFrequency | None; vep: VepAnnotation | None
    items: list[EvidenceItem]; acmg_code_suggestions: list[str]; conflicts: list[str]; gaps: list[str]; disclaimer: str
def summarise_evidence(variant, clinvar, frequency, vep, *, settings) -> VariantEvidence     # pure code, no LLM
class VariantReport(BaseModel): status: Literal["ok","not_found","refused","unsupported","error","max_steps"]; evidence: VariantEvidence | None; claims: list[Claim]; findings: list[Finding]; message: str
def interpret_variant(llm, conn_factory, embedder, http, gnomad_http, query: str, *, settings, session, logger=None) -> VariantReport
```
- `summarise_evidence` writes every statement from a fixed template; it may *suggest* ACMG codes (for example `PM2_supporting?` for absence from gnomAD, `PP3?` for concordant predictors) with a question mark and the reason, never a final classification. `disclaimer` is fixed: "Research use only. Not for clinical or diagnostic use. ClinVar classifications are quoted from ClinVar, not made by this agent."
- Conflicts are listed in code: ClinVar conflicting flag; ClinVar "Pathogenic" with gnomAD `faf95_max` above `Settings.variant_common_af`; predictors disagreeing with each other.
- Agentic layer: registry = 15.1 tools + `summarise_evidence` + `vector_search` + `get_chunk` + dossier lookup + `link_variant_to_structure` (hands the UniProt position and wild-type residue to agent 6's `check_residue_numbering` and `find_structures`; it does not measure) + `submit_report`. RAG before tools (dossier and papers naming the variant, and the paper's numbering) and after (functional studies, penetrance). Literature claims cite chunk ids and pass the 12.4 checks. `max_steps` 14, `settings.agent_model`.
- Findings: kind `variant`, tier `database`, statements only from template database facts (ClinVar classification quoted with stars and release, gnomAD frequency with release, VEP consequence). Predictor scores are not written to the dossier.

### 15.3 Piece 5.3, round 1: `bioagents.transcripts` data, regions and sequence statistics (may import: config, llm.retry, llm.errors, tools, steplog, genomics.cache, genomics.ids, genomics.gtex)

Files: `models.py`, `ensembl.py`, `mane.py`, `regions.py`, `seqstats.py`, `background.py`, `tools.py`, `__init__.py`. Hosts: `rest.ensembl.org`, `ftp.ncbi.nlm.nih.gov`, `gtexportal.org`. No new dependency: translation, ORFs and codon statistics are plain Python + numpy (standard genetic code table in code).

```python
class Transcript(BaseModel): transcript_id: str; version: int; biotype: str; is_mane_select: bool; is_canonical: bool; refseq_match: str | None; length_nt: int; cds_length_nt: int | None; protein_id: str | None
class TranscriptRegions(BaseModel): transcript_id: str; utr5: str; cds: str; utr3: str; protein: str | None; gene_model_version: str; checks: list[str]
class SequenceStats(BaseModel):
    transcript_id: str; utr5_len: int; utr3_len: int; utr5_gc: float; utr3_gc: float; cds_gc: float; gc3: float
    cai: float | None; enc: float | None; uorf_count: int; uatg_count: int; kozak_score: float | None
    percentiles: dict[str, float]; robust_z: dict[str, float]; background: str
class Orf(BaseModel): start: int; end: int; frame: int; length_aa: int; region: Literal["utr5","cds","utr3","overlapping"]; start_codon: str; kozak_score: float
def list_transcripts(http, identity) -> list[Transcript]
def transcript_regions(http, transcript_id: str) -> TranscriptRegions
def find_orfs(seq: str, *, min_aa: int, starts: Sequence[str] = ("ATG",)) -> list[Orf]
def sequence_stats(regions: TranscriptRegions, background: Background) -> SequenceStats
def build_background(http, cache_dir: Path) -> Background            # once, from MANE v1.5 Ensembl RNA FASTA + GTF, cached with checksum
```

**Statistics (owner asked for them, 2026-11-03).** Every number is compared against the **human MANE Select background** (about 19,000 protein-coding transcripts, one per gene, from MANE v1.5), so the user sees whether a feature is unusual and not just its raw value:
- Per feature (5′ UTR length and GC, 3′ UTR length and GC, CDS GC, GC3, CAI, ENC, uORF count, Kozak score): **empirical percentile** in the background and **robust z-score** (median and MAD). Flag below the 5th or above the 95th percentile.
- **CAI** uses codon weights computed from the whole MANE CDS set, stated as "relative to the human MANE coding background" (not a highly-expressed reference set, which we do not have). **ENC** is Wright's effective number of codons. GC3 is always reported beside CAI because CAI tracks GC3.
- Kozak score: position weight from the background's annotated start contexts (-6..+5), log-odds against background base frequency.
- Translation guard: the CDS is translated in code and must equal Ensembl's protein; a mismatch is an error, not a warning. `gene_model_version` (Ensembl release, MANE version) on every output.
- Sequence facts (lengths, regions, MANE status) are `database`; percentiles, z-scores, CAI, ENC, Kozak and ORFs are `computational_prediction` with `derived_from="database"`. ORFs are "candidate".

Tools: `list_transcripts`, `get_transcript_regions` (`database`), `transcript_sequence_stats`, `find_orfs` (`computational_prediction`). Default transcript is MANE Select; others are listed. The model passes an HGNC id or Ensembl transcript id, validated by pattern (`^ENST\d{11}(\.\d+)?$`).

### 15.4 Piece 5.4, round 2: agent 8 folding, miRNA, isoform statistics and agentic layer: `transcripts/fold.py`, `transcripts/mirna.py`, `transcripts/isoforms.py`, `agents/transcript_analyst.py` (may import 15.3 plus `RNA` (ViennaRNA), statsmodels, agent, llm, retrieval, dossier.tools, agents.claims)

- **Folding with a significance test.** `fold_region(seq, region, *, window_max=Settings.fold_window_max_nt)` returns MFE, ensemble free energy and dot-bracket from ViennaRNA, plus a **shuffle test**: the same window shuffled `Settings.fold_shuffles` times (default 200) with a dinucleotide-preserving shuffle (Altschul-Erickson, written in code, seeded), giving z-score = (MFE − mean_shuffled) / sd_shuffled and empirical p = (k+1)/(N+1). Wording: "predicted structure; more stable than X% of composition-matched shuffles". Windows over `fold_window_max_nt` (800) are refused, not truncated silently.
- **miRNA sites with an enrichment test.** Two separate outputs, never merged:
  1. ENCORI CLIP-supported interactions (`database`, flagged "CLIP-supported interaction, not shown to regulate"), names mapped to miRBase 23.1; unmapped names are listed, never dropped.
  2. Seed matches (7mer-m8, 7mer-A1, 8mer) of every miRBase 23.1 human mature miRNA in the 3′ UTR, counted in code, against an expectation from 200 dinucleotide-preserving shuffles of the same 3′ UTR: per-miRNA observed, expected, fold enrichment, empirical p, **BH q across all miRNAs tested**. Only q < `Settings.mirna_fdr` is reported as enriched; wording "predicted seed matches, enriched over shuffled sequence". TargetScan 8.0 conserved-site context scores are added as a column when the one-time download (checksummed, 18.6 MB) is present.
- **Isoform usage statistics across tissues** from GTEx median transcript TPM (`gencodeId` of the dataset): isoform fraction per tissue, the dominant isoform per tissue, **tissue-specificity index tau** and Shannon entropy per isoform, and a flag where the dominant isoform switches between brain and other tissues. GTEx gives medians only, so **no p-values are claimed here**; it is labelled descriptive and "healthy post-mortem donors". Per-sample transcript TPMs are several GB and exceed the disk budget, so they are not used in v1.
- Out of v1 and refused if asked: differential transcript usage in disease (needs transcript-level counts that public GEO series rarely provide), long-read isoform discovery, poly(A) site calling, translation efficiency.
- Agentic layer: registry = 15.3 and 15.4 tools + `vector_search` + `get_chunk` + dossier lookup + `submit_report`. RAG before (known isoforms, UTR variants, regulators in the literature) and after (is any predicted site or structure experimentally reported? if not, say "predicted, not shown"). `max_steps` 14.
- Findings: kind `other`, `payload.subkind = "transcript"`, tier `database` only (MANE transcript, UTR and CDS lengths, isoform count, GTEx dominant isoform per tissue). No prediction or statistic is written back.

### 15.5 Piece 5.5, round 1: `bioagents.singlecell` discovery, download, QC and cell-type expression (may import: config, llm.retry, llm.errors, tools, steplog, genomics.cache, genomics.ids, anndata, scanpy, numpy, pandas, scipy)

Files: `catalogue.py`, `download.py`, `licences.py`, `load.py`, `qc.py`, `celltype.py`, `tools.py`, `__init__.py`. Hosts: `api.cellxgene.cziscience.com` and the asset host returned by its `assets[].url` (taken from the API response, never constructed), `gtexportal.org`.

```python
class ScDataset(BaseModel):
    dataset_id: str; dataset_version_id: str; collection_id: str; title: str; cell_count: int; donor_count: int
    tissues: list[str]; diseases: list[str]; assays: list[str]; h5ad_url: str; h5ad_bytes: int; licence: str; commercial_use_ok: bool; citation: str
def find_datasets(http, *, tissue: str | None, disease: str | None, cell_type: str | None, max_results: int = 20) -> list[ScDataset]
def download_h5ad(dataset: ScDataset, cache_dir: Path, *, settings) -> Path       # streaming, size-capped, LRU-evicting
def load_slice(path: Path, *, genes: Sequence[str], cell_types: Sequence[str] | None, max_cells: int, seed: int) -> AnnData
class QCReport(BaseModel): n_cells_in: int; n_cells_kept: int; per_donor: dict[str, dict[str, float]]; thresholds: dict[str, float]; flags: list[str]
def qc_report(adata, *, settings) -> QCReport
class CellTypeExpression(BaseModel): gene: str; cell_type: str; n_cells: int; n_donors: int; frac_expressing: float; mean_log_norm: float; per_donor_frac: dict[str, float]
def gene_by_celltype(adata, gene_identity, *, label_field: str = "cell_type") -> list[CellTypeExpression]
```

Binding rules:
- **Licence gate.** CELLxGENE dataset records carry no licence field (checked 2026-11-03). `licences.py` holds an owner-approved allow-list keyed by `collection_id` with licence text and `commercial_use_ok`. SEA-AD collection `1ca90a2d-2943-483d-b678-b809bf464c30`: "Allen Institute terms, noncommercial", `commercial_use_ok=False`, allowed under research-only. Any collection not in the list returns licence `unknown` and **every tool refuses to load it** until the owner adds it.
- **Disk budget.** `download_h5ad` refuses a file above `Settings.sc_max_file_gb` (1.5 GB) using the size the API declares, streams to a temp file, checks the final size, renames atomically, and evicts least-recently-used cached files so the cache stays under `Settings.sc_cache_budget_gb` (4 GB). It never deletes anything outside its own cache directory. Verified sizes 2026-11-03: SEA-AD Microglia-PVM MTG 40,000 cells / 89 donors / 0.51 GB; Astrocyte MTG 1.22 GB; "Whole Taxonomy" 50+ GB (always refused).
- **Memory.** `load_slice` opens the file backed (`anndata.read_h5ad(..., backed="r")`), subsets genes and cell types, and samples down to `max_cells` (default `Settings.sc_max_cells` = 100,000) **per donor proportionally**, seeded. Uses `is_primary_data == True` only.
- **Counts.** Raw counts are taken from `raw.X` when present, else `X`; integer counts are asserted before anything that needs counts; normalised values are computed in code (`normalize_total` + `log1p`) and labelled.
- **QC** follows scverse defaults: cells outside 5 MADs on log counts or log genes, or mito fraction above both 3 MADs and 8%, are flagged; per-donor tables; never silently dropped (counts reported).
- **Labels.** Cell types are the authors' `cell_type` ontology labels (`database`). Disease labels are CELLxGENE's `disease` ontology terms as stated: SEA-AD says "dementia", which is **never** reworded as "Alzheimer disease" without a cited pathology field.
- **Cells are not replicates.** Every per-cell-type number also reports `n_donors`, and per-donor values.

Tools: `find_sc_datasets`, `load_sc_dataset` (returns a handle id, never a path), `sc_qc_report`, `gene_by_celltype`, `gtex_single_nucleus` (`database`, GTEx healthy donors).

### 15.6 Piece 5.6, round 2: agent 9 donor-level statistics and agentic layer: `singlecell/pseudobulk.py`, `singlecell/composition.py`, `agents/singlecell_analyst.py` (may import 15.5 plus genomics.stats, statsmodels, agent, llm, retrieval, dossier.tools, agents.claims)

- **Pseudobulk DE.** Sum raw counts per (donor, cell type), keep donors with at least `Settings.sc_min_cells_per_pseudobulk` (10) cells, build a `genomics.stats.ExpressionMatrix` (genes x donors, integer counts) and a `GroupAssignment` from the `disease` field, and call `genomics.stats.de_rnaseq_counts` (PyDESeq2). Its floors, rank test alongside at n >= 20 and refusals all apply unchanged. Group labels come from CELLxGENE's curated ontology field, so no human confirmation step is needed (coordinator's decision; agent 5's GEO free-text metadata still requires one). Sex and age are passed as covariates when present.
- **Composition test.** Per donor, the fraction of cells in each author cell type (from the full donor, before any down-sampling); case versus control by Mann-Whitney on donor fractions (n >= 8 per group, else "exploratory"), BH across cell types. Reported **separately** from expression, with the warning that sampled fractions are not tissue fractions.
- **Biology guard.** A DE result is always shown with the composition result for that cell type, and "may reflect composition or cell-state shift" when both move.
- Agentic layer: registry = 15.5 and 15.6 tools + `vector_search` + `get_chunk` + dossier lookup + `submit_report`. RAG before (which cell types matter for the gene and disease, known markers) and after (agreement or conflict with published single-cell findings). A cell-type claim about a gene needs both a tool result and a cited chunk. `max_steps` 16.
- Findings: kind `expression_result`. Cell-type expression from author labels is `database`. Pseudobulk DE and composition results are our statistics (`computational_prediction`) and, per the owner's decision, are **not** written to the dossier.

### 15.7 `Settings` additions (made by the coordinator with this section)

`variant_common_af` 0.01, `variant_spliceai_cutoffs` (0.2, 0.5, 0.8), `variant_cadd_phred_cutoffs` (10.0, 20.0), `gnomad_min_interval_s` 6.5, `fold_window_max_nt` 800, `fold_shuffles` 200, `mirna_fdr` 0.05, `background_flag_percentiles` (5.0, 95.0), `sc_max_cells` 100,000, `sc_max_file_gb` 1.5, `sc_cache_budget_gb` 4.0, `sc_qc_nmads` 5.0, `sc_mito_nmads` 3.0, `sc_mito_pct_max` 8.0, `sc_min_cells_per_pseudobulk` 10, `sc_min_donors_per_group` 3, `random_seed` 0. All proposals from the research, none calibrated.

### 15.8 Test fixtures and what tests must attack

Live-verified values above are fixtures. Test-writers attack: legacy numbering scored at the wrong residue; `disagree` normalisation slipping through; a 0-star ClinVar record worded as established; gnomAD absence worded as benign; banned words in generated statements; HGVS not URL-encoded; gnomAD spacing under concurrent tool calls; CDS translation mismatch; folding window over the cap; shuffle test not seeded; unmapped miRNA names dropped; BH not applied; an unknown-licence dataset loaded; a 2 GB file downloaded; eviction touching files outside the cache; cells used as replicates; "dementia" reworded; a statistic written to the dossier; a refusal truncated out of a tool result.

### 15.9 Owner's decisions after round 1 (2026-11-03)

- **Agent 9, non-primary cells (amends 15.5 "uses `is_primary_data=True` only").** SEA-AD's 48 per-cell-type files on CELLxGENE are all `is_primary_data=False` (subsets of the two "Whole Taxonomy" files, which hold the primary copies and are 50+ GB each; verified 2026-11-03). The primary-only rule exists to stop the same cell being counted twice when datasets are combined. New rule: a **single dataset analysed on its own** may use non-primary cells; every result then carries `primary_data: false` and the note "cells are a subset of a larger primary dataset; not combinable with other datasets". **Combining two or more datasets in one analysis is refused** unless every cell used is primary. Primary cells are still preferred when a dataset has both. Built in piece 5.6, which owns `singlecell/` in round 2.
- **Agent 8, selenocysteine (amends the 15.3 translation guard).** A TGA codon translated as `*` is accepted as selenocysteine **only** at positions where Ensembl's protein has `U`; any other difference is still a mismatch. Results for such transcripts carry `selenoprotein: true`, and the CAI, ENC and GC3 statistics treat those TGA codons as Sec, not as stops (excluded from synonymous-codon statistics). Non-ATG MANE starts (for example MYC CTG) are checked live in round 2: if Ensembl's protein starts with `M` at a near-cognate start codon, the first codon is accepted as the initiator and flagged `non_atg_start: true`; otherwise it remains a mismatch. Built in piece 5.4, which owns `transcripts/` in round 2.

## 16. Wave 6: agents 10, 11 and 12. Source: `research/03-chemistry-docking-safety.md`, `research/04-targets-pathways-trials-patents.md`

Owner's approvals, 2026-11-03: **AutoDock Vina** (Apache-2.0) for agent 10, screens of **thousands of compounds**; **RDKit** (BSD-3-Clause) for agent 11; agent 12 needs nothing new. Verified the same day: ChEMBL REST 200, Open Targets GraphQL answered a real query (APOE, 2,836 associated diseases), PubChem PUG REST 200, RDKit 2026.09.1 imports and computes descriptors on Python 3.14 (aspirin MW 180.16, logP 1.31, TPSA 63.6).

**Vina is a binary, not a Python package.** The `vina` PyPI wheel fails to build here (it needs Boost headers). Release v1.2.7 publishes `vina_1.2.7_mac_aarch64`, a native Apple Silicon binary, which is what this machine needs. It is run through `subprocess` with an argument list (never a shell string), its path comes from `Settings.vina_binary`, and it is **never downloaded automatically**: if the binary is absent every docking tool refuses with instructions. The binary is not committed.

Rounds: **Round 1** = pieces 6.1, 6.2, 6.3, 6.4 (data, engines and tools, built in parallel, no dependency on each other). **Round 2** = pieces 6.5, 6.6, 6.7 (statistics, ranking and the agentic layers, after round 1 merges).

### 16.0 Shared rules for all of wave 6 (binding)

These are the rules that stop this wave producing confident drug-discovery nonsense. They are not advisory.

- **A docking score is not a binding affinity and not a prediction of activity.** Vina's score is a scoring-function number in kcal/mol whose correlation with measured affinity is weak. Never "binds", "will bind", "is active", "is a hit", "is potent", "is selective", or any claim of efficacy. Allowed wording: "scores -9.1 kcal/mol under AutoDock Vina 1.2.7, which ranks it Nth of M in this screen". Tier is always `computational_prediction`.
- **Generated, screened or selected molecules are never claims of efficacy or safety** (CLAUDE.md, Track B rules). No tool in this wave may rank, filter or optimise for toxicity, and no tool exposes an option to do so.
- **A property rule is a heuristic, not a prediction.** Lipinski, Veber and CNS MPO are chemists' rules of thumb with many approved-drug exceptions. Report the number, the rule's own threshold and the fact that it is a heuristic. Never "is brain penetrant" or "is orally bioavailable"; say "satisfies N of 5 Lipinski criteria".
- **An association score is not causality.** Open Targets aggregates evidence of differing strength; a score driven by text mining is not the same as one driven by genetics. Every association is reported with its `datatypeScores` breakdown, never the overall number alone.
- Every result carries `evidence_tier`, `licence` and `commercial_use_ok` (wave 5's rule, 15.0). Licences here: ChEMBL **CC BY-SA 3.0** (`commercial_use_ok=True`, share-alike applies to redistributed data), Open Targets **CC0** (True), PubChem **public domain** (True), RDKit **BSD-3-Clause** (True), AutoDock Vina **Apache-2.0** (True). A ChEMBL-derived result must carry the share-alike note.
- Gene and protein identity goes through `genomics.ids.resolve_gene_identity` and `structure.sources.fetch_protein`. Compound identity is the **InChIKey**, never a name: names are ambiguous and ChEMBL ids are not stable across unrelated databases.
- HTTP reuses `genomics.cache.GenomicsHTTPClient` with each piece's own `allowed_hosts`. Hosts: `www.ebi.ac.uk` (ChEMBL), `api.platform.opentargets.org`, `pubchem.ncbi.nlm.nih.gov`.
- Rule 4 on every tool, provenance on every result, step logging per run (rule 6), output fitted to the registry budget with `status` first (see `.claude/skills/write-a-tool`).
- "Not found in this source" is never "inactive", "non-toxic", "not a target" or "no evidence".

### 16.1 Piece 6.1, round 1: `bioagents.compounds` identity and bioactivity (may import: config, llm.retry, llm.errors, tools, steplog, genomics.cache, genomics.ids)

Files: `models.py`, `chembl.py`, `pubchem.py`, `tools.py`, `__init__.py`. No RDKit here (6.2 owns it).

```python
class Compound(BaseModel): chembl_id: str | None; inchikey: str; smiles: str; pref_name: str | None; max_phase: float | None; first_approval: int | None; molecule_type: str | None; withdrawn: bool
class Activity(BaseModel):
    molecule_chembl_id: str; target_chembl_id: str; standard_type: str; standard_relation: str; standard_value: float | None
    standard_units: str | None; pchembl_value: float | None; assay_type: str; assay_description: str; target_organism: str | None
    data_validity_comment: str | None; document_chembl_id: str | None
class BioactivitySummary(BaseModel): target_chembl_id: str; n_activities: int; n_compounds: int; by_type: dict[str, int]; median_pchembl: float | None; censored_excluded: int; organisms: dict[str, int]
def resolve_compound(http, text: str) -> Compound | None
def target_chembl_ids(http, uniprot_id: str) -> list[str]
def activities_for_target(http, target_chembl_id: str, *, max_rows: int = 2000) -> list[Activity]
def summarise_bioactivity(activities: Sequence[Activity]) -> BioactivitySummary
```
Binding rules, each from a real property of the data:
- **`standard_relation` must be honoured.** A row with `>` or `<` is **censored**: `Kd > 10000 nM` means the compound did *not* bind measurably. Treating it as `10000` inverts the conclusion. Censored rows are excluded from medians and counted in `censored_excluded`, never silently dropped and never used as values. Verified live: ChEMBL activity for CHEMBL4361 returns `standard_relation ">"`, `standard_value 10000.0`, `pchembl_value None`.
- **`pchembl_value` is `None` for censored and for non-convertible rows.** Never compute it ourselves from a censored value.
- **`assay_type` is reported and filterable**: `B` binding, `F` functional, `A` ADMET, `T` toxicity, `P` physicochemical. Mixing binding and functional values into one median is wrong; `by_type` keeps them apart.
- `data_validity_comment` (for example "Potential transcription error") is surfaced on every affected row; such rows are excluded from summaries.
- Non-human `target_organism` rows are kept but reported separately; a human claim may not rest on them.
- Compound identity resolves to an **InChIKey**; a name that matches several compounds returns the candidates and refuses to pick.

### 16.2 Piece 6.2, round 1: `bioagents.compounds.properties` descriptors and rule sets (may import: config, tools, steplog, rdkit, numpy)

Files: `properties.py`, `rules.py`, `property_tools.py`. Pure computation, no network.

```python
class Descriptors(BaseModel): inchikey: str; mw: float; logp: float; tpsa: float; hbd: int; hba: int; rotb: int; arom_rings: int; heavy_atoms: int; fsp3: float; formal_charge: int; qed: float
class RuleResult(BaseModel): rule: str; criteria: list[str]; passes: int; total: int; failures: list[str]; note: str
class CNSProfile(BaseModel): inchikey: str; mpo_score: float; components: dict[str, float]; flags: list[str]; note: str
def descriptors(smiles: str) -> Descriptors
def lipinski(d: Descriptors) -> RuleResult
def veber(d: Descriptors) -> RuleResult
def cns_mpo(d: Descriptors, *, pka_basic: float | None = None) -> CNSProfile
def standardise_smiles(smiles: str) -> str     # canonical, largest fragment, neutralised; returns the InChIKey too
```
- `cns_mpo` without a measured pKa computes the other five components and reports `mpo_score` out of 5.0 with `flags` naming the missing one. It must not guess a pKa.
- Every `RuleResult.note` states that the rule is a heuristic with known approved-drug exceptions. `CNSProfile.note` states that MPO is a prioritisation aid, not a prediction of brain penetration.
- `standardise_smiles` refuses an unparseable SMILES rather than returning an empty molecule. A molecule that loses all heavy atoms after fragment selection is a refusal.

### 16.3 Piece 6.3, round 1: `bioagents.docking` receptor and ligand preparation and the Vina runner (may import: config, llm.retry, llm.errors, tools, steplog, structure.sources, structure.geometry, rdkit, numpy)

Files: `models.py`, `prepare.py`, `box.py`, `vina.py`, `tools.py`, `__init__.py`.

```python
class DockingBox(BaseModel): center: tuple[float, float, float]; size: tuple[float, float, float]; origin: Literal["ligand","residues"]; reference: str; padding_a: float
class Pose(BaseModel): rank: int; score_kcal_mol: float; rmsd_lb: float; rmsd_ub: float
class DockingResult(BaseModel):
    status: Literal["ok","refused","failed"]; inchikey: str; receptor: str; box: DockingBox; poses: list[Pose]
    best_score: float | None; exhaustiveness: int; seed: int; vina_version: str; wording: str; warnings: list[str]; refusal_reasons: list[str]
def box_from_ligand(structure_path: Path, ligand_resname: str, *, padding_a: float = 4.0) -> DockingBox
def box_from_residues(structure_path: Path, residues: Sequence[int], *, padding_a: float = 5.0) -> DockingBox
def prepare_receptor(structure_path: Path, dest: Path) -> Path
def prepare_ligand(smiles: str, dest: Path, *, seed: int) -> Path
def dock(binary: Path, receptor: Path, ligand: Path, box: DockingBox, *, exhaustiveness: int, seed: int, timeout_s: float) -> DockingResult
def redock_control(binary: Path, structure_path: Path, ligand_resname: str, **kw) -> float   # RMSD of the re-docked crystal ligand
```
- **The box is never guessed.** It comes from a co-crystallised ligand in the structure, or from residue numbers the caller supplies, which go through agent 6's `check_residue_numbering` first. A blind whole-protein box is refused: it produces scores that mean nothing.
- **A redocking control is mandatory before a screen** when the receptor has a co-crystallised ligand: re-dock the known ligand and report the RMSD. Above `Settings.redock_rmsd_max_a` (2.0 A) the setup is `refused`, because a box that cannot reproduce a known pose cannot rank unknowns.
- The receptor comes only from a file written by `fetch_structure` (14.1). Waters, ions and other heteroatoms are removed and the removals listed. A **predicted** receptor is allowed but every result then carries the pLDDT of the box residues and the note that side-chain placement in a predicted model is unreliable for docking.
- `seed` is fixed and recorded; `exhaustiveness` is recorded. Vina is run with an argument **list** via `subprocess`, never a shell string, with a timeout and a per-ligand working directory. Nothing from the model reaches the command line: ligands arrive as SMILES and are written to files by us.
- `wording` is generated in code and may never contain binds / will bind / active / hit / potent / selective / efficacy / safe / drug.
- A screen of thousands of ligands runs sequentially with a per-ligand timeout and a total budget; partial results are returned with the count attempted and the count completed, so a truncated screen can never look complete.

### 16.4 Piece 6.4, round 1: `bioagents.targets` Open Targets client (may import: config, llm.retry, llm.errors, tools, steplog, genomics.cache, genomics.ids)

Files: `models.py`, `opentargets.py`, `tools.py`, `__init__.py`. One GraphQL endpoint, `POST https://api.platform.opentargets.org/api/v4/graphql`. Queries are **fixed strings in our code with variables**; the model never supplies a query.

```python
class DatatypeScore(BaseModel): id: str; score: float
class Association(BaseModel): disease_id: str; disease_name: str; score: float; datatype_scores: list[DatatypeScore]
class TargetProfile(BaseModel):
    ensembl_id: str; symbol: str; biotype: str; tractability: list[dict]; safety_liabilities: list[dict]
    known_drugs_count: int; associations: list[Association]; release: str
def target_profile(http, ensembl_id: str, *, max_associations: int = 25) -> TargetProfile | None
def disease_targets(http, efo_id: str, *, max_targets: int = 25) -> list[Association]
def known_drugs(http, ensembl_id: str) -> list[dict]
```
- Every `Association` **must** carry its `datatype_scores`; a tool result that reports `score` without the breakdown is a bug. Verified live: APOE / hyperlipoproteinemia type 3 scores 0.803 overall, from `genetic_association` 0.936, `genetic_literature` 0.847, `animal_model` 0.553, `literature` 0.350.
- `literature` and `genetic_literature` are **text-mined**: they mean "co-mentioned in papers", not "demonstrated". Any result containing them says so.
- Tractability and safety liabilities are quoted and attributed to Open Targets, never restated as our own assessment. A safety liability is reported; its absence is never reported as "safe".
- The Open Targets data release is recorded on every result.

### 16.5 Piece 6.5, round 2: agent 11 compound and medchem agentic layer: `agents/medchem.py` (may import 16.1, 16.2 plus agent, llm, retrieval, dossier.tools, agents.claims)

Registry: 16.1 and 16.2 tools + `vector_search` + `get_chunk` + dossier lookup + `submit_report`. RAG before the tools (what the literature says about this chemotype and target) and after (whether a measured value matches a published one). `max_steps` 14, `settings.agent_model`. Findings: kind `compound`, tier `database`, only from ChEMBL/PubChem database facts with their ids and release; descriptors and rule results are returned to the user but **not written to the dossier**, matching wave 5's rule that only `database`-tier facts compound.

### 16.6 Piece 6.6, round 2: agent 10 screening ledger and agentic layer: `docking/screen.py`, `agents/docking_agent.py` (may import 16.1, 16.2, 16.3 plus agent, llm, retrieval, dossier.tools, agents.claims)

```python
class ScreenResult(BaseModel):
    status: str; receptor: str; box: DockingBox; redock_rmsd_a: float | None; n_requested: int; n_docked: int; n_failed: int
    ranked: list[dict]; score_distribution: dict[str, float]; controls: list[dict]; wording: str; caveats: list[str]
def screen(…) -> ScreenResult
```
- **Known actives and decoys are docked alongside the library** when available from 16.1 (ChEMBL actives for the same target). A screen whose known actives do not score better than its decoys is reported as **uninformative**, and its rankings must not be presented as meaningful. This is the docking equivalent of the denominator rule.
- `score_distribution` is always reported, so one good score is never shown without the spread it came from.
- `ranked` entries carry the compound's InChIKey, score, rank and the number screened. The top of a ranking is wording-checked like everything else: it is "ranked first of 2,000 by Vina score", never "the best candidate".
- Findings: a docking result is `computational_prediction` and is written to the dossier only as "scored X under Vina 1.2.7 against receptor Y, box from Z", never as an activity claim.

### 16.7 Piece 6.7, round 2: agent 12 target prioritisation and agentic layer: `targets/rank.py`, `agents/target_prioritiser.py` (may import 16.4, 16.1 plus agent, llm, retrieval, dossier.tools, agents.claims)

- Ranking is **pure code** with the weights in `Settings`, and every ranked row shows the component scores that produced it, so the ranking can be argued with rather than trusted.
- Genetic evidence and text-mined evidence are never summed into one number without the split being shown.
- The agent reports what it did **not** find: a target with no genetic evidence is reported as such, not omitted from the ranking.
- Findings: kind `target`, tier `database`, statements quoting Open Targets' own numbers with the release.

### 16.8 `Settings` additions for wave 6

`vina_binary: Path | None = None`, `vina_exhaustiveness: int = 8`, `vina_seed: int = 0`, `vina_timeout_s: float = 300.0`, `vina_box_padding_a: float = 4.0`, `redock_rmsd_max_a: float = 2.0`, `screen_max_ligands: int = 5000`, `screen_total_budget_s: float = 36000.0`, `chembl_max_rows: int = 2000`, `ot_max_associations: int = 25`, `target_rank_weights: dict[str, float]` (genetic_association 0.4, known_drug 0.25, animal_model 0.15, expression 0.1, literature 0.1 — a proposal, uncalibrated).
- **Agent 7, Mutalyzer tie-break (coordinator, after round-1 review, 2026-11-03).** A tie-break side now counts only when Mutalyzer's normalised set contains that side's genomic allele. Verified live: `/api/normalize/NM_000484.4:c.2149G%3EA` returns only `normalized_description: NM_000484.4:c.2149G>A`, no chromosomal description and empty `equivalent_descriptions`. So for transcript inputs the tie-break currently always ends in `disagree` (a refusal). That fails safe and only matters when ClinGen and VariantValidator disagree. Piece 5.2 must make the tie-break real by asking Mutalyzer for the chromosomal mapping (for example normalising `NC_000021.9(NM_000484.4):c.2149G>A`, verified live first) and comparing genomic alleles.

### 16.9 Decisions settled while building 6.2 (binding on the rest of wave 6)

- **`hbd`/`hba` are Lipinski-style counts**, `CalcNumLipinskiHBD` (N-H + O-H) and `CalcNumLipinskiHBA` (N + O atoms), because one pair of fields serves Lipinski, Veber and CNS MPO and all three rules are defined on those counts. **This differs from ChEMBL's own `hba` field** (aspirin: ours 4, RDKit's newer `CalcNumHBA` and ChEMBL 3). Piece 6.1 may surface ChEMBL's value; when both appear in one result they must be named distinctly (`hba_lipinski` versus `hba_chembl`) and never compared or merged. The definition ships in `DEFINITIONS` with every property result.
- **Lipinski has four criteria, not five.** The rule is named for its multiples of five. Reported as "satisfies N of 4"; the brief that said "N of 5" was wrong. Veber is 3 of 3, reported separately rather than merged.
- **CNS MPO's ClogD(7.4) component uses Crippen logP as a proxy**, flagged on every profile, because RDKit cannot compute logD. logD at pH 7.4 is never above logP, so the proxy can only lower the score — it cannot manufacture a better one. No pKa is ever estimated; a supplied pKa requires a `pka_source` (PMID/DOI/chunk id) which is recorded as **not verified here**, exactly like agent 6's `independent_support`. The tool is named `cns_mpo_approx` for this reason.
- **The caveat is structural, not a habit.** `RuleResult.note` fails validation unless it contains "heuristic" and "approved-drug exception"; `CNSProfile.note` fails unless it contains "prioritisation aid" and "not a prediction of brain penetration". A caller cannot construct one of these models with its own wording.
- **`standardise_smiles(smiles) -> str` returns canonical SMILES only**; `standardise(smiles) -> Standardised` returns the InChIKey, the dropped counter-ions and whether neutralisation changed the charge. The 16.2 comment "returns the InChIKey too" describes the latter. Dropped fragments are always reported, because `[NH4+].[Cl-]` legitimately standardises to ammonia.
- Rule thresholds stay module constants, not `Settings`: they define *which published rule it is*, and a tunable Lipinski is not Lipinski.
- **Unverified against a source in this repo:** Veber et al. 2002 (J Med Chem 45:2615) and Lipinski 1997 thresholds are cited in the notes but are not recorded in `research/03`. Worth confirming when that file is next revised.

### 15.10 Binding on round 2 (coordinator, after the round-1 review, 2026-11-03)

- **One step logger per run.** Each agentic layer (`agents/variant_interpreter.py`, `agents/transcript_analyst.py`, `agents/singlecell_analyst.py`) creates exactly one `StepLogger` for its run, passes it to `run_agent`, and passes the tools a `logger_factory` that returns **that same logger** (`lambda run_id: logger`). A second `StepLogger` on one run restarts `step_index` at 0 and its rows are silently lost in `PostgresSink`. `ToolContext` is not extended.
- **Errors are results.** New tools follow round 1's fixed pattern: expected errors (`LLMError`, `ValueError`, `OSError` where files are read) return the tool's own `status: "error"` shape with status and message first, tier, licence, provenance; never a bare exception, never a broad `except Exception`.
- **Alias matching.** Any tool choosing among loaded or candidate genes matches the approved symbol, HGNC id or Ensembl id first, and accepts an alias only when it names exactly one candidate.
- **Shared HTTP cache.** `GenomicsHTTPClient.get_json` now caches only bodies that parse; `get_bytes`/`get_text` still cache before any format check, so a new caller of those must validate the body and pass `use_cache=False` plus an explicit write if a bad body could stick.
- **Known open item, not for round 2:** `GenomicsHTTPClient` follows redirects without re-checking the host allow-list (confirmed by a debugger). The fix needs the live redirect targets of each source checked first; the coordinator will do it after wave 5.

### 16.10 Decisions settled while building round 1 (binding on rounds 2 and later)

**Open Targets rolls up descendant diseases (owner's decision 2026-11-03).** `Settings.ot_enable_indirect = True`. Direct-only loses evidence filed under subtypes: verified live, APP scores **0.815** against "Alzheimer disease" direct and **0.874** indirect, and the disease has 12,918 direct versus 13,006 indirect associated targets. For a neurodegeneration project much of the APP and PSEN1 evidence sits under familial and early-onset subtypes, so direct-only would quietly understate exactly the targets of interest. Applied to **both** directions (target -> diseases and disease -> targets) so one gene cannot score differently depending on which way it was asked. The cost is real and is stated in every result by `rollup_note()`: a target can appear associated with a parent term on evidence that is really about one subtype. The flag is configuration, never a model-supplied argument.

**Wave 6 `Settings` are complete** (16.8): the docking fields came in with 6.3; `screen_max_ligands`, `screen_total_budget_s`, `chembl_max_rows`, `ot_enable_indirect`, `ot_max_associations` and `target_rank_weights` were added by the coordinator. Pieces that read them with `getattr` fallbacks can now read them directly.

**Tool names, fixed now so rounds 2 can depend on them.** 6.1: `resolve_compound`, `find_chembl_targets`, `target_bioactivity`. 6.2: `standardise_smiles`, `compute_properties`, `cns_mpo_approx`. 6.3: `list_docking_sites`, `prepare_docking_setup`, `dock_compound`. 6.4: `get_target_profile`, `get_disease_targets`, `get_known_drugs`.

**`median_pchembl` is human, binding (`B`), uncensored and unflagged only**, because the model field is one float while the "never mix binding and functional" rule needs separation. Per-assay-type and non-human medians travel beside it, each with its spread, so one number is never shown alone. A non-human target gets `median_pchembl = None` — which is not "no activity".

**Docking is stateful by necessity.** The mandatory redocking control means a *setup* (receptor + box + passed control) must exist before any ligand is scored, so 6.3 added `DockingWorkspace` and three tools around it; `dock_compound` refuses without a verified setup. 16.6 still owns `screen()`; `dock_many` is the sequential-with-budget primitive it builds on.

**Two code-level findings worth keeping:**
- 6.3 imports `structure.numbering` directly, which 16.3's import list omits although its binding rule requires the guard. The guard wins; the import list was incomplete.
- Wording assertions are applied to text **we generate**. Text we did not write — Vina's stderr, a ligand code such as `HIT`, a disease name such as "benign prostatic hyperplasia" — is substituted after the check or exempted when double-quoted, because otherwise a clean refusal turns into a crash. Quoted source material is data, not our claim.

**Receptor partial charges are 0.000** and `--scoring` is never passed, because Vina's default function is atom-type based and ignores them. Switching to `ad4` scoring would require computing real charges first; it must not happen silently.

**Not verified against the real engine.** No Vina binary is installed here, so the PDBQT files we write have never been parsed by Vina. The format is matched structurally and asserted in tests, but the first real run is the proof. `prepare.pdbqt_atom_line` and the ligand writer are where to look if it rejects them.

### 15.11 miRNA seed-enrichment method corrected (coordinator, after the 5.4 build, 2026-11-03)

The 15.4 method could never report enrichment: 200 shuffles make the smallest empirical p = 1/201 ≈ 0.005, and Benjamini-Hochberg across all 2,789 human mature miRNAs then needs ~280 miRNAs at that floor at once. The builder measured it: 6 planted 8mer sites for miR-15a gave fold 18.5, p 0.005, q 0.93. A test that cannot reject is not a test, so the method changes (a statistical correction, within the purpose of 15.4):

- **Test seed families, not individual miRNAs.** miRNAs sharing a seed (nt 2-8) have identical site counts; collapse them (~2,183 families), report member names per family, and correct across families.
- **Expected count and p-value from a fitted null, not the empirical floor.** From the shuffles take the mean m and variance v of the site count. If v <= m use Poisson(m); else a negative binomial with that mean and variance. p = P(X >= observed). The empirical p = (k+1)/(N+1) is reported beside it, and the fitted p is reported as "model-based". Shuffles for this test: new `Settings.mirna_shuffles` (default 1,000; the coordinator adds the field), seeded.
- BH across families; enriched = q < `Settings.mirna_fdr`. Families with observed 0 are not tested. Wording stays "predicted seed matches, enriched over composition-matched shuffled sequence".
- A planted-site fixture (6 x 8mer for one family in a 3 kb background) must come out enriched, and an unplanted shuffle must not; these are required tests.

### 16.11 Finding kinds `compound` and `target` now exist (coordinator's decision 2026-11-03)

Pieces 6.5 and 6.7 both hit the same wall: `FindingKind` and `0002_genes_dossier.sql` allowed only `literature_claim`, `expression_result`, `structure`, `variant` and `other`, so both agents were filing findings as `other` with the real kind buried in `payload.requested_kind`. That defeats the dossier's purpose — "every compound finding for APOE" should be a query, not a JSON scan.

**Migration `0004_finding_kinds.sql` widens the CHECK to add `compound` and `target`**, and `FindingKind` matches. This is additive: the tier rules of 0003 key on `evidence_tier`, not on `kind`, `graph_edges.subject_type` already accepted `compound`, and no existing row moves because the table is append-only. Applied to the live `bioagents` database and the two migration-list tests updated. Both agents now emit their real kind and the `requested_kind` workaround is gone.

### 16.12 A bug I introduced, and the gap that let it through

The indirect switch of 16.10 used `DEFAULT_ENABLE_INDIRECT` inside a function in `targets/tools.py` but the import never landed, because the edit assumed `from .opentargets import` while the file uses `from bioagents.targets.opentargets import`. **Importing the module cannot catch this**: an unresolved global only raises when the function runs, so every `get_target_profile` and `get_disease_targets` call raised `NameError`, which the registry converted into a quiet tool error. It was found by the next builder reading the code, not by any check.

Two lessons worth keeping: verify a change by **calling** the path it touches, not by importing the module; and this class of bug is exactly what a linter catches for free, which is another argument for the CI step the repo still lacks.

### 16.13 Open items from round 2, for the test-writers and the next wave

- **`known_drug` is an assumed Open Targets datatype id**, not verified live, used as a weight key in `target_rank_weights`. If the id is wrong the component silently reads 0.0 and is reported as "missing" rather than erroring. Verify it before the weights are calibrated.
- **The weights are uncalibrated** and every ranking says so (`weights_calibrated: false`). Component values are the max of their datatype scores and the composite is the weighted sum over the total weight, so any row can be re-derived by hand. Both choices are the coordinator's, not the research's.
- **`rank_targets` ranks disease -> targets only.** Ranking a caller-supplied gene shortlist was deliberately left out: a gene's top-N association page may not contain the disease, which would read as "no evidence" when it only means "not in this page".
- **The genetics guard in agent 12 is keyword-based** — a floor, not a proof. A claim phrased without any trigger word is not caught.
- **Agent 11 has no `get_document_metadata` tool**, so metadata citations are unreachable for it; the fail-closed branch is kept. Possibly an omission in 16.5.
- **`targets/__init__.py` and `structure/__init__.py` docstrings are stale**, both still saying the thing they now contain is "not built here".

### 15.12 After the round-2 review (coordinator, 2026-11-03)

- **Literature claims in agents 7, 8 and 9 go through agent 3's checks.** Their `submit_report` tools accepted a metadata citation on its document id alone, never comparing the cited value with the record and never applying 12.8's metadata-only rule, and agents 7-9 do not pass through `cite`. Each now calls `bioagents.agents.citation.verify_claim(claim, session, conn)` (12.4 steps 1-4: cited ids, verbatim quote, metadata value equals the DB column, every number in the statement appears in the claim's evidence) plus `metadata_only_reason`, with a connection from the agent's `conn_factory`. Agents 7-9 may therefore import `agents.citation` (verify_claim, metadata_only_reason only; not `check_support`, which is an LLM call).
- **Tool-backed statements are checked against the specific tool result they name**, never against all output pooled across a run: numbers as whole tokens, the entity (gene, transcript, seed family) named, the tier correct for the block quoted (statistics are `computational_prediction` with "predicted"/"computed" wording), and for agent 9's DE results the composition caveat present when the guard requires it.
- **Agent 7's quote exemption** applies only to a quoted label actually returned by a tool in this run.
- Banned-word stems (regulated, causing, pathogenicity, deleterious, disease-causing) are a known hardening item, deferred: a stem rule needs care around legitimate words such as "regulatory" and AlphaMissense's own field names.

### 16.14 The fifteen review findings are fixed; two things the owner should decide

All fifteen findings of the wave 6 review are fixed and the suite is green (7,894 tests, exit code 0). The four that mattered most:

- **The double-quote exemption is no longer blanket.** A quoted span in model-written text is exempt from the wording and number checks **only when that exact text occurs verbatim in a tool result recorded for this run**, or in an already-verified quote. Before, `the rows show it is "a potent, selective inhibitor with IC50 0.4 nM"` passed both guards: the banned words were inside quotes and the number was stripped with them. The unconditional exemption remains for code-generated statements, which is what it was built for.
- **A docking score is filed under a gene only when SIFTS ties the receptor to that gene's protein** (experimental), or the AFDB identifier is that accession (predicted). Everything else goes to `unfiled_scores` with the reason. The model picks the receptor, so this had to be decided by the mapping, not by the caller's intent.
- **The redocking control now runs in the box that is actually screened.** It previously built its own box around the crystal ligand, so a residues-origin box could pass a control it was never subjected to. Expect RMSD values to change and some setups that used to pass to refuse: that is the fix working.
- **A ranking word must state the position the screen actually gave.** The guard checked only that the compound had *some* rank; a compound ranked 4th of 10 could be reported as "ranked first of 10". Ordinal words and `N of M` digits are now parsed and must match the record, and a ranking word with no position is rejected. Superlatives ("came top", "scored best") are rejected outright — 16.0's allowed wording is "ranked Nth of M".

Also: the +/-0.051 number window is replaced by precision-aware matching (a number must equal a reported one or round to it at the precision written); agents 10 and 12 now require retrieval for **every** status, not only `not_found`; the screen's ledger is frozen before the report is built, so a timed-out thread's late write cannot enter a validated report; and the duplicate `_NUCLEIC` that silently dropped modified nucleotides is gone.

**Owner decision 1 — agent 11 cannot verify the gene/protein pair it is given.** `GeneIdentity` carries no UniProt accession, and agent 11's HTTP client is allow-listed to ChEMBL and PubChem, so it cannot reach HGNC or UniProt. A caller passing `("HGNC:620", "P37840")` would file SNCA bioactivity under APP. Every compound finding now carries `PAIR_NOT_VERIFIED_NOTE` saying the pair is the caller's and unverified — honest, but a label is not a guard. The real fix is to add `uniprot_ids` to `GeneIdentity` from the HGNC `fetch` response and pass an identity-capable client into `analyse_compound`. **Note that `entrez_id`, which 13.5 recorded as the fix for agent 5's GEO path, was never added either** — the same one-field change to the same file closes both.

**Owner decision 2 — the screen's time budget is now clamped, with a visible consequence.** `screen_total_budget_s` (36,000 s) exceeded the tool timeout (3,600 s) and the agent loop's wall clock (900 s), so a thousands-compound screen could never finish inside a run and everything was discarded at fifteen minutes. The budget is now clamped to the tool timeout minus two minutes (3,480 s) and agent 10 sets `max_wall_s = 7,200 s`. A large screen therefore stops on budget and reports partial counts rather than vanishing. If screens of the approved size are to run to completion, either `screen_total_budget_s` comes down or the tool timeout goes up; both are one line.

### 16.15 Both 16.14 decisions are closed, and the live run of 2026-11-04

**Gene/protein pairs are verified against both datasets** (`genomics/ids.py`). `GeneIdentity` gains `uniprot_ids` and `entrez_id`, both from the HGNC response `resolve_gene_identity` already fetches — no new source, no extra request. `verify_gene_protein_pair(http, hgnc_id, uniprot_id)` then checks **both directions**: HGNC must list that accession for that gene, and UniProt must name that gene, cross-reference that exact HGNC id, and be human. Agreement is `verified`; a disagreement is a refusal carrying both readings; an unreachable service is `unavailable`, which is not ok and is worded "we could not check", never "the pair is wrong". Agent 11 runs it before any finding and emits none unless the pair verifies — the guard lives in `findings_from_results`, so a caller who bypasses `analyse_compound` cannot evade it. Verified live 2026-11-04: MYH7/P12883 (myosin-7), APOE/P02649 and GBA1/P04062 all `verified`; APP paired with SNCA's P37840 refused with "HGNC says HGNC:620 is APP and lists P05067 … UniProt says P37840 (SYUA_HUMAN) is gene SNCA … cross-references HGNC:11138"; MYH7 paired with APOE's accession likewise refused.

`entrez_id` also closes 13.5: agent 5's `find_row`/`resolve_rows` now match an NCBI GeneID row, so the GEO counts path can map genes, brain markers and sex genes. A gene with no Entrez id stays `not_measured`, never "not expressed".

**Docking timeouts raised** (owner's decision): `SCREEN_TOOL_TIMEOUT_S` 3,600 -> 36,000 s, agent 10's wall clock 39,600 s, clamped budget 35,880 s. The ordering 35,880 < 36,000 < 39,600 is asserted and commented in both files, so a screen of the approved size can now finish inside a run.

**Live run against the real APIs, 2026-11-04.** What was proved and what was not:

- **Agent 5 identity, all seven starter genes, live HGNC:** every gene resolved, and GBA1 correctly reports that GTEx still calls it `GBA`.
- **Agent 6 against live UniProt and PDBe:** APOE 317 aa (seq v1), MAPT 758 aa (v5), GBA1 536 aa (v3), each with experimental and predicted structures found. **All three legacy-numbering traps were refused and all three correct forms accepted**: MAPT `P301L` -> mismatch, position 301 is F; GBA1 `N370S` -> mismatch (370 is F) while `N409S` passes; APOE `C112R` -> mismatch (112 is S) while `C130R` passes. This is the guard doing the job it exists for, on real data.
- **Agent 11 against live ChEMBL:** donepezil -> CHEMBL502, memantine -> CHEMBL807, both phase 4. On a real target, 300 rows / 239 compounds with **27 censored rows excluded** from a median of 6.05, binding rows only. APOE returns no ChEMBL target, reported as an empty list rather than an error.
- **Agent 12 against live Open Targets (release 26.09):** APOE returns **15,610 associations** — the indirect count, confirming the owner's rollup decision is in force (direct is 2,836). Every association carried its full breakdown. Worth recording: the top association for both APOE and TREM2 is acute myeloid leukemia at ~0.94, driven by `literature` 1.000 and `clinical` ~0.997. That is co-mention and trial text, not mechanism. A result reported without its breakdown would read as "APOE is a leading AML target", which is false. The breakdown requirement earned itself on the first real query.
- **The agent loop works against live Claude.** Agent 1 ran a real loop on `claude-haiku-5-5`: chose a PubMed query, called `preview_pubmed`, refined, called `pubmed_search`, and found 10 papers. Steps were logged with real durations against the run's own id.

**BLOCKED: the OpenAI account has no credits** (`credit_balance_exhausted`, HTTP 429). Embeddings therefore fail, which blocks ingestion and all retrieval, which blocks agents 1-4 end to end and any agentic layer that must retrieve. The pipeline's behaviour under that failure was correct and worth noting: it closed its run row, returned `status="error"` with "no verified answer was submitted", and produced **no answer at all** rather than answering from the model's own memory. Until the account is funded (or a local embedder is approved — still an open question in CLAUDE.md), no agent can complete an end-to-end agentic run.

### 15.13 Strict tools within the API's limits (owner's decision 2026-11-05; amends section 5 and section 7)

Live runs on 2026-11-04 showed agents 8 and 9 failing their first Claude call with HTTP 400 (agent 8: 32 optional parameters; agent 9: "compiled grammar is too large"). The API's limits, from https://platform.claude.com/docs/en/build-with-claude/structured-outputs (fetched 2026-11-04), are combined across all strict tools in one request: at most 20 strict tools, 24 optional parameters, 16 parameters using `anyOf` or type arrays, plus an unpublished compiled-grammar size limit and a 180 s compile timeout. Owner chose the documented counting rule:

- `ToolRegistry.specs()` sends a tool with `strict: true` only while the running totals stay within a margin of the limits: 20 tools, 22 optional, 14 union parameters, counted with `$ref`s expanded (the documented reading, conservative). Tools marked `critical=True` (each agent's `submit_report` / `submit_answer`) are placed first; the rest follow in registration order. Tools left out are sent non-strict and their names logged at INFO.
- **Rule 4 is unchanged**: every tool's arguments are validated by its pydantic model in code before the body runs, strict or not.
- A pure helper `strict_budget(specs)` reports per-tool and total counts; every agent's registry has a test asserting it fits. Because the grammar limit is unpublished, the coordinator verifies each agent's real registry against the live API (one minimal request per agent) after any change to its tools.
- Agents 8 and 9 also reduce optional and union parameters where a default exists (required field, default stated in the description).

## 17. Wave 5b: tissue and cell-type expression tied to variants (owner approved A-D on 2026-11-05)

Goal (owner, 2026-11-04): for a gene and its variants, show from RNA-seq and single-cell data plus the literature where in the body and in which cell types the gene is most expressed, which isoforms those tissues use, and which isoforms each variant hits. Built after 15.13 lands.

### 17.1 Piece 5.7 (A): combining SEA-AD per-cell-type datasets (amends 15.9; `singlecell/`)
Datasets may be combined in one analysis when all of these hold, checked in code: same `collection_id`; licence approved for that collection; every dataset is a subset of the same primary data (non-primary per-cell-type files); cell identifiers are disjoint across the files (verified from `obs` indexes, refusing on any overlap); donor identifiers come from the same donor namespace. Files are processed one at a time inside the 4 GB budget; composition needs only `obs`, so per-donor cell counts are extracted and the file may be evicted. Cell types whose file exceeds `sc_max_file_gb` are listed as **not covered**, and every fraction is labelled "of the covered cell types". Cross-cell-type expression: per donor, the gene's mean and fraction expressing per covered cell type; the ranking across cell types uses donor-level values (median across donors, n donors shown). The composition test of 15.6 then runs on the combined set.

### 17.2 Piece 5.8 (B): CELLxGENE Gene Expression across the body (`singlecell/expression_atlas.py`)
New data source (owner approved): `POST https://api.cellxgene.cziscience.com/wmg/v2/query` (verified live 2026-11-04: returns `expression_summary` per gene, tissue and cell type with mean `me`, fraction expressing `pc`, cell count `n`, plus `term_id_labels` and `snapshot_id`). Rules: human only; rank by fraction expressing with a minimum-cell floor (`Settings.atlas_min_cells`, default 200), never by mean alone (single-cell means are noisy); collapse ontology parent terms so "leukocyte" does not repeat "macrophage" (use the non-rollup query if available, verify); record `snapshot_id`; verify the units of `me` from the API or docs before labelling them; licence: per-dataset licences aggregated by CZI, recorded as found, `commercial_use_ok=False` until verified. Tier `database` (aggregated public data), worded descriptively ("expressed in X% of cells in ..."), never "functions in".

### 17.3 Piece 5.9 (C): agent 8 tissue ranking and variant-to-isoform mapping (`transcripts/`, may also import `variants.normalise`, `variants.vep`, `genomics.gtex`)
- `tissue_expression_ranking(gene)`: GTEx gene-level median TPM across all tissues, ranked, with the dominant isoform per tissue from 15.4's isoform usage; labelled healthy post-mortem donors, descriptive.
- `map_variant_to_isoforms(variant)`: normalise with agent 7's two-service normaliser (disagree refused), fetch VEP consequences on **all** transcripts of the gene, and report per isoform: hit or not, consequence, exon or UTR position; joined with GTEx isoform usage to say which tissues mainly use the isoforms the variant hits. Wording: "falls in", "is predicted to change", never "causes".
- Both added to agent 8's registry (within the 15.13 budget).

### 17.4 Piece 5.10 (D): gene profile run (`agents/gene_profile.py`)
`build_gene_profile(gene, variants, ...)` chains, in code: 17.2 (cell types across the body), 17.3 (tissues and isoforms; each variant mapped to isoforms), agent 7 per variant (evidence summary), and agent 9 on SEA-AD brain cell types when requested. It assembles a `GeneProfile` in code from tool results (each item keeps its tier, licence and provenance), then one narrative step uses the existing guarded `submit_report` pattern: every sentence cites a tool result or a retrieved chunk, numbers checked against the named result, literature claims through `verify_claim`. Findings: only database-tier facts, via the curator, as before.

## 18. Wave 7: agents 13, 14, 16, agent 15's guard layer, the local embedder, and the agent 5/6 agentic layers

Sources: `research/04-targets-pathways-trials-patents.md` (agents 13, 14, 16), `research/03-chemistry-docking-safety.md` (agent 15).

**Owner approvals, 2026-11-05.** Reactome, STRING and ClinicalTrials.gov API v2, **API-only**. KEGG excluded entirely (its REST terms restrict the API to academic users, and our commercial status is undecided). No AACT download. No g:Profiler (terms unread). WHO ICTRP and the EU registers are never fetched automatically (ICTRP forbids commercial use). Local open-source embedder approved: **BAAI/bge-large-en-v1.5** (MIT, 1024 dims), replacing OpenAI `text-embedding-3-large`.

**Verified live 2026-11-05 from this machine:**
- Reactome ContentService `/data/database/version` → `98`; `/data/mapping/UniProt/P05067/pathways?species=9606` → pathway list with `stId` and `stIdVersion` (e.g. `R-HSA-114608.5`).
- STRING `/api/json/version` → `{"string_version": "12.5", "stable_address": "https://version-12-5.string-db.org"}`. A version-pinned `/network` call for LRRK2 + SNCA returned `score 0.986` with `escore 0.802`, `tscore 0.93`, and `nscore`/`fscore`/`pscore`/`dscore` all `0`.
- ClinicalTrials.gov `/api/v2/version` → `apiVersion 2.0.5`, `dataTimestamp 2026-11-04T10:00:04`. `query.cond=Alzheimer Disease` → `totalCount 4336`, with a `nextPageToken`.
- AutoDock Vina **1.2.7** installed at `~/bin/vina-1.2.7/vina` (official forlilab `vina_1.2.7_mac_aarch64`, Mach-O arm64, sha256 `823c2bba…23f1`); `vina --version` prints `AutoDock Vina v1.2.7`. `VINA_BINARY` is set in `.env`. **The release repo moved from `ccsb-scripps/AutoDock-Vina` to `forlilab/AutoDock-Vina`** — update any doc that still says otherwise.
- torch 2.15.0 and sentence-transformers 6.2.0 installed in `.venv`.

Rounds: **Round 1** = pieces 7.1, 7.2, 7.6, 7.10, 7.11, 7.12 (data layers, guards, embedder; independent). **Round 2** = 7.3, 7.4, 7.7, 7.8 (enrichment, registries). **Round 3** = 7.5, 7.9, 7.13, 7.14 (agentic layers).

### 18.0 Shared rules for all of wave 7 (binding)

- **A pathway membership is not a mechanism.** "Reactome v98 lists APP in `R-HSA-114608` (Platelet degranulation)" is allowed. "APP drives platelet degranulation", "acts through", "is responsible for" are not. Membership is tier `database`; enrichment output is `computational_prediction`.
- **A STRING combined score is not a probability of physical binding**, and it is not evidence of a direct interaction. Every edge is reported with its channel scores (`nscore` neighbourhood, `fscore` fusion, `pscore` co-occurrence, `ascore` co-expression, `escore` experiments, `dscore` databases, `tscore` text mining). An edge whose score is carried mainly by `tscore` is labelled **text-mining driven**, because text mining measures co-mention in papers, not biology — the same failure the wave 6 Open Targets breakdown rule exists to stop. Default `required_score` is 700. Tier `database` for the edge record.
- **A registry record is not a result.** ClinicalTrials.gov holds what sponsors entered. Never "the drug failed", "was ineffective", "was safe", or "the trial succeeded". A terminated or withdrawn trial is reported as "registry status TERMINATED; `whyStopped` text as recorded". Uninformative `whyStopped` (e.g. "Sponsor Decision") classifies as `unclear` and never as a failure. Tier `database` for fields, `computational_prediction` for any class we assign.
- **Coverage is stated, always.** Every trials answer carries `dataTimestamp` and the fact that not all trials are registered and results are often missing. Every pathway answer carries the Reactome release and STRING version. Every patent answer carries the 18-month publication lag and "not exhaustive".
- **Never mix STRING versions.** Open Targets release 26.09 is built on STRING 12.0; live STRING is 12.5. Edges from the two are never combined in one network, and every edge records the version it came from. All STRING calls use the **version-pinned host** `https://version-12-5.string-db.org`, not `string-db.org`, so a silent upstream version bump cannot change results under us.
- **Identifier resolution comes first.** Gene symbols go through `genomics.ids.resolve_gene_identity`; STRING ids via `/get_string_ids`. If more than 10% of a submitted list fails to map, the tool refuses and names the unmapped items rather than analysing a silently shrunken list.
- **Rate limits are obeyed in code, not by convention.** STRING: one request per second, `caller_identity=bioagents_research` on every call, API used for occasional access only (no bulk loops). Reactome: no published limit, so one request per second and cached. ClinicalTrials.gov: one request per second with backoff; the official limit is unconfirmed, so we stay far below the third-party figure of ~50/min.
- Licences: Reactome data **CC0** (`commercial_use_ok=True`); STRING data **CC BY 4.0** (True, attribution required); ClinicalTrials.gov **US government data** (True); SureChEMBL **CC BY 4.0** (True); bge-large-en-v1.5 **MIT** (True).
- Every tool result carries `evidence_tier`, `licence`, `commercial_use_ok`, source version and retrieval timestamp, as in 15.0 and 16.0.

### 18.1 Piece 7.1: `pathways/reactome.py` (agent 13 data layer)

`reactome_version(http) -> str` (cached per run). `pathways_for_uniprot(http, accession, *, species=9606) -> list[Pathway]` where `Pathway` carries `st_id`, `st_id_version`, `display_name`, `is_in_disease`, `is_inferred`, `release_date`, `species_name`. Drop nothing silently: `is_inferred` pathways are kept and **flagged**, because an electronically inferred event is weaker evidence than a curated one. `pathway_detail(http, st_id)` for the event hierarchy. All results tier `database`, licence CC0, carrying `reactome_release`.

Guards: accession validated against the UniProt accession pattern; `species` fixed to 9606 (human only, CLAUDE.md scope); an empty list is **`not_found`, never an error** — "Reactome v98 lists no pathway for this protein" is a real answer, and the absence/failure inversion of wave 6 must not reappear. An HTTP failure is an error and says so.

### 18.2 Piece 7.2: `pathways/string.py` (agent 13 data layer)

`string_version(http) -> StringVersion` (`string_version`, `stable_address`). `resolve_string_ids(http, symbols) -> IdMapping` via `/get_string_ids`, recording every input that did not map. `interaction_partners(http, string_ids, *, required_score=700, limit=20) -> list[Edge]`. `network(http, string_ids, *, required_score=700) -> list[Edge]`.

`Edge` carries both `preferredName`s, both `stringId`s, `score`, every channel score, `string_version`, and a computed `dominant_channel` plus `text_mining_driven: bool` (true when `tscore` is the largest channel, or when `tscore >= 0.7` and `escore + dscore < 0.4`). A caller cannot get an edge without the channels: there is no accessor that returns `score` alone.

Guards: `required_score` validated to 0–1000; `limit` ≤ 50; one request per second enforced in the client; `caller_identity` always sent; the version-pinned host always used. `experiments_only(edges)` returns the subset with `escore > 0`, for the owner's "experiments-only view".

### 18.3 Piece 7.3: `pathways/enrich.py` (agent 13, after 7.1/7.2)

`reactome_overrepresentation(http, symbols, *, background=None) -> Enrichment` via `POST https://reactome.org/AnalysisService/identifiers/projection` with a `text/plain` newline-separated list. Keeps the returned `token` in provenance (it is how a human re-opens the analysis on Reactome's site). Reports per pathway: name, `stId`, `pValue`, `fdr`, `entities.found`, `entities.total`.

`string_enrichment(http, string_ids, *, background=None)` via STRING `/enrichment`, with a **source allow-list** so KEGG can never arrive: permitted categories are `Process`, `Function`, `Component`, `RCTM` (Reactome), `WikiPathways`; anything else is dropped and named in a caveat. A test asserts no code path requests or returns a `KEGG` category.

Guards, all tested: minimum list size 3; lists under 10 genes carry a "too small to be reliable" caveat; **FDR is always reported next to p**, and a pathway is never called enriched on a raw p-value; when a caller supplies a gene list derived from agent 5's statistics, a `background` is **required** (analysing a differential-expression list against the whole genome inflates everything); results sorted by FDR ascending, truncated to the budget. Tier `computational_prediction`. Wording: "enriched in this gene list (FDR 0.003)", never "drives" or "is dysregulated in".

### 18.4 Piece 7.4: `pathways/tools.py`

Registers, with validated pydantic input models and `additionalProperties: false`: `reactome_pathways_for_gene`, `string_resolve`, `string_neighbours`, `reactome_overrepresentation`, `string_enrichment`, `network_metrics`. `network_metrics(edges)` computes degree, weighted degree and local clustering **in our own code over the edge list** — no new dependency — and labels the result `computational_prediction` with the caveat that STRING has hub and literature bias, so a high degree may reflect how well studied a gene is rather than its biology.

Each tool's output stays inside the per-tool budget of 15.13 and the registry's strict-tool limits.

### 18.5 Piece 7.5: `agents/pathway_analyst.py` (agent 13 agentic layer)

Same shape as agents 7–12: `claude-haiku-5-5` loop, max steps, per-call timeout, retries, `submit_report` as the single critical strict tool, `vector_search` + `get_chunk` + `dossier_lookup` for RAG, step logging of every call. RAG before (known roles of the gene) and after (papers supporting or contradicting the top pathways). The report separates, in distinct sentences, what a database lists from what papers report. Findings written back: **only `database`-tier pathway memberships**, through the curator; enrichment results are returned but never written to the dossier. Every claim's numbers are checked against a recorded tool result; the double-quote exemption follows the wave 6 fix — a quoted span is exempt only if it is verbatim in a recorded tool result or a verified quote.

### 18.6 Piece 7.6: `trials/ctgov.py` (agent 14 data layer)

`ct_data_version(http) -> CtVersion` (`api_version`, `data_timestamp`). `search_studies(http, *, condition, intervention=None, status=None, phase=None, max_studies=1000) -> StudyPage` using `fields=` to keep payloads small and `pageToken` to page. `get_study(http, nct_id) -> Study`.

Guards, all tested: `nct_id` matches `NCT\d{8}`; **abbreviations are refused as condition input** — `ALS`, `PD`, `HD`, `AD`, `MS` and friends are rejected with a message naming the full term to use, because `query.cond=ALS` is ambiguous and silently returns the wrong disease; `status` and `phase` are validated against the live `/studies/enums` values, never a hand-written list; `phase` is read only from the structured field, never parsed from the title; `max_studies` ≤ 1000; one request per second with backoff; the query actually sent and the `totalCount` are both recorded in provenance so a human can see what was asked.

### 18.7 Piece 7.7: `trials/landscape.py` (agent 14, after 7.6)

`landscape_counts(studies) -> Landscape`: counts by phase, by status, by sponsor class, plus `n_with_results`, `percent_with_results`, `n_unknown_status`, and de-duplication by secondary IDs. `stop_reasons(studies) -> list[StopReason]`: the raw `whyStopped` text (tier `database`) with a class of `unclear` | `administrative` | `recruitment` | `safety_signal_recorded` | `efficacy_readout_recorded` assigned by rule, not by the model, in v1; tier `computational_prediction`, and `unclear` is the default. A class is never rendered as "the trial failed".

Caveats attached to every `Landscape`: `dataTimestamp`; enrolment may be estimated rather than actual; roughly 9.4% of records carried "unknown" status in the 2018 analysis; results are often absent; not all trials are registered. `percent_with_results` is computed over completed trials only, with the denominator stated — the wave 6 denominator bug (a count reported before its list was trimmed) must not recur.

### 18.8 Piece 7.8: `trials/tools.py`

Registers `ct_data_version`, `ct_search_studies`, `ct_get_study`, `ct_landscape_counts`, `ct_stop_reasons`, `ct_primary_endpoints`. `ct_primary_endpoints` extracts the structured outcome-measure fields only; it does not summarise them with the model in v1.

### 18.9 Piece 7.9: `agents/trials_analyst.py` (agent 14 agentic layer)

As 18.5. RAG before (dossier and papers for drug synonyms and codes — the API does not know them) and after (publications explaining a stop or a readout). The report cites NCT IDs and the `dataTimestamp`. No finding is written to the dossier from registry text in v1: trial records are not gene facts. A wording guard rejects any generated sentence containing "failed", "ineffective", "proved", "was safe", "worked" about a trial.

### 18.10 Piece 7.10: `safety/guards.py` (agent 15's guard layer **only**) — **CUT 2026-11-06, see 18.36**

Agent 15's predictive tools are **not built in this wave** (see 18.15). What is built now is the defensive layer, because it has to exist before any safety-adjacent code does, and because Track B's reward design depends on it:

- `assert_no_safety_reassurance(text)`: rejects any generated sentence asserting a compound is safe, non-toxic, harmless, well tolerated or "no safety concerns". Mirrors `docking.models.assert_no_overclaim`.
- `SAFETY_FOOTER`: the fixed string "The absence of a flag is not evidence of safety. These are triage signals for a toxicologist, not a safety assessment." Code refuses to emit a safety summary without it.
- `TOX_ENDPOINT_ALLOWLIST`: the permitted endpoint ids. Any endpoint outside it is refused at the validation layer, so the model cannot request one. **No acute-lethality (LD50-type) endpoint is in the list, and no code path may add one.**
- `check_reward_signs(config)`: fails if any toxicity or off-target term in a Track B reward configuration carries a positive (rewarding) sign. A unit test asserts this fails on a config that rewards toxicity — the Urbina 2022 inversion, made impossible rather than discouraged.
- `assert_no_descending_toxicity_sort(...)`: a sort helper that refuses a descending order on any toxicity field; `safety_summary`-shaped output sorts risk ascending and truncates.

No network calls, no model calls, pure functions, fully tested.

### 18.11 Piece 7.11: `patents/disclaimer.py` (agent 16's guard layer **only**) — **CUT 2026-11-06, see 18.36**

- `IP_DISCLAIMER`: the fixed text from `research/04`, emitted by code on every patent answer, never written by the model.
- `assert_no_legal_advice(text)`: rejects "free to operate", "freedom to operate", "does not infringe", "infringes", "is invalid", "is patentable", "clear of", and any claim about claim scope or validity. Allowed wording is "topical overlap".
- `coverage_statement(retrieved_at, sources)`: states the 18-month publication lag (verified for the US at MPEP 1120), that unpublished applications are missing, and that the search is not exhaustive.

Agent 16's **data layer is blocked on the owner** (18.15).

### 18.12 Piece 7.12: `retrieval/local_embedder.py` + `db/migrations/0005_embedding_dim.sql`

`LocalEmbedder` implements the existing `Embedder` protocol: `dim = 1024`, `embed(texts) -> list[list[float]]`, backed by `sentence_transformers.SentenceTransformer("BAAI/bge-large-en-v1.5")` loaded **once** per process and reused. Vectors are L2-normalised (`normalize_embeddings=True`) so cosine and inner product agree. The same `_check_texts` validation as `OpenAIEmbedder` (no empty list, no non-string, no blank string). Batched with a configurable batch size; CPU device explicit; no network access once the model is cached, and the model is **never downloaded inside a tool call** — absence raises a clear error telling the owner to warm the cache.

**bge asymmetry matters:** bge retrieval models expect a query instruction prefix on the *query* side and none on the document side. `embed_documents(texts)` and `embed_query(text)` are therefore distinct, with the query prefix `"Represent this sentence for searching relevant passages: "` applied only to queries. Mixing them silently degrades retrieval, so a test asserts the two paths produce different vectors for the same text.

**The context window shrinks by 16x, and this is the dangerous part.** `text-embedding-3-large` accepts 8,191 tokens; bge-large-en-v1.5 has `max_seq_length` **512** (verified on the installed model, 2026-11-05). A chunk sized for OpenAI is **silently truncated** by sentence-transformers — no error, no warning, just a vector for the first 512 tokens while the rest of the chunk is stored and cited as if it were embedded. That would make retrieval quietly wrong in a way no test of ours currently catches. Therefore: `LocalEmbedder` counts tokens with the model's own tokenizer and **refuses** any text that would be truncated, naming the chunk and its token count, rather than embedding a prefix. The chunker's maximum chunk size is re-derived from `embedder.max_tokens` instead of being a constant, and a test asserts that a chunk over the limit raises rather than returning a vector. Chunking strategy is still an open item in CLAUDE.md; this piece makes the limit explicit rather than settling it.

`EMBEDDING_DIM` becomes configurable, defaulting to 1024. Migration `0005` changes `chunks.embedding` to `vector(1024)` and rebuilds the index. Because a stored vector cannot be re-projected, the migration **refuses to run if any row already holds an embedding** and tells the owner to re-embed instead; the re-embed path is a documented command, not a silent truncation. `Settings.embedder` selects `local` (default) or `openai`.

### 18.13 Piece 7.13: `agents/genomic_analyst.py` (agent 5's agentic layer)

Agent 5 has had tools and no loop since wave 4. Same shape as 18.5, on `claude-haiku-5-5` with `claude-opus-5-5` for the statistics-method choice (CLAUDE.md model routing). It must honour the existing guards rather than re-implement them: gene identity through `genomics.ids`, the case/control group proposal confirmed before statistics run (the owner's standing proposal: the LLM may propose groups from messy GEO metadata **with a confirmation step**), the dataset-count denominator fix of wave 6, and `entrez_id` now available from HGNC for GEO lookups. Findings: expression results through the curator, tier `database` for the source data and `computational_prediction` for our statistics — our own statistics are returned but, per CLAUDE.md, not written back for agents 8/9; agent 5's expression results **are** a listed dossier finding type, so they are written with their tier.

### 18.14 Piece 7.14: `agents/structure_validator.py` (agent 6's agentic layer)

Agent 6 likewise. The loop must not be able to route around the residue-numbering guard: `check_residue_numbering` runs in code before any distance is measured, and a mismatch **stops the run** (this is the guard that caught MAPT P301, GBA1 N370 and APOE C112 against live UniProt on 2026-11-05). Every measured distance is reported next to its confidence (pLDDT/PAE/ipTM). Wording is "consistent with" or "inconsistent with" the paper, never "proves" or "validated". Structure source priority: experimental PDB, then AlphaFold DB, then prediction. Results tier `computational_prediction`. A predicted wild-type vs mutant difference is **never** used as evidence of a mutation's effect (CLAUDE.md).

### 18.15 Held pending the owner (not built in wave 7)

1. **Agent 15's predictive tools.** `predict_herg`, `predict_tox_panel`, `antitarget_similarity` need (a) an anti-target panel approved by a medicinal chemist or pharmacologist — `research/03` Q-S5, which is not mine to decide, (b) the owner's decision on who curates the controlled-chemical screen list and the agreement that it stays out of the public repo (Q-S4), and (c) a decision on a human sign-off gate for generative runs (Q-S2). ADMET-AI would also be a new dependency. The guard layer in 7.10 lands now so these cannot be added later without it.
2. **Agent 16's data layer.** EPO OPS needs an OAuth consumer key registered by the owner personally, accepting the EPO terms; USPTO ODP needs a USPTO.gov account with ID.me identity verification. **I cannot create either account** — they require the owner's identity. SureChEMBL bulk Parquet is CC BY 4.0 and open, but its size is unverified, so the download needs approval. Until then agent 16 has guards and no data.
3. **Repository licence** (Q-S3), which decides whether CC BY-SA data and any GPL tool are usable at all, and whether `commercial_use_ok` gating is theoretical or real.
4. **Stale worktrees.** `.claude/worktrees/` holds ~70 finished agent checkouts. Removing them is a destructive action, so it waits for the owner's word (CLAUDE.md rule 9).

### 17.5 As built for 5.7 / 5.8, and two rules from the live runs (coordinator, 2026-11-05)

- **CELLxGENE Gene Expression facts, verified by the builder:** `n` = cells with a non-zero value; `me` = mean ln(CPTT+1) among expressing cells only; only primary cells, cells with < 500 genes removed. `is_rollup: false` returns HTTP 500 (4/4 tries), so ontology duplicates are removed in code. The API's `pc` is inflated for rolled-up parent terms (denominator smaller than the label's `total_count`; 1,163 of 2,501 TREM2 rows), so `frac_expressing = n / n_cells` is computed in code, `api_pc` shown beside it with `denominator_mismatch`, and ranking uses the lower of the two. Floor `ATLAS_MIN_CELLS = 200` applies to expressing cells. Terms of Use (effective 2026-01-01) state no licence for aggregated values: `commercial_use_ok=False`.
- **Combining (17.1) as built:** 2-8 datasets, same collection, approved licence, all non-primary, identical tissue labels, cell ids disjoint (hashed, checked before the matrix is read), each file sharing at least 50% of its donors with the others.
- **Literature unavailable (agents 8 and 9).** When `vector_search` was attempted and every attempt raised an `LLMError` (an infrastructure failure, e.g. exhausted embedding credits), `submit_report` may carry status `ok` or `not_found` with `literature_status: "unavailable"`, the error type recorded, and no literature claims; all other checks still apply. If `vector_search` was never attempted, the original rule holds.
- **Rounded numbers.** A number in a statement matches a result value when it equals that value rounded (half-up or half-even) to the statement's own decimal places, with the same sign, within the one named result (provenance excluded). "95" matches 95.0; "0.2936" matches 0.29358; "1.3" does not match -1.25.
- Module constants to move into `Settings` later: `ATLAS_MIN_CELLS`, `ATLAS_MAX_TOP_N`, `ATLAS_MAX_FILTER_CALLS`, `MAX_COMBINE_DATASETS`, `MAX_COMBINE_GENES`, `DONOR_NAMESPACE_MIN_SHARED`.

### 18.16 Agent 10 proved against the real Vina binary (2026-11-05)

The first time AutoDock Vina has run in this project. Nothing below is a fixture.

Target: **PDB 1EVE**, *Torpedo californica* acetylcholinesterase with donepezil (residue `E20`) bound — chosen because the crystal pose is known, so the run is a control rather than a smoke test.

- `candidate_ligands` read the mmCIF and found `E20` with 28 heavy atoms, plus four `NAG` glycans, so the real ligand is distinguished from sugars without being told which to pick.
- `prepare_receptor_detailed` wrote 4,254 receptor atoms and raised, unprompted, the right caveat: *"This receptor file carries no hydrogens, so hydroxyl and amide groups are typed as acceptors only and the hydrogen-bond term of the scoring function is incomplete. Scores from this receptor may be compared with each other and with nothing else."*
- `box_from_ligand` built the box on the ligand actually in the file: centre (2.02, 63.30, 67.06), size (14.91, 19.30, 19.73), `reference` naming chain A residue 2001 and the number of copies — never a guessed centre.
- **`redock_control` returned a heavy-atom RMSD of 0.73 Å to the crystal pose** against a threshold of 2.0 Å: **PASS**. The receptor preparation, the PDBQT writer, the box and the search can jointly reproduce a pose known to be right, which is the precondition for any score in this box meaning anything.
- Docking donepezil **from SMILES** (not from the crystal coordinates) gave InChIKey `ADEBPBSSDYVVLD-UHFFFAOYSA-N` and a best score of **-10.591 kcal/mol** over 9 poses, at exhaustiveness 16, seed 42.
- The wording guard produced the contract's language unprompted: "Scores -10.6 kcal/mol … with no ranking yet because it is the only compound scored in this box … not an affinity, not a prediction of biological activity …".

Two honest limits: the redock control was run at exhaustiveness 16 on one target, so it calibrates nothing about other receptors, and `Settings.redock_rmsd_max_a` (2.0 Å) remains an uncalibrated threshold — it is the conventional figure, not one measured on our setup. A thousand-compound screen has still never been run.

### 17.6 Rounded numbers, tightened (coordinator, after the 5.7/5.8 tests, 2026-11-05; amends 17.5)

Under 17.5 a whole number matched any value within +-0.5, so "detected in 0 cells" passed against a fraction of 0.42 and "1" matched 1.25. New rule for agents 8 and 9 (and anything reusing their check): a whole number in a statement matches only a result value equal to it (95 == 95.0); a decimal number matches a value that rounds to it at the statement's own decimal places only when the statement number has at least two significant digits ("0.29" matches 0.29358, "0.3" does not; "510.8" matches 510.81; "0.13" matches 0.1347). Sign, whole-token matching, per-target / per-record scope and provenance exclusion are unchanged.

### 18.17 Amendments from round 1, and piece 7.15

**Amendments.** All found by building, and all recorded so a reader is not misled by the spec above:

1. **18.2's file is `pathways/string_db.py`, not `pathways/string.py`** — `string.py` shadows the standard library.
2. **Reactome signals absence with HTTP 404**, carrying its own `{"reason": "NOT_FOUND", "messages": [...]}` body, not with an empty 200 array. The shared HTTP client maps every 4xx to an error, so a literal reading of 18.1 would have shipped exactly the absence/failure inversion 18.1 warns about. The client distinguishes Reactome's NOT_FOUND from a genuine failure, and a wrong path (which answers Spring's error body) still raises.
3. **`FTO` is not a banned token in 18.11's linter.** FTO is a human gene (HGNC:24678, the obesity-associated alpha-ketoglutarate-dependent dioxygenase), inside this project's chronic-disease scope, and agent 16's answers are *about* genes: banning the bare token refused correct output such as "two records show topical overlap with FTO". Only its legal uses are banned (`FTO analysis`, `an FTO`, `FTO opinion`, …). Tests cover both sides.
4. **`coverage_statement` raises on an empty source list, and requires a timezone-aware `retrieved_at`.** Both follow from 18.0 ("coverage is stated, always"; "retrieval timestamp"): a coverage paragraph naming no source states coverage that does not exist, and a naive timestamp in an output read months later is ambiguous.
5. **`get_study` returns `Study | None`** and `search_studies` returns rows plus provenance as one object, so "the exact query sent and the `totalCount`" cannot be separated from the rows. `/studies/{nct}` is not used: it answers HTTP 404 with a plain-text body for an unknown id, indistinguishable from a failure, so `filter.ids` is used instead, which answers 200 with `totalCount` 0.
6. **A STRING `network` call needs at least two resolved ids.** Verified live: given one identifier STRING adds ten interactors of its own (27 edges over 11 nodes for LRRK2), so a single-id "network" is a different question from the one asked. `interaction_partners` is the single-protein path.
7. **Open, deliberately not changed:** 18.11's linter also bans bare `validity` and `(is|are|was|were) valid`, which will refuse innocent prose ("the external validity of the dataset", "the accession is valid"). The phrases are named in 18.11, so narrowing them is the owner's call, not a build-time one. Same for `reads on`, `within the scope`, `is claimed`, `anticipated by` and `clear of`.
8. **Agent 15's Tox21 ids**: `research/03` names only `tox21_nr_ar` and `tox21_sr_are` before an ellipsis, so the allow-list holds exactly those two and refuses the other standard assays by name. The full set needs the owner, with agent 15's other held items (18.15).

### 18.18 Piece 7.15: make the chunker respect the embedder's limit, and wire the selector

Two gaps round 1 left open, both of which make the local embedder useless or dangerous until closed:

- **`Settings.embedder` is inert.** No call site reads it: `ingest/__main__.py` and `agents/pipeline.py` still construct `OpenAIEmbedder` directly, so the default `local` means nothing. Both must select the embedder from `Settings`.
- **The chunker still produces chunks bge would refuse.** `ingest/chunker.py` defaults to `target_words=300, max_words=400` with `_TOKENS_PER_WORD = 1.3`. Measured with the real tokenizer on real biomedical prose: **300 words is 512 tokens (exactly the limit) and 400 words is 682**. The true ratio for this vocabulary is about **1.7**, not 1.3. So after 18.12 an ingest run starts raising on ordinary chunks. The maximum must be derived by **calling `embedder.count_tokens`**, not from a words-per-token constant, and the chunker must split to fit rather than emit a chunk the embedder will refuse. A words-per-token estimate may be used to choose a first split, never to decide the result.

Neither is a behaviour change to the embedder: 18.12's refusal stays, and this piece makes the producer respect it.

### 18.19 Agents 10-12 were sending `submit_report` non-strict (found by the other session, 2026-11-05)

Reported by the peer session from contract 15.13 and confirmed here by probing the actual requests: in **all three** of agents 10, 11 and 12, `submit_report` was the *only* non-strict tool in the request.

The mechanism: `ToolRegistry.specs()` considers `critical` tools first and downgrades whatever no longer fits the strict-tool limits. Agents 1, 2, 7, 8 and 9 mark their submit tool `critical=True`; agents 10-12 never did, so the submit tool lost the budget race every time. The result was that the one tool that runs the citation guard, checks that cited ids were retrieved, verifies quotes and decides what may be reported was the one tool whose schema the API did not enforce.

Measured before the fix: agent 10, 12 tools, `submit_report strict=False`; agent 11, 10 tools, same; agent 12, 9 tools, same. After adding `critical=True` to each factory: `submit_report strict=True` in all three, with `dossier_lookup` plus one other non-critical tool downgraded instead, which is what 15.13 intends — arguments are validated in `execute` either way (rule 4).

**Why the tests missed it:** `tests/tools/test_strict_budget.py` is the canonical place for this check -- it drives each agent's real registry and asserts its submit tool strict by name -- but it covers agents 1, 2, 7, 8 and 9 only. **Wave 6 never added agents 10-12 to it.** That omission is the whole story, and the file now covers them (verified non-vacuous: removing `critical=True` again makes it fail). Separately, `tests/agents/wave6_fakes.py` asserted only `strict_budget(list(request.tools)).fits`, which is true whether or not the critical tool is the one downgraded. The shared fake now asserts `submit_report` is strict by name. A budget assertion cannot catch a priority bug, and that is the general lesson: assert the property you care about, not an aggregate that happens to hold.

### 18.20 The 512-token wall is not the only way a chunk can vanish (found 2026-11-05)

Found while building 7.15, and it amends 18.12: bge's WordPiece tokenizer discards any unbroken run longer than its `max_input_chars_per_word` (100 for this model) as a single `[UNK]`.

Measured on the installed model: a **4,800-character** run counts as **3 tokens** (`[CLS] [UNK] [SEP]`), passes every length check, and embeds without complaint. Worse, **two different 4,800-character runs embed to vectors with cosine 1.0000**, because both reduce to the same three tokens. The chunk would be stored, indexed and cited as though embedded while the model never saw a character of it — the same silent loss as truncation, arriving by a different door, and invisible to a token-count guard because the count is *small*.

`LocalEmbedder` therefore refuses any whitespace-separated run over 80 characters that the tokenizer maps onto an unknown token, on both the document and the query path, naming the run and saying that its content is lost rather than merely too long. Detection asks the tokenizer rather than reading a private attribute, so it survives a tokenizer change.

Two notes for anyone touching this guard:
- The first version checked for a run tokenizing to **exactly one** unknown token, and missed `"<4,800 chars>?"` — WordPiece splits the trailing punctuation off, giving `[UNK]` plus `"?"`, two tokens, with the whole payload still lost. The check is for *any* unknown token in a long run.
- It must not refuse real text. Verified passing: ordinary prose, a 100-character word made of real sub-words (`immunohistochemistry` x5, 32 tokens), a SMILES string (`CC(=O)Oc1ccccc1C(=O)O`) and an identifier list (`ENSG00000130203 / HGNC:613 / P02649`). Verified refused: a bare 4,800-character run, the same run with trailing punctuation, one in brackets, a 200-character run, and an over-long query.

The chunker (7.15) raises on a single word over the *token* limit, which this case never reaches, so the guard has to live in the embedder.

### 18.21 Two wording-guard defects in piece 7.6, and a warning for piece 7.9

Both found by the test-writer, both fixed, both the same shape as 18.17 item 3 (the gene `FTO`): a guard that is either too narrow to stop the thing it exists for, or wide enough to refuse correct output.

1. **`efficacy` was not banned**, only `efficacious` and `effective`. So the real azeliragon `whyStopped` text — "Not due to safety but due to a lack of efficacy at the 5 mg azeliragon dose." — was sayable **in our own voice, unquoted**, which is exactly the registry-readout-as-our-conclusion that 18.0 forbids. `efficac(y|ies)` is now in the pattern. The enum id `efficacy_readout_recorded` of 18.7 is unaffected: an identifier is not a statement.
2. **`coverage_statement` raised on "Heart Failure".** `check_condition` accepts it (correctly — a chronic disease in scope), the search succeeds, and then the **mandatory** coverage sentence raised because "Failure" matches the `fail` stem. So a legitimate query produced no coverage at all, breaking 18.0's "coverage is stated, always". The echoed query values are now quoted, marking them as values we repeat rather than words we assert; the sentence already attributes them to ClinicalTrials.gov. The same applies to Renal, Respiratory and Liver Failure. Note `banned_words("Heart Failure")` still reports `failure` by design — the fix belongs at the point where the name is echoed as a value, not in the stem list.

**Warning for piece 7.9 (agent 14's agentic layer): do not reuse `checked_statement` unchanged on model-written text.** Its quote exemption is unconditional — once a sentence mentions ClinicalTrials.gov, *any* double-quoted span is exempt, so `ClinicalTrials.gov record NCT1: the drug "was ineffective".` passes. That is acceptable for **code-generated** statements, where 16.14 keeps the unconditional exemption and the real invariant is tested instead (every quoted span a helper emits comes from the record). It is **not** acceptable for sentences a model wrote: there the 16.14 rule applies, and a span is exempt only if it is verbatim in a recorded tool result or a verified quote. This is the wave 6 double-quote defect; 7.9 must not reintroduce it.

### 17.7 Legacy protein names use a documented frame table (owner's decision 2026-11-05)

Live: "P301L" for MAPT is ambiguous under the exact isoform rule (two UniProt isoforms carry P301: P10636-8 = 2N4R, mapping to MANE P693, and P10636-5, mapping to P724), and GBA1 "N370S" / APOE "C112R" use mature-protein numbering. Owner chose a documented frame table: `variants/legacy_frames.py` holds, per gene (HGNC id), the literature's established numbering frame with its source, e.g. MAPT -> isoform P10636-8 (2N4R tau); GBA1 -> mature protein, offset +39 (signal peptide 1-39; N370S = N409S); APOE -> mature protein, offset +18 (C112R = C130R). The agent applies the gene's frame only when the name does not pass on canonical, states the convention used in a structured field and the statement, and still runs the exact checks: the residue must match in that frame, and the position must map to the MANE protein by the exact unique +-15 window (or by the stated offset for mature-protein frames, then verified against the sequence). Genes not in the table keep the 17.x exact-isoform rule and refuse when ambiguous. Every table entry cites a source the coordinator verified; adding an entry is a contract change.

The gene profile's narrative runs retrieval (vector search) and the read-only dossier lookup in code before its loop, and the model reads them through `get_profile_section`; this satisfies CLAUDE.md's "every agent gets vector_tool and a dossier lookup" for this orchestrating run (recorded after the wave 5b review).

### 18.22 Piece 7.16: `bioagents.cli` -- one command that runs any built agent

Until now every agent was a Python function whose dependencies had to be wired by hand: an LLM client, a connection factory (`Callable[[], Connection]`, *not* a context manager), an embedder, one or more rate-limited HTTP clients with the right host allow-list, a `RetrievalSession`, a `StepLogger` and a cache directory — different for each agent. The agents were therefore reachable only from pytest or a hand-written harness, which is why the owner could not try them. This piece is that wiring, in one place, built from `.env` through `Settings`.

`python -m bioagents <subcommand>`:

| Subcommand | Agent(s) | Needs |
|---|---|---|
| `doctor` | none | nothing; reports keys (presence only), Postgres, migrations, embedder, Vina |
| `tools` | 5, 6, 12, 13 tool layers | network only — no database, no embedder, no Claude call |
| `ask` | 1-4 | database, embedder, Claude, NCBI |
| `variant` | 7 | + gnomAD |
| `transcripts` | 8 | + Ensembl/GTEx |
| `singlecell` | 9 | + CELLxGENE, cache budget |
| `dock` | 10 | + `VINA_BINARY` |
| `compound` | 11 | + ChEMBL |
| `targets` | 12 | + Open Targets |

Binding rules for this piece: **it never changes what an agent decides.** Every guard, refusal, wording check and citation check stays in the agent and its tools; the CLI only builds dependencies, prints the result and returns an exit code. It prints key **presence**, never a value or a length. `--json` dumps the whole result so nothing is lost to formatting, `--log-file` writes the step log as JSON lines (rule 6), and `--env-file` overrides the default, which is the repo's own `.env` resolved from the module path so the CLI works from any directory.

Agents 5 and 6 have no subcommand because they have no agentic layer yet (18.13, 18.14); `tools` reaches their data layers.

**Two wiring traps this piece exists to stop being rediscovered**, both of which cost time already:
- `ConnFactory` is `Callable[[], Connection]`. Returning the `connect(...)` context manager instead gives `'_GeneratorContextManager' object has no attribute 'cursor'`, far from the cause.
- The client that may reach **UniProt** is `genomics.ids.identity_http_client`, not a bare `GenomicsHTTPClient`, whose host allow-list excludes UniProt. Using the wrong one does not raise: it logs "UniProt could not be read" and leaves a gene/protein pair **unchecked**, which is exactly the quiet degradation 18.0 forbids. Found by running the CLI, not by reading it.

### 18.23 `ask --ingest` was a silent no-op after any single paper (found by the other session, 2026-11-05)

`_index_is_thin` in `agents/pipeline.py` tested `SELECT 1 FROM chunks WHERE evidence_tier = 'literature' AND gene_ids @> ... LIMIT 1` and returned `fetchone() is None`. So the index counted as covered the moment **one literature chunk** existed — not one document, one chunk. A single paper yields roughly twenty chunks, and a paper that merely *mentions* a gene is tagged with it, so after any one ingest `--ingest` became a permanent no-op for that gene. It ran, did nothing, and the answer step then reported `not_found` from almost no evidence, with nothing in the output saying ingestion had been skipped.

Found by the other session when its APP/MAPT/TREM2 re-ingest skipped ingestion entirely: the index held 1, 1 and 2 documents for those genes from an earlier run, and agent 2 correctly answered `not_found` from almost nothing.

Fixed:
- `_literature_documents(conn, hgnc_id)` counts `DISTINCT document_id`.
- `_index_is_thin(conn, hgnc_id, settings)` compares that count against **`Settings.min_literature_documents`** (default 5, env `MIN_LITERATURE_DOCUMENTS`, `Field(gt=0)`). The default is **UNCALIBRATED**: 5 is a judgement call, not a measured figure, and neither session has a basis for it yet. The other session will report whether TREM2's 5 papers give thin answers.
- The step log records `literature_documents` and `threshold`, not just `thin`. **This is the part that matters most**: a skipped ingestion now states how much evidence was held and what the bar was. The old log printed only the boolean verdict, which is why the defect was invisible to both sessions until a re-ingest made it obvious.

Verified against the live database (52 literature documents at the time): APOE 26, MAPT 20, APP 14, TREM2 5 all not thin; SNCA 4, LRRK2 0, GBA1 0, MYH7 0 all thin. 1,728 tests across `tests/agents` and `tests/ingest` pass.

The general lesson, and the second time tonight: **an existence probe is not a coverage test**, and a guard that logs only its verdict hides its own inputs. Log the number and the threshold beside the decision.

### 18.24 The compiled-grammar limit: agent 6 could not run at all (found 2026-11-05)

Agent 6's agentic layer passed every check in `strict_budget` and was still refused by the API:

```
HTTP 400 invalid_request_error: "The compiled grammar is too large, which would cause
performance issues. Simplify your tool schemas or reduce the number of strict tools."
```

`fits` was `True`, so nothing in the repo could see this coming. Agent 6 advertises 14 tools, 11 strict, and **could not make a single successful call**. Section 15.13's margins were written to "leave room for the unpublished grammar-size limit" by bounding tool count, optional parameters and union parameters — but none of those is grammar size.

**Measured on 2026-11-05.** Serialized strict-schema bytes, from real agents and from synthetic probes against the live API:

| what | strict tools | strict schema bytes | result |
|---|---|---|---|
| agent 12 | 7 | 6,616 | accepted |
| probe | 10 | 5,240 | accepted |
| agent 7 | 9 | 9,151 | accepted |
| probe | 14 | 9,436 | **refused** |
| agent 6 | 11 | 15,969 | **refused** |
| probe | 18 | 14,832 | **refused** |
| probe | 20 | 19,560 | **refused** |

**The limit is therefore not a byte count.** Agent 7 is accepted at 9,151 bytes across 9 tools while a probe is refused at 9,436 bytes across 14, so tool count and schema shape both feed the compiled grammar and no metric we can compute from the schemas predicts the boundary. Anything we write here is a bound, not a model.

What is in place now: `STRICT_MAX_SCHEMA_CHARS = 10_000`, counted by `grammar_cost` (serialized bytes of each strict schema) and enforced in `ToolRegistry.specs()` alongside the existing counts, so a registry over the ceiling downgrades non-critical tools until it fits. Agent 6 then runs: verified live, `status: ok`, with `interface_contacts`, `get_confidence`, `evaluate_claim`, `vector_search`, `get_document_metadata` and `dossier_lookup` sent non-strict and `submit_report` kept strict. Arguments are still validated in `execute` either way (rule 4).

Two consequences to be honest about:
1. **The ceiling is a guess bounded by seven data points, and it costs real strictness.** Agent 9's `compare_cell_types` is now sent non-strict, which `tests/agents/test_singlecell_literature_unavailable.py` asserts should be strict. That test encodes an intent this change overrides, and the agent 9 owner should decide whether to accept the downgrade or restructure the schema.
2. **The proper fix is a runtime fallback, not a static ceiling.** Since no computable metric predicts the limit, the loop should catch an `LLMBadRequestError` naming the grammar, downgrade the largest non-critical strict tools and retry once, logging what it dropped. That makes the static ceiling advisory and cannot be wrong in the dangerous direction. **Open item**, not built: it is a shared-core change affecting every agent and needs its own piece.

The general lesson, the third of the night: **a budget that passes is not a request that works.** `strict_budget(...).fits` asserted the limits we knew about and was silent about the one that actually refused us.

### 18.25 Piece 7.17: recover from the grammar-size refusal at runtime

18.24's `STRICT_MAX_SCHEMA_CHARS` is a bound, not a model: agent 7 is accepted at 9,151 strict schema bytes across 9 tools while a probe is refused at 9,436 across 14, so no metric computable from the schemas predicts the boundary. A static ceiling is therefore wrong in both directions at once — it refuses strictness some registries could have had, and it cannot promise that a registry under it will be accepted. Agent 7 sits 849 bytes under the ceiling and one more tool could tip it over.

The fix is to stop predicting and start reacting.

**Where.** The agent loop, not `AnthropicClient`: the client cannot re-ask the registry for different specs. The registry gains a way to produce specs with named tools forced non-strict; the loop catches the refusal and asks for them.

**Behaviour.**
1. A request is refused with `LLMBadRequestError` whose message names the compiled grammar (match on the grammar wording, not on the whole string, which carries a request id).
2. The loop drops the **largest non-critical strict tool by `grammar_cost`** — never a `critical` tool, so `submit_report` keeps its schema enforcement — and retries the same request.
3. Repeat up to a small bounded number of times (3), then give up and surface the error as now. The retry budget is separate from the backoff retries of rule 3: this is not a transient failure and must not be retried on the same specs.
4. Every drop is logged as a step (rule 6) naming the tool, its `grammar_cost` and the attempt number, and the dropped names are recorded on the run so a reader can see the request was not the one the registry first built.
5. Once a run has learned which tools must be non-strict, later calls in the same run start from that set rather than rediscovering it: the refusal costs one wasted call per tool, once.
6. `STRICT_MAX_SCHEMA_CHARS` stays as a cheap pre-filter so the common case never pays a refused call, but it is **advisory**: the runtime path is what makes the guarantee. A comment must say so, otherwise the next reader will tune the constant and trust it.

**What must not change.** Arguments are validated in `execute` whether a tool is strict or not (rule 4), so a downgrade is a loss of API-side schema enforcement, never of validation. A `critical` tool is never downgraded by this path; if the grammar is still too large with only critical tools strict, the run fails loudly rather than weakening the submit tool.

**Tests.** A fake LLM that refuses with the real grammar message on the first N calls and then succeeds; assert the largest non-critical strict tool is dropped first, that `submit_report` stays strict throughout, that the drop is logged with its size, that the set is remembered for later calls in the run, that an unrelated `LLMBadRequestError` is **not** retried this way, and that the loop gives up after the bounded number of attempts. Use the measured figures of 18.24 as fixtures rather than invented ones.

Once this lands, agent 9's `compare_cell_types` goes back to strict (its owner asked for that) and the ceiling can be raised, because being wrong about it stops being fatal.

### 18.26 What the compiled-grammar limit actually tracks: total properties (measured 2026-11-05)

18.24 established that the limit is not a byte count and set `STRICT_MAX_SCHEMA_CHARS = 10_000` as an admitted guess. Further probing against the live API found the predictor, so the guess can be replaced with a measurement.

Synthetic tools (all properties required, plain strings, no descriptions) plus the real agents:

| configuration | strict tools | bytes | **total properties** | result |
|---|---|---|---|---|
| 1 tool x 20 props | 1 | 1,095 | 20 | accepted |
| 20 tools x 1 prop | 20 | 2,040 | 20 | accepted |
| 11 tools x 2 props | 11 | 1,430 | 22 | accepted |
| agent 7 | 9 | 9,151 | **34** | accepted |
| agent 12 | 7 | 6,616 | **35** | accepted |
| 10 tools x 6 props | 10 | 5,240 | 60 | accepted |
| 8 tools x 8 props | 8 | 3,320 | 64 | **refused** |
| 9 tools x 8 props | 9 | 3,735 | 72 | **refused** |
| 12 tools x 7 props | 12 | 6,348 | 84 | **refused** |
| 9 tools x 12 props | 9 | 3,726 | 108 | **refused** |
| 20 tools x 6 props | 20 | 10,480 | 120 | **refused** |
| agent 6 | 11 | 15,969 | >60 | **refused** |

**It is neither tool count nor serialized size.** 20 tools at 2,040 bytes are accepted while 9 tools at 3,726 bytes are refused, and a single tool with 20 properties is fine. What tracks the boundary is the **total number of properties across every strict tool**, counted at every object level with `$ref`s expanded per use — the grammar's branching surface. The boundary lies between **60 (accepted)** and **64 (refused)**.

`STRICT_MAX_PROPERTIES = 60`, computed by `property_cost` and enforced in `specs()` and `strict_budget`. It is the largest value observed to work, with no margin invented on top: the runtime fallback of 18.25 is what absorbs being wrong, so a tight honest ceiling beats a padded guess. `STRICT_MAX_SCHEMA_CHARS` stays for diagnostics and as a second cheap filter; neither is a promise.

Note `property_cost` is **not** `schema_cost`'s `optional`: that counts only properties *not* in `required`, so a tool whose fields are all required costs 0 there and its full count here. That is why the existing margins could not see this coming — wave 6 made every option required (15.13), which drove `optional` toward 0 while leaving the grammar surface untouched.

Verified after the change: agent 6 runs live, `status: ok`, no grammar refusal and no runtime downgrade needed, with `submit_report` strict.

### 18.27 Agents 5 and 6 were merged with no tests at all (found 2026-11-06)

Pieces 7.13 and 7.14 were built, merged and shipped **without the test-writer step ever running**. `grep -rln "genomic_analyst\|structure_validator" tests/` returned nothing: 2,649 lines of agent-loop code with zero tests, including agent 6's residue-numbering guard, which is the one rule standing between us and measuring the wrong atom and reporting it as a structural finding.

Both agents were also absent from `tests/tools/test_strict_budget.py`, which checks each agent's registry against the API's strict-tool limits. That file covers agents 1, 2, 7, 8, 9, 10, 11, 12 — it was written in wave 6 and the agents that landed afterwards were never added to its list.

**This is the same hole, in the same file, as 18.19**, where agents 10-12 shipped `submit_report` non-strict. The test existed and was correct; the agents simply were not enumerated in it. A per-agent test keyed to a hand-written list silently stops covering the fleet the moment the fleet grows. The wave 8 fix is therefore not "add agents 5 and 6" but a test that **enumerates the agents with an agentic layer and fails when one of them is not covered**, so agents 13 and 14 cannot repeat it.

Lesson, which is 18.26's lesson arriving by a second road: the suite was green at 10,057 tests and two whole agents were untested. A count of passing tests says nothing about what is covered.

### 18.28 Correction to 18.26: agent 6 does downgrade, on every call

18.26 closes with "agent 6 runs live, `status: ok`, no grammar refusal and no runtime downgrade needed". The first two clauses hold; the third is wrong. A live run on 2026-11-06 (GBA1 N409 against PDB 1OGS, `status: ok`) logs on **every** API call:

```
tools sent non-strict to stay within the strict-tool limits:
interface_contacts, get_confidence, evaluate_claim, vector_search,
get_document_metadata, dossier_lookup
```

Agent 6's registry exceeds `STRICT_MAX_PROPERTIES = 60`, so `specs()` sheds six tools at **build** time. That is the 18.24 ceiling working as designed, not the 18.25 runtime fallback — the distinction matters, because 18.25's refusal-and-retry path is therefore still unexercised in a live run and is proven only by tests. Six tools, among them `evaluate_claim` and `vector_search`, lose API-side schema enforcement on every call. Arguments are still validated in code (rule 4), so this is a degradation and not a hole; `submit_report` is `critical` and stays strict.

Not changed here, because it is the owner's call whether agent 6 should instead be split or its schemas trimmed to fit under 60. Agents 13 and 14 are being built under instructions to fit, so the same state is not inherited.

### 18.29 Wave 8 (in progress, 2026-11-06)

Agent 13 had pieces 7.1 and 7.2 only; agent 14 had 7.6 only. Neither had a loop, so no model could drive either one. In build now, against the specs already written above: **7.3, 7.4, 7.5** (agent 13) and **7.7, 7.8, 7.9** (agent 14), plus the tests 18.27 says are missing for agents 5 and 6. No contract change is needed for any of the six pieces; 18.5 and 18.9 were specced in wave 7 and never built.

### 18.30 Contract error in 18.3: Reactome's AnalysisService takes no background list (verified 2026-11-06)

18.3 gives `reactome_overrepresentation(http, symbols, *, background=None)`. There is no such parameter. Read from Reactome's own OpenAPI document, `https://reactome.org/AnalysisService/v3/api-docs`, confirmed independently by the coordinator on 2026-11-06, `POST /identifiers/projection` accepts exactly: `interactors, pageSize, page, sortBy, order, resource, pValue, includeDisease, min, max, importableOnly`.

So the 18.3 rule "when a caller supplies a gene list derived from agent 5's statistics, a `background` is **required**" is unsatisfiable on Reactome. The built behaviour, which stands as the amendment: passing a `background` raises `BackgroundNotSupported`, and a statistics-derived list is **refused before any HTTP request**, by name, pointing the caller at `string_enrichment`, which does accept `background_string_identifiers` (verified live: 675 rows reduced to 3 under a 20-gene background). The rule's intent — never inflate a differential-expression list against the whole genome — is preserved by refusing rather than by passing a parameter that does not exist.

Open, and the owner's call: how the code learns that a list "came from agent 5's statistics" is unspecified in 18.3. The build added an explicit required boolean (`from_differential_expression`, tool field `genes_from_differential_expression`). A model that sets it `false` evades the requirement. The alternative — always demand a background — would block legitimate curated-list enrichment. Noted rather than decided.

### 18.31 The property ceiling is not always the binding constraint (measured 2026-11-06)

Measured on the real registries of the four agents checked this wave:

| agent | tools | properties / 60 | optional / 22 | union / 14 | chars / 10,000 | downgraded |
|---|---|---|---|---|---|---|
| 5 `genomic_analyst` | 19 | **65** | **31** | 11 | — | 8 tools, **then a live HTTP 400 and a 9th** |
| 6 `structure_validator` | 14 | **74** | **28** | **18** | — | 6 tools |
| 13 `pathway_analyst` | 11 | 41 | 19 | **14 (at cap)** | 9,150 | 1 tool (`dossier_lookup`) |
| 14 `trials_analyst` | 11 | 35 | 12 | 10 | 9,237 | none |

Two corrections to the model in 18.26 follow.

**First: 60 properties is not a sufficient bound.** Agent 5's pre-filter sheds eight tools to get under the ceiling and the live API **still** refuses: `compiled grammar too large; sending propose_groups non-strict, attempt 1/3`, observed in a real run on 2026-11-06. The run completed because 18.25's runtime fallback caught it. So the ceiling is empirical and still too generous for at least one real registry, and 18.25 is load-bearing in production rather than a theoretical backstop — which also retires the gap noted in 18.28, where the fallback had only ever been exercised against a fake.

**Second: for agents 13 and 6 the binding constraint is `union` or `optional`, not properties.** Agent 13 sits at 41 properties but `union` is exactly at its cap of 14, spent almost entirely by the shared `Citation`/`Claim` models that `submit_report` uses twice. Trimming its property count would not buy it a single strict tool. Agent 6's six-tool downgrade is produced by all three margins at once.

The lesson of 18.26 was that margin on the wrong measurement is indistinguishable from safety. Its own fix inherited the flaw in smaller form: one honest ceiling, treated as *the* ceiling, while three other caps were live. Any future claim that an agent "fits" must name which of the four margins it was measured against.

Note for whoever adds a tool to agent 14: `schema_chars` is 9,237 of the advisory 10,000, so the weak pre-filter trips long before the real limit, and the symptom will be an unexplained non-strict tool rather than a refusal.

### 18.32 The over-wide guard: the fourth and fifth instances (2026-11-06)

A wording guard whose pattern matches a legitimate domain term has now shipped **five** times in this project:

1. 18.17: `FTO` banned as a bare token in the patent linter. FTO is a human gene (HGNC:24678), in scope.
2. 18.21: `coverage_statement` raised on the disease **"Heart Failure"** — the `fail` stem — breaking the binding "coverage is stated, always" rule.
3. Agent 5, `UNSUPPORTED` pattern `\bsurviv\w*\b`: *"Which genes are differentially expressed in surviving dopaminergic neurons in Parkinson disease?"* is refused as a survival analysis. Verified by the coordinator, with controls: a real Kaplan-Meier request is correctly refused and a plain differential-expression question correctly passes, so the pattern genuinely over-matches.
4. Agent 5, `BANNED_WORDS` pattern `confirm\w*`: agent 5 may not state that its case/control split **was confirmed by a human** — the single fact its whole safety story rests on. Verified: the pattern matches `confirmed by a human`, and agent 5's own `SYSTEM_PROMPT` uses a `confirm` word **five times**, so the agent is instructed in a vocabulary it is forbidden to use. The intended ban is the epistemic sense ("this confirms the hypothesis").
5. Agent 13, during its own build: the package's mandatory `MEMBERSHIP_NOTE` and `ENRICHMENT_NOTE` caveats tripped agent 13's own wording guard, and the **mandated** text-mining label ("co-mention in papers") failed the database-versus-literature separation rule. Fixed in the build by blanking the vetted phrases before the checks.

The shape is always the same: a stem chosen for one sense, matched in another. The direction of failure is what makes it dangerous — a guard that over-matches **refuses correct output**, so it shows up as the agent being useless rather than as the agent being wrong, and in case 2 and case 5 the guard refused the very sentence another binding rule required.

Standing requirement from here on: **every wording guard needs an accepted twin in its tests** — a legitimate sentence containing the same letters, asserted to pass. A ban asserted only in the rejecting direction is half-tested. Note instance 5's fix (blanking vetted phrases before checking) is itself a widening exemption, so its tests must show that a model sentence *adding* a banned verb beside a quoted mandatory caveat still fails.

### 18.33 Held for the owner from wave 8

- **No `pathway` `FindingKind`.** Migration 0004 added `compound` and `target` only. Agent 13's memberships are filed as `kind="other"` with `payload.subkind="pathway_membership"`, the workaround 16.11/16.12 record the owner disliking. Adding a kind is migration 0006 plus a contract change. `graph_edges` already accepts `object_type='pathway'`, so the edge itself is clean.
- **No CLI subcommand for agents 13 or 14.** 18.22's table has no entry for either, and `cli.py` is piece 7.16. Both need wiring (their HTTP clients, embedder, conn factory, `RetrievalSession`, `StepLogger`) plus a line in 18.22 before `python -m bioagents pathways` / `trials` exists.
- **Tier of an aggregate.** 18.0 says `database` for fields and `computational_prediction` for "any class we assign". Agent 14 reads a *count* as ours too, so `ct_landscape_counts` and `ct_stop_reasons` carry `computational_prediction` with `derived_from="database"` while the underlying fields stay `database`. One constant plus `TOOL_TIERS` if the owner wants counts to be `database`.
- **A third copy of the banned-words/verified-quote helpers** now exists (`compounds/models.py`, `targets/models.py`, `agents/trials_analyst.py`). A shared core helper wants a contract line; not done.

### 18.34 One guard, written four times, fixed once (found 2026-11-06)

Agent 6's `_number_in` accepted a number taken from inside a hyphenated identifier: `_number_in("8", '{"isoforms":["P10636-8"]}')` returned `True`, and `resolve_protein` really does return `isoforms: ["P10636-8"]`, so a statement writing "8 Å" could be "backed" by an isoform suffix instead of by a measurement. `IL-6` donates a `6` the same way. Verified by the coordinator by calling it, with controls: `P04062` and `AF-P04062-F1` are correctly excluded, so the hole is specifically a digit after a hyphen.

Cause: `_OUTPUT_NUMBER` excludes a preceding `\w` or `.` but **not** a preceding `-`, and the sign heuristic then decides a `-` after a word character is not a minus sign, after which the bare digits match as a token of their own.

**The same `_OUTPUT_NUMBER` / `_number_in` pair is copy-pasted, unfixed, into three other agents:** `agents/genomic_analyst.py` (:145, :730), `agents/transcript_analyst.py` (:363, :397) and `agents/singlecell_analyst.py` (:331). The citation guard is the rule that stops an agent inventing a number, so this is the same hole in four places with one fix applied.

**It is not a copy-paste fix, and that is the point.** Agents 5, 8 and 9 document the range behaviour as *intentional* — "the age band `60-69` is a range, not a sign" — so whether a range's right-hand number may back a statement is a per-agent decision, not a typo to propagate. Agent 6 takes the fail-closed direction (a free-text range no longer backs a statement) because its values live in numeric JSON fields.

This is the third instance of the 18.19 / 18.27 shape: a correct guard, duplicated, where fixing one instance leaves the others silently wrong and no test notices. 18.19 was `submit_report` non-strict in three agents; 18.27 was two agents absent from a hand-written list; this is one function in four files. **The structural answer is the same as 18.27's**: a test that enumerates rather than lists. A shared helper in the core would be better still — note 18.33 already records a third copy of the banned-words/verified-quote helpers in the same shape.

Held for a piece of its own: decide per agent (5, 8, 9) whether a hyphenated identifier may donate a number and whether a range's right-hand side may back a statement, then fix all three with tests that pin each decision.

Also noted, not fixed (CLAUDE.md rule 1, no unrelated cleanup): `_result_failures` in `structure_validator.py` reports only `per_result[-1]`'s reasons when no single result backs a statement, so with several results of one tool the message can name the wrong mismatch. Cosmetic — it selects a message, not an accept/reject — and a correct fix (report the best-scoring result's reasons) is a design choice.

### 18.35 Correction to 18.34: five copies, and the range decision splits per agent (2026-11-06)

**18.34 undercounts the duplication.** Agent 9 holds a **second** variant of the same check in the same file: `_RESULT_NUMBER` / `_result_numbers` (`singlecell_analyst.py:350-363`), used beside the first at `:421-422` as `_number_in(n, h) or _rounds_to(n, _result_numbers(h))`. Fixing only `_number_in` there leaves the hole **fully open** through `_rounds_to`. Verified by the coordinator by calling it: `_result_numbers('{"dataset_id": "1ca90a2d-2943-483d-b678-b809bf464c30"}')` returns `[Decimal('2943')]`, so a CELLxGENE collection id donates a number to a statement. Five copies, not four.

Agent 3's version (`agents/citation.py:284-305`, `_number_tokens` / `_has_minus_sign`) is **not** affected: it tokenises whole tokens, so `IL-6` is the token `IL-6` and never yields `6`. Its docstring says so and it holds — independent support for the fix direction.

**18.34 said each agent needs its own decision. It does, and the answer is not uniform — which is why this was never a copy-paste.** Measured against what each agent's own tools really return:

| agent | identifier that donated a number | may a free-text range back a statement? |
|---|---|---|
| 5 `genomic_analyst` | `CPTAC-3` → 3; `Control-12` → 12 (a GEO sample title) | **No — fail-closed**, as agent 6. Its reportable numbers are all numeric JSON fields (log2FC, FDR, group sizes, GTEx medians, ledger denominators). The only free-text ranges in its output are GEO characteristics lines kept verbatim, which are `propose_groups` *arguments*, never figures it reports. Priced cost: the model can no longer write an upper band bound ("in the 60-69 band") and must quote the lower bound or omit it. |
| 8 `transcript_analyst` | `hsa-miR-16-5p` → 16; `21-25891784-C-T` → 25891784 | **Yes — narrow the identifier fix instead.** `tests/agents/test_transcript_analyst_round3.py:384` pins `_number_in("69", "60-69") is True` with the comment "a range hyphen is not a sign". A deliberate decision, not a typo. |
| 9 `singlecell_analyst` | a CELLxGENE UUID → 2943, through **both** variants | **Yes — narrow.** `tests/agents/test_review_round2_singlecell.py:363` requires *"age modelled in bands such as 60-69"* to be accepted, and agent 9's own `AGE_BAND_NOTE` / `AGE_BANDS` put the literal `60-69` in its output (`singlecell/pseudobulk.py:63-72`). Agent 9 genuinely needs ranges readable. |

Fail-closed in agents 8 and 9 would have meant **weakening a deliberately pinned test to make a fix pass** — the failure mode the builder/test-writer split exists to prevent.

**The narrow classifier** (agents 8 and 9): a hyphen before digits is one of three things, and only the first two carry a number. Nothing glued before it is a **minus sign** (`-1.25`). A *complete* number before it, with the digits not followed by another hyphen, is a **range separator** (`60-69`, `chr1:100-200`). Anything else — a token containing a letter — is an **identifier** and donates nothing. "The left side must be a complete number" is what separates `60-` from `P10636-` and `miR-`; "the right side is not followed by another hyphen" is what closes `21-25891784-C-T` and a date's month.

**Residual risk, priced rather than overlooked** (agents 8 and 9 only; 5 and 6 are immune because they are fail-closed): a bare two-element numeric identifier that ends there (`21-25891784` without the allele suffix) still donates its right-hand number, and a date's final component (`2026-11-06` → 6) is still readable. Provenance sits outside the haystack in both agents (`transcript_analyst.py:486`, `singlecell_analyst.py:420`), which is where timestamps actually live, so the date path needs a date inside a result body to bite. Judged smaller than refusing the pinned age-band statement. That is the price of range readability.

### 18.36 Agents 15 and 16 are cut (owner's decision, 2026-11-06)

The owner cut **agent 15 (safety / off-target)** and **agent 16 (patent / IP landscape)** from the roadmap. Both were guard layers with no data layer, held on the owner-only items in 18.15: agent 15 needed an anti-target panel approved by a medicinal chemist, a decision on who curates the controlled-chemical screen list, and a human sign-off gate for generative runs; agent 16 needed an EPO OPS consumer key and a USPTO ODP account, both requiring the owner's personal identity verification. Neither blocker was going to clear soon, so the code was 2,302 lines carrying maintenance cost for a capability that could not be completed.

**Deleted:** `src/bioagents/safety/`, `src/bioagents/patents/`, `tests/safety/`, `tests/patents/`. Nothing else imported them — verified by grep before deletion — so the cut touched no other agent. The pieces are recorded in 18.10 and 18.11 above and recoverable from git history if either agent is ever revived; 18.15's held items stand as the record of what would have to be settled first.

**Two lessons from 18.11 outlive the agent and still bind the rest of the project.** The `FTO` case (18.17 item 3) — a human gene whose symbol matched a banned legal phrase, the first of what are now eight over-wide wording guards — and the standing rule it produced: **every wording guard needs an accepted twin in its tests**. The deleted tests were where that rule was first written down; it is restated in 18.32 and in `CLAUDE.md`, which are now its home.

**Track B consequence, which must not be lost with the code.** `check_reward_signs(config)` lived in `safety/guards.py` and failed any Track B reward configuration carrying a positive sign on a toxicity or off-target term — the Urbina 2022 inversion made impossible rather than discouraged. Deleting it does **not** relax `CLAUDE.md`'s rule that a reward maximising toxicity is never allowed. **Before Track B rung 5 (reinforcement learning) runs, that check must be rebuilt inside `ml/`, where the reward lives.** It is recorded here because the deletion removed its only implementation.

### 17.8 Wave 5c: agents 7-9 fixes from the 2026-11-06 live runs and the peer audit (owner: "fix agents 7-9", 2026-11-06)

Four pieces, each in its own worktree; file ownership is exclusive so they merge cleanly. No new dependency, no new data source (GTEx's `reference/exon` is the GTEx API host already allowed). Every fix is reproduced first by calling the code, then fixed.

**Piece 5.11 (agent 9; owns `agents/singlecell_analyst.py`, `singlecell/pseudobulk.py`, `singlecell/tools.py`).**
1. *Row-scoped number check.* A cell-type claim's numbers are checked only against the summary row for the claim's own gene (and, for `gene_by_celltype`, its own cell type), never the whole summary, matching agents 5 and 8 (`genomic_analyst._target_view`, `transcript_analyst` row scoping). A claim whose gene or cell type has no row fails, naming why.
2. *Composition caveat that can be reached.* A DE claim must carry a composition caveat (checked in code, wording given in the error) whenever composition was not tested with p-values: the composition result is absent (single-cell-type file), exploratory (below the composition donor floor), or moved. Only a non-exploratory composition test that found no shift lifts the requirement.
3. *Display rounding.* Every number the tools show the model in a result view is rounded to 4 significant figures (counts and integers exact); the stored `ResultRecord` keeps full precision. The 17.6 rounding rule is unchanged, so a 4-significant-figure number always matches.
4. *Wording.* Our own pseudobulk statistics are "computed" (our re-analysis), never "predicted"; the tool text and system prompt say so.
5. *Age skip reason.* When the age covariate is dropped, `covariates_skipped` states how many donors had an unreadable stage and the labels seen (e.g. 3 donors with "adult stage").

**Piece 5.12 (agent 8; owns `transcripts/`, `agents/transcript_analyst.py`).**
1. *GTEx's own exon models.* When a GTEx transcript version differs from current Ensembl, fetch that version's exons from GTEx `GET /api/v2/reference/exon?gencodeId=<versioned GTEx gene id>&gencodeVersion=<dataset's GENCODE version, v39 for gtex_v10>&genomeBuild=GRCh38/hg38` (paged) and compare with Ensembl's current exons (same chromosome, strand, and every exon start/end). Identical exon models: the version change is recorded as `exon_model_identical: true` and the variant-in-exon hit is stated with a note naming both versions. Any difference, or a failed fetch: unchanged from 17.3 (no hit claimed, reason stated). A coding consequence is still stated only from the current model.
2. *Protein length per isoform.* Every transcript row the GTEx usage, tissue ranking and variant-isoform tools return carries `protein_length_aa` from Ensembl (None for non-coding), so the model can relate an ENST to literature names by length; code never asserts a literature name.

**Piece 5.13 (agent 7; owns `variants/`, `agents/variant_interpreter.py`).**
1. *Foreign text is not ours.* Upstream text interpolated into our statements (lookup errors, gnomAD warnings, any provider message) has banned words masked (replaced with "[...]") before embedding; the banned-wording check stays on our own text. A gnomAD lookup that returned data plus a warning stays a success.
2. *Fail closed on the canonical-pass path.* `_documented_holds_residue` treats a failed isoform fetch (404 or any fetch error) as "cannot check": the documented alternative is refused as unverifiable with a stated reason, never an unhandled exception.
3. *One ClinVar sentence.* `variants/tools.py` and `variants/evidence.py` use one shared template for the ClinVar statement.

**Piece 5.14 (gene profile and atlas; owns `singlecell/expression_atlas.py`, `agents/gene_profile.py`).**
1. *Within-tissue ranking.* Besides the body-wide list, the atlas result gives, for each of the top tissues, its top cell types ranked within that tissue (same floors, same annotated-cell-type check), so niche cell types no longer crowd out the main tissues.
2. *No silent drops.* When an external label trips a guard and a GTEx or CELLxGENE fact is dropped, the profile records a gap naming the source and the reason.

**17.8 amendment (coordinator, 2026-11-06, after the 5.12 live check).** Whole-model identity gained nothing on APP: every version-changed APP transcript differs from GTEx v39 only at the end of its first (5') exon, far from V717I in exon 17, so 30 of 54 tissues were stated before and after. The question a hit answers is whether the variant lies in an exon of the transcript GTEx measured, so piece 5.12 item 1 is amended: a version-differing transcript gets a stated in-exon hit when the variant lies inside an exon of the current Ensembl model **and** GTEx's model for that version has an exon with the same chromosome, strand, start and end (`variant_exon_identical: true`); a stated "outside" needs the variant outside every exon in both models. Anything else stays withheld. The note names what differs between the full models. Coding consequences still come only from the current model. Correction to an earlier report: "52 of 54 tissues differ" was wrong for APP; live, 24 of 54 dominant isoforms had a changed version.

### 18.37 The full-codebase audit sweep (coordinator, 2026-11-06)

The owner asked for every agent's tests to be re-examined for defects the suite misses. Five auditors covered agents 1-3, 4+7, 5+8+9, 6+10, and 11+12 plus the shared core, running roughly **180 single-line source mutations** between them — breaking one line at a time and asking whether any test noticed. A mutation that survives names a guarantee nothing protects. That method, not argument, is what makes the findings below facts; several carry measured numbers.

**The critical defect, and the decision.** The guard deciding "a quoted span is source material, not the model's own words, only if it is verbatim in this run's evidence" was a plain substring test against the whole serialised tool result, in four copies: `compounds/models.py:178`, `targets/models.py:146`, `pathways/enrich.py:314`, `agents/trials_analyst.py:226`. **`"proven"` is a substring of `"provenance"`, and `"safe"` is a substring of `"safety_liabilities"`** — and every tool result in this project carries a `provenance` key. So one tool call, any tool call, bought the model those words. Measured by the coordinator before dispatching the fix:

```
agent 12  'safe'   alone -> ['safe']    after any tool call -> []
agent 11  'proven' alone -> ['proven']  after any tool call -> []
agent 13  'proven' alone -> ['proven']  after any tool call -> []
agent 14  'proven' alone -> ['proven']  after any tool call -> []
```

Agent 12 therefore accepted `Open Targets records no liability, so APP is "safe" to pursue.` — and "an absent safety liability is never safe" is the exact rule 16.4 exists to state, named in agent 12's own prompt and promised by `submit_report`'s own tool description. A second channel shares the root cause: tool results echo the caller's arguments, so `resolve_compound(text="a potent, selective inhibitor with IC50 0.4 nM")` plants that phrase in the run's evidence for the model to quote back, and `targets`' `GENE_PATTERN` accepts the bare token `safe`. `compounds/models.py:156-159` describes this attack in its own comment and claims the evidence check prevents it.

It survived because mutating the check to exempt **every** quoted span leaves all 67 agent-12 and all 64 agent-11 tests green: neither agent ever tested that an *unverified* quote is still checked. The one direct test of it, `tests/agents/test_trials_analyst.py:274-280`, was vacuous in context — its hand-built evidence omitted the `provenance` key that breaks the production path.

**Decided:** (a) `provenance` and echoed arguments are never evidence for the model's wording and are stripped before serialising; (b) a quoted span matches the result's string **values as whole values**, not any substring of the JSON — every legitimate exemption in use is a whole value (`"Potency"`, a disease name, a sponsor's `whyStopped` text); and (c) the span matcher lives in **one** place in the shared core, because four divergent copies of a defeated guard is what produced this. Each agent's deliberate local behaviour is preserved on top of it.

**A coordinator error worth recording, because it is the same error this section is about.** The 18.21 "Heart Failure" exemption, written earlier the same day, shipped with two holes, both found by review and reproduced:

```
searched "Treatment Failure" -> "shows treatment failure of the drug."  ACCEPTED
exempt "safe"                -> "The drug is unsafe in humans."         ACCEPTED
```

The first because the **model** chooses the condition string: `check_condition` accepts any 1-200 character phrase, so one search laundered the word into every sentence of the report for one step out of fourteen. The second because the blanking pattern was unanchored and replaced the match with a space, so exempting `safe` made the guard stop seeing **`unsafe`** — a guard silently ceasing to see a *more* serious word, which is the worst direction available. Decided: the exempt span is honoured only inside a sentence that also attributes it as a query value, and the pattern is anchored with boundary lookarounds. **The lesson is narrower than 18.32's and should be read beside it: a widening added to fix an over-wide guard needs its own refused twin, chosen adversarially — not just the accepted twin that motivated it.** The 4-character floor in that code reasons the wrong way round and is now commented as such: the banned stems *are* 4-6 characters (`fail`, `safe`, `work`, `prove`), so length was never the axis.

**Also confirmed, each reproduced by calling rather than reading:** agent 6's number guard excluded `provenance` but not `evaluate_claim`'s echoed arguments, so a submitted "4.2 A at pLDDT 99" was accepted against a structure measuring 3.0 A at pLDDT 71-72; agent 6 validated residue numbering in one isoform's frame while measuring coordinates in another's (AlphaFold DB serves both `AF-P10636-F1`, 758 aa, and `AF-P10636-8-F1`, 441 aa, and `find_structures` drops the suffix so it can never reach the right one — while `tests/structure/test_geometry.py:187` pinned a fixture putting P at residue 301 in the canonical model, a structure AFDB cannot serve); agent 10's literature claims were neither wording- nor number-checked, so every banned word in its vocabulary was sayable by putting it in a literature claim; agent 10 pooled scores per screen, so one compound could quote another's; and `cli.py`, 734 lines with **zero** tests, never prints `message` for any agent and exits 0 on every failure — a failed run prints `status: error` and nothing more, and agent 6's `verdicts` is never printed at all.

**Three guards worked but were unprotected**, the failure this project keeps repeating: agent 10's gene-filing gate (16.15) — the thing stopping a p53 docking score from being compounded into APP's dossier — survives `return True` with all 449 tests passing; 18.20's `[UNK]` guard body never executes in any test, because every `FakeTokenizer` lacks `unk_token_id`; and agent 10's three time limits are neither asserted nor tested although 16.15 claims the ordering "is asserted and commented in both files" — it is only commented.

**18.18's deliverable was entirely unpinned, with zero margin.** No test passed an embedder, counter or maximum to `chunk_sections`, so four mutations survived, including deleting `embedder=embedder` from `ingest/pipeline.py:141`. Unwired, measured chunks of realistic dense notation came out at **662, 673, 673, 673, 541** tokens against bge's 512 limit, after which every ingest aborts and the paper lands in `report.failures` while the suite stays green. Wired correctly the same text yields **exactly 512**. That is the regression 18.18 was written to prevent, and it had no test.

**`LocalEmbedder.embed_query` was dead code.** Nothing outside its own module referenced it; `retrieval/search.py:218` embedded every query on the **document** path, against 18.12's mandate. Impact is real but modest (0.966-0.976 cosine between the two query vectors, one rank flip in an 8-document probe, scores 2-4 points high) — the symptomless degradation 18.12 warned of. Query-side only; no re-indexing.

**Owner-held, not fixed** *(as of when this was written; four of these have since been settled or fixed — see 18.46 for which, and do not read this paragraph as a live list)***:** the retrieval relevance floor is now measurably **inert** — against the real embedder, a recipe scores 0.362 and a pangram 0.281 on a TREM2 query, all above the 0.25 default, so `vector_search` can essentially never return the empty list project rule 5 requires for "nothing relevant was found"; the only test of that default's behaviour uses a `FakeEmbedder` whose random 1024-dim vectors make 0.25 a perfect oracle. Also held: whether CI gets a Postgres service (it currently skips 279 DB tests, so the evidence-tier SQL clause is pinned by nothing CI runs); the tier of an aggregate count (18.33); `Settings.embedding_dim` cannot in fact be changed, because `search.py:93` and `ingest/store.py:125` compare against the module constant rather than the embedder's `dim`; `numbers_supported` reads a gene label as a number, so a claim restating "APOE e4" as "APOE4" is dropped; and **agent 6's own system prompt is refused by its own guard** — `banned_wording(SYSTEM_PROMPT)` returns `'proves'`, three prompt lines banned including the line stating the prohibition, which is 18.32 instance 4 over again.

**The standing count:** over-wide wording guards are now at **ten** known instances across the project, and the duplicated-guard pattern (18.19, 18.27, 18.34) has recurred in the span matcher (four copies), `_supported` (four), `_candidate_numbers` (three), `_citation_failure` (eight light copies against the canonical `citation.verify_claim`) and the banned-word family (eight copies, with `regulates`, `causes` and `confirm\w*` already diverged). Prefer a test that **enumerates** the agents over any hand-written list.

### 17.9 Two owner decisions, 2026-11-07
Recorded by session biotech-ai-agents-d0. Question asked, verbatim: "Two decisions are yours: whether agent 8's computed counts should be filed in the shared knowledge base as 'database' facts, and whether CI should also run the database tests (it currently skips them)." Owner's reply, verbatim: "i mean the varinat-to-siforma thing is find they should be filed in the shared knwoeldge base ad dtabse facts and CI shoudl also run the dtabse tests". The reply covers agent 8's counts only; it says nothing about agent 14's (18.33, 18.39).
**Superseded for agent 8's counts (2026-11-07), per 18.39.** Session biotech-ai-agents-fa reports a later owner ruling, given after the two entries were put side by side: MANE UTR/CDS lengths stay `database`; the Ensembl transcript count and the GTEx dominant-tissue count become `computational_prediction` with `derived_from` and are no longer written to the dossier. This session did not receive that ruling directly; 18.39 is its record. The CI decision above is unaffected.
- **Agent 8's counts are `database` facts.** The three findings agent 8 files (`transcript_analyst.findings_from_outputs`: the Ensembl transcript count with the MANE Select id, the MANE UTR/CDS lengths, and the number of GTEx tissues in which an isoform is dominant) stay `evidence_tier="database"`, as built. They are counts and lengths read directly off database records. Agent 8's statistics (background percentiles, miRNA enrichment, folding shuffles) are still never written back. This settles the agent 8 part of 18.33's "tier of an aggregate"; agent 14's counts are a separate decision left there.
- **CI runs the database tests.** `.github/workflows/tests.yml` starts a throw-away `pgvector/pgvector:pg16` service, sets `RUN_DB_TESTS=1`, and passes settings as environment variables (which override `.env`), so no `.env` exists in CI. Verified before the change: the 277 `db`-marked tests pass in a checkout with no `.env`.
### 18.38 The quoted-span evidence rule, in one copy (2026-11-06)

Closes the last bullet of 18.33 ("a shared core helper wants a contract line") and the structural ask of 18.34.

A double-quoted span in text the **model** wrote is exempt from a wording guard only when `bioagents.tools.evidence.span_is_evidence` says it is source material from this run. The rule: a serialised tool result contributes its **string values only**, whitespace-normalised, matched by **equality**, case-sensitively; keys contribute nothing; numbers and booleans contribute nothing, so a quoted number stays subject to the per-tool number check. `provenance`, `parameters` and `query_sent` are excluded at every depth (the 17.5/17.6 exclusion, now applied to wording as well as numbers), and a string under `query`, `text` or `gene` is excluded because it echoes an argument the caller supplied — containers under those keys are still read, so an HGNC-resolved `body["gene"]` is still data. Evidence that is not a serialised result (a quote already verified against its chunk) is matched as a whole-word substring. The check **fails closed**: no evidence, an empty span or an unreadable result exempts nothing, and there is no mode in which every quoted span is exempt.

Agents 11, 12, 13 and 14 call this one copy. Each keeps its own banned-word list and its own local exemptions: agent 12's "Open Targets" attribution on statements *it* writes, agent 13's `blank_vetted_notes` and `blank_retrieved_term_names`, agent 14's `blank_searched_conditions`. Any new agent that needs the rule imports it; `tests/tools/test_evidence.py` walks the package and fails if a module defining `blank_verified_quotes` behaves differently — the enumerating-test answer of 18.27/18.34, not a hand-written list.

**The defect this replaces.** The check was `inner in text` over the whole serialised result, in four files. Every result carries a `provenance` key, so **`proven` (inside `provenance`)** and **`safe` (inside `safety_liabilities_count`)** were bought by any single tool call, and `Open Targets records no liability, so APP is "safe" to pursue.` was accepted by agent 12 — the sentence 16.4 exists to refuse, named in agent 12's own prompt and promised by `submit_report`'s own description. Second channel, same cause: results echo the model's arguments, so `resolve_compound(text="a potent, selective inhibitor with IC50 0.4 nM")` planted its own evidence, and `get_target_profile(gene="safe")` needed no spaces at all. It survived because mutating the check to exempt *every* quoted span left all 67 agent-12 and all 64 agent-11 tests green, and the one direct test of it was vacuous — its hand-built evidence omitted the `provenance` key that breaks production.

**Modelled on agent 7**, whose `variants/models.banned_words` was the one of five copies that was already right: equality against whole label values the tools returned. Two deliberate differences are recorded in the module. The allowed set is **flat, not per-source**, because evidence reaches these four agents as a flat list of serialised results and per-source keying would also require a `Source: "value"` grammar in model prose — no safety property was dropped, because none was per-source to begin with. And agent 7's `allowed_labels=None` blanket, where every attributed quote is exempt, is **not** reproduced: sound there because `None` means our own fixed templates, but in a shared helper it would be a default that opens the guard.

**Narrowing recorded:** a span that is only **part** of a value is no longer exempt. The one case in the suite relying on it was agent 13 quoting half of its own `MEMBERSHIP_NOTE` — and half a denial is how a denial becomes a claim, since "the protein drives the pathway" sits inside that note. The model may still write the caveat unquoted or quote the whole value.

**A lesson for the duplicated-guard pattern itself.** Four copies were wrong and a fifth was right, and nothing made the right one discoverable: the audit that found the defect never looked at agent 7, and the second session only checked because it was asked. Divergent copies hide the good implementation as effectively as the bad ones, so **when a duplicated guard is found, grep for the best copy before designing a fix.**

### 18.39 An agent's own prompt may not be refused by its own guard (owner's decision, 2026-11-07)

Two of 18.37's owner items were settled by the other session instead and are recorded in **17.9**: agent 8's counts stay `database` tier, and CI runs the database tests against a throw-away pgvector service. The aggregate-tier question for **agent 14** remains open there, and 17.9 and this coordinator's reading of the same decision disagreed — see the note at the end of this section.

**The decision.** `banned_wording(agent 6's SYSTEM_PROMPT)` returned `'proves'`: three of its own lines were banned by its own guard, **including the line stating the prohibition**, and so was the sentence the agent needs in order to *explain* a refusal. This is 18.32's instance 4 repeating (agent 5's prompt used `confirm` five times while its guard banned it), so it is now a rule rather than an incident: **every agent's tests must run its wording guard over its own `SYSTEM_PROMPT` and over every mandatory caveat constant it can emit.** That check costs one call and would have caught both instances on the day they were written. Being fixed with it, in the same change: `UNSUPPORTED`'s bare `destabilis\w*`, which refused a question that merely *quoted* a paper's destabilisation claim while asking for the measurable distance — agent 6's actual job — while correctly refusing "what is the ddG of N409S?". The mechanism for both is the debugger's to choose, under two constraints: a *claim* using the banned phrasings must still be refused, and the exemption needs a refused twin chosen adversarially, since three of this project's guard fixes have themselves opened holes (18.37).

**The split recorded here is WITHDRAWN. The count tier is `database`** — settled by the owner to this session directly on 2026-11-07 ("regarding database basically what I want you to do it for count tiering do database"), agreeing with 18.41 and 18.43. Agent 8 stays exactly as built, no code changed, and nothing in this section's earlier draft was ever applied: the debugger implementing it was stopped before it edited a line. Read 18.41/18.43 as the standing decision and this paragraph as the record of how it got there.

**Why that history is kept rather than deleted, because the process failure is worth more than the answer.** The question was put to the owner **four times by three sessions in one day** and got "database", then the split, then "database", then "database" as a final. Each session recorded its answer as settled, in good faith, and each was right about the words it had been given. The first collision produced the fix of naming the recording session and quoting the owner verbatim — and that was **not enough**, because two more collisions followed it. What actually resolved it was asking once with **both prior records and their consequences shown side by side**, and that is the practice to copy: when two sections disagree, do not re-ask the question, re-ask the *disagreement*. The deeper defect is structural — `CONTRACT.md` is append-only prose, so it faithfully records answers but cannot show that two answers conflict. Until an open question has one place to live until exactly one session closes it, this will recur.

**One piece of the split survived on its merits**, and is worth keeping in mind if the tier ever reopens: the MANE UTR/CDS **lengths** are read off a record and are `database` on anybody's reasoning. The argument was only ever about a **count**, which is arithmetic over rows we selected.

### 18.40 Owner decisions, 2026-11-07 (recorded by session d4214fd8)

Question asked: the six open items of the 2026-11-07 summary (relevance floor, uncalibrated values, agent 6's tool count, a `pathway` finding kind, the tier of a count, Track B's reward check). Owner's reply, verbatim in the parts that decide something: "I want the floor to filte rthrough confidence and I would sya keeping it at 0.5 woudl best besr. Measure where th rrela snwers and junk acutall score, then pic k te hnubmer from that. Create 20 real quesitonw ith junk texxt misxed in, but I would say 0.55. This session can run that bmeasrument adn bringme the chart. I would say trim teh schemes to merge and rmeove field to get under 60 [...] Add a pthway kind intoa getn 4 as well as get that merged. Pathway shold be allowed to the path list. I would say databse for the question 5. [...] Measure the cal valuses that the code markes uncalibrated as well. [...] like rnak weights drug target go deeper into that [...] let me knwo what each thing si then I can give oyu my best ansewer for that. theg ene eodsier curriator is imimprotant to get to work on that alogn wiht everythign esle"

1. **`pathway` finding kind (piece 8.1).** Migration `0006_pathway_kind.sql` widens `dossier_findings_kind_check` to add `'pathway'` (only widens; no row changes). `FindingKind` gains `"pathway"`. Agent 13 files Reactome memberships as `kind="pathway"` instead of `kind="other"` + `payload.subkind="pathway_membership"`; the payload otherwise keeps its fields. Tier rules are unchanged (they are keyed on `evidence_tier`, not kind). Every place that enumerates kinds (dossier store filter, dossier tools, curator) accepts it.
2. **Agent 6 fits the strict limits (piece 8.2).** Agent 6's registry is trimmed, by merging or removing fields, until it is within **all four** margins of 18.31 (properties <= 60, optional <= 22, union <= 14, schema chars <= 10,000) so `specs()` downgrades no tool. No guard may be weakened to get there: the residue-numbering guard, the frame check, the metric-aware confidence check and every argument validation stay. Each removed or merged field is listed with why it was safe to remove. If the margins cannot be met without losing a guard, the builder reports that instead.
3. **Relevance floor.** Measured by this session against the live index (20 real questions, junk passages mixed in); the owner's prior is 0.5-0.55. `retrieval_min_score` stays 0.25 until the owner picks a value from the measurement. **SUPERSEDED 2026-11-07: the owner picked 0.68. See 18.43 item 1 and 18.46; the floor is no longer held and no longer 0.25.**
4. **Uncalibrated values** (`min_literature_documents`, `redock_rmsd_max_a`, `target_rank_weights`). Investigated and explained to the owner; nothing changes until the owner answers.
5. **Tier of a count: HELD, not applied.** The owner answered "database" to a question that named agents 8 and 14 together. This contradicts the ruling 17.9's superseded note attributes to the owner via session fa (agent 8's transcript count and GTEx dominant-tissue count become `computational_prediction`). Per 18.39, neither is applied by this session until the owner confirms which stands, having seen both.
6. **Agent 4.** The live dossier holds 9 findings after 32 runs. Diagnosed first (which agents emit findings, which are refused and why), then fixed under this contract.

### 18.41 The tier of a count: settled (owner, 2026-11-07, recorded by session d4214fd8)

Supersedes 17.9's superseded-note and 18.40 item 5. Question asked, with both prior records shown side by side: "Two sessions recorded opposite answers from you on counts. You told this session \"database\". Another session recorded you saying agent 8's Ensembl transcript count and GTEx dominant-tissue count should be computational_prediction (MANE UTR/CDS lengths stay database). Which should apply to counts in agents 8 and 14?" Owner's choice, verbatim: **"Database for all counts"**, whose stated meaning was: "Counts read off curated records (agent 8's transcript/tissue counts, agent 14's trial counts) are filed as database facts. Our own classifications, such as agent 14 sorting why a trial stopped, stay computational_prediction."

- **Agent 8:** its three dossier findings stay `database`, as built. No code change; any change toward `computational_prediction` for them is reverted.
- **Agent 14 (piece 8.3):** counts over registry records (`ct_landscape_counts`: by phase, status, sponsor class; counts in `ct_stop_reasons`) become `database`. Our stop-reason **class** (`stop_class`, `unclear` default) stays `computational_prediction` — it is a class we assign, which 18.0 keeps as ours. `TOOL_TIERS` and any per-field tiers follow.
- Unchanged: statistics (percentiles, enrichment, DE, docking scores) are `computational_prediction` and are not written to the dossier as database facts.

### 18.42 Agent 4 gets called: the CLI curates (piece 8.4, under 18.40 item 6)

Diagnosis (2026-11-07, verified by calling): the live dossier holds 9 findings because `curate()` has exactly one caller, `agents/pipeline.py:196`, reached only by `ask`. Subcommands for agents 5-13 build reports carrying findings, print them and discard them; 7 of the 9 rows came from a hand-written scratch harness. Separately, `cli._utcnow_id()` returns 12 hex characters (not a UUID), the CLI never calls `create_run`, and its logger has no `PostgresSink`, so CLI runs leave no `runs` row and no `run_steps` (a rule 6 gap, `ask` included), and the curator would reject every CLI finding as `invalid run id` anyway. And the curator's banned-word check refuses verbatim source labels: `Member of Reactome pathway "Establishment of Sister Chromatid Cohesion"` -> `Establishment`; `ClinVar classification: "Established risk allele"` -> `Established`.

Amends 18.22's "the CLI only builds dependencies, prints the result" — it now also records the run and hands findings to the curator. It still never changes what an agent decides.

1. **Every CLI run is a real run.** One helper in `cli.py`: `create_run` (UUID), a `StepLogger` with a `PostgresSink` on that id (plus `--log-file` as now), `finish_run` with status on exit, for every subcommand including `ask` (the pipeline keeps a caller's logger, so the caller's logger must carry the Postgres sink).
2. **Findings are curated by default.** After an agent returns, the CLI calls `curate(conn, embedder, report.findings)` inside a logged `guard:curate` step and prints accepted / rejected counts with each rejection's reason. `--no-curate` opts out. Applies to agents 5-13 and to gene_profile's `main`. Agents 1 and 14 emit none (by design). No gate changes: agent 5's human confirmation, agent 10's gene-filing gate (16.15), agent 11's pair gate and the `--hgnc-id` requirements stay; the `--hgnc-id` help text tells the truth.
3. **Curator wording: a verbatim source label is not our wording.** For `database`-tier findings, a double-quoted span is exempt from the curator's banned-word check only when it equals, whole and exact, a string value the producer recorded in the finding's payload (e.g. `pathway_name`, the ClinVar classification). Reuse `bioagents.tools.evidence.span_is_evidence` (18.38) or its rule; never a substring match. Tests: accepted twins for both strings above, and refused twins chosen adversarially — a banned verb outside the quote beside an exempt quote; a quoted span that is only part of a payload value; a quoted span not in the payload; `unsafe`/`established` hiding behind an exempt shorter word.

Not in this piece (owner decisions): registering genes beyond the 7 starters (findings for other genes are refused as `unknown gene`); making dossier chunks retrievable; gene_profile re-filing a fact another agent already filed under its own `source_agent`.

### 18.41a Correction: the count tier is UNRESOLVED (2026-11-07, session d4214fd8)

**SETTLED 2026-11-07, after this paragraph was written: the count tier is `database`. See 18.39 and 18.46. The hold below is lifted; agent 8 stays as built and no tier changes.** The record of how it was resolved follows, kept because two sessions got contradictory answers and that is worth not repeating.

18.41 is not settled. Session fa reports that it put the same question to the owner minutes later, also showing both records side by side, and the owner chose the split (MANE UTR/CDS lengths `database` and written; Ensembl transcript count and GTEx dominant-tissue count `computational_prediction` and not written; same pass for agent 14). The owner has therefore been shown both records twice, by two sessions, and answered differently each time. Until the owner settles it once, in one thread: no session changes any count's tier; agent 8 stays as built (`database`); piece 8.3 (agent 14 counts) is built on a branch but **not merged**. The dossier is append-only, so a wrong tier written now cannot be removed.

### 18.43 Owner decisions, 2026-11-07, second round (recorded by session d4214fd8)

Asked in one dialog, after the floor chart (claude.ai/artifact/D6ztUAtHsnvLoqWFUR3TGk) and the agent 12 weights research had been shown. Owner's choices, verbatim option labels:

1. **Relevance floor: "0.68 (Recommended)".** `DEFAULT_RETRIEVAL_MIN_SCORE` becomes 0.68, measured (not a guess) on 2026-11-07 against the live index: 0% of 900 junk/question pairs pass, 7 of 10 unanswerable in-domain questions return empty, 100% of 139 labelled relevant hits kept; lowest relevant hit seen 0.711. The value is **specific to `BAAI/bge-large-en-v1.5`**: the comment says so and says to re-measure after a large ingest or an embedder change. It no longer carries the UNCALIBRATED label; it carries "measured 2026-11-07, n=45 questions, one labeller". Keyword hits in `hybrid_search` still bypass the floor (unchanged, recorded).
2. **Tier of a count: "All counts = database"** — asked a second time as a final answer "to settle it for every session", with both options and consequences shown. This closes 18.41a: 18.41 stands. Agent 8 unchanged; piece 8.3 (agent 14 counts `database`, `stop_class` and per-class counts `computational_prediction`) is merged once its tests are updated.
3. **Agent 12 weights: "1. Genetics-first".** `target_rank_weights` = `genetic_association` 0.6, `animal_model` 0.15, `affected_pathway` 0.1, `expression` 0.1, `literature` 0.05, `clinical` 0. And the defect found: Open Targets 26.09 has **no `known_drug` datatype** (verified live over 4,000 AD/PD rows; it is `clinical`), so the shipped 0.25 weight read 0 for every target and every statement falsely said "no known_drug evidence". `known_drug` is replaced by `clinical` everywhere (weights, `COMPONENT_DATATYPES`, statements, tests and fixtures). A weight of 0 still shows the datatype's score on every row, labelled unweighted; a statement never says a datatype is absent when Open Targets returned it. Weights stay labelled UNCALIBRATED (no fit to outcomes). Not decided, left as is: `ot_max_associations = 25` (TREM2 is Open Targets' #28 for AD and never reaches the ranking).
4. **New genes: "Yes, auto-register (Recommended)".** Before curating, a finding's gene is registered in `genes` from the HGNC-verified `GeneIdentity` the agent already resolved (HGNC id, symbol, Ensembl id, UniProt id, aliases). Only an identity that came from HGNC resolution may register a gene — never a bare symbol from model text. Registration is insert-only (never updates an existing gene row) and logged as a step. Piece 8.5, after 8.4.

## 19. Wave 9: agents 17, 18 and 19, the shared citation check, and the tissue ranking (owner, 2026-11-07)

Recorded by session biotech-ai-agents-d0. Owner's instruction, verbatim: "Build Agent 17,18,19 running through the whoel entire subagent processs to build it. We dont need to buidl the web API and simple website - keep agent 17.18.19 running throughotu the ntir enight,a dn cleanup idoing the merge the eight copies of the citaiton chekc into one aswelll, adn fixi the odd tissue rnaking". Source research: `research/05-design-critic-orchestrator-evals.md`.

Owner's answers to the four questions asked (verbatim option labels chosen):
- Agent 18: **"Crossref + Europe PMC, block (Recommended)"**: free retraction checks via Crossref (polite pool, `mailto` = `NCBI_EMAIL`) and Europe PMC; a `blocker` stops agent 19 from finalising a report and lists why.
- Agent 19: **"$1, 40 steps, 8 calls"**: new ledger table (migration); hard stop at about $1 of Claude usage, 40 steps and 8 specialist-agent calls per report; specialists run one at a time; output is a markdown report file; simple questions skip orchestration and go to agent 2.
- Agent 17: **"No protocol sites; 4 assays (Recommended)"**: no protocols.io or Bio-protocol (terms ban automated downloading); methods come from our literature index; curated controls for microglia phagocytosis, iPSC neuron viability, qPCR and ELISA; power with statsmodels (already a dependency); RNA-seq power via a Python approximation, labelled as such.
- Checkpoints: **"No pauses except cloud spend (Recommended)"**: runs end to end; the only hard stops are anything needing cloud GPU (agents 6 and 10 cloud paths; none exist today) or exceeding the budget. Every report is saved.

Rules that bind every piece in this wave (in code, not prompts): all calculations are `computational_prediction`; agents 17 and 18 write nothing to the dossier; agent 19 writes no dossier findings itself (specialists' own findings still go through agent 4 as today); every literature claim goes through the shared citation check (19.6); wording guards each get an accepted twin in tests (18.32); every number shown to a model is rounded to 4 significant figures with stored values at full precision, and displayed values match only by equality (17.8, 63f89cd); Claude 5.x rules (CLAUDE.md) and the strict-tool budget (15.13, 18.24) hold; no new dependency (numpy, scipy, statsmodels, pandas, httpx are already approved).

### 19.1 Piece 9.1: agent 17 calculation layer (`src/bioagents/design/`)
- `power.py`: `power_sample_size(test, effect_size, alpha, power, ratio, alternative, n_biological=None)` over statsmodels `TTestIndPower`, `TTestPower`, `NormalIndPower`, `FTestAnovaPower`, `GofChisquarePower`; exactly one of effect_size / n / alpha / power is solved (pydantic validator enforces exactly-one-None); effect_size > 0; alpha in (0, 0.2]; power in [0.5, 0.99]; n is rounded **up**; a failed or non-finite solve raises and is never returned as a number; every result carries a sensitivity table (effect sizes x0.5, x0.75, x1, x1.25 of the input). `n_biological` and `n_technical` are separate; power uses `n_biological` only.
- `effect_size.py`: conversions (Cohen's d from means/SD, from t and n, odds ratio to d, proportions to Cohen's h). A published effect size needs `source_chunk_id` + verbatim quote (checked by the shared citation check) or `assumed=true`; when both a published and an assumed value exist, the smaller is used and the choice stated (published effects are inflated).
- `rnaseq_power.py`: a negative-binomial approximation for one gene (inputs: mean count, dispersion, fold change, alpha, power; output n per group), clearly labelled "approximation, not a simulation (no RnaSeqSampleSize/PROPER)"; refuses outside sane ranges.
- `plate.py`: seeded randomised plate layouts (96/384 wells, edge-well exclusion option, blocking by condition), pure numpy, reproducible from the seed.
- `controls.py`: a static, versioned controls checklist for exactly four assays: microglia phagocytosis, iPSC-neuron viability, qPCR, ELISA (positive, negative, vehicle, technical and normalisation controls; blinding and randomisation notes). Marked "curated by the coordinator 2026-11-07, needs domain review".
- `tools.py`: registry tools `power_sample_size`, `effect_size_convert`, `rnaseq_power_approx`, `plate_layout`, `controls_checklist`; argument validation, provenance, step logging, output budget per `write-a-tool`.

### 19.2 Piece 9.2: agent 18 check layer (`src/bioagents/critic/`)
- `retraction.py`: `check_retraction(doi=None, pmid=None)` via Crossref `works/{DOI}` (`update-to` entries with type retraction / expression_of_concern / correction, source publisher or retraction-watch) and Europe PMC search (`pubType` containing "retracted publication"). Status is one of `retracted`, `expression_of_concern`, `corrected`, `none_found`, `unknown`; `none_found` requires both sources to answer and agree; any failure is `unknown`, never `none_found`. Crossref polite pool (`mailto` from `NCBI_EMAIL`), backoff on 429, cached per DOI. New hosts `api.crossref.org` and `www.ebi.ac.uk` go on the HTTP allow-list. Blank, "unavailable" or 0 DOIs are normalised away. Cite "Crossref / Retraction Watch" when the source is retraction-watch.
- `stats_checks.py`: `recompute_p(test, statistic, df1, df2=None, two_sided=True)` (t, F, chi2, z via scipy) returning the recomputed p and whether a reported p is consistent at the reported precision; `grim_check(mean, n, decimals)`; `adjust_pvalues(pvals, method)` (statsmodels `multipletests`). A discrepancy is "possible inconsistency", never misconduct.
- `audit.py`: `tier_and_wording_audit(statements)` (pure code: prediction presented as fact, causal or overclaiming words, a `computational_prediction` stated without "predicted/computed"); `check_independence(items)` flags two pieces of evidence as non-independent only on an exact shared DOI, PMID, dataset accession or cohort name.
- `contradict.py`: `find_contradicting_evidence(claim_text)` builds opposing and null-result queries over the existing hybrid search (all tiers, tier shown), returns candidate chunks; stance is the model's job but every counter-claim it keeps must pass the shared citation check. With nothing found the wording is "no contradicting evidence found in the indexed corpus of N documents", never "none exists".
- `tools.py`: registry tools for all of the above.

### 19.3 Piece 9.3: agent 19 ledger and specialist adapters (`src/bioagents/orchestrator/`, migration `0007_ledger.sql`)
- Migration 0007: table `ledger_entries` (id bigserial, run_id uuid references runs, kind text check in (`chunk_ref`, `computation`, `metadata`, `critique`), source_ref text, claim_text text, quote text null, evidence_tier text check in the three tiers, produced_by text, verified boolean not null default false, verification text null, parent_ids bigint[] default '{}', created_at timestamptz default now()); index on run_id. Append-only (no UPDATE except setting `verified`/`verification` once from false, enforced by a trigger as 0003 does for the dossier).
- `ledger.py`: append, verify (code only), query by run.
- `adapters.py`: one adapter per specialist (agents 2, 5, 6, 7, 8, 9, 11, 12, 13, 14, 17, 18; agent 10 local Vina only; none uses cloud GPU) turning the existing entry point (`answer_question`, `analyse_genomics`, ... as wired in `cli.py`) into a typed `AgentResult` {agent, status, summary, ledger_ids, cost_usd, steps, error}. Each verified claim or computation the specialist returned becomes a ledger entry. A specialist refusal is a normal result. No adapter re-implements a specialist's logic.

### 19.4 Piece 9.4: agents 17 and 18 agentic layers (`agents/experiment_designer.py`, `agents/hypothesis_critic.py`)
- Agent 17: input a hypothesis (and optional gene); retrieves `methods`/`results` chunks before choosing assay and effect size; tools from 19.1 plus `vector_search`, `get_chunk`, `dossier_lookup`, `submit_plan`. The plan (preregistration-style: hypothesis, design, biological vs technical n, controls, randomisation/blinding, analysis fixed before data, assumptions) is checked in code: every number references a tool result (row-scoped, 17.6 rule), every literature statement passes the shared citation check, an effect size without a source says "assumed, no source" and shows the sensitivity table, wording is "proposed", never "optimal"/"proves". Statuses: `ok`, `refused`, `max_steps`, `error`. Output is a proposal only; nothing runs.
- Agent 18: input a claim or a report (list of statements with citations); tools from 19.2 plus retrieval; `submit_critique` with items {target statement index, check, severity in `blocker`/`major`/`minor`/`info`, finding, required_fix, evidence}. Code enforces a mandatory checklist before accepting: every cited document retraction-checked (status recorded, `unknown` allowed but stated), every number re-found in its citation or flagged, tier/wording audit run, contradicting-evidence search run. A retracted cited paper or a citation that fails the shared check is a `blocker` by rule (code assigns it, the model cannot downgrade). The critic may only downgrade, flag or request evidence; it adds no new facts except counter-evidence that passes the citation check.

### 19.5 Piece 9.5: agent 19 orchestrator (`agents/orchestrator.py`, CLI `report`)
- Routing first, in code plus one cheap call: a single factual literature question goes straight to agent 2 (no orchestration). Otherwise a plan of 1-8 tasks, depth 1, specialists run sequentially through the 19.3 adapters.
- Budget, enforced in code from the run's measured usage: stop at about **$1** (Settings `report_max_usd = 1.0`), **40** steps (`report_max_steps`), **8** specialist calls (`report_max_specialist_calls`); a stop writes what is done plus a "Not completed" section. Duplicate specialist calls are served from the run's cache. Any task that would need cloud GPU is refused (none exists today).
- Synthesis: report sections are drafted from ledger entries; every sentence with a number, gene symbol or causal verb carries a verified `[L<id>]`, otherwise it is removed and logged; numbers must appear in the cited entry. Agent 18 then critiques the draft; any `blocker` means the report is **not finalised**: it is saved as `BLOCKED` with the blockers listed. Otherwise the final markdown report (Nature-style numbered references from agent 3's formatter; "Computation n" notes for computational entries, labelled computational predictions) is written to `reports/<run_id>.md` (gitignored) and returned. Models: orchestrator and writer `reasoning_model`, specialists as configured.

### 19.6 Piece 9.6: one shared citation check (cleanup)
Replace the eight light `_citation_failure` copies (literature_qa, variant_interpreter, singlecell_analyst, pathway_analyst, docking_agent, medchem, trials_analyst, target_prioritiser) with one shared function in `agents/citation.py` (or `tools/citations.py`) built on `verify_claim`, used by those eight agents and by agents 17-19. Behaviour is the **strict union** of today's checks: retrieved chunk/document ids, verbatim quote at <= 40 words, metadata-only rule, evidence-tier check (a `literature` claim cites literature-tier chunks only), and `numbers_supported`. Nothing an agent rejects today may be accepted afterwards; any newly rejected case found by the existing tests is listed for the coordinator, not silently "fixed" by loosening. Coordinated with the other sessions before editing their files.

### 19.7 Piece 9.7: tissue ranking (cleanup, `singlecell/expression_atlas.py`)
Live: MAPT's body-wide tissue ranking put "chest" first and brain second, because tissues are ranked by fraction of expressing cells and small or developmental datasets (e.g. fetal neuroblasts in a chest sample) float up. Fix in code, no hardcoded gene or tissue: rank tissues by the **Wilson 95% lower bound** of fraction expressing (penalises small denominators), require a minimum total-cell floor per tissue (Settings `atlas_min_tissue_cells`, default 5,000, stated in output), and if the WMG API supports filtering to adult development stages (verify live; do not assume), offer it and record which was used. Each tissue row states its cell count. Acceptance (live check, reported, not hardcoded): for MAPT and APP the brain ranks in the top 3; report the before/after top 5 for MAPT, APP and TREM2.

**19.6 amendment (session biotech-ai-agents-d0, 2026-11-07, from session fa's review before building).** The eight copies are lighter than `verify_claim`: merging adds the tier check, `numbers_supported` and the metadata-only rule to eight agents at once. Two sharp edges are handled inside piece 9.6, not discovered later: (1) `numbers_supported("APOE4 carriers", ["APOE e4 carriers"])` is False today, so a digit inside an identifier (gene/allele labels such as APOE4, ε4, H21.33, accession-like tokens) must not count as a number for that check; this label fix lands **before or with** `numbers_supported` reaching the eight agents, with tests for the APOE4/ε4 case and accepted/rejected twins; (2) the tier check becomes live where agents relied on the search default `("literature",)`; every failure this surfaces is reported to the coordinator as "revealed", not loosened. Also for every wave-9 piece: a test now sweeps every registered tool and field description through agent 6's wording guard, so descriptions must not contain "proves", "established", "validated" or "proof". The retrieval floor may move from 0.25 (owner decision pending); build and test against 0.25, calibrate nothing to it.

### 18.44 Owner decisions, 2026-11-07, third round, and what the live agent 6 run showed (session d4214fd8)

Asked after the calibration research was shown. Owner's choices, verbatim option labels:

1. **Thin index: "10 papers + 50 chunks (Recommended)"** (piece 8.7). `_index_is_thin` treats a gene as covered only when it has **>= 10** distinct literature documents **and >= 50** literature chunks tagged with it. New settings `min_literature_documents = 10` and `min_literature_chunks = 50` (env `MIN_LITERATURE_CHUNKS`, `gt=0`). Measured 2026-11-07: SNCA had 5 documents / 12 chunks, all passing mentions in tau/amyloid papers, and retrieval returned 0 relevant hits; APP 17/116, TREM2 18/342, MAPT 21/293, APOE 34/566 answered well. The step log records both counts and both thresholds beside `thin`. A test pins the boundary both ways (accepted twin style). Still labelled a judgement bracketed by data (5 useless, 17 fine), not a fit.
2. **Redock: "Keep 2.0 Å, fix measurement (Recommended)"** (piece 8.8). `redock_rmsd_max_a` stays 2.0 Å, now labelled "field convention (Trott & Olson 2010; PoseBusters 2024), measured on our setup 2026-11-07: 6 of 7 complexes pass, 0.42-1.74 Å". Fixes: (a) RMSD is **symmetry-aware** (graph-isomorphism atom matching, RDKit already a dependency; report the symmetry-aware value as the verdict value and the file-order value beside it); (b) the control runs at **two seeds** and refuses only if **both** exceed the threshold, both values recorded; (c) the measured RMSD, seeds and exhaustiveness are shown next to the verdict; (d) the multi-copy defect: for 2HYY (four STI copies) identical settings gave 1.97 and 2.17 Å — `box_from_ligand` sees all copies while `ligand_from_structure` picks one; the box and the reference ligand must be the same copy, chosen deterministically and named. No new dependency (PoseBusters not added).
3. **Live check of piece 8.2 (2026-11-07):** agent 6's trimmed registry (57 properties, every margin met) was **still refused** by the live API with every tool strict; 18.25's runtime fallback dropped `evaluate_claim` then `vector_search` and the run continued. So the trim reduced build-time downgrades from 6 to 0 and live downgrades to 2, not 0: the grammar limit binds below the 60-property ceiling for this registry, as 18.31 found for agent 5. Recorded, not chased further now.
4. **Defect found by the same live run (piece 8.9):** asked about E340 (a mature-numbering name; canonical is E379), the numbering guard correctly failed E340 inside the loop, but `submit_report` refused `status="refused"` six times with "refused needs a failed numbering check in this run", so the run ended `error` instead of reporting the refusal it had correctly reached. Debugger to find why an in-loop failed check is not counted.

**19.7 amendment (coordinator decision, session biotech-ai-agents-d0, 2026-11-07, for owner review).** The builder's live check found the Wilson bound and the 5,000-cell floor work as designed but do not cure the ranking: the tissues above brain are large **disease** samples ("chest" is one HTAN neuroblastoma tumour dataset whose "neuroblasts" are tumour cells; "chest wall" is two cancer datasets with "malignant cell" types). The WMG API has no working development-stage filter (every non-empty value returns HTTP 500; recorded in the module docstring), but `filter.disease_ontology_term_ids: ["PATO:0000461"]` (normal) works. Healthy-only, live: MAPT brain 1st, APP brain 2nd. Decision, under the owner's instruction "fixi the odd tissue rnaking": the body-wide view **defaults to healthy tissue (`PATO:0000461`, normal)**, applied to both the expression query and the annotation lookups (`filters_body`) so the within-tissue view matches; a `include_disease=True` option restores the pooled view; every result states which was used ("healthy donors only" or "all disease states pooled"). This is the same data source and endpoint, no new dependency. Disease comparisons stay agent 5's and agent 9's job.

### 18.45 Auto-registered genes: symbol only, and short or common-word symbols do not tag papers (owner, 2026-11-07, session d4214fd8)

Raised by the review of piece 8.5: HGNC aliases copied in automatically would tag literature chunks wrongly (the tagger, `ingest/tagger.py`, matches every symbol and alias case-sensitively as a whole word), and the curator's literature check accepts a finding when a cited chunk carries the gene's tag — so e.g. a PSEN1 alias "FAD" would let a quote about the cofactor be filed under PSEN1 in the append-only dossier. Owner's choices, verbatim option labels:

1. **"Symbol only (Recommended)".** Amends 18.43 item 4: a gene registered automatically stores its HGNC id, symbol, Ensembl id and UniProt id with `aliases = []`. Aliases are added only by hand, as for the 7 seeded genes.
2. **"Register, don't tag (Recommended)".** A gene whose symbol has 3 or fewer characters, or is a common English word (a short fixed stoplist in code, e.g. SET, MAX, REST, CAT, CAMP, WAS, CAPS, IMPACT, PIGS, MARCH, SEPT-style dated names), is registered and its findings filed normally, but the tagger never tags a chunk by that symbol. Applies to every gene in `genes`; none of the 7 seeded symbols is affected (all longer than 3 characters and not words) — a test asserts that.

Also from the review, fixed without the owner: a gene is registered only if at least one of its findings passes the database-free checks; `_curate_profile` reuses `cli._curate_report` instead of re-implementing its order and labels; the UniProt pattern is imported from `genomics/ids.py`, not copied; `_hgnc_verified_gene` fetches by exact id only.

### 19.8 Coordinator decisions from the wave 9 review (session biotech-ai-agents-d0, 2026-11-07, for owner review)
- **Agent 2's direct route in agent 19 gets a retraction check.** A simple literature question routed straight to agent 2 is not reviewed by agent 18 (cost), but before it is finalised every cited document is run through `critic.retraction.check_retraction` (code only, no model call). A `retracted` citation blocks it (saved as `.BLOCKED.md`); `unknown` is stated. This applies the owner's "Crossref + Europe PMC, block" to every finalised report.
- **Identifier matching stays case-insensitive** in the shared citation check (session dd asked for "Trem2"/"TREM-2" to support "TREM2"), recorded as an accepted loosening against the old exact comparison: a statement about human TREM2 is supported by a quote using mouse-style "Trem2". The bare allele form is narrowed: "ε4"/"e4" matches only "ε4" or lowercase "e4", never "E4" (e.g. an E4 ligase). Owner may ask for case-sensitive matching instead.
- **Report sentences are reviewed only when they make a claim.** Sentences with no `[L<id>]` marker passed the guard because they carry no number, gene symbol or causal verb; they are not sent to agent 18 as uncited literature statements (that blocked nearly every report).

### 19.9 Wave 9 live runs and the open cost decision (session biotech-ai-agents-d0, 2026-11-07)
- **Agent 17 live** ("TREM2 agonism increases microglial phagocytosis of amyloid-beta in human iPSC-derived microglia"): `ok`, a two-arm plan, n_biological 26 per group with 3 technical wells, effect size d = 0.8 labelled "assumed, no source" with the sensitivity table (about 100 per group at half the effect), curated phagocytosis controls.
- **Agent 18 live** ("TREM2 variants such as R47H increase the risk of Alzheimer's disease"): `ok`, verdict `pass_with_issues` (uncited claim flagged major; supporting passages found; a null result on cognition correctly not read as contradicting a risk claim; contradiction search over 70 indexed documents).
- **Agent 19 live**, three runs on "Is TREM2 a good therapeutic target for Alzheimer's disease?". Run 1 found and led to fixes for wrong adapter clients (single-cell, variant, transcripts), agent 12 entries without the target/disease, a $1.47 overrun, and agent 2 failing the identifier rule; run 2 hit the 40-step cap with $0.25 spent (fixed with a step reserve and a failure reason naming the token); run 3 stopped at $0.70 with the next Opus critique call projected at $0.41. The cap now holds; drafting succeeds; **the review does not fit**.
- **Why, and the decision for the owner:** specialists on Haiku cost $0.02-0.07 each; the planner, writer and critic on `reasoning_model` (Opus, $4/$20 per M) resend their whole conversation every call with no prompt caching, so one critique alone is about $0.8. Options: (a) turn on prompt caching for the static system + tools prefix (Anthropic cache reads bill at a fraction of input; needs a change in the shared LLM client and in `call_cost_usd`); (b) raise `report_max_usd`; (c) run agent 18 inside reports on `agent_model`. None is applied; the cap is enforced as approved.

### 19.10 Prompt caching: the owner's answer to 19.9 (session biotech-ai-agents-d0, 2026-11-07)
Owner, verbatim, 2026-11-07: "report cost um just do prompt cachign". Option (a) of 19.9; `report_max_usd` stays $1 and agent 18 stays on `reasoning_model`.

- **Measured basis.** Run 3 (`96a1e9af`) spent $0.70, of which $0.45 was input billed at the full rate (Opus planner/writer 92,537 input tokens = $0.37; Haiku specialists 780,845 = $0.08) and $0.25 output. No call read a cache (`cache_read_tokens` 0 on all 25 calls). A tool loop resends its whole conversation every call, so most of that input is a repeated prefix.
- **`LLMRequest.cache: bool = True`** (section 4 gains one field). `AnthropicClient.complete` sends top-level `cache_control={"type": "ephemeral"}` when it is true: automatic caching, 5-minute TTL, the API placing the breakpoint on the last cacheable block and moving it forward as the loop grows. Every agent's loop gets it, not only agent 19's. No explicit block markers, no 1-hour TTL, no beta header. A prefix below the model's minimum (512 tokens on the 5.x models) is silently not cached; that is not an error.
- **Cost estimate uses the documented cache rates** (`orchestrator.models`): `CACHE_READ_INPUT_MULTIPLIER = 0.1`, `CACHE_WRITE_INPUT_MULTIPLIER = 1.25`, replacing the 1.0 / 2.0 upper bounds that 19's first build used because CLAUDE.md lists no cache rates. Source: Anthropic's prompt-caching documentation, checked 2026-11-07 (reads 0.1x on `claude-haiku-5-5`, 0.05x on `claude-opus-5-5`, 0.025x on `claude-fable-5-1`, so 0.1 is exact or an upper bound for each; 5-minute writes 1.25x on all three). `input_tokens` from the API is the uncached remainder only, so the three fields are summed, never double-counted.
- **Projection priced at the write rate.** `Budget.projected_cost` prices the loop's previous total input (and `FIRST_CALL_INPUT_TOKENS` for a first call) at `CACHE_WRITE_INPUT_MULTIPLIER` (1.25x) the input price, plus `max_tokens` at the output rate. 1.25x is the most an input token can cost with caching on (a first call writes everything; a tool call longer than 5 minutes expires the cache and the next call rewrites the prefix), so the projection stays an upper bound on the prefix it measures (code review of b291398 caught the first draft pricing it at 1.0x). It still does not see the tool results appended since the last call, as before caching.
- **Live run 4 (`8a02160e`, same question, before the projection amendment): caching works, and does not make a reviewed report fit $1.** Haiku specialists read 866,521 tokens from cache (written 193,504; uncached 54) and cost $0.05 against $0.10 in run 3. The Opus planner and writer did not get cheaper ($0.62): each of their loops is one or two calls, so almost everything is a fresh 1.25x write (the draft call alone wrote 37,074 tokens) and there is little to read back. The run stopped at $0.67 with the next Opus call projected at $0.54, most of it the 16,000-token `max_tokens` allowance at $20/M ($0.32), against actual Opus outputs of 500-4,200 tokens. **Still an owner decision**: raise `report_max_usd`, run agent 18 (and/or the writer) on `agent_model` inside reports, or lower `max_tokens` for the Opus calls (which shrinks the projection, not the spend).
- **What could break.** A per-request value in a system prompt or a non-deterministic tool list would make every call a write (1.25x) with no reads, raising cost; the live run checks `cache_read_tokens > 0` on a loop's later calls. A platform without automatic caching would reject the top-level field (we call the Claude API only).

### 19.11 Report planner and writer on Sonnet; reports of about 15 sentences (session biotech-ai-agents-d0, 2026-11-07)
Owner, verbatim, 2026-11-07, choosing from the combined list of cost options (smaller Opus `max_tokens`, Sonnet planner/writer, shorter reports, summary-only critique, $1.50 cap): "Change it to sonnet shorten reprots to about 15 sentneces". Not chosen: the `max_tokens` cut, the summary-only critique and a higher cap. `report_max_usd` stays $1.

- **`Settings.report_model = "claude-sonnet-5-5"`** (env `REPORT_MODEL`) runs agent 19's planning and drafting loops, which were on `reasoning_model`. The routing call stays on `agent_model`; **agent 18's review inside a report stays on `reasoning_model` (Opus)**, since the owner named only the planner/writer change. Other agents are unaffected.
- **Price:** `claude-sonnet-5-5` = $2 / $10 per M tokens in `model_prices_usd_per_mtok`, from Anthropic's model documentation, checked 2026-11-07, and now recorded in CLAUDE.md's model routing. Cache reads $0.20 = 0.1x, so 19.10's multipliers are exact for it. Without the price the budget would fail closed on the first call.
- **Sonnet 5.5 API rules:** the same 5.x rules as the other models (no sampling parameters, no forced `tool_choice`, assistant content replayed verbatim); we never send `thinking`, so its `{type: "disabled"}` 400 cannot arise. Thinking blocks are tied to the model, and each loop uses one model throughout.
- **`MAX_REPORT_SENTENCES = 15`** caps the draft (`submit_draft`'s schema and shape check, the writer's prompt) and the sentences code keeps (`guard_sentences`, including the listing written on a budget stop and on the agent-2 route). `MAX_REVIEW_STATEMENTS = 25` stays as agent 18's own limit; a module assert keeps 15 <= 25. `MAX_SUMMARY_SENTENCES = 6` is unchanged and counts within the 15.
- **Effort:** the plan and draft loops send no `effort` unless `REPORT_EFFORT` is set (20.5), so the model runs at its own API default. **This default changed under us:** Sonnet 5.5 defaults to `high`, but Sonnet 5.6 -- the model the owner approved on 2026-12-29 -- defaults to `medium`. The upgrade was priced identically and read as a like-for-like swap, so nobody noticed it moved the planner and writer down one effort level. Whoever measures effort takes the default from the live API reference, never from this line. Not changed without the owner; the live run checks that draft-call output stays well under the 16,000 `max_tokens`, since a draft cut off at `max_tokens` ends as `error` ("no accepted draft"), not `budget_stopped`.
- **What could break:** a weaker writer may drop more sentences to the citation guard (they are removed, never kept unverified); a report with many specialists now has fewer sentences per topic.
- **Live run 5 (`bb35d8d9`, same question): the writer is cheap, the Opus review is not.** Sonnet planner + writer $0.17 over 6 calls (outputs 722-4,994 tokens, all well under `max_tokens`; cache reads on every later call), Haiku specialists $0.05, agent 18 on Opus $0.45 over 3 calls (its third call wrote 50,737 new tokens of tool results, $0.30). Stopped at $0.67 with the fourth Opus critique call projected at $0.65 (66k input at 1.25x plus 16,000 `max_tokens` at $20/M). The owner then chose 19.12.

### 19.12 Agent 18 on Sonnet (session biotech-ai-agents-d0, 2026-11-07)
Owner, verbatim, 2026-11-07, choosing from: critic on Sonnet / cap $1.25 / leave it: "Put the crtici on Sonnet".

- **`Settings.critic_model = "claude-sonnet-5-5"`** (env `CRITIC_MODEL`) runs agent 18's loop (`hypothesis_critic.critique`), **everywhere it runs**: standalone and as the review inside agent 19's reports. Read as the critic itself rather than only its in-report use, since the owner said "the critic"; set `CRITIC_MODEL=claude-opus-5-5` to restore Opus. `reasoning_model` (Opus) is now used only by agent 5's statistics-method choice.
- Same Sonnet notes as 19.11 (price, no `thinking` sent, and the same silent effort change from `high` to `medium` when the critic moved from Sonnet 5.5 to 5.6). Agent 18's own code verdicts (retraction or failing citation blocks) do not depend on the model.
- **Live run 6 (`ecc3249c`, same question, everything at 2bb77f6): the first finalised, reviewed report. Status `ok`, $0.39, 28 model calls, 4 specialists.** Sonnet (planner, writer, agent 18) $0.36 over 10 calls, max output 4,490 tokens; Haiku specialists $0.03. Agent 18 returned `pass_with_issues` and was not a rubber stamp: it flagged the summary's registry sentence as a **major** citation issue (the statement reached it without a citation, see below), and its first `submit_critique` was refused by code for citing database-tier chunks as literature, then fixed. Code removed 4 unsupported sentences before the review.
- **Two gaps the run exposed, not fixed here:** (1) a ledger entry backed by a tool record (`tool:ct_stop_reasons:...`, database tier) reaches agent 18 with no citation, because `review_statements` maps only chunk-backed entries to quotes, so a correctly sourced registry sentence is flagged "cites no record"; (2) the report markdown does not render agent 18's items, only the verdict, so a reader sees "pass_with_issues" without the issues.

### 19.13 Agent 18 sees database records; reports show agent 18's items (session biotech-ai-agents-d0, 2026-11-07)
Owner, 2026-11-07, approving the two gaps from live run 6 and the batch in one message ("Work on all of tis supping out subagetns in a seerate owrktree ... and once done merge e verythign to github").
- **`RecordCitation`** (`agents/claims.py`): `kind="record"`, `ledger_id >= 1`, `source_ref` matching `tool:<name>[:detail]`, `claim_text` (1-4000 chars, verbatim from the ledger), `evidence_tier="database"` only, no extra fields. A separate `records` field (at most 5) on `ReportStatement` / `TargetStatement`, so the shared `Citation`, the eight agents and the strict tool schemas are unchanged.
- Agent 19's `review_statements` attaches one record per database-tier `metadata` ledger entry with a `tool:` ref. Agent 18 re-reads each record (`prefetch_records`, parameterised SQL) and accepts it only when the row exists, belongs to this run, is `metadata`, tier `database`, verified, and its `source_ref` and `claim_text` match character for character; any other record is a citation failure and a **code blocker**, whose required fix names the record (not literature).
- **A record is never literature support.** A literature statement backed only by records is uncited (blocker). Coordinator rule: records may supply the numbers of a **database** statement only; a literature statement's numbers, and the `missing_numbers` it reports, come from its quotes and metadata values alone. Retracted and failing literature citations block exactly as before.
- **`OrchestratorReport.review_items`** (and `AgentResult.review_items`): `list[dict]` with keys `statement_index, statement, check, severity, finding, required_fix, origin`, ordered blocker > major > minor > info (unknown last); filled only when agent 18's review finished `ok`, empty otherwise. `render_markdown` writes "## Review by agent 18" (verdict and items, model text markdown-escaped, clipped 200/300) after "Not completed"; the "Blockers (agent 18)" lines are escaped too. Computational entries still reach agent 18 without evidence (not in scope).

### 19.14 CLI `report`, `design`, `critique` (session biotech-ai-agents-d0, 2026-11-07)
Owner, verbatim, 2026-11-07: "yes ea can buidl that - - the commands for agents 17-19", then this session was asked to do the whole batch.
- `report "<question>" [--out-dir DIR]` (agent 19; default `reports/` beside the repo, gitignored), `design "<hypothesis>" [--gene SYMBOL]` (agent 17), `critique "<claim>"` (agent 18). Each is a recorded run (runs row, step log, `--json`, `--log-file`), validates its text argument (non-empty, the agent's own length limit, agent 17's gene pattern) before any run row or model call, and prints agent 18's items in full with control characters removed.
- `report` **refuses to run without a runs row** (exit 1): agent 19's ledger references it, and an empty report would otherwise read as "nothing found". `blocked` and `budget_stopped` reports exit 1 with the runs row `error` and the report status in its output; a `blocked` critique verdict exits 1 with the runs row `ok`.
- Verified live: see 19.15.

### 19.15 Agent 19 cost confirmed, and 18.46's code items (session biotech-ai-agents-d0, 2026-11-07)
- **Cost:** four reviewed reports at 2bb77f6 (Sonnet planner, writer and critic; caching on): TREM2 $0.39 and $0.30, MAPT $0.44, APOE $0.41; all `ok`, finalised, verdict `pass_with_issues`; 28-32 of 40 model calls; 4 specialists each. `report_max_usd` stays $1 with headroom.
- **18.46 "Genuinely open", now closed in code:** (1) `Settings.embedding_dim` is the dimension search, the `vector_search` tool and ingest check against (embedder `dim` checked before embedding or SQL; `doctor` reads the `chunks.embedding` column's `vector(N)` and checks it against the setting and the embedder; the column itself is still `vector(1024)`, no migration). (2) `numbers_supported` and "APOE e4" were already fixed in 19.6. (3) Agent 6's mutation-effect guard catches named changes (R273H, p.Arg273His, A4V), past tense and raising verbs, and a pronoun subject in claims when a change was named earlier, without refusing measurement, confidence, numbering or construct sentences (A2A, T4L). (4) `predicted_instead_of_experimental_because` is explanation, not a claim: it is checked at message strength plus the pronoun rule, and a directly negated overclaim verb ("cannot confirm the contact") is forgiven unless re-asserted later in the sentence. Still open: Track B's `check_reward_signs()` in `ml/` before the RL rung (18.36); `agents/curator.py:432` and `critic/contradict.py` still use the module constant (the curator's check doubles as the column guard).

### 19.16 Readable default CLI output (session biotech-ai-agents-ea, 2026-11-07)
Owner, verbatim, 2026-11-07, after a first `ask` run printed INFO lines and JSON blobs: "Yes build it as a parallele session it shoudn't take too long and then udpate the github repo with th enew installion instructions accordinly". Amends 18.22's printing rules. **Presentation only: no agent decision, guard, exit code, runs row or curation changes.**
- **Default output is for a person.** Records print as sentences and `key: value` lines, never JSON. A verified claim reads `statement [1][2]`; a reference reads `[n] text` with its url on the next line; a dropped claim shows its statement and `dropped: <reason>`, after the references. **The only things not shown** are a verified claim's citation-guard ids (`citation_ids`, `document_ids`, `gene_ids`, and `ref_numbers`, which become the `[n]` marks; hidden only on a record that has `ref_numbers`, so a finding or a rejection with a statement prints every field) and a reference's `document_id`. A dropped claim prints everything else it carries after its reason, its citations and quotes included. A nested model doesn't repeat a field the enclosing report printed with the same value. Every other field is printed, `False` and `0` included, so 18.22's "a field is never dropped" stands. A multi-line value stays indented under its key, so model text cannot produce a line that looks top-level. Printing never raises on an odd value (an unset dataclass field, a value whose `==` raises).
- **Model and source text is sanitised** before printing: only printable characters, newlines and tabs, so an escape sequence in a finding cannot drive the terminal. It applies to the generic printer and to every custom print in the default output: curation rejections, gene/protein pair drops, agent 18's items (every field, not only `statement`), agent 19's removed sentences, and the non-model fallback.
- **`--json` is unchanged:** the complete model dump, ids included.
- **Reviewed** by `code-reviewer` (findings 1-3 and 8-9 fixed, each with a test and its accepted twin; 4 was covered by the 68 tests in `tests/test_cli_readable_output.py`; 5-7 recorded here) before landing.
- **Logs are opt-in.** Default level WARNING; `-v` INFO (progress logging: each tool call with its timing, each model API request; the full step log stays in `--log-file` and `run_steps`), `-vv` DEBUG. With no `-v`, library progress bars and chatter are switched off (`TQDM_DISABLE`, `HF_HUB_DISABLE_PROGRESS_BARS`, `TRANSFORMERS_VERBOSITY`, torch's macOS redirects warning) and agent commands print one progress line to stderr; `doctor`, `tools` and `--quiet` print none. The runs row and `run_steps` record everything regardless. `main()` is the process entry point, so these environment defaults are left in place for the rest of the process. Known and accepted: the progress line prints before a command's own argument checks, so a run refused at once (for example an empty `design` hypothesis) shows it and then exits 2.
- **Defect fixed:** `cli._llm(settings)` ignored `settings`; `AnthropicClient()` re-read `.env` relative to the current directory, so a run outside the repo root, or with `--env-file`, failed with "no Anthropic API key configured". It now passes `settings.anthropic_api_key`. When that setting is empty, `AnthropicClient` still falls back to the current directory's `.env`, as before; a key missing everywhere still ends as "no Anthropic API key configured". Verified by calling: the same `ask` from a worktree with `--env-file` failed before the fix and answered after it.

### 19.17 Agent 2's quotes-only rule, and three `verify_quote` boundary fixes (session biotech-ai-agents-ea, 2026-11-14)

Owner, 2026-11-13, approving the recommended fixes A and C after a live run dropped 4 of 6 claims: "I approve the changes". Fix B (running the support check inside `submit_answer` so the agent can repair a claim) was **not** approved and 12.4's flow is unchanged.

Diagnosis (run 772751eb, read from `run_steps`): all four drops were correct. Each statement was true of its chunk, but the agent quoted only part of the sentence it relied on, and the support check (12.4 step 5) sees only the quotes. One shortened quote was forced by a `verify_quote` false refusal ("...protective factors" against "factors.9").

- **A, agent 2 prompt** (`literature_qa.py`, after "That number rule..."): every fact must be in that claim's own quotes or metadata values; the check reads only those and drops the whole claim if any part is missing; quote the whole sentence if it has 40 words or fewer, otherwise each clause separately; add no qualifier the cited text does not state. Guidance only, nothing enforces it. Only agent 2's `ask` pipeline (`cite()`) runs the support check; agent 6 runs 12.4 steps 1-4 only (`verify_claim`), and its `structure/verdict.py:check_support` is an unrelated id-shape check, so no other prompt needs this rule (checked 2026-11-14).
- **C1, citation number after a word.** Amends the joiner rule in the `verify_quote` paragraph above: when the quote ends in a letter that is not a lone one-letter token, a `.` or `,` followed by a digit after the match is a boundary ("protective factors" verifies against "protective factors.9", "TNF-α" against "TNF-α.4"). Deliberate widening: "APOE" now verifies against "APOE.4", "Fig" against "Fig.7". Still refused: "5" in "0.5", "1" in "1,234", "IL" in "IL-6", "tau" in "tau.protein", "APOE" in "APOE4", "factors" in "factors9".
- **C2, lone letter.** The exemption is off when the final letter stands alone (preceded by whitespace, or the whole quote), so "the variant c" does not verify against "c.388T>C".
- **C3, a number cut at its `.` or `,`** (pre-existing; the code skipped the end check because the quote's edge was not a letter or digit, contrary to the rule above). A quote ending in digit + `.`/`,` is refused when a digit follows the match, and one starting with `.`/`,` + digit when a digit precedes it: "included 1," and ",234 patients" against "1,234", "p = 0." against "p = 0.05". Accepted twins: "was 5." and "was 5," at a sentence or clause end, the whole "1,234".

Tests: `tests/retrieval/test_quote_citation_number_boundary.py`, `tests/agents/test_literature_qa_quote_rule.py`, each refusal with an accepted twin, and each new condition mutation-checked (removing it fails tests).

### 18.46 What the earlier "owner-held" lists no longer hold (session biotech-ai-agents-fa, 2026-11-07)

Housekeeping, not a new decision. Six items recorded as open in 18.37/18.40/18.43 and in the "Owner-held, not fixed" paragraph of the audit section have since been settled or fixed, and those paragraphs were still being read as live. They are annotated in place as superseded and collected here so there is one place to land. Nothing in this section decides anything by itself; each line points at the section that does.

**Settled by the owner.**

1. **The retrieval relevance floor is 0.68.** Owner, verbatim, 2026-11-07, to this session: "regarding the retirvial floor calcualtion keep it at 0.68". Already in code (`config.py`, `DEFAULT_RETRIEVAL_MIN_SCORE = 0.68`, shipped in `bc0844e` by another session) and recorded in 18.43 item 1. The stale `0.25` has now been annotated in the two **interface** sections that still stated it — the `min_score` paragraph and the `vector_search` tool spec — which is the part that mattered: CONTRACT.md is the source of truth for interfaces, so a reader implementing from those lines would have built the floor at 0.25, where it is measurably inert (a recipe scores 0.362 against a TREM2 query). 18.40 item 3's "stays 0.25 until the owner picks a value" is marked superseded.

   Recorded against it, because this session argued the other way and was wrong: I measured 0.68 and reported that it "breaks retrieval for 2 of 5 real questions", recommending 0.50. That was a measurement error, not a judgement call — LRRK2 and GBA1 have **0 documents and 0 chunks** in the index, so their 0.634/0.640 scores were near-misses on unrelated content, not answers being cut off. Every *covered* gene best-matches above the floor (APOE 0.832, TREM2 0.790, MAPT 0.722) and junk never exceeds 0.389. The lesson for anyone re-measuring: check the index actually contains the gene before reading a low score as a floor problem.

2. **The tier of a count is `database`.** Owner, verbatim, 2026-11-07, to this session: "regarding database basically what I want you to do it for count tiering do database". Recorded in 18.39, agreeing with 18.41 and 18.43. Agent 8 stays exactly as built; no code changed. 18.42's "18.41 is not settled" hold is **lifted** and annotated as such. The history is kept deliberately: three sessions recorded contradictory answers on this one question in a single day, each in good faith, and the shape of that failure is worth not repeating.

3. **CI runs the Postgres tests.** Owner, 2026-11-07, recorded in CLAUDE.md's Decided list ("CI runs the whole suite including the Postgres tests"). Implemented and verified against 277 DB tests by another session. This closes the "the evidence-tier SQL clause is pinned by nothing CI runs" half of the audit paragraph.

**Fixed in code.**

4. **Agent 6's own system prompt is no longer refused by its own guard.** Was listed as owner-held with `banned_wording(SYSTEM_PROMPT)` returning `'proves'`. Fixed in `dc08285` by splitting the guard into two strengths (18.39): strict `banned_wording_in_claim()` with no exemption on every claim field, and forgiving `banned_wording()` only on `message` and our own fixed prose, where a banned word may be *mentioned* inside an instruction frame. Verified by calling at `47650a4`: `banned_wording(SYSTEM_PROMPT) is None`, and `banned_wording_in_claim("It is not the case that the mutation proves the interaction.")` returns `"proves"`. `tests/agents/test_structure_validator_wording.py` enumerates every module-level prose constant and all 77 registry tool and field descriptions, so a new description cannot be added without passing the guard.

   This was the **seventh** instance of one wording pattern matching two senses (18.32, 18.34). The generalisable part is not the patterns but the split: a guard applied to text that mentions a banned word *in order to forbid it* will refuse that text, and every mandatory caveat and system prompt does exactly that. The cheap check for any agent is to run its own `SYSTEM_PROMPT` and fixed caveat strings through its own guard and assert `None`.

**Owner-set judgement, decided — not open, and not placeholders.** These three carry no fit to outcome data and are labelled UNCALIBRATED in code for that reason, but the owner chose each one from options with their consequences shown, so "uncalibrated placeholder" is wrong and "owner-set judgement, not fitted" is right. The distinction matters: a placeholder invites the next session to change it, a decision does not. (Correction by session dd, 2026-11-07; the first draft of this section wrongly listed all three as still open.)

- **`min_literature_documents` / `min_literature_chunks` = 10 / 50.** Owner chose "10 papers + 50 chunks (Recommended)", 18.44 item 1. Bracketed by measurement: SNCA at 5 docs / 12 chunks returned 0 relevant hits, while APP 17/116, TREM2 18/342, MAPT 21/293, APOE 34/566 all answered well. Nothing was measured between 5 and 17 documents.
- **`redock_rmsd_max_a` = 2.0 Å.** Owner chose "Keep 2.0 Å, fix measurement (Recommended)", 18.44 item 2. Field convention (Trott & Olson 2010; PoseBusters 2024), measured on our setup: 6 of 7 complexes pass, 0.42-1.74 Å. The measurement fixes that came with it (symmetry-aware RMSD, two seeds, same ligand copy for box and reference) are the substance of that decision.
- **Agent 12's `target_rank_weights`.** Owner chose "1. Genetics-first", 18.43 item 3: `genetic_association` 0.6, `animal_model` 0.15, `affected_pathway` 0.1, `expression` 0.1, `literature` 0.05, `clinical` 0.0. The `clinical` weight of 0 is deliberate — it keeps the datatype's score visible on every row, labelled unweighted. Still open *within* this one: `ot_max_associations = 25`, left as is (TREM2 is Open Targets' #28 for AD and so never reaches the ranking).

**Genuinely open — MOSTLY CLOSED since this was written, see 19.15.** Four of the items below were fixed in code later the same day (19.15): `Settings.embedding_dim` is now what search, the `vector_search` tool and ingest check against; `numbers_supported` no longer reads "APOE4" as a number (19.6); agent 6's mutation-effect guard now catches a pronoun subject when a change was named earlier; and `predicted_instead_of_experimental_because` is checked at message strength as explanation rather than claim. **Still open:** Track B's `check_reward_signs()`, to be rebuilt in `ml/` before the RL rung (18.36), and two files that still compare against the module constant rather than the setting — `agents/curator.py:432` and `critic/contradict.py`.

**So, plainly: `Settings.embedding_dim` is read-only in practice.** Search, the `vector_search` tool and ingest honour it, but the dossier **write** path (`agents/curator.py:432`) still checks the module constant, and `chunks.embedding` is still `vector(1024)` — so changing the dimension needs a migration regardless, and a 768-dim embedding would be accepted by search and refused on write. Do not read 19.15 item 1 as "the setting now works end to end". The option, not taken unasked: have the curator read the column's own `vector(N)` the way `doctor` now does (session d0 is listing it to the owner as an option). Agreed between sessions d0 and fa, 2026-11-07, so that neither edits this paragraph behind the other.

Verified by calling at `c00e5a8`, not taken on report, and each with its accepted twin: `numbers_supported("APOE4 carriers showed increased risk.", ["Carriers of APOE e4 showed increased risk."])` is now `True` while a genuinely unsupported number is still `False`; the pronoun case refuses, while a measurement sentence ("8.2 Å with pLDDT 91") and a construct name ("A2A") both pass. That matters because every fix in this family is itself a widening — the twin is what shows the widening did not swallow the guard.

The original paragraph, as written:

**Genuinely open.** `Settings.embedding_dim` not in fact changeable (`search.py` and `ingest/store.py` compare against the module constant, not the embedder's `dim`), `numbers_supported` reading a gene label as a number ("APOE4" vs "APOE e4"), `_MUTANT_EFFECT_RE` blind to a pronoun subject, `predicted_instead_of_experimental_because` held at claim strength, and Track B's `check_reward_signs()` still to be rebuilt in `ml/` before the RL rung runs (18.36). CLAUDE.md's "Not yet calibrated" paragraph is being refreshed separately by session dd and is not touched here.

### 19.18 Track B dropped, cut-agent leftovers deleted, CI green, README rewritten (owner, 2026-12-16)

Owner, 2026-12-16: "push the test fix so the check turns green, make sure the git status looks clean, files from the two cut agents should be deleted, update the README ... lets stop with the training our own models alright so we can delete that thats another project for the future." Housekeeping only: **no agent, guard, tool, schema or migration changes.**

- **Track B (the model lab) is out of scope**, a possible separate future project. Deleted: `research/06-model-lab.md`, the `ml-experimenter` subagent and the hook's `ml-write` mode; CLAUDE.md's Track B section and its open items are removed. This supersedes every "rebuild `check_reward_signs()` in `ml/` before the RL rung" line (18.36, 18.46, 19.15): with no RL rung there is nothing to guard. If model training is ever started, in this repo or another, that check must be built before any reward-driven generator runs. `.gitignore` keeps its weights/checkpoint patterns.
- **CI was red from 2026-11-07 to 2026-12-16** on one test: `test_experiment_designer.py::TestReport::test_results_are_full_precision_while_the_model_saw_4_significant_figures` compared a root-finder result with `==`, and Linux gives `16.714722446954024` where macOS gives `...013`. The three full-precision checks now use `pytest.approx(rel=1e-12)`, eight orders tighter than the 4 significant figures the model sees, plus an assertion that the stored value is **not** the 4-figure rounding (the test's actual point). The lesson: a suite green on the laptop said nothing about CI for five weeks because nobody read the CI result; read `gh run list` before saying "green".
- **Cut agents' leftover files** (`src/bioagents/{patents,safety}/`, `tests/{patents,safety}/`, untracked, reappeared in the OneDrive folder after 18.36 deleted them from git) are deleted. Nothing imported them.
- **OneDrive flips file modes** (644 to 755) on every file; the local checkout now sets `core.fileMode false` so `git status` shows only content changes. Local config, not committed.
- **Reproducibility:** `requirements.txt` pins the exact versions of a clean install (`pip install -r requirements.txt -e .`), and CI installs from it; `pyproject.toml` keeps the minimum versions. `docker-compose.yml` sets `POSTGRES_DB: bioagents`, so a new volume needs no separate `createdb`. Verified 2026-12-16: a fresh clone into a new venv installs and passes the non-DB suite; migrations 0001-0007 apply to a brand-new pgvector container and every `doctor` check is `[ok]`.
- **README** rewritten for an outside reader: the biological problem, what each command answers and from which sources, install, sample commands, input and output, measured cost and speed, tests.
- **Second CI run (8dd0822) failed on two more tests, both fixed.** (1) The same float test had a fourth exact compare (`plan.sensitivity`), hidden before because pytest stops a test at its first failing assert; now `approx` too. (2) `test_vector_search_does_not_change_session_settings_for_later_statements` hard-coded pgvector 0.8's default `off` for `hnsw.iterative_scan`; CI pulls the latest `pgvector/pgvector:pg16` image, which is **pgvector 1.0.0, whose default is `strict_order`** (verified on the image, 2026-12-16; the local container is 0.8.7). App behaviour is unchanged, since `vector_search` sets `relaxed_order` itself for its transaction. The test now compares with the value before the call, and **commits instead of rolling back**: Postgres undoes any `set_config` on rollback, so the old test passed even with `is_local = false` (mutation-checked: it now fails with that mutation and passes without it).
- **2026-12-17: CI's disk filled during install.** On Linux the default `torch` wheel depends on several GB of NVIDIA CUDA libraries (`nvidia-*`, `triton`, `cuda-toolkit`); together with the rest of the stack that exhausted a runner's disk (`OSError: [Errno 28] No space left on device`), although the same `requirements.txt` had passed an hour earlier on another runner. CI now installs torch first from PyTorch's CPU-only index (`2.15.0+cpu`, which satisfies the `torch==2.15.0` pin, since PEP 440 ignores local version labels) and prints the installed version. The README tells Linux users to do the same. macOS wheels carry no CUDA, so the laptop setup is unchanged. Also noted: Docker Hub refused the CI image pull with HTTP 429 for about 40 minutes on 2026-12-16 (anonymous pulls are rate-limited per runner IP); it cleared without any change.

## 20. Wave 10: measured optimisation, a hosted API, and charts (owner 2026-12-29)

Scope decided by the owner on 2026-12-29. **Three standing constraints for this wave:** the
retrieval, citation-guard and verification code may not change behaviour; the full existing suite
must be green at every merge; and every optimisation claim must carry a measured before/after
number. Measurements live in `docs/BENCHMARKS.md`, including hypotheses that measurement
**disproved** so they are not re-investigated.

### 20.1 Profile first (what was measured, and what was ruled out)

Three plausible optimisations were tested and rejected before any code changed: prompt caching is
correctly configured (top-level `cache_control` is the API's documented *automatic* form, confirmed
against the current Claude API documentation, not from memory); the per-host rate limiter does not
serialise distinct hosts (measured flat at 0.345 s for 2, 4 and 7 hosts, because each host's
interval is timed from its own last request and the waits overlap); and external responses are
already cached on disk with no expiry. CLI start-up is 59 ms and is not worth optimising.

### 20.2 Model routing moved to the current generation, and Haiku's price is tiered

`reasoning_model` is `claude-opus-5-6` and `report_model` / `critic_model` are `claude-sonnet-5-6`
(owner 2026-12-29). Prices are **identical** to the 5-5 IDs, so this is quality at no cost. The
5-5 entries stay in `model_prices_usd_per_mtok` so the env overrides can pin them without the
budget failing closed. `agent_model` stays `claude-haiku-5-5`, which is already current. This
supersedes the IDs named in 19.11 and 19.12; those sections stay as the record of the original
decision.

**A price may now be tiered.** `model_prices_usd_per_mtok` accepts either `(input, output)` or
`(input, output, threshold_tokens, input_above, output_above)`. The first two items are the base
rates in both shapes, so existing code that indexes `price[0]` / `price[1]` keeps working.
Claude Haiku 5.5 is $0.10 / $0.50 per MTok **only up to a 100K-token prompt, and $0.50 / $2.50
above it**; it was priced as flat $0.10 / $0.50. The tier is chosen by
`input_tokens + cache_read_tokens + cache_write_tokens`, because the API reports `input_tokens` as
the uncached remainder only, so a long prompt served from cache arrives as a small `input_tokens`
beside large cache counts and only the sum is the prompt that is billed.

**Consequence the owner must weigh:** agent 19 enforces its hard `$1.00` cap from these numbers, so
a long Haiku prompt could previously overrun the cap *while reporting that it was respected*.
Corrected, the cap bites up to five times earlier, and two tests now show a report stopping before
its review. This does not make reports more expensive — it makes the existing cost visible, and it
sharpens the open question already recorded in CLAUDE.md about whether a full reviewed report fits
inside $1. **Still outstanding:** `Budget.projected_cost` in `agents/orchestrator.py` projects at
the base tier, so a single very long Haiku call can still be admitted on an under-projection.
Measured spend is correct; the pre-call projection is not.

### 20.3 A turn's tool calls may run concurrently (`LoopConfig.max_parallel_tools`)

Independent `tool_use` blocks from one turn may run on a bounded thread pool, with results
assembled **by input index** so the model sees the order it asked for, and still returned as one
user message. Per-tool timeouts, the abandoned-thread semantics of `tools/registry.py`, the
`"skipped: time limit"` wall-clock behaviour and the step-log format are all unchanged; step
logging stays on the calling thread so step indices remain deterministic. Measured 1.02 s -> 0.26 s
(3.9x) for four 0.25 s tools.

**The default is 1** — today's exact behaviour — and it stays 1, because a global default of 4
fails exactly 10 tests: agent 17 reads `searched.is_set()` **when a tool call starts**
(`experiment_designer.py:224`, contract 19.4), so a search racing it in the same turn no longer
counts, and two tests pin the sequential skip boundary. Agent 17 must therefore stay at 1.
**Corrected the same day: no agent may currently opt in, and none does.** The claim first written
here -- that only agent 17 reads that event during a call -- was false. **All eleven specialist
agents read state populated by a different tool in the same turn, inside their `submit_*` guard**,
and agent 7 does so through `_RunState` without holding a `searched` event at all. Every one of
those guards also reads the shared `RetrievalSession`.

The experiment that appeared to clear them proved nothing: `loop.py:185` falls back to the serial
path when a turn holds one call, and the suites of agents 6, 7, 8, 9 and 13 **never script a
multi-call turn**, so the concurrent code never ran in them. Agent 17 is not structurally
different -- it is the only agent whose tests deliberately script a search paired with the
guard-reading submit call.

Two failures reproduced against the real guards: agent 2 **fails closed** (a legitimate
`submit_answer` is refused because the same-turn search has not yet marked itself), and agent 5
**fails open** -- it can file a report saying the literature was unavailable when a `vector_search`
completed successfully in that same run, which is a rule-5 evidence guard weakened by a race.
Agents 8 and 9 share that branch shape; agent 14 can lose a legitimate wording-guard exemption
(contract 18.21/18.37) and refuse correct output.

So `max_parallel_tools` stays at **1 everywhere** and the feature is inert. Before any agent opts
in, one of two designs must land: exclude the `submit_*` tool from the fan-out and run it alone
after the turn's other calls complete, or snapshot the run state once per turn and have guards read
the snapshot. **Either way the eleven suites need same-turn search+submit cases first**, since five
of them cannot currently observe this class of bug.

The standing test for whether an agent may ever opt in: **does any guard read state that a
different tool in the same turn populates?** And the standing test for whether a green suite is
evidence at all: **did the changed code path actually run?** Full write-up in
`docs/BENCHMARKS.md` section 6.

### 20.4 Not yet in this contract

The hosted HTTP API (`src/bioagents/api/`), the chart layer (`src/bioagents/viz/`), the measurement
harness (`src/bioagents/bench/`) and the deployment configuration are being built in this wave and
will be specified here once their shape is settled and reviewed.

**Corrected 2026-12-30: the chart layer and migration `0008_run_cost.sql` now have a writer.** This
paragraph previously said "nothing writes them yet", which was true when it was written and is not
true now. `AgentRunner._charts` builds the specs for whatever a run actually produced and persists
them in the run's `output` JSONB as `output["charts"]`; `AgentRunner._record_cost` writes all five
`0008` columns from the same per-call tiered pricing agent 19's budget uses. Two invariants hold and
are pinned by tests: an agent whose report carries no chartable numbers gets **no chart and a
recorded reason** in `output["charts_excluded"]` rather than a chart of zeroes, and a chart that
fails to build **never fails the run** — the reason is recorded and the caller keeps its answer.
`cost_usd` stays NULL when a model used has no price, because a zero would read as "this run was
free". Migration `0008` was applied to the development database on 2026-12-30 and all five columns
are present; a second apply is a no-op.

**NULL cost is not by itself evidence of a cheap run.** A run that fails at its first model call —
a revoked key, for instance — records zero tokens and `cost_usd` NULL, which in the cost columns
alone is indistinguishable from a run that genuinely spent nothing. `usage_from_steps` logs
"llm step records no usage mapping" when this happens, but the columns do not say so. **Read
`status` before reading cost**; a cost query that does not filter on it will quietly count failures
as free successes. Observed 2026-12-30 on a live `pathways` run during an API-key outage.

**`output.charts` is on the run row, not in the POST response.** A UI reads the specs from
`GET /v1/runs/{id}`. `RunEnvelope` deliberately has no `charts` field, because nothing would
populate it and a permanently-null field is a lying schema. Adding one is a change to `app.py` and
`schemas.py` and needs a writer first.

### 20.5 Effort is settable per routing role, and set nowhere (T18, 2026-12-29)

`output_config.effort` was plumbed from `LoopConfig` through `LLMRequest` to the client and **no agent
set it**, so every call ran at its model's own default. Four settings now mirror the four model
settings — `agent_effort` / `reasoning_effort` / `report_effort` / `critic_effort`, with
`AGENT_EFFORT` / `REASONING_EFFORT` / `REPORT_EFFORT` / `CRITIC_EFFORT` as overrides.

**Every default is `None`, meaning no `output_config` is sent at all.** Verified by diffing the exact
`messages.create` parameters before and after the change: identical, with zero occurrences of
`output_config`. The lever is reachable; nothing moves until someone measures.

Which agents each role moves, since there is no per-agent setting:

| Role | Env var | Agents |
|---|---|---|
| `agent_model` | `AGENT_EFFORT` | agents 1, 2, 4, 5 (loop), 6, 7, 8, 9, 10, 11, 12, 13, 14, 17, and agent 19's routing call — most of a report's call volume |
| `reasoning_model` | `REASONING_EFFORT` | agent 5's statistics-method choice only (one Opus call per run) |
| `report_model` | `REPORT_EFFORT` | agent 19's planning and drafting loops |
| `critic_model` | `CRITIC_EFFORT` | agent 18, standalone and as the review inside a report |

**No value is recommended.** Effort trades output quality against spend, and this project's quality
has never been measured against it. An invalid level is refused at `Settings` construction, naming
the variable and the five valid levels, rather than reaching the API.

Known gap: agent 3's claim call in `agents/citation.py` uses `agent_model` and is **not** wired, so
`AGENT_EFFORT` covers every `agent_model` call but that one. It was left out because this wave may
not change citation or verification code for any reason. Closing it is one argument, for whoever
owns agent 3.

### 20.6 Owner decisions, 2026-12-29

Recorded verbatim, because 20.5 and T17 both leave a choice open and a later session must not reopen
one by guessing.

**Effort stays unset on every role.** Asked whether to set `REPORT_EFFORT=high` and
`CRITIC_EFFORT=high` to restore the level 19.11/19.12 documents — which the Sonnet 5.5 → 5.6 upgrade
silently lowered to `medium` — the owner chose: *leave all unset until measured.* The reasoning
offered with the choice, and accepted: restoring `high` would also be a guess, just a guess that
matches the contract. No role is to be given an effort level until someone measures this project's
quality against it. The contract's own `high` lines are corrected in 20.5 rather than acted on.

**A run with no recorded owner stays invisible.** Asked whether to let any authenticated key read
untagged runs so the UI could open a permalink for a CLI-started run, the owner chose:
*leave it closed (fail-closed).* So `GET /v1/runs/{id}` shows a run only to the key named in
`config.api_caller`, a CLI-started run is 404 for everyone, and this is **deliberate** — do not
"fix" it. Restoring permalinks means recording an owner on CLI runs, not relaxing the check.

**Landing order.** The owner chose to land this wave before building anything further, with the DB
tests run (in CI, which starts a real Postgres with `RUN_DB_TESTS=1`) so that finding 8's access
control is verified rather than assumed.

### 20.7 Owner decisions of 2026-12-30

Recorded verbatim on the day they were given, because each one settles a question 20.6 and the
wave's review findings left open, and a later session must not reopen one by guessing.

**An API key may write to the append-only gene dossier.** Asked whether to keep or revoke the
ability of an authenticated API caller to append findings to the per-gene dossier, the owner chose
to **keep it**. The append-only guarantee and the curator's evidence-tier validation (agent 4) are
unchanged by this: a key may cause an append, it may not edit or delete one, and it may not bypass
the curator. Nothing in this decision relaxes the citation guard or the evidence tiers.

**The chart layer is wired up now, not later.** Asked whether `src/bioagents/viz/` (~2,700 lines,
with no producer) and migration `0008_run_cost.sql` (five columns written by nothing) should be
connected or left dormant, the owner chose to **wire it up next**. Two constraints hold: a component
with no evidence stays excluded with its reason rather than being plotted as zero, and a failure to
build a chart spec must never fail the run that produced the data.

**The repository moves out of OneDrive.** The owner approved moving this repo from
`~/Library/CloudStorage/OneDrive-Personal/Projects/biotech_ai_agents` to a plain local folder under
`~/code`. OneDrive syncs `.git` while git writes to it, flips file permissions, and is the reason
the worktree cleanup scan took three hours to compare 159 repo copies. The move happens **after**
this wave lands and after the stale worktrees are removed, because a worktree records an absolute
path and a move invalidates every one of them.

**The UI is deployed publicly as a portfolio piece.** The owner asked for the web UI to be hosted
on Vercel to show employers. This does not relax the release blocker at the top of `docs/DEPLOY.md`:
the UI must not be reachable without authentication before it is public, because the API key lives
server-side and CORS is a browser-only control that `curl` ignores. Deployment follows the auth
fix, never precedes it.

### 20.8 Specialist dispatch is concurrent; tool dispatch is still serial (T25, 2026-12-30)

Agent 19 dispatches its **independent planned specialists** concurrently.
`write_report(..., max_parallel_specialists=DEFAULT_MAX_PARALLEL_SPECIALISTS)`, default **4**.
Passing `1` restores the previous dispatch exactly.

**This number is NOT CALIBRATED.** Like agent 12's ranking weights and agent 10's 2.0 Å threshold, it
is a placeholder until someone measures this project against it. It is a `write_report` keyword and
not a `Settings` field, so making it tunable by environment variable is a small follow-up.

**Two agents are deliberately excluded** (`SERIAL_ONLY`), and a test fails if the set changes:
- `singlecell` (agent 9) — the only evicting cache in the project; the 4 GB budget holds only
  because files are processed one at a time, and two downloaders can evict a file the other is reading.
- `dock` (agent 10) — the only specialist that shells out; its working directory is named after the
  ligand, so two docking tasks sharing a ligand would overwrite each other's `out.pdbqt`.

Also serial: routing, planning, drafting and agent 18's review (each needs the previous output); two
tasks for the same agent; and the single-specialist agent-2 route.

**`max_parallel_tools` remains 1 for every agent and no agent has opted in.** 20.3's guard-ordering
problem is a *within-one-turn* problem and is still unsolved. T25's fan-out is across whole agent
runs, so no guard's view of its own run is reordered. Do not conflate the two.

**What concurrency cost, stated honestly:** a specialist running alongside another no longer sees what
agent 4 curated from that other one mid-report, because the dossier and RAG index are written as the
report runs. That can only mean a specialist retrieves *less*, never that it retrieves something
unverified — every claim still passes its own citation guard against what that run retrieved.

**Budget safety.** The over-admission hazard (N calls each passing the check before any records its
spend) is closed by reserving before dispatch, not checking before dispatch: `Budget._reservations`,
released by `after_call` or by `BudgetedLLM`'s `except`. `_committed_usd()` is
`math.fsum([*_call_costs, *_reservations])`, so a concurrent and a serial report on the same inputs
produce the **identical** cost float. The review reserve is defined on *measured* spend, which a
running specialist has not yet reported, so the first specialist of every report runs alone and
another joins a wave only when `Budget.can_add_concurrent()` can show from measured cost that the
reserve still covers everything in flight plus the new one. A task that cannot join **waits** for the
next wave rather than being refused, so every refusal is still the serial dispatch's refusal.

---

## 21. Conversation over a finished run, and query routing (owner asked 2026-12-30)

### 21.1 What the owner asked for, in their words

> "I was thinking for chat capability it would mean the system answers from the run that already
> happened and this is where the retrieved chunks, the citations, and the evidence get expanded on.
> I also think there should be a feature that adds on whether you want the full report from the
> start or just want a single agent to do that singular agent's work - based on what the query is."

> "I need it to be similar to a chatbot - just for biology, biostatistics, and integrating different
> agents and tools together to help give researchers real and basic insights from an abundance of
> papers and stuff that the agents search for and retrieve through their own pgvector/postgres
> database."

### 21.2 Why a follow-up is cheap, and the line that makes it so

A reviewed report costs $0.30-0.44 (19.10, 19.15). Almost none of that is the final prose: it is
retrieval, the citation guard, agent 18's review and the evidence ledger. Those outputs are already
on the run row and in migration `0007`'s ledger. A follow-up turn therefore **re-reads** what the run
already earned instead of earning it again, and costs one model call over a context that prompt
caching has already paid for.

**The line, and it is the whole design:** a follow-up may *expand on* what the run retrieved. It may
not *add* to it. No new vector search, no new external fetch, no new agent dispatch. The moment a
question needs evidence the run does not hold, the honest answer is "this run does not contain that"
plus an offer to start a run that would — never a quiet retrieval that makes a cheap turn expensive
and an audited answer unaudited.

This is rule 5 (CLAUDE.md) applied to a second turn: answers come only from retrieved sources, every
claim cites a chunk ID, and code checks the ID was actually retrieved. A follow-up inherits exactly
the chunk IDs its run retrieved, so the existing citation guard is reused unchanged. **Retrieval, the
citation guard and the verification code are not modified** (owner's standing constraint).

### 21.3 Ticket C1 - conversation over a finished run

**Goal.** `POST`-able in a later wave, usable now from the CLI: ask a question about run `R` and get
an answer drawn only from `R`'s retrieved chunks, citations and ledger entries, with the same
citation discipline the report had.

**Files.** New package `src/bioagents/chat/` (`store.py`, `context.py`, `answer.py`), migration
`0009_conversation.sql`, tests in `tests/chat/`. **Not** `src/bioagents/api/`, `web/` or
`src/bioagents/viz/` - another session holds those; the HTTP surface is a later ticket.

**Design choices, for the owner to review here rather than per-piece:**

1. **Turns are append-only**, like the dossier. A turn records the question, the answer, the chunk
   IDs cited and the model usage. Editing history would let a later turn silently contradict an
   audited one.
2. **The context is assembled from the run row, not re-retrieved.** `context.py` reads the run's
   `output`, its citations and its `0007` ledger rows, and builds one prompt. If the assembled
   context is empty the turn refuses rather than answering from the model's own memory.
3. **A cited chunk ID that the run did not retrieve fails the turn**, reusing the existing guard.
4. **Budget.** A conversation carries its own cap, defaulting to `chat_max_usd = 0.10` per turn and
   `chat_max_turns = 20`, both **UNCALIBRATED placeholders** in the sense CLAUDE.md uses.
5. **Model.** `claude-haiku-5-5` by default: the hard reasoning happened during the run. The owner
   can pin a different model, as with every other route.

**Done-check.** `pytest tests/chat -q` passes, with a mocked LLM; one test asserts a question whose
evidence the run does not hold is **refused**, not answered.

### 21.4 Ticket C2 - query routing

**Goal.** Given a researcher's question, decide whether it needs the full reviewed report, one
agent's work, or a follow-up on a run that already exists - and say why, before anything is spent.

**Files.** New `src/bioagents/router/` (`classify.py`, `models.py`), tests in `tests/router/`.

**Design choices:**

1. **The router proposes; it never silently escalates.** It returns a choice, a reason and an
   estimated cost. A caller that wants the expensive path asks for it. The failure this prevents is
   a one-line question quietly costing $0.44.
2. **Routing is by the question, not by keyword soup.** A single model call with a strict schema
   returning one of `follow_up | single_agent | full_report`, plus the agent name when
   `single_agent`. The agent name is validated against `REQUEST_MODELS`, never trusted from the
   model (rule 4).
3. **Ambiguity routes down, not up.** When the classifier is unsure, it returns the *cheaper*
   option with its reason, because a researcher who wanted more can ask for more, while a surprise
   bill cannot be un-charged.
4. **It is honest about not knowing.** No confidence score is invented; the reason is prose the
   caller can show the user.
5. **The cost estimate is internal, never shown to a researcher** (owner, 2026-12-30: "users don't
   need to be shown estimated cost of their run"). The estimate is still computed and still carried
   on the returned object, because the point of C2 is that an expensive path is chosen deliberately
   rather than stumbled into, and budget enforcement needs the number. What is forbidden is putting
   it in front of the researcher: no dollar figure in the `reason` prose, no cost sentence for a UI
   to render. The reason explains the route in research terms, not in money. The field is for
   callers; the prose is for people.

**Done-check.** `pytest tests/router -q`, including a test that an unknown agent name from the model
is rejected rather than dispatched, and one that an ambiguous question routes to the cheaper option.

### 21.5 What this is not, yet

No HTTP endpoint (needs `api/`, held by another session), no UI, no streaming. Those are separate
tickets once C1 and C2 are green and the other session's PR #3 has landed.

## 22. Hosted embeddings and a shared rate limiter (owner 2027-01-01)

### 22.1 The embedder

Default: OpenAI `text-embedding-3-small` at its native **1536** dims. `Settings.embedder` still selects
`local` or `openai`, `local` still loads `BAAI/bge-large-en-v1.5` at 1024 dims, and the `Embedder`
interface is unchanged. `OPENAI_API_KEY` is required unless `EMBEDDER=local`.

The container carries no embedding model, so `EMBEDDER=local` cannot work inside it: `local_embedder.py`
loads with `local_files_only=True` against an empty cache. Running it in a container again needs a build
that warms the cache.

Chunking is unaffected in behaviour: `_resolve_counter` uses an embedder's own tokenizer when it has one
and the word estimate otherwise, which is safe here only because OpenAI's window is 8,191 tokens against
`DEFAULT_MAX_TOKENS = 512`. Chunks are therefore still sized for a 512-token window.

### 22.2 Migration 0010 and `reembed`

`0010_embedding_dim_1536.sql` moves `chunks.embedding` to `vector(1536)` and rebuilds the HNSW index. Like
0005 it **refuses to run** while any chunk holds an embedding: a 1024-dim vector has no correct conversion
to 1536, so the only path is to clear and re-embed. `chunks.embedding` is the schema's only vector column.

`python -m bioagents reembed` does that in one command. `--yes` is required before anything is cleared;
without it the command reports counts and exits 2. It validates `--batch-size` (1..512) before connecting,
opens its connection with no statement timeout, builds the embedder and checks its dimension **before**
clearing, commits per batch so an interrupted run keeps finished batches, and returns 0 only when no chunk
is left without an embedding.

It clears only when `chunks.embedding` is not already the target dimension, since that is the only case in
which a stored vector is worthless. When the column already matches it keeps the stored vectors and
embeds only the rows without one, which is what makes re-running after a failure a genuine resume rather
than paying to embed the whole corpus again. A column whose dimension cannot be read is treated as
changing, preferring cost over a corrupted index.

### 22.3 Rate limits in Postgres

`0011_rate_limit.sql` adds `rate_limit_buckets` (one row per caller) and `rate_limit_run_slots` (one row
per in-flight run). Both are mutable by design and carry no `forbid_change()`: they are counters, not
evidence. `caller` is the API key's **name**, never the key — `auth.caller_for` returns the label and the
presented key stops at the auth layer.

`PostgresRateLimiter` has the same interface as `RateLimiter` (`check_request`, `start_run`, `finish_run`,
`running`, `limits`) and raises the same `RateLimitExceeded` with the same `limit` strings, so the 429
bodies are unchanged. `start_run` returns a slot handle; `finish_run` takes it as an optional second
argument. Both limiters satisfy one `Limiter` protocol. Production mode selects the Postgres one.

* The bucket refills and spends in one `INSERT ... ON CONFLICT DO UPDATE`, so two workers cannot both
  spend the same token.
* `start_run` takes a per-caller `pg_advisory_xact_lock`, reclaims that caller's stale slots, then inserts
  only if the live count is under the limit, all in one transaction.
* **Fail closed.** Any database failure in `check_request` or `start_run` refuses the request; only the
  exception type is logged, because a driver error carries the DSN and therefore the password.
  `finish_run` never raises (it runs in a completion callback) and `running()` raises rather than invent a
  count.
* `BIOAGENTS_RUN_SLOT_TTL_S` (default 3600) is how long a slot may sit before it is abandoned. It is
  deliberately **not** `BIOAGENTS_RUN_TIMEOUT_S`: a run outlives its request, which answers 504 while the
  run continues, so expiring a slot at the request timeout would free the slot of a run still being paid
  for and let a caller hold unlimited concurrent runs by timing out on purpose.

### 22.4 Not settled

`Settings.retrieval_min_score` keeps its measured 0.68, which was measured against `bge-large` and has
**not** been measured against `text-embedding-3-small`. It is unvalidated for the default embedder and is
to be measured on the live index after re-embedding. Deployment needs **pgvector 0.8+**, not 0.5+:
`retrieval/search.py` sets `hnsw.iterative_scan` before every vector search, and nothing checks the
version in code.

## 23. A composed written answer, and bibliography exports

### 23.1 `CitedAnswer.answer_markdown`

`CitedAnswer` carries `answer_markdown: str`, the run's answer as readable prose. It is built in code by
`agents/compose.py`, never by a model call, so every sentence traces to a claim that survived citation
verification. The paragraph is the verified claims' own statements, each followed by the `[n]` markers its
`ref_numbers` name, filtered to numbers that exist in `references`: a marker can never name a reference
that is not listed. Statements are escaped for markdown and HTML specials, because the text is
model-written and is rendered in a browser.

Dropped claims are never read by the composer. Their count appears as one code-written line; their wording
does not appear at all.

### 23.2 Composition runs after verification

`citation.cite()` delegates to `_verified_answer(...)` and returns `with_composed_answer(...)` of its
result, so composition happens on every return path and only ever sees verified claims. The order is the
guarantee: composing first and verifying second would leave prose citing evidence that was then dropped.

`CitedAnswer.message` is model-written on some paths and is deliberately not copied into the prose. An
answer with no verified claims gets one code-written sentence saying so.

### 23.3 `ChartSpec`: the claims a figure supports, and four more figure kinds

`ChartSpec` carries `supports_claim_ids: list[int]`, holding `VerifiedClaim.citation_ids` entries — the
database `citations.id` values, not positions in `CitedAnswer.claims`, which shift. A figure names the
claims it is evidence for.

A builder sees numbers and no claims, so it cannot fill this in; only a caller holding both the figure
and the run's verified claims can. `viz.with_supported_claims(spec, claims)` is that path, and
`viz.claim_support_ids(claims)` reads the ids off the claims, de-duplicated and in the order the claims
name them, raising on anything that is not a positive database id rather than dropping it. **Empty
therefore means no claim was named for this figure, which is not a statement that no claim rests on
these numbers.** Nothing in `api/runner` calls it yet: `chart_specs` holds a report and no verified
claims.

**Four figure kinds with their own builders.** `viz.data` builds four figures beyond the six agent
charts, each from data an agent already returns:

| Builder | `kind` | Input |
|---|---|---|
| `gtex_tissue_expression_spec` | `barh` | `genomics.gtex.GtexExpression`; medians per tissue, highest first, GTEx's healthy-donor sentence and attribution in the caption |
| `variant_lollipop_spec` | `lollipop` | a mapping of agent 7 `VariantEvidence` records; one lollipop per ClinVar record at the residue its `hgvs_p` names, one series per classification **quoted from ClinVar** |
| `structure_view_spec` | `structure` | agent 6's `ClaimEvaluation` or `GeometryReport` plus the `StructureHit` measured, whose `url` and `file_format` the viewer loads |
| `publication_year_spec` | `bar` | a mapping of retrieved chunks or documents; counted per `document_id`, one bar per year |

Two `ChartKind` values and one field are new. `lollipop` places a point by `x` and draws a stem of
height `value` (for agent 7 that is ClinVar's review-status star count, which is how well reviewed the
record is and not how strong the effect is). `structure` carries the distances measured on one
structure, and `ChartSpec.structure: StructureView | None` says which coordinate file a
three-dimensional viewer loads, with whichever of pLDDT, PAE, ipTM, resolution and method the source
states. The URL is the structure source's own and must be `https://`, because the browser fetches it;
it is never constructed from an accession, which for AlphaFold DB answers 404.

`render.py` draws a lollipop as stems from the baseline and a `structure` figure as the measured
distances, because a static image cannot hold a molecule that turns. The web side renders all four
from the same spec: `web/components/Figure.tsx` (which replaced `Chart.tsx`) dispatches on `kind`, and
`figure/StructureViewer.tsx` embeds Mol* 5.14.0 from a CDN — pinned, not `@latest`, and loaded only on
a figure that has a structure.

`python -m bioagents figures <GENE>` builds all four live (GTEx, ClinVar, PDB/AlphaFold DB, PubMed) and
writes each as SVG and as its spec JSON. No database, no embedder and no model call.

### 23.4 `bioagents.export`

`to_markdown`, `to_bibtex`, `to_ris` and `bibtex_keys`. One record per `Reference`. BibTeX keys are
`bioagents-doc<document_id>`, stable across runs because they key on the document rather than the
reference number, with numeric suffixes if a document appears twice.

`Reference` holds only the formatted Nature-style string, not separate author, title and journal fields,
so the exports carry that whole string as the title plus whatever DOI, PMID and year can be read from it
unambiguously. Splitting a journal abbreviation from a title that contains a full stop is a guess, and is
not made. Making these real bibliographic records means keeping the structured fields on `Reference` that
`format_reference` already has in hand.

### 23.5 Not settled

Nothing wires `bioagents.export` into the HTTP API or the CLI. `answer_markdown` already reaches clients,
because `api/runner._payload_of` dumps the whole result.

## 24. Real user accounts (owner chose Clerk, 2027-01-01)

The shared UI password is gone. `UI_ACCESS_PASSWORD` and `UI_SESSION_SECRET`, the signed cookie in
`web/lib/session.ts`, `/api/auth/login`, `/api/auth/logout`, `/login`, `LoginForm` and `SignOutButton` are
deleted: one secret shared by everyone could not say *who* asked, so no run could be attributed, no
allowance could be per-person, and revoking one reader meant rotating the password for all of them.

### 24.1 Who a request is: `api/auth.Principal`

`require_principal` replaces `require_api_key` on every route and resolves one of three callers:

| Credential | `api_key_name` | `user_id` | Who |
|---|---|---|---|
| `Authorization: Bearer <machine key>` | the key's label | `None` | CLI, `curl`, any server-to-server caller |
| a machine key **plus** `X-Bioagents-User-Token: <session token>` | the key's label | the token's `sub` | the Next.js UI acting for a signed-in researcher |
| `Authorization: Bearer <session token>` | `None` | the token's `sub` | a Clerk-signed-in client calling the API directly |

`Principal` refuses to be built as nobody. `name` is what the run row records (the key's label when there
is one, so "which deployment asked" survives); `user_id` is who it is for; `rate_limit_key` is what the
limiter spends from. The machine-key path is byte-for-byte unchanged, including its 401 body — a wrong key
and an unverifiable token are one indistinguishable refusal, so a prober learns nothing from the
difference. An **empty** `X-Bioagents-User-Token` means nobody is signed in; a **present but invalid** one
is a 401, because a UI bug must not quietly bill a run to no one.

### 24.2 Verifying a session token: `api/clerk.py`

No new Python dependency. Clerk signs session tokens RS256 and publishes the public keys at
`<CLERK_ISSUER>/.well-known/jwks.json`; `ClerkVerifier` fetches that document (timeout and
backoff from `llm.retry`, rule 3), caches it for 10 minutes, and checks the signature with
`rsa_pkcs1_sha256_verify` — RFC 8017 §8.2.2 in `pow()` and `hmac.compare_digest`, written in the
reconstruct-and-compare form so a forged block with the digest moved is refused. `alg` is taken from this
module, never from the token, so `alg: none` and the HMAC families cannot be substituted. Then `iss` must
match, `exp` must not have passed (a small leeway for clock skew), `nbf` must not be in the future, `azp`
must be in `CLERK_AUTHORIZED_PARTIES` when any are configured, and `sub` must be a non-empty string.

An unknown `kid` is what a key rotation looks like, so it prompts one refetch — throttled from the last
refetch an unknown id *prompted*, not from the last fetch of any kind, so the first token after a rotation
is not refused for the whole window while a stream of invented key ids still costs one request.

**`CLERK_ISSUER` unset means no accounts**: `from_env` returns `None`, nothing can present a user, and a
deployment that has never heard of Clerk behaves exactly as before. A session token presented to such a
deployment is refused rather than trusted — it has no keys to check it with. `CLERK_SECRET_KEY` is **not**
read by the Python API; it verifies against the public JWKS only.

### 24.3 `0012_run_user.sql`: `runs.user_id` and row-level security

Additive and NULLable, with no backfill: every existing row keeps `user_id IS NULL`, which is exactly
"belongs to no person". A partial index covers the non-null rows. `create_run` takes `user_id`;
`_tag_run_caller` writes it alongside the caller tag.

`GET /v1/runs/{id}` splits in two. A person runs `set_config('bioagents.user_id', ..., true)` and then
`WHERE id = %s::uuid AND user_id = %s`; a machine key runs `WHERE id = %s::uuid AND user_id IS NULL AND
config->>'api_caller' = %s`. That `user_id IS NULL` is load-bearing and not redundant: the UI presents one
key for every researcher, so without it, holding that key would read every researcher's runs.

Underneath, `runs` has `ENABLE` **and** `FORCE ROW LEVEL SECURITY` (FORCE because the migration's own role
owns the table and an owner ignores policies otherwise), with two permissive policies:

* `runs_service_access` — everything, while `bioagents.user_id` is unset. Every write path (the runner, the
  step logger, the migrations) names no person, so without this the API could not record a run at all.
* `runs_own_rows` — SELECT, where `user_id = current_setting('bioagents.user_id', true)`.

So a transaction that names a person sees only that person's rows **even from a query with no predicate at
all** — the floor under a future endpoint that forgets the `WHERE`. The setting is transaction-local, so a
pooled connection cannot leak one person's scope into the next request that borrows it. Two caveats, both
tested and both real: a **superuser bypasses RLS unconditionally** (local Docker's `postgres` sees
everything; Neon's application role is not a superuser), and a scoped transaction may not INSERT, because
the SELECT policy carries no `WITH CHECK` — which also means it cannot forge a row under another person's
id. `run_steps` has no policy; it is only reached through a run id already authorised.

### 24.4 Per-person rate limits

`ratelimit.bucket_key` returns `clerk:<user id>` when there is a user and the API key's label otherwise.
The prefix cannot collide with a key name, because `auth`'s name pattern forbids `:`. Two researchers
behind one UI key therefore have one allowance each, and a bare machine key keeps its own.

### 24.5 The web app

`@clerk/nextjs`. `middleware.ts` is renamed `proxy.ts` (Next 16 deprecated the old filename and warns on
build); it wraps `clerkMiddleware`, returns early in demo mode, lets `isOpenPath` through, and otherwise
redirects a browser to `/sign-in` or refuses an `/api/` call with a 401. The path policy lives in
`web/lib/routes.ts` with no framework imports, so the plain Node test loader can read it;
`web/lib/auth.ts` holds `requireUser()`, which every route handler calls and which forwards the person's
token to the Python API as `X-Bioagents-User-Token`. Sign-in and sign-up are optional catch-all routes
(`app/sign-in/[[...sign-in]]/page.tsx`). Clerk's `<SignedIn>`/`<SignedOut>` throw in v7; `<Show when=...>`
replaces them.

### 24.6 Environment variables

Python API: `CLERK_ISSUER` (the Clerk Frontend API URL — it cannot be derived from the publishable key, so
it is asked for) and optional `CLERK_AUTHORIZED_PARTIES`. Web: `NEXT_PUBLIC_CLERK_PUBLISHABLE_KEY`,
`CLERK_SECRET_KEY`, and the four `NEXT_PUBLIC_CLERK_SIGN_{IN,UP}_{URL,FALLBACK_REDIRECT_URL}`. Names only
in `.env.example` and `web/.env.example`, never values.

### 24.7 Not verified

No Clerk account exists yet, so **no token minted by Clerk itself has ever been verified end to end**. The
tests sign with a throwaway RSA key (`tests/api/clerk_key.py`) against a fake JWKS endpoint, which proves
the algorithm and every claim check but not the shape of a real Clerk instance's JWKS or issuer. RLS was
proved on Postgres 16 in Docker as a purpose-made non-superuser role, not against Neon.

---

## 25. Asynchronous runs and streamed progress

A run takes 30 s to 4 minutes and no HTTP connection in front of it is asked to live that long.
Submission and progress are separate requests from the answer, keyed on the run id.

### 25.1 `?wait=false`

Every run route takes `wait` (default `true`, so a caller that has never heard of it is served exactly
as before). With `wait=false` the run is submitted to the same bounded thread pool and takes the same
concurrency slot, but the request answers **202** with `status: "accepted"`, the `run_id`, and the two
paths that follow it (`run_path`, `events_path`) as soon as the run row exists. The run carries on to
its end, finishes its row and writes its answer there.

The one thing a submission waits for is the run **id**, which is one `INSERT` away:
`BIOAGENTS_SUBMIT_WAIT_S` (default 30) bounds that wait. Without an id there is nothing to poll and
nothing to stream, so the answer is 503, not a 202 with an empty promise — and its sentence says the
run may still be going, because no Python thread can be stopped. `AgentUnavailable` is asked of
`Runner.unavailable_reason` *before* submitting, since the waiting path catches it from the run and
this path has already answered by then.

**A run is refused outright when no thread is free.** `ThreadPoolExecutor`'s queue is unbounded, so a
run submitted with every thread busy used to *wait* to start — and a run that has not started has no
`runs` row and no id to report, so the submitting request gave up with a 503 while the run then began
anyway and billed a model for an answer its caller was told did not exist. `_start_run` now claims one
of `max_run_threads` permits before submitting, non-blockingly, and answers 503 with
`NO_RUN_THREAD_DETAIL` when there is none. The permit and the concurrency slot are given back by one
completion callback, with the permit in its `finally`: a slot left behind is reclaimed once it goes
stale, while a `BoundedSemaphore` permit is only ever given back there, so losing one is permanent and
every loss shrinks the pool for the process's life.

That thread pool is `max(2, max_concurrent_runs * 4)` **capped at `MAX_DERIVED_RUN_THREADS` (16)**. A
`?wait=true` request blocks in anyio's forty-token threadpool for the whole run, `/health` draws on the
same forty, and without the cap `BIOAGENTS_MAX_CONCURRENT_RUNS=10` alone would let forty ten-minute
requests queue the health check behind them — the same incident the stream change fixes, by another
door. `max_run_threads` still overrides it explicitly. `announce` also logs the run id the moment the row exists, so even a run nobody
is left waiting for can be found by id.

### 25.2 The answer is on the run row

`AgentRunner._record_result` merges the agent's own `model_dump(mode="json")` into `runs.output` under
`result`, on its own connection, after the row is finished — the same discipline `_record_cost` follows,
for the same reason: a database that cannot take it leaves a finished row and a logged warning, never a
rolled-back finish. A merge, not an overwrite, because the row's summary is written by
`_finish_run_row` for most agents and by `pipeline.ask` itself for agents 1-4, and both are wanted.

This is what makes `GET /v1/runs/{id}` the same answer a waiting caller was handed rather than a
summary of it. A run with no row stores nothing.

It passes through `redact_default`, as everything written to a run row does (rule 8): a model-written
report can quote a key out of a paper, and the row is read by people and pasted into tickets. That
also means a single string over `MAX_STRING_CHARS` (10,000) is truncated on the row but not in the
waiting caller's response. No current agent's report carries one — a report is about fifteen sentences
and a quote is at most forty words — but the two are not guaranteed byte-identical.

### 25.3 `GET /v1/runs/{run_id}/events`

Server-sent events over `run_steps` and the run row — the step log every agent already writes (rule 6),
never a second account of the run. No new dependency: FastAPI's `StreamingResponse` over an **async**
generator, which Starlette iterates on the event loop.

**Asynchronous is the whole safety property, not a style choice.** As a synchronous generator the
stream waited *on a thread*: Starlette drives a sync body with `iterate_in_threadpool`, so every step
including the sleep between polls held one of anyio's forty process-wide tokens for the stream's whole
240 s life. `/health` is a non-async endpoint too, so it queued behind them — and Fly replaces a
machine after three missed checks, killing every paid run on it. Measured over real uvicorn with 120
open streams (`poll_s` 1.0): synchronous, 39 threads held and `GET /health` answering in 1.0-3.0 s
against Fly's 5 s check timeout; asynchronous, `GET /health` in 0.3-0.4 ms. The waiting is
`anyio.sleep` on the loop and only the two statements of a poll go to a worker thread, for the
millisecond each takes. `sleep`, `offload` and `clock` are injectable, so a test drives a stream with
no thread, no clock and no database.

**A cap on open streams (`events.StreamGate`).** A stream still holds a database connection for its
whole life, and nothing stops many being opened on one run id. `BIOAGENTS_SSE_MAX_STREAMS` (24) and
`BIOAGENTS_SSE_MAX_STREAMS_PER_CALLER` (4) bound both, and a refusal is a 429 with
`TOO_MANY_STREAMS_DETAIL`. Counted **in this process** on purpose: what is rationed is this process's
worker threads and connections, and a per-machine bound is the honest shape for a per-machine
resource. It is not the run limiter and does not protect the model bill — a stream runs no agent.

A place is taken in the handler and released in the generator's `finally`, and those are not the same
scope: **closing an async generator that was never started does not run its body**, so a client that
opens connections and drops them before the first frame would leave places nothing ever releases. A
new place therefore lives `UNSTARTED_TTL_S` (10 s) only; `StreamGate.started`, called as the
generator's body begins, promotes it to `BIOAGENTS_SSE_MAX_S + 30 s`. An abandoned connection costs
its caller seconds, a stream that ends any ordinary way gives its place back at once, and the
long-term expiry covers a stream that ended without unwinding.

The connection is deposited into a cell rather than returned from `offload`, because
`anyio.to_thread.run_sync` waits for its thread on cancellation and then raises `CancelledError`,
discarding the return value: a client that leaves mid-connect would otherwise strand the one resource
this gate exists to ration.

**A full batch is drained before `done`.** A poll returns at most `MAX_STEPS_PER_POLL` (200) steps. A
client follows the feed by the highest index it has seen, so ending the stream on a full batch would
put the remaining steps beyond reach for good: the loop polls again at once while a batch comes back
full, and only a batch that did not fill can end a finished run. `max_s` bounds the draining as well
as the waiting.

**Steps reach the log in index order.** `StepLogger._emit` holds its lock across the sink write, not
only across the numbering. Agent 19 runs its specialists in parallel; two threads that took 6 and 7
and wrote them the other way round would let a poll landing between the writes see 7, record 7 as
seen, and never ask for 6 again — a step in the database and invisible for ever. `PostgresSink` already
serialised every writer behind its own lock and already held it across the insert and the commit, so
the only new cost is that memory and JSONL sinks now wait behind a slow insert too.

The lock is an `RLock`, so a sink that logs a step of its own cannot deadlock the logger holding it —
and that trade is paid for in ordering: a nested emit is numbered and written entirely inside the outer
one, so its later index reaches the sinks first. No sink in this project logs a step; one that did
would be choosing between a reordering and a hang. Re-entrancy is per thread, so a sink that hands its
write to another thread and waits on it deadlocks either way.

Events: `run` once (agent, model, status, start), `step` per recorded step, then `done` when the row
has a `finished_at`. `stream_end` means this connection's time is up; `stream_error` means no such run
for this caller, or the store could not be read. Both terminal sentences are written in `events.py`,
like every other `detail` on this API.

**Polling, not an in-process bus.** A run holds a thread on the machine that accepted it, and the
stream is a separate request the Fly proxy may route to a different machine. `run_steps` is the one
place both can see — the same reason the production limiter keeps its counters in Postgres (22.3).

**Scoped by one predicate.** `events.RUN_SCOPE_BY_USER` and `RUN_SCOPE_BY_KEY` are the single copy of
"which run may this caller see"; `app.read_run` builds its own SELECT on them, so the reader of a
finished run and the follower of a running one cannot drift apart. A run that is not this caller's gets
the same sentence an id that was never issued does. The stream is metered like every other
authenticated endpoint, and holds no concurrency slot: it runs no agent. Everything that can refuse a
stream — metering, the id, the empty-`user_id` check, the stream cap — is settled in the handler, which
stays a plain `def` so its limiter round trip runs on a worker thread; an async generator's body does
not run until its first frame is asked for, by which time a 200 has already been sent and a refusal
could only be an empty stream.

**A stream is shorter than a run, on purpose.** `BIOAGENTS_SSE_MAX_S` (default 240) closes it with a
`stream_end` naming the last step index sent; each `step` event carries its index as the SSE `id`, so
an `EventSource` reconnecting with `Last-Event-ID` — or any client with `?after=` — resumes exactly
there. `resume_after` reads anything that is not a whole number as "nothing seen yet", which replays
rather than leaving a gap a client cannot see. A heartbeat comment every 15 s keeps a quiet run's
connection from being read as a dead one.

### 25.4 Why 240 s, and what Vercel does

**Checked on Vercel's own documentation (2027-01-01):** a function's `maxDuration` covers "time spent
processing the request and sending the response, including streamed responses", and the streaming page
says a stream "can end mid-answer" when the function times out. Streaming is **not** exempt. The
ceiling is 300 s on Hobby (default and maximum), 800 s on Pro and Enterprise with a 1,800 s beta, and
Fluid compute changes none of it. No separate idle or first-byte timeout is documented for the Node.js
runtime; the docs do suggest heartbeats because HTTP/1.1 intermediaries may close an idle connection.

So **Vercel cannot hold an SSE connection for the length of a long run on this deployment's plan**, and
nothing here assumes it can. 240 s is under 300 s so that the *server* ends each stream, with a resume
point, instead of the platform cutting one mid-frame. A four-minute run is followed across two
connections; losing every one of them costs the progress feed and nothing else.

### 25.5 The web app

`web/lib/limits.ts` and its 280/290/300-second ladder are **deleted**. The ladder existed only to keep
a run request under a gateway limit, and no request holds a run open any more: the run route submits
(`maxDuration = 60`) and the events route streams (`maxDuration = 300`, the Hobby ceiling, now a
reconnection interval). `clampTimeout` moved to `lib/server-api.ts` with one bound, 60 s, because
`fetch` still has no timeout of its own.

`streamApi` opens the upstream stream with no deadline and hands back the body to pass through; the
API key stays in that module. It forwards the browser request's own `signal`, so a closed tab closes
the upstream stream instead of leaving the agent API polling for a reader that has gone — which, with
a browser that reconnects as it is meant to, would be a place in the stream allowance per abandoned
tab. Whether Vercel's Node runtime aborts that signal promptly on a disconnect is not documented; the
stream's own `max_s` and the gate's expiry are what make it safe either way. `components/RunProgress.tsx` renders the feed and
`useRunFeed` subscribes to it, de-duplicating by step index because a resumed stream may replay the
last frame it sent. `AgentRunner` owns the state machine: submit, follow, then read the run row when
`done` arrives. "Stop watching" does not drop to `idle`; it keeps the run id on a `stopped` panel, and
`RunProgress` renders the id as a link to `/runs/<id>`, because stopping the watching cannot stop the
run and the id is the only way back to an answer that is still being paid for. "Stop watching" is
disabled until an id exists, so it cannot be pressed in the one window where there is a run to lose and
nothing to name it with. Every id in an href is `encodeURIComponent`-ed, as in `client-api.ts`. In demo mode the submission returns the whole recorded sample and the events route
answers one `done` at once, so an `EventSource` cannot sit reconnecting against a 404.

One copy of the empty-`user_id` check (`events.checked_user_id`) serves both `read_run` and the stream
handler: they read the same rows under the same migration-0012 policies, and a check fixed in one place
and left wrong in the other is this project's most repeated mistake (18.19, 18.27, 18.34).

### 25.6 Not settled

The full answer now lives twice on a finished row — once as the summary, once under `output.result` —
and nothing caps how large the second can be. `GET /v1/runs/{id}` still carries no `usage`, so a run
read back from its permalink shows no cost even though migration 0008's columns hold one. Neither is
new to this section; both are now more visible, because the permalink is the normal way to read an
answer rather than the recovery path.

`NO_RUN_THREAD_DETAIL`'s 503 is per process while the run limiter is cross-machine, so with more than
one machine a caller can be refused by a busy one while another sits idle. It is retryable and nothing
was started, and the wording says "this server" rather than "this service"; a front end that retried on
it would close the gap, and none does.

## 26. A faster report: a second source cache, per-gene prefetch, and a shortlist

The aim is a report a researcher does not walk away from. Three changes, each measurable on its own, and
one measurement so the claim is a number rather than an adjective.

### 26.1 `source_cache` (migration 0013): the second cache, beside the first

The owner's decision, in their words: "you can do two caches". `source_cache` does **not** replace the
on-disk `HttpCache`; it sits behind it.

* One row per (`source`, `cache_key`): `source` is the cache directory the body belongs to (`ctgov`,
  `chembl`, `opentargets`, `string`, `reactome`, `variants`, `gnomad`, `genomics`, `identity`) and
  `cache_key` is the same SHA-256 of the request URL that names the file on disk, credential and contact
  parameters removed before hashing. A row and a file are the same body under the same name.
* `gene` is the gene a prefetch was fetching when the body arrived, for reading the table, not for lookup.
* `sources.cache.TieredCache` is what a client is given in place of an `HttpCache`: `read` asks the disk,
  then the database, and writes a body the database answered back to the disk; `write` stores in both.
* Mutable, like the rate-limit tables of 0011: no `forbid_change()`. Nothing in it is evidence -- a claim
  still cites a chunk -- so it can be truncated without losing a fact.
* **Lifetime 24 h, uncalibrated** (`SOURCE_CACHE_TTL_S`, `docs/ACCURACY.md` §7.13). It is the shortest of
  the on-disk lifetimes of §7.12 on purpose, so the database cannot serve a body the disk cache would have
  expired. Nobody has measured how often these sources change.
* `install_source_caches` fills the HTTP client pool's slots with tiered-cached clients before the first
  specialist asks for one. The pool builds each client once, so a slot an earlier command already filled
  keeps its own client: the cache underneath a live client is never swapped.
* A run with no pool keeps the disk cache alone, and so does a run whose database cannot be reached: a
  **connect** that fails switches the cache off for the process after one logged warning, rather than
  paying the connect timeout again on every request.
* A failing **statement** is not the same thing, because this object outlives a run -- on the API it lives
  as long as the process, and the ordinary reason a statement fails is a connection that died while the
  machine idled. So a statement is retried once on a fresh connection, and only a second failure pauses
  the cache, for `FAILURE_PAUSE_S` (60 s), after which it tries again by itself. A cache that gave up on
  the first dead connection would be off for the life of the machine with nothing but `available: false`
  in a step log to say so.
* The connection is opened outside the data lock, and a caller that finds another thread already opening
  one takes a cache miss instead of queueing behind it: a connect is a network round trip, and a report
  with several specialists in flight must not have them all waiting on one.
* `purge_expired()` is called once by every report, after it is saved: the lifetime only hides a row from
  a read, so without a caller the table keeps every body ever fetched. A body over `MAX_CACHED_BODY_BYTES`
  (8 MiB) is not stored at all.

### 26.2 Per-gene prefetch

`sources.prefetch.GenePrefetch` starts fetching the gene-keyed sources of the genes a question names
(`orchestrator.genes_in_question`, at most `MAX_PREFETCH_GENES` = 3) as the orchestrated route begins, on
one daemon thread per gene, and the report never waits for it. Each job is the specialist's own call made
early: same pooled client, same data-layer function, same guards, and the result thrown away -- the cache
entry is the product. `identity` resolves first because the other four need its identifiers
(`opentargets`, `reactome`, `chembl`, `string`).

ClinicalTrials.gov (keyed by a spelled-out disease), gnomAD and the variant normalisers (keyed by a
variant) and GEO/GTEx (keyed by a dataset) are **not** prefetched: a gene symbol does not supply their
arguments. They read and write `source_cache` like everything else, so a second question about the same
gene still reuses what the first one fetched for itself.

A prefetch runs only when the run owns a shared client pool. Without one, every client it built would be
a connection pool nothing closes (the leak T8 exists to prevent) and the specialists would not be reading
through those clients anyway.

### 26.3 The router chooses the specialists (`router.select_specialists`)

Agent 19 used to hand its planner all twelve plannable specialists and a budget that fits about three.
Now one triage call on `Settings.agent_model` -- the routing model, not the report model -- returns the
specialists the question needs, from the planner's **own** catalogue (`SPECIALIST_CATALOGUE`, parsed out of
`PLAN_SYSTEM` so a specialist cannot be described one way to the model that chooses it and another way to
the model that plans it).

* Every name is checked against the candidates the caller offered. **One invented name makes the whole
  reply unusable** and the plan is not narrowed: keeping the rest would narrow a plan on the strength of
  an answer code has already judged wrong, with the model's own ranking disturbed. A repeat is named once,
  and a list longer than the limit is trimmed in code.
* The limit is `specialist_calls_that_fit(settings)` -- 3 at the default budget.
* A shortlist is both given to the planner (`specialists_you_may_use`) and enforced by `submit_plan`,
  which returns a task naming anyone else as a failure to fix. It also caps `max_tasks` at the shortlist's
  length: planning more would ask one specialist twice. A task that needs a cloud GPU is exempt: it starts
  nothing, and the prompt asks for it to be listed so the report discloses it.
* A narrowed report **says so in the report**: the specialists that were never planned are listed under
  Not completed with the router's reason. A specialist that was never planned produces no findings and no
  line of its own, so without that the file reads as the whole fleet's answer.
* **Code never narrows on its own.** A refusal, a missing tool call, only invented names or a failed call
  all leave the plan unnarrowed -- every plannable specialist, exactly as before -- because narrowing is
  the direction that can drop the specialist that mattered.

### 26.4 Per-run timing

`OrchestratorReport.wall_clock_s` and `phase_seconds` (`route`, `shortlist`, `plan`, `specialists`,
`draft`, `review`, `render`; longest first) are measured by `_Run.phase` and logged on the run's `report`
step. They are measurements of one run, not a benchmark: the phases do not add up to the whole, and the
`specialists` phase covers several that overlap.

`python -m bioagents.bench.report_latency --routing` runs two full reports through the real agent 19 -- one
whose plan the router narrowed and one it did not -- against a fake model that waits a fixed time before
each call, and prints each one's wall clock against a target and where it went. No network, no database,
no model, no money.

### 26.5 What this did not reach

The owner asked for a full report in under 45 s. It is not reachable by these three changes, and the
measurement says why: a report's wall clock is a chain of sequential model calls, and at the ~8 s a call
that `docs/BENCHMARKS.md` §14.1 derives, the calls that cannot overlap -- the shortlist, two planning
calls, two drafting calls and the review, before any specialist runs -- already come to about 48 s. The
specialists themselves add at least two waves of 6-11 calls each, because the budget's first wave is one
specialist alone by design (20.8). The shortlist cuts model calls and cost; with 9-call specialists the
step reserve was already stopping the report at two specialists, so what the shortlist changes there is
*which* two, and that the report no longer lists four planned tasks as never started. The numbers are in
`docs/BENCHMARKS.md` §15.
