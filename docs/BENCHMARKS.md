# Benchmarks: measured before/after

Every number here was measured on this machine, not estimated. Each entry names the command that
produced it so it can be re-run. Where a hypothesis was tested and **disproven**, it is recorded as
such — a rejected optimisation is as useful as an accepted one, because it stops the next person
paying to rediscover it.

Machine: macOS (darwin 25.5.0), Python 3.14, local Postgres 16 + pgvector in Docker.
Baseline commit: `68dcfce`.

---

## 1. Baselines (measured 2026-12-29, before any change)

### Test suite

| Metric | Value | How |
|---|---|---|
| Collection | 15,880 tests in 9.4 s | `pytest --collect-only -q` |
| Full suite (no DB) | **15,451 passed, 427 skipped, 2 xfailed in 75.0 s** | `pytest -q -p no:randomly` |
| Wall / CPU | 78.8 s wall, 90.1 s user + 10.5 s sys (127 % CPU) | `time pytest -q` |
| Slowest single test | 3.81 s | `--durations=40` |

The suite is **wide and flat**: the 40 slowest tests together account for roughly a third of the
run, and no single test dominates. So there is no hotspot to fix; the only real lever is running
it in parallel, which needs a new dependency (`pytest-xdist`) and therefore the owner's approval.

### CLI start-up

| Metric | Value | How |
|---|---|---|
| `import bioagents.cli`, cumulative | **59 ms** | `python -X importtime -c "import bioagents.cli"` |
| Cold process, 3 runs | 0.11 s / 0.08 s / 0.08 s | `/usr/bin/time -p python -c "import bioagents.cli"` |

Largest contributors: `bioagents.config` 42 ms (of which `pydantic` 10 ms, `dotenv` 4.6 ms),
`logging` 4.5 ms, `dataclasses` 4.3 ms, `argparse` 3.2 ms.

**Conclusion: start-up is not a bottleneck.** 59 ms is noise next to a run measured in seconds to
minutes. No import-time optimisation is justified. (Note this measures the CLI module only — the
local bge embedder is loaded eagerly by the commands that need it and is a separate, larger cost.)

### Data-layer path with no model call and no database

`python -m bioagents tools APOE` — identifier resolution plus a gene/protein cross-check.

| Run | Wall | Notes |
|---|---|---|
| Cold cache | **3.86 s** (1.26 s CPU) | fresh worktree, empty `.cache/` |
| Warm, run 1 | 2.34 s | |
| Warm, run 2 | 1.62 s | |
| Warm, run 3 | **1.53 s** | |

So roughly **2.6 s of the 3.86 s cold run is network wait**, and the existing on-disk response
cache is worth about **2.4× on a repeat run** (3.86 s → 1.53 s). The cache held 3 response bodies
(12 KB) after one run.

---

## 2. Hypotheses tested and DISPROVEN

These were plausible from reading the code and were measured rather than assumed. None of them is
a real problem, and none was "fixed".

### 2.1 "Prompt caching is misconfigured and not working"

`llm/anthropic_client.py:95-98` sets `cache_control` as a **top-level request parameter** rather
than on a system/tool/message content block. That looked wrong.

**Disproven by the official API documentation.** Top-level `cache_control: {"type": "ephemeral"}`
on `messages.create()` is a documented, supported form — *automatic* caching, where the API places
the breakpoint on the last cacheable block and moves it forward as the conversation grows, which
is exactly what the code comment claims. Maximum 4 breakpoints per request; the minimum cacheable
prefix is model-dependent (512-4096 tokens) and a shorter prefix silently does not cache.

**No change made.** The one thing still worth checking on live traffic is whether
`usage.cache_read_input_tokens` is actually non-zero, since a prefix under the model's minimum
caches silently not at all. That needs live calls (see §4).

### 2.2 "The per-host rate limiter serialises requests to different hosts"

`genomics/cache.py:413-424` sleeps **while holding `self._lock`**, so a thread waiting out host A's
polite interval appeared to block a thread wanting host B, even though the two hosts have
independent budgets.

**Disproven by measurement.** With a stub transport, 7 distinct hosts each needing a 0.30 s
interval:

| Hosts | Measured wall | If parallel | If fully serialised |
|---|---|---|---|
| 2 | 0.345 s | 0.300 s | 0.600 s |
| 4 | 0.345 s | 0.300 s | 1.200 s |
| 7 | **0.345 s** | 0.300 s | 2.100 s |

Wall time is flat as hosts increase, i.e. parallel. The reason: each host's interval is measured
from its own last-request timestamp, and those timestamps are all set at about the same moment, so
the first thread's sleep covers the wall-clock wait for every other host at once. The lock is held
across a sleep, but the waits overlap, so nothing is lost.

**No change made.** Reproducer kept at `/private/tmp/.../bench/bench_lock.py` (scratch).

### 2.3 "External API responses are not cached, so every run re-fetches"

**Disproven by reading the wiring.** An on-disk response cache is in place and broadly wired:
`HttpCache` (`genomics/cache.py:150-185`) keyed by SHA-256 of the URL with credential and contact
parameters stripped, one `<hash>.body` file per request, written atomically. The CLI builds one
per source (`cli.py:107-113`: identity, genomics, variants, gnomad, chembl, opentargets, string,
reactome, ctgov, cellxgene, atlas, transcripts) and `gene_profile.py:296-308` does the same. A
second full-response cache exists for structure sources (`structure/cache.py:55-133`).

Default TTL is `None` — **entries never expire** — so repeat runs are cheap, as §1 measured.

**No change made to the cache design.** Two genuine gaps are noted rather than guessed at: the
PubMed/PMC ingest client (`literature/ncbi.py`) has no cache at all, and
`REACTOME_CACHE_TTL_S` is defined (`pathways/reactome.py:101`) but never wired into an
`HttpCache(ttl_s=...)`.

---

## 3. Confirmed findings (the ones worth acting on)

Located by survey, each with a file:line. These are structural, so they are visible in the code
rather than only in a stopwatch; the measured effect of each fix is recorded in §5 as it lands.

| # | Finding | Where |
|---|---|---|
| F1 | A turn's independent tool calls run **strictly one after another**, though the API's documented guidance is to run them concurrently and return all results in one message. Most tools wait on rate-limited public APIs. | `agent/loop.py:137-165` |
| F2 | Report specialists run **one at a time**. | `agent/orchestrator.py:1321` |
| F3 | HTTP clients (and their connection pools) are **rebuilt per CLI command and per specialist task, and never closed** — so every task pays fresh TLS handshakes. An 8-specialist report builds 8+ independent pools. | `orchestrator/adapters.py:182-324`, `cli.py:116-135` |
| F4 | One `vector_search` tool call costs about **6 round trips**: connect + `register_vector` + `set_config` + vector query + keyword query + close. No connection pool anywhere; `psycopg.connect()` per tool call. | `db/connection.py:29-48`, `retrieval/search.py:156-157`, `retrieval/tools.py:84` |
| F5 | The step log does **one INSERT + one COMMIT per step, synchronously, on the agent's critical path**. | `steplog/sinks.py:95-121` |
| F6 | `output_config.effort` is fully plumbed but **never set by any agent**, so every call runs at the model's default. Effort is the documented first quality-for-cost lever. | `llm/types.py:44`, `agent/loop.py:275` |
| F7 | Haiku 5.5 is priced as a **flat** $0.10/$0.50, but the published price is $0.10/$0.50 only **up to 100K prompt tokens** and $0.50/$2.50 beyond. Agent 19 enforces a hard $1.00 cap from these numbers, so a long prompt can overrun the cap while reporting it was respected. | `config.py:83-91`, `orchestrator/models.py:142-152` |
| F8 | Cost in USD is computed but **never persisted** — no column in any migration; token usage lives only in untyped `run_steps.meta` JSONB. Per-caller cost accounting is impossible for a hosted API. | `orchestrator/models.py:142`, `db/migrations/0001_init.sql:39-49` |
| F9 | Model IDs `claude-opus-5-5` / `claude-sonnet-5-5` are a generation behind. `claude-opus-5-6` / `claude-sonnet-5-6` are current at **identical** prices. | `config.py:33,35,38` |
| F10 | Worst sequential fan-outs: GDC one file GET **per sample** (a 100-sample cohort = 100 serial downloads); RCSB `1 + 2N`; PMC `2 + 2N`; gnomAD at **6.5 s per variant**. | `genomics/stats.py:777-782`, `structure/sources.py:714-725`, `ingest/pipeline.py:209`, `config.py:99` |

---

## 4. What cannot be measured without live API calls

True latency and true dollars need real Claude API calls. The owner authorised **up to $25** of
live benchmarking spend on 2026-12-29. Until those runs happen, any claim about end-to-end report
latency or cost per report is taken from the project's own prior records
($0.30-0.44 per reviewed report) and is **not** independently reproduced here.

Mocked-model runs can still measure, honestly and for free: call counts, step counts, token counts,
tool-call concurrency, HTTP round trips per host, DB round trips, and all wall clock excluding
model time.

---

## 5. Measured results of each change

Filled in as each ticket lands. A change with no measurement recorded here has not earned a claim.

### T1 — benchmark harness (merged `96353a4`)

Adds `src/bioagents/bench/`: a `Profiler`, a `ProfilingLLMClient` that wraps any client implementing
the `LLMClient` protocol and returns its response **unchanged**, an `httpx` profiling transport, and
a `compare()` / `format_table()` pair for before/after tables. It observes from the outside and
edits none of the modules it measures.

No performance claim — this is the instrument, not a change. Suite after merge: 15,451 passed,
427 skipped, 2 xfailed (identical to baseline).

### T2 — concurrent tool calls within a turn (merged, `max_parallel_tools`)

Addresses F1. A turn's independent tool calls can now run on a bounded thread pool, with results
still assembled **by input index**, so the model sees exactly the order it asked for.

Measured, with four tools of 0.25 s each (`run_agent` end to end, fake model):

| `max_parallel_tools` | Wall clock |
|---|---|
| 1 (today's behaviour) | 1.02 s |
| 4 | **0.26 s** |

That is **3.9×** on the tool-execution portion of a turn, and the step log came out identical
(same indices 0-5, same names, same inputs) at both settings.

**The default is deliberately left at 1, so nothing changes until an agent opts in.** Setting it to
4 globally fails exactly 10 tests, which were then located precisely:

| File | Failures | Why |
|---|---|---|
| `tests/agents/test_experiment_designer.py` | 6 | agent 17 reads `searched.is_set()` **when a tool call starts** (`experiment_designer.py:224`), so a search racing it in the same turn no longer counts — contract 19.4 |
| `tests/agents/test_wave9_review_fixes.py` | 2 | same agent-17 ordering semantics |
| `tests/agent/test_wall_clock.py` | 2 | these pin the *sequential* skip boundary, which legitimately differs under concurrency |

Every other agent's tests pass with concurrency on. Code reading agrees with the experiment: of the
14 agents that hold a "has a search happened" `Event`, only `experiment_designer.py:224` reads it
*during* a call; the rest read it after the loop, where ordering cannot matter.

The builder was asked for a default of 4, measured that it broke those tests, and **refused to
weaken agent 17's guard to make its own ticket pass** — the correct call, and the behaviour
`CLAUDE.md` asks for.

**Not yet claimed: the end-to-end effect on a real run.** The 3.9× is the tool-execution portion
only. How much of a real agent run it recovers depends on how often a turn contains more than one
tool call, which needs live runs to measure (§4). No end-to-end number is asserted until then.
