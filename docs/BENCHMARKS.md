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

> ### CORRECTION (2026-12-30): the verdict above was WRONG, and the experiment could not have found the bug
>
> The hypothesis was right. "Disproven by measurement" was wrong, and the measurement was worthless.
>
> **Why the experiment could not fail.** It used 7 hosts on an *identical* 0.30 s interval, all asked
> *simultaneously*, each for the **first** time. On a host's first call `last is None`, so
> `wait_for_slot` returns without sleeping at all. There was never a sleep inside the lock to
> contend for. The flat 0.345 s across 2, 4 and 7 hosts was not parallelism; it was the cost of
> starting threads that all did nothing. I measured a code path that never waits and concluded that
> waiting was harmless. The explanatory sentence above — "the first thread's sleep covers the
> wall-clock wait for every other host" — describes behaviour that only holds when every deadline
> coincides, which was an artifact of choosing one interval for all 7 hosts.
>
> **What the bug actually does, measured 2026-12-30** with both hosts primed (so the sleep really
> happens), two *different* intervals, staggered arrivals:
>
> | Host | Interval | Asked at | Proceeded at | Entitled to proceed at |
> |---|---|---|---|---|
> | `slow.example.org` | 2.0 s | 0.00 s | 2.01 s | 2.00 s |
> | `fast.example.org` | 0.1 s | 0.06 s | **2.01 s** | ~0.10 s |
>
> The fast host was delayed **1.91 s by a host it never touched**. With gnomAD at 6.5 s
> (`config.py`) and agent 19 dispatching specialists concurrently, one specialist doing k gnomAD
> lookups stalled every other specialist's HTTP for roughly 6.5 s × k.
>
> **After the fix** (reserve the slot under the lock, sleep outside it): fast host **0.11 s**, slow
> host still 2.01 s. Per-host spacing is unchanged; only *who* waits changed.
>
> | | fast host proceeds at | slow host proceeds at |
> |---|---|---|
> | before | 2.01 s | 2.01 s |
> | after | **0.11 s** | 2.01 s |
>
> Found by the UI-redesign session's performance auditor and confirmed here independently before
> any code changed. Pinned by `tests/genomics/test_throttle_does_not_block_other_hosts.py`, which
> fails against the old implementation (*"the fast host proceeded at 0.81s; it was entitled to
> proceed at ~0.05s"*) and carries an accepted twin asserting per-host spacing still holds, so the
> fix cannot degenerate into no throttling at all.
>
> **The lesson, which is the point of keeping this section rather than deleting it:** an experiment
> that cannot distinguish the two hypotheses is not evidence for either. Seven hosts on one shared
> interval looked like a *stronger* test than two hosts on different intervals — more hosts, more
> contention — and it was strictly weaker, because identical deadlines hid the very interleaving
> the hypothesis was about. Before recording a negative result, ask what the measurement would have
> looked like if the bug *were* real.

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

> ### CORRECTION (2026-12-29, same day): the paragraph that stood here was WRONG
>
> It read: *"Every other agent's tests pass with concurrency on. Code reading agrees with the
> experiment: of the 14 agents that hold a 'has a search happened' Event, only
> `experiment_designer.py:224` reads it during a call; the rest read it after the loop, where
> ordering cannot matter."*
>
> **Both halves of that are false, and the experiment never supported it.** See §6. The
> conclusion was drawn from a clean test result that could not have detected the problem.
> It is kept here, struck through, because deleting a wrong claim hides the mistake that
> produced it.

The builder was asked for a default of 4, measured that it broke those tests, and **refused to
weaken agent 17's guard to make its own ticket pass** — the correct call, and the behaviour
`CLAUDE.md` asks for.

**Not yet claimed: the end-to-end effect on a real run.** The 3.9× is the tool-execution portion
only. How much of a real agent run it recovers depends on how often a turn contains more than one
tool call, which needs live runs to measure (§4). No end-to-end number is asserted until then.

---

## 6. The most important finding: a green test run that proved nothing

This section exists because §5's T2 entry originally recorded a **false** safety conclusion, and the
way it was reached is a trap worth more than any speed-up in this document.

### What was claimed, and why it looked solid

Setting `max_parallel_tools` to 4 globally failed **exactly 10 tests, in only 3 files**, all of them
agent 17's or the loop's own wall-clock tests. Every other agent's suite stayed green. A separate
reading of the code appeared to agree: of the 14 agents holding a "has a search happened" `Event`,
only `experiment_designer.py:224` seemed to read it *during* a tool call. Two independent lines of
evidence, both pointing the same way. The conclusion drawn was that only agent 17 is order-dependent
and the other eleven could safely opt in.

### Why it was wrong

`src/bioagents/agent/loop.py:185`:

```python
if max_parallel <= 1 or len(calls) <= 1:
    return _run_tools_serially(...)
```

**A turn with one tool call never takes the concurrent path.** So a test suite that never scripts a
turn with two or more tool calls never executes the parallel code, whatever the setting. Counting
scripted multi-call turns per suite (by instrumenting `FakeLLMClient.complete`):

| Agent | Scripted responses | Multi-call turns | Max calls in a turn |
|---|---|---|---|
| 2 literature_qa | 501 | 3 | 2 |
| 5 genomic_analyst | 693 | 8 | 2 |
| **6 structure_validator** | 230 | **0** | 1 |
| **7 variant_interpreter** | 219 | **0** | 1 |
| **8 transcript_analyst** | 195 | **0** | 1 |
| **9 singlecell_analyst** | 200 | **0** | 1 |
| 10 docking_agent | 398 | 2 | 2 |
| 11 medchem | 228 | 54 | 3 |
| 12 target_prioritiser | 234 | 6 | 2 |
| **13 pathway_analyst** | 647 | **0** | 1 |
| 14 trials_analyst | 1035 | 9 | 2 |
| 17 experiment_designer | 518 | **118** | 4 |

Five agents' suites (6, 7, 8, 9, 13) contain **no multi-call turn at all**: their green result
carried exactly zero information. The six that do have multi-call turns simply never pair a search
with the guard-reading submit call. Agent 17 is not structurally different from the rest — it is
the only agent whose tests *deliberately* script that pairing (`test_experiment_designer.py:429`,
with its accepted twin at `:438`).

So "only 10 tests fail" measured **test coverage of multi-call turns**, not safety.

### What is actually true

**All eleven agents** read mutable state populated by a different tool *in the same turn*, inside
their `submit_*` guard. Verified by running the production guards, not by reading them:

| Agent | Wired at | Read during the guard |
|---|---|---|
| 2 | `literature_qa.py:206` `search_ran=searched.is_set` | `:100 if not search_ran()` |
| 5 | `:1462` | `:1118`, `:1124` `searched.is_set()` |
| 6 | `:1786` | `:1367 if not searched.is_set()` |
| 7 | `:449` | `:241` `state.outcomes()`, `:246` `evidence_for()`, `:263` `state.labels()` |
| 8 | `:911` | `:672`, `:678` |
| 9 | `:1020-1022` | `:668`, `:678` (via `self.searched` at `:877`) |
| 10 | `:1233` | `:726 if not searched()` plus `state.records()/outcomes()` |
| 11 | `:1248` | `:641 if not search_ran()` plus `state.refusals()` |
| 12 | `:737` | `:360 if not search_ran()` |
| 13 | `:1077` | `:697 if not search_ran()` |
| 14 | `:1106` | `:888 if not searched()` **and** `:884 outputs.searched_conditions()` |

Agent 7 holds no `searched` Event but is not exempt: its guard reads `_RunState`, filled by the
`_observed` wrapper on every variant tool. On top of that, every one of these guards reads the
shared `RetrievalSession` to run the citation guard.

### Two reproductions, run against the real code

**Agent 2 — fails closed.** One turn asking for `vector_search` then `submit_answer`:

```
max_parallel_tools=1: stored_submissions=1 -> accepted: true
max_parallel_tools=4: stored_submissions=0 -> accepted: false,
  failures: ["not_found needs a completed vector_search first; none has been run"]
```

**Agent 5 — fails OPEN. This is the serious one.** With one earlier failed search recorded, a turn
of `vector_search` (which succeeds) plus `submit_report(status=not_found,
literature_status="unavailable")`:

```
max_parallel_tools=1: accepted_submissions=0 -> failures: ["literature_status \"unavailable\" but a
  vector_search completed in this run: use \"searched\""]
max_parallel_tools=4: accepted_submissions=1 -> accepted: true
```

Concurrency lets agent 5 file a report stating the literature was unavailable **when a
`vector_search` completed successfully in that same run**. That is a rule-5 evidence guard being
*weakened by a race*, not a wasted step. Agents 8 (`transcript_analyst.py:672`) and 9
(`singlecell_analyst.py:668`) have the identical `unavailable` branch and the same exposure. Agent
14 is arguably worse: the disease-name *exemption* from its wording guard (contract 18.21/18.37,
the "Heart Failure" case) is keyed on same-turn search state, so a race can withdraw a legitimate
exemption and **refuse correct output** — the failure mode `CLAUDE.md` records as having misfired a
dozen times.

### Consequence

**No agent is opted in. `max_parallel_tools` stays at its default of 1 everywhere**, so the feature
is inert until the guard-ordering problem is solved properly. The 3.9× is real but currently
unreachable. Two candidate designs, neither attempted:

1. **Exclude the `submit_*` tool from the fan-out** — run the turn's other calls concurrently, then
   the submit alone, after they finish. That makes every guard read order-independent, and the
   remaining calls are the slow API-bound ones concurrency is actually for. Needs a change to
   `loop.py`.
2. **Snapshot the run state once per turn, before any call starts,** and have guards read the
   snapshot.

Either way, **the eleven suites need same-turn search+submit cases added first**, because five of
them currently cannot observe this class of bug at all.

### The lesson

A passing test suite is evidence only about what it exercises. Before trusting a green run as proof
that a change is safe, **check that the changed code path actually ran.** Here, a one-line guard
clause (`len(calls) <= 1`) silently excused five whole agents from the experiment, and two
independent-looking lines of evidence agreed with each other because the second was a misreading
of the same code the first failed to exercise.

---

## 7. T8: shared HTTP connection pools (measured)

Finding F3 said the HTTP clients are rebuilt per command and per specialist task and never closed.
Both halves were true, and the second was understated.

**Latency, measured.** 8 sequential specialists, one request each to `rest.genenames.org`, caching
off, 0.5 s between specialists so the per-host interval does not fire in either arm — so the only
variable is TCP+TLS setup against connection reuse. Machine: darwin 25.5.0, Apple Silicon,
Python 3.14. Figure is time spent inside the 8 requests.

| | runs (total in-request ms) | median | per request |
|---|---|---|---|
| before (a client per specialist) | 3096, 3508, 2283, 3396, 2296, 2626, 2160 | **2626 ms** | 212-240 ms |
| after (one pooled client) | 1480, 2061, 1831, 1891, 1819 | **1831 ms** | 169-190 ms |

**≈0.8 s over 8 requests, ≈40 ms per request** — one TCP+TLS handshake (`curl` measures connect
56 ms, TLS 80 ms cumulative on a cold path). This is **real but modest**, and no end-to-end report
speed-up is claimed: a report's wall clock is dominated by model calls, so 40 ms per avoided
handshake is small. Claiming otherwise would need live runs.

**The structural number is the bigger one.** Counted with the real helpers against real objects:

```
before: 25 client lookups across 8 specialists -> 25 httpx connection pools, 0 closed
after:  25 client lookups across 8 specialists -> 11 pools, and 0 still open when the command ends
```

So the leak is 25 sockets' worth of pools per report, now none. F3's "8+ pools" estimate was low.

### The finding that matters more than the speed-up: we exceed published rate limits

`genomics/cache.py:234` declares `self._last_request_at` as an **instance** attribute. Spacing is
therefore correct within one client, but **every newly constructed client starts with an empty clock
and gets a free, unspaced request to every host.** Measured on the pre-T8 code, 8 separate clients
on 8 threads, 3 requests each:

```
before: 24 requests, smallest gap seen 0.000 s, busiest second 24 requests, wall 0.69 s
after:  24 requests through one pooled client, smallest gap 0.336 s against a 0.34 s interval
```

24 requests inside one second against a host intended to see about 3/s. `CLAUDE.md` promises
"10 req/s with the key, 3 req/s without". We were not keeping that promise, and the cost of being
wrong is the owner's NCBI key being blocked.

Pooling cuts the multiple from ~25x to ~3x but **does not fix it**: nine hosts are reachable from
more than one pooled client (`eutils.ncbi.nlm.nih.gov` from genomics, identity and variants, and so
on), so with an NCBI key the worst case is 3 x 9/s ≈ 27/s against a documented 10/s. The real fix is
a process-wide, host-keyed throttle, and per 18.19/18.27/18.34 it must live in **one** place rather
than being copied into the six client classes. Ticket T11.

**Not done here:** `api/runner.py` builds its own `Deps` and still creates a client per request. The
fix is to open one pool in the app lifespan and pass it in; the pool is already thread-safe.

### Note on `cache_hit_ratio`

`RunProfile.cache_hit_ratio` is `reads / (reads + uncached input)` — cache **writes** are excluded
from the denominator by design. A first call that writes a 10,000-token prefix and a second that
reads it reports ≈0.99, not ≈0.50. Self-consistent and documented, but do not compare the figure
across runs with different write volumes.

---

## 8. T11: one process-wide per-host throttle (measured)

The fix for §7's finding. The clock was a per-instance attribute, so every newly constructed client
started with an empty per-host clock and got a free, unspaced request to every host.

"Before" is the client loaded straight from git, not a simulation. Stub transport, no network.
Host `eutils.ncbi.nlm.nih.gov`, no API key, so the required interval is 0.34 s.

```
BEFORE  4 clients, 8 threads, 24 requests in 1.706 s | smallest gap 0.000 s | most in any one second: 12
AFTER   4 clients, 8 threads, 24 requests in 7.826 s | smallest gap 0.335 s | most in any one second: 3
AFTER   8 clients, 8 threads, 24 requests in 7.826 s | smallest gap 0.336 s | most in any one second: 3
```

With an NCBI key (interval 0.11 s), 3 separately built clients, 12 threads: 36 requests in 3.852 s,
smallest gap 0.105 s, **at most 10 in any one second** — which is exactly what NCBI allows with a key.

**Honest caveat on the gaps.** The smallest *observed* gap (0.335 s against a 0.34 s constant) is a
few ms under the interval. That is OS thread-scheduling jitter between the throttle granting a slot
and the request being timestamped, **not an early grant**: the recorded slots are exactly
`last + interval` (measured scheduled gaps `0.339999999851` x4, float rounding only). The 0.34 and
0.11 constants are themselves padded above 1/3 s and 1/10 s for this reason. Against the documented
limits the result is clean: never more than 3 requests in any one second without a key, never more
than 10 with one.

**Tests did not get slower.** Whole suite, same machine, back-to-back pairs (this machine drifts
~20% between single runs, so only the pairs are meaningful):

| | before | after |
|---|---|---|
| `pytest -q` | 77.99 s | 77.75 s |
| **time inside the throttle, whole suite** | **8468 calls, 0.007 s** | **8468 calls, 0.008 s** |

Identical call counts and 8 ms total. A process-global clock could easily have made unrelated tests
wait on each other; it did not, because a client built with an injected clock gets a *private*
throttle — mixing a fake clock's timestamps with `time.monotonic`'s in one dict would compute
nonsense waits, so partitioning by time source is required for correctness and isolates fake-clock
tests as a side effect.

**Did the changed path actually run?** (§6's lesson.) A pytest plugin counted, over the whole suite:
`{'calls': 8468, 'shared': 1680, 'second_request_to_same_host': 4557, 'spacing_enforced': 2731,
'private': 6788}` — so 1,680 calls go through the process-global throttle under existing tests,
across 27 test files. What the suite does **not** contain is two separately constructed clients
hitting one host concurrently; that is why the standalone measurement above exists, and it is the
test still to add.

**A cache hit does not consume throttle budget and is not delayed, before or after** — verified with
a spy, not assumed: `HttpCache` short-circuits above the transport in `get_bytes`, `get_json` and
`post_json`, all of which return before the wait is reached. (`exists()` does a real HEAD and is
never cached, so it always takes a slot. Unchanged.)

### Still open after T11

- **Two clients kept their own clocks** and one hits the same host: `literature/ncbi.py:122`
  (`EUTILS_BASE_URL` is `eutils.ncbi.nlm.nih.gov`, and it has **no disk cache**, so agent 1's ingest
  path can still burst on NCBI alongside the genomics clients) and `structure/sources.py:213`. Its
  comment even reads "keep the spacing global", which it does not achieve across instances. Ticket T13.
- **The interval is still per client, only the clock is shared.** `gnomad.broadinstitute.org` sits in
  `VARIANT_HOSTS` at the default 0.34 s while the dedicated gnomAD client uses 6.5 s, so the variants
  client can legally fire 0.34 s after a gnomAD request and exceed gnomAD's 10-per-60-s budget.
  Fixing it means a per-host *minimum interval* table, or taking the longest interval any client
  declares for a host — which changes how long a wait is, so it is an **owner decision**, not a
  refactor.

---

## 9. T12 / T15 — the tiered price was applied to the wrong thing

**This was a defect this wave introduced, not one it found.** While Haiku's price was flat, summing a
model's token usage and pricing the sum was harmless. Once 20.2 added the 100K-token tier, the same
code started reading the upper rate for runs that never sent a prompt anywhere near 100K.

Measured, with `claude-haiku-5-5` at $0.10/$0.50 below the threshold and $0.50/$2.50 above it:

| | 15 calls of 10,000 tokens each | what Anthropic bills |
|---|---|---|
| before | $0.0938 | $0.0187 |
| after | $0.0187 | $0.0187 |

**5.0× overstated.** Every call was genuinely base-tier; only their sum crossed the line. This fed
agent 19's $1 cap and its $0.35 review reserve, so specialists and the agent 18 review could be
stopped on money that was never spent.

It existed in **three** places. T12 fixed two; T15 replaced the third with one shared helper
(`orchestrator.models.step_usage`) now called by both the API and the specialist adapter, because
18.19, 18.27 and 18.34 are three recorded occasions in this project where a duplicated rule was
fixed in one copy and left wrong in the others.

Two properties verified independently of the subagents' reports:

- An unknown price still makes the whole total `None`, never `0.0`. Agent 19 treats unknown as
  over-budget, so this is the fail-closed direction and had to survive the refactor.
- An `llm` step that recorded a model but **no** usage — which is what `agent/loop.py` writes when a
  call errors — is skipped rather than priced at zero. The two old implementations disagreed here;
  one shared implementation cannot do both. A specialist whose only model call failed now reports an
  unknown cost instead of a free one, because reporting a failed run as $0.00 is fail-open.

`math.fsum` is used for the total. One correction to the reasoning in its favour: builtin `sum()`
has used Neumaier compensation since Python 3.12, so the naive comparison is not as bad as stated —
but `+=` in a loop is still uncompensated, and `fsum` is exact and order-independent regardless.

### Why the existing suite could not see any of this

`tests/agents/test_orchestrator.py:382-384` says outright that its token counts are chosen so the
per-call and summed tiers agree. Three agents independently confirmed the suite was blind. The
regression test now pins N sub-threshold calls summing past the threshold, **with the accepted twin**
— a single genuinely-above-threshold call must still price at the upper rate, or a "fix" that simply
ignored tiers would pass.

## 10. T13 — the ingest path was not inside the rate limit it promises

`literature/ncbi.py` talks to the same `eutils.ncbi.nlm.nih.gov` host as the genomics clients, kept
its own per-instance clock, and has no disk cache. Its comment read "keep the spacing global", which
it did not achieve across instances.

| | four separately built NCBI clients, four requests |
|---|---|
| before | wall 0.001 s, smallest gap 0.0001 s — an effective **4,408 req/s** |
| after | wall 1.026 s, every gap at the 0.34 s interval |

Against the ~2.9 req/s the project promises NCBI without an API key. `structure/sources.py` was the
same for UniProt, PDBe, AlphaFold and RCSB.

Verified afterwards, not assumed: `grep -rn "_last_request_at" src/` now matches **only**
`genomics/throttle.py`, and all three `_wait_for_slot` definitions delegate to it. **No client in
`src/` keeps its own request clock.**

Cost: a small order-dependence in test *duration* (one real-clock NCBI test may wait an extra
0.34 s depending on what ran before). An autouse `reset_shared_throttle()` fixture now covers the
literature, genomics and structure suites. Note the test-writer **could not reproduce** the
353 → 644 ms figure T13 reported, measuring 0.35 s either way; the fixture is correct regardless, but
that specific number is unconfirmed and is recorded here as unconfirmed.

## 11. T14 — what the test backfill actually proved

The only internet-facing code in this wave shipped with no tests. 283 were added, each area
mutation-checked, with the mutation and what caught it written out in
`tests/test_t14_tests_can_fail.py`.

**The result worth keeping.** Making `ApiKeyStore.caller_for` return on its first match is caught by
**0 of the 26** other auth tests — the mutation still returns the correct caller name. Only the test
that *counts* `hmac.compare_digest` calls sees it. That is the constant-time comparison property, and
without that one test the suite would have recorded a timing side channel as covered. This is §6's
lesson in miniature: a green run over a property nothing asserts proves nothing.

Mutation scores, as lower bounds over argument-free tests:

| Area | Mutation | Caught by |
|---|---|---|
| `api/auth.py` | early exit on first match | **0 of 26** + the one counting test |
| `api/ratelimit.py` | `>` instead of `>=` on the cap | 6 of 23 |
| `api/ratelimit.py` | `finish_run` frees every slot at once | 1 of 23 |
| `api/ratelimit.py` | `start_run` counts nothing | 9 of 23 |
| `http/pool.py` | check-then-build outside the lock | 3 of 20 |
| `viz/data.py` | caption drops the evidence tier | 2 of 44 + all 6 enumerated params |
| `viz/render.py` | the "no data" panel draws nothing | 3 of 11 |
| `orchestrator/models.py` | an unpriced model counts as $0.00 | both fail-closed pricing tests |

### A secret leak found by writing the test, not by reading the code

`api/auth.py` built its error message as `f"entry {position} ({name!r})"` where `name` came from
`entry.partition(":")[0]`. For an entry with **no** separator, `partition` returns the whole entry as
`name` — and the likeliest way to write a separator-less entry is pasting the secret with no name. So
`AuthConfigError` printed the key into the error, the log, and whatever collects logs, while `parse`'s
own docstring promised it names "the entry but never its key".

Fixed to report the position alone when no separator was found. Its strict xfail **XPASSed** on the
fix and was converted to an assertion; the accepted twin — a properly named entry still naming itself
— is asserted beside it, so the fix cannot over-correct into uselessness.

This is the project's own wording-guard lesson arriving in a new form: the pattern was chosen for one
sense of "the entry" and matched another.

## 12. F6 confirmed exactly — the effort lever is plumbed and nothing pulls it

Verified by reading the code, not inferred:

- `llm/types.py:44` — `LLMRequest.effort`, the five documented levels
- `llm/anthropic_client.py:93-94` — sets `output_config: {"effort": ...}` when not None
- `agent/loop.py:46` — `LoopConfig.effort`, same type
- `grep -rn "effort=" src/bioagents/agents/ src/bioagents/config.py` → **nothing**

So every agent runs at its model's default effort, which for all three pinned models
(`claude-opus-5-6`, `claude-sonnet-5-6`, `claude-haiku-5-5`) is `medium`.

**No effort value is recommended here.** Effort trades output quality against spend, and nobody has
measured this project's quality against it. Making the lever reachable from config is safe; choosing
a value without measuring is how output quality degrades quietly. The default stays `None` — send no
`output_config` — so reaching the lever changes no request until someone measures.

## 13. T17 — four findings on the only internet-facing code, and one blocker

| # | Before | After |
|---|---|---|
| 5 | a `RuntimeError` carrying `postgresql://bioagents:<password>@…` and a key fragment reached the uvicorn log as a raw traceback | neither string appears in the log; one line plus a reference id that correlates log and response |
| 8 | caller B read caller A's run: **200 with the full record**; a made-up id: 404 | both 404, **same status and same body** |
| 9 | `GET /v1/agents` five times with the bucket at 3: `[200,200,200,200,200]` | `[200,200,200,429,429]` with `Retry-After: 20`; `/health` still `[200×10]` on an empty bucket |
| 10 | a 1,012-character nginx error page echoed into `detail` verbatim | the API's own sentence, capped to one line |

Three details worth keeping:

- **Finding 5's comment was not merely stale, it was unachievable as written.** Starlette calls the
  500 handler and *then re-raises by design*, so no amount of care inside the handler keeps the
  traceback out of uvicorn's log. It took a middleware that answers the 500 itself. A comment
  asserting a security property that the framework makes impossible is worse than no comment.
- **Finding 8 had to match the body, not just the status.** Returning 404 for "not yours" but a
  different body would still tell an attacker which run ids exist. Scoping went into the `WHERE`
  clause, so another caller's run is *no row*, and no unscoped record can be built from it.
- **Finding 10's "600 characters" was in the wrong file.** That cap is `web/lib/server-api.ts:76`,
  the UI proxy. The Python API's echo was worse — uncapped `str(exc)`. Both are now understood: with
  the API guaranteed to answer a structured error, the UI's fallback only fires when something
  *between* the UI and us answers, which is exactly when it should not be shown.

### Landing blocker: the security control is not verified against Postgres

Finding 8's fix **is** SQL — `WHERE id = %s::uuid AND config->>'api_caller' = %s`, plus a
`config = config || %s` tag — and it ran only against an in-Python cursor stand-in, because a
worktree has no `.env` and the DB tests skip there. Checked by hand instead:
`runs.config` is `JSONB` (migration `0001_init.sql:44`), so `->>` and `||` are both valid, and `id`
is the primary key, so the added predicate filters one row and needs no index.

That removes the likeliest failure mode but is **not** the same as running it. Before this is
deployed, `RUN_DB_TESTS=1` in the main checkout must cover: a run tagged for caller A is invisible
to caller B, and a row with no `api_caller` is invisible to everyone. **Do not treat finding 8 as
closed until that passes** — an access control that has never touched its database is a claim, not a
control.

### Behaviour change the owner should decide on

A run started from the **CLI** carries no `api_caller`, so it is now 404 at `/v1/runs/{id}` for every
key. That follows directly from "a row with no recorded caller belongs to nobody", which is the
fail-closed reading — but it means the UI cannot open a permalink for a CLI-started run. Owner's
call: leave it closed, or let the API read untagged runs (which re-opens them to every key).

## 14. T21-T25 — the second round of fixes, and the only latency win that reaches the product

Measured 2026-12-30, after the five tickets of this round merged.

### 14.1 Report latency: 240.14 s → 120.07 s (2.00×)

The headline number of the whole wave, and the first one that a researcher would actually feel.
Reproducible: `python -m bioagents.bench.report_latency --specialists 6 --calls 5 --delay 8.0
--parallel 1 4`, which drives the **real** agent 19 — real routing, plan and draft loops, tool
registry, `Budget`/`BudgetedLLM`, sentence guard, markdown writer, wave dispatch — against a fake
model that waits before each call. No network, no database, no money.

| max_parallel_specialists | wall clock | speed-up | model calls | cost | peak overlap |
|---|---|---|---|---|---|
| 1 | 240.14 s | 1.00× | 30 | $0.0078 | 1 |
| 4 | 120.07 s | 2.00× | 30 | $0.0078 | 4 |

Cost identical, model calls identical (30), logged steps identical (10).

**Why 8 s a call:** a reviewed report is ~4 minutes over ~30 model calls inside its 40-step budget.
The serial arm came out at 240.14 s, i.e. it reproduces the real 4 minutes — that is the point of the
figure, not a coincidence. A tenth-scale run (`--delay 0.8`) gives 24.10 s → 12.08 s, the same ratio,
so the speed-up is delay-independent.

**Why 2.00× and not 4×, exactly:** of the 30 calls, 5 are irreducibly serial (plan 2, draft 2,
review 1 = 40 s), the first specialist runs alone by design (5 calls = 40 s), and the step reserve
admits only 5 of 6 planned specialists, so wave 2 is 4 specialists in parallel (40 s). 40+40+40 = 120.
More specialists per report widens the gap; **the 5-call serial spine does not shrink.** Anyone
promising 4× from this lever is counting the spine as parallelisable.

### 14.2 The database tests finally ran

CONTRACT 20.6 and §13 both recorded that `tests/api/test_run_scoping_db.py` had **never executed** —
an access control that has never touched its database is a claim, not a control. On 2026-12-30 it
ran against the local Postgres (`.env` loaded inside Python via `dotenv_values`, never shell-sourced):

```
tests/api/test_run_scoping_db.py ............  12 passed in 5.09s
```

Twelve ran, twelve passed, none skipped. **Finding 8 is closed by execution, not by argument.** The
whole suite with `RUN_DB_TESTS=1`: **16,659 passed, 4 skipped, 2 xfailed** — against 439 skipped
without it.

Migration `0008_run_cost.sql` was applied the same day; all five columns are present on `runs` and a
second apply reports nothing to do.

### 14.3 The rest of the round

Fixes whose value is correctness, not speed, so they have no before/after timing:

- `step_usage()` no longer drops an unreadable `llm` step silently — `unreadable_steps` is additive,
  so both existing callers needed no change, and `model_calls` still *excludes* those steps because
  the tokens of a call that failed before the API answered are unknown and must not be guessed.
- The autouse throttle reset now covers the whole suite instead of three packages, so a test can no
  longer inherit throttle state and pass for the wrong reason.
- `_SharedEmbedder` now serialises `count_tokens` too, which is how the one tokenizer is reached.
- `docking_score_spec` no longer excludes a compound on one screen and plots it on another.
- A **mandatory caveat can no longer be truncated away**: `_capped_notes` inverts the default, so a
  note added later is protected unless explicitly named optional.
- `matplotlib` is declared in `pyproject.toml` (it was in `requirements.txt` only, so an editable
  install per the README left the viz layer failing at import).
- A timed-out or crashed `ask` run is now tagged with its caller **before** the first model call, so
  it is readable afterwards by its owner and still a 404 for everyone else. The owner's fail-closed
  rule for untagged CLI runs is unchanged and re-pinned by test.
- `AgentRunner` (808 lines, previously untested — findings 1 and 6 both lived there) has 61 tests.
- The web UI is no longer an open proxy: unauthenticated `curl` is refused on every paying route.

### 14.4 One honest negative

`max_parallel_tools` is still 1 and no agent has opted in, so the 3.9× measured for parallel **tool**
calls in §3 remains **unrealised in the product**. It is a measured capability, not a delivered
improvement, and it should not be counted twice alongside 14.1 — they are different levers.

---

## 15. A report in under 45 seconds — measured, and not reached

Measured 2027-01-02, after the source cache, the per-gene prefetch and the router shortlist were built.
The target was a full report in **under 45 s**. It was not reached, and the measurement says why.

Reproducible, and the same harness as §14.1 (real agent 19, fake model that waits `--delay` before each
call, no network, no database, no money):

```
PYTHONPATH=src python -m bioagents.bench.report_latency --routing --specialists 6 --shortlist 3 \
    --calls 9 --delay 8.0
```

### 15.1 The two arms

| specialist calls | report | wall clock | under 45 s | specialists run | model calls | cost |
|---|---|---|---|---|---|---|
| 9 | no shortlist, 6 planned | 192.10 s | **no** | 2 | 24 | $0.0057 |
| 9 | router shortlist of 3 | 192.10 s | **no** | 2 | 24 | $0.0057 |
| 5 | no shortlist, 6 planned | 128.07 s | **no** | 5 | 31 | $0.0078 |
| 5 | router shortlist of 3 | 128.08 s | **no** | 3 | 21 | $0.0048 |

Where the 9-call report's time goes: specialists 144.06 s (75.0 %), plan 16.01 s (8.3 %), draft 16.01 s
(8.3 %), review 8.01 s (4.2 %), shortlist 8.01 s (4.2 %), rendering and routing 0.00 s. At 5 calls:
specialists 62.5 %, plan 12.5 %, draft 12.5 %, shortlist 6.2 %, review 6.2 %.

### 15.2 Why 45 s is not reachable by narrowing the plan

The calls that **cannot** overlap are the shortlist (1), planning (2), drafting (2) and the review (1):
six calls, 48 s at 8 s a call, before any specialist runs at all. That is already over the target. Then
the first specialist of every report runs alone, because `Budget.can_add_concurrent` admits a second only
once one has finished (§14.1, CONTRACT 20.8), so even a one-specialist-per-wave report adds 9 more calls.
**Nothing in this ticket shortens the serial spine**, and the spine alone misses 45 s.

Reaching 45 s needs a different lever: fewer sequential model calls on the report's own path (a planner
and a writer that are one call each, a review that overlaps drafting), or faster calls (a smaller model
for the spine, which is a routing decision the owner makes). Both are outside this ticket.

### 15.3 What the shortlist did change, and what it cost

At 5 calls a specialist -- the parameters §14.1 used -- the shortlist cut the report from 31 model calls
to 21 (-32 %) and from $0.0078 to $0.0048 (-38 %), for the same wall clock. At 9 calls it changed neither:
the step reserve already stopped the report at two specialists, so what the shortlist changes there is
*which* two run, and that the report no longer lists four planned tasks as never started.

It is not free. Against §14.1's 120.07 s for the same 5-call configuration, this round measures 128.07 s:
the shortlist call is one more 8 s step on the serial spine. **The router shortlist buys model calls and
cost, and spends about 8 s of wall clock to do it.**

### 15.4 What is not measured here

The source cache and the prefetch are not in these numbers and cannot be: the benchmark makes no HTTP
request at all, and a prefetch only runs for a report that owns a shared client pool. What they save is
the fetching inside a specialist's own steps, which §2.3 already measured as small beside the model calls
(40 ms a handshake against 8 s a call). They were built to stop a second question about the same gene from
re-fetching, and to start the gene's fetches before the model asks -- **not** to move the wall clock of
the first report, and these measurements do not claim that they do.
