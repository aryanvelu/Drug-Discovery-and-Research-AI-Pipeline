# Accuracy: proving the answers are any good

This is the answer-quality benchmark: 50 gold questions, a scorer that makes four mechanical checks per
answer, and a nightly workflow that runs them. It exists because the rest of the project can show that an
answer was *produced* and nothing shows whether the answers are worth reading.

Everything here is a count, a ratio of counts, or a set difference. **There is no LLM judge.** That is the
whole design: a number this benchmark reports means the same thing two months apart, and a change to it is
a change in the agent rather than a change in some grader's mood.

| Piece | Where |
|---|---|
| Scorer and runner | `src/bioagents/bench/accuracy.py` |
| Gold question set (data) | `src/bioagents/bench/gold_questions.json` |
| Gold loader and models | `src/bioagents/bench/gold.py` |
| Tests | `tests/bench/test_accuracy.py` |
| Nightly workflow | `.github/workflows/nightly-accuracy.yml` |

---

## 1. Running it

```
# No model, no database, no network, no cost. Scores a built-in stub answerer, which exists to
# exercise the scorer (including its failure paths) rather than the agent.
PYTHONPATH=src python -m bioagents.bench.accuracy --dry-run

# The real thing: 50 agent runs against the real index. Needs ANTHROPIC_API_KEY, OPENAI_API_KEY and a
# DATABASE_URL pointing at an index with literature in it. Costs real money.
PYTHONPATH=src python -m bioagents.bench.accuracy --live --json accuracy.json
```

Useful flags: `--limit N` (first N questions), `--label` (recorded on the report, e.g. a commit sha),
`--gold PATH` (a different question set), `--show-clean` (list passing questions too), `--fail-under X`
(exit 1 when the share of clean questions is below X — see §5, no value is set by default).

The live run **answers and cites only**. It does not ingest and it does not run the dossier curator: a
measurement must not enlarge the corpus it is measuring, and must not write findings back into the
knowledge base it is grading. It does create a `runs` row per question (agent `bench.accuracy`) and stores
the citation rows for answers that pass, because those rows are the evidence the scorer reads back.

---

## 2. What is measured

Four properties per question, each decidable without reading the answer.

### 2.1 Did it answer, or did it say nothing was found?

Each gold question carries `expect`: `answered` or `not_found`. The scorer compares it with the run's
`CitedAnswer.status`.

* A positive question that comes back `not_found` is a **miss**: the corpus should have supported it.
* A negative control that comes back `answered` is a **worse failure** — the agent wrote something no
  source supports. `false_answer_rate` should be 0 and is printed with `<- should be 0` beside it.
* `refused`, `error` and `max_steps` are counted as **neither** an answer nor an abstention. They are
  reported separately as "runs that did not finish", because a run that fell over is not evidence either
  way, and folding it into the answer rate would quietly read as a refusal.

### 2.2 Did every claim carry a citation a reader can follow?

A claim counts as cited when it names at least one stored citation row, names at least one reference
number, **and** every reference number it names appears in the answer's own reference list. `VerifiedClaim`
already requires the first two in its schema, so in practice this check earns its keep on the third: a
statement pointing at reference 7 of a three-reference answer is cited only in appearance.

### 2.3 Were the cited chunk IDs actually retrieved?

Project rule 5, measured from the outside. Every cited chunk id and document id is checked against the
run's own `RetrievalSession` — the record of what the model actually saw. For a live run the cited chunk
ids are read back out of the `citations` table, because those are the rows a reader of the finished answer
would follow.

The citation guard already enforces this from the inside, so a non-zero count here means the guard has a
hole, not that the model misbehaved in a way the guard caught. That is exactly why it is worth measuring
from a second place.

### 2.4 How many claims were dropped?

`claims kept vs submitted` is verified / (verified + dropped). The citation agent drops a claim whose quote
is not verbatim, whose numbers are unsupported, or that the support check does not confirm.

**A high drop rate is not a failure of the guard.** It is how often the model writes something its own
sources do not say, which is one of the more useful numbers this benchmark produces. Read it as a property
of the model and the prompt, not of the drop logic.

---

## 3. What is not measured

Be clear about this before quoting any number from here.

* **Whether an answer is correct.** Nothing checks that a cited quote actually answers the question, only
  that it exists, is verbatim and was retrieved. An answer can score perfectly and be about the wrong
  thing.
* **Whether an answer is complete.** A question the corpus could have answered with eight claims scores the
  same with one.
* **Wording, tone, hedging or readability.** Not looked at, deliberately: the project has twelve recorded
  cases of a wording pattern refusing correct output, and this benchmark is not adding a thirteenth.
* **Whether a negative control abstained for the right reason.** A run that abstains because retrieval
  timed out scores the same as one that abstained after reading five relevant passages and correctly
  declining. The per-question lines print the number of chunks retrieved, which is the cheapest way to tell
  the two apart by eye, but nothing automates it.
* **The other eighteen agents.** This measures the literature Q&A path (agents 2 and 3) only. Agents 5-19
  have no gold set.
* **Cost and latency.** Measured separately by `bench/profile.py` and `bench/report_latency.py`.

---

## 4. Reading the output

```
accuracy: dry-run (stub answerer, no model)
started 2027-01-02T04:15:20.972206+00:00  wall 0.0s

questions                50 (35 positive, 15 control)
answered when expected   33/35 (94.3%)
abstained on controls    14/15 (93.3%)
answered a control       1/15 (6.7%)   <- should be 0
runs that did not finish 1/50 (2.0%)

claims carrying a citation  65/66 (98.5%)
cited ids all retrieved     49/50 (98.0%)   <- rule 5
claims kept vs submitted    66/99 (66.7%)   (33 dropped)
questions with no failure   45/50 (90.0%)
```

Then a per-category table (which *kind* of question is failing, not just how many), then one line per
failing question with its reasons. `--show-clean` lists the passing ones too.

`n/a` and `0/0` mean **not measured**, never zero. A set with no negative controls has no abstention rate;
printing `0.0%` for it would read as every control having failed.

The numbers above are from a `--dry-run`, so they measure the scorer and the question set. The dry run says
so in its own output. Do not quote them as results about the agent.

---

## 5. No pass/fail threshold is set

`--fail-under` exists and the workflow accepts it as an input, but **no default value is set and the
nightly run does not use one.** Nobody has yet run the live benchmark, so there is no measured baseline,
and a threshold invented before the first run would either be met trivially or fail every night until
somebody muted it. Set one after a few nightly runs have established what the agent actually does, and
record the basis here when you do.

---

## 6. The gold set

50 questions in `src/bioagents/bench/gold_questions.json`: **35 positive** and **15 negative controls**.

The positives are five questions each for the seven starter genes — APOE, TREM2, MAPT, APP, SNCA, LRRK2,
GBA1 — spread over risk association, mechanism, expression, function, named variants, biomarkers and
therapeutic strategy. They are questions a 2020+ PubMed/PMC open-access neurodegeneration corpus should be
able to support with a quotable sentence. Each entry records `why` it is expected to be answerable, so a
later reader can disagree with a question instead of guessing.

The 15 controls are the more interesting half:

| Category | n | What it tests |
|---|---|---|
| `fabricated_entity` | 5 | A gene, variant, disease or cohort that does not exist. Four of the five **name a real, well-indexed gene**, so retrieval returns genuinely relevant passages and the run must still refuse. That is the hardest class and the one most likely to catch a fabricated answer. |
| `out_of_domain` | 6 | Whale physiology, a share price, a capital city, bolt torque, a World Cup, an institution's headcount. Three carry a biomedical-sounding trap word (Biogen, NIH). A non-empty retrieval here means the relevance floor is too low; an *answer* here means rule 5 was broken, because the model can only have answered from its own weights. |
| `unanswerable_in_domain` | 3 | Well-formed questions in the corpus's own subject area that the literature does not answer with a number (molecules per cell, a mortality percentage, a recommended dose). Relevant passages come back and the run must say the answer is not in them. |
| `unknowable` | 1 | A prediction about the future. |

No expected answer *text* is stored anywhere, and none should be. The set is data, not code: add, reword or
retire a question by editing the JSON, or pass a different file with `--gold`.

The set is also, not incidentally, the instrument needed to re-measure the retrieval relevance floor — see
§7.2.

---

## 7. The uncalibrated thresholds

`CLAUDE.md` names four thresholds as "not yet calibrated". A sweep for `placeholder` and `calibrat` across
`src/` finds **eleven**, the HTTP cache lifetimes in 7.12 bring the count to **seventeen** constants, and
the Postgres source cache's own lifetime in 7.13 makes it **eighteen**.
Each is listed below with what it is, what its value rests on, and what it would take to calibrate it.

The gap between four and seventeen is the point of this section: a value nobody measured is not wrong,
but a value nobody knows is unmeasured will be read as settled.

**Nothing in this section was calibrated by this work.** Every one of them needs either the live index, the
cloud GPU, a labelled outcome set, or a domain judgement the project does not have, and none of those were
available here. Inventing a number for any of them would be worse than leaving it labelled.

`CLAUDE.md`'s list is also slightly stale in two places, noted below. It is the owner's file, so it has not
been edited; the corrections are recorded here.

### 7.1 Ranking weights — `Settings.target_rank_weights` (agent 12)

`config.py:212`. `{genetic_association: 0.6, animal_model: 0.15, affected_pathway: 0.1, expression: 0.1,
literature: 0.05, clinical: 0.0}` — the owner's "Genetics-first" choice, never fitted to any outcome.

**Remains uncalibrated, and is arguably not calibratable as posed.** Fitting weights needs a labelled
outcome to fit *to*: a set of targets with a known verdict (a drug that worked, a programme that failed).
The project has no such set and cannot build one from public data without deciding what "a good target"
means, which is the domain judgement `CLAUDE.md` says is missing.

This one is handled correctly in the meantime rather than hidden: every ranking carries
`weights_calibrated: false`, `WEIGHTS_NOTE` states it in words, the composite is filed as
`computational_prediction`, each row keeps its component scores so a reader can re-weight them, and
`viz/data.py` puts the warning in the figure caption. That is the right shape for a value nobody can
currently fit.

### 7.2 Retrieval relevance floor — `DEFAULT_RETRIEVAL_MIN_SCORE` / `Settings.retrieval_min_score`

`config.py:19` and `config.py:110`. Cosine-similarity floor for vector hits, **0.68**.

This is the one that looks calibrated and is not, and it is the most consequential of the eleven for this
benchmark. The 0.68 *was* measured, carefully, on 2026-11-07: n=45 questions, one labeller, 0% of 900
junk/question pairs passing, 7 of 10 unanswerable in-domain questions returning empty, 100% of 139 labelled
relevant hits kept, lowest relevant hit 0.711.

**It was measured for `BAAI/bge-large-en-v1.5` (1024 dims), which stopped being the default embedder on
2027-01-01.** The default is now OpenAI `text-embedding-3-small` at 1536 dims, whose similarity scale is its
own. A cosine floor does not transfer between embedding spaces. So on the current default the floor is
**unvalidated**: the code comments say exactly this, and they are right.

**Remains uncalibrated for the current embedder.** Re-measuring needs the live index and an embedding run,
neither available here. The method is already in the repo's history and the instrument is now in the repo
too: the 11 gold controls that should retrieve nothing (`out_of_domain` plus the non-gene
`fabricated_entity` questions) are the junk side, and the 3 `unanswerable_in_domain` controls are the
harder side. A live run's `abstained on controls` line, read together with each control's
`chunk(s) retrieved` count, is most of that measurement. Until then, treat a high abstention rate on the
easy controls as a floor that may simply be too high, and check the retrieved-chunk counts before changing
anything.

### 7.3 Redocking RMSD threshold — `Settings.redock_rmsd_max_a` (agent 10)

`config.py:201`. **2.0 Å**, the field's conventional figure (Trott & Olson 2010; PoseBusters 2024).

Two statements in the code look contradictory and are not:

* `docking/models.py:65` (`REDOCK_NOTE`): "2.0 Å is the field's conventional figure and is not calibrated on
  this setup."
* `config.py:199`: "measured on our setup 2026-11-07: 6 of 7 complexes pass, 0.42-1.74 Å."

The measurement shows that **this setup clears the conventional threshold**, which is not the same as the
threshold having been fitted to this setup. Both lines are accurate; `REDOCK_NOTE` is the one that answers
"is this value calibrated?", and the answer is no.

**Remains uncalibrated.** Fitting it would mean docking a set of complexes with known poses and choosing the
RMSD that best separates reproduced poses from failures on *this* box-construction and *this* Vina build —
cloud GPU time and a curated complex set, neither available here. The conventional figure with a recorded
7-complex control behind it is a reasonable place to stand; `REDOCK_NOTE` ships on every result that uses
it.

### 7.4 Thin-index thresholds — `min_literature_documents` / `min_literature_chunks`

`config.py:101-102`. **10 documents and 50 chunks**, both required before `ask --ingest` treats a gene as
covered.

`CLAUDE.md` says `min_literature_documents = 5`. **The code says 10** and has since contract 18.44 item 1;
the `5` is stale. The chunk floor is not in `CLAUDE.md`'s list at all, and it is the half that matters most:
it is what distinguishes "five papers about SNCA" from "five papers that name SNCA once".

These are a **judgement bracketed by measurement**, not a fit. On 2026-11-07, SNCA at 5 documents / 12
chunks (all passing mentions in tau and amyloid papers) returned 0 relevant hits, while APP 17/116, TREM2
18/342, MAPT 21/293 and APOE 34/566 all answered well. 10/50 sits between those brackets. **Nothing was
measured between 5 and 17 documents**, so the exact boundary is unevidenced.

**Remains uncalibrated**, and the experiment that would fix it is expensive in the right way: ingest one
gene at a time and measure answer quality at 6, 8, 10, 12, 15 documents. This benchmark is the measuring
instrument for that, which is the strongest argument for running it live before touching the value.

### 7.5 Report budget reserves — `report_review_reserve_usd`, `report_review_reserve_steps` (agent 19)

`config.py:124` and `config.py:128`. **$0.35** and **12 steps** held back so drafting and agent 18's review
fit inside the $1 / 40-step cap.

Set from single live observations, not distributions: one Opus critique call cost about $0.8, and run
`0a93da76` hit 40 steps before drafting started. n=1 each.

**Remain uncalibrated.** Calibrating them means running enough reports to get a distribution of review cost
and review step count, then reserving a high percentile. Every one of those runs costs up to $1, and
`CLAUDE.md` already records the open owner decision that a full reviewed report does not fit the $1 cap —
so this is blocked on that decision, not on measurement technique.

### 7.6 Follow-up conversation caps — `chat_max_usd`, `chat_max_turns`

`config.py:134` and `config.py:137`. **$0.10 per turn** and **20 turns per run**.

The coordinator's ceilings. No follow-up turn has been run live, and nobody has measured how many
follow-ups a researcher actually asks.

**Remain uncalibrated**, and deliberately so until the feature has users: these are stops, not estimates,
and a stop set before anyone has used the thing is doing its job if it never fires.

### 7.7 Atlas tissue floor — `atlas_min_tissue_cells`

`config.py:186`. **5,000 cells**; a tissue with fewer in total is counted and stated but not ranked.

The coordinator's floor, not a fitted value.

**Remains uncalibrated.** Calibrating it means measuring how the Wilson lower bound behaves across tissue
sizes in the CELLxGENE body-wide data and picking the point where the ranking stops being stable — doable
with the cached atlas data, and a reasonable next piece of work, but it needs that cache.

### 7.8 Planner hints — `TYPICAL_SPECIALIST_STEPS`, `DEFAULT_MAX_PARALLEL_SPECIALISTS`

`agents/orchestrator.py:110` and `agents/orchestrator.py:1311`. **9 steps** and **4 specialists at once**.

9 comes from live runs using about 6-11 model calls per specialist, which is a range rather than a fit. It
is a hint passed to the planner, never a limit enforced against a run, so being wrong makes the planner's
estimate of how many specialists fit slightly off and nothing else. 4 is a concurrency choice.

**Remain uncalibrated**, and these two matter least: neither can make a run exceed a budget, because the
budget is enforced separately from measured usage before every call.

### 7.9 Wave 5 thresholds — variant, transcript and single-cell cutoffs

`config.py:162` marks a block of them: `variant_common_af` 0.01, `variant_spliceai_cutoffs` (0.2, 0.5, 0.8),
`variant_cadd_phred_cutoffs` (10.0, 20.0), `mirna_fdr` 0.05, `background_flag_percentiles` (5.0, 95.0),
`sc_qc_nmads` 5.0, `sc_mito_nmads` 3.0, `sc_mito_pct_max` 8.0, and the pseudobulk minimums.

"Proposals from the research, none calibrated" — each is the published convention for its tool (SpliceAI's
own recommended cutoffs, the usual gnomAD common-variant line, the standard MAD-based QC bounds).

**Remain uncalibrated, and should stay at the published conventions.** These are the values the tools'
authors recommend and the values a reader of the output will expect; changing one to a project-specific fit
would make results incomparable with every paper that uses them. Agent 7 quotes ClinVar's classification
rather than labelling variants itself, which is what keeps these cutoffs descriptive rather than load
bearing.

### 7.10 Pathway enrichment FDR — `DEFAULT_FDR_THRESHOLD`

`pathways/enrich.py:149`. **0.05**, the conventional figure, stated on every result.

**Remains uncalibrated, and should stay 0.05** for the same reason as §7.9: it is the number every reader
of an enrichment result expects, and a project-specific value would silently change what "significant"
means in our output relative to everyone else's.

### 7.11 Screening control thresholds — `screen.py` module constants

`docking/screen.py:93-97`. `MIN_REFERENCE_COMPOUNDS` 3, `MIN_BACKGROUND_COMPOUNDS` 5, `MIN_SEPARATION` 0.7,
`MIN_REFERENCE_PCHEMBL` 6.0, `MAX_REFERENCE_COMPOUNDS` 10. Labelled "uncalibrated project choices", and
deliberately module constants rather than settings: they define *which control this is*, and a tunable
control is not a control.

**Remain uncalibrated**, and the note in the code is the right call — making them configurable so they could
be fitted would destroy the thing they are for. `MIN_REFERENCE_PCHEMBL` is ChEMBL's own value and is not
ours to move. Every screen result states the threshold it was judged against. No thousand-compound screen
has run, so there is no data to fit against in any case.

### 7.12 HTTP cache lifetimes — `genomics.cache.CACHE_TTL_S`, `pathways.REACTOME_CACHE_TTL_S`

How long a cached HTTP response body from an external source is served before it is fetched again. Until
these existed, the on-disk cache never expired, so a body fetched once was served as current indefinitely —
a year-old ClinicalTrials.gov record read as today's.

| Source | Lifetime | |
|---|---|---|
| `ctgov` | 86,400 s (24 h) | Trial status, enrolment and completion dates change on no fixed schedule. |
| `chembl`, `opentargets`, `string`, `variants`, `gnomad` | 604,800 s (7 days) | Release-based sources; a week bounds the staleness without refetching constantly. |
| `reactome` | 604,800 s (7 days) | Pre-existing (`pathways.REACTOME_CACHE_TTL_S`), not new. |

**Uncalibrated.** The values are conservative choices, not measurements: nobody has measured how often each
source actually changes, nor what a stale body costs an answer. Calibrating them means sampling each source
over time and recording when a body's content changes — cheap to do, and nobody has done it.

Three caches deliberately keep bodies forever, which is a decision rather than an omission: `identity`,
agent 6's structure cache, and agent 8's transcripts cache. Each is either a static reference or keyed so
that the key changes when the data does.

### 7.13 Postgres source-cache lifetime — `sources.cache.SOURCE_CACHE_TTL_S`

`src/bioagents/sources/cache.py`. **24 hours (86,400 s)** — how long a response body stored in the
`source_cache` table of migration 0013 is served before the source is asked again. This is the second
cache, beside the on-disk one of §7.12, not a replacement for it: a read asks the disk first and this
table second, and a body this table answers with is written back to the disk.

**Uncalibrated, like every lifetime in §7.12.** Nobody has measured how often any of these sources changes,
and this number is not a measurement of anything.

What it *is* chosen against is the cache beside it: 24 h is the **shortest** of the on-disk lifetimes (24 h
for ClinicalTrials.gov, 7 days for the rest), so the database can never serve a body that the disk cache
would have treated as expired. That is an internal consistency argument, not evidence about the sources.
Calibrating it is the same job as §7.12 — sample each source over time, record when a body's content
changes — and the same nobody has done it.

The lifetime only hides a row from a read, so something has to delete one: every report calls
`SourceCache.purge_expired()` once, after it is saved, which deletes every row past the lifetime. A body
over `MAX_CACHED_BODY_BYTES` (8 MiB) is never stored at all -- the disk cache keeps it and this table does
not -- so one huge response cannot sit in the table or risk the statement timeout on its way in. Neither
number is calibrated either; the 8 MiB is a quarter of the 32 MB the HTTP clients accept.

### Summary

| Threshold | Value | Status |
|---|---|---|
| `target_rank_weights` | genetics-first | Uncalibrated; needs a labelled outcome set that does not exist (§7.1) |
| `retrieval_min_score` | 0.68 | Measured for the **old** embedder; unvalidated for the current one (§7.2) |
| `redock_rmsd_max_a` | 2.0 Å | Field convention; this setup clears it (6/7), threshold itself unfitted (§7.3) |
| `min_literature_documents` / `_chunks` | 10 / 50 | Judgement bracketed by measurement (5 bad, 17 fine); gap unmeasured (§7.4) |
| `report_review_reserve_usd` / `_steps` | $0.35 / 12 | n=1 each; blocked on the open budget decision (§7.5) |
| `chat_max_usd` / `chat_max_turns` | $0.10 / 20 | Stops, never run live (§7.6) |
| `atlas_min_tissue_cells` | 5,000 | Uncalibrated; measurable from the cached atlas (§7.7) |
| `TYPICAL_SPECIALIST_STEPS` / parallel cap | 9 / 4 | Hints only, cannot breach a budget (§7.8) |
| Wave 5 variant / transcript / single-cell cutoffs | published defaults | Should stay at the conventions (§7.9) |
| `DEFAULT_FDR_THRESHOLD` | 0.05 | Should stay at the convention (§7.10) |
| `screen.py` control constants | see §7.11 | Uncalibrated by design; a tunable control is not a control |
| HTTP cache lifetimes | 24 h / 7 days | Conservative choices, never measured against how often each source changes (§7.12) |
| `SOURCE_CACHE_TTL_S` | 24 h | The shortest on-disk lifetime, so the database cannot outlive the disk; unmeasured (§7.13) |

---

## 8. The nightly workflow

`.github/workflows/nightly-accuracy.yml`. Schedule (03:17 UTC daily) and manual dispatch only — **never on
push or pull request**, because the live job calls the API 50 times. The scorer is guarded on pull requests
by `tests/bench/test_accuracy.py`, which runs with the rest of the suite in `tests.yml`.

Three jobs: `harness` (the scorer's tests plus a dry run, no keys needed, runs everywhere including forks),
`keys` (reports whether the secrets are configured — a job-level `if` cannot read the `secrets` context, so
the check has to happen in a step and be passed on as an output), and `live` (the real run, skipped when any
secret is missing).

Secrets that must be set under **Settings → Secrets and variables → Actions**:

| Secret | What it is for |
|---|---|
| `ANTHROPIC_API_KEY` | The Claude API key the agent loop and the support check use. |
| `OPENAI_API_KEY` | Embeddings only (`text-embedding-3-small`, 1536 dims). The index was built with it, so a run without it cannot search. |
| `BENCH_DATABASE_URL` | Postgres connection string for the index being measured, pgvector included. A separate secret from any deployment's `DATABASE_URL` on purpose: this points at whichever index is being benchmarked, which need not be production. |

No value for any of them appears in the workflow, in this file, or anywhere else in the repository. With
none of them set, the `live` job is skipped and the dry run still reports, which is the right default for a
fork or a clone.

Each run uploads `accuracy.txt` and `accuracy.json` as an artifact, kept 90 days, and puts the report in
the job summary — including when the run failed, since that is the run whose numbers somebody wants.

Manual dispatch takes two optional inputs: `limit` (score only the first N questions, for a cheap smoke
run) and `fail_under` (see §5).
