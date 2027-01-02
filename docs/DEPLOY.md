# Deploying the pipeline

The split the owner approved on 2026-12-29:

| Piece | Where | What is in this repo |
|---|---|---|
| UI | Vercel | `web/`, with `web/vercel.json` — see [section 11](#11-the-vercel-ui-as-a-0-demo-no-backend) |
| FastAPI service (`src/bioagents/api`) | Fly.io **or** Render | `Dockerfile`, `.dockerignore`, `fly.toml`, `render.yaml` |
| Postgres 16 + pgvector | a managed Postgres | `src/bioagents/db/migrations/` |

Pick **one** of Fly.io or Render. Both configurations are in the repo so the choice stays open, but
running both means two processes with two independent rate limiters and two bills.

> **What has actually been tested.** Nothing in this document has been deployed. `docker build` was not
> run, no image was pushed, no platform was contacted and no database was migrated. What was checked is
> listed in [Verified and unverified](#verified-and-unverified) at the end — read it before you trust a
> number or a flag here.
>
> **If you only want the UI live, skip to [section 11](#11-the-vercel-ui-as-a-0-demo-no-backend).** It is
> self-contained, needs no backend and no database, costs $0, and is about two minutes of dashboard
> settings. Unlike the rest of this document, the build and the running server in that section *were*
> exercised on this machine — section 11.5 says exactly what was run and what is still unproven.

---

## 1. Prerequisites

* A Fly.io account with `flyctl` installed, **or** a Render account. (`brew install flyctl`.)
* Docker, to build locally before paying a platform to build.
* An Anthropic API key, and an NCBI contact email address (CLAUDE.md: `NCBI_EMAIL`, with an optional
  `NCBI_API_KEY` that raises the request rate).
* A managed Postgres 16 with **pgvector 0.5 or newer** — see [section 5](#5-the-database).
* The eventual Vercel origin of the UI. The API refuses to start with `*` in its CORS list, so the UI's
  exact URL is a prerequisite, not an afterthought. Deploy with a placeholder origin and correct it, or
  deploy the UI first.
* About 6–8 GB of free disk for the local build (estimate: the image is large).
* Python version: `pyproject.toml` says `requires-python = ">=3.12"`. `requirements.txt` is a freeze from
  a clean install on **Python 3.14** that passed the full suite, and the Dockerfile uses
  `python:3.14-slim-bookworm` to match it. 3.12 is the floor; 3.14 is what was tested.

## 2. Build

```bash
# from the repository root
docker build -t bioagents-api:local .
```

Expect this to take a long time and produce a large image (estimate: **4–6 GB**, mostly torch, the
1.3 GB embedding model, RDKit, scanpy and pydeseq2). Smoke-test it locally before deploying — the
container must refuse to start with no keys, and must serve `/health` once it has some:

```bash
# 1. Production mode with no keys must FAIL to boot. This is requirement 2 working.
docker run --rm -e BIOAGENTS_API_ENV=production bioagents-api:local
#    expect a non-zero exit and "BIOAGENTS_API_KEYS is empty"

# 2. With a throwaway key it serves /health and 401s everything else.
docker run --rm -p 8080:8080 \
  -e BIOAGENTS_API_ENV=production \
  -e BIOAGENTS_API_KEYS="local-test:$(python3 -c 'import secrets;print(secrets.token_urlsafe(32))')" \
  -e BIOAGENTS_CORS_ORIGINS=http://localhost:3000 \
  bioagents-api:local
```

### Why there are no weights in the image

Embeddings are an OpenAI API call (`text-embedding-3-small`, 1536 dims), so nothing in the image embeds
text locally. `BAAI/bge-large-en-v1.5` is no longer downloaded at build time, `/opt/hf` is gone, and so
are `HF_HUB_OFFLINE` and `TRANSFORMERS_OFFLINE`, which existed only to make a cache miss on those baked
weights fail loudly.

What this costs and buys:

* **Buys:** roughly 1.3 GB less image, registry storage and transfer per version; a faster build and a
  faster first deploy; a smaller machine (see the `[[vm]]` block in `fly.toml`).
* **Costs:** embedding now needs the network and an `OPENAI_API_KEY`, and it is billed per token. An
  OpenAI outage stops ingestion and retrieval; previously only an Anthropic outage could.

`EMBEDDER=local` is still a supported setting, but **it cannot work in this image**: the cache is empty
and `retrieval/local_embedder.py` loads with `local_files_only=True` on purpose, so every run would fail
with *"the embedding model is not in the local HuggingFace cache"*. Using it in a container again means a
build that warms the cache.

The embedder is still built lazily within the process (`api/runner.py`, on first use), so `/health` and
`/v1/agents` answer immediately. The health check remains honest: it does not prove the embedder works,
and now it does not prove the OpenAI key is valid either.

### Worker count

In production mode `api/ratelimit.py` keeps the token bucket and the concurrency slots in Postgres
(migration `0011_rate_limit.sql`), so every worker and every machine spends from one allowance:
`BIOAGENTS_RATE_PER_MINUTE=20` and `BIOAGENTS_MAX_CONCURRENT_RUNS=2` stay the true numbers as you scale
out. The worker count comes from `WEB_CONCURRENCY` and defaults to 1; raise it knowing each worker holds
its own database connections and its own agent-run threads.

Two consequences worth knowing before you scale:

* **The limiter now depends on Postgres on every authenticated request.** It fails **closed**: if the
  database cannot be reached, requests are refused with a 429 rather than allowed through, because a
  limiter that fails open during an outage would allow unlimited paid runs. `/health` is unaffected — it
  is unauthenticated and touches no database.
* **A slot is reclaimed after `BIOAGENTS_RUN_SLOT_TTL_S`** (3600 s), which is deliberately a separate
  variable from `BIOAGENTS_RUN_TIMEOUT_S` (600 s). The request timeout is how long a *client* waits,
  and only on the waiting path: at it the request answers 504 and the run keeps going. A submission
  (`?wait=false`) never reaches it at all, and still holds its slot for the whole run. If the slot expired then, the slot of a run that is
  still costing money would be freed, and a caller could hold unlimited concurrent paid runs by letting
  every request time out. The expiry therefore has to exceed how long a *run* can live. Erring long only
  means a crashed worker's slot is held until it expires, which refuses work rather than allowing it.

Outside production mode the in-memory limiter is used and is per process, as before.

## 3. Secrets

No secret is in any committed file. `.env.example` carries names and obvious placeholders only. Generate
one API key per caller:

```bash
python3 -c "import secrets; print(secrets.token_urlsafe(32))"
```

`BIOAGENTS_API_KEYS` is a comma-separated list of `name:key` pairs — the name is a label used in logs and
as the rate-limiter bucket, the key is the secret and must be at least 32 characters (`auth.py`).

**Fly.io**

```bash
fly secrets set \
  ANTHROPIC_API_KEY='sk-ant-...' \
  OPENAI_API_KEY='sk-...' \
  BIOAGENTS_API_KEYS='vercel-ui:<key-1>,owner-cli:<key-2>' \
  DATABASE_URL='postgresql://USER:PASSWORD@HOST:5432/bioagents?sslmode=require' \
  NCBI_EMAIL='<the contact address>'
# optional
fly secrets set NCBI_API_KEY='...'
```

`fly secrets set` restarts the app. Set them **before the first deploy**, because the release command
(migrations) needs `DATABASE_URL` and production mode needs the keys.

**Render**

The same variables are declared in `render.yaml` with `sync: false`, which means Render prompts for each
value when the blueprint is applied and keeps it in its own store. Fill them in the dashboard
(*Environment* → *Environment Variables*). Never replace a `sync: false` with a literal value in the
YAML.

**Which variables are secret**

| Variable | Secret? | Notes |
|---|---|---|
| `ANTHROPIC_API_KEY` | yes | every agent run fails at its first model call without it |
| `BIOAGENTS_API_KEYS` | yes | the only thing between the internet and a paid endpoint |
| `DATABASE_URL` | yes | carries the password; `POSTGRES_PASSWORD` stays unset (it is only spliced into a `postgresql://postgres@host/db` URL by `config.Settings.dsn`) |
| `NCBI_EMAIL` | treat as private | not a credential, but it is a personal address and does not belong in git |
| `NCBI_API_KEY` | yes | optional; raises NCBI's rate limit |
| `OPENAI_API_KEY` | yes | only if `EMBEDDER=openai` |
| `CLERK_ISSUER` | no | the Clerk instance's Frontend API URL. Optional: unset means no user accounts and the API-key path alone. Session tokens are verified against Clerk's **public** signing keys, so `CLERK_SECRET_KEY` is not read by this service and must not be set on it |
| `CLERK_AUTHORIZED_PARTIES` | no | the origins allowed to mint tokens for this API; usually the same value as `BIOAGENTS_CORS_ORIGINS` |
| everything `BIOAGENTS_*` else, `EMBEDDER` | no | public configuration, lives in `fly.toml` / `render.yaml` |

## 4. Migrations

The repo has one migration runner, `src/bioagents/db/migrate.py` (`apply_migrations`), driven by the
command README.md documents. It applies `NNNN_*.sql` in name order, one transaction each, recording each
applied version in `schema_migrations`, so re-running it is a no-op.

```bash
PYTHONPATH=src DATABASE_URL='postgresql://...?sslmode=require' \
  python -c "from bioagents.db import connect, apply_migrations; print(apply_migrations(connect()))"
```

Both platform configs run exactly that command for you, once per deploy, before the new version takes
traffic:

* Fly: `[deploy] release_command` in `fly.toml` — runs in a temporary machine with the app's secrets. A
  failure **blocks the deploy**, which is what you want from a database the code cannot migrate.
* Render: `preDeployCommand` in `render.yaml` — same idea; it requires a paid instance type. On a free
  instance, delete the key and run the command above by hand from a machine that can reach the database.

Notes:

* The first run creates the `vector` extension (`0001_init.sql` begins `CREATE EXTENSION IF NOT EXISTS
  vector;`), so the connecting role needs permission to do that. On most managed providers the default
  owner role can; on some you must enable the extension in a dashboard first (Supabase) or run
  `CREATE EXTENSION` as the provider's admin role.
* **`0008_run_cost.sql` was applied to the local development database on 2026-12-30**, and all five
  columns were verified present; a second run reported no pending migrations, so it is idempotent. It has
  not run on any deployed database, because none exists yet. It is additive only — five NULLable columns
  on `runs`, `ADD COLUMN IF NOT EXISTS`. `AgentRunner._record_cost` writes all five after `finish_run`
  commits; `cost_usd` stays NULL for a model with no price rather than being recorded as 0.0, so a run
  that cost nothing to meter is never confused with a free one. (This bullet said "has never been applied
  anywhere" and "nothing writes those columns yet" until 2026-12-30; both were true when written and
  neither is now. See CONTRACT 20.4.)
* `db.connect()` sets `statement_timeout=30000` (30 s). That is ample on an empty database; if you ever
  migrate a database with a large populated `chunks` table, run the migration with a longer timeout
  instead of retrying it.

## 5. The database

**pgvector is non-negotiable and version 0.8+ is required.** Two separate reasons, and the stricter one
decides:

* The migrations build an HNSW index (`USING hnsw (embedding vector_cosine_ops)`), which pgvector gained
  in **0.5.0**.
* `retrieval/search.py` runs `SELECT set_config('hnsw.iterative_scan', 'relaxed_order', true)` before
  every vector search, and that setting exists only from **0.8.0**. On an older pgvector the statement
  fails with *unrecognized configuration parameter*, so **every vector search errors** -- the index
  builds, the migrations pass, and retrieval is broken. There is no version check in code.

Confirm it on the provisioned database before deploying, rather than after:

```sql
SELECT extversion FROM pg_extension WHERE extname = 'vector';   -- must be 0.8.0 or newer
```

The column is `vector(1536)` (migration 0010, OpenAI `text-embedding-3-small`).

Managed Postgres options that provide the `vector` extension (verify against each provider's current
extension list before you commit — this is from documentation read previously, not checked live today):

| Provider | pgvector | Pairs well with |
|---|---|---|
| Neon | yes | Fly or Render; generous free tier, scale-to-zero |
| Supabase | yes (enable the extension first) | either |
| Render Postgres | yes | Render (`fromDatabase` wires `DATABASE_URL` automatically) |
| Fly Postgres / Fly Managed Postgres | check the image's extension list before relying on it | Fly (lowest latency, same region) |
| Crunchy Bridge, Timescale/Tiger Cloud, DigitalOcean Managed Postgres | yes | either |
| AWS RDS/Aurora PostgreSQL (15.2+), Google Cloud SQL / AlloyDB, Azure Flexible Server | yes | either, with more setup |

Check it in one query once connected:

```sql
SELECT extversion FROM pg_extension WHERE extname = 'vector';   -- want >= 0.5.0
```

Two connection details that matter for this codebase:

* **Use the direct connection string, not a transaction-mode pooler** (Supabase's port 6543, PgBouncer in
  transaction mode). psycopg 3 uses server-side prepared statements, which transaction pooling breaks, and
  `register_vector()` does a type lookup on every new connection. The API opens a connection per request
  and runs one worker, so the connection count is small.
* **Keep `?sslmode=require`** in the URL. Managed providers expect TLS and the code passes the DSN
  straight through.

## 6. First deploy

**Fly.io**

```bash
fly launch --no-deploy --copy-config      # creates the app; keeps this fly.toml
# edit fly.toml: app name, primary_region, BIOAGENTS_CORS_ORIGINS
fly secrets set ...                       # section 3
fly deploy                                # builds, runs the release command (migrations), then boots
fly logs                                  # watch the boot line: "API ready in production mode: N key(s)"
```

**Render**

1. Push the branch, then *New* → *Blueprint* and point it at the repo; Render reads `render.yaml`.
2. Fill in every `sync: false` value when prompted.
3. Replace the `BIOAGENTS_CORS_ORIGINS` placeholder with the Vercel origin.
4. Apply. The first build is slow (a large image); `preDeployCommand` runs the migrations.

> ## STOP — do not make the UI public until you have read this
>
> **This blocker applies to a deployment with a live backend. It does not apply to demo mode.**
> With `DEMO_MODE=1` and no `BIOAGENTS_API_KEY`, the UI serves committed sample fixtures, calls no
> API, reads no database and cannot spend anything — there is nothing for a stranger to run up a bill
> on. Deploying demo mode needs neither of the two items below. Everything from here concerns the
> live option (Fly.io / Render + a funded key). See `web/README.md` for which variables select which.
>
> **Of the live blocker, half is now closed in code; the other half is still yours alone.**
>
> ~~**The UI is an unauthenticated proxy to a paid endpoint.**~~ Fixed 2026-12-30 with a shared
> password; replaced with real per-user accounts (Clerk) since. `web/proxy.ts` plus `requireUser()` in
> every paying route handler refuse a request from nobody with 401, and with the Clerk keys unset
> nobody can sign in and every paid route refuses — it fails closed rather than open. A test that
> walks `web/app/api/` on disk fails if a paid route is ever added without a guard, so this cannot rot
> quietly.
>
> Keeping the key out of the browser stops the key being *stolen*; the sign-in is what stops a
> stranger *spending* it. You now have both. What you do not have is a ceiling.
>
> If the Vercel URL is shared, guessed or indexed, anyone who finds it can POST
> `/api/agents/report/run` in a loop. At roughly **$0.44 a reviewed report**, two concurrently,
> that bill grows until someone notices. The Python limiter now buckets per *signed-in person* when
> `CLERK_ISSUER` is set, so `BIOAGENTS_RATE_PER_MINUTE=20` and `BIOAGENTS_MAX_CONCURRENT_RUNS=2` are
> applied per account rather than shared by everyone behind the UI's one key — but a limit per person
> is not a limit in total, and anyone who can create an account gets their own allowance. **Nothing
> in this repo imposes a cumulative spend ceiling**: agent 19's `$1.00` cap is per report, and the other 13 agents have no
> dollar cap at all.
>
> **Before the UI is reachable by anyone but you:**
>
> 1. ~~**Put access control in front of it.**~~ **Done in code.** Create a Clerk application and set
>    `NEXT_PUBLIC_CLERK_PUBLISHABLE_KEY` and `CLERK_SECRET_KEY` in the Vercel project, plus the four
>    sign-in URL variables listed in `web/.env.example`. Only the publishable key carries a
>    `NEXT_PUBLIC_` prefix; the secret key must never be given one. After changing any of them,
>    redeploy: the proxy bundle is built per deployment. **Decide in the Clerk dashboard who may
>    create an account** — an open sign-up is an open door to a paid endpoint, just a politer one.
>    Restrict it to invitation-only unless you mean the URL to be public.
>
>    Per-person accounts make this *more* urgent than the shared password did, not less. The limits
>    are now per person, so where everyone behind the old password shared one allowance (20 requests
>    a minute, 2 concurrent runs), each new account brings its own — ten self-registered accounts are
>    ten times the concurrency and ten times the rate, against one funded key. Who may sign up is a
>    Clerk dashboard setting, not a code path: nothing in this repository checks it, and nothing will
>    warn you if it is left open. Vercel Deployment Protection on top of this is belt-and-braces, not
>    a substitute, and it is still the easier option if you only ever open the URL yourself.
> 2. **Set a spend ceiling you can enforce. STILL OPEN — only you can do this.** Anthropic's Console
>    has usage limits and billing alerts, per API key. Set one for the key this deployment uses.
>    That is the only control here that fails closed, and no amount of code in this repo substitutes
>    for it: the sign-in stops a stranger spending your money, it does not stop *you* — or anyone who
>    holds an account — spending more than you meant to. Until this is set, treat the deployment
>    as still blocked.
>
> This is not hypothetical and not a style preference: a public URL plus a funded key is a stranger
> spending the owner's money. Treat it as a release blocker.

**Then the UI:** set the API's base URL and one of the issued API keys in the Vercel project's
environment, and make sure the origin Vercel serves from is exactly what `BIOAGENTS_CORS_ORIGINS` names
(scheme included, no trailing slash). A Vercel *preview* deployment has a different origin and will be
refused by CORS unless you add it as a second comma-separated entry; wildcards are not supported.

## 7. Verify it works

The single check that proves auth is live — a 401 without a key, 200 on `/health`:

```bash
API=https://REPLACE-ME.fly.dev

# auth is live: no key -> 401
curl -s -o /dev/null -w '%{http_code}\n' "$API/v1/agents"          # expect 401
# liveness needs no key -> 200
curl -s -o /dev/null -w '%{http_code}\n' "$API/health"             # expect 200
# a real key works
curl -s -H "Authorization: Bearer $API_KEY" "$API/v1/agents" # expect the agent list
```

A 200 from `/v1/agents` without a key would mean the deployment is wrong — stop and fix it before the UI
points at it.

Worth checking once more:

```bash
# CORS is restricted to the UI: a disallowed origin gets no allow-origin header back
curl -s -D- -o /dev/null -H 'Origin: https://evil.example' "$API/health" | grep -i access-control-allow-origin
# the body cap works (expect 413)
curl -s -o /dev/null -w '%{http_code}\n' -X POST "$API/v1/agents/ask/run" \
  -H "Authorization: Bearer $API_KEY" -H 'Content-Type: application/json' \
  --data-binary @<(head -c 300000 /dev/zero | tr '\0' 'a')
```

Then one real run (this costs model tokens) and read it back at `/v1/runs/{run_id}`.

### 7.1 One run, submitted rather than waited for

Three commands: submit, watch, read. The first answers in about a second, the second prints each step
as the run records it, the third prints the answer. Nothing here holds a connection open for the run.

```bash
API=https://REPLACE-ME.fly.dev

# 1. Submit. Answers 202 with the run id; the run carries on on the server.
RUN=$(curl -s -X POST "$API/v1/agents/pathways/run?wait=false" \
  -H "Authorization: Bearer $API_KEY" -H 'Content-Type: application/json' \
  -d '{"query": "Which pathways is LRRK2 listed in?"}' \
  | python3 -c 'import json,sys; print(json.load(sys.stdin)["run_id"])')
echo "$RUN"

# 2. Watch it work. One `step` event per recorded step, then `done`. Ends by itself.
curl -N -s -H "Authorization: Bearer $API_KEY" -H 'Accept: text/event-stream' \
  "$API/v1/runs/$RUN/events"

# 3. Read the answer back off the run row.
curl -s -H "Authorization: Bearer $API_KEY" "$API/v1/runs/$RUN" | python3 -m json.tool
```

`-N` matters on step 2: without it curl buffers and the events arrive all at once at the end. If the
stream ends with `event: stream_end` rather than `event: done`, the run is still going — repeat the
command with `?after=<last_step_index>` to carry on from where it stopped, which is what the UI's
`EventSource` does by itself.

In the browser the same three steps are the workbench: submit the form, watch the step list fill in
under the clock, and the result appears when the run finishes. Its permalink, `/runs/<id>`, serves the
same answer afterwards, and the run id on the progress panel links straight to it.

Two refusals to recognise here rather than in an incident:

* **429 with "too many progress streams are open"** — `BIOAGENTS_SSE_MAX_STREAMS_PER_CALLER` (4) or
  `BIOAGENTS_SSE_MAX_STREAMS` (24) for the machine. Each stream holds a database connection for its
  whole life. Close one, or read the run at `/v1/runs/{id}` instead; the run is unaffected.
* **503 with "running as many agents as it has threads for"** — every run thread on that machine is
  busy. The run was *not* started and nothing is billing; retry, or raise the machine count. This is
  deliberately a refusal rather than a queued run: a queued run has no id to report, so its submitter
  cannot be told how to find it.

## 8. Rough monthly cost

**Estimates, from each platform's published pricing as last read — re-check the pricing pages before
committing.** Not verified today.

| Item | Estimate |
|---|---|
| Fly.io machine, 2 shared vCPU / 4 GB, always on | ~$25–30 |
| Fly/Neon/Supabase Postgres, small | $0 (free tier) to ~$25 |
| Render web service at the 4 GB plan | ~$85 |
| Render Postgres, small paid plan | ~$7–25 |
| Vercel (hobby) | $0 |
| **Platform total** | **~$25–40 on Fly, ~$90–110 on Render** |
| Anthropic API usage | separate and usage-based: a reviewed report costs **$0.30–0.44** with prompt caching (CLAUDE.md) |

Fly is the cheaper of the two at this memory size; Render's advantage is the bundled Postgres and a
simpler dashboard. The model bill, not the hosting, is the thing the rate limiter exists to protect.

## 9. Rolling back

**Fly.io**

```bash
fly releases                 # list versions
fly deploy --image registry.fly.io/<app>:<previous-tag>   # redeploy a known-good image
# or
fly releases rollback        # if your flyctl has it; check `fly releases --help` first
```

**Render** — *Deploys* tab → the last good deploy → *Rollback*. With `autoDeploy: false` nothing deploys
behind your back in the first place.

**Either way:** migrations do not roll back. Every migration in this repo is additive (new tables, new
NULLable columns), so an older image runs happily against a newer schema — it just ignores the new
columns. Do not add a destructive migration without a plan for this; project rule 9 requires asking the
owner before anything destructive anyway.

If the app refuses to boot, read the first lines of `fly logs` / the Render log. The configuration
failures are deliberately loud and self-describing:

| Message | Cause |
|---|---|
| `BIOAGENTS_API_KEYS is empty: set it to 'name:key' pairs...` | production mode with no keys (requirement 2 working) |
| `... has a key shorter than 32 characters` | a placeholder key was shipped |
| `BIOAGENTS_CORS_ORIGINS may not contain '*'` | name the Vercel origin exactly |
| `... must be a full origin with its scheme` | missing `https://` |
| `BIOAGENTS_RATE_PER_MINUTE must be a whole number` | a typo in the limits |
| `the embedding model ... is not in the local HuggingFace cache` | the image was built without the warm step, or `HF_HOME` was overridden |
| `no Anthropic API key configured` | `ANTHROPIC_API_KEY` secret missing (fails on the first run, not at boot) |

## 10. Every placeholder the owner must fill in

Nothing below is guessable from the repo; each needs a decision or an account.

| Placeholder | Where | What it should be |
|---|---|---|
| `bioagents-api` (app name) | `fly.toml` `app`, `render.yaml` `name` | the app name you create on the platform |
| `iad` / `oregon` (region) | `fly.toml` `primary_region`, `render.yaml` `region` (service **and** database) | a region near you and near the database |
| `https://REPLACE-ME.vercel.app` | `fly.toml` and `render.yaml` `BIOAGENTS_CORS_ORIGINS` | the UI's exact Vercel origin |
| `https://REPLACE-ME.fly.dev` | section 7 | the API's own hostname, for the curl checks |
| `DATABASE_URL` | platform secret | the managed Postgres URL, with `?sslmode=require` |
| `BIOAGENTS_API_KEYS` | platform secret | one `name:key` pair per caller, keys from `secrets.token_urlsafe(32)` |
| `ANTHROPIC_API_KEY`, `NCBI_EMAIL`, optional `NCBI_API_KEY` | platform secrets | the owner's own |
| `plan: pro` / `plan: basic-1gb` | `render.yaml` | confirm the current Render plan names and their memory |
| which platform | — | Fly **or** Render, not both |
| which managed Postgres | section 5 | must have pgvector >= 0.5 |

## 11. The Vercel UI, as a $0 demo (no backend)

This section is self-contained. **It needs none of sections 1–10**: no Fly, no Render, no Postgres, no
Anthropic key, no spend. The UI ships committed sample outputs in `web/demo/` and serves those instead
of calling anything. Follow it and nothing in this repository costs money.

### 11.1 What the owner enters in the Vercel dashboard

Six settings. Nothing else.

| Setting | Where | Value |
|---|---|---|
| **Connected Git repository** | Settings → Git | **`aryanvelu/Drug-Discovery-and-Research-AI-Pipeline`** — the public repo, the one this document lives in |
| **Root Directory** | Settings → Build and Deployment | **`web`** |
| Framework Preset | same page | **Next.js** (auto-detected; `web/vercel.json` also states it) |
| Build / Install command | same page | leave on the defaults — `web/vercel.json` sets them |
| Node.js Version | same page | leave it; `web/package.json`'s `engines.node` pins **22.x** and overrides the dropdown |
| **Environment variable** | Settings → Environment Variables | name `DEMO_MODE`, value `1`, for **all** environments |

**Root Directory is the one that breaks the deploy if you get it wrong.** The repository root is a
Python project: there is no `package.json` there, so a Vercel project pointed at the root will not
detect Next.js and the build will fail before it starts. Pointing it at `web` is also what keeps the
Python side out of the build — Vercel installs and builds only inside the root directory, so
`requirements.txt`, `src/` and the 4 GB of model dependencies are never touched.

`web/vercel.json` lives **inside** `web/`, which is where Vercel reads it from once the Root Directory
is set (the monorepo docs' own examples use `apps/web/vercel.json`). It pins the framework and makes the
install `npm ci`, so the lockfile is honoured exactly rather than resolved afresh on the build machine.

**Which repository, and why it is stated here.** The project was first connected to a *second*,
private repository, `aryanvelu/drug-discovery-agents`. That repo received one commit
(`29d7a46 "Initial commit"`, 2026-12-31) and was never updated again, so every later merge —
PRs #1 through #5 — landed on the public repo and reached the deployed site not at all. The site
served that single initial commit for a day while `main` moved five times. A blob-SHA comparison of
both repositories' `web/` trees found all 14 entries byte-identical, so repointing the project at the
public repo lost no content; it was repointed on 2026-12-31.

Two facts worth keeping, because neither is in Vercel's own docs where you would look for it:

* **Disconnect comes before reconnect.** Settings → Git offers no "change repository" control. The
  **Disconnect** button at the foot of the *Connected Git Repository* box has to be used first; only
  then does the box become a repository picker.
* **Reconnecting does not deploy.** Linking a repository fires no build. The site keeps serving the
  previous deployment until a *new commit* arrives on the production branch (or a Deploy Hook is
  triggered). Redeploying an existing deployment rebuilds that deployment's own commit, which after a
  repoint is the stale one — it will appear to do nothing.

### 11.2 `DEMO_MODE=1` is the only variable, and the Clerk keys are deliberately not set

Do **not** set the Clerk keys on this deployment, and do **not** set `API_BASE_URL`,
`NEXT_PUBLIC_API_BASE_URL` or `BIOAGENTS_API_KEY`.

A sign-in here would protect nothing, and shipping one would be worse than shipping none. The reason is
structural, not a judgement call — read `web/proxy.ts` and the route handlers:

* `proxy.ts` returns without a decision for every path when `demoMode().demo` is true, before the
  account check is reached.
* Every paid route (`app/api/agents/route.ts`, `app/api/agents/[agent]/run/route.ts`,
  `app/api/runs/[runId]/route.ts`) takes its demo branch and returns committed JSON **before** its
  `requireUser()` call. The guard is not removed; there is simply no paid call left to guard.
* With no API base URL and no API key, `callApi` could not reach the Python service even if it were
  called. There is nothing on this deployment that can spend a cent.

So the demo is **open on purpose**, for the same reason `/api/health` has always been open. Section 6's
release blocker is about a stranger spending the owner's money; a deployment that cannot spend money is
not what that blocker is about. Setting the two variables anyway would put a sign-in in front of a free
page, and — because `sessionConfig()` fails closed — it would be a sign-in that no password can ever
open, since `proxy.ts` returns before ever asking for one. A door with no handle is worse than no
door: a visitor reads it as the product being broken.

`DEMO_MODE=1` is strictly speaking optional — with no API base URL and no API key, `demoMode()` already
reports demo mode on its third branch. Set it anyway. It makes the intent explicit, and it means that
adding an API base URL later cannot silently turn a public URL into one that spends money: you have to
come back here and change `DEMO_MODE` deliberately.

### 11.3 When the backend does go live

Then, and only then: set `DEMO_MODE=0`, `NEXT_PUBLIC_API_BASE_URL`, `BIOAGENTS_API_KEY` and the Clerk
variables (see section 6 for who may sign up and the spend ceiling that is still open), and redeploy — the proxy bundle is built per deployment, so a changed
secret needs a new build. Make the origin Vercel serves from exactly what `BIOAGENTS_CORS_ORIGINS`
names.

### 11.4 The proxy file is `web/proxy.ts`

It used to be `web/middleware.ts`, kept deliberately while the sign-in was a hand-rolled HMAC cookie
that needed the Edge runtime. That argument ended with the Clerk change: `clerkMiddleware()` is
documented for `proxy.ts` on Next.js 16 and above, and nothing in the file needs Edge any more. The
file was renamed, `web/tests/routes-guarded.test.ts` — which reads it **by filename** to assert the
access guards — was updated in the same change, and `next build` no longer prints the deprecation
warning it used to.

### 11.5 What was actually run, and what it proved

Against a real `next build` output served by `next start` on this machine, Next.js 16.5.3, Node 24.16.0:

**With no `API_BASE_URL`, no `BIOAGENTS_API_KEY`, no `DEMO_MODE` and no Clerk keys — i.e. exactly what
Vercel will have.** Recorded against the shared-password build this section was written for; the paths
named below are unchanged by the move to Clerk except that `/login` is now `/sign-in`:

* `next build` succeeds. `next/font/google` fetched Inter at build time with no network failure.
  `/about` and `/examples` prerender as static; the rest are server-rendered on demand.
* `/`, `/about`, `/examples`, `/examples/demo-trials-landscape`, `/examples/<unknown id>`, the
  sign-in page, `/runs/demo-trials-landscape` and `/api/health` all return **200**. Nothing throws
  for want of a backend.
* `GET /api/agents` returns the 14 committed descriptors; `POST /api/agents/ask/run` returns the demo's
  own 404 explaining there is no sample for that agent. Neither attaches a key or reaches the service.

**With a backend configured and `DEMO_MODE=0`, using throwaway local values — i.e. the sign-in path.**
Recorded against the shared-password build. The shape of the result is what carried over; the
mechanism underneath it is now Clerk's, and **the equivalent transcript against a real Clerk instance
has not been taken, because no Clerk account exists yet:**

* A signed-out browser navigation to `/` returned **307** to the sign-in page; a signed-out
  `GET /api/agents` returned **401** JSON. `/about`, `/examples`, the sign-in page and `/api/health`
  stayed 200.
* Signing in let the proxy through on the next request (`/` returned 200, no redirect), and the paid
  route then passed the guard and failed only on the unreachable upstream (502).
* The four security headers set in `web/next.config.ts` are present on both a dynamic and a static
  route.

**On Vercel itself, 2026-12-30 — a deployment was made.** Supersedes this section's earlier claim that
the dashboard was never touched, which stood for one day and was wrong the moment the owner deployed:

* The site is live and was checked by request, not by reading: `/` returns **200** and carries the
  "Sample output… not results of a live run" label; `/api/health` returns
  `{"reachable":false,"status":0,"demo":true,...}`; `POST /api/agents/pathways/run` returns a full
  labelled sample result. **Nothing on it can spend money**, as 11.2 argues it cannot.
* **Two builds failed first, and both were dashboard settings, not code.** `FASTAPI_ENTRYPOINT_NOT_FOUND`
  — Root Directory was not `web`, exactly the failure 11.1 predicts. Then `proxy_runtime_mismatch`
  ("the middleware 'middleware.ts' uses the node runtime, but the app uses the python runtime") — the
  Framework Preset was still Python/FastAPI after the Root Directory was corrected. **Fixing the Root
  Directory does not reset the Preset**; both have to be set, and the second error names
  `middleware.ts` in a way that reads like a code problem when it is not. The file is now `proxy.ts`
  (11.4), which does not change that diagnosis: the Preset is what has to be set.

**Not verified, and only the owner can:**

* That Vercel reads `web/vercel.json` rather than a repository-root one. The docs do not state the rule
  outright; the monorepo examples imply it. **The live deploy does not settle this**: it succeeded
  before `web/vercel.json` existed (that file arrived with PR #3). If a build ignores the file, move it
  to the repository root and redeploy.
* The Node 22.x build image. The local build ran on Node 24.16.0 and CI runs the suite and the build on
  Node 22; Vercel's published majors are 22.x, 24.x and 26.x, and its default for a new project is 26.x
  — which is why `engines.node` pins 22.x rather than leaving the default to a major nothing has tested.
* `export const maxDuration = 300` in `app/api/runs/[runId]/events/route.ts` is exactly the Hobby plan
  maximum per Vercel's duration table, so it should not be refused. It bounds the progress stream, not
  a run: Vercel's own limits page says the cap covers "streamed responses", so a stream is cut when it
  elapses. The agent API closes its own stream at `BIOAGENTS_SSE_MAX_S` (240 s) first and the browser
  reconnects from the last step id, so the cap is a reconnection interval rather than a deadline. The
  run route asks for 60 s, because it only submits. On the demo none of this matters: no run is
  executed. The route passes the browser's own `request.signal` upstream, so a closed tab closes the
  agent API's stream; whether Vercel's Node runtime aborts that signal promptly on a client disconnect
  is not documented, and the stream's own time limit and the gate's expiry cover it either way.
* An **Ignored Build Step** is deliberately *not* configured. `"ignoreCommand": "git diff --quiet HEAD^ HEAD ./"`
  would skip rebuilds when nothing under `web/` changed, but Vercel documents only its exit codes 0 and
  1, and the command errors on a first commit or a shallow clone. A misfiring ignore step silently does
  not deploy, which is the worst failure available here. Add it later, from the dashboard, once there is
  a deploy history to test it against.

---

## Verified and unverified

**Checked, in this worktree:**

* `fly.toml` parses as TOML and `render.yaml` parses as YAML (the DONE-CHECK commands in the ticket).
* Every environment variable named here was read out of the code, not guessed: `BIOAGENTS_API_KEYS`,
  `BIOAGENTS_API_ENV` (`api/auth.py`); `BIOAGENTS_RATE_PER_MINUTE`, `BIOAGENTS_MAX_CONCURRENT_RUNS`
  (`api/ratelimit.py`); `BIOAGENTS_CORS_ORIGINS`, `BIOAGENTS_RUN_TIMEOUT_S`, `BIOAGENTS_MAX_BODY_BYTES`
  (`api/app.py`); `DATABASE_URL`, `POSTGRES_PASSWORD`, `ANTHROPIC_API_KEY`, `NCBI_EMAIL`, `NCBI_API_KEY`,
  `EMBEDDER`, `OPENAI_API_KEY` (`config.py`).
* The start-up behaviours quoted above (production mode refusing an empty key list, `*` refused in the
  CORS list, a non-positive limit refusing to start, `/health` needing no auth, the embedder being built
  lazily, `local_files_only=True`) were read in the source, not assumed.
* The migration command is the one in `README.md`, calling the repo's own `apply_migrations`; there is no
  CLI `migrate` subcommand to use instead.
* `PYTHONPATH=/app/src` with the source at `/app` is what `api/runner.py`'s
  `Path(__file__).resolve().parents[3]` requires for `.cache`, `.work` and `reports`.
* `docker buildx build --check .` passes with **no warnings** — BuildKit parsed the Dockerfile and its
  linter found nothing. (This parses and lints; it does not build.)
* The base image exists: `docker manifest inspect python:3.14-slim-bookworm` resolves and publishes
  `linux/amd64` and `linux/arm64`, among others.
* `torch 2.15.0+cpu` is published for cp314 on linux: `torch-2.15.0+cpu-cp314-cp314-manylinux_2_28_x86_64.whl`
  is listed on `download.pytorch.org/whl/cpu` (and an aarch64 twin). `manylinux_2_28` needs glibc >= 2.28;
  bookworm ships 2.36.
* The three pinned packages most likely to need a compiler have cp314 `manylinux_2_28` wheels on PyPI at
  the pinned versions: `ViennaRNA 2.8.0`, `rdkit 2026.9.3`, `gemmi 0.7.5`. (Checked by reading PyPI's JSON
  index, not by installing.)

**Not verified — treat as unverified:**

* **`docker build` was never run.** The image does not exist. Nothing about build success, image size, or
  boot time has been observed; the 4–6 GB figure in section 2 is an estimate.
* No deploy to Fly or Render was attempted, no secret was set, no migration was applied, no `curl` in
  section 7 was executed.
* That every *other* pin in `requirements.txt` has a cp314 wheel (numba/llvmlite, h5py, numcodecs and
  friends were not checked). The builder stage keeps `build-essential` as insurance.
* That `pip install -r requirements.txt` leaves the CPU torch in place. It should — PEP 440 says a
  specifier without a local version matches `2.15.0+cpu`, so the pin reads as already satisfied — but no
  install was run to confirm it. If the build log shows torch being downloaded from PyPI a second time,
  add `--no-deps` handling or pin `torch==2.15.0+cpu` in the first command.
* The exact Fly schema values (`auto_stop_machines = "off"`, `[[vm]] cpu_kind/cpus/memory`,
  `[[http_service.checks]]`) and Render's (`runtime: docker`, `preDeployCommand`, `plan: pro`,
  `plan: basic-1gb`, `postgresMajorVersion`) against the platforms' current documentation. Plan names and
  prices change; the `fly releases rollback` subcommand in particular may differ by flyctl version.
* All monthly costs in section 8.
* The pgvector availability table in section 5, and whether a given provider's role may
  `CREATE EXTENSION vector`.
