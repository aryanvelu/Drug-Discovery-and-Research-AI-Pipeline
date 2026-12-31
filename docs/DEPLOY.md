# Deploying the pipeline

The split the owner approved on 2026-12-29:

| Piece | Where | What is in this repo |
|---|---|---|
| UI | Vercel | not here (separate project) |
| FastAPI service (`src/bioagents/api`) | Fly.io **or** Render | `Dockerfile`, `.dockerignore`, `fly.toml`, `render.yaml` |
| Postgres 16 + pgvector | a managed Postgres | `src/bioagents/db/migrations/` |

Pick **one** of Fly.io or Render. Both configurations are in the repo so the choice stays open, but
running both means two processes with two independent rate limiters and two bills.

> **What has actually been tested.** Nothing in this document has been deployed. `docker build` was not
> run, no image was pushed, no platform was contacted and no database was migrated. What was checked is
> listed in [Verified and unverified](#verified-and-unverified) at the end — read it before you trust a
> number or a flag here.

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

### Why the weights are in the image

`BAAI/bge-large-en-v1.5` (about 1.3 GB) is downloaded **at build time** into `HF_HOME=/opt/hf` and copied
into the runtime image. The alternative — an empty image plus a mounted volume filled on first boot — was
rejected:

* **The application never downloads weights.** `retrieval/local_embedder.py` loads the model with
  `local_files_only=True`, on purpose ("a tool call must never trigger a multi-gigabyte download
  mid-run"). An empty volume therefore does not self-heal: every run fails with *"the embedding model is
  not in the local HuggingFace cache"* until something warms it. A volume design needs a boot script that
  re-implements the download, and the first boot of every new machine depends on huggingface.co being up.
* **Cost of baking:** a slower image build, a slower first deploy of each new version, and roughly 1.3 GB
  of extra registry storage and transfer per version.
* **Benefit of baking:** no cold-start download, no runtime dependency on HuggingFace (the image also
  sets `HF_HUB_OFFLINE=1`, so a cache miss fails loudly instead of reaching out), nothing to provision,
  and no per-machine volume to keep in step when a second machine is added.

The model is still loaded lazily *within* the process (`api/runner.py` builds the embedder on first use),
so `/health` and `/v1/agents` answer immediately and only the first agent run pays the few seconds of
loading. This is also why the health check is honest: it does not pretend to prove the model works.

### Worker count, and why it is 1

`api/ratelimit.py` keeps its counters in memory, **per process**: "two workers (or two Fly.io machines)
each allow the configured limits on their own". The Dockerfile therefore runs `uvicorn --workers 1`, and
both platform configs pin a single instance (`min_machines_running = 1`, `numInstances: 1`). With that,
`BIOAGENTS_RATE_PER_MINUTE=20` and `BIOAGENTS_MAX_CONCURRENT_RUNS=2` are the true numbers.

**If you scale out, the limits multiply.** Two machines means 40 requests a minute and 4 concurrent paid
agent runs per key. There is no shared store (Redis) in this project and one is deliberately not being
added. Raise capacity by raising the configured numbers on one process, not by adding processes.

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

**pgvector is non-negotiable and version 0.5+ is required**, because `0001_init.sql` and
`0005_embedding_dim.sql` build an HNSW index (`USING hnsw (embedding vector_cosine_ops)`), which pgvector
only gained in 0.5.0. The column is `vector(1024)` (migration 0005, `BAAI/bge-large-en-v1.5`).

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
> ~~**The UI is an unauthenticated proxy to a paid endpoint.**~~ Fixed 2026-12-30. `web/middleware.ts`
> plus `requireSession()` in every paying route handler refuse an unauthenticated request with 401,
> and with `UI_ACCESS_PASSWORD` or `UI_SESSION_SECRET` unset or under 16 characters every paid route
> answers 503 — it fails closed rather than open. A test that walks `web/app/api/` on disk fails if a
> paid route is ever added without a guard, so this cannot rot quietly. Proven with `curl`, which
> ignores CORS: every paying route 401s without a credential, with a forged cookie, with a garbage
> cookie, and with the password offered as a bearer token.
>
> Keeping the key out of the browser stops the key being *stolen*; the sign-in is what stops a
> stranger *spending* it. You now have both. What you do not have is a ceiling.
>
> If the Vercel URL is shared, guessed or indexed, anyone who finds it can POST
> `/api/agents/report/run` in a loop. At roughly **$0.44 a reviewed report**, two concurrently,
> that bill grows until someone notices. The Python limiter buckets per *key name*, and the whole
> UI is one key, so `BIOAGENTS_RATE_PER_MINUTE=20` and `BIOAGENTS_MAX_CONCURRENT_RUNS=2` are shared
> by the entire internet rather than applied per person. **Nothing in this repo imposes a
> cumulative spend ceiling**: agent 19's `$1.00` cap is per report, and the other 13 agents have no
> dollar cap at all.
>
> **Before the UI is reachable by anyone but you:**
>
> 1. ~~**Put access control in front of it.**~~ **Done in code, 2026-12-30.** Set `UI_ACCESS_PASSWORD`
>    and `UI_SESSION_SECRET` in the Vercel project (each at least 16 characters, generated with
>    `python3 -c "import secrets; print(secrets.token_urlsafe(32))"`, and **not** the same value as
>    each other). Both are server-side only; neither carries a `NEXT_PUBLIC_` prefix, so neither
>    reaches the browser bundle. After *changing* either value, redeploy: the middleware bundle is
>    built per deployment. Vercel Deployment Protection on top of this is belt-and-braces, not a
>    substitute, and it is still the easier option if you only ever open the URL yourself.
> 2. **Set a spend ceiling you can enforce. STILL OPEN — only you can do this.** Anthropic's Console
>    has usage limits and billing alerts, per API key. Set one for the key this deployment uses.
>    That is the only control here that fails closed, and no amount of code in this repo substitutes
>    for it: the sign-in stops a stranger spending your money, it does not stop *you* — or anyone you
>    give the password to — spending more than you meant to. Until this is set, treat the deployment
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
