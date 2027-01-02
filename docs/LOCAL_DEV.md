# Running the whole stack on one machine

Postgres, the FastAPI service and the Next.js UI, all on a laptop, with the UI calling the real
agents through a real signed-in session. This is the configuration the owner chose on 2026-12-30
("local-live first") in preference to deploying a backend: it needs no cloud account, no ~4 GB
instance for the embedding model and no monthly bill.

Every step below was walked end to end on **2026-12-30**. Where a step produced a figure — how many
migrations applied, how many chunks are indexed — it is this machine's state on that date, not a
promise about yours.

> **One blocker, stated plainly before you start.** Everything in this document works. Runs still
> fail. The `ANTHROPIC_API_KEY` in `.env` is well formed but **revoked**: Anthropic answers
> `401 invalid x-api-key`, so every agent run dies at its first model call with `LLMAuthError`.
> Replacing that key is the one remaining step to live runs, and only the owner can mint one.
> See [When a run still fails](#when-a-run-still-fails).

## Secrets: two rules, no exceptions

* **Never `source .env`.** Shell-loading it printed two API keys into a terminal on 2026-11-07. Let
  Python load it — `python-dotenv` does this for every entry point in `src/`, and the commands below
  pass only the variables the Node process needs, inline.
* **Never print, echo, paste or commit a key value.** Not into a terminal you will screenshot, not
  into a note, not into a commit. `.env` is gitignored; keep it that way.

## 1. Postgres

```bash
cd /path/to/biotech_ai_agents
docker compose up -d        # pgvector/pgvector:pg16, bound to 127.0.0.1:5432 only
```

`docker-compose.yml` reads `POSTGRES_PASSWORD` from `.env` and refuses to start without it. The
database `bioagents` is created on the first start of a fresh volume, so there is no separate
`createdb` step.

## 2. Migrations

One runner, `src/bioagents/db/migrate.py`. It records each applied version in `schema_migrations`,
so re-running it is a no-op:

```bash
PYTHONPATH=src .venv/bin/python -c \
  "from bioagents.db import connect, apply_migrations; print(apply_migrations(connect()))"
```

There are eight migrations in `src/bioagents/db/migrations/` (`0001_init` through `0008_run_cost`).
On 2026-12-30 all eight were applied and the index held **1,988 chunks**.

## 3. Preflight

```bash
PYTHONPATH=src .venv/bin/python -m bioagents doctor
```

`doctor` checks the keys, the Postgres connection, the migration state, the embedder and the Vina
binary, and **reports rather than raises** — a failure in one check does not hide the others. Run it
before anything else; it is faster than finding the same problem through a 401 in a browser.

Embeddings are an OpenAI API call (`text-embedding-3-small`, 1536 dims), so a fresh install downloads
nothing for them and needs `OPENAI_API_KEY` in `.env`. Setting `EMBEDDER=local` instead downloads
`BAAI/bge-large-en-v1.5` (about 1.3 GB) into the HuggingFace cache on first run.

## 4. The API

Generate an API key for the UI and start the service in one command, so the key value is never
echoed into the terminal or into your shell history as a literal:

```bash
PYTHONPATH=src \
BIOAGENTS_API_ENV=production \
BIOAGENTS_API_KEYS="local-ui:$(python3 -c 'import secrets;print(secrets.token_urlsafe(32))')" \
BIOAGENTS_CORS_ORIGINS=http://localhost:3000 \
CLERK_ISSUER=https://your-app.clerk.accounts.dev \
.venv/bin/uvicorn bioagents.api.app:create_app --factory --host 127.0.0.1 --port 8000
```

What each variable does:

| Variable | Why |
| --- | --- |
| `BIOAGENTS_API_ENV=production` | Makes a missing `BIOAGENTS_API_KEYS` **fatal at start-up** rather than starting an unauthenticated service. Worth having locally for the same reason it is worth having in production: the failure is loud. |
| `BIOAGENTS_API_KEYS` | `name:key` pairs. The name is a label for the logs and, when nobody is signed in, for the per-caller limits. |
| `CLERK_ISSUER` | Optional here. Set it to the Clerk instance's Frontend API URL and the API will verify the session token the UI forwards, so a run is recorded against the person rather than the `local-ui` key. Unset, the API works exactly as it did before accounts existed. |
| `BIOAGENTS_CORS_ORIGINS` | Exact origins, never `*`. Strictly belt and braces here: the browser never calls this service, only the UI's own server does. |
| `--host 127.0.0.1` | Nothing off this machine can reach it. |

You need that generated key again for step 5, so generate it into the UI's env file **first** and
read it from there, rather than generating it twice:

```bash
# writes the key straight into web/.env.local; nothing is printed
printf 'BIOAGENTS_API_KEY=%s\n' "$(python3 -c 'import secrets;print(secrets.token_urlsafe(32))')" \
  >> web/.env.local
# then start the API with the same value, still without printing it
PYTHONPATH=src BIOAGENTS_API_ENV=production \
BIOAGENTS_API_KEYS="local-ui:$(grep '^BIOAGENTS_API_KEY=' web/.env.local | cut -d= -f2-)" \
BIOAGENTS_CORS_ORIGINS=http://localhost:3000 \
.venv/bin/uvicorn bioagents.api.app:create_app --factory --host 127.0.0.1 --port 8000
```

### Verified on 2026-12-30

* `GET /health` → `200`.
* `GET /v1/agents` → `401` with no key, `200` with one. The guard is on, not merely configured.
* All **14** agents reported `available: true`.

## 5. The UI

`web/.env.local` needs these values:

```
NEXT_PUBLIC_API_BASE_URL=http://127.0.0.1:8000
BIOAGENTS_API_KEY=<the same key the API was started with>
NEXT_PUBLIC_CLERK_PUBLISHABLE_KEY=<pk_test_... from the Clerk dashboard>
CLERK_SECRET_KEY=<sk_test_... from the Clerk dashboard>
NEXT_PUBLIC_CLERK_SIGN_IN_URL=/sign-in
NEXT_PUBLIC_CLERK_SIGN_UP_URL=/sign-up
NEXT_PUBLIC_CLERK_SIGN_IN_FALLBACK_REDIRECT_URL=/
NEXT_PUBLIC_CLERK_SIGN_UP_FALLBACK_REDIRECT_URL=/
DEMO_MODE=0
```

* `DEMO_MODE=0` is not optional here. Unset, the UI falls back to serving committed sample outputs
  whenever it finds no backend, which would quietly mask a misconfigured one. `0` says "this is a
  real deployment" and makes a broken configuration show up as the configuration error it is.
* Use a Clerk **development** instance (`pk_test_` / `sk_test_`): it accepts `http://localhost:3000`
  as an origin, which a production instance does not. Both keys come from the Clerk dashboard's API
  keys page — copy them into the file, not onto a screen. Without them nobody can sign in and every
  paid route refuses, which is the safe direction to fail in.

Then:

```bash
cd web
npm ci
npm run dev        # http://localhost:3000, then sign in at /sign-in
```

### Verified on 2026-12-30

A real sign-in through `/sign-in`, then the UI's own proxy routes returning the real agent list from
the local service — browser to `/api/agents`, server to `GET /v1/agents` with the key attached
server-side. The key is never in the page or the bundle.

## When a run still fails

A run that reaches the model and comes back `LLMAuthError` is the known blocker, not a bug in any of
the above: the Anthropic key is revoked. Everything before the first model call works — retrieval,
the tools, the database, the session, the proxy — which is why `doctor` and `/v1/agents` are green
while a run is not.

Two things that are **not** the fix, so nobody spends an afternoon on them:

* Re-running the migrations or restarting Postgres. The failure is at the model call; the database is
  already fine by then.
* Editing `.env` to a key you found elsewhere. The key has to be minted by the owner on the
  Anthropic account that will be billed, with a spend ceiling set on it — which is still the open half
  of the release blocker in `docs/DEPLOY.md` section 6.

Until the key is replaced, the demo fixtures are what works end to end: `/examples` renders the real
chart layer over real `src/bioagents/viz/` output and needs no backend at all. It is open without a
session for the same reason `/api/health` is — it cannot spend anything.

## Stopping

```bash
docker compose stop        # keeps the volume, and so the 1,988 chunks
```

`docker compose down -v` deletes the volume and the index with it. Re-ingesting is not free in time
(the embedder runs locally) even though it is free in money.
