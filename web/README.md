# `web/` — the researcher-facing UI

A Next.js (App Router) + TypeScript + Tailwind app that runs the agents and shows their results.
It deploys to Vercel as-is. The Python agent platform is **not** here: it runs as a FastAPI service
on Fly.io or Render (owner's split, 2026-12-29), and this app only talks to it over HTTP.

The front door is a **question box**: a researcher types a question, the agent API's router decides
which agent answers it (`src/bioagents/router/`), that agent runs, and the written answer comes back
with its figures, its numbered citations and the claims the pipeline dropped. Nobody has to know the
fleet exists to use it.

Three other surfaces: **`/advanced`**, the agent rail, for someone who wants to pick an agent by hand
or whose question needs an input the box will not invent; **`/gallery`**, runs that were recorded
against a working deployment; and **`/about`**, which explains what the pipeline does. The gallery and
`/about` render no live call and are open without a sign-in, for the same reason `/api/health` is.

**There is no fixture mode.** Every answer this app shows came from a run that happened. With no
agent API configured, the pages that need one say so; none of them answers from a file instead.

Nothing in this directory changes any Python behaviour. It owns no file outside `web/`, except the
gallery recorder `src/bioagents/bench/record_gallery.py`, which writes `web/gallery/runs.json`.

## Running it locally

```bash
cd web
npm ci
cp .env.example .env.local      # then fill in every value, including the two Clerk keys
npm run dev                     # http://localhost:3000, then sign in at /sign-in
```

For the **whole stack** on one machine — Postgres in Docker, the migrations, the FastAPI service and
this UI calling the real agents as a real signed-in account — follow [`docs/LOCAL_DEV.md`](../docs/LOCAL_DEV.md),
which also states the one blocker that stops a run finishing today.

`npm run build` produces the production build, `npm run typecheck` runs `tsc --noEmit`, and
`npm test` runs the suite (see [Tests](#tests)).

A Clerk **development** instance (`pk_test_` / `sk_test_` keys) is the one to use on localhost: it
accepts `http://localhost:3000` as an origin. The production instance expects your real https domain.

## Configuration

| Variable | Where it is read | Why |
| --- | --- | --- |
| `NEXT_PUBLIC_API_BASE_URL` | server (route handlers) | Origin of the FastAPI service. Public by design — it is a URL, not a secret. |
| `API_BASE_URL` | server only, optional | Overrides the above, so a deployment can point the server at a private hostname the browser never sees. |
| `BIOAGENTS_API_KEY` | server only | Sent as `Authorization: Bearer <key>`. **Never** prefix this with `NEXT_PUBLIC_`: that prefix inlines a value into JavaScript served to every visitor. |
| `NEXT_PUBLIC_CLERK_PUBLISHABLE_KEY` | server and browser | Identifies the Clerk instance. Public by design. Required: with it unset, nobody can sign in and every paid route refuses. |
| `CLERK_SECRET_KEY` | server only | Clerk's secret key. Required. **Never** prefix it with `NEXT_PUBLIC_`. |
| `NEXT_PUBLIC_CLERK_SIGN_IN_URL` / `..._SIGN_UP_URL` | server and browser | `/sign-in` and `/sign-up`, so Clerk sends people to this app's own pages rather than Clerk-hosted ones. |
| `NEXT_PUBLIC_CLERK_SIGN_IN_FALLBACK_REDIRECT_URL` / `..._SIGN_UP_...` | server and browser | Where to land after signing in when the request carried no return URL. |
| `CLERK_AUTHORIZED_PARTIES` | server only, optional | Comma-separated origins allowed to mint session tokens for this app, passed to `clerkMiddleware` as `authorizedParties`. Set the same value on the Python API. |

On Vercel, set all of them under Project → Settings → Environment Variables. Only the
`NEXT_PUBLIC_` ones are exposed to the browser; `CLERK_SECRET_KEY` must never be given that prefix.
Both Clerk keys come from the Clerk dashboard's API keys page — `pk_test_`/`sk_test_` for a
development instance, `pk_live_`/`sk_live_` for a production one.

> The proxy on Vercel reads these at request time, but its bundle is built per deployment: after
> **changing** any of them in the project settings, redeploy so the running proxy picks them up.

## Deploying to Vercel

This repository's root is a Python project, so the Vercel project's **Root Directory must be set to
`web`** (Project → Settings → General). That is the one setting Vercel cannot work out for itself, and
the one that fails the build if it is wrong: there is no `package.json` at the repository root, so a
project pointed there will not detect Next.js at all. It is also what keeps the Python side out of the
build, since Vercel installs and builds only inside the root directory.

The rest is committed rather than detected, so a change in Vercel's detection cannot quietly change the
build: **`vercel.json`** pins the framework, the install command and the build command, and
**`package.json`'s `engines.node`** pins the Node major.

### The exact settings

| Setting | Value |
| --- | --- |
| Framework preset | Next.js — detected, and stated in `vercel.json` |
| **Root Directory** | **`web`** — not the repository root, which is a Python project |
| Build command | `npm run build` — from `vercel.json`; leave the dashboard field empty |
| Install command | `npm ci` — from `vercel.json`, so the lockfile is honoured exactly |
| Output directory | detected; do not set one |
| Node version | **22.x**, pinned by `engines.node` in `package.json`, which overrides the dashboard dropdown. Pinned rather than left to Vercel's default (26.x at the time of writing) because 22 is the major CI runs the suite and the production build on. |

### Environment

Set `NEXT_PUBLIC_API_BASE_URL` (or `API_BASE_URL`), `BIOAGENTS_API_KEY` and the Clerk variables as
described under [Configuration](#configuration). Read the release blocker in `docs/DEPLOY.md` section
6 first: the spend ceiling on the Anthropic key is still the owner's to set and nothing in this
repository substitutes for it.

Changing any Clerk key needs a **redeploy**, because the proxy bundle is built per deployment.

The Python service is deployed separately (Fly.io / Render) and only needs to accept requests from
this app's server, not from browsers — all traffic to it originates server-side.

Keeping the key server-side is a statement about where the key lives, not on its own a security
control: it stops the key being *stolen*, not a stranger *spending* it. The door that stops the
spending is described in [Access control](#access-control) below, and it is why the Clerk keys are
not optional.

Access control is one half of the release blocker in `docs/DEPLOY.md` section 6. **The other half
is still open and only the owner can do it: set a spend ceiling and a billing alert on the
Anthropic key this deployment uses.** That is the only control in the chain that fails closed if
everything else is wrong.

## The gallery

`/gallery` shows runs that really happened. Each entry in `web/gallery/runs.json` is the response a
run returned, written there by

```bash
# from the repository root, against a deployment that has a database, an embedder and keys
BIOAGENTS_API_KEY=... python -m bioagents.bench.record_gallery \
    --api-base https://<the api host> --out web/gallery/runs.json
```

which posts each question through the same path the question box takes — `POST /v1/route` for the
agent, then that agent's own run endpoint — waits for the run to finish, and stores the envelope
verbatim. It spends money, once per question, because these are live runs.

Nothing on that page is composed, illustrated or written by hand. When the file holds no runs the
page says so; it never shows an example of what a run would have looked like.

## Access control

**Nothing that can spend money is reachable without signing in.** A `curl` against
`/api/agents/report/run` with no credential gets `401`, and so does one with a forged or expired
session token. CORS is not the control — it is browser-only and `curl` ignores it.

Accounts are **Clerk's**, one per person. How it works, in three moving parts:

1. **`/sign-in` and `/sign-up`** render Clerk's own `<SignIn />` and `<SignUp />` components on this
   app's pages (optional catch-all routes, as Clerk's Next.js documentation asks, so the deeper steps
   of the flow resolve). No password ever reaches this application.
2. **`proxy.ts`** wraps `clerkMiddleware()` and refuses any path that is not on the open list in
   `lib/routes.ts`: a JSON `401` for `/api/*`, a redirect to `/sign-in` for a page.
3. **Every paid route handler** calls `requireUser()` in `lib/auth.ts` as well. Two layers, one
   decision: a wrong matcher cannot by itself reopen a paid endpoint, and
   `tests/routes-guarded.test.ts` walks `app/api/` on disk so a route added later without the guard
   fails the suite.

A signed-in request carries **two** credentials to the Python API: the machine key in
`Authorization`, which says the call is allowed, and the person's Clerk session token in
`X-Bioagents-User-Token`, which says who is behind it. The API verifies that token against Clerk's
published signing keys, writes the person's id on the run row, and scopes `GET /v1/runs/{id}` to it.
So one researcher cannot read another's runs even though both arrive on the UI's single key.

Properties worth naming:

* **Per person, not per deployment.** Rate limits and concurrency slots are counted against the
  signed-in user, so one person running two reports does not lock everyone else out.
* **No password here.** This app never sees, stores or compares one. Sessions, resets, verification
  and multi-factor are Clerk's to handle.
* **Fails closed.** With the Clerk keys unset, nobody can sign in and every paid route refuses.
  A misconfiguration cannot silently remove the door.
* **`/api/health`, `/about` and `/gallery` stay open**, because none of them costs anything.
  `/api/health` never calls `callApi`, sends no API key and reduces the service's answer to
  `{reachable, status}`. The two pages render prose and committed JSON; neither imports
  `lib/server-api.ts`, the one module that attaches the key. `/gallery/<id>` is open through an
  exact three-segment rule with a character class on the id, not a `startsWith` — so
  `/gallery-internal`, `/gallery/..`, `/gallery/../api/agents` and `/gallery/a/b` all stay
  closed, each asserted in `tests/routes.test.ts` alongside the twin that must stay open.

Because the backend learns who the researcher is from Clerk's signature rather than from this app's
say-so, the Python side's rate limits are per person rather than per deployment, and a run is recorded
against whoever started it. **Who may create an account is a Clerk dashboard setting, not a code path**
— an instance left open to self-service sign-up is open to anyone who finds the URL, and each new
account brings its own allowance.

## A run outlives the request that started it

A run takes 30 s to 4 minutes, and no HTTP connection in this path is asked to live that long.
Submitting a run posts to `/api/agents/{agent}/run`, which asks the Python service for `wait=false`
and comes back in about a second with the run id; the run carries on where it is. Everything after
that is keyed on the id:

| Step | Where |
| --- | --- |
| Submit, get a run id | `POST /api/agents/{agent}/run` -> `POST /v1/agents/{agent}/run?wait=false` |
| Watch it work | `GET /api/runs/{id}/events` -> the API's own event stream over `run_steps` |
| Read the answer | `GET /api/runs/{id}` -> the run row, which carries the agent's report |

The progress stream is server-sent events, and the steps in it are the ones the run recorded through
its own step logger — the UI constructs no second account of what happened.

**Vercel cuts a function at `maxDuration`, streamed responses included** (its docs say a stream "can
end mid-answer"), and 300 s is the Hobby plan's ceiling. So the stream is not expected to outlast one
connection: the API closes its own at `BIOAGENTS_SSE_MAX_S` (240 s) with an event naming the last
step id it sent, and the browser's `EventSource` reconnects with `Last-Event-ID` and is given only
what it has not seen. A four-minute run is followed across two connections, a ten-minute one across
three, and losing every one of them costs the progress feed and nothing else — the answer is on the
run row, at the permalink.

`clampTimeout` in `lib/server-api.ts` still bounds each individual request at one minute, because
`fetch` has no timeout of its own. It is not a ladder and does not have to dodge a gateway any more:
every request through it is a submission or a row read.

Leaving the page closes the stream: the events route hands the browser request's own `signal` to
`streamApi`, which passes it to `fetch`, so the API stops polling for a reader that has gone instead
of holding a connection and a place in its stream allowance until its own time limit.

**Stopping the watching does not stop the run**, and the UI says so rather than pretending otherwise:
"Stop watching" keeps the run id on screen with a link to `/runs/<id>`, and the id shown beside a
running agent is a link to the same place. The run goes on to its answer and its bill either way, so
the id is the one thing worth keeping.

## Tests

```bash
npm test        # Node's own test runner; no test framework is installed
```

`tests/ts-resolve.mjs` lets Node's ESM loader find this app's extensionless imports, so the tests
read the application code unchanged rather than the application bending to suit the tests. Every
guard is tested in both directions: each refusal is paired with an **accepted twin** — a legitimate
request with the same shape, asserted to succeed — because an over-wide guard in this repo has
refused correct output twelve times.

## How the key stays out of the browser

The browser never calls the Python service. It calls this app's own route handlers, which run on
the server and attach the key there:

```
browser  ──►  /api/agents              ──►  GET  /v1/agents
browser  ──►  /api/agents/{agent}/run  ──►  POST /v1/agents/{agent}/run
browser  ──►  /api/runs/{run_id}       ──►  GET  /v1/runs/{run_id}
browser  ──►  /api/health              ──►  GET  /health          (no auth, no key sent)
```

`lib/server-api.ts` is the only module that reads `BIOAGENTS_API_KEY`, is imported only by route
handlers and by the server-rendered `/runs/[runId]` page, and throws if it is ever evaluated in a
browser. The build output under `.next/static/` contains neither the key nor the string `Bearer`.

## Routes

| Route | Kind | What it does |
| --- | --- | --- |
| `/` | page | The question box: type a question, it is routed, run and answered. |
| `/advanced` | page | The agent rail: pick an agent, fill the form its published schema generates, run it. `?agent=<name>` opens on one. |
| `/runs/[runId]` | page (server-rendered) | The shareable permalink for one recorded run. |
| `/gallery` | page | Runs recorded against a working deployment. Open: it reads a committed JSON file and can spend nothing. |
| `/gallery/[runId]` | page | One recorded run, rendered by the same `ResultView` a live run uses. Open, for the same reason. |
| `/about` | page | How it works: the pipeline, the three evidence tiers, and what this is not. Prose only — no API call, no result view. Open, and `tests/routes-guarded.test.ts` holds it to that. |
| `/api/ask` | route handler | Proxy for `POST /v1/route`: which agent answers this question. Needs an account — it makes a model call. |
| `/api/agents` | route handler | Proxy for `GET /v1/agents`. |
| `/api/agents/[agent]/run` | route handler | Proxy for `POST /v1/agents/{agent}/run`. `maxDuration = 300`. |
| `/api/runs/[runId]` | route handler | Proxy for `GET /v1/runs/{run_id}`. |
| `/api/health` | route handler | Liveness, reduced to `{reachable, status}`. **The only *route handler* that needs no account** — it costs nothing and sends no key. |
| `/sign-in/[[...sign-in]]` | page | Clerk's sign-in flow on this app's page. Open, and says plainly when there is nothing to sign in to. |
| `/sign-up/[[...sign-up]]` | page | Clerk's sign-up flow. Who may create an account is a Clerk dashboard setting, not a code path. |

Signing out is Clerk's `<UserButton />` in the header; there is no route handler of our own for it.

### Long runs on Vercel

A run takes 30 s to 4 minutes. The run proxy asks for `maxDuration = 300` and gives up at 280 s so
its own message wins. If the deployment's plan caps function duration below that, a long run is cut
off by the platform: the UI then says the API did not answer in time and points at the run
permalink, because the server may well have finished the run. It never shows a result that does not
exist.

## No hardcoded agent list

`GET /v1/agents` supplies the agent names, descriptions and input schemas, and `lib/schema.ts`
turns each schema into form fields. No agent name appears anywhere in this app. An agent whose
schema the API does not publish gets a labelled raw-JSON body field, which says plainly that the UI
does not know its inputs rather than inventing them.

## What the result view insists on

* Every claim with its numbered citations, DOI-linked where the reference record has a link. No DOI
  is ever derived from a formatted reference string — a guessed DOI is a fabricated citation.
* **Dropped claims rendered in full, open, right under the kept claims**, each with its reason.
  They are a result, not an error log.
* The evidence tier as a badge on every fact, in words, with a shape and a border pattern as well
  as a hue. A `computational_prediction` is dashed and says "not an established fact".
* `usage` — tokens and estimated cost — shown with the result. A run the API reports no cost for
  says so, rather than printing `$0.00`.
* The whole response is also reachable as a field-by-field tree, so nothing the UI does not
  recognise is silently swallowed.

## Charts

`components/Figure.tsx` draws a `ChartSpec` from `src/bioagents/viz/data.py` as interactive SVG.
The spec's rules are enforced here, not left to the drawing code:

* `caption` is always rendered: it names the data source and the evidence tier.
* `excluded[]` points are **never** drawn. They get no position, no series and no row in the data
  table's first table; they are counted, grouped by reason, and listed beside the chart. For a
  volcano plot these are genes whose FDR was withheld — drawn as ordinary non-significant points
  they would assert a measurement that was never made.
* `empty_reason`, or a spec with no drawable point, becomes a sentence saying why nothing is
  plotted. There is never an empty axis.
* Colour never carries meaning alone: each series has a marker shape and an SVG fill pattern, the
  legend names the shape, every point is keyboard-focusable with its value as an accessible name,
  the `<desc>` holds a full text description, and a data table carries the same numbers.

## Exports

Copy or download the result as JSON, as citation-ready Markdown, as BibTeX or as RIS, plus a
permalink to the `run_id`.

BibTeX and RIS use structured bibliographic fields when the API sends them. When it sends only the
Nature-style reference string, that whole string travels in BibTeX's `note` and RIS's `N1` and no
title, author list or DOI is inferred from it. The entry type is `@misc` / `TY  - GEN` unless a
journal is known, because calling an unknown record an article asserts something we were not told.

## Dependencies

Three runtime, five build-time, and no more:

| Package | Why |
| --- | --- |
| `next`, `react`, `react-dom` | The framework the ticket specifies; the route handlers are what keep the key server-side. |
| `typescript`, `@types/*` | Strict mode is a hard requirement. |
| `tailwindcss`, `@tailwindcss/postcss` | The styling the ticket specifies. v4 needs no config file. |

There is **no charting library**: `ChartSpec` maps directly onto SVG, and the rules above (never
plotting `excluded[]`, shape-plus-pattern series, a text alternative that matches the picture) are
easier to guarantee in ~700 lines of our own SVG than to bolt onto a general-purpose library. There
is no component framework, no state-management library and no auth SDK: the sign-in in
[Access control](#access-control) is HMAC-SHA256 over Web Crypto, which both the edge runtime and
Node already provide, and `npm test` runs on Node's own test runner. Neither added a package.

The question box added none either: the routing is one call to the agent API, the written answer is
parsed by `lib/markdown.ts` (the composer escapes every markdown character inside a sentence, so
there is no inline syntax to interpret), and the gallery is a plain JSON import.
