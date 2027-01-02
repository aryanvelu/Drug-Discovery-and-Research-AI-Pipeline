# `web/` — the researcher-facing UI

A Next.js (App Router) + TypeScript + Tailwind app that runs the agents and shows their results.
It deploys to Vercel as-is. The Python agent platform is **not** here: it runs as a FastAPI service
on Fly.io or Render (owner's split, 2026-12-29), and this app only talks to it over HTTP.

It has **two modes**, and which one a deployment is in is decided by its environment variables alone:

* **Live** — the default. It calls the Python service, requires a sign-in, and every run spends money.
* **Demo, $0** — the three proxy routes answer from committed
  [sample outputs](#demo-mode-the-0-deployment) and call nothing: no Postgres, no embedding model, no
  Anthropic spend, no sign-in.

Three pages are the same in both modes: **`/examples`**, the sample gallery; **`/about`**, which
explains what the pipeline does; and each example's own permalink. All three render committed JSON
and can spend nothing, so they are open without a sign-in for the same reason `/api/health` is.

> **The standing "Demonstration — Sample output" band is gone** (2026-12-30). It used to sit above
> the fold of every page, the live ones included, where it was false — a deployment with a backend
> runs real agents and spends real money — and a visitor still could not tell from it what the
> product was. The samples now live in one deliberately-visited place, `/examples`, which says in
> full what they are; the live UI never mentions samples at all. The notice still appears on anything
> fixture-derived, and `tests/demo-mode.test.ts` fails if a page reads the fixtures without it.

Nothing in this directory changes any Python behaviour. It owns no file outside `web/`, except the
fixture generator `src/bioagents/bench/demo_fixtures.py`, which writes `web/demo/*.json`.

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
| `DEMO_MODE` | server only | `1` turns on [demo mode](#demo-mode-the-0-deployment): committed sample outputs, no backend call, no sign-in, no spend. `0` forces the live mode even with nothing configured. Unset means "demo if there is no backend to call". |

In demo mode **none of the variables above is used**: no API URL, no key and no Clerk instance.
That is the whole point — there is nothing to protect, because nothing can be spent.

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

### Option A — the $0 demo (what the public deployment runs)

Set exactly **one** environment variable, for the Production environment (and Preview, if you want
previews to work the same way):

```
DEMO_MODE = 1
```

Set **none** of `NEXT_PUBLIC_API_BASE_URL`, `API_BASE_URL`, `BIOAGENTS_API_KEY` or the Clerk keys.
There is no backend to point at, no key to attach and nothing to sign in to. **It costs nothing**: Vercel's free tier serves it, there is no Postgres, no
embedding model and no Anthropic call, and no request from it can spend a cent. Deploy and open the
URL — `/examples` lists the six sample runs with the notice that says what they are, and `/about`
explains what the pipeline does. Neither needs a sign-in.

Strictly, `DEMO_MODE=1` is belt and braces here: with no API URL and no key, the app falls into demo
mode by itself. Setting it explicitly is better anyway — it states the intent, and it keeps working
if someone later adds an API URL without meaning to make the deployment live.

### Option B — live, against a real backend

Set `NEXT_PUBLIC_API_BASE_URL` (or `API_BASE_URL`), `BIOAGENTS_API_KEY` and the Clerk variables as
described under [Configuration](#configuration), and leave `DEMO_MODE` unset.
Read the release blocker in `docs/DEPLOY.md` section 6 first: the spend ceiling on the Anthropic key
is still the owner's to set and nothing in this repository substitutes for it.

Changing `DEMO_MODE` (like changing any Clerk key) needs a **redeploy**, because the proxy bundle is
built per deployment.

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

## Demo mode: the $0 deployment

### What the samples are, and are not

They are **sample outputs: fixture-derived examples of the real pipeline's output shape, not results
of a live run.** No live run happened. No agent ran, no model was called and no database was read to
produce them. `src/bioagents/bench/demo_fixtures.py` builds them by calling this repository's real
chart builders in `src/bioagents/viz/` over its real test sample data in `tests/viz/samples.py`, and
writes `web/demo/agents.json` and `web/demo/runs.json`:

```bash
# from the repository root
PYTHONPATH=src:. python -m bioagents.bench.demo_fixtures
```

In the samples that carry a figure, nothing is hand-written: every coordinate, caption, excluded row
and exclusion reason is what `bioagents.viz` produced, and the agent list is built from
`bioagents.api.schemas`' own request models, so the demo's forms are generated from the same JSON
schemas a live API publishes. The eight agents that build no chart are the exception: those samples
are written by hand and validated against each agent's own result model, which is what the notice
shipped in every file and shown on every demo page already says.

This is said **in the UI**, not only here. Where it is said changed on 2026-12-30: it used to be a
band across the top of every page, which on a live deployment was simply false. It is now the
explainer panel at the top of [`/examples`](#routes), plus a compact note directly above every
fixture-derived result — where someone reading a chart is actually looking. A portfolio piece that
overstates what it is, is worse than one that is modest and exact; one that *understates* a live
deployment as a demo is worse still, because the researcher it misleads is the user.

`tests/demo-mode.test.ts` walks `app/` on disk and classifies every page from its comment-stripped
source: a page that reads the fixtures **must** render `DemoNotice`, a page that can show a live
result must at least ask `demoMode()`, and a page that does neither is asserted to contain no
`callApi`, no `ResultView` and no fixture import — so `/about` has a checked exemption rather than a
free pass. The source is read with comments stripped because the root layout's doc comment explains
why the band was deleted, and therefore legitimately contains the words "sample output": a check
phrased over vocabulary would refuse correct prose.

Two smaller honesty consequences, both asserted in the tests:

* **`usage` is `null`, never zero.** No model was called, so there is no token count and no cost. The
  result view already renders a null usage as "this run reported no cost"; zeros would say the run was
  free, which is a different and false claim.
* **An agent with no sample says so.** Asking the demo to run `report` gets a 404 naming the six
  agents that do have one. It never invents a result.

### The charts are real, and really rendered

This app has no charting library on purpose, and the demo did not add one. `components/Figure.tsx`
draws a `ChartSpec` as interactive SVG (and hands a `structure` spec to Mol*, loaded from a CDN on
that figure alone), and in demo mode it is handed the spec straight out of
`web/demo/runs.json` — so what a visitor sees is **the production chart code drawing real
`src/bioagents/viz/` output**, not a picture of a chart. A pre-rendered SVG from `viz/render.py`
would have been simpler and would have proved less: it would show that matplotlib works, not that
this UI's chart layer does, and it could not have kept the `excluded[]` rules (never plotting a
withheld value, listing it with its reason instead) visible as behaviour rather than as pixels.

**Six runs carrying seven charts** — one run per chart builder, and `demo-trials-landscape` carries
two (by phase and by status). The runs are enumerated from the builders in `bioagents.viz.__all__`,
so a builder added later makes the generator fail rather than quietly go undemoed. `/examples` counts
both numbers off the fixture file rather than printing them, and `tests/demo-mode.test.ts` asserts
the six and the seven, because a wrong count on the one page whose purpose is honesty is worse than a
wrong count anywhere else:

| Run id | Agent | Chart |
| --- | --- | --- |
| `demo-genomics-volcano` | 5 — genomics | volcano plot (scatter), two genes excluded |
| `demo-singlecell-celltypes` | 9 — singlecell | expression by author cell type (bar), one excluded |
| `demo-dock-scores` | 10 — dock | docking scores (barh), one unscored compound excluded |
| `demo-targets-evidence` | 12 — targets | evidence by datatype (stacked bar), one component excluded |
| `demo-pathways-enrichment` | 13 — pathways | enrichment dot plot, two unusable terms excluded |
| `demo-trials-landscape` | 14 — trials | registry counts by phase and by status |

### Why the demo routes are open, and why that is not a hole

The release blocker in `docs/DEPLOY.md` section 6 is about a stranger **spending the owner's money**.
A demo route reads a committed JSON file: it never calls `callApi`, never attaches an API key and
never reaches the Python service. It costs exactly what `/api/health` costs, which is nothing — and
`/api/health` has been open for that same reason since the day the door was built. A password in
front of a portfolio piece that cannot spend anything is friction, not security.

The door is not weakened, and that is checked rather than asserted:

* `requireUser()` is still called in **every** paid route handler. The demo branch sits *in front
  of* it and returns early; it never replaces it. With `DEMO_MODE` off and a backend configured, the
  behaviour is exactly what it was before demo mode existed — `curl` still gets `401`.
* `tests/routes-guarded.test.ts` enumerates `app/api/` on disk and fails if a route that can reach
  `callApi` loses its guard, **and** if a route that can serve a fixture stops asking `demoMode()` or
  stops branching on its answer. It reads the source with comments stripped, because an earlier
  version of that check passed a mutated proxy whose doc comment still described the guard.
* The proxy's one bypass must be `if (demoMode().demo) return;`, and every bare `return;` in the
  file — which is how a `clerkMiddleware` handler says "let this through" — must be conditional.
* The same test asserts that `/about`, `/examples` and `/examples/[runId]` — the three pages that are
  open in **both** modes — reach no `callApi`, name no `BIOAGENTS_API_KEY` and import no
  `lib/server-api.ts`, paired with the twin that they really are on the open list. Without that
  pairing the check would pass just as happily with the pages closed, which is the opposite of what
  it is for.

Five mutations were run against these tests — switch stuck off, switch stuck on, a paid route's
`requireUser` deleted, a demo branch ungated, and the proxy's bypass made unconditional — and
each one fails the suite. Five more were run on 2026-12-30 against the restructure: `DemoNotice`
deleted from a page that still reads the fixtures, `/about` grown a `callApi`, `/about` grown a
fixture import, `isExampleRun` widened to a `startsWith`, and the two pages dropped off `OPEN_PATHS`.
Each one fails the suite too. `tests/routes.test.ts` carries the path-policy half of those checks, which
moved out of the deleted cookie tests along with `isOpenPath` itself.

## Access control

**In live mode, nothing that can spend money is reachable without signing in.** (In demo mode nothing
can spend money at all; see [Demo mode](#demo-mode-the-0-deployment) for why its routes are open.) A `curl` against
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
* **`/api/health`, `/about` and `/examples` stay open**, because none of them costs anything.
  `/api/health` never calls `callApi`, sends no API key and reduces the service's answer to
  `{reachable, status}`. The two pages render prose and committed JSON; neither imports
  `lib/server-api.ts`, the one module that attaches the key. `/examples/<id>` is open through an
  exact three-segment rule with a character class on the id, not a `startsWith` — so
  `/examples-internal`, `/examples/..`, `/examples/../api/agents` and `/examples/a/b` all stay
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
| `/` | page | The agent runner: pick an agent, fill its generated form, run it, read the result. |
| `/runs/[runId]` | page (server-rendered) | The shareable permalink for one recorded run. |
| `/examples` | page | The sample gallery: six fixture-derived runs carrying seven charts, with the notice that says what they are. **Identical in both modes, and deliberately never asks `demoMode()`** — an employer gets the gallery, a researcher gets the workbench, and neither sees the other's framing. Open: it reads committed JSON and can spend nothing. |
| `/examples/[runId]` | page | One sample, rendered by the same `ResultView` a live run uses. An unknown id lists the six valid ids instead of 404ing. Open, for the same reason. |
| `/about` | page | How it works: the pipeline, the three evidence tiers, and what this is not. Prose only — no API call, no fixture, no result view. Open, and `tests/demo-mode.test.ts` holds it to that. |
| `/api/agents` | route handler | Proxy for `GET /v1/agents`. |
| `/api/agents/[agent]/run` | route handler | Proxy for `POST /v1/agents/{agent}/run`. `maxDuration = 300`. |
| `/api/runs/[runId]` | route handler | Proxy for `GET /v1/runs/{run_id}`. |
| `/api/health` | route handler | Liveness, reduced to `{reachable, status}`. **The only *route handler* that needs no account** — it costs nothing and sends no key. |
| `/sign-in/[[...sign-in]]` | page | Clerk's sign-in flow on this app's page. Open, and says plainly when there is nothing to sign in to. |
| `/sign-up/[[...sign-up]]` | page | Clerk's sign-up flow. Who may create an account is a Clerk dashboard setting, not a code path. |

Signing out is Clerk's `<UserButton />` in the header; there is no route handler of our own for it.

In demo mode the three proxy routes answer from `web/demo/*.json` and return before the account check
and before `callApi`, `/api/health` reports `{reachable: false, demo: true}` with the reason, and
`/sign-in` says there is nothing to sign in to. Everything else is unchanged.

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

`components/Chart.tsx` draws a `ChartSpec` from `src/bioagents/viz/data.py` as interactive SVG.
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

[Demo mode](#demo-mode-the-0-deployment) added none either: the fixtures are plain JSON imports, the
switch is three environment-variable reads, and the charts are drawn by the same `Figure.tsx` that
draws a live run's.
