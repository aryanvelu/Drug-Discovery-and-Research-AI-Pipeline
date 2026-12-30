# `web/` — the researcher-facing UI

A Next.js (App Router) + TypeScript + Tailwind app that runs the agents and shows their results.
It deploys to Vercel as-is. The Python agent platform is **not** here: it runs as a FastAPI service
on Fly.io or Render (owner's split, 2026-12-29), and this app only talks to it over HTTP.

Nothing in this directory changes any Python behaviour. It owns no file outside `web/`.

## Running it locally

```bash
cd web
npm ci
cp .env.example .env.local      # then fill in every value, including the two UI_* secrets
npm run dev                     # http://localhost:3000, then sign in at /login
```

`npm run build` produces the production build, `npm run typecheck` runs `tsc --noEmit`, and
`npm test` runs the suite (see [Tests](#tests)).

`npm run dev` serves a non-`Secure` session cookie so sign-in works over plain http on localhost. A
production build (`npm run start`) always marks it `Secure`, so signing in against `http://localhost`
with `next start` will not work in a browser — use `npm run dev` locally, or a real https origin.

## Configuration

| Variable | Where it is read | Why |
| --- | --- | --- |
| `NEXT_PUBLIC_API_BASE_URL` | server (route handlers) | Origin of the FastAPI service. Public by design — it is a URL, not a secret. |
| `API_BASE_URL` | server only, optional | Overrides the above, so a deployment can point the server at a private hostname the browser never sees. |
| `BIOAGENTS_API_KEY` | server only | Sent as `Authorization: Bearer <key>`. **Never** prefix this with `NEXT_PUBLIC_`: that prefix inlines a value into JavaScript served to every visitor. |
| `UI_ACCESS_PASSWORD` | server only | The shared password a person types on `/login`. Required: with it unset, every paid route answers 503. |
| `UI_SESSION_SECRET` | server only | HMAC key the session cookie is signed with. Required. Not the same value as the password; changing it signs everyone out. |

On Vercel, set all of them under Project → Settings → Environment Variables. Only the
`NEXT_PUBLIC_` one is exposed to the browser. Generate the two secrets with
`python3 -c "import secrets; print(secrets.token_urlsafe(32))"`; each must be at least 16
characters or the app refuses to let anyone in.

> Middleware on Vercel reads these at request time, but the edge bundle is built per deployment:
> after **changing** either value in the project settings, redeploy so the running middleware picks
> it up.

## Deploying to Vercel

This repository's root is a Python project, so the Vercel project's **Root Directory must be set to
`web`** (Project → Settings → General). Everything else is detected: Next.js, `npm install`,
`npm run build`. No `vercel.json` is needed and none is committed.

The Python service is deployed separately (Fly.io / Render) and only needs to accept requests from
this app's server, not from browsers — all traffic to it originates server-side.

Keeping the key server-side is a statement about where the key lives, not on its own a security
control: it stops the key being *stolen*, not a stranger *spending* it. The door that stops the
spending is described in [Access control](#access-control) below, and it is why
`UI_ACCESS_PASSWORD` and `UI_SESSION_SECRET` are not optional.

Access control is one half of the release blocker in `docs/DEPLOY.md` section 6. **The other half
is still open and only the owner can do it: set a spend ceiling and a billing alert on the
Anthropic key this deployment uses.** That is the only control in the chain that fails closed if
everything else is wrong.

## Access control

**Nothing that can spend money is reachable without signing in.** A `curl` against
`/api/agents/report/run` with no credential gets `401`, and so does one with a forged or expired
cookie. CORS is not the control — it is browser-only and `curl` ignores it.

How it works, in three moving parts and no dependencies:

1. **`/login`** takes `UI_ACCESS_PASSWORD` in a POST **body** — never a query string, which would
   land in server logs, browser history and the `Referer` of every later request.
2. **`/api/auth/login`** compares it in constant time (as SHA-256 digests, so neither the characters
   nor the length leak) and, on success, sets an `HttpOnly; SameSite=Lax; Secure` cookie holding
   `v1.<expiry>.<HMAC-SHA256>` signed with `UI_SESSION_SECRET`. Page JavaScript cannot read it;
   neither secret is in the bundle.
3. **`middleware.ts` and every paid route handler** both call `authorize()` in `lib/session.ts`.
   Two layers, one implementation: a wrong matcher cannot by itself reopen a paid endpoint, and
   `tests/routes-guarded.test.ts` walks `app/api/` on disk so a route added later without the guard
   fails the suite.

Properties worth naming:

* **Stateless.** Verifying a cookie needs the secret and nothing else — no session store, no
  filesystem, no process memory. Any Vercel lambda verifies any cookie.
* **Short-lived.** 12 hours, and the expiry is inside the signature, so a holder cannot extend it.
* **Fails closed.** With either variable unset or shorter than 16 characters, every paid route
  answers `503` and `/login` explains which value is missing. A misconfiguration cannot silently
  remove the door.
* **`/api/health` stays open**, because it costs nothing: it never calls `callApi`, sends no API
  key, and reduces the service's answer to `{reachable, status}`.

It is a shared secret, not an identity system, and deliberately so: no auth SaaS, no database, ~300
reviewable lines. The per-researcher version — one password each, mapped to its own API key so the
Python side's per-key rate limits mean something again — fits behind the same `authorize()` call
whenever the owner wants it.

## Limits on a run

A run takes 30 s to 4 minutes, and before this there was no ceiling anywhere in the UI path: the
browser's `fetch` has no timeout, so a connection the platform stopped answering left "Running…" and
a climbing clock on screen until the tab was closed. `lib/limits.ts` now holds three ordered bounds:

| Constant | Value | What it bounds |
| --- | --- | --- |
| `RUN_PROXY_TIMEOUT_MS` | 280 s | What the route handler waits for the Python service |
| `MAX_CALL_TIMEOUT_MS` | 290 s | The cap `callApi` clamps **every** caller's `timeoutMs` to |
| `RUN_DEADLINE_MS` | 300 s | The browser's own deadline on one run thread |

They are ordered so the innermost fires first and the message a person reads is always ours — "the
server may have finished it anyway, open the permalink" — never a blank platform cut-off. A run
thread always ends.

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
| `/api/agents` | route handler | Proxy for `GET /v1/agents`. |
| `/api/agents/[agent]/run` | route handler | Proxy for `POST /v1/agents/{agent}/run`. `maxDuration = 300`. |
| `/api/runs/[runId]` | route handler | Proxy for `GET /v1/runs/{run_id}`. |
| `/api/health` | route handler | Liveness, reduced to `{reachable, status}`. **The only route that needs no session** — it costs nothing and sends no key. |
| `/login` | page | The sign-in form. Open, and says so plainly when the deployment has no access control configured. |
| `/api/auth/login` | route handler | Exchanges the access password (in the request **body**) for a signed session cookie. |
| `/api/auth/logout` | route handler | Clears the session cookie. |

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
