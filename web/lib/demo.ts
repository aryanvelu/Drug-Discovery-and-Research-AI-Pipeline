/**
 * Demo mode: this UI serving committed sample outputs instead of calling the Python service.
 *
 * **Why it exists.** The live backend needs a ~4 GB instance to hold the local embedding model, at
 * roughly $85 a month, plus Anthropic credits for every run. The owner's decision (2026-12-30) was a
 * **$0 demo**: the Vercel UI only, serving sample run outputs including the charts, fully clickable
 * for an employer, with no Postgres, no embedder and no API spend.
 *
 * **What the samples are, and are not.** They are *fixture-derived examples of the real pipeline's
 * output shape*. They are **not** recordings of live agent runs. `src/bioagents/bench/demo_fixtures.py`
 * builds them by calling this repository's real chart builders (`src/bioagents/viz/`) over its real
 * test sample data (`tests/viz/samples.py`); no agent ran, no model was called and no database was
 * read. `DEMO_NOTICE` below is that sentence.
 *
 * **Where that sentence is shown changed on 2026-12-30, and the change was the point.** It used to
 * sit in a band across the top of *every* page, the live ones included. On a deployment with a real
 * backend that band was simply false — real agents run and real money is spent — and a visitor could
 * not tell from it what the product even was. The samples now live in one deliberately-visited place,
 * `/examples`, which says what they are in full; the live UI never mentions samples at all. The
 * notice still appears on anything fixture-derived, because the alternative is a portfolio piece that
 * overstates itself, and an employer who notices the overstatement has learned the wrong thing about
 * the author.
 *
 * **Why demo routes may be open.** The release blocker in `docs/DEPLOY.md` section 6 is about a
 * stranger *spending the owner's money*. A demo route reads a committed JSON file: it never calls
 * `callApi`, never attaches an API key and never reaches the Python service, so it costs exactly what
 * `/api/health` costs, which is nothing. That is the same reason `/api/health` has always been open.
 * It is **not** a hole in the door: every paid route still calls `requireSession()`, the demo branch
 * sits in front of that call and returns only when `demoMode().demo` is true, and
 * `tests/routes-guarded.test.ts` fails if a route that can reach `callApi` ever loses its guard or if
 * a demo branch is ever used to *replace* one.
 *
 * Everything here is pure: no `next/*` import, no filesystem, no JSON import. `lib/demo-data.ts` holds
 * the committed fixtures and is the only module that imports them, so the tests can exercise this
 * logic directly and read the JSON from disk themselves.
 */

import {
  isApiEnvelope,
  isArray,
  isChartSpec,
  isRecord,
  type AgentDescriptor,
  type ApiEnvelope,
} from "./types";

/**
 * The sentence a visitor reads, in the UI, on every page of the demo. Also written into every
 * generated fixture file by `src/bioagents/bench/demo_fixtures.py`, in the same words.
 */
export const DEMO_NOTICE: string =
  "Sample output. These are fixture-derived examples of the real pipeline's output shape, not " +
  "results of a live run.";

/** The second sentence, for the places with room for it: where the samples came from. */
export const DEMO_PROVENANCE: string =
  "The samples that carry a figure were produced by calling this project's own chart builders " +
  "(src/bioagents/viz/) over its own test sample data (tests/viz/samples.py). The agents that " +
  "produce no figure have samples written by hand and validated against each agent's own result " +
  "model, so the shape is the pipeline's even though the wording is not a recording of one. " +
  "No agent ran, no model was called, no database was read and nothing here cost anything.";

/** What a visitor is told when they ask the demo to run an agent it has no sample for. */
export function noSampleMessage(agent: string, available: readonly string[]): string {
  return (
    `This is the sample-output demo, so no agent is actually run. There is no recorded sample for ` +
    `"${agent}". The agents with a sample are: ${available.join(", ")}. ` +
    DEMO_NOTICE
  );
}

// ---------------------------------------------------------------------------- the switch

export type DemoMode =
  | { demo: false }
  | {
      demo: true;
      /** `env` when `DEMO_MODE` asked for it; `unconfigured` when there is no backend to call. */
      trigger: "env" | "unconfigured";
      /** One sentence saying which of the two it is, for the banner's title attribute and the logs. */
      reason: string;
    };

const TRUTHY: readonly string[] = ["1", "true", "yes", "on"];
const FALSY: readonly string[] = ["0", "false", "no", "off"];

/**
 * Is this deployment serving sample outputs rather than calling the Python service?
 *
 * Three cases, in order:
 *
 * 1. `DEMO_MODE` set to something truthy — demo mode, whatever else is configured. This is the
 *    deliberate setting for the public portfolio deployment.
 * 2. `DEMO_MODE` set to something falsy — never demo mode, even with no backend. An operator who
 *    says "this is a real deployment" gets the existing "the backend is not configured" error rather
 *    than a demo quietly standing in for a broken configuration.
 * 3. `DEMO_MODE` unset — demo mode exactly when there is no backend to call: no API base URL, or no
 *    API key to authorise a call with. A `callApi` in that state cannot spend anything either; it
 *    returns a configuration error. So serving the samples instead costs the same (nothing) and says
 *    something true rather than printing a stack of missing variables at an employer.
 *
 * Read at request time on the server. Nothing here is `NEXT_PUBLIC_`, so no part of this decision is
 * made in the browser: pages take it as a prop from a server component.
 */
export function demoMode(env: Record<string, string | undefined> = process.env): DemoMode {
  const flag = (env["DEMO_MODE"] ?? "").trim().toLowerCase();
  if (TRUTHY.includes(flag)) {
    return {
      demo: true,
      trigger: "env",
      reason: "DEMO_MODE is set, so this deployment serves committed sample outputs and calls nothing.",
    };
  }
  if (FALSY.includes(flag)) return { demo: false };

  const base = (env["API_BASE_URL"] ?? env["NEXT_PUBLIC_API_BASE_URL"] ?? "").trim();
  const key = (env["BIOAGENTS_API_KEY"] ?? "").trim();
  if (base.length === 0 || key.length === 0) {
    return {
      demo: true,
      trigger: "unconfigured",
      reason:
        "No agent API is configured for this deployment (NEXT_PUBLIC_API_BASE_URL and/or " +
        "BIOAGENTS_API_KEY are unset), so it serves committed sample outputs instead of calling one.",
    };
  }
  return { demo: false };
}

// ---------------------------------------------------------------------------- the fixtures

/** `web/demo/agents.json`: the header every fixture file carries, plus the agent list. */
export interface DemoAgentsFile {
  notice: string;
  generated_by: string;
  generated_from: string;
  api_version: string;
  agents: readonly AgentDescriptor[];
}

/** `web/demo/runs.json`: the header, plus one envelope per recorded-shape run, keyed by run id. */
export interface DemoRunsFile {
  notice: string;
  generated_by: string;
  generated_from: string;
  runs: Readonly<Record<string, ApiEnvelope>>;
}

/**
 * The agent list, in the envelope shape `GET /v1/agents` uses, so the browser parses one thing
 * whether it is talking to a demo or to a real service.
 */
export function demoAgentsEnvelope(file: DemoAgentsFile): ApiEnvelope {
  return {
    api_version: file.api_version,
    status: "ok",
    result: { agents: file.agents, sample_output: DEMO_NOTICE },
    usage: null,
    run_id: null,
  };
}

/** Every run id the demo can serve, in a stable order. */
export function demoRunIds(file: DemoRunsFile): string[] {
  return Object.keys(file.runs).sort();
}

/** The agent name each sample run belongs to, in run-id order: what the runner page offers. */
export function demoRunIndex(file: DemoRunsFile): { runId: string; agent: string }[] {
  return demoRunIds(file).map((runId) => ({ runId, agent: agentOf(file.runs[runId]) }));
}

function agentOf(envelope: ApiEnvelope | undefined): string {
  if (envelope && isRecord(envelope.result)) {
    const name = envelope.result["agent"];
    if (typeof name === "string" && name.length > 0) return name;
  }
  return "";
}

/** The agents that have a sample run, de-duplicated, sorted: named in the "no sample" message. */
export function demoAgentsWithRuns(file: DemoRunsFile): string[] {
  const names = new Set(demoRunIndex(file).map((entry) => entry.agent).filter((name) => name.length > 0));
  return [...names].sort();
}

/** One sample run by its permalink id, or undefined. Never guesses a near-match. */
export function demoRunById(file: DemoRunsFile, runId: string): ApiEnvelope | undefined {
  const envelope = Object.prototype.hasOwnProperty.call(file.runs, runId) ? file.runs[runId] : undefined;
  return isApiEnvelope(envelope) ? envelope : undefined;
}

/** The first sample run for one agent name, or undefined when that agent has no sample. */
export function demoRunByAgent(file: DemoRunsFile, agent: string): ApiEnvelope | undefined {
  for (const entry of demoRunIndex(file)) {
    if (entry.agent === agent) return demoRunById(file, entry.runId);
  }
  return undefined;
}

/**
 * The `{error: UiError}` body a demo route answers with when it has no sample for the request.
 *
 * Status 404, not 503 and not 200-with-nothing: the request was well formed and this deployment
 * genuinely does not hold that sample. It never implies the agent failed.
 */
export function demoNotFound(message: string): { error: { message: string; status: number } } {
  return { error: { message, status: 404 } };
}

// ---------------------------------------------------------------------------- the gallery

/** One chart of one sample, reduced to what a gallery card states about it. */
export interface DemoGalleryChart {
  title: string;
  kind: string;
  /** Points this chart actually draws. */
  plotted: number;
  /** Rows the builders held back, which the chart must never draw. Shown as a count, never hidden. */
  excluded: number;
}

/** One card on `/examples`: a sample run, summarised without opening it. */
export interface DemoGalleryEntry {
  runId: string;
  agent: string;
  question: string;
  charts: DemoGalleryChart[];
  /** Claims that passed verification. */
  claims: number;
  /** Claims the pipeline discarded. Counted on the card because a zero here would be the surprise. */
  dropped: number;
}

/** How many points a spec draws, across every series. The excluded rows are not among them. */
function plottedPoints(spec: { series?: readonly { points: readonly unknown[] }[] }): number {
  return (spec.series ?? []).reduce((total, series) => total + series.points.length, 0);
}

/**
 * The length of `result[key]` when it is an array, and 0 when the agent did not send one.
 *
 * One nested case, and only one: agent 2's result is a `PipelineResult`, which carries its
 * `CitedAnswer` under `answer` — so its claims live at `result.answer.claims`, not at
 * `result.claims`. That is the shape the real pipeline returns, so the count follows it rather
 * than asking the fixture to flatten itself and misreport what a live run looks like. Only
 * `answer` is followed; this is not a general walk of the payload, because a walk would happily
 * count claim-shaped objects out of a chart spec or a nested sub-report.
 */
function countOf(result: Record<string, unknown>, key: string): number {
  const direct = result[key];
  if (isArray(direct)) return direct.length;
  const answer = result["answer"];
  if (answer !== null && typeof answer === "object" && !isArray(answer)) {
    const nested = (answer as Record<string, unknown>)[key];
    if (isArray(nested)) return nested.length;
  }
  return 0;
}

/**
 * Every sample run as a gallery card, in run-id order.
 *
 * Pure, like everything else in this module: it takes the parsed file rather than importing it, so
 * the tests can read `web/demo/runs.json` off disk and assert on the same function the page calls.
 *
 * Every field is narrowed with the shared guards rather than cast. A fixture that drifted — a chart
 * that stopped being a `ChartSpec`, a run that lost its question — then shows up as a missing card or
 * a missing chart, which is visible, instead of as a crash or a confidently wrong count.
 */
export function demoGalleryEntries(file: DemoRunsFile): DemoGalleryEntry[] {
  const entries: DemoGalleryEntry[] = [];
  for (const runId of demoRunIds(file)) {
    const envelope = demoRunById(file, runId);
    if (!envelope || !isRecord(envelope.result)) continue;
    const result = envelope.result;

    const rawCharts = result["charts"];
    const charts: DemoGalleryChart[] = (isArray(rawCharts) ? rawCharts : [])
      .filter(isChartSpec)
      .map((spec) => ({
        title: spec.title,
        kind: spec.kind,
        plotted: plottedPoints(spec),
        excluded: (spec.excluded ?? []).length,
      }));

    const question = result["question"];
    const agent = result["agent"];
    entries.push({
      runId,
      agent: typeof agent === "string" ? agent : "",
      question: typeof question === "string" ? question : "",
      charts,
      claims: countOf(result, "claims"),
      // Two names for one thing: most reports call it `dropped_claims`, while `CitedAnswer`
      // (agent 2, nested under `answer`) calls it `dropped`. Both are the real field name on
      // their own model, so both are read rather than renaming either in the fixture.
      dropped: countOf(result, "dropped_claims") || countOf(result, "dropped"),
    });
  }
  return entries;
}
