/**
 * Demo mode: the switch, the committed fixtures, and the honesty notice.
 *
 * Three things are checked here, and each is checked in **both** directions, because this repository
 * has been bitten twelve times by a guard that refused correct output:
 *
 *  1. `demoMode()` turns on when it should and — the accepted twin — stays off when a real backend is
 *     configured. A demo-mode switch that was always on would be a way to fake a live deployment; one
 *     that was always off would make the whole $0 deployment pointless. Both are asserted.
 *  2. The fixtures in `web/demo/` really are what they claim: real `ChartSpec`s from
 *     `src/bioagents/viz/`, with the `excluded[]` rows still excluded (the honesty invariant the
 *     Python side enforces) and — the accepted twin — with points that really are plotted, since a
 *     generator that excluded everything would satisfy every exclusion assertion and draw nothing.
 *  3. Every page is demo-aware, enumerated by walking `app/` on disk, so a page added later cannot
 *     quietly render a sample output with no notice on it.
 *
 * The fixtures are read from disk with `readFileSync` rather than imported, so this file does not
 * depend on how a bundler resolves a JSON import; `lib/demo-data.ts` is the one module that imports
 * them, and `lib/demo.ts` — everything tested here — is pure.
 */

import assert from "node:assert/strict";
import { readFileSync, readdirSync, statSync } from "node:fs";
import { dirname, join, relative, sep } from "node:path";
import { fileURLToPath } from "node:url";
import { describe, it } from "node:test";

import {
  DEMO_NOTICE,
  DEMO_PROVENANCE,
  demoAgentsEnvelope,
  demoAgentsWithRuns,
  demoMode,
  demoNotFound,
  demoRunByAgent,
  demoRunById,
  demoRunIds,
  demoRunIndex,
  noSampleMessage,
  type DemoAgentsFile,
  type DemoRunsFile,
} from "../lib/demo.ts";
import {
  isAgentDescriptor,
  isApiEnvelope,
  isChartSpec,
  isRecord,
  type ChartSpec,
} from "../lib/types.ts";

const webRoot = join(dirname(fileURLToPath(import.meta.url)), "..");

/** A fully configured real deployment: the environment in which demo mode must stay **off**. */
const CONFIGURED: Record<string, string | undefined> = {
  NEXT_PUBLIC_API_BASE_URL: "https://bioagents.example.com",
  BIOAGENTS_API_KEY: "a-server-side-key-value",
};

// ---------------------------------------------------------------------------- the switch

describe("demoMode: on when asked, on with no backend, off otherwise", () => {
  for (const value of ["1", "true", "yes", "on", "TRUE", " Yes "]) {
    it(`DEMO_MODE=${JSON.stringify(value)} turns it on even with a backend configured`, () => {
      const mode = demoMode({ ...CONFIGURED, DEMO_MODE: value });
      assert.equal(mode.demo, true);
      if (mode.demo) assert.equal(mode.trigger, "env");
    });
  }

  it("ACCEPTED TWIN: a configured backend with no DEMO_MODE is NOT demo mode", () => {
    assert.deepEqual(demoMode(CONFIGURED), { demo: false });
  });

  it("ACCEPTED TWIN: a configured backend with an empty or whitespace DEMO_MODE is NOT demo mode", () => {
    assert.deepEqual(demoMode({ ...CONFIGURED, DEMO_MODE: "" }), { demo: false });
    assert.deepEqual(demoMode({ ...CONFIGURED, DEMO_MODE: "   " }), { demo: false });
  });

  it("ACCEPTED TWIN: the server-only API_BASE_URL counts as a configured backend", () => {
    assert.deepEqual(
      demoMode({ API_BASE_URL: "https://internal.example", BIOAGENTS_API_KEY: "k-value-here" }),
      { demo: false },
    );
  });

  it("no base URL means there is nothing to call, so it falls back to the samples", () => {
    const mode = demoMode({ BIOAGENTS_API_KEY: "a-server-side-key-value" });
    assert.equal(mode.demo, true);
    if (mode.demo) assert.equal(mode.trigger, "unconfigured");
  });

  it("no API key means a call could not be authorised, so it falls back to the samples", () => {
    const mode = demoMode({ NEXT_PUBLIC_API_BASE_URL: "https://bioagents.example.com" });
    assert.equal(mode.demo, true);
    if (mode.demo) assert.equal(mode.trigger, "unconfigured");
  });

  it("an empty environment falls back to the samples rather than to a wall of missing variables", () => {
    assert.equal(demoMode({}).demo, true);
  });

  for (const value of ["0", "false", "no", "off"]) {
    it(`DEMO_MODE=${JSON.stringify(value)} means never demo, even with no backend at all`, () => {
      // The escape hatch: an operator who says "this is a real deployment" gets the existing
      // "the backend is not configured" error instead of a demo standing in for a broken config.
      assert.deepEqual(demoMode({ DEMO_MODE: value }), { demo: false });
      assert.deepEqual(demoMode({ ...CONFIGURED, DEMO_MODE: value }), { demo: false });
    });
  }

  it("a value that is neither truthy nor falsy is ignored, and the backend decides", () => {
    assert.deepEqual(demoMode({ ...CONFIGURED, DEMO_MODE: "maybe" }), { demo: false });
    assert.equal(demoMode({ DEMO_MODE: "maybe" }).demo, true);
  });

  it("every demo decision carries a reason a person can read", () => {
    for (const env of [{}, { ...CONFIGURED, DEMO_MODE: "1" }]) {
      const mode = demoMode(env);
      assert.equal(mode.demo, true);
      if (mode.demo) assert.equal(mode.reason.trim().length > 20, true);
    }
  });
});

// ---------------------------------------------------------------------------- the notice

describe("the honesty notice says what these outputs are and are not", () => {
  it("names them as samples and denies that they are a live run", () => {
    assert.match(DEMO_NOTICE, /Sample output/);
    assert.match(DEMO_NOTICE, /not results of a live run/);
    assert.match(DEMO_PROVENANCE, /src\/bioagents\/viz/);
    assert.match(DEMO_PROVENANCE, /tests\/viz\/samples\.py/);
    assert.match(DEMO_PROVENANCE, /No agent ran/);
  });

  it("never claims a recording was made of anything", () => {
    // "recorded run" is the UI's word for a run the Python service stored. Nothing in the notice may
    // call these that: they were generated, not recorded.
    assert.equal(/recorded (live )?(agent )?run/i.test(`${DEMO_NOTICE} ${DEMO_PROVENANCE}`), false);
  });

  it("names the agents that have a sample when one is asked for that does not", () => {
    const message = noSampleMessage("report", ["dock", "genomics"]);
    assert.match(message, /no recorded sample for "report"/);
    assert.match(message, /dock, genomics/);
    assert.match(message, /Sample output/);
  });

  it("a missing sample is a 404, never a pretend result", () => {
    assert.deepEqual(demoNotFound("nope"), { error: { message: "nope", status: 404 } });
  });
});

// ---------------------------------------------------------------------------- the fixtures

function readFixture<T>(name: string): T {
  const text = readFileSync(join(webRoot, "demo", name), "utf8");
  return JSON.parse(text) as T;
}

const agentsFile = readFixture<DemoAgentsFile>("agents.json");
const runsFile = readFixture<DemoRunsFile>("runs.json");

describe("web/demo/agents.json is the real agent list", () => {
  it("carries the same notice the UI shows, so the file and the page cannot drift apart", () => {
    assert.equal(agentsFile.notice.startsWith(DEMO_NOTICE), true, agentsFile.notice);
  });

  it("says how to regenerate itself", () => {
    assert.match(agentsFile.generated_by, /bioagents\.bench\.demo_fixtures/);
    assert.match(agentsFile.generated_from, /tests\/viz\/samples\.py/);
  });

  it("holds every agent with a usable input schema (not a hand-written list)", () => {
    assert.equal(agentsFile.agents.length >= 10, true, `only ${agentsFile.agents.length} agents`);
    for (const agent of agentsFile.agents) {
      assert.equal(isAgentDescriptor(agent), true, `not an agent descriptor: ${JSON.stringify(agent)}`);
      assert.equal(isRecord(agent.input_schema), true, `${agent.name} has no input schema object`);
      assert.equal(
        typeof agent.description === "string" && agent.description.length > 0,
        true,
        `${agent.name} has no description`,
      );
    }
  });

  it("is served in the envelope shape the browser already parses", () => {
    const envelope = demoAgentsEnvelope(agentsFile);
    assert.equal(isApiEnvelope(envelope), true);
    assert.equal(envelope.usage, null, "no model was called, so there is no usage to report");
    assert.equal(isRecord(envelope.result) && Array.isArray(envelope.result["agents"]), true);
  });
});

/** Every chart in every sample run, with the run it came from, for the per-chart assertions. */
function allCharts(): { runId: string; spec: ChartSpec }[] {
  const found: { runId: string; spec: ChartSpec }[] = [];
  for (const runId of demoRunIds(runsFile)) {
    const envelope = runsFile.runs[runId];
    const result = envelope?.result;
    const charts = isRecord(result) ? result["charts"] : undefined;
    if (!Array.isArray(charts)) continue;
    for (const spec of charts) {
      if (isChartSpec(spec)) found.push({ runId, spec });
    }
  }
  return found;
}

describe("web/demo/runs.json holds real chart specs, with the honesty invariants intact", () => {
  it("carries the same notice the UI shows", () => {
    assert.equal(runsFile.notice.startsWith(DEMO_NOTICE), true, runsFile.notice);
  });

  it("has several runs, each a valid envelope whose run_id matches its key", () => {
    const ids = demoRunIds(runsFile);
    assert.equal(ids.length >= 3, true, `expected at least 3 sample runs, found ${ids.length}`);
    for (const runId of ids) {
      const envelope = runsFile.runs[runId];
      assert.equal(isApiEnvelope(envelope), true, `${runId} is not an API envelope`);
      assert.equal(envelope?.run_id, runId, `${runId} carries a different run_id`);
      assert.equal(
        envelope?.usage ?? null,
        null,
        `${runId} reports usage, but no model was called — zero would claim it was free`,
      );
      const result = envelope?.result;
      assert.equal(isRecord(result), true, `${runId} has no result object`);
      if (isRecord(result)) {
        assert.equal(
          typeof result["sample_output"] === "string" &&
            (result["sample_output"] as string).startsWith(DEMO_NOTICE),
          true,
          `${runId}'s result does not say in its own payload that it is a sample`,
        );
      }
    }
  });

  it("every run names the agent it belongs to, and the index agrees", () => {
    for (const entry of demoRunIndex(runsFile)) {
      assert.equal(entry.agent.length > 0, true, `${entry.runId} names no agent`);
    }
    assert.equal(demoAgentsWithRuns(runsFile).length >= 3, true);
  });

  it("finds charts at all (a silent empty list would pass every assertion below)", () => {
    assert.equal(allCharts().length >= 6, true, `found only ${allCharts().length} chart specs`);
  });

  for (const { runId, spec } of allCharts()) {
    describe(`${runId}: ${spec.title}`, () => {
      it("has the caption that carries the data source and the evidence tier", () => {
        assert.equal(spec.caption.trim().length > 0, true);
        assert.match(spec.caption, /Evidence tier:/);
        assert.match(spec.caption, /Source:/);
      });

      it("ACCEPTED TWIN: it actually plots something", () => {
        // Without this, a generator that excluded every row would satisfy the exclusion test below
        // and ship a page of empty axes. The whole point of the demo is that a visitor sees charts.
        const points = (spec.series ?? []).flatMap((series) => series.points);
        assert.equal(points.length > 0, true, "no plotted points");
        assert.equal(spec.has_data, true, "has_data is false on a spec with points");
      });

      it("never plots a row the builders excluded", () => {
        const plotted = new Set(
          (spec.series ?? []).flatMap((series) => series.points.map((point) => point.label)),
        );
        for (const point of spec.excluded ?? []) {
          assert.equal(
            plotted.has(point.label),
            false,
            `${point.label} is both excluded and plotted — an unmeasured value drawn as a measured one`,
          );
          assert.equal(
            (point.reason ?? "").trim().length > 0,
            true,
            `${point.label} is excluded with no reason given`,
          );
        }
      });

      it("every plotted point carries the numbers its chart kind needs", () => {
        const needed: Record<string, readonly ("value" | "x" | "y")[]> = {
          bar: ["value"],
          barh: ["value"],
          stacked_bar: ["value"],
          scatter: ["x", "y"],
          dot: ["x"],
          none: [],
        };
        for (const series of spec.series ?? []) {
          for (const point of series.points) {
            for (const field of needed[spec.kind] ?? []) {
              assert.equal(
                typeof point[field] === "number",
                true,
                `${spec.kind} point ${point.label} has no ${field}`,
              );
            }
          }
        }
      });
    });
  }

  it("at least one sample keeps an excluded row, so the exclusion rule is visibly exercised", () => {
    const withExclusions = allCharts().filter(({ spec }) => (spec.excluded ?? []).length > 0);
    assert.equal(
      withExclusions.length > 0,
      true,
      "no sample chart excludes anything, so the demo never shows what the pipeline refuses to plot",
    );
  });
});

describe("looking a sample up", () => {
  it("finds a run by its id and by its agent name", () => {
    const first = demoRunIndex(runsFile)[0];
    assert.notEqual(first, undefined);
    if (!first) return;
    assert.notEqual(demoRunById(runsFile, first.runId), undefined);
    assert.notEqual(demoRunByAgent(runsFile, first.agent), undefined);
  });

  it("never guesses a near-match, and never reads an inherited property", () => {
    assert.equal(demoRunById(runsFile, "demo"), undefined);
    assert.equal(demoRunById(runsFile, "constructor"), undefined);
    assert.equal(demoRunById(runsFile, "toString"), undefined);
    assert.equal(demoRunByAgent(runsFile, "report"), undefined);
  });
});

// ---------------------------------------------------------------------------- the pages

describe("no page can render a sample output without saying so", () => {
  /** Every `page.tsx` under `app/`. Enumerated, so a page added later is covered the day it is added. */
  function pageFiles(directory: string): string[] {
    const found: string[] = [];
    for (const entry of readdirSync(directory)) {
      const full = join(directory, entry);
      if (statSync(full).isDirectory()) found.push(...pageFiles(full));
      else if (entry === "page.tsx") found.push(relative(webRoot, full));
    }
    return found;
  }

  const pages = pageFiles(join(webRoot, "app"));

  it("finds the pages at all", () => {
    assert.equal(pages.length >= 3, true, `expected at least 3 pages, found ${pages.length}`);
  });

  it("the root layout puts the notice on every page, gated on the switch", () => {
    const source = readFileSync(join(webRoot, "app", "layout.tsx"), "utf8");
    assert.match(source, /demoMode\s*\(/);
    assert.match(source, /DemoNotice/);
  });

  for (const page of pages) {
    it(`${page} is demo-aware`, () => {
      const source = readFileSync(join(webRoot, page), "utf8");
      // ACCEPTED TWIN side: a page satisfies this either by rendering the notice itself or by asking
      // the switch and writing its own honest copy — `/login` does the second, since "no sign-in
      // needed, and here is why" is the right sentence there and the banner is already above it.
      assert.equal(
        /DemoNotice/.test(source) || /demoMode\s*\(/.test(source),
        true,
        `${page} neither renders DemoNotice nor asks demoMode(); a visitor could read a sample ` +
          "output there with nothing saying it is one.",
      );
    });
  }

  it("the demo notice component renders both the claim and its provenance", () => {
    const source = readFileSync(join(webRoot, "components", "DemoNotice.tsx"), "utf8");
    assert.match(source, /DEMO_NOTICE/);
    assert.match(source, /DEMO_PROVENANCE/);
  });
});
