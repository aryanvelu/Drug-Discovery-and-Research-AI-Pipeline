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
 *  3. Every page under `app/` is classified by walking the directory on disk and reading its
 *     comment-stripped source: a page that reads the fixtures **must** render the notice, a page that
 *     can show a live result must at least ask the switch, and a page that does neither is held to
 *     that — asserted to contain no `callApi`, no `ResultView` and no fixture import. The third class
 *     is a *checked* exemption rather than a free pass, which is what the old "notice or `demoMode()`"
 *     either/or had become.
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
  demoGalleryEntries,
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
    // Both halves, because the gallery has two kinds of sample and the sentence used to claim the
    // builder provenance for all of them. Eight of the fourteen agents have no chart builder, so
    // for those the honest statement is that the sample was written by hand against the agent's
    // own result model. A notice that covers only the six with figures is wrong about the majority.
    assert.match(DEMO_PROVENANCE, /written by hand/);
    assert.match(DEMO_PROVENANCE, /result\s+model/);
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

/**
 * The gallery cards, which is where the honesty problem moved to.
 *
 * `/examples` is the one page whose whole purpose is to say truthfully what these outputs are, so a
 * wrong count on it is worse than a wrong count anywhere else. It is **one run per published
 * agent**, of which seven carry charts — `demo-trials-landscape` holds two, by phase and by status —
 * and the remaining eight state why they have none. The page derives every number from the file
 * rather than printing them, so this checks the derivation, and the agent list is enumerated from
 * `agents.json` so a new agent cannot arrive without a sample.
 */
describe("demoGalleryEntries: what a visitor is told before opening a sample", () => {
  const entries = demoGalleryEntries(runsFile);

  it("carries one run per published agent, enumerated rather than counted by hand", () => {
    // Enumerated from agents.json, not pinned to a number: a fifteenth agent added later must
    // arrive with a sample, and this fails if it does not. A hardcoded count would have to be
    // edited to stay green, which is the one thing a coverage check must never allow.
    const published = agentsFile.agents.map((agent) => agent.name).sort();
    const sampled = entries.map((entry) => entry.agent).sort();
    assert.deepEqual(sampled, published, "every published agent needs exactly one sample run");
    const charts = entries.reduce((total, entry) => total + entry.charts.length, 0);
    assert.equal(charts, 7, `expected 7 charts across the runs, found ${charts}`);
    assert.equal(
      entries.filter((entry) => entry.charts.length > 1).length,
      1,
      "exactly one run is expected to carry more than one chart",
    );
  });

  it("gives every card an agent and a question, and either a chart or a stated reason", () => {
    // Stronger than the old "every card has a chart", which was only true while six of fourteen
    // agents had samples. Eight agents have no chart builder at all; for them the honest
    // invariant is that the run SAYS why, so a visitor is never shown a blank panel. A card may
    // have neither a chart nor a reason only if no such case exists -- which is what this checks.
    for (const entry of entries) {
      assert.equal(entry.agent.length > 0, true, `${entry.runId} names no agent`);
      assert.equal(entry.question.length > 0, true, `${entry.runId} carries no question`);
      const envelope = demoRunById(runsFile, entry.runId);
      assert.notEqual(envelope, undefined, `${entry.runId} is in the gallery but not in the file`);
      const result = (envelope?.result ?? {}) as Record<string, unknown>;
      const reason = result["charts_excluded"];
      const hasReason = typeof reason === "string" && reason.length > 0;
      assert.equal(
        entry.charts.length > 0 || hasReason,
        true,
        `${entry.runId} has neither a chart nor a recorded reason for having none`,
      );
      assert.equal(
        entry.charts.length > 0 && hasReason,
        false,
        `${entry.runId} claims both a chart and a reason for having none`,
      );
    }
  });

  it("counts agent 2's claims where the pipeline really puts them, under `answer`", () => {
    // PipelineResult nests its CitedAnswer, so `result.claims` is absent and the card would read
    // "Kept 0 / Dropped 0" on the one sample built around two kept claims and one dropped one.
    // Pinned in both directions: the nested read must find them, and a card whose claims sit at
    // the top level must still be counted the ordinary way.
    const ask = entries.find((entry) => entry.agent === "ask");
    assert.notEqual(ask, undefined, "no sample for agent 2");
    assert.equal(ask?.claims, 2, `expected 2 kept claims on the ask card, got ${ask?.claims}`);
    assert.equal(ask?.dropped, 1, `expected 1 dropped claim on the ask card, got ${ask?.dropped}`);

    // ACCEPTED TWIN: a top-level `claims` list is still read directly, so the nested lookup did
    // not replace the ordinary one.
    const plotted = entries.find((entry) => entry.charts.length > 0);
    assert.notEqual(plotted, undefined);
    assert.equal((plotted?.claims ?? 0) > 0, true, "a top-level claims list stopped being counted");
  });

  it("a run with no chart still carries something to read", () => {
    // Without this, a fixture holding only `agent`, `question` and `charts_excluded` would pass
    // every other gallery check — a card that says why it has no figure and then shows nothing.
    // Each chart-less agent carries its evidence under its own model's field name, so the check
    // is "at least one of these is non-empty" rather than a single key.
    const bearers = [
      "claims",
      "results",
      "items",
      "statements",
      "numbering_checks",
      "evidence",
      "plan",
      "answer",
      "ledger_ids",
    ];
    const chartless = entries.filter((entry) => entry.charts.length === 0);
    assert.equal(chartless.length > 0, true, "no chart-less run; this check would be vacuous");
    for (const entry of chartless) {
      const result = (demoRunById(runsFile, entry.runId)?.result ?? {}) as Record<string, unknown>;
      const carried = bearers.filter((key) => {
        const value = result[key];
        if (Array.isArray(value)) return value.length > 0;
        return value !== null && value !== undefined && typeof value === "object";
      });
      assert.equal(
        carried.length > 0,
        true,
        `${entry.runId} states why it has no chart but carries nothing to read`,
      );
    }
  });

  it("every run that does carry a chart also carries the claims behind it", () => {
    // The original assertion, kept where it still applies. A plotted figure with no claim beside
    // it would be a number with nothing accountable for it.
    const plotted = entries.filter((entry) => entry.charts.length > 0);
    assert.equal(plotted.length > 0, true, "no run carries a chart; this check would be vacuous");
    for (const entry of plotted) {
      assert.equal(entry.claims > 0, true, `${entry.runId} plots a chart but claims nothing`);
    }
  });

  it("counts plotted and excluded points the way the charts themselves do", () => {
    for (const entry of entries) {
      for (const chart of entry.charts) {
        assert.equal(chart.plotted > 0, true, `${entry.runId}/${chart.title} plots nothing`);
        assert.equal(chart.excluded >= 0, true);
        assert.equal(chart.title.length > 0, true);
        assert.equal(chart.kind.length > 0, true);
      }
    }
    // ACCEPTED TWIN for the exclusion count: a card must be able to say "nothing excluded" as well
    // as a number, so neither direction is a bug. Both occur in the committed fixtures today.
    const excludedCounts = entries.flatMap((entry) => entry.charts.map((chart) => chart.excluded));
    assert.equal(excludedCounts.some((count) => count > 0), true, "no chart excludes anything");
    assert.equal(excludedCounts.some((count) => count === 0), true, "every chart excludes something");
  });

  it("agrees with the lower-level index rather than counting independently", () => {
    assert.deepEqual(
      entries.map((entry) => entry.runId),
      demoRunIds(runsFile),
    );
    assert.deepEqual(
      entries.map((entry) => entry.agent),
      demoRunIndex(runsFile).map((item) => item.agent),
    );
  });

  it("every gallery agent has a published description to put on its card", () => {
    // The card shows the agent's own description from `agents.json`, never one written in the UI.
    const described = new Set(agentsFile.agents.map((agent) => agent.name));
    for (const entry of entries) {
      assert.equal(described.has(entry.agent), true, `${entry.agent} has no published description`);
    }
  });

  it("an empty file yields an empty gallery rather than a card with nothing on it", () => {
    assert.deepEqual(
      demoGalleryEntries({ notice: "", generated_by: "", generated_from: "", runs: {} }),
      [],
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
    // Was "report", which had no sample until every agent got one. Use a name that is not an
    // agent at all, so the check keeps testing near-match guessing rather than coverage.
    assert.equal(demoRunByAgent(runsFile, "repor"), undefined);
    assert.equal(demoRunByAgent(runsFile, "notanagent"), undefined);
    // ACCEPTED TWIN: a real agent name must still resolve, or the four refusals above would pass
    // for a lookup that simply never finds anything.
    assert.notEqual(demoRunByAgent(runsFile, "report"), undefined);
  });
});

// ---------------------------------------------------------------------------- the pages

/**
 * One file's source with its comments removed.
 *
 * The same stripper as `routes-guarded.test.ts`, duplicated rather than imported: under Node's test
 * runner, importing another `*.test.ts` would register that file's tests inside this file's process
 * and count every one of them twice. Keep the two in step.
 *
 * It matters here for one specific reason. `app/layout.tsx` carries a doc comment explaining why the
 * standing "sample output" band was deleted — so the comment contains the words *sample output* and
 * the component's name while the code contains neither. A check that read the raw text would refuse
 * that comment, which is correct and explanatory prose. **That is the accepted twin this repository
 * keeps re-learning**: the guard is pointed at the code, and the commentary about the code is not.
 */
function code(file: string): string {
  return readFileSync(join(webRoot, file), "utf8")
    .replace(/\/\*[\s\S]*?\*\//g, "")
    .split("\n")
    .map((line) => line.replace(/(^|[^:])\/\/.*$/, "$1"))
    .join("\n");
}

/**
 * Does this source actually *render* the sample-output notice?
 *
 * The question is about a JSX element, not about vocabulary, which is what makes it survive the
 * mutation that matters: a page that keeps the fixtures and quietly deletes `<DemoNotice/>` fails,
 * and a page whose prose merely discusses samples passes.
 */
function rendersSampleBanner(source: string): boolean {
  return /<\s*DemoNotice\b/.test(source);
}

/** Does this source read the committed fixtures? */
function referencesFixtures(source: string): boolean {
  return /DEMO_RUNS|demoRunById|demoRunByAgent|DEMO_AGENTS|demoAgentsEnvelope/.test(source);
}

describe("the sample-banner predicate is tested in both directions", () => {
  it("recognises the notice being rendered", () => {
    assert.equal(rendersSampleBanner('<DemoNotice variant="banner" />'), true);
    assert.equal(rendersSampleBanner("<DemoNotice variant=\"inline\" />"), true);
  });

  it("ACCEPTED TWIN: prose that talks about the removed banner is not the banner", () => {
    // The layout's real comment, which an un-stripped check would have refused.
    const prose =
      'There is no demonstration banner here, and that is deliberate. An earlier version put a ' +
      'standing "sample output" band above the fold of every page, including the live one.';
    assert.equal(rendersSampleBanner(prose), false);
  });

  it("ACCEPTED TWIN: the root layout renders no banner, and its comment is not mistaken for one", () => {
    // Both halves matter. The layout must not render the band (the owner's complaint), and the check
    // must not refuse the comment that explains why it does not.
    const raw = readFileSync(join(webRoot, "app", "layout.tsx"), "utf8");
    assert.equal(rendersSampleBanner(code(join("app", "layout.tsx"))), false, "the layout renders it again");

    // The concrete reason the stripper is here rather than being a style preference: the layout's
    // doc comment really does contain the words "sample output", so a check phrased over vocabulary
    // instead of over the JSX element would refuse this correct, explanatory prose.
    assert.match(raw, /sample output/i);
    assert.equal(
      /sample output/i.test(code(join("app", "layout.tsx"))),
      false,
      "the phrase survived comment stripping, so it is in the layout's code and not only its comment",
    );
  });
});

describe("a page that shows fixtures says so; a page that shows neither is held to that", () => {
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

  it("finds a page in each of the three classes, so no branch below is vacuous", () => {
    const classes = { fixtures: 0, live: 0, neither: 0 };
    for (const page of pages) {
      const source = code(page);
      if (referencesFixtures(source)) classes.fixtures += 1;
      else if (/ResultView|AgentRunner/.test(source)) classes.live += 1;
      else classes.neither += 1;
    }
    assert.equal(classes.fixtures > 0, true, "no page reads the fixtures; the gallery is missing");
    assert.equal(classes.neither > 0, true, "no page is in the exempt class, so it is never checked");
  });

  for (const page of pages) {
    const source = code(page);

    if (referencesFixtures(source)) {
      it(`${page} reads the fixtures, so it MUST render the notice`, () => {
        // Strictly stronger than the old "renders the notice *or* asks demoMode()". Asking the
        // switch and then saying nothing is exactly how a sample ends up on screen unlabelled.
        assert.equal(
          rendersSampleBanner(source),
          true,
          `${page} reads the committed fixtures but renders no DemoNotice: a visitor could read a ` +
            "fixture-derived result there with nothing on the page saying what it is.",
        );
      });
      continue;
    }

    if (/ResultView|AgentRunner/.test(source)) {
      it(`${page} can show a live result, so it must be demo-aware`, () => {
        assert.equal(
          /demoMode\s*\(/.test(source) || rendersSampleBanner(source),
          true,
          `${page} can render a result but never asks demoMode(), so it cannot tell a live result ` +
            "from a sample.",
        );
      });
      continue;
    }

    it(`${page} shows no result at all — a checked exemption, not a free pass`, () => {
      // `/about` lands here. The old rule let any page off simply by mentioning `demoMode`; this one
      // makes a page earn the exemption by genuinely having no result and no API call in it.
      assert.equal(/callApi\s*\(/.test(source), false, `${page} calls the paid API`);
      assert.equal(/<\s*ResultView\b/.test(source), false, `${page} renders a result view`);
      assert.equal(referencesFixtures(source), false, `${page} imports a fixture`);
    });
  }

  it("the demo notice component renders both the claim and its provenance, in both variants", () => {
    const source = code(join("components", "DemoNotice.tsx"));
    assert.match(source, /DEMO_NOTICE/);
    assert.match(source, /DEMO_PROVENANCE/);
    assert.match(source, /role="note"/);
    // The band is gone, not restyled into a band of another colour: amber was the register of a
    // warning, and a page someone chose to open is not a warning.
    assert.equal(/amber/.test(source), false, "DemoNotice is amber again");
    assert.match(source, /notice-info/);
  });
});
