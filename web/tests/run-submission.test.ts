/**
 * Submitting a run returns an id, not an answer.
 *
 * `runAgent` used to race a clock: it held one `fetch` open for up to five minutes and, when that
 * went quiet, had to guess out loud whether the run was alive. It no longer waits for the answer at
 * all — the route handler asks the agent API for `wait=false`, comes back with the run id in about a
 * second, and the progress and the report are fetched afterwards by id. These tests pin what the
 * browser does with the two answers a submission can give, and the accepted twins keep demo mode's
 * whole-sample reply from being mistaken for a submission.
 */

import assert from "node:assert/strict";
import { afterEach, describe, it } from "node:test";

import {
  ACCEPTED_STATUS,
  runAgent,
  runEventsPath,
  submittedRunId,
} from "../lib/client-api.ts";
import { streamApi } from "../lib/server-api.ts";
import type { ApiEnvelope } from "../lib/types.ts";

const originalFetch = globalThis.fetch;

afterEach(() => {
  globalThis.fetch = originalFetch;
});

/** Remember what the browser asked for, and answer with a fixed body. */
function answerWith(body: unknown, status = 200): { calls: string[] } {
  const calls: string[] = [];
  globalThis.fetch = ((input: RequestInfo | URL) => {
    calls.push(String(input));
    return Promise.resolve(Response.json(body, { status }));
  }) as typeof fetch;
  return { calls };
}

describe("runAgent submits and reports the run id", () => {
  it("an accepted submission comes back as accepted, with the id everything else is keyed on", async () => {
    const seen = answerWith({
      api_version: "1",
      status: "accepted",
      run_id: "0d3b0a7e-0000-4000-8000-00000000abcd",
      result: { run_path: "/v1/runs/0d3b0a7e-0000-4000-8000-00000000abcd" },
    });

    const result = await runAgent("report", { question: "x" });
    assert.equal(result.ok, true);
    if (!result.ok) return;
    assert.equal(result.envelope.status, ACCEPTED_STATUS);
    assert.equal(submittedRunId(result.envelope), "0d3b0a7e-0000-4000-8000-00000000abcd");
    assert.deepEqual(seen.calls, ["/api/agents/report/run"]);
  });

  it("the submission is not held open waiting for an answer", async () => {
    answerWith({ api_version: "1", status: "accepted", run_id: "run-7" });
    const started = Date.now();
    const result = await runAgent("report", { question: "x" });
    assert.equal(result.ok, true);
    assert.equal(Date.now() - started < 2_000, true, "a submission must answer at once");
  });

  it("ACCEPTED TWIN: a finished answer (demo mode) is not an accepted submission", async () => {
    answerWith({ api_version: "1", status: "ok", result: { claims: [] }, run_id: "sample-1" });
    const result = await runAgent("targets", {});
    assert.equal(result.ok, true);
    if (!result.ok) return;
    assert.notEqual(result.envelope.status, ACCEPTED_STATUS);
  });

  it("ACCEPTED TWIN: an error the route handler reports still reads as that error", async () => {
    answerWith(
      { error: { message: "agent 'report' is not configured in this deployment", status: 503 } },
      503,
    );
    const result = await runAgent("report", {});
    assert.equal(result.ok, false);
    if (result.ok) return;
    assert.equal(result.error.message, "agent 'report' is not configured in this deployment");
    assert.equal(result.error.status, 503);
  });

  it("the caller's own cancel is reported as a cancel", async () => {
    globalThis.fetch = ((_input: RequestInfo | URL, init?: RequestInit) =>
      new Promise((_resolve, reject) => {
        const fail = () => reject(new DOMException("aborted", "AbortError"));
        if (init?.signal?.aborted) fail();
        else init?.signal?.addEventListener("abort", fail, { once: true });
      })) as typeof fetch;

    const controller = new AbortController();
    setTimeout(() => controller.abort(), 20);
    const result = await runAgent("report", {}, controller.signal);
    assert.equal(result.ok, false);
    if (result.ok) return;
    assert.equal(result.error.message, "Cancelled.");
  });

  it("a network failure during submission is an error, not a run left in limbo", async () => {
    globalThis.fetch = (() => Promise.reject(new Error("offline"))) as typeof fetch;
    const result = await runAgent("report", {});
    assert.equal(result.ok, false);
  });
});

describe("where the run is followed and read afterwards", () => {
  it("the progress path is this app's own route for that run id", () => {
    assert.equal(runEventsPath("run-7"), "/api/runs/run-7/events");
  });

  it("a run id with characters a URL cares about is encoded, not pasted in", () => {
    assert.equal(runEventsPath("a/b?c"), "/api/runs/a%2Fb%3Fc/events");
  });

  it("an envelope with no run id reports an empty string rather than inventing one", () => {
    const envelope = { api_version: "1", status: "accepted" } as ApiEnvelope;
    assert.equal(submittedRunId(envelope), "");
  });
});

describe("leaving the page closes the stream instead of leaving it to be polled for", () => {
  it("the browser's own signal is handed to the upstream fetch", async () => {
    process.env["API_BASE_URL"] = "http://127.0.0.1:9/agent-api";
    process.env["BIOAGENTS_API_KEY"] = "not-a-real-key-only-a-test-fixture-0123456789";
    const seen: (AbortSignal | undefined | null)[] = [];
    globalThis.fetch = ((_input: RequestInfo | URL, init?: RequestInit) => {
      seen.push(init?.signal);
      return Promise.resolve(new Response("event: done\ndata: {}\n\n", { status: 200 }));
    }) as typeof fetch;

    const controller = new AbortController();
    const opened = await streamApi({ path: "/v1/runs/r1/events", signal: controller.signal });
    assert.equal(opened.ok, true);
    assert.equal(seen[0], controller.signal);

    delete process.env["API_BASE_URL"];
    delete process.env["BIOAGENTS_API_KEY"];
  });

  it("ACCEPTED TWIN: a stream opened without one is still opened, not refused", async () => {
    process.env["API_BASE_URL"] = "http://127.0.0.1:9/agent-api";
    process.env["BIOAGENTS_API_KEY"] = "not-a-real-key-only-a-test-fixture-0123456789";
    globalThis.fetch = (() =>
      Promise.resolve(new Response("event: done\ndata: {}\n\n", { status: 200 }))) as typeof fetch;

    const opened = await streamApi({ path: "/v1/runs/r1/events" });
    assert.equal(opened.ok, true);

    delete process.env["API_BASE_URL"];
    delete process.env["BIOAGENTS_API_KEY"];
  });
});
