/**
 * Job 3: a run thread must have a hard upper bound on its lifetime.
 *
 * `fetch` has no timeout. Before this, a run whose connection stopped answering left the page on
 * "Running…" with a clock that climbed until the tab was closed: no result, no error, no end. These
 * tests drive `runAgent` against a `fetch` that never answers and assert the thread ends anyway —
 * with the accepted twins proving a normal run, and a person's own cancel, are not caught by it.
 */

import assert from "node:assert/strict";
import { afterEach, describe, it } from "node:test";

import { runAgent } from "../lib/client-api.ts";
import { MAX_CALL_TIMEOUT_MS, RUN_DEADLINE_MS, RUN_PROXY_TIMEOUT_MS } from "../lib/limits.ts";

const originalFetch = globalThis.fetch;

afterEach(() => {
  globalThis.fetch = originalFetch;
});

/** A `fetch` that never answers, but does honour an abort. */
function hangingFetch(): void {
  globalThis.fetch = ((_input: RequestInfo | URL, init?: RequestInit) =>
    new Promise((_resolve, reject) => {
      const fail = () => reject(new DOMException("aborted", "AbortError"));
      // A real `fetch` rejects straight away on a signal that is already aborted; the stub must too,
      // or a test that cancels before the call would wait forever on a promise nothing settles.
      if (init?.signal?.aborted) fail();
      else init?.signal?.addEventListener("abort", fail, { once: true });
    })) as typeof fetch;
}

describe("runAgent has a hard deadline", () => {
  it("a run nobody answers ends by itself, with a message that is not a result", async () => {
    hangingFetch();
    const started = Date.now();
    const result = await runAgent("report", { question: "x" }, undefined, 120);
    const elapsed = Date.now() - started;

    assert.equal(result.ok, false);
    if (result.ok) return;
    assert.match(result.error.message, /given up on after/);
    assert.match(result.error.message, /permalink/);
    assert.match(result.error.message, /Nothing shown here is a result/);
    assert.equal(elapsed < 5_000, true, `the run thread must end on its own; took ${elapsed} ms`);
  });

  it("the deadline message names the seconds, so the bound is visible to the person", async () => {
    hangingFetch();
    const result = await runAgent("report", {}, undefined, 2_000);
    assert.equal(result.ok, false);
    if (result.ok) return;
    assert.match(result.error.message, /after 2 seconds/);
  });

  it("the caller's own cancel is reported as a cancel, not as the deadline", async () => {
    hangingFetch();
    const controller = new AbortController();
    setTimeout(() => controller.abort(), 50);
    const result = await runAgent("report", {}, controller.signal, 60_000);
    assert.equal(result.ok, false);
    if (result.ok) return;
    assert.equal(result.error.message, "Cancelled.");
  });

  it("a signal that is already aborted ends the run immediately", async () => {
    hangingFetch();
    const controller = new AbortController();
    controller.abort();
    const result = await runAgent("report", {}, controller.signal, 60_000);
    assert.equal(result.ok, false);
    if (result.ok) return;
    assert.equal(result.error.message, "Cancelled.");
  });

  it("ACCEPTED TWIN: a run that answers in time returns its envelope, deadline untouched", async () => {
    globalThis.fetch = (async () =>
      Response.json(
        { api_version: "1", status: "ok", result: { claims: [] }, run_id: "run-7" },
        { status: 200 },
      )) as typeof fetch;

    const result = await runAgent("report", { question: "x" }, undefined, 60_000);
    assert.equal(result.ok, true);
    if (!result.ok) return;
    assert.equal(result.envelope.run_id, "run-7");
  });

  it("ACCEPTED TWIN: a slow-but-finishing run is not cut off by its own deadline", async () => {
    globalThis.fetch = ((_input: RequestInfo | URL) =>
      new Promise((resolve) => {
        setTimeout(
          () =>
            resolve(
              Response.json({ api_version: "1", status: "ok", result: {}, run_id: "slow" }, { status: 200 }),
            ),
          200,
        );
      })) as typeof fetch;

    const result = await runAgent("report", {}, undefined, 5_000);
    assert.equal(result.ok, true);
    if (!result.ok) return;
    assert.equal(result.envelope.run_id, "slow");
  });

  it("ACCEPTED TWIN: an error the route handler reports still reads as that error", async () => {
    globalThis.fetch = (async () =>
      Response.json(
        { error: { message: "agent 'report' is not configured in this deployment", status: 503 } },
        { status: 503 },
      )) as typeof fetch;

    const result = await runAgent("report", {}, undefined, 60_000);
    assert.equal(result.ok, false);
    if (result.ok) return;
    assert.equal(result.error.message, "agent 'report' is not configured in this deployment");
    assert.equal(result.error.status, 503);
  });

  it("the three ceilings are ordered: proxy < call cap <= browser deadline", () => {
    assert.equal(RUN_PROXY_TIMEOUT_MS < MAX_CALL_TIMEOUT_MS, true);
    assert.equal(MAX_CALL_TIMEOUT_MS <= RUN_DEADLINE_MS, true);
  });
});
