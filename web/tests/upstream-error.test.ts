/**
 * Review finding 10: `lib/server-api.ts` echoed up to 600 characters of a non-JSON upstream body
 * into the page. If `API_BASE_URL` ever pointed at something that reflects the request, that echo
 * could have carried this UI's own `Authorization: Bearer <key>` header back to the browser.
 *
 * These tests use a fetch stub that behaves exactly like such a reflector and assert the key never
 * appears in what the UI produces — paired, as always, with accepted twins proving the error
 * messages a real API sends still arrive intact.
 */

import assert from "node:assert/strict";
import { afterEach, beforeEach, describe, it } from "node:test";

import { callApi, oneLine } from "../lib/server-api.ts";
import { MAX_CALL_TIMEOUT_MS, RUN_PROXY_TIMEOUT_MS, clampTimeout } from "../lib/limits.ts";

const KEY = "not-a-real-key-only-a-test-fixture-0123456789";

const originalFetch = globalThis.fetch;
const originalError = console.error;
let logged: string[] = [];

beforeEach(() => {
  process.env["API_BASE_URL"] = "http://127.0.0.1:9/reflector";
  process.env["BIOAGENTS_API_KEY"] = KEY;
  logged = [];
  console.error = (...parts: unknown[]) => {
    logged.push(parts.map(String).join(" "));
  };
});

afterEach(() => {
  globalThis.fetch = originalFetch;
  console.error = originalError;
  delete process.env["API_BASE_URL"];
  delete process.env["BIOAGENTS_API_KEY"];
});

/** Replace `fetch` with one that answers every request the same way. */
function stubFetch(make: (input: RequestInfo | URL, init?: RequestInit) => Response): void {
  globalThis.fetch = (async (input: RequestInfo | URL, init?: RequestInit) =>
    make(input, init)) as typeof fetch;
}

/** A reflector: it writes the request's own headers into its reply, as httpbin-style services do. */
function reflectingFetch(status: number, contentType: string): void {
  stubFetch((_input, init) => {
    const headers = new Headers(init?.headers);
    const reflected = [...headers.entries()].map(([name, value]) => `${name}: ${value}`).join("\n");
    return new Response(`Upstream error. Your request was:\n${reflected}\n`, {
      status,
      headers: { "Content-Type": contentType },
    });
  });
}

describe("the upstream body is never echoed (finding 10)", () => {
  it("a reflected plain-text body does not put the API key on the page", async () => {
    reflectingFetch(502, "text/plain");
    const result = await callApi({ method: "GET", path: "/v1/agents", timeoutMs: 5_000 });

    assert.equal(result.ok, false);
    if (result.ok) return;
    assert.equal(result.error.message.includes(KEY), false, "the key must not be in the message");
    assert.equal(/Bearer/i.test(result.error.message), false, "no Authorization header in the message");
    assert.equal(result.error.message.includes("Your request was"), false, "no upstream text at all");
    assert.match(result.error.message, /Reference [0-9a-f]{12}/);
    assert.equal(result.error.status, 502);
  });

  it("a reflected HTML body is not echoed either", async () => {
    reflectingFetch(500, "text/html");
    const result = await callApi({ method: "GET", path: "/v1/agents", timeoutMs: 5_000 });
    assert.equal(result.ok, false);
    if (result.ok) return;
    assert.equal(result.error.message.includes(KEY), false);
    assert.match(result.error.message, /Reference [0-9a-f]{12}/);
  });

  it("a reflected body that happens to be JSON, but not a problem detail, is not echoed", async () => {
    stubFetch((_input, init) => {
      const headers = new Headers(init?.headers);
      return Response.json(
        { headers: Object.fromEntries(headers.entries()), url: "http://reflector/" },
        { status: 500 },
      );
    });
    const result = await callApi({ method: "GET", path: "/v1/agents", timeoutMs: 5_000 });
    assert.equal(result.ok, false);
    if (result.ok) return;
    assert.equal(result.error.message.includes(KEY), false);
    assert.match(result.error.message, /Reference [0-9a-f]{12}/);
  });

  it("the correlation id in the message is the one in the server log, and the log carries no body", async () => {
    reflectingFetch(502, "text/plain");
    const result = await callApi({ method: "GET", path: "/v1/agents", timeoutMs: 5_000 });
    assert.equal(result.ok, false);
    if (result.ok) return;

    const inMessage = /Reference ([0-9a-f]{12})/.exec(result.error.message);
    assert.notEqual(inMessage, null, "the message must name a reference");
    const log = logged.join("\n");
    assert.equal(log.includes(inMessage?.[1] ?? "never"), true, "the same id must be in the log");
    assert.equal(log.includes(KEY), false, "the key must not be logged");
    assert.equal(log.includes("Your request was"), false, "the body must not be logged");
  });

  it("every refusal gets its own correlation id", async () => {
    reflectingFetch(502, "text/plain");
    const first = await callApi({ method: "GET", path: "/v1/agents", timeoutMs: 5_000 });
    const second = await callApi({ method: "GET", path: "/v1/agents", timeoutMs: 5_000 });
    assert.equal(first.ok, false);
    assert.equal(second.ok, false);
    if (first.ok || second.ok) return;
    assert.notEqual(first.error.message, second.error.message);
  });

  it("ACCEPTED TWIN: a real problem detail from the Python API is shown as written", async () => {
    stubFetch(() =>
      Response.json(
        {
          type: "about:blank",
          title: "Unauthorized",
          status: 401,
          detail: "the Authorization header must be 'Bearer <key>'",
        },
        { status: 401 },
      ),
    );
    const result = await callApi({ method: "GET", path: "/v1/agents", timeoutMs: 5_000 });
    assert.equal(result.ok, false);
    if (result.ok) return;
    assert.equal(result.error.message, "the Authorization header must be 'Bearer <key>'");
    assert.equal(result.error.status, 401);
    assert.equal(result.error.problem?.title, "Unauthorized");
    // Note the message legitimately contains the word "Authorization": the guard is about echoing a
    // body, not about banning a word. A sentence with the same letters must still get through.
  });

  it("ACCEPTED TWIN: a problem detail with only a title still reads as that title", async () => {
    stubFetch(() => Response.json({ title: "Rate limit exceeded", status: 429 }, { status: 429 }));
    const result = await callApi({ method: "GET", path: "/v1/agents", timeoutMs: 5_000 });
    assert.equal(result.ok, false);
    if (result.ok) return;
    assert.equal(result.error.message, "Rate limit exceeded");
  });

  it("drops problem-detail fields this UI does not know, keeps the ones it does", async () => {
    stubFetch(() =>
      Response.json(
        {
          type: "about:blank",
          title: "Bad request",
          status: 400,
          detail: "gene must be an HGNC symbol",
          instance: "/v1/agents/ask/run",
          echoed_authorization: `Bearer ${KEY}`,
        },
        { status: 400 },
      ),
    );
    const result = await callApi({ method: "POST", path: "/v1/agents/ask/run", body: {}, timeoutMs: 5_000 });
    assert.equal(result.ok, false);
    if (result.ok) return;
    assert.equal(result.error.problem?.["echoed_authorization"], undefined);
    assert.equal(JSON.stringify(result.error).includes(KEY), false);
    // ACCEPTED TWIN, same assertion: the four fields the UI does render survive.
    assert.equal(result.error.problem?.detail, "gene must be an HGNC symbol");
    assert.equal(result.error.problem?.title, "Bad request");
    assert.equal(result.error.problem?.type, "about:blank");
    assert.equal(result.error.problem?.instance, "/v1/agents/ask/run");
  });

  it("ACCEPTED TWIN: a successful envelope passes straight through", async () => {
    stubFetch(() =>
      Response.json({ api_version: "1", status: "ok", result: { agents: [] } }, { status: 200 }),
    );
    const result = await callApi({ method: "GET", path: "/v1/agents", timeoutMs: 5_000 });
    assert.equal(result.ok, true);
    if (!result.ok) return;
    assert.equal(result.envelope.api_version, "1");
  });
});

describe("oneLine", () => {
  it("collapses whitespace and cuts an over-long detail", () => {
    const long = "x".repeat(900);
    const cut = oneLine(long);
    assert.equal(cut.length, 503);
    assert.match(cut, /\.\.\.$/);
    assert.equal(oneLine("a\n\n  b\tc"), "a b c");
  });

  it("ACCEPTED TWIN: a normal one-sentence detail is returned unchanged", () => {
    const detail = "gene must be an HGNC symbol, for example APOE";
    assert.equal(oneLine(detail), detail);
  });
});

describe("clampTimeout: the hard ceiling on one request (job 3)", () => {
  it("clamps a timeout longer than the maximum", () => {
    assert.equal(clampTimeout(60 * 60 * 1000), MAX_CALL_TIMEOUT_MS);
    assert.equal(clampTimeout(Number.POSITIVE_INFINITY), MAX_CALL_TIMEOUT_MS);
    assert.equal(clampTimeout(Number.NaN), MAX_CALL_TIMEOUT_MS);
  });

  it("raises a nonsensically small timeout to one second", () => {
    assert.equal(clampTimeout(0), 1_000);
    assert.equal(clampTimeout(-5), 1_000);
  });

  it("ACCEPTED TWIN: the run proxy's own 280 s is passed through untouched", () => {
    assert.equal(clampTimeout(RUN_PROXY_TIMEOUT_MS), RUN_PROXY_TIMEOUT_MS);
    assert.equal(clampTimeout(20_000), 20_000);
    assert.equal(clampTimeout(30_000), 30_000);
  });

  it("the ceilings are ordered so our own message always wins", () => {
    assert.equal(RUN_PROXY_TIMEOUT_MS < MAX_CALL_TIMEOUT_MS, true);
  });
});

describe("callApi aborts when its deadline passes", () => {
  it("a request the upstream never answers ends in a timeout message, not a hang", async () => {
    globalThis.fetch = ((_input: RequestInfo | URL, init?: RequestInit) =>
      new Promise((_resolve, reject) => {
        const fail = () => reject(new DOMException("aborted", "AbortError"));
        if (init?.signal?.aborted) fail();
        else init?.signal?.addEventListener("abort", fail, { once: true });
      })) as typeof fetch;

    const started = Date.now();
    const result = await callApi({ method: "GET", path: "/v1/agents", timeoutMs: 1_000 });
    const elapsed = Date.now() - started;

    assert.equal(result.ok, false);
    if (result.ok) return;
    assert.match(result.error.message, /did not answer within 1 s/);
    assert.equal(elapsed < 5_000, true, `the call must end on its own; took ${elapsed} ms`);
  });
});
