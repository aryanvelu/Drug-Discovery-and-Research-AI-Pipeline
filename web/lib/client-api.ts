/**
 * What the browser calls. Every function here talks to this app's own `/api/*` route handlers,
 * which attach the key server-side; the browser never sees a credential and never learns the
 * Python service's hostname unless the deployment chose to make it public.
 */

import { RUN_DEADLINE_MS } from "./limits";
import { isApiEnvelope, isRecord, type ApiEnvelope, type ProxyResult, type UiError } from "./types";

function unknownError(status: number): UiError {
  return {
    message:
      status === 0
        ? "The request to this site's own API route failed. Check the network connection."
        : `This site's API route answered ${status} with a body that could not be read.`,
    status,
  };
}

/** Narrow the `{error: UiError}` body our routes send on failure. */
function readUiError(body: unknown, status: number): UiError {
  if (isRecord(body) && isRecord(body["error"]) && typeof body["error"]["message"] === "string") {
    const raw = body["error"];
    const error: UiError = {
      message: raw["message"] as string,
      status: typeof raw["status"] === "number" ? raw["status"] : status,
    };
    if (isRecord(raw["problem"])) error.problem = raw["problem"];
    return error;
  }
  return unknownError(status);
}

async function request<TResult>(
  path: string,
  init: RequestInit,
): Promise<ProxyResult<TResult>> {
  let response: Response;
  try {
    response = await fetch(path, { ...init, cache: "no-store" });
  } catch (cause) {
    if (cause instanceof Error && cause.name === "AbortError") {
      return { ok: false, error: { message: "Cancelled.", status: 0 } };
    }
    return { ok: false, error: unknownError(0) };
  }

  let body: unknown = undefined;
  try {
    body = await response.json();
  } catch {
    return { ok: false, error: unknownError(response.status) };
  }

  if (!response.ok) return { ok: false, error: readUiError(body, response.status) };
  if (!isApiEnvelope(body)) return { ok: false, error: unknownError(response.status) };
  return { ok: true, envelope: body as ApiEnvelope<TResult> };
}

export function fetchAgents(signal?: AbortSignal): Promise<ProxyResult> {
  return request("/api/agents", signal ? { method: "GET", signal } : { method: "GET" });
}

/**
 * Start one agent run, with a **hard ceiling on how long this run thread may live**.
 *
 * `fetch` has no timeout of its own. Without the deadline below, a connection the platform stopped
 * answering — a function cut off mid-run, a dropped network, a proxy holding the socket open — left
 * the page showing "Running…" and a clock that climbed for as long as the tab stayed open. There was
 * no path from that state back to a message, and the person watching could not tell a four-minute run
 * from a dead one.
 *
 * Now the run thread always ends: either the route handler answers, or `RUN_DEADLINE_MS` passes and
 * this returns a definite failure that points at the permalink, because the server may well have
 * finished the run that the browser gave up on. `deadlineMs` is a parameter so the tests can prove
 * this without waiting five minutes.
 *
 * A caller's own `signal` (the "Stop waiting" button) is separate and still wins immediately.
 */
export async function runAgent(
  agent: string,
  body: Record<string, unknown>,
  signal?: AbortSignal,
  deadlineMs: number = RUN_DEADLINE_MS,
): Promise<ProxyResult> {
  const deadline = new AbortController();
  let expired = false;

  const stop = () => deadline.abort();
  const timer = setTimeout(() => {
    expired = true;
    deadline.abort();
  }, deadlineMs);
  if (signal?.aborted) deadline.abort();
  else signal?.addEventListener("abort", stop, { once: true });

  try {
    const result = await request(`/api/agents/${encodeURIComponent(agent)}/run`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
      signal: deadline.signal,
    });
    // The caller's own cancel keeps its own answer; only the deadline is reported as a deadline.
    if (expired && !signal?.aborted) {
      return {
        ok: false,
        error: {
          message:
            `This run was given up on after ${Math.round(deadlineMs / 1000)} seconds, which is past ` +
            "the longest a run should take. The server may have finished it anyway: if a run id was " +
            "issued, open its permalink to check. Nothing shown here is a result.",
          status: 0,
        },
      };
    }
    return result;
  } finally {
    clearTimeout(timer);
    signal?.removeEventListener("abort", stop);
  }
}

export function fetchRun(runId: string, signal?: AbortSignal): Promise<ProxyResult> {
  return request(
    `/api/runs/${encodeURIComponent(runId)}`,
    signal ? { method: "GET", signal } : { method: "GET" },
  );
}
