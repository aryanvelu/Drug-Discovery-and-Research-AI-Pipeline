/**
 * What the browser calls. Every function here talks to this app's own `/api/*` route handlers,
 * which attach the key server-side; the browser never sees a credential and never learns the
 * Python service's hostname unless the deployment chose to make it public.
 */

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
 * Submit one agent run and come back with its id.
 *
 * This no longer waits for the answer, and that is the whole change: the route handler asks the
 * agent API for `wait=false`, which replies as soon as the run row exists and leaves the run going
 * on its own machine. The envelope's `status` is `accepted` and its `run_id` is what everything
 * afterwards is keyed on — progress from `runEventsPath(runId)`, the report from `fetchRun(runId)`.
 *
 * So there is no deadline here and no clock racing a gateway. A submission takes about a second; if
 * the network drops during it, `request` reports that, and nothing has been started to lose track of.
 *
 * In demo mode the route answers with the whole recorded sample instead, whose `status` is the
 * sample's own — which is exactly how a caller tells the two apart.
 */
export function runAgent(
  agent: string,
  body: Record<string, unknown>,
  signal?: AbortSignal,
): Promise<ProxyResult> {
  return request(`/api/agents/${encodeURIComponent(agent)}/run`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
    ...(signal ? { signal } : {}),
  });
}

/** The status an envelope carries when the run was submitted and is still going. */
export const ACCEPTED_STATUS = "accepted";

/** The run id a submission reported, or an empty string when the envelope named none. */
export function submittedRunId(envelope: ApiEnvelope): string {
  return typeof envelope.run_id === "string" ? envelope.run_id : "";
}

/**
 * Where this app serves one run's progress. An `EventSource` is pointed at it and reconnects by
 * itself, resending `Last-Event-ID`, so a run longer than one connection is followed across several.
 */
export function runEventsPath(runId: string): string {
  return `/api/runs/${encodeURIComponent(runId)}/events`;
}

export function fetchRun(runId: string, signal?: AbortSignal): Promise<ProxyResult> {
  return request(
    `/api/runs/${encodeURIComponent(runId)}`,
    signal ? { method: "GET", signal } : { method: "GET" },
  );
}
