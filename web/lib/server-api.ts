/**
 * The only place the API key is read, and the only place that talks to the Python service.
 *
 * This module must never be imported from a Client Component. The guard below makes a mistake loud
 * instead of silent: if this code is ever bundled for the browser, the first call throws rather
 * than shipping a key. (A `NEXT_PUBLIC_`-prefixed key would be inlined into JavaScript served to
 * every visitor, which is why the key is deliberately *not* prefixed.)
 *
 * Two credentials travel on a signed-in request, answering two questions. The machine key in
 * `Authorization` says the request came from this deployment; the Clerk session token in
 * `X-Bioagents-User-Token` says which researcher is behind it. The key authorises the spend, the
 * token attributes it.
 */

import {
  isApiEnvelope,
  isProblemDetail,
  type ApiEnvelope,
  type ProblemDetail,
  type ProxyResult,
  type UiError,
} from "./types";

/** A `detail` is one sentence. Mirrors `MAX_DETAIL_CHARS` in `src/bioagents/api/app.py`. */
const MAX_DETAIL_CHARS = 500;

/**
 * The longest any single request through this module may wait.
 *
 * No request here holds a run open any more: submitting one answers with a run id in about a second,
 * reading one back is a row lookup, and progress arrives on its own connection. A minute is therefore
 * far beyond anything legitimate and exists only so that `fetch`, which has no timeout of its own,
 * cannot wait forever on a service that stopped answering.
 */
export const MAX_CALL_TIMEOUT_MS = 60_000;

/** Clamp a requested timeout into `[1 s, MAX_CALL_TIMEOUT_MS]`. A non-finite value becomes the cap. */
export function clampTimeout(requestedMs: number, maxMs: number = MAX_CALL_TIMEOUT_MS): number {
  if (!Number.isFinite(requestedMs)) return maxMs;
  return Math.min(Math.max(Math.trunc(requestedMs), 1_000), maxMs);
}

function assertServer(): void {
  if (typeof window !== "undefined") {
    throw new Error(
      "lib/server-api.ts was loaded in the browser. It reads the API key and must stay server-side; " +
        "call the route handlers under /api instead.",
    );
  }
}

/** The service origin. The server-only override wins so a deployment can use a private hostname. */
export function apiBaseUrl(): string {
  const url = process.env["API_BASE_URL"] ?? process.env["NEXT_PUBLIC_API_BASE_URL"] ?? "";
  return url.replace(/\/+$/, "");
}

function apiKey(): string {
  return process.env["BIOAGENTS_API_KEY"] ?? "";
}

/** A missing configuration value, reported as a message a person can act on. */
function configError(): UiError | undefined {
  if (!apiBaseUrl()) {
    return {
      message:
        "The backend is not configured: NEXT_PUBLIC_API_BASE_URL is not set, so this UI does not " +
        "know where the agent API is. Set it in the deployment's environment variables. Nothing is " +
        "broken here — this deployment has simply never been pointed at a running service.",
      status: 0,
    };
  }
  if (!apiKey()) {
    return {
      message:
        "The backend is not configured: BIOAGENTS_API_KEY is not set on the server, so requests to " +
        "the agent API cannot be authorised. Set it as a server-side environment variable (never as " +
        "NEXT_PUBLIC_*).",
      status: 0,
    };
  }
  return undefined;
}

/**
 * One line of at most `limit` characters — the same backstop `_one_line` applies in
 * `src/bioagents/api/app.py`. A `detail` is one sentence; anything longer is a mistake, so it is cut
 * rather than pasted into the page.
 */
export function oneLine(detail: string, limit: number = MAX_DETAIL_CHARS): string {
  const collapsed = detail.split(/\s+/).filter((part) => part.length > 0).join(" ");
  return collapsed.length <= limit ? collapsed : `${collapsed.slice(0, limit)}...`;
}

/** A short id written into both the server log and the message, so the two can be joined later. */
function correlationId(): string {
  return crypto.randomUUID().replace(/-/g, "").slice(0, 12);
}

/**
 * The problem detail reduced to the RFC 9457 fields this UI knows, each cut to one line.
 *
 * Keys we do not recognise are dropped rather than rendered: `ErrorPanel` lists unknown scalar fields
 * as a definition list, which would otherwise put whatever an upstream invented straight on the page.
 */
function safeProblem(problem: ProblemDetail): ProblemDetail {
  const safe: ProblemDetail = {};
  for (const key of ["type", "title", "detail", "instance"] as const) {
    const value = problem[key];
    if (typeof value === "string" && value.trim().length > 0) safe[key] = oneLine(value.trim());
  }
  if (typeof problem["status"] === "number") safe.status = problem["status"];
  return safe;
}

/**
 * Read a failed `Response` as something safe to show a person.
 *
 * **The upstream body is never echoed.** It used to be: up to 600 characters of any non-JSON body
 * went straight into the message (review finding 10). If `API_BASE_URL` were ever pointed at
 * something that reflects the request — a debugging echo service, a misconfigured proxy, a host
 * someone else controls — that echo could have carried this UI's own `Authorization: Bearer <key>`
 * header back into the page, and from there into a screenshot or a bug report.
 *
 * So there are exactly two outcomes now:
 *
 *   * the body parses as the API's own problem detail — its `detail`/`title` is shown, cut to one
 *     line, with only the RFC 9457 fields kept;
 *   * anything else — a short fixed sentence plus a correlation id, with the status and the id (never
 *     the body) written to the server log.
 */
async function readError(response: Response, path: string): Promise<UiError> {
  let text = "";
  try {
    text = await response.text();
  } catch {
    text = "";
  }

  let problem: ProblemDetail | undefined;
  if (text) {
    try {
      const parsed: unknown = JSON.parse(text);
      if (isProblemDetail(parsed)) problem = parsed;
    } catch {
      // Not JSON, and that is the end of it: the text is not looked at again.
    }
  }

  if (problem) {
    const safe = safeProblem(problem);
    const detail = safe.detail ?? safe.title ?? "";
    if (detail.length > 0) {
      return { message: detail, status: response.status, problem: safe };
    }
  }

  const reference = correlationId();
  // Status, route and id only. The body is deliberately not logged either: a server log is read by
  // people and pasted into tickets.
  console.error(
    `[bioagents-ui] the agent API answered ${response.status} for ${path} with an unrecognised body ` +
      `(reference ${reference}); the body was discarded, not echoed.`,
  );
  return {
    message:
      `The agent API answered ${response.status}${response.statusText ? ` ${response.statusText}` : ""} ` +
      "with a body this UI does not recognise. Its contents are not shown here, on purpose. " +
      `Reference ${reference} identifies this response in the server log.`,
    status: response.status,
  };
}

/**
 * The header the Python API reads the signed-in person's Clerk session token from. It verifies that
 * token against Clerk's published signing keys, so the identity is Clerk's word rather than this
 * app's. Mirrors `USER_TOKEN_HEADER` in `src/bioagents/api/auth.py`.
 */
export const USER_TOKEN_HEADER = "X-Bioagents-User-Token";

interface CallOptions {
  method: "GET" | "POST";
  path: string;
  body?: unknown;
  /** Milliseconds. Agent runs are slow, so each caller sets its own. */
  timeoutMs: number;
  /**
   * The caller's Clerk session token, from `requireUser()`. Sent alongside the machine key so the run
   * is recorded against the person and metered against their own allowance rather than the UI's.
   * Omitted or null for a call with nobody signed in, which the API treats as the machine key alone.
   */
  userToken?: string | null;
}

/**
 * One authenticated request to the Python service, returning either its envelope or a readable
 * error. The `Authorization` header is attached here and nowhere else.
 */
export async function callApi<TResult = unknown>(
  options: CallOptions,
): Promise<ProxyResult<TResult>> {
  assertServer();

  const bad = configError();
  if (bad) return { ok: false, error: bad };

  // The hard upper bound on this request's lifetime. A caller cannot ask for longer than
  // `MAX_CALL_TIMEOUT_MS`, so there is no path through this module that waits indefinitely.
  const timeoutMs = clampTimeout(options.timeoutMs);
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeoutMs);

  try {
    const headers: Record<string, string> = {
      Authorization: `Bearer ${apiKey()}`,
      Accept: "application/json",
    };
    if (options.body !== undefined) headers["Content-Type"] = "application/json";
    if (options.userToken) headers[USER_TOKEN_HEADER] = options.userToken;

    const response = await fetch(`${apiBaseUrl()}${options.path}`, {
      method: options.method,
      headers,
      ...(options.body === undefined ? {} : { body: JSON.stringify(options.body) }),
      signal: controller.signal,
      cache: "no-store",
    });

    if (!response.ok) return { ok: false, error: await readError(response, options.path) };

    const parsed: unknown = await response.json();
    if (!isApiEnvelope(parsed)) {
      return {
        ok: false,
        error: {
          message:
            "The agent API replied with a body this UI does not recognise: no `api_version` and " +
            "`status` envelope. The API and the UI may be on different versions.",
          status: response.status,
        },
      };
    }
    return { ok: true, envelope: parsed as ApiEnvelope<TResult> };
  } catch (cause) {
    const aborted = cause instanceof Error && cause.name === "AbortError";
    return {
      ok: false,
      error: {
        message: aborted
          ? `The agent API did not answer within ${Math.round(timeoutMs / 1000)} s. The run ` +
            "may still be finishing on the server — if you have a run id, open its permalink to check."
          : "Could not reach the agent API. Check that the service is running and that " +
            "NEXT_PUBLIC_API_BASE_URL points at it.",
        status: 0,
      },
    };
  } finally {
    clearTimeout(timer);
  }
}

interface StreamOptions {
  /** The path on the Python service, e.g. `/v1/runs/<id>/events`. */
  path: string;
  /** The caller's Clerk session token, as `callApi` takes it. */
  userToken?: string | null;
  /** The step id an `EventSource` resent, forwarded so the stream resumes instead of replaying. */
  lastEventId?: string | null;
  /**
   * The browser request's own signal. Passed on so that closing the tab closes the upstream stream
   * too, instead of leaving the Python service polling its database for a reader that has gone.
   */
  signal?: AbortSignal;
}

/**
 * Open a server-sent-event stream on the Python service and hand back its body to pass through.
 *
 * Deliberately not `callApi`: that function buffers a JSON body and has a deadline, and both are
 * wrong here. A progress stream is read a frame at a time and is *meant* to stay open, so there is
 * no deadline — the connection ends when the upstream sends its last event, when the browser goes
 * away, or when the platform cuts the function, and none of those is an error this module can
 * improve on. The browser's own signal is forwarded, so the first of those reaches the upstream as
 * a closed connection rather than as nothing at all.
 *
 * It returns the upstream `Response` itself rather than a parsed envelope, so the route handler can
 * return `response.body` untouched. The API key still never leaves this module.
 */
export async function streamApi(
  options: StreamOptions,
): Promise<{ ok: true; response: Response } | { ok: false; error: UiError }> {
  assertServer();

  const bad = configError();
  if (bad) return { ok: false, error: bad };

  const headers: Record<string, string> = {
    Authorization: `Bearer ${apiKey()}`,
    Accept: "text/event-stream",
  };
  if (options.userToken) headers[USER_TOKEN_HEADER] = options.userToken;
  if (options.lastEventId) headers["Last-Event-ID"] = options.lastEventId;

  let response: Response;
  try {
    response = await fetch(`${apiBaseUrl()}${options.path}`, {
      method: "GET",
      headers,
      cache: "no-store",
      signal: options.signal,
    });
  } catch {
    return {
      ok: false,
      error: {
        message:
          "Could not reach the agent API to follow this run. The run itself is unaffected: open " +
          "its permalink to read the answer when it is done.",
        status: 0,
      },
    };
  }

  if (!response.ok) return { ok: false, error: await readError(response, options.path) };
  return { ok: true, response };
}

/**
 * Turn a `ProxyResult` into the HTTP response this UI's own routes return. The shape is kept
 * identical in both directions so the browser only ever parses one thing.
 */
export function toResponse<TResult>(result: ProxyResult<TResult>): Response {
  if (result.ok) {
    return Response.json(result.envelope, { status: 200 });
  }
  const status = result.error.status >= 400 && result.error.status <= 599 ? result.error.status : 502;
  return Response.json({ error: result.error }, { status });
}
