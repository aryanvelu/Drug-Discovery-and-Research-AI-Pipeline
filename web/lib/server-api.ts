/**
 * The only place the API key is read, and the only place that talks to the Python service.
 *
 * This module must never be imported from a Client Component. The guard below makes a mistake loud
 * instead of silent: if this code is ever bundled for the browser, the first call throws rather
 * than shipping a key. (A `NEXT_PUBLIC_`-prefixed key would be inlined into JavaScript served to
 * every visitor, which is why the key is deliberately *not* prefixed.)
 */

import {
  isApiEnvelope,
  isProblemDetail,
  type ApiEnvelope,
  type ProblemDetail,
  type ProxyResult,
  type UiError,
} from "./types";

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
        "NEXT_PUBLIC_API_BASE_URL is not set, so this UI does not know where the agent API is. " +
        "Set it in the deployment's environment variables.",
      status: 0,
    };
  }
  if (!apiKey()) {
    return {
      message:
        "BIOAGENTS_API_KEY is not set on the server, so requests to the agent API cannot be " +
        "authorised. Set it as a server-side environment variable (never as NEXT_PUBLIC_*).",
      status: 0,
    };
  }
  return undefined;
}

/** Read a fetch Response as a problem detail, falling back to whatever text arrived. */
async function readError(response: Response): Promise<UiError> {
  let problem: ProblemDetail | undefined;
  let text = "";
  try {
    text = await response.text();
  } catch {
    text = "";
  }
  if (text) {
    try {
      const parsed: unknown = JSON.parse(text);
      if (isProblemDetail(parsed)) problem = parsed;
    } catch {
      // Not JSON. `text` is used as the message below.
    }
  }
  const detail = problem?.detail ?? problem?.title ?? (text.length > 0 && text.length <= 600 ? text : "");
  const message =
    detail && detail.trim().length > 0
      ? detail.trim()
      : `The agent API answered ${response.status} ${response.statusText || ""}`.trim();
  const error: UiError = { message, status: response.status };
  if (problem) error.problem = problem;
  return error;
}

interface CallOptions {
  method: "GET" | "POST";
  path: string;
  body?: unknown;
  /** Milliseconds. Agent runs are slow, so each caller sets its own. */
  timeoutMs: number;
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

  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), options.timeoutMs);

  try {
    const headers: Record<string, string> = {
      Authorization: `Bearer ${apiKey()}`,
      Accept: "application/json",
    };
    if (options.body !== undefined) headers["Content-Type"] = "application/json";

    const response = await fetch(`${apiBaseUrl()}${options.path}`, {
      method: options.method,
      headers,
      ...(options.body === undefined ? {} : { body: JSON.stringify(options.body) }),
      signal: controller.signal,
      cache: "no-store",
    });

    if (!response.ok) return { ok: false, error: await readError(response) };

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
          ? `The agent API did not answer within ${Math.round(options.timeoutMs / 1000)} s. The run ` +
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
