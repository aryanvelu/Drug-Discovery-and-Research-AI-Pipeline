import { RUN_PROXY_TIMEOUT_MS } from "@/lib/limits";
import { callApi, toResponse } from "@/lib/server-api";
import { requireSession } from "@/lib/session";
import { isRecord } from "@/lib/types";

export const dynamic = "force-dynamic";

/**
 * A run can take four minutes, so this handler asks for the longest execution Vercel will give it.
 * On a plan capped below this (Hobby's default is lower), a long run is cut off by the platform;
 * the UI then says so plainly and points at the run permalink rather than pretending.
 */
export const maxDuration = 300;

/** Agent names are a path segment on the Python side: keep them to the CLI's own alphabet. */
const AGENT_NAME = /^[a-z][a-z0-9_-]{0,63}$/;

/** `POST /api/agents/{agent}/run` -> `POST /v1/agents/{agent}/run`. */
export async function POST(
  request: Request,
  context: { params: Promise<{ agent: string }> },
): Promise<Response> {
  // The most expensive route in the app: every run spends the owner's Anthropic credits. Nothing
  // below this line runs for a caller without a valid session (review finding 15).
  const refusal = await requireSession(request);
  if (refusal) return refusal;

  const { agent } = await context.params;
  if (!AGENT_NAME.test(agent)) {
    return Response.json(
      { error: { message: `"${agent}" is not a valid agent name.`, status: 400 } },
      { status: 400 },
    );
  }

  let body: unknown;
  try {
    body = await request.json();
  } catch {
    return Response.json(
      { error: { message: "The request body was not valid JSON.", status: 400 } },
      { status: 400 },
    );
  }
  if (!isRecord(body)) {
    return Response.json(
      { error: { message: "The request body must be a JSON object.", status: 400 } },
      { status: 400 },
    );
  }

  return toResponse(
    await callApi({
      method: "POST",
      path: `/v1/agents/${encodeURIComponent(agent)}/run`,
      body,
      // Four minutes plus slack, under `maxDuration` so our own message wins over a platform cut-off.
      // `callApi` clamps this to `MAX_CALL_TIMEOUT_MS` as well, so no caller can ask for forever.
      timeoutMs: RUN_PROXY_TIMEOUT_MS,
    }),
  );
}
