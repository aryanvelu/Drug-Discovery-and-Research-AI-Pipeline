import { demoMode } from "@/lib/demo";
import { streamApi } from "@/lib/server-api";
import { requireUser } from "@/lib/auth";

export const dynamic = "force-dynamic";

/**
 * How long this function may hold the stream open.
 *
 * **Vercel cuts a function at `maxDuration`, streamed responses included** — its own documentation
 * says a stream "can end mid-answer" when that happens, and 300 s is the Hobby plan's ceiling. So a
 * browser's connection is not somewhere a long run can live, and this route does not pretend it is:
 * the agent API closes its own stream first (`BIOAGENTS_SSE_MAX_S`, 240 s by default) with an event
 * naming the last step it sent, and the browser's `EventSource` reconnects from there by resending
 * `Last-Event-ID`. A run longer than one connection is therefore followed across several, and the
 * run itself never depends on any of them.
 */
export const maxDuration = 300;

const RUN_ID = /^[A-Za-z0-9_.:-]{1,128}$/;

/** The headers an event stream needs to survive the trip through a proxy that might buffer it. */
const STREAM_HEADERS: Readonly<Record<string, string>> = {
  "Content-Type": "text/event-stream; charset=utf-8",
  "Cache-Control": "no-store, no-transform",
  Connection: "keep-alive",
  // nginx-shaped proxies buffer by default, which would deliver every event at once at the end.
  "X-Accel-Buffering": "no",
};

/**
 * `GET /api/runs/{run_id}/events` -> `GET /v1/runs/{run_id}/events`.
 *
 * The progress of one run, as server-sent events read from its own step log. The body is passed
 * through untouched, so what the browser parses is exactly what the agent API wrote.
 *
 * The browser's `request.signal` is handed to the upstream fetch, so a closed tab closes the agent
 * API's stream as well. Without it the upstream would go on polling its database for a reader that
 * no longer exists, holding a connection and a place in its stream allowance until its own time
 * limit — which, with a browser that reconnects as it is meant to, is a place per abandoned tab.
 */
export async function GET(
  request: Request,
  context: { params: Promise<{ runId: string }> },
): Promise<Response> {
  // Demo mode runs nothing, so there is no progress to follow: one `done` event ends the stream at
  // once rather than leaving an `EventSource` reconnecting against a 404 forever.
  if (demoMode().demo) {
    const { runId: sample } = await context.params;
    const body = `event: done\ndata: ${JSON.stringify({ run_id: sample, status: "ok" })}\n\n`;
    return new Response(body, { status: 200, headers: STREAM_HEADERS });
  }

  // Same reasoning as `/api/runs/{id}`: following a run costs no model tokens, but it is somebody's
  // own data behind the owner's key, and the token is what makes the answer theirs.
  const caller = await requireUser();
  if (caller instanceof Response) return caller;

  const { runId } = await context.params;
  if (!RUN_ID.test(runId)) {
    return Response.json(
      { error: { message: "That is not a valid run id.", status: 400 } },
      { status: 400 },
    );
  }

  const opened = await streamApi({
    path: `/v1/runs/${encodeURIComponent(runId)}/events`,
    userToken: caller.token,
    lastEventId: request.headers.get("last-event-id"),
    signal: request.signal,
  });
  if (!opened.ok) {
    const status =
      opened.error.status >= 400 && opened.error.status <= 599 ? opened.error.status : 502;
    return Response.json({ error: opened.error }, { status });
  }

  return new Response(opened.response.body, { status: 200, headers: STREAM_HEADERS });
}
