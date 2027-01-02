import {
  demoAgentsWithRuns,
  demoMode,
  demoNotFound,
  demoRunByAgent,
  noSampleMessage,
} from "@/lib/demo";
import { DEMO_RUNS } from "@/lib/demo-data";
import { RUN_PROXY_TIMEOUT_MS } from "@/lib/limits";
import { callApi, toResponse } from "@/lib/server-api";
import { requireUser } from "@/lib/auth";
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
  // Demo mode answers from `web/demo/runs.json` and returns before anything paid can happen: no
  // `callApi`, no API key, no model call, nothing spent. The account check below is untouched — it is
  // simply not reached, for the same reason `/api/health` has never needed one. With `DEMO_MODE` off
  // and a backend configured this branch is inert and the route behaves exactly as it always has.
  const mode = demoMode();
  if (mode.demo) {
    const { agent: wanted } = await context.params;
    const recorded = AGENT_NAME.test(wanted) ? demoRunByAgent(DEMO_RUNS, wanted) : undefined;
    if (!recorded) {
      return Response.json(demoNotFound(noSampleMessage(wanted, demoAgentsWithRuns(DEMO_RUNS))), {
        status: 404,
        headers: { "Cache-Control": "no-store" },
      });
    }
    return Response.json(recorded, { status: 200, headers: { "Cache-Control": "no-store" } });
  }

  // The most expensive route in the app: every run spends the owner's Anthropic credits. Nothing
  // below this line runs for a caller without an account.
  const caller = await requireUser();
  if (caller instanceof Response) return caller;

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
      // Whose run this is. The API verifies the token and writes the person's id on the run row, so
      // they can read it back and nobody else can.
      userToken: caller.token,
    }),
  );
}
