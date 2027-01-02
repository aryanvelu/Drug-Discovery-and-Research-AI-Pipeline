import {
  demoAgentsWithRuns,
  demoMode,
  demoNotFound,
  demoRunByAgent,
  noSampleMessage,
} from "@/lib/demo";
import { DEMO_RUNS } from "@/lib/demo-data";
import { callApi, toResponse } from "@/lib/server-api";
import { requireUser } from "@/lib/auth";
import { isRecord } from "@/lib/types";

export const dynamic = "force-dynamic";

/**
 * This handler submits a run; it does not wait for one. The agent API answers 202 with the run id as
 * soon as the run row exists — about a second — and the run then lives on the API's own machine, not
 * on this connection. A minute is therefore generous, and the four-minute execution this route used
 * to ask the platform for is no longer needed by anything.
 */
export const maxDuration = 60;

/** How long to wait for the run id. The agent API's own submission wait is the real bound. */
const SUBMIT_TIMEOUT_MS = 45_000;

/** Agent names are a path segment on the Python side: keep them to the CLI's own alphabet. */
const AGENT_NAME = /^[a-z][a-z0-9_-]{0,63}$/;

/**
 * `POST /api/agents/{agent}/run` -> `POST /v1/agents/{agent}/run?wait=false`.
 *
 * The answer is the run id, not the report. The browser then follows
 * `GET /api/runs/{run_id}/events` for progress and reads the report from
 * `GET /api/runs/{run_id}` when the run is done.
 */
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
      // `wait=false`: the API answers 202 with the run id and keeps the run going on its own side,
      // so no gateway in front of either service has to carry a four-minute response.
      path: `/v1/agents/${encodeURIComponent(agent)}/run?wait=false`,
      body,
      timeoutMs: SUBMIT_TIMEOUT_MS,
      // Whose run this is. The API verifies the token and writes the person's id on the run row, so
      // they can read it back and nobody else can.
      userToken: caller.token,
    }),
  );
}
