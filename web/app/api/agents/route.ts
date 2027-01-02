import { DEMO_AGENTS } from "@/lib/demo-data";
import { demoAgentsEnvelope, demoMode } from "@/lib/demo";
import { callApi, toResponse } from "@/lib/server-api";
import { requireUser } from "@/lib/auth";

/** Always hit the API: a new agent must appear without a redeploy of this UI. */
export const dynamic = "force-dynamic";

/**
 * `GET /api/agents` -> `GET /v1/agents`, with the bearer key attached on the server.
 *
 * Listing the agents is cheap, but it is still an authenticated call to the owner's service and the
 * route that tells a stranger exactly which paid agents exist. It needs an account like the rest.
 *
 * In demo mode it answers from `web/demo/agents.json` instead — committed sample data, generated from
 * the API's own request models, which calls nothing and costs nothing. The account check below is not
 * removed by that branch; it is simply never reached, because there is no paid call to guard. With
 * `DEMO_MODE` off and a backend configured, this route behaves exactly as it always has.
 */
export async function GET(request: Request): Promise<Response> {
  const mode = demoMode();
  if (mode.demo) {
    return Response.json(demoAgentsEnvelope(DEMO_AGENTS), {
      status: 200,
      headers: { "Cache-Control": "no-store" },
    });
  }

  const caller = await requireUser();
  if (caller instanceof Response) return caller;
  return toResponse(
    await callApi({ method: "GET", path: "/v1/agents", timeoutMs: 20_000, userToken: caller.token }),
  );
}
