import { callApi, toResponse } from "@/lib/server-api";
import { requireSession } from "@/lib/session";

/** Always hit the API: a new agent must appear without a redeploy of this UI. */
export const dynamic = "force-dynamic";

/**
 * `GET /api/agents` -> `GET /v1/agents`, with the bearer key attached on the server.
 *
 * Listing the agents is cheap, but it is still an authenticated call to the owner's service and the
 * route that tells a stranger exactly which paid agents exist. It needs a session like the rest.
 */
export async function GET(request: Request): Promise<Response> {
  const refusal = await requireSession(request);
  if (refusal) return refusal;
  return toResponse(await callApi({ method: "GET", path: "/v1/agents", timeoutMs: 20_000 }));
}
