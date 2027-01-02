import { callApi, toResponse } from "@/lib/server-api";
import { requireUser } from "@/lib/auth";

/** Always hit the API: a new agent must appear without a redeploy of this UI. */
export const dynamic = "force-dynamic";

/**
 * `GET /api/agents` -> `GET /v1/agents`, with the bearer key attached on the server.
 *
 * Listing the agents is cheap, but it is still an authenticated call to the owner's service and the
 * route that tells a stranger exactly which paid agents exist. It needs an account like the rest.
 */
export async function GET(request: Request): Promise<Response> {
  const caller = await requireUser();
  if (caller instanceof Response) return caller;
  return toResponse(
    await callApi({ method: "GET", path: "/v1/agents", timeoutMs: 20_000, userToken: caller.token }),
  );
}
