import { callApi, toResponse } from "@/lib/server-api";

/** Always hit the API: a new agent must appear without a redeploy of this UI. */
export const dynamic = "force-dynamic";

/** `GET /api/agents` -> `GET /v1/agents`, with the bearer key attached on the server. */
export async function GET(): Promise<Response> {
  return toResponse(await callApi({ method: "GET", path: "/v1/agents", timeoutMs: 20_000 }));
}
