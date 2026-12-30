import { callApi, toResponse } from "@/lib/server-api";
import { requireSession } from "@/lib/session";

export const dynamic = "force-dynamic";

const RUN_ID = /^[A-Za-z0-9_.:-]{1,128}$/;

/** `GET /api/runs/{run_id}` -> `GET /v1/runs/{run_id}`. Backs the shareable permalink. */
export async function GET(
  request: Request,
  context: { params: Promise<{ runId: string }> },
): Promise<Response> {
  // Reading a recorded run costs no model tokens, but it is still the owner's data behind the
  // owner's key, and a run id is guessable enough that it is not a credential.
  const refusal = await requireSession(request);
  if (refusal) return refusal;

  const { runId } = await context.params;
  if (!RUN_ID.test(runId)) {
    return Response.json(
      { error: { message: "That is not a valid run id.", status: 400 } },
      { status: 400 },
    );
  }
  return toResponse(
    await callApi({ method: "GET", path: `/v1/runs/${encodeURIComponent(runId)}`, timeoutMs: 30_000 }),
  );
}
