import { callApi, toResponse } from "@/lib/server-api";

export const dynamic = "force-dynamic";

const RUN_ID = /^[A-Za-z0-9_.:-]{1,128}$/;

/** `GET /api/runs/{run_id}` -> `GET /v1/runs/{run_id}`. Backs the shareable permalink. */
export async function GET(
  _request: Request,
  context: { params: Promise<{ runId: string }> },
): Promise<Response> {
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
