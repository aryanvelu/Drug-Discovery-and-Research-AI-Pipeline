import { demoMode, demoNotFound, demoRunById, demoRunIds, DEMO_NOTICE } from "@/lib/demo";
import { DEMO_RUNS } from "@/lib/demo-data";
import { callApi, toResponse } from "@/lib/server-api";
import { requireUser } from "@/lib/auth";

export const dynamic = "force-dynamic";

const RUN_ID = /^[A-Za-z0-9_.:-]{1,128}$/;

/** `GET /api/runs/{run_id}` -> `GET /v1/runs/{run_id}`. Backs the shareable permalink. */
export async function GET(
  request: Request,
  context: { params: Promise<{ runId: string }> },
): Promise<Response> {
  // Demo mode serves the committed sample run of that id and returns before anything paid: no
  // `callApi`, no key, nothing spent. The account check below is untouched and simply not reached.
  const mode = demoMode();
  if (mode.demo) {
    const { runId: wanted } = await context.params;
    const recorded = RUN_ID.test(wanted) ? demoRunById(DEMO_RUNS, wanted) : undefined;
    if (!recorded) {
      return Response.json(
        demoNotFound(
          `There is no sample run with the id "${wanted}". The sample runs are: ` +
            `${demoRunIds(DEMO_RUNS).join(", ")}. ${DEMO_NOTICE}`,
        ),
        { status: 404, headers: { "Cache-Control": "no-store" } },
      );
    }
    return Response.json(recorded, { status: 200, headers: { "Cache-Control": "no-store" } });
  }

  // Reading a recorded run costs no model tokens, but it is somebody's own data behind the owner's
  // key, and a run id is guessable enough that it is not a credential. The token is what makes the
  // answer theirs: the API scopes `/v1/runs/{id}` to the person it names, so a run someone else
  // started comes back as the same 404 as an id that was never issued.
  const caller = await requireUser();
  if (caller instanceof Response) return caller;

  const { runId } = await context.params;
  if (!RUN_ID.test(runId)) {
    return Response.json(
      { error: { message: "That is not a valid run id.", status: 400 } },
      { status: 400 },
    );
  }
  return toResponse(
    await callApi({
      method: "GET",
      path: `/v1/runs/${encodeURIComponent(runId)}`,
      timeoutMs: 30_000,
      userToken: caller.token,
    }),
  );
}
