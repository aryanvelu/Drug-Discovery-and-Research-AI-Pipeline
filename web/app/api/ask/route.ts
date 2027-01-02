import { requireUser } from "@/lib/auth";
import { callApi, toResponse } from "@/lib/server-api";
import { isRecord } from "@/lib/types";

export const dynamic = "force-dynamic";

/** Routing is one cheap model call on the agent API's side; it answers in seconds, not minutes. */
export const maxDuration = 60;

const ROUTE_TIMEOUT_MS = 45_000;

/**
 * The floor route, used when the agent API this deployment talks to does not serve `/v1/route`.
 *
 * It is the same route the router itself falls back to when it cannot use an answer: the literature
 * agent, which takes a bare question and answers it from the indexed papers with verified citations.
 * Routing down rather than up is deliberate — a question nobody classified must not land on the
 * whole-fleet report.
 */
const FLOOR_ROUTE = {
  choice: "single_agent",
  agent: "ask",
  question_field: "question",
  required_inputs: ["question"],
  decided_by: "code",
  reason:
    "This deployment's agent API does not offer question routing, so the question goes to the " +
    "agent that answers from the indexed literature with verified citations.",
} as const;

/** The statuses that mean "this API has no such endpoint", as opposed to "it refused this request". */
function endpointMissing(status: number): boolean {
  return status === 404 || status === 405;
}

/**
 * `POST /api/ask` -> `POST /v1/route`: which agent answers this question.
 *
 * The answer is a route, not a run. The browser takes the agent name and the property to put the
 * question in, and submits the run through `POST /api/agents/{agent}/run` like any other caller — so
 * a question box and the agent rail go down exactly the same path, and only this route decides which
 * agent that is.
 *
 * It needs an account for the same reason the run route does: it makes a model call on the owner's
 * key, and the agent API meters it against the caller's own bucket.
 */
export async function POST(request: Request): Promise<Response> {
  const caller = await requireUser();
  if (caller instanceof Response) return caller;

  let body: unknown;
  try {
    body = await request.json();
  } catch {
    return Response.json(
      { error: { message: "The request body was not valid JSON.", status: 400 } },
      { status: 400 },
    );
  }
  const question = isRecord(body) && typeof body["question"] === "string" ? body["question"].trim() : "";
  if (question.length === 0) {
    return Response.json(
      { error: { message: "Type a question first.", status: 400 } },
      { status: 400 },
    );
  }

  const routed = await callApi({
    method: "POST",
    path: "/v1/route",
    body: { question },
    timeoutMs: ROUTE_TIMEOUT_MS,
    userToken: caller.token,
  });

  if (!routed.ok && endpointMissing(routed.error.status)) {
    return Response.json(
      { api_version: "1", status: "ok", result: FLOOR_ROUTE, usage: null, run_id: null },
      { status: 200, headers: { "Cache-Control": "no-store" } },
    );
  }
  return toResponse(routed);
}
