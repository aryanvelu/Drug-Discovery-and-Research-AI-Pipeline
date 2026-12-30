import { DEMO_NOTICE, demoMode } from "@/lib/demo";
import { apiBaseUrl } from "@/lib/server-api";

export const dynamic = "force-dynamic";

/**
 * `GET /api/health` -> `GET /health` on the Python service. That endpoint takes no auth, so it does
 * not go through `callApi`; no key is sent and none is needed. (It *is* wrapped in the standard
 * envelope, contrary to an earlier note here, but that makes no difference: only the HTTP status is
 * read and the body is never parsed.)
 * The answer is reduced to `{reachable, status}` so nothing the service says is echoed verbatim
 * into the page.
 */
export async function GET(): Promise<Response> {
  // In demo mode there is no service to probe, and saying "unreachable" would imply there should be
  // one. `reachable: false` is still the honest answer — nothing is being reached — with the reason.
  const mode = demoMode();
  if (mode.demo) {
    return Response.json(
      { reachable: false, status: 0, demo: true, message: `${mode.reason} ${DEMO_NOTICE}` },
      { status: 200, headers: { "Cache-Control": "no-store" } },
    );
  }

  const base = apiBaseUrl();
  if (!base) {
    return Response.json(
      { reachable: false, status: 0, message: "NEXT_PUBLIC_API_BASE_URL is not set." },
      { status: 200 },
    );
  }
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), 8_000);
  try {
    const response = await fetch(`${base}/health`, {
      method: "GET",
      headers: { Accept: "application/json" },
      signal: controller.signal,
      cache: "no-store",
    });
    return Response.json({ reachable: response.ok, status: response.status }, { status: 200 });
  } catch {
    return Response.json(
      { reachable: false, status: 0, message: "The agent API did not answer." },
      { status: 200 },
    );
  } finally {
    clearTimeout(timer);
  }
}
