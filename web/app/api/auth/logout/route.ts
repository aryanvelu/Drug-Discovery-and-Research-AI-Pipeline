import { clearedCookieHeader, isSecureRequest } from "@/lib/session";

export const dynamic = "force-dynamic";

/**
 * `POST /api/auth/logout` — remove the session cookie.
 *
 * Open by design, like the login route: signing out must work even from an expired session, and
 * clearing your own cookie gives nobody access to anything.
 */
export async function POST(request: Request): Promise<Response> {
  return new Response(JSON.stringify({ ok: true }), {
    status: 200,
    headers: {
      "Content-Type": "application/json",
      "Cache-Control": "no-store",
      "Set-Cookie": clearedCookieHeader(isSecureRequest(request)),
    },
  });
}
