import {
  SESSION_TTL_MS,
  isSecureRequest,
  mintToken,
  passwordMatches,
  sessionConfig,
  sessionCookieHeader,
} from "@/lib/session";
import { isRecord } from "@/lib/types";

export const dynamic = "force-dynamic";

/** A password longer than this is not a password; refusing early keeps the hash work bounded. */
const MAX_PASSWORD_CHARS = 512;

/**
 * `POST /api/auth/login` — exchange the shared access password for a signed session cookie.
 *
 * The password arrives in the request **body**, never in the URL: a query string lands in server
 * logs, browser history and the `Referer` of every later request. The reply carries the token in an
 * `HttpOnly` cookie, so page JavaScript cannot read it either.
 *
 * This route is deliberately on the open list in `lib/session.ts` — a door you must already be
 * through to open is not a door. It calls no paid endpoint and sends no API key.
 */
export async function POST(request: Request): Promise<Response> {
  const config = sessionConfig();
  if (!config.ok) {
    return Response.json({ error: { message: config.reason, status: 503 } }, { status: 503 });
  }

  let body: unknown;
  try {
    body = await request.json();
  } catch {
    body = undefined;
  }
  const given = isRecord(body) && typeof body["password"] === "string" ? body["password"] : "";

  // One message for every failure. "Wrong password" and "no password" are the same answer here, so
  // nothing is learnt by probing.
  const refused = Response.json(
    { error: { message: "That access password was not accepted.", status: 401 } },
    { status: 401, headers: { "Cache-Control": "no-store" } },
  );

  if (given.length === 0 || given.length > MAX_PASSWORD_CHARS) return refused;
  if (!(await passwordMatches(given, config.password))) return refused;

  const secure = isSecureRequest(request);
  const token = await mintToken(config.secret);
  return new Response(JSON.stringify({ ok: true, expires_in_s: Math.floor(SESSION_TTL_MS / 1000) }), {
    status: 200,
    headers: {
      "Content-Type": "application/json",
      "Cache-Control": "no-store",
      "Set-Cookie": sessionCookieHeader(token, secure),
    },
  });
}
