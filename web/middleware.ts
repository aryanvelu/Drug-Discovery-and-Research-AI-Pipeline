import { NextResponse, type NextRequest } from "next/server";
import { demoMode } from "@/lib/demo";
import { authorize, refusalResponse } from "@/lib/session";

/**
 * The first of the two layers that answer review finding 15.
 *
 * Every request that is not an open path (see `OPEN_PATHS` in `lib/session.ts`) must carry a valid
 * signed session cookie. A `curl` with no cookie never reaches a route handler, so it never reaches
 * the Python service and never spends a cent.
 *
 * This file is only an adapter. The decision is `authorize()`, which each paid route handler asks
 * again for itself, so a wrong matcher here cannot on its own reopen a paid endpoint.
 *
 * It runs on the edge runtime, which has Web Crypto and no filesystem — the HMAC check needs nothing
 * else, which is why the session is a signed token rather than a stored row. `lib/demo.ts` is pure
 * and reads only environment variables, so it is safe to ask here too.
 *
 * **Demo mode opens the whole app, and that is the point.** When `demoMode().demo` is true this
 * deployment serves committed sample JSON and cannot reach the Python service at all: no route can
 * attach an API key, call `callApi` or spend a cent, so there is nothing for a password to protect
 * and a password would only be friction in front of a portfolio piece. It is the same argument that
 * has always kept `/api/health` open. The guard is not weakened: `requireSession()` is still in every
 * paid route handler, the demo branches sit in front of it and only fire when demo mode is on, and
 * `tests/routes-guarded.test.ts` fails if a route that can reach `callApi` ever loses its guard.
 */
export async function middleware(request: NextRequest): Promise<Response> {
  const { pathname } = request.nextUrl;

  if (demoMode().demo) return NextResponse.next();

  const decision = await authorize({
    pathname,
    cookieHeader: request.headers.get("cookie"),
  });

  if (decision.allow) return NextResponse.next();

  // An API caller gets the machine-readable refusal; a person gets the form.
  if (pathname.startsWith("/api/")) return refusalResponse(decision);

  const login = new URL("/login", request.nextUrl);
  // Not the credential and not a secret: just where to go back to after signing in.
  if (pathname !== "/") login.searchParams.set("next", pathname);
  return NextResponse.redirect(login);
}

export const config = {
  /**
   * Everything except Next's own static output. `/api/health`, `/login` and the two auth routes are
   * matched and then allowed by `authorize()`, so the open list lives in exactly one place.
   */
  matcher: ["/((?!_next/static|_next/image|favicon.ico).*)"],
};
