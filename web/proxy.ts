import { clerkMiddleware } from "@clerk/nextjs/server";
import { isOpenPath, refusalResponse } from "@/lib/routes";
import { demoMode } from "@/lib/demo";

/**
 * The first of the two layers that keep a stranger from spending this deployment's model budget.
 *
 * Every request that is not an open path (see `OPEN_PATHS` in `lib/routes.ts`) must come from a signed-in
 * Clerk account. A `curl` with no session never reaches a route handler, so it never reaches the Python
 * service and never spends a cent.
 *
 * `clerkMiddleware` wraps the handler: it reads Clerk's cookie or header, makes `auth()` available here
 * and in every server component and route handler of this request, and does nothing else on its own —
 * wrapping alone protects nothing, which is why the decision below is explicit.
 *
 * The file is `proxy.ts`, not `middleware.ts`: Next.js 16 renamed the convention and warns at build
 * time on the old name, and Clerk's documentation asks for `proxy.ts` on Next.js 16 and above. The
 * contents are the same either way.
 *
 * Routes are classified by this app's own `isOpenPath` rather than by Clerk's `createRouteMatcher`,
 * which its documentation marks deprecated. The same function the route handlers consult, so the open
 * list lives in exactly one place.
 *
 * `authorizedParties` is passed when `CLERK_AUTHORIZED_PARTIES` is set: Clerk's documentation asks for
 * the token's `azp` claim to be checked against the origins allowed to mint tokens for this app. The
 * Python API is given the same list and makes the same check.
 *
 * **Demo mode opens the whole app, and that is the point.** When `demoMode().demo` is true this
 * deployment serves committed sample JSON and cannot reach the Python service at all: no route can
 * attach an API key, call `callApi` or spend a cent, so there is nothing for an account to protect
 * and a sign-in would only be friction in front of a portfolio piece. It is the same argument that
 * has always kept `/api/health` open. The guard is not weakened: `requireUser()` is still in every
 * paid route handler, the demo branches sit in front of it and only fire when demo mode is on, and
 * `tests/routes-guarded.test.ts` fails if a route that can reach `callApi` ever loses its guard.
 */
const authorizedParties = (process.env["CLERK_AUTHORIZED_PARTIES"] ?? "")
  .split(",")
  .map((origin) => origin.trim())
  .filter((origin) => origin.length > 0);

export default clerkMiddleware(
  async (auth, request) => {
    if (demoMode().demo) return;

    const { pathname } = request.nextUrl;
    if (isOpenPath(pathname)) return;

    const { userId, redirectToSignIn } = await auth();
    if (userId) return;

    // An API caller gets the machine-readable refusal; a person gets the sign-in page.
    if (pathname.startsWith("/api/")) return refusalResponse();
    // Clerk builds the return-to URL, so signing in lands back where the person was going.
    return redirectToSignIn({ returnBackUrl: request.url });
  },
  authorizedParties.length > 0 ? { authorizedParties } : {},
);

export const config = {
  /**
   * Everything except Next's own static output. `/api/health`, the sign-in pages and Clerk's own
   * routes are matched and then allowed by `isOpenPath()`, so the open list lives in one place.
   */
  matcher: ["/((?!_next/static|_next/image|favicon.ico).*)"],
};
