/**
 * Which paths this app serves without an account, and the shape of the refusal for the rest.
 *
 * Pure on purpose: no `@clerk/*` and no `next/*` import, so `proxy.ts`, the route handlers and the
 * tests can all ask the same function, and the tests can import it with plain Node. The Clerk half of
 * the decision — is this request actually signed in — lives next door in `lib/auth.ts`.
 *
 * Why a check at all: the route handlers under `app/api/` attach the owner's Anthropic-funded API key
 * server-side. Keeping that key out of the browser stops it being *stolen*; it does not stop a
 * stranger *spending* it. Without a check, anyone who learns the deployment's URL can
 * `curl -X POST /api/agents/report/run` in a loop at roughly $0.44 a report. CORS does not help: it is
 * a browser-only control and `curl` ignores it.
 */


/**
 * Paths that must work before anyone is signed in. Everything not on this list needs an account.
 *
 * `/api/health` is here because it costs nothing. `/sign-in` and `/sign-up` are here because a door you
 * must already be through cannot be opened, and `/__clerk` because that is where Clerk's own frontend
 * traffic goes.
 */
const OPEN_PATHS: readonly string[] = [
  "/api/health",
  "/sign-in",
  "/sign-up",
  // The two pages that explain what this is. They are open for exactly the reason `/api/health` is:
  // they cannot spend anything. `/about` is prose, and `/gallery` renders runs that were recorded
  // into a committed JSON file that ships in the bundle -- neither imports `lib/server-api.ts`, so
  // neither can reach `callApi`, attach an API key or touch the agent API. Requiring an account to
  // read "here is what this project does" is friction in front of something free, and it would make
  // the one link worth sending someone a dead end. `tests/routes-guarded.test.ts` asserts the
  // no-`callApi` half of that claim structurally, so this stays true rather than being asserted here.
  "/about",
  "/gallery",
];

/**
 * Clerk's sign-in and sign-up pages are optional catch-all routes, so they serve deeper paths of their
 * own (`/sign-in/factor-one`, `/sign-in/sso-callback`, ...). Those have to be open too, or the flow
 * dead-ends one step in. Written as a prefix on the exact segment rather than `startsWith("/sign-in")`,
 * which would also open `/sign-in-internal` or `/sign-insomething`.
 */
function isAuthFlow(pathname: string): boolean {
  return pathname.startsWith("/sign-in/") || pathname.startsWith("/sign-up/") ||
    pathname.startsWith("/__clerk/");
}

/**
 * `/gallery/<run id>`: one recorded run, under the gallery that is already open.
 *
 * Written as an exact segment test rather than `startsWith("/gallery")`, which would also open
 * `/gallery-internal` or `/gallerysomething` -- a path this app does not serve today but might
 * one day, and an over-wide path guard is how that becomes a hole nobody notices. One further
 * segment only, so a nested route added later is closed until it is considered on its own.
 *
 * The run id is held to the characters a run id actually has, which also settles the traversal
 * case: `/gallery/..` is three segments and a non-empty last one, so a length test alone would
 * open it. The existing suite already asserts `/api/health/../agents` is closed, so this file is
 * expected to refuse a dot segment rather than trust the platform to normalise one away first.
 */
const GALLERY_RUN_ID = /^[A-Za-z0-9._-]+$/;

function isGalleryRun(pathname: string): boolean {
  const parts = pathname.split("/");
  if (parts.length !== 3 || parts[0] !== "" || parts[1] !== "gallery") return false;
  const id = parts[2]!;
  return id !== "." && id !== ".." && GALLERY_RUN_ID.test(id);
}

/** Next.js's own assets and the favicon: static files, no API key anywhere near them. */
function isPlatformAsset(pathname: string): boolean {
  return (
    pathname.startsWith("/_next/") ||
    pathname === "/favicon.ico" ||
    pathname === "/robots.txt" ||
    pathname === "/sitemap.xml"
  );
}

/** True for a path that may be served without an account. */
export function isOpenPath(pathname: string): boolean {
  const path = pathname.length > 1 ? pathname.replace(/\/+$/, "") : pathname;
  return (
    isPlatformAsset(path) || OPEN_PATHS.includes(path) || isAuthFlow(path) || isGalleryRun(path)
  );
}

/** The 401 body every refusal uses — the same `{error: UiError}` shape the proxy routes send. */
export function refusalResponse(
  message = "This deployment runs paid research agents, so it requires an account. Sign in to continue.",
  status = 401,
): Response {
  return Response.json(
    { error: { message, status } },
    {
      status,
      headers: {
        // Not WWW-Authenticate: Basic — a browser basic-auth prompt is not the Clerk sign-in page.
        "Cache-Control": "no-store",
      },
    },
  );
}
