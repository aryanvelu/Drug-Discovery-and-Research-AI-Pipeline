/**
 * Access control for this UI, and nothing else.
 *
 * Why this exists: the route handlers under `app/api/` attach the owner's Anthropic-funded API key
 * server-side. Keeping that key out of the browser stops the key being *stolen*; it does not stop a
 * stranger *spending* it. Without the check in this file, anyone who learns the deployment's URL can
 * `curl -X POST /api/agents/report/run` in a loop at roughly $0.44 a report. CORS does not help: it is
 * a browser-only control and `curl` ignores it. (docs/DEPLOY.md section 6, review finding 15.)
 *
 * The design, deliberately small:
 *
 *   * One shared password, `UI_ACCESS_PASSWORD`, typed into `/login` and POSTed in a request **body**.
 *     It is never `NEXT_PUBLIC_`, so it is never inlined into the browser bundle, and it never travels
 *     in a URL, so it never lands in a proxy log or a `Referer`.
 *   * A successful login mints a short-lived token signed with `UI_SESSION_SECRET` (HMAC-SHA256) and
 *     puts it in an `HttpOnly` cookie. Verifying it needs only the secret, so there is no session
 *     store, no filesystem state and no process memory to lose: it works on Vercel's runtime and any
 *     number of lambdas verify the same cookie.
 *   * `/api/health` costs nothing and stays open (confirmed by reading `app/api/health/route.ts`: it
 *     never calls `callApi`, sends no key, and reduces the answer to `{reachable, status}`).
 *
 * Everything here is pure and free of `next/*` imports: `middleware.ts` and the route handlers are
 * thin adapters over `authorize()`, and the tests exercise this module directly.
 *
 * This is not an identity system. It is the shared-secret door the release blocker asks for, and the
 * per-researcher version (one password per person, mapped to its own API key) is a later change that
 * fits behind the same `authorize()` call.
 */

/** The cookie the signed token lives in. `HttpOnly`, so page JavaScript cannot read it. */
export const SESSION_COOKIE = "bioagents_ui_session";

/** How long one sign-in lasts. Short enough that a leaked cookie stops working on its own. */
export const SESSION_TTL_MS = 12 * 60 * 60 * 1000;

/** A secret shorter than this is a placeholder, not a secret. Mirrors the Python API's 32-char floor. */
export const MIN_SECRET_LENGTH = 16;

/**
 * Paths that must work before anyone is signed in. Everything not on this list needs a session.
 *
 * `/api/health` is here because it costs nothing. The two auth routes are here because a door that
 * requires you to already be through it cannot be opened. `/login` is the page with the form.
 */
const OPEN_PATHS: readonly string[] = [
  "/api/health",
  "/api/auth/login",
  "/api/auth/logout",
  "/login",
  // The two pages that explain what this is. They are open for exactly the reason `/api/health` is:
  // they cannot spend anything. `/about` is prose, and `/examples` renders committed JSON fixtures
  // that ship in the bundle -- neither imports `lib/server-api.ts`, so neither can reach `callApi`,
  // attach an API key or touch the agent API. Requiring a password to read "here is what this
  // project does" is friction in front of something free, and it would make the one link worth
  // sending someone a dead end. `tests/routes-guarded.test.ts` asserts the no-`callApi` half of
  // that claim structurally, so this stays true rather than merely being asserted here.
  "/about",
  "/examples",
];

/**
 * `/examples/<run id>`: one sample, under the gallery that is already open.
 *
 * Written as an exact segment test rather than `startsWith("/examples")`, which would also open
 * `/examples-internal` or `/examplesomething` -- a path this app does not serve today but might
 * one day, and an over-wide path guard is how that becomes a hole nobody notices. One further
 * segment only, so a nested route added later is closed until it is considered on its own.
 *
 * The run id is held to the characters a run id actually has, which also settles the traversal
 * case: `/examples/..` is three segments and a non-empty last one, so a length test alone would
 * open it. The existing suite already asserts `/api/health/../agents` is closed, so this file is
 * expected to refuse a dot segment rather than trust the platform to normalise one away first.
 */
const EXAMPLE_RUN_ID = /^[A-Za-z0-9._-]+$/;

function isExampleRun(pathname: string): boolean {
  const parts = pathname.split("/");
  if (parts.length !== 3 || parts[0] !== "" || parts[1] !== "examples") return false;
  const id = parts[2]!;
  return id !== "." && id !== ".." && EXAMPLE_RUN_ID.test(id);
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

/** True for a path that may be served without a session. */
export function isOpenPath(pathname: string): boolean {
  const path = pathname.length > 1 ? pathname.replace(/\/+$/, "") : pathname;
  return isPlatformAsset(path) || OPEN_PATHS.includes(path) || isExampleRun(path);
}

// ---------------------------------------------------------------------------- configuration

export type SessionConfig =
  | { ok: true; password: string; secret: string }
  | { ok: false; reason: string };

/**
 * The two server-side variables this door needs, or the sentence explaining which is missing.
 *
 * It fails **closed**: with either value absent the deployment refuses every paid route rather than
 * serving them openly. A misconfiguration that silently removed the door is exactly the accident this
 * whole file exists to prevent.
 */
export function sessionConfig(env: Record<string, string | undefined> = process.env): SessionConfig {
  const password = (env["UI_ACCESS_PASSWORD"] ?? "").trim();
  const secret = (env["UI_SESSION_SECRET"] ?? "").trim();
  if (!password || !secret) {
    return {
      ok: false,
      reason:
        "This deployment has no access control configured: UI_ACCESS_PASSWORD and UI_SESSION_SECRET " +
        "must both be set as server-side environment variables. Until they are, every route that can " +
        "spend money is refused.",
    };
  }
  if (password.length < MIN_SECRET_LENGTH || secret.length < MIN_SECRET_LENGTH) {
    return {
      ok: false,
      reason:
        `UI_ACCESS_PASSWORD and UI_SESSION_SECRET must each be at least ${MIN_SECRET_LENGTH} ` +
        "characters. A shorter value is a placeholder, and a placeholder is not a door.",
    };
  }
  return { ok: true, password, secret };
}

// ---------------------------------------------------------------------------- signing

const encoder = new TextEncoder();

function base64url(bytes: ArrayBuffer): string {
  let binary = "";
  for (const byte of new Uint8Array(bytes)) binary += String.fromCharCode(byte);
  return btoa(binary).replace(/\+/g, "-").replace(/\//g, "_").replace(/=+$/, "");
}

async function hmac(secret: string, message: string): Promise<string> {
  const key = await crypto.subtle.importKey(
    "raw",
    encoder.encode(secret),
    { name: "HMAC", hash: "SHA-256" },
    false,
    ["sign"],
  );
  return base64url(await crypto.subtle.sign("HMAC", key, encoder.encode(message)));
}

/** Compare two strings without leaking where they first differ. Equal length is required. */
export function constantTimeEquals(left: string, right: string): boolean {
  if (left.length !== right.length) return false;
  let difference = 0;
  for (let index = 0; index < left.length; index += 1) {
    difference |= left.charCodeAt(index) ^ right.charCodeAt(index);
  }
  return difference === 0;
}

/**
 * Is this the configured password? Compared as SHA-256 digests so neither the characters nor the
 * *length* of the real password can be read off the timing.
 */
export async function passwordMatches(given: string, expected: string): Promise<boolean> {
  const [a, b] = await Promise.all([
    crypto.subtle.digest("SHA-256", encoder.encode(given)),
    crypto.subtle.digest("SHA-256", encoder.encode(expected)),
  ]);
  return constantTimeEquals(base64url(a), base64url(b));
}

/**
 * Mint `v1.<expiry-in-seconds>.<signature>`. The signature covers the version and the expiry, so
 * moving the expiry later invalidates the token — the browser holds a bearer token it cannot forge
 * and cannot extend.
 */
export async function mintToken(
  secret: string,
  nowMs: number = Date.now(),
  ttlMs: number = SESSION_TTL_MS,
): Promise<string> {
  const lifetime = Math.min(Math.max(ttlMs, 1_000), SESSION_TTL_MS);
  const payload = `v1.${Math.floor((nowMs + lifetime) / 1000)}`;
  return `${payload}.${await hmac(secret, payload)}`;
}

export type TokenCheck = { ok: true; expiresAt: number } | { ok: false; reason: string };

/** Verify a minted token: shape, then signature, then expiry. Any failure is a refusal. */
export async function verifyToken(
  secret: string,
  token: string | undefined,
  nowMs: number = Date.now(),
): Promise<TokenCheck> {
  if (!token) return { ok: false, reason: "no session token" };
  const parts = token.split(".");
  if (parts.length !== 3) return { ok: false, reason: "malformed session token" };
  const [version, expiry, signature] = parts as [string, string, string];
  if (version !== "v1") return { ok: false, reason: "unknown session token version" };
  if (!/^\d{1,15}$/.test(expiry)) return { ok: false, reason: "malformed session token" };

  const expected = await hmac(secret, `${version}.${expiry}`);
  if (!constantTimeEquals(signature, expected)) return { ok: false, reason: "bad session signature" };

  const expiresAt = Number(expiry) * 1000;
  if (expiresAt <= nowMs) return { ok: false, reason: "session expired" };
  // A token cannot outlive the maximum lifetime even if the signing secret ever leaked a long one.
  if (expiresAt - nowMs > SESSION_TTL_MS) return { ok: false, reason: "session lifetime out of range" };
  return { ok: true, expiresAt };
}

// ---------------------------------------------------------------------------- cookies

/** Read one cookie out of a raw `Cookie` header. Returns undefined when it is not there. */
export function readCookie(cookieHeader: string | null | undefined, name: string): string | undefined {
  if (!cookieHeader) return undefined;
  for (const part of cookieHeader.split(";")) {
    const index = part.indexOf("=");
    if (index < 0) continue;
    if (part.slice(0, index).trim() !== name) continue;
    return decodeURIComponent(part.slice(index + 1).trim());
  }
  return undefined;
}

/**
 * The `Set-Cookie` value for a session. `HttpOnly` keeps it out of page JavaScript, `SameSite=Lax`
 * keeps it off cross-site POSTs, `Path=/` scopes it to the whole app, and `Secure` is set on any
 * real deployment (it is omitted on plain-HTTP localhost so `npm run dev` still works).
 */
export function sessionCookieHeader(token: string, secure: boolean, ttlMs: number = SESSION_TTL_MS): string {
  const attributes = [
    `${SESSION_COOKIE}=${encodeURIComponent(token)}`,
    "Path=/",
    "HttpOnly",
    "SameSite=Lax",
    `Max-Age=${Math.floor(ttlMs / 1000)}`,
  ];
  if (secure) attributes.push("Secure");
  return attributes.join("; ");
}

/** The `Set-Cookie` value that removes a session. */
export function clearedCookieHeader(secure: boolean): string {
  const attributes = [`${SESSION_COOKIE}=`, "Path=/", "HttpOnly", "SameSite=Lax", "Max-Age=0"];
  if (secure) attributes.push("Secure");
  return attributes.join("; ");
}

// ---------------------------------------------------------------------------- the decision

export type Decision =
  | { allow: true }
  /** The door is shut because nobody is signed in. */
  | { allow: false; kind: "unauthenticated"; reason: string }
  /** The door is shut because it was never configured. Failing closed, loudly. */
  | { allow: false; kind: "unconfigured"; reason: string };

/**
 * May this request be served? The single decision every entry point asks.
 *
 * `middleware.ts` asks it for every matched path, and each paid route handler asks it again before
 * calling the Python service. Two layers, one implementation: a mistake in the middleware matcher
 * cannot by itself reopen a paid route.
 */
export async function authorize(input: {
  pathname: string;
  cookieHeader?: string | null;
  nowMs?: number;
  env?: Record<string, string | undefined>;
}): Promise<Decision> {
  if (isOpenPath(input.pathname)) return { allow: true };

  const config = sessionConfig(input.env ?? process.env);
  if (!config.ok) return { allow: false, kind: "unconfigured", reason: config.reason };

  const token = readCookie(input.cookieHeader, SESSION_COOKIE);
  const check = await verifyToken(config.secret, token, input.nowMs ?? Date.now());
  if (!check.ok) {
    return {
      allow: false,
      kind: "unauthenticated",
      reason:
        "This deployment runs paid research agents, so it requires a sign-in. Open /login and enter " +
        "the access password.",
    };
  }
  return { allow: true };
}

/**
 * Should the session cookie carry `Secure`?
 *
 * On Vercel the TLS terminates at the edge, so `request.url` can read as `http:` on a site that is
 * https-only; `x-forwarded-proto` is what the platform actually sets. A production build is treated as
 * secure regardless, so a missing header can only ever make the cookie *stricter*, never looser. Plain
 * `npm run dev` on localhost is the one case that gets a non-`Secure` cookie, which is what lets the
 * local sign-in work over http.
 */
export function isSecureRequest(request: Request): boolean {
  const forwarded = request.headers.get("x-forwarded-proto");
  if (forwarded && forwarded.split(",")[0]?.trim() === "https") return true;
  if (process.env["NODE_ENV"] === "production") return true;
  try {
    return new URL(request.url).protocol === "https:";
  } catch {
    return true;
  }
}

/** The 401/503 body every refusal uses — the same `{error: UiError}` shape the proxy routes send. */
export function refusalResponse(decision: Extract<Decision, { allow: false }>): Response {
  const status = decision.kind === "unconfigured" ? 503 : 401;
  return Response.json(
    { error: { message: decision.reason, status } },
    {
      status,
      headers: {
        // Not WWW-Authenticate: Basic — a browser basic-auth prompt is not the form on /login.
        "Cache-Control": "no-store",
      },
    },
  );
}

/**
 * The guard a paid route handler calls first: `null` means carry on, a `Response` means stop.
 *
 * ```ts
 * const refusal = await requireSession(request);
 * if (refusal) return refusal;
 * ```
 */
export async function requireSession(request: Request): Promise<Response | null> {
  const decision = await authorize({
    pathname: new URL(request.url).pathname,
    cookieHeader: request.headers.get("cookie"),
  });
  return decision.allow ? null : refusalResponse(decision);
}
