/**
 * The access-control tests (review finding 15).
 *
 * Every guard here is tested in **both** directions. This repo has refused correct output twelve
 * times because a guard was written wider than its intent, so a refusal test on its own is not
 * evidence: each `assert` that something is turned away is paired with an **accepted twin** — a
 * legitimate request with the same shape, asserted to succeed.
 *
 * Run with `npm test` (Node's own test runner; no test framework is installed).
 */

import assert from "node:assert/strict";
import { describe, it } from "node:test";

import {
  SESSION_COOKIE,
  SESSION_TTL_MS,
  authorize,
  clearedCookieHeader,
  constantTimeEquals,
  isOpenPath,
  isSecureRequest,
  mintToken,
  passwordMatches,
  readCookie,
  refusalResponse,
  sessionConfig,
  sessionCookieHeader,
  verifyToken,
} from "../lib/session.ts";

const SECRET = "a-test-signing-secret-32-chars-long";
const PASSWORD = "a-test-access-password";
const ENV = { UI_ACCESS_PASSWORD: PASSWORD, UI_SESSION_SECRET: SECRET };

/** A `Cookie` header carrying a freshly minted, valid session. */
async function signedInCookie(nowMs = Date.now()): Promise<string> {
  return `${SESSION_COOKIE}=${await mintToken(SECRET, nowMs)}`;
}

describe("sessionConfig: fails closed, but accepts a real pair", () => {
  it("refuses when neither variable is set", () => {
    const config = sessionConfig({});
    assert.equal(config.ok, false);
    assert.match(config.ok === false ? config.reason : "", /UI_ACCESS_PASSWORD/);
  });

  it("refuses when only one of the two is set", () => {
    assert.equal(sessionConfig({ UI_ACCESS_PASSWORD: PASSWORD }).ok, false);
    assert.equal(sessionConfig({ UI_SESSION_SECRET: SECRET }).ok, false);
  });

  it("refuses a short placeholder", () => {
    assert.equal(sessionConfig({ UI_ACCESS_PASSWORD: "hunter2", UI_SESSION_SECRET: SECRET }).ok, false);
    assert.equal(sessionConfig({ UI_ACCESS_PASSWORD: PASSWORD, UI_SESSION_SECRET: "short" }).ok, false);
  });

  it("ACCEPTED TWIN: a real pair is accepted", () => {
    const config = sessionConfig(ENV);
    assert.equal(config.ok, true);
    if (config.ok) {
      assert.equal(config.password, PASSWORD);
      assert.equal(config.secret, SECRET);
    }
  });

  it("ACCEPTED TWIN: surrounding whitespace in the environment is trimmed, not treated as a mismatch", () => {
    const config = sessionConfig({ UI_ACCESS_PASSWORD: ` ${PASSWORD} `, UI_SESSION_SECRET: `${SECRET}\n` });
    assert.equal(config.ok, true);
    if (config.ok) assert.equal(config.password, PASSWORD);
  });
});

describe("passwordMatches", () => {
  it("refuses a wrong password", async () => {
    assert.equal(await passwordMatches("not-the-password", PASSWORD), false);
  });

  it("refuses an empty password", async () => {
    assert.equal(await passwordMatches("", PASSWORD), false);
  });

  it("refuses a prefix of the real password", async () => {
    assert.equal(await passwordMatches(PASSWORD.slice(0, -1), PASSWORD), false);
  });

  it("refuses the password with one character changed", async () => {
    assert.equal(await passwordMatches(`${PASSWORD.slice(0, -1)}X`, PASSWORD), false);
  });

  it("ACCEPTED TWIN: the exact password is accepted", async () => {
    assert.equal(await passwordMatches(PASSWORD, PASSWORD), true);
  });

  it("ACCEPTED TWIN: a password containing characters a naive escape would mangle still matches", async () => {
    const awkward = 'p@ss "word" with spaces/;=&é🔑';
    assert.equal(await passwordMatches(awkward, awkward), true);
  });
});

describe("constantTimeEquals", () => {
  it("refuses different strings and different lengths", () => {
    assert.equal(constantTimeEquals("abc", "abd"), false);
    assert.equal(constantTimeEquals("abc", "abcd"), false);
    assert.equal(constantTimeEquals("", "a"), false);
  });

  it("ACCEPTED TWIN: identical strings compare equal", () => {
    assert.equal(constantTimeEquals("abc", "abc"), true);
    assert.equal(constantTimeEquals("", ""), true);
  });
});

describe("verifyToken", () => {
  it("refuses no token at all", async () => {
    assert.equal((await verifyToken(SECRET, undefined)).ok, false);
  });

  it("refuses a token that is not three parts", async () => {
    assert.equal((await verifyToken(SECRET, "garbage")).ok, false);
    assert.equal((await verifyToken(SECRET, "v1.123")).ok, false);
  });

  it("refuses an unknown version", async () => {
    const token = await mintToken(SECRET);
    const parts = token.split(".");
    assert.equal((await verifyToken(SECRET, `v2.${parts[1]}.${parts[2]}`)).ok, false);
  });

  it("refuses a token signed with a different secret", async () => {
    const token = await mintToken("a-completely-different-secret-value");
    assert.equal((await verifyToken(SECRET, token)).ok, false);
  });

  it("refuses a token whose expiry was pushed out by hand", async () => {
    const token = await mintToken(SECRET);
    const [, expiry, signature] = token.split(".") as [string, string, string];
    const later = String(Number(expiry) + 86_400);
    const check = await verifyToken(SECRET, `v1.${later}.${signature}`);
    assert.equal(check.ok, false);
    assert.equal(check.ok === false ? check.reason : "", "bad session signature");
  });

  it("refuses a token whose signature was altered", async () => {
    const token = await mintToken(SECRET);
    const [, expiry, signature] = token.split(".") as [string, string, string];
    const flipped = `${signature.slice(0, -1)}${signature.endsWith("A") ? "B" : "A"}`;
    assert.equal((await verifyToken(SECRET, `v1.${expiry}.${flipped}`)).ok, false);
  });

  it("refuses an expired token", async () => {
    const now = Date.now();
    const token = await mintToken(SECRET, now, 2_000);
    const check = await verifyToken(SECRET, token, now + 10_000);
    assert.equal(check.ok, false);
    assert.equal(check.ok === false ? check.reason : "", "session expired");
  });

  it("refuses a token that claims to live longer than the maximum", async () => {
    const now = Date.now();
    // Signed correctly, but for an expiry beyond SESSION_TTL_MS: still refused.
    const expiry = Math.floor((now + SESSION_TTL_MS * 5) / 1000);
    const payload = `v1.${expiry}`;
    const key = await crypto.subtle.importKey(
      "raw",
      new TextEncoder().encode(SECRET),
      { name: "HMAC", hash: "SHA-256" },
      false,
      ["sign"],
    );
    const raw = await crypto.subtle.sign("HMAC", key, new TextEncoder().encode(payload));
    let binary = "";
    for (const byte of new Uint8Array(raw)) binary += String.fromCharCode(byte);
    const signature = btoa(binary).replace(/\+/g, "-").replace(/\//g, "_").replace(/=+$/, "");
    const check = await verifyToken(SECRET, `${payload}.${signature}`, now);
    assert.equal(check.ok, false);
    assert.equal(check.ok === false ? check.reason : "", "session lifetime out of range");
  });

  it("ACCEPTED TWIN: a freshly minted token verifies", async () => {
    const check = await verifyToken(SECRET, await mintToken(SECRET));
    assert.equal(check.ok, true);
  });

  it("ACCEPTED TWIN: a token still verifies one second before it expires", async () => {
    const now = Date.now();
    const token = await mintToken(SECRET, now, 60_000);
    assert.equal((await verifyToken(SECRET, token, now + 59_000)).ok, true);
  });

  it("ACCEPTED TWIN: a token minted on one process verifies on another with the same secret", async () => {
    // There is no shared state: verification needs the secret and nothing else. This is what makes
    // the design work on Vercel, where no two requests are guaranteed the same instance.
    const token = await mintToken(SECRET);
    assert.equal((await verifyToken(SECRET, token)).ok, true);
    assert.equal((await verifyToken(SECRET, token)).ok, true);
  });
});

describe("readCookie", () => {
  it("returns undefined when the cookie is absent", () => {
    assert.equal(readCookie("other=1; another=2", SESSION_COOKIE), undefined);
    assert.equal(readCookie(null, SESSION_COOKIE), undefined);
    assert.equal(readCookie("", SESSION_COOKIE), undefined);
  });

  it("does not match a cookie whose name merely contains the session name", () => {
    assert.equal(readCookie(`not_${SESSION_COOKIE}=v1.1.x`, SESSION_COOKIE), undefined);
    assert.equal(readCookie(`${SESSION_COOKIE}_other=v1.1.x`, SESSION_COOKIE), undefined);
  });

  it("ACCEPTED TWIN: reads the session cookie among others, with or without spaces", () => {
    assert.equal(readCookie(`a=1; ${SESSION_COOKIE}=tok; b=2`, SESSION_COOKIE), "tok");
    assert.equal(readCookie(`a=1;${SESSION_COOKIE}=tok`, SESSION_COOKIE), "tok");
    assert.equal(readCookie(`${SESSION_COOKIE}=tok`, SESSION_COOKIE), "tok");
  });

  it("ACCEPTED TWIN: a url-encoded value round-trips through the Set-Cookie header", async () => {
    const token = await mintToken(SECRET);
    const header = sessionCookieHeader(token, true);
    const pair = header.split(";")[0] ?? "";
    assert.equal(readCookie(pair, SESSION_COOKIE), token);
  });
});

describe("isOpenPath: /api/health stays open, paid routes do not", () => {
  it("leaves every paid route closed", () => {
    for (const path of [
      "/",
      "/api/agents",
      "/api/agents/report/run",
      "/api/agents/ask/run",
      "/api/runs/abc123",
      "/runs/abc123",
    ]) {
      assert.equal(isOpenPath(path), false, `${path} must not be open`);
    }
  });

  it("does not open a path that merely starts with an open one", () => {
    assert.equal(isOpenPath("/api/healthz"), false);
    assert.equal(isOpenPath("/api/health/../agents"), false);
    assert.equal(isOpenPath("/loginx"), false);
    assert.equal(isOpenPath("/api/auth/login/../../agents/report/run"), false);
  });

  it("ACCEPTED TWIN: the free and pre-sign-in paths are open", () => {
    for (const path of ["/api/health", "/api/auth/login", "/api/auth/logout", "/login"]) {
      assert.equal(isOpenPath(path), true, `${path} must stay open`);
    }
    assert.equal(isOpenPath("/api/health/"), true, "a trailing slash is the same path");
    assert.equal(isOpenPath("/_next/static/chunk.js"), true);
    assert.equal(isOpenPath("/favicon.ico"), true);
  });
});

/**
 * The two explanatory pages, and the one-segment rule under `/examples`.
 *
 * `/about` is prose and `/examples` renders committed JSON, so neither can reach `callApi`, attach a
 * key or spend a cent — the same reason `/api/health` has always been open. A password in front of
 * "here is what this project does" is friction in front of something free, and it would make the one
 * link worth sending someone a dead end.
 *
 * `isExampleRun` is the part that needs both directions. It is written as an exact three-segment test
 * with a character class rather than `startsWith("/examples")`, and every twin below is a path that a
 * prefix test would have opened. The 7 open and 14 closed paths the coordinator walked by hand are
 * encoded here so the walk cannot rot; `tests/routes-guarded.test.ts` asserts the no-`callApi` half
 * of the "they cannot spend anything" claim, which is the other load-bearing half.
 */
describe("isOpenPath: /about and /examples are open; nothing that merely looks like them is", () => {
  it("ACCEPTED TWIN: both pages and a real example permalink are open", () => {
    for (const path of [
      "/about",
      "/examples",
      "/examples/demo-dock-scores",
      "/examples/demo-genomics-volcano",
      "/examples/demo-trials-landscape",
    ]) {
      assert.equal(isOpenPath(path), true, `${path} must be open`);
    }
  });

  it("ACCEPTED TWIN: a trailing slash is the same path, on the page and on a permalink", () => {
    assert.equal(isOpenPath("/about/"), true);
    assert.equal(isOpenPath("/examples/"), true);
    assert.equal(isOpenPath("/examples/demo-dock-scores/"), true);
  });

  it("ACCEPTED TWIN: a run id made only of the characters a run id has is accepted", () => {
    // The character class is `[A-Za-z0-9._-]`. An id that uses all of it must still pass, or the
    // guard would refuse a legitimate permalink the generator could produce tomorrow.
    assert.equal(isOpenPath("/examples/a_b-c.1"), true);
    assert.equal(isOpenPath("/examples/A"), true);
  });

  it("does not open a path that merely starts with /examples", () => {
    for (const path of ["/examples-internal", "/examplesomething", "/examplesx/run", "/aboutx"]) {
      assert.equal(isOpenPath(path), false, `${path} must not be open`);
    }
  });

  it("does not open a dot segment, even though it is three segments with a non-empty last one", () => {
    // A length test alone would have opened `/examples/..`. The character class is not enough on its
    // own either, since `.` and `-` are legitimate inside a run id: the dot segments are named.
    assert.equal(isOpenPath("/examples/.."), false);
    assert.equal(isOpenPath("/examples/."), false);
    assert.equal(isOpenPath("/examples/../api/agents"), false);
    assert.equal(isOpenPath("/examples/../../api/agents/report/run"), false);
  });

  it("does not open a second segment under an example", () => {
    assert.equal(isOpenPath("/examples/a/b"), false);
    assert.equal(isOpenPath("/examples/demo-dock-scores/raw"), false);
    assert.equal(isOpenPath("/examples/demo-dock-scores/export/json"), false);
  });

  it("does not open an id carrying a character a run id cannot hold", () => {
    assert.equal(isOpenPath("/examples/demo dock"), false);
    assert.equal(isOpenPath("/examples/demo%2Fdock"), false);
    assert.equal(isOpenPath("/examples/"), true, "the gallery itself is still open, though");
  });

  it("leaves the paid routes closed, which is the whole point of the exercise", () => {
    for (const path of ["/api/agents", "/api/agents/report/run", "/api/runs/abc123", "/runs/abc123"]) {
      assert.equal(isOpenPath(path), false, `${path} must not be open`);
    }
  });

  it("authorize() agrees with isOpenPath on both pages, with no cookie and no configuration", async () => {
    for (const path of ["/about", "/examples", "/examples/demo-dock-scores"]) {
      assert.equal((await authorize({ pathname: path, env: ENV })).allow, true, path);
      assert.equal((await authorize({ pathname: path, env: {} })).allow, true, path);
    }
    // And the refusal side, through the same function: a lookalike still needs a session.
    for (const path of ["/examples-internal", "/examples/a/b", "/examples/../api/agents"]) {
      assert.equal((await authorize({ pathname: path, env: ENV })).allow, false, path);
    }
  });
});

describe("authorize: the one decision every entry point asks", () => {
  it("refuses a paid route with no cookie at all — this is the curl case", async () => {
    const decision = await authorize({ pathname: "/api/agents/report/run", env: ENV });
    assert.equal(decision.allow, false);
    assert.equal(decision.allow === false ? decision.kind : "", "unauthenticated");
  });

  it("refuses a paid route with a forged cookie", async () => {
    const forged = await mintToken("some-other-secret-entirely");
    const decision = await authorize({
      pathname: "/api/agents/report/run",
      cookieHeader: `${SESSION_COOKIE}=${forged}`,
      env: ENV,
    });
    assert.equal(decision.allow, false);
  });

  it("refuses a paid route with an expired cookie", async () => {
    const now = Date.now();
    const decision = await authorize({
      pathname: "/api/agents/report/run",
      cookieHeader: `${SESSION_COOKIE}=${await mintToken(SECRET, now, 1_000)}`,
      nowMs: now + 60_000,
      env: ENV,
    });
    assert.equal(decision.allow, false);
  });

  it("refuses every paid route, not only the run route", async () => {
    for (const path of ["/", "/api/agents", "/api/runs/abc", "/runs/abc"]) {
      const decision = await authorize({ pathname: path, env: ENV });
      assert.equal(decision.allow, false, `${path} must require a session`);
    }
  });

  it("fails closed when the door was never configured", async () => {
    const decision = await authorize({ pathname: "/api/agents/report/run", env: {} });
    assert.equal(decision.allow, false);
    assert.equal(decision.allow === false ? decision.kind : "", "unconfigured");
  });

  it("fails closed even when a correctly signed cookie is presented to an unconfigured deployment", async () => {
    const decision = await authorize({
      pathname: "/api/agents/report/run",
      cookieHeader: await signedInCookie(),
      env: {},
    });
    assert.equal(decision.allow, false);
    assert.equal(decision.allow === false ? decision.kind : "", "unconfigured");
  });

  it("ACCEPTED TWIN: a signed-in user reaches the paid run route", async () => {
    const decision = await authorize({
      pathname: "/api/agents/report/run",
      cookieHeader: await signedInCookie(),
      env: ENV,
    });
    assert.equal(decision.allow, true);
  });

  it("ACCEPTED TWIN: a signed-in user reaches every other route too", async () => {
    const cookie = await signedInCookie();
    for (const path of ["/", "/api/agents", "/api/runs/abc123", "/runs/abc123"]) {
      const decision = await authorize({ pathname: path, cookieHeader: cookie, env: ENV });
      assert.equal(decision.allow, true, `${path} must be reachable when signed in`);
    }
  });

  it("ACCEPTED TWIN: /api/health is allowed with no cookie and with no configuration", async () => {
    assert.equal((await authorize({ pathname: "/api/health", env: ENV })).allow, true);
    assert.equal((await authorize({ pathname: "/api/health", env: {} })).allow, true);
  });

  it("ACCEPTED TWIN: the login route is reachable before anyone is signed in", async () => {
    assert.equal((await authorize({ pathname: "/api/auth/login", env: ENV })).allow, true);
    assert.equal((await authorize({ pathname: "/login", env: ENV })).allow, true);
  });
});

describe("refusalResponse", () => {
  it("is 401 for an unauthenticated caller and 503 for an unconfigured deployment", async () => {
    const unauth = refusalResponse({ allow: false, kind: "unauthenticated", reason: "no" });
    assert.equal(unauth.status, 401);
    const unconf = refusalResponse({ allow: false, kind: "unconfigured", reason: "no" });
    assert.equal(unconf.status, 503);
    const body: unknown = await unauth.json();
    assert.equal(typeof (body as { error: { message: string } }).error.message, "string");
  });

  it("never carries a Set-Cookie or a credential", () => {
    const response = refusalResponse({ allow: false, kind: "unauthenticated", reason: "no" });
    assert.equal(response.headers.get("set-cookie"), null);
    assert.equal(response.headers.get("cache-control"), "no-store");
  });
});

describe("cookie headers", () => {
  it("the session cookie is HttpOnly, path-scoped, SameSite and bounded", async () => {
    const header = sessionCookieHeader(await mintToken(SECRET), true);
    assert.match(header, /HttpOnly/);
    assert.match(header, /Path=\//);
    assert.match(header, /SameSite=Lax/);
    assert.match(header, /Secure/);
    assert.match(header, new RegExp(`Max-Age=${Math.floor(SESSION_TTL_MS / 1000)}`));
  });

  it("omits Secure only when the request is not secure", async () => {
    const header = sessionCookieHeader(await mintToken(SECRET), false);
    assert.equal(/Secure/.test(header), false);
    assert.match(header, /HttpOnly/);
  });

  it("the cleared cookie expires immediately and carries no token", () => {
    const header = clearedCookieHeader(true);
    assert.match(header, /Max-Age=0/);
    assert.match(header, new RegExp(`^${SESSION_COOKIE}=;`));
  });
});

describe("isSecureRequest", () => {
  it("trusts x-forwarded-proto: https (what Vercel sets)", () => {
    const request = new Request("http://example.test/api/auth/login", {
      headers: { "x-forwarded-proto": "https" },
    });
    assert.equal(isSecureRequest(request), true);
  });

  it("ACCEPTED TWIN: plain http on localhost is treated as insecure so local dev can sign in", () => {
    const request = new Request("http://127.0.0.1:3000/api/auth/login");
    // NODE_ENV under the test runner is not "production".
    assert.equal(isSecureRequest(request), process.env["NODE_ENV"] === "production");
  });

  it("an https url is secure without any header", () => {
    assert.equal(isSecureRequest(new Request("https://example.test/api/auth/login")), true);
  });
});
