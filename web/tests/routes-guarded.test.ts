/**
 * Every route handler is either on the open list or guarded — enumerated, not listed by hand.
 *
 * A correct decision function is no use to a route that never asks it. This file walks `app/api/` on
 * disk, so a route handler added in six months with no `requireUser` fails the suite instead of
 * quietly becoming the next open proxy. CLAUDE.md asks for exactly this shape: enumerate, do not
 * maintain a hand-written list.
 *
 * It reads source text rather than invoking the handlers because a Next.js route handler cannot be
 * imported outside the framework. The end-to-end proof that the wiring works is the `curl`
 * transcript; this is the proof that no route is missing from it.
 */

import assert from "node:assert/strict";
import { readFileSync, readdirSync, statSync } from "node:fs";
import { dirname, join, relative, sep } from "node:path";
import { fileURLToPath } from "node:url";
import { describe, it } from "node:test";

import { demoMode } from "../lib/demo.ts";
import { isOpenPath } from "../lib/routes.ts";

const webRoot = join(dirname(fileURLToPath(import.meta.url)), "..");

/** Every `route.ts` under `app/`, as the URL path it serves. */
function routeFiles(directory: string): { file: string; pathname: string }[] {
  const found: { file: string; pathname: string }[] = [];
  for (const entry of readdirSync(directory)) {
    const full = join(directory, entry);
    if (statSync(full).isDirectory()) {
      found.push(...routeFiles(full));
    } else if (entry === "route.ts" || entry === "route.tsx") {
      const segments = relative(join(webRoot, "app"), dirname(full)).split(sep).filter(Boolean);
      // `[agent]` is a parameter; any concrete value stands in for the purpose of the open-list test.
      found.push({
        file: relative(webRoot, full),
        pathname: `/${segments.map((part) => (part.startsWith("[") ? "x" : part)).join("/")}`,
      });
    }
  }
  return found;
}

const routes = routeFiles(join(webRoot, "app"));

/**
 * One file's source with its comments removed.
 *
 * Every assertion below reads source text, and this repository writes long explanatory comments. A
 * check for `requireUser(` or for a gated bypass that matched the *prose describing* the guard
 * would pass a file whose guard had been deleted and whose comment still said it was there — which is
 * not a hypothetical: an earlier version of the middleware test passed with the bypass mutated to an
 * unconditional `return`, because the doc comment above it mentioned `demoMode().demo`. So the code is
 * read, and the commentary about the code is not.
 *
 * `://` is left alone so a URL in a string survives; a trailing `// note` on a line of code is
 * stripped with the rest.
 */
function code(file: string): string {
  return readFileSync(join(webRoot, file), "utf8")
    .replace(/\/\*[\s\S]*?\*\//g, "")
    .split("\n")
    .map((line) => line.replace(/(^|[^:])\/\/.*$/, "$1"))
    .join("\n");
}

describe("requireUser fails closed on a missing token", () => {
  // Structural, because `auth()` cannot be driven from a plain Node test without Clerk's runtime.
  // The property is narrow and worth pinning: Clerk's `getToken()` can return null for a signed-in
  // session (a refresh in flight), and treating that as "carry on without a token" would send the
  // request upstream as the UI's machine key with nobody attached -- the run would be filed under
  // `user_id = NULL`, metered against the shared bucket, and then be unreadable by the person who
  // started it, whose next poll does carry a token.
  const source = code("lib/auth.ts");

  it("refuses when getToken() yields nothing", () => {
    assert.match(
      source,
      /const\s+token\s*=\s*await\s+getToken\(\)\s*;\s*if\s*\(\s*!\s*token\s*\)\s*return\s+refusalResponse/,
      "lib/auth.ts must refuse a null session token, not fall back to the machine key alone",
    );
  });

  it("does not type the forwarded token as nullable, which is how the fall-back crept in", () => {
    assert.doesNotMatch(
      source,
      /token\s*:\s*string\s*\|\s*null/,
      "SignedInUser.token must be `string`: a nullable type here is the fall-back this test forbids",
    );
  });

  it("still refuses when there is no user at all", () => {
    assert.match(source, /if\s*\(\s*!\s*userId\s*\)\s*return\s+refusalResponse\(\)/);
  });
});

describe("every API route is guarded or deliberately open", () => {
  it("finds the route handlers at all (a silent empty list would pass everything)", () => {
    // Four today: the agent listing, the run, the health probe and the run permalink. A floor
    // rather than an equality, so adding a route does not fail this; the point is that a walk
    // returning nothing would otherwise pass every assertion below by having none to make.
    assert.equal(routes.length >= 4, true, `expected at least 4 route handlers, found ${routes.length}`);
  });

  for (const route of routes) {
    it(`${route.pathname} (${route.file})`, () => {
      const source = code(route.file);
      const asksForSession = /requireUser\s*\(/.test(source);
      const open = isOpenPath(route.pathname);

      if (open) {
        // ACCEPTED TWIN side: an open route is allowed to have no guard, and must not need one —
        // but it must also never attach the API key, or "open" would mean "open and paid".
        assert.equal(
          /BIOAGENTS_API_KEY|callApi\s*\(|streamApi\s*\(/.test(source),
          false,
          `${route.file} is on the open list but calls the paid API. Either guard it or stop calling it.`,
        );
        return;
      }

      assert.equal(
        asksForSession,
        true,
        `${route.file} serves ${route.pathname}, which is not on the open list in lib/routes.ts, ` +
          "and does not call requireUser(). Add the guard, or add the path to OPEN_PATHS if it " +
          "genuinely costs nothing.",
      );
    });
  }
});

describe("the middleware layer is wired up", () => {
  it("proxy.ts wraps clerkMiddleware, asks who is calling, and matches more than the api prefix", () => {
    const source = code("proxy.ts");
    // Wrapping alone protects nothing -- `clerkMiddleware()` with no handler only makes `auth()`
    // available -- so the decision has to be here as well as the wrapper.
    assert.match(source, /clerkMiddleware\s*\(/);
    assert.match(source, /await auth\s*\(\s*\)/);
    assert.match(source, /isOpenPath\s*\(/);
    assert.match(source, /matcher/);
  });

  it("no route handler is excluded from the middleware matcher by name", () => {
    const source = code("proxy.ts");
    // The matcher may exclude Next's static output; it must not carve out an app route.
    assert.equal(/api\\?\/agents/.test(source), false, "a paid route must not be excluded by the matcher");
    assert.equal(/api\\?\/runs/.test(source), false, "a paid route must not be excluded by the matcher");
  });

  it("the middleware's demo bypass reads the switch, and every allow is conditional", () => {
    const source = code("proxy.ts");
    assert.match(
      source,
      /if\s*\(\s*demoMode\(\)\.demo\s*\)\s*return\s*;/,
      "the proxy's demo bypass must read the switch, not a hardcoded flag",
    );
    // Inside a `clerkMiddleware` handler a bare `return;` is the allow: returning nothing lets the
    // request continue to the route. The mutation this exists for is `if (demoMode().demo) return;`
    // becoming an unconditional `return;`, which opens every paid route in a configured deployment.
    // So every bare return in this file has to be guarded by a condition on the same line.
    for (const line of source.split("\n")) {
      const trimmed = line.trim();
      if (!/(^|[^.\w])return\s*;/.test(trimmed)) continue;
      assert.match(
        trimmed,
        /^if\s*\(/,
        `proxy.ts lets a request through unconditionally: ${trimmed}`,
      );
    }
  });
});

/**
 * Demo mode is open **because it is free**, and this says so in a form that fails if it stops being
 * true. The question the enumeration below answers is not "is the password still there" — that is the
 * block above — but "can a demo branch ever be the thing standing between a stranger and a paid call".
 *
 * The invariant: a route that can reach `callApi` calls `requireUser`, whether or not it also has a
 * demo branch. A demo branch may come *before* the guard (it returns early, so the guard is not
 * reached) but may never *replace* it, because `demoMode()` returning false must drop the request
 * straight onto the account check with nothing in between.
 */
describe("the demo branches are open because they are free, not because the door was removed", () => {
  const paid = routes.filter((route) => {
    const source = code(route.file);
    return /callApi\s*\(|streamApi\s*\(/.test(source);
  });

  it("finds the paid routes at all", () => {
    assert.equal(paid.length >= 3, true, `expected at least 3 routes that call the paid API, found ${paid.length}`);
  });

  for (const route of paid) {
    it(`${route.pathname} keeps requireUser() even though it has a demo branch`, () => {
      const source = code(route.file);
      assert.match(
        source,
        /requireUser\s*\(/,
        `${route.file} can reach the paid API and must keep its account guard`,
      );
      // A route that can serve a committed fixture must *ask the switch* and must act on its
      // answer. The test keys off the fixtures, not off the word `demoMode`, on purpose: deleting
      // the `demoMode()` call while leaving the fixture branch in place — `if (true) { ...serve the
      // sample... }` — is precisely the "fake a live deployment" failure, and a check that looked
      // for `demoMode` would be deleted along with it and pass.
      const servesFixtures = /DEMO_RUNS|DEMO_AGENTS|demoRunById|demoRunByAgent|demoAgentsEnvelope/.test(
        source,
      );
      if (servesFixtures) {
        assert.match(
          source,
          /demoMode\s*\(\s*\)/,
          `${route.file} can serve a committed fixture but never calls demoMode(): it would serve ` +
            "samples in a configured deployment, which is faking a live deployment.",
        );
        assert.match(
          source,
          /mode\.demo|demoMode\(\)\.demo/,
          `${route.file} calls demoMode() but does not branch on its answer`,
        );
      }
    });
  }

  /**
   * The open pages, held to the reason they are open.
   *
   * `lib/routes.ts` opens `/about`, `/examples` and `/examples/<id>` on the claim that they cannot
   * spend anything. That claim has a structural form, and this is it: the pages must not reach
   * `callApi` and must not name `BIOAGENTS_API_KEY`. `lib/server-api.ts` is the only module in the
   * app that reads that variable for a request (`lib/demo.ts` reads it too, but only to decide
   * whether a backend exists — it attaches it to nothing), so a page that mentions it is a page that
   * has grown a way to call the paid service.
   */
  const openPages: readonly string[] = [
    join("app", "about", "page.tsx"),
    join("app", "examples", "page.tsx"),
    join("app", "examples", "[runId]", "page.tsx"),
  ];

  for (const page of openPages) {
    it(`${page} is open, and reaches no paid API to justify it`, () => {
      const source = code(page);
      assert.equal(
        /callApi\s*\(/.test(source),
        false,
        `${page} is reachable without a session and calls callApi: that is a stranger spending money.`,
      );
      assert.equal(
        /BIOAGENTS_API_KEY/.test(source),
        false,
        `${page} is reachable without a session and names the API key.`,
      );
      assert.equal(
        /server-api/.test(source),
        false,
        `${page} imports lib/server-api.ts, the one module that attaches the key.`,
      );
    });
  }

  it("ACCEPTED TWIN: those same pages really are on the open list", () => {
    // Without this the block above would pass just as well if the pages were closed, which is the
    // opposite of what it is meant to be checking.
    for (const path of ["/about", "/examples", "/examples/demo-dock-scores"]) {
      assert.equal(isOpenPath(path), true, `${path} must be open`);
    }
  });

  it("a demo route serves no key and makes no call: the switch is off in a configured deployment", () => {
    // The code-level proof that `DEMO_MODE` off plus a configured backend is exactly today's
    // behaviour. If this ever returned `{demo: true}`, every demo branch above would fire in
    // production and the UI would silently show fixtures instead of results.
    assert.deepEqual(
      demoMode({
        NEXT_PUBLIC_API_BASE_URL: "https://bioagents.example.com",
        BIOAGENTS_API_KEY: "a-server-side-key-value",
      }),
      { demo: false },
    );
  });
});
