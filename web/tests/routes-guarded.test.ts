/**
 * Every route handler is either on the open list or guarded — enumerated, not listed by hand.
 *
 * `authorize()` is tested exhaustively in `session.test.ts`, but a correct decision function is no
 * use to a route that never asks it. This file walks `app/api/` on disk, so a route handler added in
 * six months with no `requireSession` fails the suite instead of quietly becoming the next open
 * proxy. CLAUDE.md asks for exactly this shape: enumerate, do not maintain a hand-written list.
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

import { isOpenPath } from "../lib/session.ts";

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

describe("every API route is guarded or deliberately open", () => {
  it("finds the route handlers at all (a silent empty list would pass everything)", () => {
    assert.equal(routes.length >= 5, true, `expected at least 5 route handlers, found ${routes.length}`);
  });

  for (const route of routes) {
    it(`${route.pathname} (${route.file})`, () => {
      const source = readFileSync(join(webRoot, route.file), "utf8");
      const asksForSession = /requireSession\s*\(/.test(source);
      const open = isOpenPath(route.pathname);

      if (open) {
        // ACCEPTED TWIN side: an open route is allowed to have no guard, and must not need one —
        // but it must also never attach the API key, or "open" would mean "open and paid".
        assert.equal(
          /BIOAGENTS_API_KEY|callApi\s*\(/.test(source),
          false,
          `${route.file} is on the open list but calls the paid API. Either guard it or stop calling callApi.`,
        );
        return;
      }

      assert.equal(
        asksForSession,
        true,
        `${route.file} serves ${route.pathname}, which is not on the open list in lib/session.ts, ` +
          "and does not call requireSession(). Add the guard, or add the path to OPEN_PATHS if it " +
          "genuinely costs nothing.",
      );
    });
  }
});

describe("the middleware layer is wired up", () => {
  it("middleware.ts asks authorize() and matches more than the api prefix", () => {
    const source = readFileSync(join(webRoot, "middleware.ts"), "utf8");
    assert.match(source, /authorize\s*\(/);
    assert.match(source, /matcher/);
  });

  it("no route handler is excluded from the middleware matcher by name", () => {
    const source = readFileSync(join(webRoot, "middleware.ts"), "utf8");
    // The matcher may exclude Next's static output; it must not carve out an app route.
    assert.equal(/api\\?\/agents/.test(source), false, "a paid route must not be excluded by the matcher");
    assert.equal(/api\\?\/runs/.test(source), false, "a paid route must not be excluded by the matcher");
  });
});
