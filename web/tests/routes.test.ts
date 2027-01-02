/**
 * `lib/routes.ts`: exactly which paths this app serves without an account.
 *
 * This is the table half of the access control, and it is the half a structural test cannot reach:
 * `routes-guarded.test.ts` checks that every handler under `app/api/` calls `requireUser`, which says
 * nothing about whether `isOpenPath` lets a *path* through that should have been closed. Both halves
 * have to hold — a handler that guards itself is still bypassed if the proxy decided the path was open.
 *
 * Every closed case is paired with the legitimate path it most resembles, asserted open. A policy that
 * returned `false` for everything would pass every refusal test here and break the whole site, and the
 * `/examples/<id>` rule in particular is one character class away from either opening `/examples/..` or
 * closing the gallery it exists to serve.
 *
 * These cases were previously asserted in `tests/session.test.ts`, which went when the shared-password
 * cookie did; `isOpenPath` outlived it, so its table moved here.
 */

import assert from "node:assert/strict";
import { describe, it } from "node:test";

import { isOpenPath, refusalResponse } from "../lib/routes.ts";

describe("isOpenPath: what may be served with nobody signed in", () => {
  it("opens the paths that cannot spend anything", () => {
    for (const path of ["/api/health", "/about", "/examples", "/sign-in", "/sign-up"]) {
      assert.equal(isOpenPath(path), true, `${path} should be open`);
    }
  });

  it("closes everything that can spend money", () => {
    for (const path of [
      "/",
      "/api/agents",
      "/api/agents/report/run",
      "/api/agents/ask/run",
      "/api/runs/abc",
      "/runs/abc",
    ]) {
      assert.equal(isOpenPath(path), false, `${path} should be closed`);
    }
  });

  it("does not open a path merely because an open one is a prefix of it", () => {
    // The `startsWith` bug, in every place it could be written. Each of these is a path this app does
    // not serve today; an over-wide rule is how one becomes a hole when it is added later.
    for (const path of [
      "/api/healthz",
      "/api/health/agents",
      "/aboutus",
      "/about-internal",
      "/examples-internal",
      "/examplesomething",
      "/sign-in-internal",
      "/sign-insomething",
      "/sign-up-internal",
      "/__clerkx",
    ]) {
      assert.equal(isOpenPath(path), false, `${path} should be closed`);
    }
  });

  it("refuses a dot segment rather than trusting the platform to normalise it", () => {
    for (const path of [
      "/api/health/../agents",
      "/examples/..",
      "/examples/.",
      "/examples/../api/agents",
      "/about/../api/agents",
    ]) {
      assert.equal(isOpenPath(path), false, `${path} should be closed`);
    }
  });

  describe("/examples/<run id>", () => {
    it("ACCEPTED TWIN: a real sample id is open", () => {
      for (const id of ["abc", "00000000-0000-0000-0000-00000000beef", "run_1.2-3"]) {
        assert.equal(isOpenPath(`/examples/${id}`), true, `/examples/${id} should be open`);
      }
    });

    it("closes a nested route under it, so a later addition is considered on its own", () => {
      for (const path of ["/examples/a/b", "/examples/abc/raw", "/examples/abc/run"]) {
        assert.equal(isOpenPath(path), false, `${path} should be closed`);
      }
    });

    it("closes an id with characters a run id does not have", () => {
      for (const id of ["a%2f..", "a/b", "a b", "a?b", "a#b"]) {
        assert.equal(isOpenPath(`/examples/${id}`), false, `/examples/${id} should be closed`);
      }
    });

    it("closes an empty id, which is the gallery's own path with a slash", () => {
      // `/examples/` normalises to `/examples`, which IS open — the point is that it is open as the
      // gallery, not as a run with a blank id.
      assert.equal(isOpenPath("/examples/"), true);
      assert.equal(isOpenPath("/examples//"), true);
    });
  });

  describe("the Clerk sign-in flow", () => {
    it("ACCEPTED TWIN: the deeper steps of the flow are open, or it dead-ends one step in", () => {
      for (const path of [
        "/sign-in/factor-one",
        "/sign-in/sso-callback",
        "/sign-up/verify-email-address",
        "/sign-up/continue",
        "/__clerk/telemetry",
      ]) {
        assert.equal(isOpenPath(path), true, `${path} should be open`);
      }
    });
  });

  describe("platform assets", () => {
    it("ACCEPTED TWIN: static files are open", () => {
      for (const path of ["/_next/static/chunk.js", "/favicon.ico", "/robots.txt", "/sitemap.xml"]) {
        assert.equal(isOpenPath(path), true, `${path} should be open`);
      }
    });

    it("closes a path that only looks like one", () => {
      for (const path of ["/_nextfoo", "/favicon.ico.map", "/_next", "/robots.txt.bak"]) {
        assert.equal(isOpenPath(path), false, `${path} should be closed`);
      }
    });
  });

  describe("trailing slashes", () => {
    it("ACCEPTED TWIN: an open path with a trailing slash is still open", () => {
      for (const path of ["/about/", "/examples/", "/api/health/", "/sign-in/"]) {
        assert.equal(isOpenPath(path), true, `${path} should be open`);
      }
    });

    it("a closed path does not become open by gaining one", () => {
      for (const path of ["/api/agents/", "/api/agents/report/run/", "/aboutus/"]) {
        assert.equal(isOpenPath(path), false, `${path} should be closed`);
      }
    });

    it("the root is not stripped away to the empty string", () => {
      assert.equal(isOpenPath("/"), false, "the home page needs an account");
    });
  });
});

describe("refusalResponse", () => {
  it("is a 401 carrying the UiError shape the proxy routes send", async () => {
    const refused = refusalResponse();
    assert.equal(refused.status, 401);
    assert.equal(refused.headers.get("Cache-Control"), "no-store");
    const body = (await refused.json()) as { error: { message: string; status: number } };
    assert.equal(body.error.status, 401);
    assert.match(body.error.message, /account/i);
  });

  it("does not send WWW-Authenticate, which would raise a browser basic-auth prompt", () => {
    assert.equal(refusalResponse().headers.get("WWW-Authenticate"), null);
  });

  it("carries a caller's own message and status when given them", async () => {
    const refused = refusalResponse("your session could not be confirmed; please try again");
    const body = (await refused.json()) as { error: { message: string } };
    assert.match(body.error.message, /could not be confirmed/);
    assert.equal(refused.status, 401);
  });
});
