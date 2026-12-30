/**
 * Let Node's own test runner import this app's modules unchanged.
 *
 * Next.js resolves `import { x } from "./limits"` without a file extension; Node's ESM loader does
 * not. Rather than rewrite every import in the application to suit the tests — which would be the
 * tests changing the code they are meant to check — this hook retries a failed relative resolution
 * with `.ts` and `.tsx` appended. Node 22.18+/24 strips the types itself, so no compiler, no bundler
 * and no test framework is involved, and `web/` gains no dependency.
 *
 * It is used only by `npm test` (`--import ./tests/ts-resolve.mjs`), never by the build.
 */

import { registerHooks } from "node:module";

registerHooks({
  resolve(specifier, context, nextResolve) {
    try {
      return nextResolve(specifier, context);
    } catch (error) {
      if (!specifier.startsWith(".")) throw error;
      for (const extension of [".ts", ".tsx", "/index.ts"]) {
        try {
          return nextResolve(`${specifier}${extension}`, context);
        } catch {
          // Try the next candidate; the original error is thrown below if none work.
        }
      }
      throw error;
    }
  },
});
