import type { NextConfig } from "next";

/**
 * Nothing here needs to know the API key: every call to the Python service goes through a route
 * handler in `app/api/`, which reads `BIOAGENTS_API_KEY` at request time on the server.
 */
/**
 * Response headers that apply to every route.
 *
 * They are set here rather than in `vercel.json` so they also hold under `next start`, under Docker
 * and on any other host — a header that exists only on one platform is a header nobody can test. All
 * four are provable with `curl -I` against a local production build.
 *
 * **There is deliberately no Content-Security-Policy here.** A correct CSP for this app needs a
 * per-request nonce threaded through the framework's own inline bootstrap scripts; a hand-written
 * `script-src` would either break hydration or be so loose it asserts a protection it does not give.
 * That is a change to make with a test behind it, not a line to add on the way to a deploy.
 */
const SECURITY_HEADERS: readonly { key: string; value: string }[] = [
  // Never let a browser second-guess a declared content type.
  { key: "X-Content-Type-Options", value: "nosniff" },
  // No framing at all: nothing in this app is meant to be embedded, and clickjacking a form that
  // spends the owner's model budget is the attack that matters.
  { key: "X-Frame-Options", value: "DENY" },
  // A run id or an agent name must not travel to a third-party site in a Referer.
  { key: "Referrer-Policy", value: "strict-origin-when-cross-origin" },
  // This UI asks for none of these, so refuse them for itself and for anything it embeds.
  { key: "Permissions-Policy", value: "camera=(), microphone=(), geolocation=(), interest-cohort=()" },
];

const nextConfig: NextConfig = {
  reactStrictMode: true,
  // Fail the build on a type error rather than shipping one (this is the default; stated so nobody
  // "fixes" a red build by turning it off).
  typescript: { ignoreBuildErrors: false },
  async headers() {
    return [{ source: "/:path*", headers: [...SECURITY_HEADERS] }];
  },
};

export default nextConfig;
