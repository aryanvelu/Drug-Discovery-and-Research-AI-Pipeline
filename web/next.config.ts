import type { NextConfig } from "next";

/**
 * Nothing here needs to know the API key: every call to the Python service goes through a route
 * handler in `app/api/`, which reads `BIOAGENTS_API_KEY` at request time on the server.
 */
const nextConfig: NextConfig = {
  reactStrictMode: true,
  // Fail the build on a type error rather than shipping one (this is the default; stated so nobody
  // "fixes" a red build by turning it off).
  typescript: { ignoreBuildErrors: false },
};

export default nextConfig;
