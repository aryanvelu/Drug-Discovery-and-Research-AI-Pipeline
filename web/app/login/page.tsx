import Link from "next/link";
import { LoginForm } from "@/components/LoginForm";
import { demoMode } from "@/lib/demo";
import { sessionConfig } from "@/lib/session";

/** Never cached: whether this deployment is configured is read at request time. */
export const dynamic = "force-dynamic";

/** Only a path inside this app, so a crafted `?next=` cannot bounce anyone off to another site. */
function safeNext(value: string | string[] | undefined): string {
  const candidate = Array.isArray(value) ? value[0] : value;
  if (typeof candidate !== "string") return "/";
  if (!candidate.startsWith("/") || candidate.startsWith("//")) return "/";
  return candidate;
}

export default async function LoginPage({
  searchParams,
}: {
  searchParams: Promise<Record<string, string | string[] | undefined>>;
}) {
  const params = await searchParams;
  const config = sessionConfig();
  const demo = demoMode();

  // Nothing here can spend money, so there is nothing to sign in to. Saying so beats showing a form
  // that no password opens, and beats a silent redirect that leaves someone wondering what they missed.
  if (demo.demo) {
    return (
      <div className="flex max-w-2xl flex-col gap-4">
        <section>
          <h1 className="m-0 text-xl font-semibold">No sign-in needed</h1>
          <p className="m-0 mt-1 text-sm text-[color:var(--muted)]">{demo.reason}</p>
          <p className="m-0 mt-2 text-sm">
            Every page is open because every page is free: no route in this deployment can reach the
            agent API, attach an API key or spend a cent, which is the same reason the health endpoint
            has always been open. The sign-in is still in the code, still enforced by{" "}
            <code>middleware.ts</code> and by every paid route handler, and comes back the moment a
            backend is configured.
          </p>
          <p className="m-0 mt-2 text-sm">
            <Link href="/" className="text-blue-800 underline">
              Go to the sample outputs
            </Link>
            .
          </p>
        </section>
      </div>
    );
  }

  return (
    <div className="flex max-w-2xl flex-col gap-4">
      <section>
        <h1 className="m-0 text-xl font-semibold">Sign in</h1>
        <p className="m-0 mt-1 text-sm text-[color:var(--muted)]">
          This deployment runs research agents that call a paid language-model API, so it is not open
          to the internet. Enter the access password to continue.
        </p>
      </section>

      {config.ok ? (
        <LoginForm next={safeNext(params["next"])} />
      ) : (
        <div
          role="alert"
          className="rounded border-2 border-amber-700 bg-amber-50 p-4 text-sm text-amber-950"
        >
          <h2 className="m-0 mb-1 text-sm font-semibold">Access control is not configured</h2>
          <p className="m-0">{config.reason}</p>
          <p className="m-0 mt-2">
            Until it is set, nobody can sign in and every route that can spend money refuses — which
            is the safe direction to fail in. See <code>web/README.md</code> for the two variables.
          </p>
        </div>
      )}

      <p className="m-0 text-xs text-[color:var(--muted)]">
        The password is sent in the request body and exchanged for a signed, short-lived cookie that
        page scripts cannot read. It is never placed in a URL and never included in the JavaScript
        sent to your browser.
      </p>
    </div>
  );
}
