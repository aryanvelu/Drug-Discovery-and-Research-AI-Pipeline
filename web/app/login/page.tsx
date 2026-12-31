import Link from "next/link";
import { Logo } from "@/components/brand/Logo";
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

/**
 * One centred card on the dotted field, with the wordmark above it.
 *
 * The copy says the real reason a password exists here, which is not "security" in the abstract:
 * every page behind it can spend money on a paid language-model API. Someone who understands that
 * is not surprised to be asked, and nobody is asked for a reason nobody stated.
 */
function Shell({ children }: { children: React.ReactNode }) {
  return (
    <div className="grid-backdrop">
      <div className="mx-auto flex max-w-md flex-col items-center px-5 py-16 sm:py-24">
        <Link href="/" className="no-underline" aria-label="Evidence Engine, go to the workbench">
          <Logo />
        </Link>
        <div className="card mt-8 w-full p-7">{children}</div>
      </div>
    </div>
  );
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
      <Shell>
        <p className="eyebrow m-0">Access</p>
        <h1 className="m-0 mt-1.5 text-2xl font-semibold text-ink">No sign-in needed</h1>
        <p className="m-0 mt-2.5 text-sm text-muted">{demo.reason}</p>
        <p className="m-0 mt-3 text-sm text-muted">
          Every page is open because every page is free: no route in this deployment can reach the
          agent API, attach an API key or spend a cent, which is the same reason the health endpoint
          has always been open. The sign-in is still in the code, still enforced by{" "}
          <code className="font-mono text-xs text-ink">middleware.ts</code> and by every paid route
          handler, and comes back the moment a backend is configured.
        </p>
        <p className="m-0 mt-5">
          <Link href="/" className="link text-sm font-medium">
            Go to the sample outputs
          </Link>
        </p>
      </Shell>
    );
  }

  return (
    <Shell>
      <p className="eyebrow m-0">Access</p>
      <h1 className="m-0 mt-1.5 text-2xl font-semibold text-ink">Sign in</h1>
      <p className="m-0 mt-2.5 text-sm text-muted">
        Every run behind this page calls a paid language-model API and costs real money, so the
        workbench is not open to the internet. Enter the access password to continue.
      </p>

      {config.ok ? (
        <LoginForm next={safeNext(params["next"])} />
      ) : (
        <div role="alert" className="notice notice-warn mt-5">
          <h2 className="m-0 mb-1 text-sm font-semibold">Access control is not configured</h2>
          <p className="m-0">{config.reason}</p>
          <p className="m-0 mt-2">
            Until it is set, nobody can sign in and every route that can spend money refuses — which
            is the safe direction to fail in. See{" "}
            <code className="font-mono text-xs">web/README.md</code> for the two variables.
          </p>
        </div>
      )}

      <p className="m-0 mt-6 border-t border-[color:var(--color-line)] pt-4 text-xs leading-relaxed text-muted">
        The password is sent in the request body and exchanged for a signed, short-lived cookie that
        page scripts cannot read. It is never placed in a URL and never included in the JavaScript
        sent to your browser.
      </p>
    </Shell>
  );
}
