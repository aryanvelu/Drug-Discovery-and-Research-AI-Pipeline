import { LoginForm } from "@/components/LoginForm";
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
