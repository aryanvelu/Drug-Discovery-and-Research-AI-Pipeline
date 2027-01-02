import { SignIn } from "@clerk/nextjs";
import { Suspense } from "react";
import { AuthShell } from "@/components/AuthShell";

export const dynamic = "force-dynamic";

/**
 * Clerk's sign-in flow, on this app's own page rather than on a Clerk-hosted one.
 *
 * The optional catch-all segment is what Clerk's Next.js documentation asks for: the component drives
 * the whole flow (password, verification codes, SSO callbacks) through deeper paths under `/sign-in`,
 * and without the catch-all each of those is a 404 one step in. `<Suspense>` is there for the same
 * reason the documentation gives: the component reads the URL from the request, and `next build` fails
 * in an app using Cache Components without it.
 */
export default function Page() {
  return (
    <AuthShell eyebrow="Access" heading="Sign in">
      <p className="m-0 mt-2.5 text-sm text-muted">
        Every run behind this page calls a paid language-model API and costs real money, so the
        workbench is not open to the internet. Sign in to continue.
      </p>
      <div className="mt-6 flex justify-center">
        <Suspense>
          <SignIn />
        </Suspense>
      </div>
      <p className="m-0 mt-6 border-t border-[color:var(--color-line)] pt-4 text-xs leading-relaxed text-muted">
        Accounts are handled by Clerk. No password reaches this application, and the agent API is told
        only an opaque user id — never an email address or a name.
      </p>
    </AuthShell>
  );
}
