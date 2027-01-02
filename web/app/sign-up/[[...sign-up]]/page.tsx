import { SignUp } from "@clerk/nextjs";
import { Suspense } from "react";
import { AuthShell } from "@/components/AuthShell";

export const dynamic = "force-dynamic";

/**
 * Clerk's sign-up flow, on this app's own page. Same optional catch-all and same `<Suspense>` as
 * `/sign-in`, and for the same documented reasons.
 *
 * Who may actually create an account is a Clerk setting, not a code path: every run costs real money,
 * so restrictions (an invitation-only instance, an allowed email domain) belong in the Clerk dashboard
 * where they can be changed without a deploy.
 */
export default function Page() {
  return (
    <AuthShell eyebrow="Access" heading="Create an account">
      <p className="m-0 mt-2.5 text-sm text-muted">
        An account is per person, and so are this deployment&apos;s rate limits: your runs are yours to
        read and your allowance is yours to spend.
      </p>
      <div className="mt-6 flex justify-center">
        <Suspense>
          <SignUp />
        </Suspense>
      </div>
    </AuthShell>
  );
}
