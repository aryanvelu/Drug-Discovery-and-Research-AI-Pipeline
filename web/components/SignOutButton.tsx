"use client";

import { usePathname, useRouter } from "next/navigation";
import { useState } from "react";

/**
 * Clears the session cookie and returns to the sign-in form.
 *
 * It lives in the shared header, so it hides itself on `/login`: offering to sign out of the page
 * you sign in on reads as a bug to anyone looking at this as a portfolio piece.
 */
export function SignOutButton() {
  const router = useRouter();
  const pathname = usePathname();
  const [busy, setBusy] = useState(false);

  async function signOut(): Promise<void> {
    setBusy(true);
    try {
      await fetch("/api/auth/logout", { method: "POST", cache: "no-store" });
    } catch {
      // The cookie may still be there; the redirect below shows the form either way.
    }
    router.replace("/login");
    router.refresh();
    setBusy(false);
  }

  if (pathname === "/login") return null;

  // `.btn-secondary` from the design system, one size down: it sits in the 64 px header chrome
  // beside a pill, so it must not read as loud as the run button on the canvas.
  return (
    <button
      type="button"
      onClick={() => void signOut()}
      disabled={busy}
      className="btn btn-secondary px-2.5 py-1.5 text-xs"
    >
      {busy ? "Signing out…" : "Sign out"}
    </button>
  );
}
