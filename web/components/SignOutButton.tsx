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

  return (
    <button
      type="button"
      onClick={() => void signOut()}
      disabled={busy}
      className="rounded border border-slate-400 bg-white px-2 py-1 text-xs font-medium text-slate-700 hover:bg-slate-100 disabled:cursor-not-allowed disabled:text-slate-400"
    >
      {busy ? "Signing out…" : "Sign out"}
    </button>
  );
}
