"use client";

import { useRouter } from "next/navigation";
import { useState } from "react";

/**
 * The sign-in form.
 *
 * The password is typed here and POSTed in a JSON **body** to `/api/auth/login`. It is never put in
 * a query string (which would reach server logs, browser history and the `Referer` header), never
 * stored in `localStorage`, and never held in this component after the request: the server answers
 * with an `HttpOnly` cookie, which this code cannot read and does not need to.
 */
export function LoginForm({ next }: { next: string }) {
  const router = useRouter();
  const [password, setPassword] = useState("");
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  async function submit(event: React.FormEvent<HTMLFormElement>): Promise<void> {
    event.preventDefault();
    if (busy || password.length === 0) return;
    setBusy(true);
    setError(null);
    try {
      const response = await fetch("/api/auth/login", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ password }),
        cache: "no-store",
      });
      if (response.ok) {
        setPassword("");
        router.replace(next);
        router.refresh();
        return;
      }
      let message = "That access password was not accepted.";
      try {
        const body: unknown = await response.json();
        if (
          typeof body === "object" &&
          body !== null &&
          "error" in body &&
          typeof (body as { error?: { message?: unknown } }).error?.message === "string"
        ) {
          message = (body as { error: { message: string } }).error.message;
        }
      } catch {
        // Keep the default sentence.
      }
      setError(message);
    } catch {
      setError("The sign-in request could not be sent. Check the network connection.");
    } finally {
      setBusy(false);
    }
  }

  return (
    <form onSubmit={(event) => void submit(event)} className="mt-4 flex max-w-md flex-col gap-3">
      <div>
        <label htmlFor="access-password" className="block text-sm font-medium">
          Access password
        </label>
        <input
          id="access-password"
          name="password"
          type="password"
          autoComplete="current-password"
          required
          value={password}
          disabled={busy}
          onChange={(event) => setPassword(event.target.value)}
          aria-describedby={error ? "login-error" : undefined}
          className="mt-1 w-full rounded border border-slate-400 bg-white px-2 py-1.5 text-sm"
        />
      </div>
      {error ? (
        <p
          id="login-error"
          role="alert"
          className="m-0 rounded border-2 border-rose-800 bg-rose-50 px-2 py-1.5 text-sm text-rose-950"
        >
          {error}
        </p>
      ) : null}
      <div>
        <button
          type="submit"
          disabled={busy || password.length === 0}
          className="rounded bg-slate-900 px-4 py-2 text-sm font-semibold text-white disabled:cursor-not-allowed disabled:bg-slate-400"
        >
          {busy ? "Signing in…" : "Sign in"}
        </button>
      </div>
    </form>
  );
}
