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
    <form onSubmit={(event) => void submit(event)} className="mt-6 flex flex-col gap-4">
      <div>
        <label htmlFor="access-password" className="block text-sm font-medium text-ink">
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
          aria-invalid={error ? true : undefined}
          aria-describedby={error ? "login-error" : undefined}
          // `.field-invalid` as well as the message: a wrong password is told, not only tinted.
          className={`field mt-1.5${error ? " field-invalid" : ""}`}
        />
      </div>
      {error ? (
        <p id="login-error" role="alert" className="notice notice-error m-0">
          {error}
        </p>
      ) : null}
      <button
        type="submit"
        disabled={busy || password.length === 0}
        className="btn btn-primary w-full"
      >
        {busy ? "Signing in…" : "Sign in"}
      </button>
    </form>
  );
}
