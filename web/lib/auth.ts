/**
 * Is this request a signed-in person, and what do we forward about them?
 *
 * Accounts are Clerk's. This file is the one place the app asks Clerk who is calling, and the guard a
 * paid route handler runs before it spends anything. The path policy — which routes need an account
 * at all — is `lib/routes.ts`, kept separate so it stays free of framework imports.
 *
 * Two layers, one decision: `proxy.ts` asks for every matched path, and each paid route handler asks
 * again for itself, so a mistake in the proxy matcher cannot by itself reopen a paid route.
 *
 * A signed-in request always carries a token: `requireUser` refuses when Clerk will not mint one,
 * rather than letting the request continue as the UI's key with nobody attached.
 *
 * What a signed-in request carries onward: `requireUser` returns the person's Clerk **session token**
 * as well as their id, and `lib/server-api.ts` forwards it to the Python API, which verifies it against
 * Clerk's published signing keys (`src/bioagents/api/clerk.py`). So the backend learns who the
 * researcher is from Clerk's own signature rather than from this app's say-so, and a run is recorded
 * against a person instead of against one deployment-wide key.
 */

import { auth } from "@clerk/nextjs/server";
import { refusalResponse } from "./routes";

/** Who is calling, once Clerk has vouched for them. */
export interface SignedInUser {
  /** The Clerk user id, e.g. `user_2abc...`. Opaque: not an email and not a name. */
  userId: string;
  /** The session token to forward to the Python API. Never null — see `requireUser`. */
  token: string;
}

/**
 * The guard a paid route handler calls first: a `SignedInUser` means carry on, a `Response` means stop.
 *
 * ```ts
 * const caller = await requireUser();
 * if (caller instanceof Response) return caller;
 * ```
 */
export async function requireUser(): Promise<SignedInUser | Response> {
  const { userId, getToken } = await auth();
  if (!userId) return refusalResponse();

  // A missing token is a refusal, not a fall-back to the machine key alone. Clerk can return null
  // here — a refresh in flight, a session state it will not mint for — and forwarding nothing would
  // let the request through as the UI's own key with no person attached: the run would be filed
  // under `user_id = NULL`, metered against the shared bucket, and then be unreadable by the very
  // person who started it, because their next poll *does* carry a token and so looks for a row owned
  // by them. One retry costs less than an orphaned paid run.
  const token = await getToken();
  if (!token) return refusalResponse("your session could not be confirmed; please try again");
  return { userId, token };
}
