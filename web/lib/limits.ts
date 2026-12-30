/**
 * The hard upper bounds on a run's lifetime, in one place so the browser, the route handler and the
 * server-side fetch cannot disagree about when a run is over.
 *
 * Before this file there was no ceiling anywhere in the UI path: the browser's `fetch` had no
 * deadline at all, so a connection the platform quietly stopped answering left "Running…" and a
 * climbing clock on screen forever, and `callApi` would honour any `timeoutMs` a caller passed,
 * including one that never fires. A run that cannot end is indistinguishable from a run that is
 * still going, and the person watching has no way to tell.
 *
 * Ordering matters and is asserted in the tests:
 *
 *     RUN_PROXY_TIMEOUT_MS  <  MAX_CALL_TIMEOUT_MS  <=  RUN_DEADLINE_MS
 *
 * The inner bound fires first, so the message a person reads is always ours ("the API did not answer
 * in time, the server may have finished — open the permalink") and never a blank platform cut-off.
 *
 * These are wall-clock ceilings, not expectations: a normal run finishes in 30 s to 4 minutes.
 */

/** What the run proxy asks the Python service to wait for: four minutes plus slack. */
export const RUN_PROXY_TIMEOUT_MS = 280_000;

/** The most any `callApi` caller may ask for, whatever it passes. Clamped, not rejected. */
export const MAX_CALL_TIMEOUT_MS = 290_000;

/**
 * The browser's own ceiling on one run. Slightly beyond the server's, so in the normal case the
 * server's specific answer arrives first and this only fires when the server never answers at all.
 */
export const RUN_DEADLINE_MS = 300_000;

/** Clamp a requested timeout into `[1 s, MAX_CALL_TIMEOUT_MS]`. A non-finite value becomes the cap. */
export function clampTimeout(requestedMs: number, maxMs: number = MAX_CALL_TIMEOUT_MS): number {
  if (!Number.isFinite(requestedMs)) return maxMs;
  return Math.min(Math.max(Math.trunc(requestedMs), 1_000), maxMs);
}
