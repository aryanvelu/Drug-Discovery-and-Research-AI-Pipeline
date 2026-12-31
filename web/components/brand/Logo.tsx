/**
 * The wordmark.
 *
 * The glyph is three stacked strata narrowing to a point: evidence accumulating into one answer,
 * which is what the platform does. It is drawn, not imported, so the app still carries no image
 * asset and no icon dependency.
 *
 * `aria-hidden` on the mark with the words beside it: a screen reader reads the name once.
 */
export function Logo({ tone = "dark" }: { tone?: "dark" | "light" }) {
  const ink = tone === "light" ? "#ffffff" : "var(--color-brand-900)";
  const accent = tone === "light" ? "var(--color-brand-300)" : "var(--color-brand-500)";

  return (
    <span className="inline-flex items-center gap-2.5">
      <svg width="26" height="26" viewBox="0 0 26 26" aria-hidden="true" className="shrink-0">
        <rect x="1" y="1" width="24" height="24" rx="7" fill={ink} />
        <path d="M6.5 8.5h13M8.5 13h9M11 17.5h4" stroke={accent} strokeWidth="2" strokeLinecap="round" />
      </svg>
      <span className="flex flex-col leading-none">
        <span
          className="text-[0.9375rem] font-semibold tracking-tight"
          style={{ color: tone === "light" ? "#ffffff" : "var(--color-ink)" }}
        >
          Evidence Engine
        </span>
        <span
          className="mt-0.5 text-[0.625rem] font-medium tracking-wide uppercase"
          style={{ color: tone === "light" ? "var(--color-brand-200)" : "var(--color-muted)" }}
        >
          Drug discovery agents
        </span>
      </span>
    </span>
  );
}
