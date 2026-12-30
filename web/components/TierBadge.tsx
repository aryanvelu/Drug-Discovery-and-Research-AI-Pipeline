import { isEvidenceTier } from "@/lib/types";

/**
 * The evidence tier, as a badge that says what it is in words.
 *
 * The wording matches `TIER_WORDING` in `src/bioagents/viz/data.py`, so the badge and a chart's
 * caption cannot disagree. A `computational_prediction` gets a dashed border and the words "not an
 * established fact" — colour is never the signal, because a colourblind reader, a greyscale print
 * and a screen reader must all get the warning.
 */

const WORDING: Record<string, { short: string; long: string }> = {
  literature: {
    short: "Literature",
    long: "literature (published and cited)",
  },
  database: {
    short: "Database",
    long: "database (a curated external record)",
  },
  computational_prediction: {
    short: "Prediction",
    long: "computational prediction — computed by this pipeline or a model, not an established fact",
  },
};

const UNKNOWN = {
  short: "Tier not stated",
  long: "evidence tier not stated by the source",
};

export function tierWording(tier: string | null | undefined): { short: string; long: string } {
  const key = (tier ?? "").trim();
  if (isEvidenceTier(key)) {
    return WORDING[key] ?? UNKNOWN;
  }
  return UNKNOWN;
}

export function TierBadge({
  tier,
  showLong = false,
}: {
  tier: string | null | undefined;
  showLong?: boolean;
}) {
  const key = (tier ?? "").trim();
  const words = tierWording(key);
  const prediction = key === "computational_prediction";
  const unknown = !isEvidenceTier(key);

  const base =
    "inline-flex items-baseline gap-1.5 rounded px-2 py-0.5 text-xs font-semibold tracking-wide";
  const style = prediction
    ? "border-2 border-dashed border-amber-700 bg-amber-50 text-amber-900"
    : unknown
      ? "border-2 border-dotted border-slate-500 bg-slate-100 text-slate-800"
      : key === "database"
        ? "border border-sky-800 bg-sky-50 text-sky-900"
        : "border border-slate-800 bg-white text-slate-900";

  return (
    <span className={`${base} ${style}`}>
      <span aria-hidden="true">{prediction ? "▲" : key === "database" ? "■" : unknown ? "?" : "●"}</span>
      <span>
        <span className="visually-hidden">Evidence tier: </span>
        {showLong ? words.long : words.short}
      </span>
    </span>
  );
}

/** The full sentence form, for places where there is room to be explicit. */
export function TierSentence({ tier }: { tier: string | null | undefined }) {
  return <span className="text-sm text-[color:var(--muted)]">Evidence tier: {tierWording(tier).long}.</span>;
}
