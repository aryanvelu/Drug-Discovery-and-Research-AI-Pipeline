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

  // `.pill` from globals.css gives the shape; only the colour pair and the border pattern are set
  // here, and both pairs are the measured ones already in that file (the `.notice-warn` tint for a
  // prediction, the brand ramp for a database record). Nothing new is invented.
  const style = prediction
    ? "border-dashed border-[#fdba74] bg-[#fff7ed] text-[#8a4b00]"
    : unknown
      ? "border-dotted border-line-strong bg-page text-muted"
      : key === "database"
        ? "border-brand-200 bg-brand-50 text-brand-700"
        : "border-line-strong bg-surface text-ink";

  return (
    <span className={`pill ${style}`}>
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
  return <span className="text-sm text-muted">Evidence tier: {tierWording(tier).long}.</span>;
}
