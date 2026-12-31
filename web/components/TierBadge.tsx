import { isEvidenceTier } from "@/lib/types";

/**
 * The evidence tier, as a badge that says what it is in words.
 *
 * The wording matches `TIER_WORDING` in `src/bioagents/viz/data.py`, so the badge and a chart's
 * caption cannot disagree. A `computational_prediction` gets a dashed border and the words "not an
 * established fact" — colour is never the signal, because a colourblind reader, a greyscale print
 * and a screen reader must all get the warning.
 *
 * Three cases, and the difference between the last two is the whole reason this component is
 * careful:
 *
 *  - **A tier this interface knows** (`literature`, `database`, `computational_prediction`) — the
 *    badge, as described above.
 *  - **A tier string it does not know** — shown, loudly, with the value as the source wrote it. A
 *    real tier the UI cannot interpret is a defect worth seeing: the reader cannot tell whether it
 *    is a prediction, and neither can we.
 *  - **No tier at all** — nothing is rendered. Not a chip reading "tier not stated": that chip was
 *    the loudest and most repeated element on a page of claims, and it carried no information,
 *    because the API does not publish a tier per claim at all (`VerifiedClaim` in
 *    `src/bioagents/agents/claims.py` has no such field). Inventing one would be worse; repeating
 *    "not stated" on every row buries the tiers that *are* real. Every caller states the absence
 *    once instead, in prose, next to the thing it applies to: `ClaimList` under its heading, and a
 *    figure in its caption, which `viz/data.py` always writes a tier into.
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

/**
 * What to say when the source stated no tier, or stated one we do not know. Mirrors
 * `UNKNOWN_TIER_WORDING` in `src/bioagents/viz/data.py`, which covers both of those cases with this
 * one sentence; `tierWording` keeps that parity so a caption and a sentence cannot disagree. The
 * badge itself distinguishes the two, because a missing field and an unknown value are not the same
 * fact.
 */
const NOT_STATED = {
  short: "Tier not stated",
  long: "evidence tier not stated by the source",
};

export function tierWording(tier: string | null | undefined): { short: string; long: string } {
  const key = (tier ?? "").trim();
  if (isEvidenceTier(key)) {
    return WORDING[key] ?? NOT_STATED;
  }
  return NOT_STATED;
}

export function TierBadge({
  tier,
  showLong = false,
}: {
  tier: string | null | undefined;
  showLong?: boolean;
}) {
  const key = (tier ?? "").trim();

  // Nothing was stated. Say nothing here; the caller says it once, in words. See the note above.
  if (key === "") return null;

  // A value we do not recognise: the measured `.notice-error` pair from globals.css (#9f1239 is
  // 7.30:1 on #fff1f2), a solid border, and the value verbatim. Loud on purpose.
  if (!isEvidenceTier(key)) {
    return (
      <span className="pill border-[#fda4af] bg-[#fff1f2] text-[#9f1239]">
        <span aria-hidden="true">?</span>
        <span>
          <span className="visually-hidden">Evidence tier: </span>
          {showLong
            ? `unrecognised tier "${key}" — not one of the three this pipeline records`
            : `Unrecognised tier: ${key}`}
        </span>
      </span>
    );
  }

  const words = tierWording(key);
  const prediction = key === "computational_prediction";

  // `.pill` from globals.css gives the shape; only the colour pair and the border pattern are set
  // here, and both pairs are the measured ones already in that file (the `.notice-warn` tint for a
  // prediction, the brand ramp for a database record). Nothing new is invented.
  const style = prediction
    ? "border-dashed border-[#fdba74] bg-[#fff7ed] text-[#8a4b00]"
    : key === "database"
      ? "border-brand-200 bg-brand-50 text-brand-700"
      : "border-line-strong bg-surface text-ink";

  return (
    <span className={`pill ${style}`}>
      <span aria-hidden="true">{prediction ? "▲" : key === "database" ? "■" : "●"}</span>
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
