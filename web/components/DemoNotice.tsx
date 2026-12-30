import { DEMO_NOTICE, DEMO_PROVENANCE } from "@/lib/demo";

/**
 * The sentence that keeps the demo honest, rendered where a visitor actually reads it.
 *
 * It is a server component with no state and no props beyond the variant, so it can sit in the root
 * layout (every page, above the fold) and again directly above a result (where someone looking at a
 * chart is actually looking). Saying it only in the README would be saying it to nobody: the person
 * this matters for is an employer clicking through the deployed site, who will never open the repo.
 *
 * `banner` is the page-wide band; `inline` is the note that sits with a result.
 */
export function DemoNotice({ variant = "banner" }: { variant?: "banner" | "inline" }) {
  if (variant === "inline") {
    return (
      <p
        role="note"
        className="m-0 rounded border border-amber-700 bg-amber-50 px-3 py-2 text-sm text-amber-950"
      >
        <strong className="font-semibold">{DEMO_NOTICE}</strong> {DEMO_PROVENANCE}
      </p>
    );
  }

  return (
    <div
      role="note"
      aria-label="Demonstration notice"
      className="border-b-2 border-amber-700 bg-amber-100 text-amber-950"
    >
      <div className="mx-auto max-w-5xl px-4 py-2 text-sm">
        <strong className="font-semibold">Demonstration — {DEMO_NOTICE}</strong>{" "}
        <span className="text-amber-900">{DEMO_PROVENANCE}</span>
      </div>
    </div>
  );
}
