import { DEMO_NOTICE, DEMO_PROVENANCE } from "@/lib/demo";

/**
 * The sentence that keeps the sample outputs honest, rendered where a visitor actually reads it.
 *
 * It is a server component with no state and no props beyond the variant, so it can sit anywhere.
 *
 * **It is no longer a page-wide band, and that is the whole change.** The band used to stand above
 * the fold of every page including the live workbench, where it was false: a deployment with a
 * backend runs real agents and spends real money, so telling a researcher their result is a sample
 * is a lie. Both variants are now scoped to something that genuinely is fixture-derived.
 *
 * The register changed with the scope. An amber warning is for something that went wrong or is about
 * to; `/examples` is a page someone chose to open, so the explainer is `.notice-info` — calm, teal,
 * informative. Nothing is being warned about. Something is being explained.
 *
 *   * `banner` — the explainer panel at the top of `/examples`, with room for the full provenance.
 *   * `inline` — the compact note that sits directly above one fixture-derived result.
 */
export function DemoNotice({ variant = "banner" }: { variant?: "banner" | "inline" }) {
  if (variant === "inline") {
    return (
      <p role="note" className="notice notice-info m-0">
        <strong className="font-semibold">{DEMO_NOTICE}</strong>{" "}
        <span className="opacity-90">{DEMO_PROVENANCE}</span>
      </p>
    );
  }

  return (
    <aside role="note" aria-labelledby="examples-notice-heading" className="notice notice-info">
      <p id="examples-notice-heading" className="eyebrow m-0">
        What you are looking at
      </p>
      <p className="m-0 mt-2 max-w-3xl text-[0.9375rem] leading-relaxed">
        <strong className="font-semibold">{DEMO_NOTICE}</strong>
      </p>
      <p className="m-0 mt-2 max-w-3xl text-sm leading-relaxed opacity-90">{DEMO_PROVENANCE}</p>
    </aside>
  );
}
