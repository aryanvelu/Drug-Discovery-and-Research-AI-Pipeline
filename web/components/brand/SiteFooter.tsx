/**
 * The footer: the standing caveats that apply to every page, stated once.
 *
 * These are not decoration. "A computational prediction is never an established fact" and "a dropped
 * claim is never a citable one" are the two sentences this whole platform is built around, and they
 * belong somewhere a reader meets them even if they only ever look at one result.
 */
export function SiteFooter() {
  return (
    <footer className="mt-16 border-t border-[color:var(--color-line)] bg-white">
      <div className="mx-auto grid max-w-[84rem] gap-8 px-5 py-10 sm:grid-cols-2 lg:grid-cols-4">
        <div className="sm:col-span-2 lg:col-span-2">
          <p className="eyebrow m-0">Read the results this way</p>
          <p className="m-0 mt-2 max-w-md text-sm text-muted">
            Answers come only from retrieved sources. Every claim carries the numbered references it
            cites, every fact carries its evidence tier, and every claim the pipeline discarded is
            shown with the reason it was discarded. A{" "}
            <strong className="font-semibold text-ink">computational prediction</strong> is never an
            established fact, and a dropped claim is never a citable one.
          </p>
        </div>

        <div>
          <p className="eyebrow m-0">Evidence tiers</p>
          <ul className="m-0 mt-2 list-none space-y-1.5 p-0 text-sm text-muted">
            <li>
              <span aria-hidden="true">●</span> Literature — published and cited
            </li>
            <li>
              <span aria-hidden="true">■</span> Database — a curated external record
            </li>
            <li>
              <span aria-hidden="true">▲</span> Prediction — computed, not established
            </li>
          </ul>
        </div>

        <div>
          <p className="eyebrow m-0">Scope</p>
          <p className="m-0 mt-2 text-sm text-muted">
            Human biology, public datasets only. Neurodegenerative and chronic disease first. Research
            use only — nothing here is clinical advice.
          </p>
        </div>
      </div>
    </footer>
  );
}
