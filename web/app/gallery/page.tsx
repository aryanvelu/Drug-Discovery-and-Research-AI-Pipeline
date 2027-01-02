import type { Metadata } from "next";
import Link from "next/link";
import { GALLERY } from "@/lib/gallery-data";
import { recordedRuns } from "@/lib/gallery";
import { extractResult } from "@/lib/result";

export const metadata: Metadata = {
  title: "Recorded runs — Evidence Engine",
  description:
    "Questions this platform has actually answered, each stored exactly as the run returned it.",
};

/**
 * The gallery: questions this platform has really answered.
 *
 * Every card is a run that happened — submitted to a deployment with a database and keys by
 * `python -m bioagents.bench.record_gallery`, which stores the run's own response. There is no
 * fixture path onto this page: when nothing has been recorded, it says nothing has been recorded.
 * A page that filled itself with plausible-looking examples would be worth less than an empty one,
 * because nobody could tell which of the two they were reading.
 */
export default function GalleryPage() {
  const runs = recordedRuns(GALLERY);

  return (
    <div className="mx-auto flex max-w-[60rem] flex-col gap-8 px-5 py-12">
      <header>
        <h1 className="m-0 text-2xl font-semibold tracking-tight text-ink">Recorded runs</h1>
        <p className="m-0 mt-2 max-w-prose text-sm leading-relaxed text-muted">
          Questions this platform has answered, each stored exactly as the run returned it — the same
          written answer, figures, citations and dropped claims a new run renders. Nothing here is
          rewritten or illustrated after the fact.
        </p>
        {GALLERY.recorded_from.length > 0 ? (
          <p className="m-0 mt-2 text-[0.8125rem] text-faint">
            Recorded against <span className="font-mono">{GALLERY.recorded_from}</span>.
          </p>
        ) : null}
      </header>

      {runs.length === 0 ? (
        <section className="card-flush p-6">
          <h2 className="m-0 text-base font-semibold text-ink">No runs have been recorded yet</h2>
          <p className="m-0 mt-2 max-w-prose text-sm text-muted">
            Recording needs a deployment with a database and keys to run the questions against; until
            one has been recorded there is nothing truthful to put here. In the meantime, ask a
            question on the{" "}
            <Link href="/" className="link">
              front page
            </Link>{" "}
            — that run is a real one too.
          </p>
        </section>
      ) : (
        <ul className="m-0 grid list-none gap-4 p-0">
          {runs.map((run) => {
            const extracted = extractResult(run.envelope.result);
            return (
              <li key={run.run_id} className="card p-5">
                <p className="eyebrow m-0">{run.agent}</p>
                <h2 className="m-0 mt-1 text-base font-semibold text-balance text-ink">
                  <Link href={`/gallery/${encodeURIComponent(run.run_id)}`} className="no-underline">
                    {run.question || "(the run recorded no question)"}
                  </Link>
                </h2>
                <dl className="m-0 mt-3 flex flex-wrap gap-x-6 gap-y-1 text-[0.8125rem] text-muted">
                  <div className="flex items-baseline gap-1.5">
                    <dt>Claims</dt>
                    <dd className="m-0 tabular-nums text-ink">{extracted.claims.length}</dd>
                  </div>
                  <div className="flex items-baseline gap-1.5">
                    <dt>Dropped</dt>
                    <dd className="m-0 tabular-nums text-ink">{extracted.dropped.length}</dd>
                  </div>
                  <div className="flex items-baseline gap-1.5">
                    <dt>References</dt>
                    <dd className="m-0 tabular-nums text-ink">{extracted.references.length}</dd>
                  </div>
                  <div className="flex items-baseline gap-1.5">
                    <dt>Figures</dt>
                    <dd className="m-0 tabular-nums text-ink">{extracted.charts.length}</dd>
                  </div>
                </dl>
                <p className="m-0 mt-3 font-mono text-xs break-all text-faint">{run.run_id}</p>
              </li>
            );
          })}
        </ul>
      )}
    </div>
  );
}
