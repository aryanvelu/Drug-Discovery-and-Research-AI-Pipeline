import Link from "next/link";
import { ErrorPanel } from "@/components/ErrorPanel";
import { ResultView } from "@/components/ResultView";
import { recordedRun, recordedRuns } from "@/lib/gallery";
import { GALLERY } from "@/lib/gallery-data";

/**
 * One recorded run, rendered by the same `ResultView` a live run uses.
 *
 * The stored envelope is served straight to that component, so what a reader sees here is what the
 * run returned: the written answer, its figures drawn from the run's own chart specs, its numbered
 * references and the claims the citation check dropped. The page calls nothing and costs nothing,
 * which is why it is open without an account.
 */
export default async function GalleryRunPage({ params }: { params: Promise<{ runId: string }> }) {
  const { runId } = await params;
  const run = recordedRun(GALLERY, runId);
  const available = recordedRuns(GALLERY).map((entry) => entry.run_id);

  return (
    <div className="mx-auto flex max-w-[84rem] flex-col gap-8 px-5 py-10">
      <header className="border-b border-line pb-6">
        <p className="eyebrow m-0">Recorded run</p>
        <h1 className="m-0 mt-1.5 text-xl font-semibold text-balance text-ink">
          {run?.question || runId}
        </h1>
        <p className="m-0 mt-3 max-w-prose text-[0.8125rem] leading-relaxed text-muted">
          {run ? `Answered by the ${run.agent} agent on ${run.recorded_at.slice(0, 10)}. ` : ""}
          <Link href="/gallery" className="link">
            Back to the recorded runs
          </Link>
          .
        </p>
        {run ? (
          <p className="m-0 mt-2 font-mono text-xs break-all text-faint">{run.run_id}</p>
        ) : null}
      </header>

      {run ? (
        <ResultView agent={run.agent} envelope={run.envelope} />
      ) : (
        <ErrorPanel
          error={{
            message:
              available.length === 0
                ? "No runs have been recorded yet, so there is nothing at this address."
                : `There is no recorded run with the id "${runId}". The recorded ids are: ${available.join(", ")}.`,
            status: 404,
          }}
          title="There is no recorded run with that id"
        />
      )}
    </div>
  );
}
