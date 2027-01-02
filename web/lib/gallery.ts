/**
 * The recorded runs the gallery shows.
 *
 * Every entry in `web/gallery/runs.json` is the response a real run actually returned, written there
 * by `python -m bioagents.bench.record_gallery` against a deployment with a database and keys: the
 * recorder submits a question, waits for the run to finish and stores the run's own envelope. Nothing
 * in that file is written by hand, and nothing in it is derived from a fixture — a run that did not
 * happen has no entry, so an empty gallery says so rather than showing something that looks like one.
 *
 * Pure, with no `next/*` import and no JSON import of its own (`lib/gallery-data.ts` holds that), so
 * the tests can read the file off disk and call these functions on it directly.
 */

import { isApiEnvelope, isRecord, type ApiEnvelope } from "./types";

/** One recorded run as the file stores it. */
export interface RecordedRun {
  run_id: string;
  agent: string;
  question: string;
  recorded_at: string;
  envelope: ApiEnvelope;
}

/** `web/gallery/runs.json`. */
export interface GalleryFile {
  recorded_by: string;
  /** The API base URL the runs were recorded against. Empty while nothing has been recorded. */
  recorded_from: string;
  runs: readonly unknown[];
}

/** True for an entry that carries a run id, a question and a real response envelope. */
export function isRecordedRun(value: unknown): value is RecordedRun {
  if (!isRecord(value)) return false;
  return (
    typeof value["run_id"] === "string" &&
    value["run_id"].length > 0 &&
    typeof value["agent"] === "string" &&
    typeof value["question"] === "string" &&
    typeof value["recorded_at"] === "string" &&
    isApiEnvelope(value["envelope"])
  );
}

/** Every recorded run in the file, newest first, skipping any entry that is not one. */
export function recordedRuns(file: GalleryFile): RecordedRun[] {
  return file.runs
    .filter(isRecordedRun)
    .slice()
    .sort((left, right) => right.recorded_at.localeCompare(left.recorded_at));
}

/** One recorded run by its id, or undefined. Never a near-match. */
export function recordedRun(file: GalleryFile, runId: string): RecordedRun | undefined {
  return recordedRuns(file).find((run) => run.run_id === runId);
}
