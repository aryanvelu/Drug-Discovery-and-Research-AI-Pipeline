/**
 * The recorded runs, imported so the bundler ships them with the deployment.
 *
 * The only module in this app that imports `web/gallery/runs.json`. A serverless function cannot read
 * the repository off the filesystem at request time, so the file has to come in through the bundle.
 *
 * The cast goes through `unknown` because TypeScript infers a huge literal type from a JSON import and
 * that type is not the point: every entry is narrowed at use by `isRecordedRun`, with the same guards
 * the rest of the UI uses, so a recording that drifted shows up as a missing card rather than as a
 * crash or a confidently wrong count.
 */

import runsJson from "@/gallery/runs.json";
import type { GalleryFile } from "./gallery";

export const GALLERY: GalleryFile = runsJson as unknown as GalleryFile;
