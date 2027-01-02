/**
 * The two modules the question-first UI added: the written answer's parser, and the gallery's reader.
 *
 * Both are pure and both are read by pages, so both are tested directly here rather than through a
 * rendered component. The markdown cases use the shape `bioagents.agents.compose` actually emits —
 * `##` headings, escaped sentences, numbered references — because that is the only markdown this app
 * will ever be handed.
 */

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import { describe, it } from "node:test";

import { answerBlocks, parseMarkdown, unescapeMarkdown } from "../lib/markdown.ts";
import { isRecordedRun, recordedRun, recordedRuns, type GalleryFile } from "../lib/gallery.ts";

const webRoot = join(dirname(fileURLToPath(import.meta.url)), "..");

const COMPOSED = [
  "## Question",
  "",
  "What does the literature say about TREM2 in Alzheimer's disease?",
  "",
  "## Answer",
  "",
  "TREM2 is expressed by microglia \\[1\\]. The R47H variant raises risk \\[1,2\\].",
  "",
  "2 claim(s) were dropped; their wording is not part of this answer.",
  "",
  "## References",
  "",
  "1. Smith et al. Microglial TREM2. https://doi.org/10.1000/one",
  "2. Jones et al. R47H. https://doi.org/10.1000/two",
  "",
].join("\n");

describe("the composed answer is read as the text it is", () => {
  it("keeps the headings, the prose and the reference markers", () => {
    const blocks = parseMarkdown(COMPOSED);
    assert.deepEqual(
      blocks.filter((block) => block.kind === "heading").map((block) => block.text),
      ["Question", "Answer", "References"],
    );
    const prose = blocks.find(
      (block) => block.kind === "paragraph" && block.text.startsWith("TREM2"),
    );
    assert.ok(prose && prose.kind === "paragraph");
    // The escaping the composer added is undone, so a reader sees `[1]` and not `\[1\]`.
    assert.equal(prose.text, "TREM2 is expressed by microglia [1]. The R47H variant raises risk [1,2].");
  });

  it("reads the numbered references as a list", () => {
    const list = parseMarkdown(COMPOSED).find((block) => block.kind === "list");
    assert.ok(list && list.kind === "list");
    assert.equal(list.items.length, 2);
    assert.match(list.items[0]!, /^Smith et al/);
  });

  it("drops only the trailing references, which the page renders as links itself", () => {
    const shown = answerBlocks(COMPOSED);
    assert.equal(shown.some((block) => block.kind === "heading" && block.text === "References"), false);
    assert.equal(shown.some((block) => block.kind === "heading" && block.text === "Answer"), true);
    assert.equal(shown.some((block) => block.kind === "list"), false);
  });

  it("ACCEPTED TWIN: an answer with no references keeps every block it has", () => {
    const plain = "## Answer\n\nNothing could be verified in this run.\n";
    assert.equal(answerBlocks(plain).length, parseMarkdown(plain).length);
  });

  it("leaves a lone backslash alone and has nothing to do with empty text", () => {
    assert.equal(unescapeMarkdown("a \\* b"), "a * b");
    assert.equal(unescapeMarkdown("C:\\path"), "C:\\path");
    assert.deepEqual(parseMarkdown(""), []);
  });
});

describe("the gallery holds recordings of runs that happened, or nothing", () => {
  const onDisk = JSON.parse(
    readFileSync(join(webRoot, "gallery", "runs.json"), "utf8"),
  ) as GalleryFile;

  it("the committed file parses and every entry in it is a real recording", () => {
    assert.ok(Array.isArray(onDisk.runs));
    for (const run of onDisk.runs) {
      assert.equal(isRecordedRun(run), true, "an entry without a run's own envelope is not a recording");
    }
    assert.equal(recordedRuns(onDisk).length, onDisk.runs.length);
  });

  it("an entry that carries no response envelope is not served as a run", () => {
    const file: GalleryFile = {
      recorded_by: "",
      recorded_from: "",
      runs: [{ run_id: "x", agent: "ask", question: "q", recorded_at: "2027-01-01T00:00:00+00:00" }],
    };
    assert.deepEqual(recordedRuns(file), []);
    assert.equal(recordedRun(file, "x"), undefined);
  });

  it("ACCEPTED TWIN: a complete recording is read back, newest first", () => {
    const envelope = { api_version: "1", status: "ok", result: { agent: "ask" } };
    const file: GalleryFile = {
      recorded_by: "",
      recorded_from: "https://api.example.com",
      runs: [
        { run_id: "older", agent: "ask", question: "q1", recorded_at: "2027-01-01T00:00:00+00:00", envelope },
        { run_id: "newer", agent: "ask", question: "q2", recorded_at: "2027-01-02T00:00:00+00:00", envelope },
      ],
    };
    assert.deepEqual(recordedRuns(file).map((run) => run.run_id), ["newer", "older"]);
    assert.equal(recordedRun(file, "older")?.question, "q1");
    assert.equal(recordedRun(file, "nope"), undefined);
  });
});
