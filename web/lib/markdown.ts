/**
 * Reading the written answer an agent composed, so a page can render it as prose.
 *
 * The answer is markdown the Python side writes in code, not by a model: `bioagents.agents.compose`
 * builds every sentence from a claim that already passed the citation check, and **backslash-escapes
 * every markdown and HTML character inside those sentences**. So the only structure that reaches this
 * module is the structure `compose_answer` itself emits — `##` headings, blank-line-separated
 * paragraphs and numbered lines — and anything that looks like emphasis, a link or a tag inside a
 * sentence arrived escaped and is meant to be read as the characters it is.
 *
 * That is why this parser is small and why it renders no inline markup: there is none to render, and
 * a general markdown engine here would interpret a gene name or a formula that the composer went out
 * of its way to neutralise. Text goes to React as text (never as HTML), so nothing in a paper's title
 * can become an element.
 */

export type MarkdownBlock =
  | { kind: "heading"; level: 2 | 3; text: string }
  | { kind: "paragraph"; text: string }
  | { kind: "list"; items: string[] };

/** `\[` -> `[`: undo the composer's escaping, so a reader sees the characters the source had. */
export function unescapeMarkdown(text: string): string {
  return text.replace(/\\([\\`*_[\]<>#|~])/g, "$1");
}

const HEADING = /^(#{1,6})\s+(.*)$/;
const NUMBERED = /^\s*\d+\.\s+(.*)$/;
const BULLET = /^\s*[-*]\s+(.*)$/;

/**
 * The markdown split into the blocks a page renders. Unknown syntax stays as paragraph text rather
 * than being dropped: an answer the UI quietly shortened is indistinguishable from one the pipeline
 * never wrote.
 */
export function parseMarkdown(markdown: string): MarkdownBlock[] {
  const blocks: MarkdownBlock[] = [];
  let paragraph: string[] = [];
  let items: string[] = [];

  function flush(): void {
    if (items.length > 0) {
      blocks.push({ kind: "list", items: items.map(unescapeMarkdown) });
      items = [];
    }
    if (paragraph.length > 0) {
      blocks.push({ kind: "paragraph", text: unescapeMarkdown(paragraph.join(" ")) });
      paragraph = [];
    }
  }

  for (const line of markdown.split("\n")) {
    if (line.trim().length === 0) {
      flush();
      continue;
    }
    const heading = HEADING.exec(line);
    if (heading) {
      flush();
      // Every heading renders as an h3 or deeper: the page owns its own h1 and h2, and an answer
      // cannot be allowed to outrank them in the document outline.
      blocks.push({
        kind: "heading",
        level: heading[1]!.length <= 2 ? 2 : 3,
        text: unescapeMarkdown(heading[2]!.trim()),
      });
      continue;
    }
    const item = NUMBERED.exec(line) ?? BULLET.exec(line);
    if (item) {
      if (paragraph.length > 0) flush();
      items.push(item[1]!.trim());
      continue;
    }
    if (items.length > 0) flush();
    paragraph.push(line.trim());
  }
  flush();
  return blocks;
}

/**
 * The answer's blocks, without a trailing "References" section.
 *
 * The composed markdown ends with its references as plain numbered lines. A result page renders the
 * same references itself, from the structured `references` array, with each one linked by DOI — so
 * keeping the plain copy would print every reference twice and the unlinked copy first. Nothing else
 * is removed, and a section that is not the references is never touched.
 */
export function answerBlocks(markdown: string): MarkdownBlock[] {
  const blocks = parseMarkdown(markdown);
  const references = blocks.findIndex(
    (block) => block.kind === "heading" && block.text.toLowerCase() === "references",
  );
  return references === -1 ? blocks : blocks.slice(0, references);
}
