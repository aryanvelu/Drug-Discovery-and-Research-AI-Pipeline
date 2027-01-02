import { answerBlocks } from "@/lib/markdown";

/**
 * The written answer, rendered as prose at the top of a result.
 *
 * This is the thing a researcher came for, so it is the first thing on the page: the sentences the
 * pipeline composed from its verified claims, each carrying the numbered markers of the references it
 * cites. The claim list, the figures and the linked references are all still below it — this is the
 * reading copy, not a replacement for the evidence.
 *
 * It renders nothing when the result carries no composed answer. An agent that returns a structured
 * report rather than prose is not given an empty "Answer" heading to sit under.
 */
export function Answer({ markdown }: { markdown: string }) {
  const blocks = answerBlocks(markdown);
  if (blocks.length === 0) return null;

  return (
    <section aria-labelledby="answer-heading" id="answer" className="card scroll-mt-24 p-6">
      <h2 id="answer-heading" className="m-0 text-base font-semibold text-ink">
        Answer
      </h2>
      <div className="mt-3 flex flex-col gap-4">
        {blocks.map((block, index) => {
          if (block.kind === "heading") {
            return block.level === 2 ? (
              <h3 key={index} className="m-0 text-sm font-semibold tracking-wide text-muted uppercase">
                {block.text}
              </h3>
            ) : (
              <h4 key={index} className="m-0 text-sm font-semibold text-ink">
                {block.text}
              </h4>
            );
          }
          if (block.kind === "list") {
            return (
              <ol key={index} className="m-0 list-decimal space-y-1.5 pl-5 text-[0.9375rem] text-ink">
                {block.items.map((item, position) => (
                  <li key={position} className="leading-relaxed break-words">
                    {item}
                  </li>
                ))}
              </ol>
            );
          }
          return (
            <p key={index} className="m-0 max-w-prose text-[0.9375rem] leading-relaxed text-ink">
              {block.text}
            </p>
          );
        })}
      </div>
    </section>
  );
}
