"""A cited answer as a standalone markdown document."""
from __future__ import annotations

from bioagents.agents.claims import CitedAnswer
from bioagents.agents.compose import compose_answer


def to_markdown(answer: CitedAnswer) -> str:
    """The answer's prose and references, under a line naming the run and its status.

    The body is `answer.answer_markdown` as composed after verification; an answer that has not been
    composed yet is composed here, from its verified claims only.
    """
    body = answer.answer_markdown or compose_answer(answer)
    run_id = " ".join(answer.run_id.split()).replace("`", "")
    header = f"Run `{run_id}` · status **{answer.status.upper()}**"
    return f"{header}\n\n{body}"
