"""The gold question set the accuracy benchmark runs, and the loader that reads it.

The questions live in `gold_questions.json` beside this module, never in the runner: the runner scores
whatever set it is handed, so a question can be added, reworded or retired without touching code, and a
different set (a smaller smoke set, a set for another disease area) can be passed on the command line.

Each entry carries only properties that can be checked **mechanically**:

* `expect` is the `CitedAnswer.status` a correct run should reach. `"answered"` for a question the indexed
  corpus should support with a quotable sentence; `"not_found"` for a negative control that no corpus can
  support, where saying "nothing found" is the right answer and answering is the failure.
* `category` groups questions so a report can say *where* the failures are rather than only how many.
* `why` is the recorded basis for the expectation, so a later reader can disagree with a question instead
  of having to guess why it is in the set.

No expected answer *text* is stored, and none should be. Nothing in this benchmark judges wording, which
is the whole reason it can run unattended: every check it makes is a count or a set membership.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

#: The shipped set, read by `load_gold_set()` when no path is given.
DEFAULT_GOLD_PATH = Path(__file__).with_name("gold_questions.json")

Expectation = Literal["answered", "not_found"]


class GoldQuestion(BaseModel):
    """One question and the one property of the answer that can be checked without reading it."""

    model_config = ConfigDict(extra="forbid")

    id: str = Field(min_length=1, pattern=r"^[a-z0-9][a-z0-9-]*$")
    question: str = Field(min_length=1)
    #: Gene symbol to scope retrieval to, or None to search the whole index. A negative control may name a
    #: gene: the gene is real and indexed, and that is the point -- relevant passages do come back, and they
    #: still must not be stretched into an answer.
    gene: str | None = None
    expect: Expectation
    category: str = Field(min_length=1)
    why: str = Field(min_length=1)

    @property
    def is_negative_control(self) -> bool:
        """True when the right answer is that nothing was found."""
        return self.expect == "not_found"


class GoldSet(BaseModel):
    """A whole question set: the questions plus the note that explains what the set is for."""

    model_config = ConfigDict(extra="forbid")

    version: int = Field(ge=1)
    notes: str = ""
    questions: list[GoldQuestion] = Field(min_length=1)

    @field_validator("questions")
    @classmethod
    def _ids_are_unique(cls, value: list[GoldQuestion]) -> list[GoldQuestion]:
        """Reject a duplicated id: two questions sharing one id would overwrite each other in any id-keyed view."""
        seen: set[str] = set()
        duplicates: list[str] = []
        for question in value:
            if question.id in seen:
                duplicates.append(question.id)
            seen.add(question.id)
        if duplicates:
            raise ValueError(f"duplicate question ids: {', '.join(sorted(set(duplicates)))}")
        return value

    @property
    def positives(self) -> list[GoldQuestion]:
        """The questions the corpus is expected to answer."""
        return [q for q in self.questions if not q.is_negative_control]

    @property
    def negatives(self) -> list[GoldQuestion]:
        """The negative controls, where answering at all is the failure."""
        return [q for q in self.questions if q.is_negative_control]

    def categories(self) -> dict[str, int]:
        """How many questions each category holds, in first-seen order."""
        counts: dict[str, int] = {}
        for question in self.questions:
            counts[question.category] = counts.get(question.category, 0) + 1
        return counts


def load_gold_set(path: Path | str | None = None) -> GoldSet:
    """Read a question set from JSON. `None` reads the set shipped beside this module."""
    source = Path(path) if path is not None else DEFAULT_GOLD_PATH
    data: Any = json.loads(source.read_text(encoding="utf-8"))
    return GoldSet.model_validate(data)


def load_gold(path: Path | str | None = None) -> list[GoldQuestion]:
    """Just the questions of a set, for a caller that does not need the surrounding note."""
    return load_gold_set(path).questions
