"""Plain data models for fetched literature (contract section 9.3). No database code here."""
from __future__ import annotations

from datetime import date

from pydantic import BaseModel, Field


class Author(BaseModel):
    """One author; a collective author (a consortium) is stored with the whole name in `family`."""

    family: str
    given: str = ""


class Section(BaseModel):
    """A named block of text. Full-text sections use abstract/introduction/methods/results/discussion/other;
    structured-abstract sections keep the journal's own label (for example "BACKGROUND")."""

    name: str
    text: str


class Article(BaseModel):
    """One paper's metadata and abstract, parsed from PubMed (full text is fetched separately)."""

    pmid: str | None = None
    pmcid: str | None = None
    doi: str | None = None  # only ever copied from the record; never guessed
    title: str
    authors: list[Author] = Field(default_factory=list)
    journal: str | None = None
    pub_year: int
    pub_date: date | None = None  # only set when the record gives a complete year-month-day
    abstract_sections: list[Section] = Field(default_factory=list)
    license: str | None = None
    has_full_text: bool = False
    url: str | None = None


class OAInfo(BaseModel):
    """What PMC says about one article's licence (contract names OAInfo but does not define it)."""

    pmcid: str
    license: str | None = None  # e.g. "CC BY 4.0"; None when the article states no recognisable licence
    license_url: str | None = None
    reuse_allowed: bool  # True only for an article in the PMC Open Access subset with a recognised CC licence
    commercial_use_allowed: bool  # True when additionally the licence has no NonCommercial clause
