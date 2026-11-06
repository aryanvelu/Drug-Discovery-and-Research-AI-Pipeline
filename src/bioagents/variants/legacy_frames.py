"""Documented legacy numbering frames for protein names such as tau P301L (contract 17.7).

Some genes have one numbering convention the literature uses for protein changes, different from UniProt
canonical: tau mutations are numbered on the 441-aa 2N4R isoform, and GBA1 / APOE changes on the mature
protein with the signal peptide removed. When a legacy name does not pass on canonical, `normalise.py` reads it
in the gene's frame from this table, and still runs every residue and mapping check. Genes not listed keep the
exact-isoform rule. Adding or changing an entry is a contract change.

Every entry was checked live on 2026-11-05 (UniProt REST, release 2026_04, released 04-November-2026; HGNC
REST `fetch/hgnc_id`):

* MAPT, HGNC:6893 -> UniProt P10636 (HGNC `uniprot_ids` ["P10636"]). Canonical P10636 is 758 aa with
  residue 301 = F. Isoform P10636-8, named "Tau-F" with synonyms "Tau-4" and "2N4R", is 441 aa with residue
  301 = P. (P10636-5 "Tau-C" / 2N3R also has P301; the table picks 2N4R, the conventional tau numbering.)
* GBA1, HGNC:4177 -> UniProt P04062 (536 aa). Feature "Signal" 1-39 (evidence ECO:0000269). Canonical
  residue 409 = N, residue 370 = F, so legacy N370 = canonical N409.
* APOE, HGNC:613 -> UniProt P02649 (317 aa). Feature "Signal" 1-18 (evidence ECO:0000269). Canonical
  residue 130 = C (112 = S) and 176 = R (158 = H), so legacy C112 = C130 and R158 = R176.

The offsets above are the live UniProt signal-peptide ends. At run time the fetched canonical entry's
`signal_peptide_end` must still equal the table offset, or the frame is not applied.
"""
from __future__ import annotations

import logging
from collections.abc import Mapping
from types import MappingProxyType
from typing import Literal

from pydantic import BaseModel, ConfigDict, model_validator

logger = logging.getLogger(__name__)

FrameKind = Literal["isoform", "mature"]


class DocumentedFrame(BaseModel):
    """One gene's documented legacy numbering frame: a UniProt isoform, or the mature protein at an offset."""

    model_config = ConfigDict(frozen=True)

    hgnc_id: str
    symbol: str
    kind: FrameKind
    isoform: str | None = None  # UniProt isoform id, e.g. P10636-8, when kind == "isoform"
    offset: int | None = None  # canonical position = legacy position + offset, when kind == "mature"
    description: str  # one line, e.g. "isoform P10636-8, 2N4R tau"
    source: str  # what was checked, where and when

    @model_validator(mode="after")
    def _one_frame(self) -> DocumentedFrame:
        """An isoform frame names an isoform and no offset; a mature frame has a positive offset and no isoform."""
        if self.kind == "isoform" and (not self.isoform or "-" not in self.isoform or self.offset is not None):
            raise ValueError(f"{self.hgnc_id}: an isoform frame needs an isoform id like P10636-8 and no offset")
        if self.kind == "mature" and (self.offset is None or self.offset < 1 or self.isoform is not None):
            raise ValueError(f"{self.hgnc_id}: a mature frame needs a positive offset and no isoform")
        return self


_ENTRIES = (
    DocumentedFrame(
        hgnc_id="HGNC:6893",
        symbol="MAPT",
        kind="isoform",
        isoform="P10636-8",
        description="isoform P10636-8, 2N4R tau",
        source="UniProt P10636 release 2026_04, checked 2026-11-05: isoform P10636-8 (Tau-F; synonyms Tau-4, "
        "2N4R) is 441 aa with residue 301 = P; tau mutations are conventionally numbered on 2N4R tau",
    ),
    DocumentedFrame(
        hgnc_id="HGNC:4177",
        symbol="GBA1",
        kind="mature",
        offset=39,
        description="mature protein, signal peptide 1-39 removed",
        source="UniProt P04062 release 2026_04, checked 2026-11-05: Signal 1-39 (ECO:0000269); canonical "
        "residue 409 = N, so legacy N370S = N409S",
    ),
    DocumentedFrame(
        hgnc_id="HGNC:613",
        symbol="APOE",
        kind="mature",
        offset=18,
        description="mature protein, signal peptide 1-18 removed",
        source="UniProt P02649 release 2026_04, checked 2026-11-05: Signal 1-18 (ECO:0000269); canonical "
        "residues 130 = C and 176 = R, so legacy C112R = C130R and R158C = R176C",
    ),
)

LEGACY_FRAMES: Mapping[str, DocumentedFrame] = MappingProxyType({entry.hgnc_id: entry for entry in _ENTRIES})


def documented_frame(hgnc_id: str | None) -> DocumentedFrame | None:
    """The documented legacy numbering frame for a gene's HGNC id, or None when the gene is not in the table."""
    if not hgnc_id:
        return None
    return LEGACY_FRAMES.get(hgnc_id.strip().upper())
