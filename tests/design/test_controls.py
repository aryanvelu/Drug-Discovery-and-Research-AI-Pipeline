"""Adversarial tests for the static controls checklist (contract 19.1, piece 9.1)."""
from __future__ import annotations

import pytest

from bioagents.design.controls import ASSAYS, CONTROLS_VERSION, CURATION_NOTE, controls_checklist

FOUR = ("microglia_phagocytosis", "ipsc_neuron_viability", "qpcr", "elisa")
SECTIONS = ("positive", "negative", "vehicle", "technical", "normalisation", "blinding", "randomisation")


def test_exactly_the_four_assays():
    assert tuple(ASSAYS) == FOUR


@pytest.mark.parametrize("assay", FOUR)
def test_each_assay_has_every_section(assay):
    checklist = controls_checklist(assay)
    for section in SECTIONS:
        items = getattr(checklist, section)
        assert items, f"{assay}: {section} is empty"
        assert all(isinstance(item, str) and item.strip() for item in items)
    assert checklist.assay == assay
    assert checklist.evidence_tier == "computational_prediction"


@pytest.mark.parametrize("assay", FOUR)
def test_marked_for_domain_review(assay):
    checklist = controls_checklist(assay)
    assert checklist.curation == "curated by the coordinator 2026-11-07, needs domain review"
    assert checklist.curation == CURATION_NOTE
    assert checklist.version == CONTROLS_VERSION


@pytest.mark.parametrize("assay", ["western_blot", "QPCR", "qPCR", "", "elisa ", "microglia phagocytosis",
                                   "../../etc/passwd", None, 3])
def test_other_assays_refused(assay):
    with pytest.raises(ValueError):
        controls_checklist(assay)  # type: ignore[arg-type]


def test_returned_lists_are_copies():
    first = controls_checklist("qpcr")
    first.positive.append("tampered")
    assert "tampered" not in controls_checklist("qpcr").positive
