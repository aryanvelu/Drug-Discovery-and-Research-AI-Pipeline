"""Agent 7 end to end with foreign text carrying banned words (contract 17.8 item 1, piece 5.13).

The real loop, registry, variant tools and guard run with a scripted FakeLLMClient and the in-memory variant
services. A ClinVar lookup error or a gnomAD warning that carries banned words must not stop the run: the report
is `ok`, the surviving database facts still become findings, and no banned word reaches the evidence the model or
the dossier sees. No network, database or API key.
"""
from __future__ import annotations

import socket
from typing import Any

import pytest

from bioagents.variants import tools as tools_module
from bioagents.variants.models import BANNED_WORDS_RE, banned_words
from tests.agents.test_variant_interpreter import Run, happy_script
from tests.variants import payloads as p
from tests.variants.structure_fakes import StructureVariantApi

PYDANTIC = "ValidationError: 1 validation error for ClinVarRecord: proven pathogenic damaging"
GRAPHQL = 'Validation error of type FieldUndefined: Field "faf95" is proven undefined'


@pytest.fixture(autouse=True)
def _forbid_real_network(monkeypatch: pytest.MonkeyPatch) -> None:
    def deny(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("real network access attempted in an agent 7 test")

    monkeypatch.setattr(socket.socket, "connect", deny)
    monkeypatch.setattr(socket, "create_connection", deny)
    monkeypatch.setattr(socket, "getaddrinfo", deny)


def assert_evidence_clean(report: Any) -> None:
    evidence = report.evidence
    texts = ([i.statement for i in evidence.items] + evidence.gaps + evidence.conflicts
             + evidence.acmg_code_suggestions)
    for text in texts:
        assert banned_words(text) == [], text
    for gap in evidence.gaps:
        assert BANNED_WORDS_RE.search(gap) is None and '"' not in gap, gap
    for finding in report.findings:
        assert banned_words(finding.statement) == [], finding.statement


def test_a_banned_word_clinvar_error_still_gives_an_ok_report_with_the_other_findings(monkeypatch):
    def boom(*args: Any, **kwargs: Any) -> Any:
        raise ValueError(PYDANTIC)

    monkeypatch.setattr(tools_module, "clinvar_lookup", boom)
    run = Run(happy_script())
    report = run.report
    assert report.status == "ok", report
    assert sorted(f.payload["source"] for f in report.findings) == ["Ensembl VEP consequence", "gnomAD"]
    assert any(g.startswith("ClinVar lookup failed") and "[...]" in g for g in report.evidence.gaps)
    assert_evidence_clean(report)


def test_gnomad_data_with_a_banned_word_warning_keeps_its_finding():
    api = StructureVariantApi().seed_v717i()
    api.gnomad[p.V717I_GNOMAD_ID]["errors"] = [{"message": GRAPHQL}]
    run = Run(happy_script(), api=api)
    report = run.report
    assert report.status == "ok", report
    assert "gnomAD" in [f.payload["source"] for f in report.findings]
    assert report.evidence.frequency is not None
    assert any(g.startswith("gnomAD warning:") and "[...]" in g for g in report.evidence.gaps)
    assert_evidence_clean(report)
