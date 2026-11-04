"""Builders for the miRNA tests: miRBase mature.fa text, the CURRENT listing, ENCORI TSV bodies, a client.

Real fixtures (miRBase 23.1 names, accessions and sequences): miR-15a-5p and miR-16-5p share the seed AGCAGCA
(one family); let-7a-5p, miR-1-3p and miR-124-3p each have their own seed. The rest of a "full" release is
synthetic (seeded random 22-mers) so a body passes the >= 2,000 human records plausibility check.
"""
from __future__ import annotations

import random
from collections.abc import Callable, Sequence
from typing import Any

import httpx

from bioagents.genomics.cache import GenomicsHTTPClient
from bioagents.transcripts.mirna import ENCORI_COLUMNS, MIRBASE_RELEASE, MatureMirna, MirbaseRelease, make_mirna_client
from tests.genomics.helpers import Router

MIRBASE_DIR = "mirbase.org/download/CURRENT/"
ENCORI_PATH = "rnasysu.com/encori/api/miRNATarget"

MIR15A = MatureMirna(name="hsa-miR-15a-5p", accession="MIMAT0000068", sequence="UAGCAGCACAUAAUGGUUUGUG")
MIR16 = MatureMirna(name="hsa-miR-16-5p", accession="MIMAT0000069", sequence="UAGCAGCACGUAAAUAUUGGCG")
LET7A = MatureMirna(name="hsa-let-7a-5p", accession="MIMAT0000062", sequence="UGAGGUAGUAGGUUGUAUAGUU")
MIR1 = MatureMirna(name="hsa-miR-1-3p", accession="MIMAT0000416", sequence="UGGAAUGUAAAGAAGUAUGUAU")
MIR124 = MatureMirna(name="hsa-miR-124-3p", accession="MIMAT0000422", sequence="UAAGGCACGCGGUGAAUGCC")
REAL = [MIR15A, MIR16, LET7A, MIR1, MIR124]


def synthetic_mirnas(n: int, seed: int = 0, prefix: str = "hsa-miR-t") -> list[MatureMirna]:
    rng = random.Random(seed)
    return [
        MatureMirna(name=f"{prefix}{i}-5p", accession=f"MIMAT9{i:06d}",
                    sequence="".join(rng.choice("ACGU") for _ in range(22)))
        for i in range(n)
    ]


def mature_fasta(human: Sequence[MatureMirna] | None = None, *, n_synthetic: int = 2100, html: bool = False) -> str:
    """mature.fa text: the given human records (default REAL + synthetic) plus some non-human records."""
    records = list(human) if human is not None else REAL + synthetic_mirnas(n_synthetic)
    lines: list[str] = []
    for i, m in enumerate(records):
        species = "Homo sapiens"
        lines.append(f">{m.name} {m.accession} {species} {m.name.split('-', 1)[1]}")
        lines.append(m.sequence)
        if i < 3:  # interleave a few non-human records, which must be ignored
            lines.append(f">cel-let-{i}-5p MIMAT00000{i:02d} Caenorhabditis elegans let-{i}")
            lines.append("UGAGGUAGUAGGUUGUAUAGUU")
    text = "\n".join(lines) + "\n"
    if html:
        # the verified shape: `<p>&gt;cel-let-7-5p MIMAT0000001 ...<br>UGAG...<br>`
        body = text.replace(">", "&gt;").replace("\n", "<br>")
        return f"<p>{body}</p>"
    return text


def listing(release: str = MIRBASE_RELEASE) -> str:
    return (f"<html><head><title>Index of /download/CURRENT</title></head><body><pre>README\n"
            f"THIS IS RELEASE {release}\nmature.fa\nhairpin.fa</pre></body></html>")


def release_of(human: Sequence[MatureMirna]) -> MirbaseRelease:
    return MirbaseRelease(release=MIRBASE_RELEASE, sha256="0" * 64,
                          source_url="https://mirbase.org/download/CURRENT/mature.fa",
                          n_records=len(human), human=list(human))


def encori_row(mirna_id: str, name: str, gene_id: str = "ENSG00000177628", gene_name: str = "GBA", *,
               clip: int = 3, degra: int = 0, start: int = 155234500, cell: str = "HEK293") -> list[str]:
    values: dict[str, Any] = {
        "miRNAid": mirna_id, "miRNAname": name, "geneID": gene_id, "geneName": gene_name, "geneType": "protein_coding",
        "chromosome": "chr1", "narrowStart": start, "narrowEnd": start + 20, "broadStart": start - 10,
        "broadEnd": start + 30, "strand": "-", "clipExpNum": clip, "degraExpNum": degra, "RBP": "AGO2",
        "PITA": 1, "RNA22": 0, "miRmap": 1, "microT": 0, "miRanda": 1, "PicTar": 0, "TargetScan": 1,
        "TDMDScore": 0, "phyloP": 0.5, "pancancerNum": 0, "cellline/tissue": cell,
    }
    return [str(values[c]) for c in ENCORI_COLUMNS]


def encori_tsv(rows: Sequence[Sequence[str]] = (), *, header: Sequence[str] = ENCORI_COLUMNS,
               trailer: str | None = None) -> str:
    lines = ["# ENCORI: The Encyclopedia of RNA Interactomes", "# Please cite: Zhou K. et al. 2026",
             "\t".join(header)]
    lines += ["\t".join(r) for r in rows]
    if trailer is not None:
        lines.append(trailer)
    return "\n".join(lines) + "\n"


UNKNOWN_TARGET = encori_tsv(trailer='The "target" parameter haven\'t been set correctly! Please check it.')


def text(body: str, status: int = 200) -> httpx.Response:
    return httpx.Response(status, content=body.encode("utf-8"), headers={"content-type": "text/plain"})


def encori_by_target(answers: dict[str, str]) -> Callable[[httpx.Request], httpx.Response]:
    """An ENCORI handler answering per `target` parameter; an unlisted target gets the unknown-target body."""

    def handler(request: httpx.Request) -> httpx.Response:
        return text(answers.get(request.url.params.get("target", ""), UNKNOWN_TARGET))

    return handler


def mirbase_routes(*, release: str = MIRBASE_RELEASE, fasta: str | None = None) -> dict[str, Any]:
    body = fasta if fasta is not None else mature_fasta()
    return {
        MIRBASE_DIR + "mature.fa": lambda request: httpx.Response(200, content=body.encode("utf-8")),
        MIRBASE_DIR: text(listing(release)),
    }


def make_test_mirna_client(router: Router, fake_time) -> GenomicsHTTPClient:
    return make_mirna_client(transport=httpx.MockTransport(router), sleep=fake_time.sleep, clock=fake_time.clock,
                             rng=lambda: 0.5)
