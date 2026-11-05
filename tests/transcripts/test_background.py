"""The human MANE Select background (contract 15.3): what goes in, what is excluded, and the checked cache.

The standard synthetic set (tests/transcripts/helpers.py) keeps T1 and T2 and excludes eight MANE Select
rows, one per reason; a MANE Plus Clinical row with a clean sequence must not enter at all.
"""
from __future__ import annotations

import hashlib
import json
import math
import threading
import time
from pathlib import Path

import httpx
import pytest

from bioagents.genomics.cache import sha256_hex
from bioagents.llm.errors import LLMError
from bioagents.tools import ToolContext
from bioagents.transcripts import tools as tools_module
from bioagents.transcripts.background import (
    CACHE_FILE,
    NO_PROTEIN_NOTE,
    background_checksum,
    background_from_texts,
    build_background,
    load_cached_background,
)
from bioagents.transcripts.mane import GTF_FILE, PROTEIN_FASTA_FILE, RNA_FASTA_FILE, SUMMARY_FILE
from bioagents.transcripts.models import TranscriptError
from bioagents.transcripts.seqstats import FEATURES, cai_weights, kozak_score
from tests.transcripts.helpers import (
    EXPECTED_EXCLUSIONS,
    T1_CDS,
    T1_UTR3,
    T1_UTR5,
    T2_CDS,
    T2_UTR3,
    T2_UTR5,
    FakeEnsembl,
    Router,
    gz,
    mane_routes,
    protein_fasta_text,
    standard_proteins,
    standard_texts,
    summary_text,
    t1,
)

# ------------------------------------------------------------------------------ what goes in


def test_only_clean_mane_select_transcripts_enter_and_each_exclusion_is_counted(background):
    assert background.n_transcripts == 2  # T1 and T2; the clean Plus Clinical T11 is not a Select row
    assert background.exclusions == EXPECTED_EXCLUSIONS
    assert background.n_excluded == 8
    assert background.mane_version == "1.5"
    assert background.mane_ensembl_release == "113"


def test_pooled_codon_counts_are_the_sense_codons_of_the_kept_cds(background):
    # T1: ATG GCC AAA GAA CTG | TAA ; T2: ATG GGC TGG | TGA. Stops are not counted; T11 (AAG) is not in.
    assert background.codon_counts == {"AAA": 1, "ATG": 2, "CTG": 1, "GAA": 1, "GCC": 1, "GGC": 1, "TGG": 1}
    assert background.codon_weights == cai_weights(background.codon_counts)
    assert background.codon_weights["GCC"] == 1.0
    assert background.codon_weights["GCA"] == 0.5  # unseen: 0.5 pseudocount over 1
    assert "ATG" not in background.codon_weights


def test_base_frequency_is_over_the_kept_cdna(background):
    pooled = T1_UTR5 + T1_CDS + T1_UTR3 + T2_UTR5 + T2_CDS + T2_UTR3
    for base in "ACGT":
        assert background.base_frequency[base] == pytest.approx(pooled.count(base) / len(pooled))


def test_features_are_sorted_values_over_kept_transcripts(background):
    features = background.features
    assert set(features) == set(FEATURES)
    assert features["utr5_len"] == [3.0, 16.0]
    assert features["utr3_len"] == [3.0, 10.0]
    # T1 has one uORF (ATG at 0-based 2, in-frame TAG at 8); T2 has none
    assert features["uorf_count"] == [0.0, 1.0]
    # T1 5' UTR CCATGACCTAGCCACC: 8 C + 2 G of 16; T2 GCA: 2 of 3
    assert features["utr5_gc"] == pytest.approx([0.625, 2 / 3])
    # T1 GC3: thirds of ATG GCC AAA GAA CTG = G C A A G -> 3/5; T2: ATG GGC TGG -> G C G -> 1
    assert features["gc3"] == pytest.approx([0.6, 1.0])
    # every amino acid of T1 and T2 is seen once: ENC is undefined for both and never stored as a number
    assert features["enc"] == []
    for values in features.values():
        assert values == sorted(values)
        assert not any(math.isnan(v) for v in values)


def test_the_kozak_matrix_uses_only_complete_contexts(background):
    # T2's 5' UTR is 3 nt: no -6..-1 context. Only T1 (GCCACC ATGGC) contributes.
    assert background.kozak_n_contexts == 1
    assert len(background.kozak_pwm) == 11
    context = "GCCACC" + "ATGGC"
    # one context: observed base (1 + 1) / (1 + 4) = 0.4 per position, against the background frequency
    expected = sum(math.log2(0.4 / background.base_frequency[base]) for base in context)
    assert kozak_score(context, background.kozak_pwm) == pytest.approx(expected)
    assert background.features["kozak_score"] == [pytest.approx(expected)]


def test_the_checksum_covers_everything_but_itself(background):
    payload = background.model_dump_json(exclude={"checksum"})
    assert background.checksum == hashlib.sha256(payload.encode("utf-8")).hexdigest()
    assert background_checksum(background) == background.checksum


def test_describe_text(background):
    line = background.describe()
    assert "MANE Select v1.5" in line
    assert "n=2 transcripts" in line
    assert "8 excluded" in line
    assert "Ensembl release 113" in line


def test_no_clean_transcript_refuses_to_build():
    summary, fasta, gtf = standard_texts()
    only_bad = summary_text(*[line for line in summary.splitlines()[1:] if "ENST00000000003" in line])
    with pytest.raises(TranscriptError):
        background_from_texts(only_bad, fasta, gtf, source_files={}, mane_ensembl_release="113")


def test_a_bad_summary_header_stops_the_build():
    _, fasta, gtf = standard_texts()
    with pytest.raises(ValueError, match="header"):
        background_from_texts("symbol\tstatus\nX\tY\n", fasta, gtf, source_files={}, mane_ensembl_release="113")


# ---------------------------------------------------------------------- build_background and its cache


def mane_router() -> Router:
    return Router(mane_routes())


def test_build_downloads_once_records_file_hashes_and_caches(make_client, tmp_path):
    http, router = make_client(mane_router())
    directory = tmp_path / "bg"
    built = build_background(http, directory)
    summary, fasta, gtf = standard_texts()
    # Piece 5.4 (contract 15.9): the MANE Ensembl protein FASTA is downloaded too, and hashed like the rest.
    assert built.source_files == {
        SUMMARY_FILE: sha256_hex(gz(summary)),
        RNA_FASTA_FILE: sha256_hex(gz(fasta)),
        GTF_FILE: sha256_hex(gz(gtf)),
        PROTEIN_FASTA_FILE: sha256_hex(gz(protein_fasta_text(standard_proteins()))),
    }
    assert built.n_transcripts == 2
    assert built.notes == []  # the protein file was available: no fallback note
    assert built.exclusions == EXPECTED_EXCLUSIONS  # T4 has no protein, so its internal TGA still excludes it
    assert built.n_selenoproteins == 0
    assert sum(1 for target in router.targets if target.endswith(PROTEIN_FASTA_FILE)) == 1
    assert (directory / CACHE_FILE).is_file()
    assert not list(directory.glob("*.part"))  # written atomically

    # a second call is served from the cache: no request at all
    http2, router2 = make_client(Router({}))
    again = build_background(http2, directory)
    assert router2.requests == []
    assert again == built


def _rewrite(path: Path, **changes) -> None:
    data = json.loads(path.read_text(encoding="utf-8"))
    data.update(changes)
    path.write_text(json.dumps(data), encoding="utf-8")


def test_an_edited_cache_fails_its_checksum_and_is_rebuilt(make_client, tmp_path):
    directory = tmp_path / "bg"
    http, _ = make_client(mane_router())
    build_background(http, directory)
    _rewrite(directory / CACHE_FILE, n_transcripts=999)
    assert load_cached_background(directory) is None
    http2, router2 = make_client(mane_router())
    rebuilt = build_background(http2, directory)
    assert rebuilt.n_transcripts == 2
    assert any("summary" in target for target in router2.targets)  # it downloaded again
    assert load_cached_background(directory) == rebuilt  # and repaired the file


def test_a_cache_of_another_mane_version_is_rebuilt_even_with_a_valid_checksum(make_client, tmp_path, background):
    directory = tmp_path / "bg"
    directory.mkdir()
    other = background.model_copy(update={"mane_version": "1.4"})
    other.checksum = background_checksum(other)
    (directory / CACHE_FILE).write_text(other.model_dump_json(), encoding="utf-8")
    assert load_cached_background(directory) is None
    http, router = make_client(mane_router())
    assert build_background(http, directory).mane_version == "1.5"
    assert router.requests  # rebuilt from the downloads


@pytest.mark.parametrize("damage", ["truncate", "garbage", "empty", "no_checksum"])
def test_a_damaged_cache_is_never_trusted(tmp_path, background, damage):
    directory = tmp_path / "bg"
    directory.mkdir()
    text = background.model_dump_json()
    if damage == "truncate":
        text = text[: len(text) // 2]
    elif damage == "garbage":
        text = "not json"
    elif damage == "empty":
        text = ""
    else:
        data = json.loads(text)
        data["checksum"] = ""
        text = json.dumps(data)
    (directory / CACHE_FILE).write_text(text, encoding="utf-8")
    assert load_cached_background(directory) is None


def test_a_missing_cache_is_none(tmp_path):
    assert load_cached_background(tmp_path / "nothing-here") is None


def test_a_valid_cache_round_trips(background_dir, background):
    assert load_cached_background(background_dir) == background


@pytest.mark.parametrize("status", [400, 403, 404, 410])
def test_a_4xx_protein_fasta_builds_without_proteins_and_records_a_note(make_client, tmp_path, status):
    """Background docstring (piece 5.4): HTTP 4xx on the protein FASTA -> selenoproteins stay excluded, with a note."""
    http, router = make_client(Router(mane_routes(protein=httpx.Response(status))))
    directory = tmp_path / "bg"
    built = build_background(http, directory)
    assert built.notes == [NO_PROTEIN_NOTE]
    assert PROTEIN_FASTA_FILE not in built.source_files  # nothing was downloaded, so nothing is hashed
    assert set(built.source_files) == {SUMMARY_FILE, RNA_FASTA_FILE, GTF_FILE}
    assert built.n_transcripts == 2
    assert built.exclusions == EXPECTED_EXCLUSIONS
    assert built.n_selenoproteins == 0
    # the note survives the cache round trip, so a later reader still sees why selenoproteins are missing
    assert load_cached_background(directory) == built
    assert load_cached_background(directory).notes == [NO_PROTEIN_NOTE]


def test_a_5xx_protein_fasta_never_silently_builds_without_proteins(make_client, tmp_path):
    # A transient server failure must not become a permanently cached background without selenoproteins.
    http, router = make_client(Router(mane_routes(protein=httpx.Response(503))))
    with pytest.raises(LLMError):
        build_background(http, tmp_path / "bg")
    assert not (tmp_path / "bg" / CACHE_FILE).exists()


def test_a_selenoprotein_with_its_protein_joins_the_background_through_the_download(make_client, tmp_path):
    proteins = {**standard_proteins(), "ENST00000000004.1": "MUA"}
    http, _ = make_client(Router(mane_routes(protein=protein_fasta_text(proteins))))
    built = build_background(http, tmp_path / "bg")
    assert built.n_transcripts == 3
    assert built.n_selenoproteins == 1
    assert "internal stop codon" not in built.exclusions
    assert built.notes == []


def test_a_readme_of_another_mane_version_stops_the_build(make_client, tmp_path):
    http, router = make_client(Router(mane_routes(readme="MANE Version\t1.6\nEnsembl Release\t118\n")))
    with pytest.raises(ValueError):
        build_background(http, tmp_path / "bg")
    assert not (tmp_path / "bg" / CACHE_FILE).exists()


# ---------------------------------------------------------------- built once under concurrent calls


def test_the_tools_build_the_background_once_under_concurrent_first_calls(
    make_client, make_identity_client, tmp_path, background, monkeypatch
):
    calls: list[int] = []
    calls_lock = threading.Lock()

    def slow_build(http, cache_dir):
        with calls_lock:
            calls.append(1)
        time.sleep(0.2)  # long enough that every thread arrives while the first build is running
        return background

    monkeypatch.setattr(tools_module, "build_background", slow_build)
    routes = FakeEnsembl(t1()).routes()
    routes.update(mane_routes())
    http, _ = make_client(routes)
    identity_http, _ = make_identity_client({})
    tools = {tool.name: tool for tool in tools_module.make_transcript_tools(http, identity_http, tmp_path / "bg")}
    stats_tool = tools["transcript_sequence_stats"]
    orfs_tool = tools["find_orfs"]
    results: list[dict] = []
    errors: list[BaseException] = []

    def call(index: int) -> None:
        try:
            tool = stats_tool if index % 2 else orfs_tool
            raw = {"transcript_id": "ENST00000000001"}
            if tool is orfs_tool:  # contract 15.13: find_orfs options are required; send the stated defaults
                raw.update(min_aa=10, start_codons=["ATG"], region="all", max_orfs=50)
            args = tool.input_model.model_validate(raw, strict=True)
            results.append(tool.fn(args, ToolContext(run_id=f"run-{index}")))
        except BaseException as exc:  # noqa: BLE001 - reported below
            errors.append(exc)

    threads = [threading.Thread(target=call, args=(i,)) for i in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=30)
    assert errors == []
    assert len(results) == 8
    assert all(result["status"] == "ok" for result in results)
    assert len(calls) == 1
