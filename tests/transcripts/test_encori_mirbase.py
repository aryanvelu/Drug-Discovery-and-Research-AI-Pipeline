"""ENCORI CLIP-supported interactions and the miRBase 23.1 cache (contract 15.4, 15.8, 15.10).

ENCORI attacks: a header that is not the verified one; the "target parameter" message read as an empty answer;
the previous-symbol fallback (GBA1 -> GLUC -> GBA); rows of another Ensembl gene used; names mapped loosely or
unmapped names dropped; responses cached. miRBase attacks: a CURRENT that is not 23.1; a cached file whose bytes
or sidecar no longer match; a body that is not a plausible release.
"""
from __future__ import annotations

import hashlib
import json

import httpx
import pytest

from bioagents.genomics.cache import GenomicsHTTPClient, HttpCache
from bioagents.genomics.ids import GeneIdentity
from bioagents.llm.errors import LLMError
from bioagents.transcripts.mirna import (
    ENCORI_COLUMNS,
    MIRNA_HOSTS,
    MirbaseError,
    EncoriUnknownTarget,
    encori_interactions,
    load_mirbase,
    parse_encori,
    parse_mature_fasta,
)
from tests.genomics.helpers import Router
from tests.transcripts.mirna_helpers import (
    LET7A,
    MIR15A,
    MIR16,
    REAL,
    ENCORI_PATH,
    MIRBASE_DIR,
    UNKNOWN_TARGET,
    encori_by_target,
    encori_row,
    encori_tsv,
    listing,
    make_test_mirna_client,
    mature_fasta,
    mirbase_routes,
    release_of,
    synthetic_mirnas,
    text,
)

GBA1 = GeneIdentity(hgnc_id="HGNC:4177", symbol="GBA1", ensembl_id="ENSG00000177628", prev_symbols=["GLUC", "GBA"])
MIRBASE = release_of(REAL)


@pytest.fixture
def client(fake_time):
    made: list[GenomicsHTTPClient] = []

    def _make(routes) -> tuple[GenomicsHTTPClient, Router]:
        router = routes if isinstance(routes, Router) else Router(routes)
        http = make_test_mirna_client(router, fake_time)
        made.append(http)
        return http, router

    yield _make
    for http in made:
        http.close()


def gba_rows() -> list[list[str]]:
    return [
        encori_row(MIR15A.accession, MIR15A.name, clip=5),
        encori_row(MIR16.accession, MIR16.name, clip=2, start=155234600),
    ]


# ------------------------------------------------------------------------------ header and messages


def test_the_verified_header_parses():
    rows = parse_encori(encori_tsv(gba_rows()))
    assert [r["miRNAname"] for r in rows] == [MIR15A.name, MIR16.name]
    assert rows[0]["geneID"] == "ENSG00000177628"


@pytest.mark.parametrize(
    "header",
    [
        [c if c != "miRNAname" else "miRNAName" for c in ENCORI_COLUMNS],  # one letter's case
        [c for c in ENCORI_COLUMNS if c != "geneID"],  # one column missing
        [ENCORI_COLUMNS[1], ENCORI_COLUMNS[0], *ENCORI_COLUMNS[2:]],  # two columns swapped
        ["miRNAid miRNAname geneID"],  # space separated
        [" miRNAid", *ENCORI_COLUMNS[1:]],
    ],
)
def test_any_other_header_is_refused_rather_than_guessed(header):
    with pytest.raises(ValueError, match="header"):
        parse_encori(encori_tsv(gba_rows(), header=header))


def test_a_body_with_no_header_at_all_is_refused():
    with pytest.raises(ValueError):
        parse_encori("# only a comment\n\n")
    with pytest.raises(ValueError):
        parse_encori("<html>Service unavailable</html>\n")


def test_the_target_parameter_message_is_an_unknown_symbol_not_an_empty_answer():
    with pytest.raises(EncoriUnknownTarget):
        parse_encori(UNKNOWN_TARGET)
    # also when it is the only line, with no header before it
    with pytest.raises(EncoriUnknownTarget):
        parse_encori('The "target" parameter haven\'t been set correctly!\n')


def test_a_header_only_body_is_a_known_symbol_with_no_rows():
    assert parse_encori(encori_tsv()) == []


# ------------------------------------------------------------------------------ the symbol fallback


def test_gba1_falls_back_to_previous_symbols_in_order(client):
    http, router = client({ENCORI_PATH: encori_by_target({"GBA": encori_tsv(gba_rows())})})
    result = encori_interactions(http, GBA1, MIRBASE)
    assert result.found is True
    assert result.symbols_tried == ["GBA1", "GLUC", "GBA"]
    assert result.symbol_queried == "GBA"
    assert [p["target"] for p in router.params] == ["GBA1", "GLUC", "GBA"]
    for params in router.params:
        assert params["assembly"] == "hg38" and params["geneType"] == "mRNA" and params["miRNA"] == "all"
        assert params["clipExpNum"] == "1" and params["programNum"] == "1"


def test_the_approved_symbol_is_tried_first_and_stops_the_search_when_known(client):
    http, router = client({ENCORI_PATH: encori_by_target({"GBA1": encori_tsv(gba_rows()),
                                                          "GBA": encori_tsv(gba_rows())})})
    result = encori_interactions(http, GBA1, MIRBASE)
    assert result.symbols_tried == ["GBA1"] and result.symbol_queried == "GBA1"
    assert len(router.requests) == 1


def test_a_known_symbol_with_no_rows_is_not_found_in_this_source(client):
    http, router = client({ENCORI_PATH: encori_by_target({"GBA1": encori_tsv()})})
    result = encori_interactions(http, GBA1, MIRBASE)
    assert result.found is False
    assert result.interactions == [] and result.symbols_tried == ["GBA1"]


def test_every_symbol_unknown_is_not_found_with_all_tried(client):
    http, _ = client({ENCORI_PATH: encori_by_target({})})
    result = encori_interactions(http, GBA1, MIRBASE)
    assert result.found is False and result.symbol_queried is None
    assert result.symbols_tried == ["GBA1", "GLUC", "GBA"]


def test_clip_minimum_is_sent(client):
    http, router = client({ENCORI_PATH: encori_by_target({"GBA1": encori_tsv(gba_rows())})})
    encori_interactions(http, GBA1, MIRBASE, clip_exp_num=4)
    assert router.params[0]["clipExpNum"] == "4"


# ------------------------------------------------------------------------------ rows of other genes


def test_rows_for_another_ensembl_gene_are_dropped_and_counted(client):
    rows = gba_rows() + [
        encori_row(LET7A.accession, LET7A.name, gene_id="ENSG00000160766", gene_name="GBAP1"),
        encori_row(MIR16.accession, MIR16.name, gene_id="ENSG00000999999", gene_name="GBA"),
    ]
    http, _ = client({ENCORI_PATH: encori_by_target({"GBA": encori_tsv(rows)})})
    result = encori_interactions(http, GBA1, MIRBASE)
    assert result.other_gene_rows == 2
    assert len(result.interactions) == 2
    assert {i.gene_id for i in result.interactions} == {"ENSG00000177628"}


def test_only_other_gene_rows_is_not_found_but_still_counted(client):
    rows = [encori_row(LET7A.accession, LET7A.name, gene_id="ENSG00000160766", gene_name="GBAP1")]
    http, _ = client({ENCORI_PATH: encori_by_target({"GBA1": encori_tsv(rows)})})
    result = encori_interactions(http, GBA1, MIRBASE)
    assert result.found is False and result.other_gene_rows == 1


def test_a_versioned_gene_id_in_encori_matches_the_stable_id(client):
    rows = [encori_row(MIR15A.accession, MIR15A.name, gene_id="ENSG00000177628.15")]
    http, _ = client({ENCORI_PATH: encori_by_target({"GBA1": encori_tsv(rows)})})
    result = encori_interactions(http, GBA1, MIRBASE)
    assert result.found is True and result.other_gene_rows == 0


# ------------------------------------------------------------------------------ name mapping to miRBase 23.1


def test_names_map_by_mimat_first_then_exact_name_and_unmapped_are_kept(client):
    rows = [
        encori_row(MIR15A.accession, "hsa-miR-15a"),  # old name, known MIMAT -> mapped and renamed
        encori_row("MIMAT0099999", MIR16.name),  # unknown MIMAT, exact 23.1 name -> mapped by name
        encori_row(LET7A.accession, MIR16.name),  # MIMAT and name disagree: MIMAT wins
        encori_row("MIMAT0088888", "hsa-mir-16-5p"),  # wrong case: not an exact name -> unmapped
        encori_row("MIMAT0077777", "hsa-miR-9999-3p"),  # unknown everywhere -> unmapped
        encori_row("MIMAT0077777", "hsa-miR-9999-3p", start=1),  # the same unmapped name twice: listed once
    ]
    http, _ = client({ENCORI_PATH: encori_by_target({"GBA1": encori_tsv(rows)})})
    result = encori_interactions(http, GBA1, MIRBASE)
    by_row = [(i.encori_mirna_name, i.mirbase_name, i.mapped) for i in result.interactions]
    assert by_row == [
        ("hsa-miR-15a", MIR15A.name, True),
        (MIR16.name, MIR16.name, True),
        (MIR16.name, LET7A.name, True),
        ("hsa-mir-16-5p", None, False),
        ("hsa-miR-9999-3p", None, False),
        ("hsa-miR-9999-3p", None, False),
    ]
    assert len(result.interactions) == len(rows)  # unmapped rows are never dropped
    assert result.unmapped_names == ["hsa-mir-16-5p", "hsa-miR-9999-3p"]
    assert result.renamed == {"hsa-miR-15a": MIR15A.name, MIR16.name: LET7A.name}


# ------------------------------------------------------------------------------ never cached


def test_encori_is_fetched_every_time_even_through_a_caching_client(tmp_path, fake_time):
    router = Router({ENCORI_PATH: encori_by_target({"GBA1": encori_tsv(gba_rows())})})
    cache_dir = tmp_path / "http-cache"
    http = GenomicsHTTPClient(HttpCache(cache_dir), transport=httpx.MockTransport(router), min_interval_s=0.0,
                              allowed_hosts=MIRNA_HOSTS, sleep=fake_time.sleep, clock=fake_time.clock,
                              rng=lambda: 0.5)
    try:
        encori_interactions(http, GBA1, MIRBASE)
        encori_interactions(http, GBA1, MIRBASE)
    finally:
        http.close()
    assert len(router.requests) == 2
    assert not cache_dir.exists() or not any(cache_dir.iterdir())


def test_a_changed_encori_answer_is_seen_on_the_next_call(client):
    answers = [text(encori_tsv(gba_rows()[:1])), text(encori_tsv(gba_rows()))]
    http, _ = client({ENCORI_PATH: answers})
    assert len(encori_interactions(http, GeneIdentity(hgnc_id="HGNC:4177", symbol="GBA1",
                                                      ensembl_id="ENSG00000177628"), MIRBASE).interactions) == 1
    assert len(encori_interactions(http, GeneIdentity(hgnc_id="HGNC:4177", symbol="GBA1",
                                                      ensembl_id="ENSG00000177628"), MIRBASE).interactions) == 2


# ------------------------------------------------------------------------------ the miRBase cache


def test_load_mirbase_downloads_checks_and_caches_with_a_sha256_sidecar(client, tmp_path):
    http, router = client(mirbase_routes())
    release = load_mirbase(http, tmp_path)
    body = mature_fasta().encode("utf-8")
    assert release.release == "23.1"
    assert release.sha256 == hashlib.sha256(body).hexdigest()
    assert len(release.human) == len(REAL) + 2100  # non-human records ignored
    assert all(m.name.startswith("hsa-") for m in release.human)
    data = tmp_path / "mirbase" / "mature_23.1.fa"
    meta = json.loads((tmp_path / "mirbase" / "mature_23.1.json").read_text())
    assert data.read_bytes() == body
    assert meta["sha256"] == release.sha256 and meta["release"] == "23.1"
    assert not list((tmp_path / "mirbase").glob("*.part"))
    # served from the cache the second time: no request at all
    http2, router2 = client(Router({}))
    assert load_mirbase(http2, tmp_path) == release
    assert router2.requests == []


@pytest.mark.parametrize("current", ["22.1", "24", "23.2", "23"])
def test_a_current_that_is_not_23_1_is_refused_before_downloading(client, tmp_path, current):
    http, router = client(mirbase_routes(release=current))
    with pytest.raises(MirbaseError, match=current):
        load_mirbase(http, tmp_path)
    assert not any("mature.fa" in t for t in router.targets)
    assert not (tmp_path / "mirbase" / "mature_23.1.fa").exists()


def test_a_listing_with_no_release_number_is_refused(client, tmp_path):
    http, _ = client({MIRBASE_DIR: text("<html>maintenance</html>")})
    with pytest.raises(MirbaseError):
        load_mirbase(http, tmp_path)


def _cache_once(client, tmp_path):
    http, _ = client(mirbase_routes())
    return load_mirbase(http, tmp_path)


def test_a_tampered_cached_file_is_refused_and_never_returned(client, tmp_path):
    original = _cache_once(client, tmp_path)
    data = tmp_path / "mirbase" / "mature_23.1.fa"
    tampered = data.read_bytes().replace(MIR15A.sequence.encode(), b"UAGCAGCACAUAAUGGUUUGUC", 1)
    data.write_bytes(tampered)
    # with miRBase unreachable, the tampered file must not be used as a fallback
    http, _ = client({MIRBASE_DIR: httpx.Response(404)})
    with pytest.raises((LLMError, MirbaseError)):
        load_mirbase(http, tmp_path)
    # with miRBase reachable, it is downloaded again and the cache repaired
    http2, router2 = client(mirbase_routes())
    again = load_mirbase(http2, tmp_path)
    assert again == original
    assert any("mature.fa" in t for t in router2.targets)
    assert data.read_bytes() != tampered


def test_the_sidecar_is_re_verified_on_every_load(client, tmp_path):
    _cache_once(client, tmp_path)
    meta_path = tmp_path / "mirbase" / "mature_23.1.json"
    http_ok, router_ok = client(Router({}))
    load_mirbase(http_ok, tmp_path)  # valid: served from the cache
    assert router_ok.requests == []
    for change in ({"sha256": "f" * 64}, {"release": "22.1"}):
        meta = json.loads(meta_path.read_text())
        meta.update(change)
        meta_path.write_text(json.dumps(meta))
        http, router = client(mirbase_routes())
        load_mirbase(http, tmp_path)
        assert any("mature.fa" in t for t in router.targets), change  # not trusted: fetched again
    meta_path.write_text("not json")
    http, router = client(mirbase_routes())
    load_mirbase(http, tmp_path)
    assert any("mature.fa" in t for t in router.targets)


def test_a_cache_without_its_sidecar_is_not_trusted(client, tmp_path):
    _cache_once(client, tmp_path)
    (tmp_path / "mirbase" / "mature_23.1.json").unlink()
    http, router = client(mirbase_routes())
    load_mirbase(http, tmp_path)
    assert any("mature.fa" in t for t in router.targets)


@pytest.mark.parametrize(
    "body",
    [
        mature_fasta(n_synthetic=100),  # far fewer than 2,000 human records
        mature_fasta(REAL + [REAL[0].model_copy(update={"name": "hsa-miR-bad", "sequence": "UAGXAGCA"})]
                     + synthetic_mirnas(2100)),  # one malformed sequence
        "<html><body>Not found</body></html>",
        "",
    ],
)
def test_an_implausible_body_is_refused_and_not_cached(client, tmp_path, body):
    http, _ = client(mirbase_routes(fasta=body))
    with pytest.raises(MirbaseError):
        load_mirbase(http, tmp_path)
    assert not (tmp_path / "mirbase" / "mature_23.1.fa").exists()
    assert not (tmp_path / "mirbase" / "mature_23.1.json").exists()


def test_the_html_wrapped_file_parses_like_plain_fasta():
    plain = parse_mature_fasta(mature_fasta(REAL, n_synthetic=0))
    wrapped = parse_mature_fasta(mature_fasta(REAL, n_synthetic=0, html=True))
    assert wrapped == plain
    assert [m.name for m in plain if m.name.startswith("hsa-")] == [m.name for m in REAL]
    assert next(m for m in plain if m.name == MIR15A.name) == MIR15A


def test_listing_helper_states_the_release():
    assert "THIS IS RELEASE 23.1" in listing()
