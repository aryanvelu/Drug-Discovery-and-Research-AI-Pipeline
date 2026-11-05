"""Adversarial tests for the isoform-aware structure handoff (`normalise.protein_site`, link tool; contract 15.2).

Three paths, owner-approved: (1) MANE protein identical to UniProt canonical -> direct; (2) exactly one UniProt
isoform identical to the MANE protein -> guard in that isoform's frame, carry the position to canonical by an
exact, unique +-flank window, guard canonical; (3) no identical isoform -> guard the MANE frame, same window rule
MANE -> canonical, guard canonical. Other isoforms' positions are listed only where the window occurs exactly once
AND the residue matches. Anything else refuses with candidate frames; no position is ever guessed.

Sequences are small and synthetic (alanine filler, the wild type is V and appears only where a test puts it), so
every window match or non-match below is decided by the test, not by chance. All services are in-memory fakes
behind httpx.MockTransport. No network, no LLM.
"""
from __future__ import annotations

import json
import re
from typing import Any

import pytest

from bioagents.steplog import MemorySink, StepLogger
from bioagents.structure.sources import Protein
from bioagents.tools import ToolContext, ToolRegistry
from bioagents.variants.models import NumberingMismatch, VariantDisagreement, banned_words
from bioagents.variants.normalise import (
    ISOFORM_MAP_FLANK,
    MAX_ISOFORMS_COMPARED,
    _canonical_from_window,
    _isoform_positions,
    _window_map,
    protein_site,
)
from bioagents.variants.tools import make_variant_interpreter_tools
from tests.structure import helpers as sh

from . import payloads as p
from .conftest import ENSEMBL, FIXED_NOW, UNIPROT
from .structure_fakes import AFDB, APP_UNIPROT, StructureVariantApi

RUN_ID = "isoform-handoff-run"
ACC = APP_UNIPROT  # P05067, the accession HGNC lists for APP in the fakes
ENSP = "ENSP00000999999"
REFSEQ = "NM_000484.4"  # the transcript of p.agreed_variant()


def seq(length: int, residues: dict[int, str] | None = None) -> str:
    return sh.sequence(length, residues)


def iso(n: int) -> str:
    return f"{ACC}-{n}"


def variant_at(position: int, wild_type: str = "Val") -> Any:
    """An agreed APP variant whose MANE protein change is `wild_type`<position>Ile (or Leu for a V)."""
    mutant = "Leu" if wild_type == "Ile" else "Ile"
    return p.agreed_variant(hgvs_p=f"NP_000475.1:p.({wild_type}{position}{mutant})")


def seed(api: StructureVariantApi, *, canonical: str, mane: str, isoforms: dict[str, str] | None = None,
         refseq_match: str | None = REFSEQ) -> StructureVariantApi:
    api.seed_gene(p.APP)
    return api.seed_protein(ACC, p.APP_ENSG, canonical=canonical, isoforms=isoforms or {}, mane_sequence=mane,
                            refseq_match=refseq_match, ensp=ENSP)


@pytest.fixture
def site_env(make_env):
    """make(canonical=..., mane=..., isoforms=...) -> env with only the protein side seeded."""

    def make(**kw: Any) -> Any:
        return make_env(seed(StructureVariantApi(), **kw))

    return make


# =========================================================================== the three paths


def test_path_1_identical_mane_is_direct_and_fetches_no_isoform(site_env):
    canonical = seq(60, {20: "V"})
    env = site_env(canonical=canonical, mane=canonical, isoforms={iso(2): seq(50, {10: "V"})})
    site = protein_site(env.http, env.structure_http, variant_at(20))
    assert (site.uniprot_id, site.position, site.mapping) == (ACC, 20, "mane_identical_to_canonical")
    assert site.isoform_id is None and site.mane_check is None and site.isoform_positions == {}
    assert env.api.fasta_requests() == []


def test_path_2_one_identical_isoform_guards_its_frame_and_maps_by_the_window(site_env):
    mane = seq(60, {20: "V"})
    env = site_env(canonical=seq(80, {50: "V"}), mane=mane,
                   isoforms={iso(2): mane, iso(3): seq(70, {40: "V"})})
    site = protein_site(env.http, env.structure_http, variant_at(20))
    assert (site.uniprot_id, site.position, site.wild_type) == (ACC, 50, "V")
    assert site.mapping == "isoform_flanking_window_exact"
    assert (site.isoform_id, site.isoform_position, site.mane_position) == (iso(2), 20, 20)
    assert site.isoform_check is not None and site.isoform_check.ok and site.isoform_check.isoform_used == iso(2)
    assert site.check.ok and site.check.isoform_used == ACC and site.check.found == "V50"
    assert site.mane_check is None
    assert site.isoform_positions == {iso(3): 40}  # the identical isoform itself is not listed again


def test_path_3_no_identical_isoform_guards_the_mane_frame_and_maps_it(site_env):
    env = site_env(canonical=seq(80, {50: "V"}), mane=seq(90, {70: "V"}), isoforms={iso(2): seq(60, {20: "V"})})
    site = protein_site(env.http, env.structure_http, variant_at(70))
    assert (site.uniprot_id, site.position, site.mapping) == (ACC, 50, "mane_flanking_window_exact")
    assert site.mane_position == 70 and site.mane_check is not None and site.mane_check.ok
    assert site.mane_check.isoform_used == f"{ENSP}.1"
    assert site.isoform_id is None and site.isoform_check is None
    assert site.isoform_positions == {iso(2): 20}


# =========================================================================== the window rule refuses


@pytest.mark.parametrize("path", ["isoform", "mane"])
def test_window_occurring_twice_in_canonical_refuses(site_env, path):
    mane = seq(60, {20: "V"})
    isoforms = {iso(2): mane} if path == "isoform" else {iso(2): seq(55)}
    env = site_env(canonical=seq(100, {30: "V", 70: "V"}), mane=mane, isoforms=isoforms)
    with pytest.raises(NumberingMismatch) as info:
        protein_site(env.http, env.structure_http, variant_at(20))
    assert "occurs 2 times" in info.value.message and "not exactly once" in info.value.message
    assert "never guessed" in info.value.message
    assert info.value.candidate_frames


@pytest.mark.parametrize("path", ["isoform", "mane"])
def test_window_absent_from_canonical_refuses(site_env, path):
    mane = seq(60, {20: "V"})
    isoforms = {iso(2): mane} if path == "isoform" else {}
    env = site_env(canonical=seq(80, {50: "I"}), mane=mane, isoforms=isoforms)
    with pytest.raises(NumberingMismatch) as info:
        protein_site(env.http, env.structure_http, variant_at(20))
    assert "occurs 0 times" in info.value.message


def test_window_with_a_single_flank_difference_is_not_matched_fuzzily(site_env):
    """One residue different inside the flank (W at 40, within +-15 of 50): exact match only, so refuse."""
    env = site_env(canonical=seq(80, {50: "V", 40: "W"}), mane=seq(60, {20: "V"}))
    with pytest.raises(NumberingMismatch) as info:
        protein_site(env.http, env.structure_http, variant_at(20))
    assert "occurs 0 times" in info.value.message


def test_a_flank_difference_just_outside_the_window_still_maps(site_env):
    """W at 34 is 16 residues from 50, outside the +-15 window: the exact window still occurs once."""
    env = site_env(canonical=seq(80, {50: "V", 34: "W"}), mane=seq(60, {20: "V"}))
    assert protein_site(env.http, env.structure_http, variant_at(20)).position == 50


def test_mane_frame_guard_failure_refuses_before_any_mapping(site_env):
    """hgvs_p says V30 but the MANE protein holds A there: the MANE-frame guard stops it."""
    env = site_env(canonical=seq(80, {50: "V"}), mane=seq(60, {20: "V"}))
    with pytest.raises(NumberingMismatch) as info:
        protein_site(env.http, env.structure_http, variant_at(30))
    assert "the MANE Select protein" in info.value.message and "A30" in info.value.message


def test_identical_isoform_guard_failure_refuses(site_env):
    mane = seq(60, {20: "V"})
    env = site_env(canonical=seq(80, {50: "V"}), mane=mane, isoforms={iso(2): mane})
    with pytest.raises(NumberingMismatch) as info:
        protein_site(env.http, env.structure_http, variant_at(30))
    assert f"isoform {iso(2)}" in info.value.message


def test_residue_different_at_the_mapped_canonical_position_refuses():
    """The canonical guard after the window: called with a wild type the window does not carry, canonical holds V
    at the mapped position, not I, so the mapping is refused rather than accepted on the window alone."""
    canonical = Protein(uniprot_id=ACC, sequence=seq(80, {50: "V"}), sequence_version=1, release="2026_04")
    with pytest.raises(NumberingMismatch) as info:
        _canonical_from_window(seq(60, {20: "V"}), "src", canonical, variant_at(20), "I", 20, ISOFORM_MAP_FLANK, [])
    assert "maps to canonical" in info.value.message and "position 50" in info.value.message
    assert "V50" in info.value.message and "not I" in info.value.message


def test_window_cut_at_a_short_protein_end_refuses(site_env):
    """A 12-aa MANE protein cannot give the minimum 16-residue window (flank 15 + the residue)."""
    env = site_env(canonical=seq(80, {50: "V"}), mane=seq(12, {5: "V"}))
    with pytest.raises(NumberingMismatch) as info:
        protein_site(env.http, env.structure_http, variant_at(5))
    assert "too short" in info.value.message


def test_a_flank_wider_than_the_mane_protein_refuses(site_env):
    env = site_env(canonical=seq(80, {50: "V"}), mane=seq(60, {20: "V"}))
    with pytest.raises(NumberingMismatch) as info:
        protein_site(env.http, env.structure_http, variant_at(20), flank=60)
    assert "too short" in info.value.message


def test_window_cut_at_one_end_but_long_enough_maps_and_says_so():
    source = seq(40, {3: "V"})
    target = seq(80, {13: "V"})
    mapped, detail = _window_map(source, "src", target, "tgt", 3, 15)
    assert mapped == 13
    assert "18-residue window 1-18" in detail and "cut at the sequence end" in detail


def test_window_map_edge_inputs():
    assert _window_map(seq(40, {3: "V"}), "src", seq(80), "tgt", 0, 15)[0] is None
    assert "outside" in _window_map(seq(40), "src", seq(80), "tgt", 41, 15)[1]
    assert _window_map(seq(40, {20: "V"}), "src", "", "tgt", 20, 15)[0] is None  # empty target
    # Overlapping occurrences count: an all-filler window occurs many times in all-filler canonical.
    mapped, detail = _window_map(seq(40), "src", seq(80), "tgt", 20, 15)
    assert mapped is None and "not exactly once" in detail


# =========================================================================== ambiguity in the isoform set


def test_two_identical_uniprot_isoforms_refuse_with_frames(site_env):
    mane = seq(60, {20: "V"})
    env = site_env(canonical=seq(80, {50: "V"}), mane=mane, isoforms={iso(2): mane, iso(3): mane})
    with pytest.raises(NumberingMismatch) as info:
        protein_site(env.http, env.structure_http, variant_at(20))
    assert "2 UniProt isoforms are identical" in info.value.message
    frames = info.value.candidate_frames
    assert any(iso(2) in f and "identical to the MANE protein" in f for f in frames), frames
    assert any(iso(3) in f and "identical to the MANE protein" in f for f in frames), frames
    assert env.api.structure_requests() == []


def test_more_than_the_isoform_cap_refuses_without_fetching_any(site_env):
    many = {iso(n): seq(60, {20: "V"}) for n in range(2, MAX_ISOFORMS_COMPARED + 3)}  # 41 named isoforms
    assert len(many) == MAX_ISOFORMS_COMPARED + 1
    env = site_env(canonical=seq(80, {50: "V"}), mane=seq(90, {70: "V"}), isoforms=many)
    with pytest.raises(NumberingMismatch) as info:
        protein_site(env.http, env.structure_http, variant_at(70))
    assert str(MAX_ISOFORMS_COMPARED + 1) in info.value.message
    assert env.api.fasta_requests() == []


def test_exactly_the_isoform_cap_is_still_compared(site_env):
    many = {iso(n): seq(60 + n) for n in range(2, MAX_ISOFORMS_COMPARED + 2)}  # 40, none holding the window
    env = site_env(canonical=seq(80, {50: "V"}), mane=seq(90, {70: "V"}), isoforms=many)
    site = protein_site(env.http, env.structure_http, variant_at(70))
    assert site.position == 50 and site.isoform_positions == {}
    assert len(env.api.fasta_requests()) == MAX_ISOFORMS_COMPARED


@pytest.mark.parametrize("flank", [0, -1, True, 1.5, "15", None])
def test_flank_below_one_or_not_an_int_is_a_value_error_before_any_request(site_env, flank):
    env = site_env(canonical=seq(80, {50: "V"}), mane=seq(60, {20: "V"}))
    with pytest.raises(ValueError):
        protein_site(env.http, env.structure_http, variant_at(20), flank=flank)
    assert env.api.requests == []


# =========================================================================== isoform_positions


def test_isoform_positions_skip_duplicated_windows_flank_differences_and_absent_windows(site_env):
    env = site_env(
        canonical=seq(80, {50: "V"}), mane=seq(90, {70: "V"}),
        isoforms={
            iso(2): seq(100, {20: "V", 70: "V"}),  # window twice
            iso(3): seq(70, {40: "V"}),  # once: listed
            iso(4): seq(70, {40: "V", 45: "W"}),  # flank differs: not an exact window
            iso(5): seq(70),  # absent
            iso(6): seq(10, {5: "V"}),  # too short to hold the window
        },
    )
    site = protein_site(env.http, env.structure_http, variant_at(70))
    assert site.isoform_positions == {iso(3): 40}


def test_isoform_positions_exclude_a_different_residue():
    source = seq(60, {20: "V"})
    same = Protein(uniprot_id=iso(2), sequence=seq(70, {40: "V"}), sequence_version=1, release="r")
    # Asked for I while the window carries V: the isoform holds V at the mapped position, so it is excluded.
    assert _isoform_positions(source, "src", [same], "I", 20, ISOFORM_MAP_FLANK) == {}
    assert _isoform_positions(source, "src", [same], "V", 20, ISOFORM_MAP_FLANK) == {iso(2): 40}
    assert _isoform_positions(source, "src", [same], "V", 20, ISOFORM_MAP_FLANK, skip=iso(2)) == {}


# =========================================================================== through the link tool


class Rig:
    """Agent 7's tools on a registry, with a recording run logger returned by the logger factory."""

    def __init__(self, env: Any) -> None:
        self.env = env
        self.api: StructureVariantApi = env.api
        self.memory = MemorySink()
        self.logger = StepLogger(RUN_ID, [self.memory])
        self.factory_calls: list[str] = []

        def factory(run_id: str) -> StepLogger:
            self.factory_calls.append(run_id)
            return self.logger

        self.registry = ToolRegistry()
        for tool in make_variant_interpreter_tools(
            env.http, env.gnomad_http, settings=env.settings, structure_http=env.structure_http,
            logger_factory=factory, now=lambda: FIXED_NOW,
        ):
            self.registry.register(tool)

    def link(self, **args: Any) -> dict[str, Any]:
        result = self.registry.execute("link_variant_to_structure", {"variant": p.V717I_C, **args},
                                       ToolContext(run_id=RUN_ID))
        assert result.ok, result.content
        return json.loads(result.content)

    def guards(self) -> list[Any]:
        return [r for r in self.memory.records if r.kind == "guard"]


# V717I through both normalisers; canonical has the window at 737, so every frame number differs.
CANONICAL_737 = seq(790, {737: "V"})
MANE_717 = seq(770, {717: "V"})


@pytest.fixture
def link_rig(make_env):
    def make(*, mane: str, isoforms: dict[str, str], canonical: str = CANONICAL_737, structures: bool = True) -> Rig:
        api = StructureVariantApi()
        api.seed_v717i()
        seed(api, canonical=canonical, mane=mane, isoforms=isoforms)
        if structures:
            api.seed_app_structures()
        return Rig(make_env(api))

    return make


PATHS = {
    "isoform": dict(mane=MANE_717, isoforms={iso(2): MANE_717, iso(3): seq(700, {650: "V"})}),
    "mane": dict(mane=seq(800, {717: "V"}), isoforms={iso(2): MANE_717, iso(3): seq(700, {650: "V"})}),
}


@pytest.mark.parametrize("path", sorted(PATHS))
def test_handoff_always_uses_the_canonical_accession_and_position(link_rig, path):
    rig = link_rig(**PATHS[path])
    out = rig.link()
    assert out["status"] == "ok" and out["measured"] is False
    assert out["handoff"]["check_residue_numbering"] == {"uniprot_id": ACC, "wild_type": "V", "position": 737}
    assert out["handoff"]["find_structures"]["uniprot_id"] == ACC
    assert (out["site"]["uniprot_id"], out["site"]["position"], out["site"]["frame"]) == (ACC, 737, "UniProt canonical")
    assert out["provenance"]["parameters"]["uniprot_id"] == ACC
    # Structures were searched on the canonical accession, never an isoform id or the ENSP.
    afdb_paths = [r.url.path for r in rig.api.structure_requests() if r.url.host == AFDB]
    assert afdb_paths and all(path_.endswith(f"/{ACC}") for path_ in afdb_paths)
    expected_other = {iso(3): 650} if path == "isoform" else {iso(2): 717, iso(3): 650}
    assert {o["uniprot_id"]: o["position"] for o in out["site"]["other_isoform_positions"]} == expected_other


@pytest.mark.parametrize("path", sorted(PATHS))
def test_measured_is_false_and_no_coordinate_file_is_fetched(link_rig, path):
    rig = link_rig(**PATHS[path])
    out = rig.link()
    assert out["measured"] is False
    assert not any("/files/" in r.url.path or r.url.host == "files.rcsb.org" for r in rig.api.structure_requests())


@pytest.mark.parametrize("path", sorted(PATHS))
def test_statements_say_exact_local_match_and_never_claim_a_shared_exon(link_rig, path):
    out = rig_out = link_rig(**PATHS[path]).link()
    statements = rig_out["statements"]
    joined = " ".join(statements)
    assert "correspond by an exact local sequence match" in joined
    assert "does not say they share an exon" in joined
    for statement in statements:
        assert banned_words(statement) == [], statement
        assert not re.search(r"(?i)\bsame exon\b", statement), statement
        if re.search(r"(?i)exon", statement):
            assert re.search(r"(?i)\bnot\b", statement), f"exon mentioned without a negation: {statement}"
    assert out["site"]["mapping"]["note"] == "exact local sequence match; not a claim that the frames share an exon"
    assert "exact local sequence match" in out["site"]["mapping"]["detail"]
    assert "exon" not in out["site"]["mapping"]["detail"]
    if path == "isoform":
        assert any(f"V717 in isoform {iso(2)}" in s and "ok in both frames" in s for s in statements)
    else:
        assert any(f"V717 in the MANE Select protein {ENSP}.1" in s and "identical to no UniProt isoform" in s
                   for s in statements)


def test_guard_step_on_the_runs_logger_carries_every_frame_isoform_path(link_rig):
    rig = link_rig(**PATHS["isoform"], structures=False)
    rig.link()
    guards = rig.guards()
    assert len(guards) == 1 and rig.factory_calls == [RUN_ID] and guards[0].run_id == RUN_ID
    output = guards[0].output
    assert output["ok"] is True and output["mapping"] == "isoform_flanking_window_exact"
    assert (output["canonical_position"], output["mane_position"]) == (737, 717)
    assert (output["isoform_id"], output["isoform_position"]) == (iso(2), 717)
    assert output["isoform_check"]["ok"] is True and output["isoform_check"]["isoform_used"] == iso(2)
    assert output["mane_check"] is None
    assert output["isoform_positions"] == {iso(3): 650}
    assert guards[0].inputs["hgvs_p"] == "NP_000475.1:p.(Val717Ile)"


def test_guard_step_on_the_runs_logger_carries_every_frame_mane_path(link_rig):
    rig = link_rig(**PATHS["mane"], structures=False)
    rig.link()
    output = rig.guards()[0].output
    assert output["ok"] is True and output["mapping"] == "mane_flanking_window_exact"
    assert (output["canonical_position"], output["mane_position"]) == (737, 717)
    assert output["isoform_id"] is None and output["isoform_position"] is None
    assert output["mane_check"]["ok"] is True and output["mane_check"]["isoform_used"] == f"{ENSP}.1"
    assert output["isoform_positions"] == {iso(2): 717, iso(3): 650}


def test_a_refused_window_is_logged_as_a_failed_guard_and_searches_no_structure(link_rig):
    rig = link_rig(mane=seq(800, {717: "V"}), isoforms={}, canonical=seq(790, {200: "V", 737: "V"}))
    out = rig.link()
    assert out["status"] == "numbering_mismatch" and out["may_continue"] is False
    assert "site" not in out and "handoff" not in out
    assert rig.api.structure_requests() == []
    assert [g.output for g in rig.guards()] == [{"ok": False, "reason": "numbering_mismatch"}]


# =========================================================================== disagree never reaches UniProt


def test_protein_site_refuses_disagree_before_any_request(site_env):
    mane = seq(60, {20: "V"})
    env = site_env(canonical=seq(80, {50: "V"}), mane=mane, isoforms={iso(2): mane})
    with pytest.raises(VariantDisagreement):
        protein_site(env.http, env.structure_http, p.disagree_variant())
    assert env.api.requests == []


def test_link_refuses_disagree_without_touching_uniprot_ensembl_or_structures(make_env):
    api = StructureVariantApi()
    api.seed_disagreement()
    seed(api, canonical=CANONICAL_737, mane=MANE_717, isoforms={iso(2): MANE_717})
    rig = Rig(make_env(api))
    out = rig.link()
    assert out["status"] == "refused" and out["refusal_kind"] == "disagree"
    assert not {UNIPROT, ENSEMBL} & set(rig.api.hosts)
    assert rig.api.fasta_requests() == [] and rig.api.structure_requests() == []
    assert rig.guards() == []
