"""Piece 5.2's two new tools, `summarise_evidence` and `link_variant_to_structure`, and `normalise.protein_site`.

Pinned for link_variant_to_structure: it never measures (`measured` is false on every result); it hands a position
over only when Ensembl's MANE refseq_match equals the variant's transcript AND the MANE position reaches UniProt
canonical (identical sequence, or an exact unique +-15 window; owner-approved isoform-aware handoff) AND
`check_residue_numbering` passes in every frame; an unmappable canonical/MANE difference stops with
`numbering_mismatch` and candidate frames, while MAPT's real shape maps P693 -> P618; a failed structure search is `structures_error`, never "no structures";
the guard step is logged on the run's own logger; predicted structures carry their own tier.

Pinned for summarise_evidence: it refuses `disagree` without asking a source, never suggests PM2_supporting? on a
gnomAD error or a missing gnomAD id, and hands its code-written evidence to the sink.

All services are in-memory fakes behind httpx.MockTransport. No network, no LLM.
"""
from __future__ import annotations

import json
from typing import Any

import pytest

from bioagents.steplog import MemorySink, StepLogger
from bioagents.tools import ToolContext, ToolRegistry
from bioagents.variants.evidence import VariantEvidence
from bioagents.variants.models import NumberingMismatch, VariantDisagreement, banned_words
from bioagents.variants.normalise import protein_site
from bioagents.variants.tools import make_variant_interpreter_tools
from tests.structure import helpers as sh
from tests.tools.strict_helpers import assert_strict_within_budget

from . import payloads as p
from .conftest import ENSEMBL, EUTILS, FIXED_NOW, GNOMAD, HGNC, UNIPROT, status
from .structure_fakes import (
    AFDB,
    APP_UNIPROT,
    MAPT_C,
    MAPT_EXPECTED_ISOFORM_POSITIONS,
    MAPT_G,
    MAPT_HGNC,
    MAPT_MANE_C,
    MAPT_MANE_ENSP,
    MAPT_MANE_P,
    MAPT_MANE_REFSEQ,
    RCSB_FILES,
    RCSB_SEARCH,
    StructureVariantApi,
)

RUN_ID = "variant-test-run"


class Rig:
    """An Env plus a registry holding agent 7's seven tools, an evidence sink and a recording run logger."""

    def __init__(self, env: Any, *, structure: bool = True) -> None:
        self.env = env
        self.api: StructureVariantApi = env.api
        self.sink: list[VariantEvidence] = []
        self.memory = MemorySink()
        self.logger = StepLogger(RUN_ID, [self.memory])
        self.factory_calls: list[str] = []

        def factory(run_id: str) -> StepLogger:
            self.factory_calls.append(run_id)
            return self.logger

        self.registry = ToolRegistry()
        for tool in make_variant_interpreter_tools(
            env.http, env.gnomad_http, settings=env.settings, structure_http=env.structure_http if structure else None,
            evidence_sink=self.sink, logger_factory=factory, now=lambda: FIXED_NOW,
        ):
            self.registry.register(tool)

    def run(self, name: str, args: Any) -> tuple[Any, Any]:
        result = self.registry.execute(name, args, ToolContext(run_id=RUN_ID))
        return result, (json.loads(result.content) if result.ok else result.content)

    def guard_steps(self) -> list[Any]:
        return [r for r in self.memory.records if r.kind == "guard"]


@pytest.fixture
def rig(make_env) -> Rig:
    return Rig(make_env(StructureVariantApi()))


def assert_shape(out: dict[str, Any]) -> None:
    assert next(iter(out)) == "status"
    for key in ("message", "statements", "evidence_tier", "licence", "commercial_use_ok", "disclaimer", "provenance"):
        assert key in out, key
    assert out["provenance"]["timestamp"] == FIXED_NOW.isoformat()
    for statement in out["statements"]:
        assert banned_words(statement) == [], statement


# =========================================================================== registry surface


def test_the_interpreter_registry_has_exactly_the_seven_variant_tools(rig):
    names = sorted(s.name for s in rig.registry.specs())
    assert names == sorted(["normalise_variant", "get_clinvar_record", "get_population_frequency",
                            "get_vep_annotation", "get_dbsnp_history", "summarise_evidence",
                            "link_variant_to_structure"])
    specs = rig.registry.specs()
    for spec in specs:
        assert spec.input_schema["additionalProperties"] is False
    # Contract 15.13: strict only within the API's limits (all strict when the whole registry fits).
    assert_strict_within_budget(specs)


@pytest.mark.parametrize(
    "args",
    [
        {"variant": p.V717I_C, "max_structures": 0},
        {"variant": p.V717I_C, "max_structures": 11},
        {"variant": p.V717I_C, "max_structures": "5"},
        {"variant": p.V717I_C, "max_structures": 2.0},
        {"variant": p.V717I_C, "include_predicted": "yes"},
        {"variant": p.V717I_C, "include_predicted": 1},
        {"variant": p.V717I_C, "pdb_id": "1AAA"},
        {"variant": "https://evil.example/x"},
        {"variant": p.V717I_C, "numbering": "uniprot"},
    ],
)
def test_bad_link_arguments_are_rejected_before_any_request(rig, args):
    result, _ = rig.run("link_variant_to_structure", args)
    assert result.ok is False and result.error_kind == "invalid_arguments"
    assert rig.api.requests == []
    assert rig.guard_steps() == []


@pytest.mark.parametrize("args", [{"variant": p.V717I_C, "extra": 1}, {"variant": ""}, {"variant": 7}])
def test_bad_summarise_arguments_are_rejected_before_any_request(rig, args):
    result, _ = rig.run("summarise_evidence", args)
    assert result.ok is False and result.error_kind == "invalid_arguments"
    assert rig.api.requests == []


# =========================================================================== link_variant_to_structure


def seed_app(api: StructureVariantApi, **kw: Any) -> StructureVariantApi:
    return api.seed_v717i().seed_app_protein(**kw)


def test_link_hands_over_the_checked_site_and_lists_structures_without_measuring(rig):
    seed_app(rig.api).seed_app_structures()
    result, out = rig.run("link_variant_to_structure", {"variant": p.V717I_C})
    assert result.ok, out
    assert_shape(out)
    assert out["status"] == "ok" and out["measured"] is False
    site = out["site"]
    assert (site["uniprot_id"], site["position"], site["wild_type"]) == (APP_UNIPROT, 717, "V")
    assert site["numbering_check"]["ok"] is True
    assert out["handoff"]["check_residue_numbering"] == {"uniprot_id": APP_UNIPROT, "wild_type": "V", "position": 717}
    kinds = {s["kind"]: s for s in out["structures"]}
    assert kinds["experimental"]["evidence_tier"] == "database" and kinds["experimental"]["is_prediction"] is False
    assert kinds["predicted"]["evidence_tier"] == "computational_prediction"
    assert kinds["predicted"]["is_prediction"] is True
    assert out["structures_error"] is None
    assert any("computational predictions" in s for s in out["statements"])
    assert any("Nothing was measured" in s for s in out["statements"])
    # Nothing was downloaded and nothing measured: no coordinate file was ever requested.
    assert not [r for r in rig.api.requests if r.url.host == RCSB_FILES]
    assert not any("/files/" in r.url.path for r in rig.api.requests if r.url.host == AFDB)


def test_link_logs_the_guard_on_the_runs_own_logger(rig):
    seed_app(rig.api).seed_app_structures()
    rig.run("link_variant_to_structure", {"variant": p.V717I_C})
    guards = rig.guard_steps()
    assert len(guards) == 1
    assert guards[0].name == "check_residue_numbering"
    assert guards[0].run_id == RUN_ID and rig.factory_calls == [RUN_ID]
    assert guards[0].output["ok"] is True
    assert guards[0].inputs["hgvs_g"] == p.V717I_G


def test_link_refuses_when_mane_refseq_match_differs_from_the_variant_transcript(rig):
    seed_app(rig.api, refseq_match="NM_201414.3")
    result, out = rig.run("link_variant_to_structure", {"variant": p.V717I_C})
    assert result.ok, out
    assert out["status"] == "invalid" and out["may_continue"] is False
    assert out.get("measured", False) is False and "site" not in out and "structures" not in out
    assert rig.api.structure_requests() == []
    assert [g.output["ok"] for g in rig.guard_steps()] == [False]


def test_link_refuses_when_ensembl_gives_no_mane_refseq_match(rig):
    """Contract brief: hand over only when the MANE refseq_match EQUALS the variant transcript. A missing
    refseq_match is not equality, so nothing may be handed over and no structure looked up."""
    seed_app(rig.api, refseq_match=None).seed_app_structures()
    result, out = rig.run("link_variant_to_structure", {"variant": p.V717I_C})
    assert result.ok, out
    assert out["status"] != "ok", "a site was handed over with no MANE refseq_match to compare"
    assert "site" not in out
    assert rig.api.structure_requests() == []


def test_link_refuses_when_mane_differs_from_canonical_and_the_window_is_not_unique_even_if_the_residue_matches(rig):
    """Same residue at 717 but a different sequence elsewhere, and canonical holds the +-15 window around 717
    twice (a second V at 100 in the same filler): the frames cannot be related uniquely, so nothing is handed
    over. Before the isoform-aware handoff any MANE/canonical difference refused; now only an unmappable one does.
    """
    canonical = sh.sequence(770, {717: "V", 100: "V"})
    different = sh.sequence(770, {717: "V", 100: "V", 5: "W"})
    seed_app(rig.api, mane_sequence=different, uniprot_sequence=canonical).seed_app_structures()
    result, out = rig.run("link_variant_to_structure", {"variant": p.V717I_C})
    assert result.ok, out
    assert out["status"] == "numbering_mismatch" and out["may_continue"] is False
    assert "occurs 2 times" in out["message"]
    assert "site" not in out
    assert rig.api.structure_requests() == []
    assert [g.output["ok"] for g in rig.guard_steps()] == [False]


def test_link_maps_a_mane_protein_that_differs_from_canonical_by_a_unique_exact_window(rig):
    """The old refusal fixture (MANE differs from canonical only at residue 5) now maps: the window around V717
    occurs exactly once in canonical, so canonical 717 is handed over, labelled as a window mapping."""
    different = sh.sequence(770, {717: "V", 5: "W"})
    seed_app(rig.api, mane_sequence=different).seed_app_structures()
    result, out = rig.run("link_variant_to_structure", {"variant": p.V717I_C})
    assert result.ok, out
    assert out["status"] == "ok" and out["measured"] is False
    assert out["site"]["mapping"]["method"] == "mane_flanking_window_exact"
    assert out["handoff"]["check_residue_numbering"] == {"uniprot_id": APP_UNIPROT, "wild_type": "V", "position": 717}


def test_link_refuses_when_the_canonical_residue_does_not_match(rig):
    seed_app(rig.api, uniprot_sequence=sh.sequence(770, {717: "L"})).seed_app_structures()
    result, out = rig.run("link_variant_to_structure", {"variant": p.V717I_C})
    assert out["status"] == "numbering_mismatch"
    assert out["candidate_frames"]
    assert rig.api.structure_requests() == []
    assert [g.output["ok"] for g in rig.guard_steps()] == [False]


def test_mapt_like_canonical_and_mane_difference_is_a_numbering_mismatch_with_frames(rig):
    """`seed_mapt`: the MANE protein equals isoform P10636-8 (now served as FASTA), but this canonical holds no
    P at all, so the 2N4R window around P301 is absent from it and the handoff must refuse with frames."""
    rig.api.seed_mapt()
    result, out = rig.run("link_variant_to_structure", {"variant": MAPT_C})
    assert result.ok, out
    assert_shape(out)
    assert out["status"] == "numbering_mismatch"
    assert list(out)[1:3] == ["message", "candidate_frames"]
    assert any(sh.TAU_ISOFORM_ID in f for f in out["candidate_frames"]), out["candidate_frames"]
    assert "No structure was looked up" in out["message"]
    assert rig.api.structure_requests() == []
    assert out.get("measured", False) is False
    guards = rig.guard_steps()
    assert len(guards) == 1 and guards[0].output == {"ok": False, "reason": "numbering_mismatch"}
    assert "occurs 0 times" in out["message"]


def test_link_hands_mapt_p693_over_as_canonical_p618_through_the_mane_window(rig):
    """MAPT's real shape (live 2026-11-04): the 833-aa MANE protein equals no isoform; P693 -> canonical P618."""
    rig.api.seed_mapt_mane()
    result, out = rig.run("link_variant_to_structure", {"variant": MAPT_C})
    assert result.ok, out
    assert_shape(out)
    assert out["status"] == "ok" and out["measured"] is False
    site = out["site"]
    assert (site["uniprot_id"], site["position"], site["wild_type"]) == (sh.TAU_ID, 618, "P")
    assert site["hgvs_p"] == MAPT_MANE_P
    assert site["mane"]["position"] == 693 and site["mane"]["numbering_check"]["ok"] is True
    assert site["isoform"] is None
    assert site["mapping"]["method"] == "mane_flanking_window_exact"
    assert {o["uniprot_id"]: o["position"] for o in site["other_isoform_positions"]} == MAPT_EXPECTED_ISOFORM_POSITIONS
    assert out["handoff"]["check_residue_numbering"] == {"uniprot_id": sh.TAU_ID, "wild_type": "P", "position": 618}
    assert out["handoff"]["find_structures"]["uniprot_id"] == sh.TAU_ID
    guards = rig.guard_steps()
    assert len(guards) == 1 and guards[0].output["ok"] is True
    assert (guards[0].output["canonical_position"], guards[0].output["mane_position"]) == (618, 693)


def test_protein_site_for_mapt_maps_mane_p693_to_canonical_p618_and_names_2n4r_p301(env_mapt):
    env, variant = env_mapt
    site = protein_site(env.http, env.structure_http, variant)
    assert (site.uniprot_id, site.position, site.wild_type) == (sh.TAU_ID, 618, "P")
    assert site.mane_position == 693 and site.mane_protein == f"{MAPT_MANE_ENSP}.6"
    assert site.mane_check is not None and site.mane_check.ok is True
    assert site.check.ok is True and site.check.isoform_used == sh.TAU_ID
    assert site.isoform_id is None and site.isoform_position is None and site.isoform_check is None
    assert site.mapping == "mane_flanking_window_exact"
    assert site.isoform_positions == MAPT_EXPECTED_ISOFORM_POSITIONS
    assert site.isoform_positions[sh.TAU_ISOFORM_ID] == 301  # the 2N4R name of the same residue


def test_protein_site_for_mapt_still_refuses_with_frames_when_canonical_holds_the_window_twice(make_env):
    """The same real-shape MAPT, but canonical carries the window at two places: refused, never guessed."""
    doubled = sh.sequence(758, {301: "F", 618: "P", 100: "P"})
    env = make_env(StructureVariantApi().seed_mapt_mane(canonical=doubled))
    variant = p.agreed_variant(hgvs_c=MAPT_MANE_C, hgvs_p=MAPT_MANE_P, transcript=MAPT_MANE_REFSEQ,
                               gene_hgnc_id=MAPT_HGNC, hgvs_g=MAPT_G, clingen_ca_id="CA225444")
    with pytest.raises(NumberingMismatch) as info:
        protein_site(env.http, env.structure_http, variant)
    assert "occurs 2 times" in info.value.message
    assert any("P693" in f or "position 693" in f for f in info.value.candidate_frames), info.value.candidate_frames
    assert any(sh.TAU_ISOFORM_ID in f for f in info.value.candidate_frames)
    assert env.api.structure_requests() == []


@pytest.fixture
def env_mapt(make_env):
    env = make_env(StructureVariantApi().seed_mapt_mane())
    variant = p.agreed_variant(hgvs_c=MAPT_MANE_C, hgvs_p=MAPT_MANE_P, transcript=MAPT_MANE_REFSEQ,
                               gene_hgnc_id=MAPT_HGNC, hgvs_g=MAPT_G, clingen_ca_id="CA225444")
    return env, variant


def test_protein_site_refuses_a_disagree_variant_without_any_request(make_env):
    env = make_env(StructureVariantApi())
    with pytest.raises(VariantDisagreement):
        protein_site(env.http, env.structure_http, p.disagree_variant())
    assert env.api.requests == []


@pytest.mark.parametrize("hgvs_p", [None, "NP_000475.1:p.?", "NP_000475.1:p.(=)", "NP_000475.1:p.0"])
def test_protein_site_without_a_single_residue_change_is_not_queryable_offline(make_env, hgvs_p):
    env = make_env(StructureVariantApi())
    with pytest.raises(Exception) as info:
        protein_site(env.http, env.structure_http, p.agreed_variant(hgvs_p=hgvs_p))
    assert getattr(info.value, "status", None) == "not_queryable"
    assert env.api.requests == []


def test_a_failed_structure_search_is_structures_error_never_no_structures(rig):
    seed_app(rig.api)
    rig.api.afdb[APP_UNIPROT] = status(503)
    result, out = rig.run("link_variant_to_structure", {"variant": p.V717I_C})
    assert result.ok, out
    assert out["status"] == "ok" and out["measured"] is False
    assert out["structures"] == []
    assert out["structures_error"] and "LLMServerError" in out["structures_error"]
    joined = " ".join(out["statements"])
    assert "failed" in joined and "nothing is concluded" in joined
    assert "No structure was found" not in joined
    assert "0 experimental" not in joined


def test_an_rcsb_rejection_is_also_structures_error(rig):
    seed_app(rig.api)
    rig.api.rcsb_search = status(400, {"error": "bad query"})
    _, out = rig.run("link_variant_to_structure", {"variant": p.V717I_C, "include_predicted": False})
    assert out["structures"] == [] and out["structures_error"]
    assert "No structure was found" not in " ".join(out["statements"])
    assert [r for r in rig.api.requests if r.url.host == RCSB_SEARCH]


def test_an_empty_structure_search_says_not_found_is_not_none_existing(rig):
    seed_app(rig.api)
    _, out = rig.run("link_variant_to_structure", {"variant": p.V717I_C})
    assert out["status"] == "ok" and out["structures"] == [] and out["structures_error"] is None
    assert any("not the same as none existing" in s for s in out["statements"])


def test_link_refuses_a_disagree_variant_without_uniprot_or_structures(rig):
    rig.api.seed_disagreement()
    _, out = rig.run("link_variant_to_structure", {"variant": p.V717I_C})
    assert out["status"] == "refused" and out["refusal_kind"] == "disagree"
    assert p.V717I_G in out["message"] and p.ALT_G in out["message"]
    assert not {UNIPROT, ENSEMBL} & set(rig.api.hosts)
    assert rig.api.structure_requests() == []
    assert rig.guard_steps() == []


def test_link_without_structure_access_is_an_error_result(make_env):
    rig = Rig(make_env(seed_app(StructureVariantApi())), structure=False)
    _, out = rig.run("link_variant_to_structure", {"variant": p.V717I_C})
    assert out["status"] == "error"
    assert out.get("measured", False) is False
    assert UNIPROT not in rig.api.hosts


def test_no_link_result_ever_says_measured_true(rig):
    seed_app(rig.api).seed_app_structures()
    for args in ({"variant": p.V717I_C}, {"variant": p.V717I_C, "include_predicted": False, "max_structures": 1}):
        _, out = rig.run("link_variant_to_structure", args)
        assert out["measured"] is False
        assert "measure" not in json.dumps(out.get("handoff", {})).replace("check_residue_numbering", "")


# =========================================================================== summarise_evidence tool


def test_summarise_evidence_ok_hands_code_written_evidence_to_the_sink(rig):
    rig.api.seed_v717i()
    result, out = rig.run("summarise_evidence", {"variant": p.V717I_C})
    assert result.ok, out
    assert_shape(out)
    assert out["status"] == "ok"
    assert out["evidence_tier"] == "computational_prediction"  # predictor items are present
    assert len(rig.sink) == 1 and rig.sink[0].variant.hgvs_g == p.V717I_G
    assert out["variant"]["hgvs_g"] == p.V717I_G
    assert out["statements"] == [i.statement for i in rig.sink[0].items]
    # V717I's VEP fixture: AlphaMissense likely_benign versus CADD 26.8 -> listed conflict, no PP3/BP4.
    assert any(c.startswith("Predictors disagree") for c in out["conflicts"])
    assert not any(s.startswith(("PP3", "BP4", "PM2")) for s in out["acmg_code_suggestions"])
    assert "Build261101-1245.1" in out["provenance"]["release"]
    assert out["disclaimer"].startswith("Research use only.")


def test_summarise_evidence_not_observed_in_gnomad_suggests_pm2(rig):
    rig.api.seed_v717i()
    del rig.api.gnomad[p.V717I_GNOMAD_ID]  # the fake then answers "Variant not found"
    _, out = rig.run("summarise_evidence", {"variant": p.V717I_C})
    assert out["status"] == "ok"
    assert any(s.startswith("PM2_supporting?") for s in out["acmg_code_suggestions"])


def test_summarise_evidence_gnomad_failure_is_a_gap_and_never_pm2(rig):
    rig.api.seed_v717i()
    rig.api.gnomad[p.V717I_GNOMAD_ID] = status(503)
    _, out = rig.run("summarise_evidence", {"variant": p.V717I_C})
    assert out["status"] == "ok"
    assert not any(s.startswith("PM2") for s in out["acmg_code_suggestions"])
    assert any("gnomAD lookup failed" in g for g in out["gaps"])
    assert rig.sink[0].frequency is None


def test_summarise_evidence_without_a_gnomad_id_never_suggests_pm2(rig):
    doc = p.clingen_allele(p.V717I_CA, p.V717I_G, hgvs_c=p.V717I_C, hgvs_p=p.V717I_P_REFSEQ, gene="APP",
                           clinvar_ids=[p.V717I_CLINVAR])
    rig.api.clingen[p.V717I_C] = doc
    rig.api.vv[p.V717I_C] = p.vv_doc(p.V717I_G, p.V717I_C, tlr="NP_000475.1:p.(Val717Ile)")  # no VCF block
    rig.api.esummary[p.V717I_CLINVAR] = p.clinvar_doc(p.V717I_CLINVAR)
    rig.api.vep[p.V717I_G] = p.vep_v717i()
    _, out = rig.run("summarise_evidence", {"variant": p.V717I_C})
    assert out["status"] == "ok", out["message"]
    assert out["variant"]["gnomad_id"] is None
    assert not any(s.startswith("PM2") for s in out["acmg_code_suggestions"])
    assert GNOMAD not in rig.api.hosts


def test_summarise_evidence_refuses_disagree_without_asking_any_source(rig):
    rig.api.seed_disagreement()
    _, out = rig.run("summarise_evidence", {"variant": p.V717I_C})
    assert out["status"] == "refused" and out["refusal_kind"] == "disagree"
    assert rig.sink == []
    assert not {EUTILS, GNOMAD, ENSEMBL} & set(rig.api.hosts)
    assert "acmg_code_suggestions" not in out


def test_summarise_evidence_clinvar_failure_still_summarises_the_rest(rig):
    rig.api.seed_v717i()
    rig.api.einfo = status(503)
    _, out = rig.run("summarise_evidence", {"variant": p.V717I_C})
    assert out["status"] == "ok"
    assert any("ClinVar lookup failed" in g for g in out["gaps"])
    assert not any(i["source"] == "ClinVar" for i in out["items"])


def test_link_and_summarise_share_one_normalisation(rig):
    seed_app(rig.api)
    rig.run("summarise_evidence", {"variant": p.V717I_C})
    rig.run("link_variant_to_structure", {"variant": p.V717I_C})
    assert len([h for h in rig.api.hosts if h == "reg.genome.network"]) == 1
    assert HGNC in rig.api.hosts
