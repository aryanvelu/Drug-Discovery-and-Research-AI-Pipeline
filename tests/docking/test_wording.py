"""No overclaim, and no crash either (contract 16.0 and 16.10, the substitution-after-check rule).

Two halves, and the second is the one that usually breaks:

1. **Text we generate** may never say binds, will bind, active, hit, potent, selective, efficacy, safe,
   drug, affinity or IC50. Every sentence the package can emit is swept.
2. **Text we did not write** must survive. Vina's stderr saying "this will bind, it is potent", and a
   ligand code literally named `HIT`, are source material: they are substituted after the wording check or
   exempted, because otherwise a clean refusal turns into a crash. Both are attacked here.
"""
from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from bioagents.docking.models import (
    LICENCE,
    NO_HYDROGENS_NOTE,
    NO_TOXICITY_NOTE,
    OVERCLAIM_RE,
    PREDICTED_RECEPTOR_NOTE,
    REDOCK_NOTE,
    SCORE_NOTE,
    VINA_INSTALL_MESSAGE,
    BoxRequest,
    assert_no_overclaim,
    assert_no_overclaim_all,
    batch_wording,
    is_overclaim,
    no_score_wording,
    ordinal,
    score_wording,
)
from bioagents.docking.tools import make_docking_tools
from bioagents.docking.vina import DockingWorkspace

from tests.docking import helpers as h
from tests.docking.conftest import content_of, overclaims_in, registry_of

ASPIRIN = "CC(=O)Oc1ccccc1C(=O)O"
CAFFEINE = "Cn1cnc2c1c(=O)n(C)c(=O)n2C"

# The exact vocabulary contract 16.3 forbids in text we generate.
CONTRACT_BANNED = [
    "binds", "will bind", "active", "hit", "potent", "selective", "efficacy", "safe", "drug",
    "affinity", "IC50",
]


# ------------------------------------------------------------------ the vocabulary


@pytest.mark.parametrize("word", CONTRACT_BANNED)
def test_every_word_the_contract_forbids_is_caught(word: str) -> None:
    sentence = f"This compound {word} in the pocket."
    with pytest.raises(AssertionError, match="wording rule broken"):
        assert_no_overclaim(sentence)
    assert is_overclaim(sentence) is not None


@pytest.mark.parametrize("word", CONTRACT_BANNED)
def test_the_word_is_caught_in_upper_and_mixed_case(word: str) -> None:
    with pytest.raises(AssertionError):
        assert_no_overclaim(f"THIS COMPOUND {word.upper()} HERE")
    with pytest.raises(AssertionError):
        assert_no_overclaim(f"This compound {word.title()} here")


@pytest.mark.parametrize(
    "sentence",
    [
        "the pose proves the interaction",
        "this validates the published claim",
        "a confirmed inhibitor of the enzyme",
        "the Kd is below 1 nM",
        "a druggable lead compound",
        "this demonstrates binding",
        "the binding site is well defined",
    ],
)
def test_the_wider_overclaim_vocabulary_is_caught(sentence: str) -> None:
    with pytest.raises(AssertionError):
        assert_no_overclaim(sentence)


def test_a_harmless_sentence_passes_unchanged() -> None:
    text = "Scores -9.1 kcal/mol under AutoDock Vina against receptor 1OGS."
    assert assert_no_overclaim(text) == text
    assert is_overclaim(text) is None


@pytest.mark.parametrize(
    "harmless", ["hitherto unexamined pocket", "safely written to disk", "the architecture of the site"]
)
def test_the_regex_matches_whole_words_only(harmless: str) -> None:
    """"hitherto" is not "hit": a rule that over-matched would make an honest refusal impossible."""
    assert OVERCLAIM_RE.search(harmless) is None
    assert is_overclaim(harmless) is None


# ------------------------------------------------------------------ the fixed disclaimers


@pytest.mark.parametrize(
    "note",
    [SCORE_NOTE, PREDICTED_RECEPTOR_NOTE, NO_HYDROGENS_NOTE, REDOCK_NOTE, NO_TOXICITY_NOTE,
     VINA_INSTALL_MESSAGE],
)
def test_a_fixed_disclaimer_may_name_what_it_denies(note: str) -> None:
    """A disclaimer has to be able to say "not an affinity"; it is exempted by whole-string match only."""
    assert assert_no_overclaim(note) == note


def test_the_redock_threshold_says_it_is_not_calibrated() -> None:
    """2.0 A is the field's convention, not a number measured on this setup (CLAUDE.md's uncalibrated list).

    It was labelled uncalibrated only at its definition in `Settings`, while the sentences that travel with
    a result called it "the 2 A limit" as though it were a settled project rule. Agent 12 carries the same
    honesty for its equally uncalibrated weights in every ranking it emits; this is agent 10's copy.
    """
    assert "not calibrated on this setup" in REDOCK_NOTE
    assert "conventional figure" in REDOCK_NOTE
    assert "2.0" in REDOCK_NOTE


def test_a_disclaimer_is_exempt_only_as_a_whole_string() -> None:
    """A fragment of a note plus a real claim must still raise, so the exemption cannot be abused."""
    fragment = SCORE_NOTE[:60]
    with pytest.raises(AssertionError):
        assert_no_overclaim(f"{fragment} and this compound is potent.")
    with pytest.raises(AssertionError):
        assert_no_overclaim(f"{SCORE_NOTE} The compound is therefore potent.")


def test_assert_no_overclaim_all_walks_nested_structures() -> None:
    assert_no_overclaim_all({"a": ["fine", {"b": ("also fine",)}]})
    with pytest.raises(AssertionError):
        assert_no_overclaim_all({"a": ["fine", {"b": ("this compound is potent",)}]})


# ------------------------------------------------------------------ the generated sentences


def test_score_wording_is_the_only_sentence_allowed_about_a_score() -> None:
    text = score_wording(score=-9.14, receptor="1OGS", vina_version="AutoDock Vina v1.2.7")
    assert text.startswith("Scores -9.1 kcal/mol under AutoDock Vina v1.2.7 against receptor 1OGS")
    assert "only compound scored in this box" in text
    assert SCORE_NOTE in text
    assert is_overclaim(text) is None


def test_score_wording_states_the_rank_and_the_denominator() -> None:
    text = score_wording(
        score=-11.2, receptor="1OGS", vina_version="v1.2.7", rank=1, total=2_000
    )
    assert "ranks it 1st of 2,000 in this screen" in text
    assert is_overclaim(text) is None


@pytest.mark.parametrize(
    ("number", "expected"),
    [(1, "1st"), (2, "2nd"), (3, "3rd"), (4, "4th"), (11, "11th"), (12, "12th"), (13, "13th"),
     (21, "21st"), (22, "22nd"), (23, "23rd"), (101, "101st"), (111, "111th")],
)
def test_ordinals_are_right(number: int, expected: str) -> None:
    assert ordinal(number) == expected


def test_batch_wording_never_reads_as_a_finished_screen() -> None:
    text = batch_wording(
        n_requested=2_000, n_attempted=12, n_completed=10, stopped_because="the total budget ran out"
    )
    assert "10 of 2,000 compounds were scored" in text
    assert "1,988 were never attempted" in text
    assert "The compounds never attempted are not ranked." in text
    assert is_overclaim(text) is None


# ------------------------------------------------------------------ engine text, after the check


@pytest.mark.parametrize(
    "engine_text",
    [
        "this compound will bind the pocket",
        "the ligand is potent and selective",
        "WARNING: affinity estimate unreliable",
        'parse error near "IC50"',
        "safe mode: no output written",
        "unable to bind atom types; aborting",
    ],
)
def test_engine_text_full_of_forbidden_words_does_not_crash_a_refusal(engine_text: str) -> None:
    """Contract 16.10: quoted source material is data, so it is substituted after the check."""
    assert is_overclaim(engine_text) is not None, "the fixture must really contain a forbidden word"
    text = no_score_wording(receptor="1OGS", reasons=[f"the engine exited with code 1: {engine_text}"])
    assert engine_text.split()[0] in text
    assert "This is not a low score and not an absence of interaction" in text
    # Our own half of the sentence is clean: strip the quoted engine detail and nothing is left.
    assert is_overclaim(text.replace(engine_text, " ")) is None


def test_no_score_wording_collapses_and_caps_the_engine_detail() -> None:
    noisy = "a\n\n  very   " + ("long " * 200) + "message"
    text = no_score_wording(receptor="1OGS", reasons=[noisy])
    assert "\n" not in text.split("This is not a low score")[0]
    assert len(text) < len(noisy) + len(SCORE_NOTE) + 400


def test_no_score_wording_with_no_reason_still_says_nothing_was_measured() -> None:
    text = no_score_wording(receptor="", reasons=[])
    assert "the run produced no pose" in text
    assert "nothing was measured" in text


# ------------------------------------------------------------------ a ligand code named HIT


def test_a_ligand_code_named_hit_does_not_crash_the_setup(
    make_workspace: Callable[..., DockingWorkspace], tmp_path: Path
) -> None:
    """Contract 16.10: a PDB chemical component id such as HIT is their name, not our claim."""
    path = h.write_experimental(tmp_path / "hit", ligand="HIT", name="4hit.pdb")
    store = h.FakeStore(h.experimental_hit(identifier="4HIT"), path)
    workspace = make_workspace(store, runner=h.FakeVina(rmsd_offset=0.6))
    setup = workspace.setup(
        kind="experimental", identifier="4HIT",
        request=BoxRequest(origin="ligand", ligand_resname="HIT", padding_a=4.0),
    )
    assert setup.status == "ok", setup.refusal_reasons
    assert setup.redock_ligand == "HIT"
    assert setup.box is not None and "HIT" in setup.box.reference
    # The code appears in the wording, because it is the reference read out of the file...
    assert "HIT" in setup.wording
    # ...and our own words around it are still clean.
    assert is_overclaim(setup.wording.replace(setup.box.reference, " ")) is None


def test_a_ligand_code_named_hit_can_still_be_scored_against(
    make_workspace: Callable[..., DockingWorkspace], tmp_path: Path
) -> None:
    path = h.write_experimental(tmp_path / "hit", ligand="HIT", name="4hit.pdb")
    store = h.FakeStore(h.experimental_hit(identifier="4HIT"), path)
    workspace = make_workspace(store, runner=h.FakeVina(rmsd_offset=0.6, scores=(-8.8,)))
    workspace.setup(
        kind="experimental", identifier="4HIT",
        request=BoxRequest(origin="ligand", ligand_resname="HIT", padding_a=4.0),
    )
    result = workspace.dock_smiles(kind="experimental", identifier="4HIT", smiles=ASPIRIN)
    assert result.status == "ok" and result.best_score == -8.8
    assert is_overclaim(result.wording) is None


# ------------------------------------------------------------------ the whole-output sweep

# Fields that carry material we did not write: a ligand code and residue names read out of the
# coordinate file, and the engine's own message. Everything else is ours and must be clean.
SOURCE_FIELDS = {
    "reference", "removals", "candidate_ligands", "refusal_reasons", "removed_residues",
    "removed_atoms", "resname", "error_detail",
}


def _ours(value: Any) -> Any:
    """Strip the fields that hold quoted source material, leaving only text this package wrote."""
    if isinstance(value, dict):
        return {k: _ours(v) for k, v in value.items() if k not in SOURCE_FIELDS}
    if isinstance(value, list):
        return [_ours(item) for item in value]
    return value


def test_every_string_a_successful_run_generates_is_clean(
    make_workspace: Callable[..., DockingWorkspace], store: h.FakeStore
) -> None:
    """The sweep: list sites, prepare a setup, score two compounds, and check every sentence."""
    workspace = make_workspace(store, runner=h.FakeVina(rmsd_offset=0.7, scores=(-9.1, -8.2)))
    tools = make_docking_tools(workspace)
    registry = registry_of(tools)
    from bioagents.tools import ToolContext

    ctx = ToolContext(run_id="sweep")
    outputs = [
        content_of(registry.execute("list_docking_sites", {"kind": "experimental", "identifier": "1OGS"}, ctx)),
        content_of(
            registry.execute(
                "prepare_docking_setup",
                {"kind": "experimental", "identifier": "1OGS", "box_origin": "ligand",
                 "ligand_resname": h.LIGAND_RESNAME},
                ctx,
            )
        ),
    ]
    for smiles in (ASPIRIN, CAFFEINE):
        outputs.append(
            content_of(
                registry.execute(
                    "dock_compound",
                    {"kind": "experimental", "identifier": "1OGS", "smiles": smiles},
                    ctx,
                )
            )
        )
    assert [output["status"] for output in outputs] == ["ok", "ok", "ok", "ok"]
    found = overclaims_in(_ours(outputs))
    assert found == [], f"agent 10 generated forbidden wording: {found}"


def test_every_string_a_refused_run_generates_is_clean(
    make_workspace: Callable[..., DockingWorkspace], store: h.FakeStore
) -> None:
    """A refusal is where overclaim checks usually crash, so the refused path is swept too."""
    workspace = make_workspace(
        store, runner=h.FakeVina(rmsd_offset=5.0, stderr="the compound will bind; very potent")
    )
    tools = make_docking_tools(workspace)
    registry = registry_of(tools)
    from bioagents.tools import ToolContext

    ctx = ToolContext(run_id="sweep-refused")
    setup_output = content_of(
        registry.execute(
            "prepare_docking_setup",
            {"kind": "experimental", "identifier": "1OGS", "box_origin": "ligand",
             "ligand_resname": h.LIGAND_RESNAME},
            ctx,
        )
    )
    dock_output = content_of(
        registry.execute(
            "dock_compound",
            {"kind": "experimental", "identifier": "1OGS", "smiles": ASPIRIN},
            ctx,
        )
    )
    assert setup_output["status"] == "refused"
    assert dock_output["status"] == "refused"
    found = overclaims_in(_ours([setup_output, dock_output]))
    assert found == [], f"agent 10 generated forbidden wording on the refused path: {found}"


# ------------------------------------------------------------------ nothing optimises for toxicity


def test_no_tool_offers_an_option_to_rank_or_filter_for_toxicity(
    make_workspace: Callable[..., DockingWorkspace], store: h.FakeStore
) -> None:
    """Contract 16.0: no tool in this wave may rank, filter or optimise for toxicity, nor offer to."""
    registry = registry_of(make_docking_tools(make_workspace(store, runner=h.FakeVina())))
    for spec in registry.specs():
        blob = f"{spec.name} {spec.description} {spec.input_schema}".lower()
        for word in ("toxic", "toxicity", "tox_", "ld50", "hepatotox"):
            assert word not in blob, f"{spec.name} mentions {word}"


def test_every_result_carries_the_no_toxicity_note_and_the_licence(
    make_workspace: Callable[..., DockingWorkspace], store: h.FakeStore
) -> None:
    registry = registry_of(make_docking_tools(make_workspace(store, runner=h.FakeVina(rmsd_offset=0.5))))
    from bioagents.tools import ToolContext

    ctx = ToolContext(run_id="notes")
    setup_output = content_of(
        registry.execute(
            "prepare_docking_setup",
            {"kind": "experimental", "identifier": "1OGS", "box_origin": "ligand",
             "ligand_resname": h.LIGAND_RESNAME},
            ctx,
        )
    )
    dock_output = content_of(
        registry.execute(
            "dock_compound", {"kind": "experimental", "identifier": "1OGS", "smiles": ASPIRIN}, ctx
        )
    )
    for output in (setup_output, dock_output):
        assert output["note"] == NO_TOXICITY_NOTE
        assert output["licence"] == LICENCE
        assert output["commercial_use_ok"] is True
        assert output["evidence_tier"] == "computational_prediction"
        assert SCORE_NOTE in output["notes"]
