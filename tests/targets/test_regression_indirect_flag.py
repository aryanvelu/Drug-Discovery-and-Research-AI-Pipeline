"""The descendant-disease rollup (contract 16.10): `Settings.ot_enable_indirect = True` is the default.

The owner decided on 2026-11-03 that associations roll up evidence from descendant diseases, in both
directions, and that every result states which mode produced it through `rollup_note()`. These tests ask
`get_target_profile` and `get_disease_targets` for exactly that.

They are kept in their own file because, as of this commit, every one of them fails, and they fail for
two reasons that the report names:

1. `bioagents/targets/tools.py` reads `DEFAULT_ENABLE_INDIRECT` in `_Support.enable_indirect` but never
   imports it, so both tools raise `NameError` before they reach the network.
2. Both tool descriptions, and both generated statements, still say the associations are DIRECT only,
   which is the opposite of what the configuration now does.

Nothing here is a test of new behaviour: every assertion is the behaviour contract 16.10 specifies.
"""
from __future__ import annotations

from typing import Any

from bioagents.config import Settings
from bioagents.genomics.cache import GenomicsHTTPClient
from bioagents.targets.models import (
    DIRECT_ONLY_NOTE,
    INDIRECT_NOTE,
    PARTIAL_LIST_NOTE,
    SAFETY_NOTE,
    TEXT_MINED_NOTE,
    TRACTABILITY_NOTE,
    rollup_note,
)
from bioagents.targets.opentargets import DEFAULT_ENABLE_INDIRECT, OpenTargetsHTTPClient
from bioagents.targets.tools import _Support, make_target_tools
from bioagents.tools import ToolContext
from bioagents.tools.registry import ToolRegistry

from tests.targets import payloads as p
from tests.targets.conftest import content_of


def _ran(result: Any) -> dict[str, Any]:
    """The tool's JSON output, with a readable failure when the tool raised instead of answering."""
    assert result.ok is True, f"the tool raised instead of answering: {result.content}"
    return content_of(result)


def _registry(
    ot_http: OpenTargetsHTTPClient, identity_http: GenomicsHTTPClient, **kwargs: Any
) -> ToolRegistry:
    registry = ToolRegistry()
    for tool in make_target_tools(ot_http, identity_http, **kwargs):
        registry.register(tool)
    return registry


# ------------------------------------------------------------------ the minimal reproduction


def test_the_rollup_flag_can_be_read_from_settings(
    ot_http: OpenTargetsHTTPClient, identity_http: GenomicsHTTPClient
) -> None:
    """Smallest reproduction: reading the configured rollup mode must not raise.

    `_Support.enable_indirect` is `bool(getattr(settings, "ot_enable_indirect", DEFAULT_ENABLE_INDIRECT))`,
    and Python evaluates the default argument eagerly, so the name has to exist in `tools.py`. It is not
    imported there, so this raises `NameError: name 'DEFAULT_ENABLE_INDIRECT' is not defined` and both
    `get_target_profile` and `get_disease_targets` are unusable.
    """
    support = _Support(
        ot_http, identity_http, settings=Settings(), logger_factory=None,
        now=lambda: __import__("datetime").datetime.now(__import__("datetime").UTC),
    )
    assert support.enable_indirect(ToolContext(run_id="r", settings=Settings())) is True
    assert support.enable_indirect(ToolContext(run_id="r")) is DEFAULT_ENABLE_INDIRECT
    assert (
        support.enable_indirect(ToolContext(run_id="r", settings=Settings(ot_enable_indirect=False)))
        is False
    )


# ------------------------------------------------------------------ the rollup note on each tool


def test_get_target_profile_answers_with_the_indirect_rollup_note(
    ot_http: OpenTargetsHTTPClient, identity_http: GenomicsHTTPClient, api: p.OpenTargetsApi
) -> None:
    """The whole contracted output of the tool, with the rollup note and its cost."""
    registry = _registry(ot_http, identity_http)
    result = registry.execute(
        "get_target_profile", {"gene": "APOE", "max_associations": 2},
        ToolContext(run_id="r", settings=Settings()),
    )
    assert result.ok is True, result.content
    output = content_of(result)
    assert list(output)[0] == "status"
    assert output["status"] == "ok"
    assert output["release"] == p.RELEASE
    assert output["associations_total"] == p.APOE_ASSOCIATIONS_TOTAL
    assert output["associations_shown"] == 1
    assert output["gene"]["ensembl_id"] == p.APOE_ENSEMBL
    assert output["gene"]["symbol_matches_hgnc"] is True
    # The rollup note is mandatory and must match the mode that was actually used.
    assert INDIRECT_NOTE in output["notes"]
    assert DIRECT_ONLY_NOTE not in output["notes"]
    assert TEXT_MINED_NOTE in output["notes"], "the fixture has literature and genetic_literature"
    assert TRACTABILITY_NOTE in output["notes"]
    assert SAFETY_NOTE in output["notes"]
    assert PARTIAL_LIST_NOTE in output["notes"]
    # The request really asked for the rollup.
    assert api.variables[-1]["indirect"] is True
    assert output["provenance"]["parameters"]["enable_indirect"] is True
    # The association keeps its breakdown, and the safety absence is stated, never as "safe".
    association = output["associations"][0]
    assert association["datatype_scores"]["genetic_association"] == 0.936
    assert any("records no safety liability" in statement for statement in output["statements"])


def test_get_disease_targets_answers_with_the_indirect_rollup_note(
    ot_http: OpenTargetsHTTPClient, identity_http: GenomicsHTTPClient, api: p.OpenTargetsApi
) -> None:
    registry = _registry(ot_http, identity_http)
    result = registry.execute(
        "get_disease_targets", {"disease_id": p.AD_ID, "max_targets": 1},
        ToolContext(run_id="r", settings=Settings()),
    )
    assert result.ok is True, result.content
    output = content_of(result)
    assert output["status"] == "ok"
    assert output["targets_total"] == p.AD_TARGETS_DIRECT
    assert output["targets_shown"] == 1
    assert output["targets_total"] > output["targets_shown"], "a shown list keeps its denominator"
    assert INDIRECT_NOTE in output["notes"]
    assert DIRECT_ONLY_NOTE not in output["notes"]
    assert api.variables[-1]["indirect"] is True
    row = output["targets"][0]
    assert row["target_symbol"] == p.APP_SYMBOL
    assert row["datatype_scores"], "a score never travels without its breakdown"


def test_direct_only_configuration_switches_the_note_to_the_direct_only_one(
    ot_http: OpenTargetsHTTPClient, identity_http: GenomicsHTTPClient, api: p.OpenTargetsApi
) -> None:
    """Both modes must produce the note that matches, and the mode comes from Settings alone."""
    registry = _registry(ot_http, identity_http, settings=Settings(ot_enable_indirect=False))
    output = _ran(registry.execute("get_target_profile", {"gene": "APOE"}, ToolContext(run_id="r")))
    assert output["status"] == "ok"
    assert DIRECT_ONLY_NOTE in output["notes"]
    assert INDIRECT_NOTE not in output["notes"]
    assert api.variables[-1]["indirect"] is False
    assert output["provenance"]["parameters"]["enable_indirect"] is False


def test_the_rollup_mode_comes_from_the_run_settings_not_the_factory(
    ot_http: OpenTargetsHTTPClient, identity_http: GenomicsHTTPClient, api: p.OpenTargetsApi
) -> None:
    """Run settings win over the factory's, so one deployment can be switched per run."""
    registry = _registry(ot_http, identity_http, settings=Settings(ot_enable_indirect=False))
    output = _ran(
        registry.execute(
            "get_disease_targets", {"disease_id": p.AD_ID},
            ToolContext(run_id="r", settings=Settings(ot_enable_indirect=True)),
        )
    )
    assert output["status"] == "ok"
    assert rollup_note(True) in output["notes"]
    assert api.variables[-1]["indirect"] is True


# ------------------------------------------------------------------ the wording must match the mode


def test_no_tool_description_tells_the_model_the_associations_are_direct_only(
    ot_http: OpenTargetsHTTPClient, identity_http: GenomicsHTTPClient
) -> None:
    """A second, separate defect: the descriptions still describe the pre-16.10 direct-only behaviour.

    `Settings.ot_enable_indirect` defaults to True, so a description that says the associations are
    "DIRECTLY associated" and that "evidence attached to descendant diseases in the ontology is not
    aggregated in" tells the model the opposite of what the tool does. The model has nothing else to go on.
    """
    registry = _registry(ot_http, identity_http)
    for spec in registry.specs():
        if spec.name not in ("get_target_profile", "get_disease_targets"):
            continue
        assert "DIRECTLY" not in spec.description, f"{spec.name} advertises direct-only associations"
        assert "is not aggregated in" not in spec.description, (
            f"{spec.name} says descendant evidence is not aggregated in, but the default rolls it up"
        )


def test_the_generated_statement_does_not_call_an_indirect_association_direct(
    ot_http: OpenTargetsHTTPClient, identity_http: GenomicsHTTPClient
) -> None:
    """Same defect in the statements: 2,836 indirect rows must not be called "directly associated"."""
    registry = _registry(ot_http, identity_http)
    profile = _ran(
        registry.execute("get_target_profile", {"gene": "APOE"}, ToolContext(run_id="r", settings=Settings()))
    )
    assert profile["status"] == "ok", profile
    joined = " ".join(profile["statements"])
    assert "directly associated" not in joined, "the rollup is indirect, so the wording must not say direct"

    disease = _ran(
        registry.execute(
            "get_disease_targets", {"disease_id": p.AD_ID}, ToolContext(run_id="r", settings=Settings())
        )
    )
    assert disease["status"] == "ok", disease
    assert "directly with" not in " ".join(disease["statements"])


def test_a_not_found_disease_still_reports_which_rollup_was_used(
    ot_http: OpenTargetsHTTPClient, identity_http: GenomicsHTTPClient, api: p.OpenTargetsApi
) -> None:
    """Even an empty answer says which mode produced it, so the absence can be read correctly."""
    api.disease = p.disease_block(total=0, rows=[])
    registry = _registry(ot_http, identity_http)
    output = _ran(
        registry.execute(
            "get_disease_targets", {"disease_id": p.AD_ID}, ToolContext(run_id="r", settings=Settings())
        )
    )
    assert output["status"] == "not_found"
    assert INDIRECT_NOTE in output["notes"]
    assert output["targets_total"] == 0
