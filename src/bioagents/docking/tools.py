"""Model-callable docking tools for agent 10 (contract section 16.3).

Three tools, in the order they have to be used:

1. `list_docking_sites` - what a receptor actually holds: its co-crystallised ligands (tier `database`).
   The box is never guessed, so the model has to see what there is to centre it on.
2. `prepare_docking_setup` - prepare the receptor, build the box from a named co-crystallised ligand or
   from residues that pass agent 6's numbering guard, and run the **mandatory redocking control**. Above
   `Settings.redock_rmsd_max_a` the setup is refused and no score can be produced from it.
3. `dock_compound` - score one compound, given as SMILES, against a verified setup.

Every tool: arguments validated before anything runs (rule 4), no path, URL or file name from the model
(ligands arrive as SMILES and *we* write the file), provenance and licence on every result, step logging
(rule 6), and the output built status-first so a refusal is never the part that gets truncated away.

Nothing here ranks, filters or optimises for toxicity, and no argument offers to.
"""
from __future__ import annotations

import logging
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator
from pydantic_core import to_json

from bioagents.docking.models import (
    COMMERCIAL_USE_OK,
    DATABASE_TIER,
    LICENCE,
    NO_TOXICITY_NOTE,
    PREDICTION_TIER,
    SCORE_NOTE,
    TOOL_VERSION,
    VINA_SOURCE,
    BoxRequest,
    DockingResult,
    DockingSetup,
    assert_no_overclaim,
)
from bioagents.docking.vina import SETTINGS_DEFAULTS, DockingWorkspace
from bioagents.llm.errors import LLMBadRequestError
from bioagents.steplog import StepLogger
from bioagents.tools import Tool, ToolContext
from bioagents.tools.registry import MAX_CONTENT_CHARS

logger = logging.getLogger(__name__)

# The registry cuts tool content at MAX_CONTENT_CHARS, which would leave invalid JSON, so the output is
# built to stay inside this budget and says when it had to drop items.
MAX_OUTPUT_CHARS = MAX_CONTENT_CHARS - 1_000
_MAX_LIST_ITEMS = {"poses": 9, "candidate_ligands": 10, "removals": 20, "warnings": 12, "notes": 8}
_MAX_REASONS = 10
_MAX_REASON_CHARS = 400

Now = Callable[[], datetime]

_RESIDUE_TOKEN = Annotated[
    str, StringConstraints(min_length=2, max_length=6, pattern=r"^[A-Za-z]\d{1,5}$")
]
# SMILES characters only: no whitespace, no quotes, no path or shell characters. A SMILES string never
# reaches a command line in any case (we write the ligand file ourselves), but the allow-list is cheap.
# `*` is deliberately absent: it is the SMILES wildcard for an unspecified atom, which `compounds.
# properties` refuses as well, so a query molecule is rejected in validation rather than part-way through
# preparation.
_SMILES_PATTERN = r"^[A-Za-z0-9@+\-\[\]\(\)=#$:/\\%.]+$"


def _utcnow() -> datetime:
    """Current UTC time (injectable in the factories so tests can fix the timestamp)."""
    return datetime.now(UTC)


def _provenance(parameters: dict[str, Any], now: Now, *, source: str = VINA_SOURCE) -> dict[str, Any]:
    """Provenance for one tool result: where it came from, with what arguments, when."""
    return {
        "source": source,
        "tool_version": TOOL_VERSION,
        "parameters": parameters,
        "timestamp": now().isoformat(),
    }


def _json_chars(value: Any) -> int:
    """Length of the JSON the registry will make of `value`."""
    return len(to_json(value, fallback=str, inf_nan_mode="null").decode("utf-8"))


def _fit(output: dict[str, Any], key: str, items: list[Any]) -> dict[str, Any]:
    """Put as many `items` under `key` as the output budget allows; flag `<key>_truncated` when some are cut."""
    kept: list[Any] = []
    truncated = False
    for item in items:
        candidate = [*kept, item]
        if _json_chars({**output, key: candidate}) > MAX_OUTPUT_CHARS:
            truncated = True
            break
        kept = candidate
    output[key] = kept
    if truncated:
        logger.info("%s did not fit the tool output budget; %d item(s) returned", key, len(kept))
        output[f"{key}_truncated"] = True
    return output


def _clip(reasons: Sequence[Any]) -> list[str]:
    """At most ten reasons of at most 400 characters each: a refusal must be readable."""
    return [
        text if len(text) <= _MAX_REASON_CHARS else text[: _MAX_REASON_CHARS - 3] + "..."
        for text in (str(reason) for reason in list(reasons)[:_MAX_REASONS])
    ]


def _output(
    head: dict[str, Any], *, lists: dict[str, list[Any]], tail: dict[str, Any]
) -> dict[str, Any]:
    """One tool result: status and wording first, then provenance, then the long lists fitted to budget.

    The tail is added *before* the lists are fitted, so trimming can never push the provenance or the
    refusal off the end (write-a-tool, rule 5).
    """
    output = dict(head)
    output.update(tail)
    for key, items in lists.items():
        limit = _MAX_LIST_ITEMS.get(key, 20)
        capped = list(items)[:limit]
        _fit(output, key, capped)
        if len(items) > limit:
            output[f"{key}_truncated"] = True
    return output


def _refusal(reasons: Sequence[str], *, parameters: dict[str, Any], now: Now) -> dict[str, Any]:
    """The shape every refusal takes: status first, the reasons, then provenance."""
    return _output(
        {
            "status": "refused",
            "wording": assert_no_overclaim(
                "No docking score was produced, and none may be inferred from this refusal."
            ),
            "refusal_reasons": _clip(reasons),
        },
        lists={},
        tail={
            "evidence_tier": PREDICTION_TIER,
            "licence": LICENCE,
            "commercial_use_ok": COMMERCIAL_USE_OK,
            "note": NO_TOXICITY_NOTE,
            "provenance": _provenance(parameters, now),
        },
    )


# --------------------------------------------------------------------------------------------------
# Argument models (rule 4: validated before the tool function runs)
# --------------------------------------------------------------------------------------------------


def _kind_field() -> Any:
    """A fresh structure-kind field."""
    return Field(description="experimental for a PDB entry, predicted for an AlphaFold DB model.")


def _identifier_field() -> Any:
    """A fresh structure-identifier field (PDB entry id, UniProt accession or AlphaFold model id)."""
    return Field(
        min_length=4, max_length=40, pattern=r"^[A-Za-z0-9_.-]+$",
        description=(
            "PDB entry id for kind='experimental' (e.g. 1TUP), or a UniProt accession or AlphaFold model "
            "id for kind='predicted'. Fetch it with fetch_structure first."
        ),
    )


def _uniprot_field(*, optional: bool) -> Any:
    """A fresh UniProt-accession field (a FieldInfo must not be shared between models)."""
    kwargs: dict[str, Any] = {
        "min_length": 6, "max_length": 16, "pattern": r"^[A-Za-z0-9-]+$",
        "description": "UniProt accession, optionally with an isoform suffix, e.g. P10636 or P10636-8.",
    }
    return Field(default=None, **kwargs) if optional else Field(**kwargs)


class ListSitesInput(BaseModel):
    """Arguments for list_docking_sites."""

    model_config = ConfigDict(extra="forbid", strict=True)

    kind: Literal["experimental", "predicted"] = _kind_field()
    identifier: str = _identifier_field()
    uniprot_id: str | None = _uniprot_field(optional=True)


class PrepareSetupInput(BaseModel):
    """Arguments for prepare_docking_setup: where the box comes from, and nothing else."""

    model_config = ConfigDict(extra="forbid", strict=True)

    kind: Literal["experimental", "predicted"] = _kind_field()
    identifier: str = _identifier_field()
    box_origin: Literal["ligand", "residues"] = Field(
        description=(
            "ligand: centre the box on a co-crystallised ligand in the structure. residues: centre it on "
            "residues you name, which are checked against the UniProt sequence first. There is no third "
            "option: a whole-protein box is refused because its scores mean nothing."
        )
    )
    ligand_resname: str | None = Field(
        default=None, min_length=1, max_length=5, pattern=r"^[A-Za-z0-9]+$",
        description="For box_origin='ligand': the residue name of the co-crystallised ligand, e.g. STI.",
    )
    residues: list[_RESIDUE_TOKEN] = Field(
        default=[], max_length=24,
        description=(
            "For box_origin='residues': the pocket residues in UniProt numbering, each as the wild-type "
            "letter and the position together, e.g. ['R273','C277']. The letters are checked against the "
            "UniProt sequence before anything is built."
        ),
    )
    uniprot_id: str | None = _uniprot_field(optional=True)
    padding_a: float = Field(
        default=SETTINGS_DEFAULTS.vina_box_padding_a, ge=0.0, le=12.0,
        description="Angstroms of space added around the ligand or residues on every side.",
    )

    @model_validator(mode="after")
    def _origin_matches_arguments(self) -> PrepareSetupInput:
        """Rule 4: a ligand box needs a ligand name, a residues box needs residues and a UniProt id."""
        if self.box_origin == "ligand":
            if not self.ligand_resname:
                raise ValueError("box_origin='ligand' needs ligand_resname")
            if self.residues:
                raise ValueError("box_origin='ligand' takes no residues")
        else:
            if not self.residues:
                raise ValueError("box_origin='residues' needs at least one residue")
            if self.ligand_resname:
                raise ValueError("box_origin='residues' takes no ligand_resname")
            if not self.uniprot_id:
                raise ValueError(
                    "box_origin='residues' needs uniprot_id: the residue numbering guard runs first"
                )
        return self


class DockCompoundInput(BaseModel):
    """Arguments for dock_compound."""

    model_config = ConfigDict(extra="forbid", strict=True)

    kind: Literal["experimental", "predicted"] = _kind_field()
    identifier: str = _identifier_field()
    smiles: str = Field(
        min_length=2, max_length=400, pattern=_SMILES_PATTERN,
        description=(
            "The compound as a SMILES string. The 3D structure, the file and the atom types are all "
            "generated here; you never supply a file or a path."
        ),
    )
    exhaustiveness: int | None = Field(
        default=None, ge=1, le=32,
        description=(
            "Search effort. Leave unset to use the configured default, which is what every other "
            "compound in this screen used; changing it mid-screen makes the scores incomparable."
        ),
    )


# --------------------------------------------------------------------------------------------------
# Views
# --------------------------------------------------------------------------------------------------


def _setup_view(setup: DockingSetup) -> tuple[dict[str, Any], dict[str, list[Any]]]:
    """What the model sees of a docking setup: the head fields, and the lists to fit to the budget."""
    head: dict[str, Any] = {
        "status": setup.status,
        "wording": setup.wording,
        "refusal_reasons": _clip(setup.refusal_reasons),
        "receptor": setup.receptor,
        "receptor_kind": setup.receptor_kind,
        "is_prediction": setup.receptor_kind == "predicted",
        "uniprot_id": setup.uniprot_id,
        # The chains SIFTS maps that accession to in this entry. Empty means this entry was never shown
        # to hold that protein, and then no score from it may be filed under that protein's gene.
        "uniprot_chains": list(setup.uniprot_chains),
        "redock_rmsd_a": setup.redock_rmsd_a,
        "redock_rmsd_max_a": setup.redock_rmsd_max_a,
        "redock_ligand": setup.redock_ligand,
        "redock_control_ran": setup.redock_rmsd_a is not None,
        # The verdict value above is the best of these; the detail travels with it (18.44 item 2c) so a
        # number near the limit can be read with the seeds and the ligand copy that produced it.
        "redock_control": (
            setup.redock_control.model_dump() if setup.redock_control is not None else None
        ),
        "box": setup.box.model_dump() if setup.box is not None else None,
        "box_plddt": setup.box_plddt.model_dump() if setup.box_plddt is not None else None,
        "vina_version": setup.vina_version,
    }
    lists: dict[str, list[Any]] = {
        "candidate_ligands": [item.model_dump() for item in setup.candidate_ligands],
        "removals": list(setup.removals),
        "warnings": list(setup.warnings),
    }
    return head, lists


def _result_view(
    result: DockingResult, setup: DockingSetup | None = None
) -> tuple[dict[str, Any], dict[str, list[Any]]]:
    """What the model sees of one docking result: the score, the engine, the seed, the caveats.

    The setup's redocking control travels with the score: "no RMSD" and "an RMSD nobody reported" must not
    look the same downstream, because one means the box was never checked and the other is a bug.
    """
    head: dict[str, Any] = {
        "status": result.status,
        "wording": result.wording,
        "refusal_reasons": _clip(result.refusal_reasons),
        "inchikey": result.inchikey,
        "receptor": result.receptor,
        "best_score_kcal_mol": result.best_score,
        "n_poses": len(result.poses),
        "exhaustiveness": result.exhaustiveness,
        "seed": result.seed,
        "vina_version": result.vina_version,
        "box": result.box.model_dump(),
        "redock_rmsd_a": setup.redock_rmsd_a if setup is not None else None,
        "redock_rmsd_max_a": setup.redock_rmsd_max_a if setup is not None else None,
        "redock_control_ran": bool(setup is not None and setup.redock_rmsd_a is not None),
        "redock_control": (
            setup.redock_control.model_dump()
            if setup is not None and setup.redock_control is not None
            else None
        ),
    }
    lists: dict[str, list[Any]] = {
        "poses": [pose.model_dump() for pose in result.poses],
        "warnings": list(result.warnings),
    }
    return head, lists


# --------------------------------------------------------------------------------------------------
# Tool factories
# --------------------------------------------------------------------------------------------------


def _logged(step_logger: StepLogger | None, name: str, inputs: dict[str, Any]) -> Any:
    """Step logging for one tool call (rule 6), or a no-op context when no logger was given."""
    if step_logger is None:
        return _NullHandle()
    return step_logger.timed("tool", name, inputs)


class _NullHandle:
    """Context manager that records nothing, used when a tool is built without a step logger."""

    def __enter__(self) -> _NullHandle:
        return self

    def __exit__(self, *exc_info: object) -> None:
        return None

    def set_output(self, value: Any) -> None:
        """Ignore the output (nothing is being logged)."""

    def set_meta(self, **kwargs: Any) -> None:
        """Ignore the metadata (nothing is being logged)."""


def make_list_docking_sites_tool(
    workspace: DockingWorkspace, *, now: Now = _utcnow, step_logger: StepLogger | None = None
) -> Tool:
    """Build `list_docking_sites`: the co-crystallised ligands a receptor file actually holds."""

    def run(args: BaseModel, ctx: ToolContext) -> dict[str, Any]:
        assert isinstance(args, ListSitesInput)
        parameters = {"kind": args.kind, "identifier": args.identifier.upper()}
        with _logged(step_logger, "list_docking_sites", parameters) as handle:
            try:
                candidates = workspace.describe_sites(
                    kind=args.kind, identifier=args.identifier, uniprot_id=args.uniprot_id
                )
            except LLMBadRequestError as exc:
                handle.set_output({"status": "refused"})
                return _refusal([str(exc)], parameters=parameters, now=now)
            notes = [
                "A box is centred on one of these co-crystallised ligands, or on residues you name that "
                "pass the numbering guard. It is never centred on the whole protein.",
                "An empty list means this structure holds no co-crystallised ligand, so no redocking "
                "control is possible on it and the box must come from residues.",
            ]
            handle.set_output({"status": "ok", "count": len(candidates)})
            return _output(
                {"status": "ok", "receptor": args.identifier.upper(), "count": len(candidates)},
                lists={"candidate_ligands": [item.model_dump() for item in candidates], "notes": notes},
                tail={
                    "evidence_tier": DATABASE_TIER,
                    "licence": LICENCE,
                    "commercial_use_ok": COMMERCIAL_USE_OK,
                    "provenance": _provenance(
                        parameters, now,
                        source="Coordinate file from the RCSB PDB file service or AlphaFold DB",
                    ),
                },
            )

    return Tool(
        name="list_docking_sites",
        description=(
            "List the co-crystallised ligands in a structure you have fetched, biggest first, with their "
            "chain and atom count. Waters, ions and crystallisation additives are left out. Use this "
            "before preparing a docking setup: the box must be centred on one of these ligands or on "
            "residues you name, never on the whole protein. An empty list means this entry has no "
            "co-crystallised ligand."
        ),
        input_model=ListSitesInput,
        fn=run,
        timeout_s=120.0,
    )


def make_prepare_docking_setup_tool(
    workspace: DockingWorkspace, *, now: Now = _utcnow, step_logger: StepLogger | None = None
) -> Tool:
    """Build `prepare_docking_setup`: receptor, box and the mandatory redocking control."""

    def run(args: BaseModel, ctx: ToolContext) -> dict[str, Any]:
        assert isinstance(args, PrepareSetupInput)
        parameters = {
            "kind": args.kind,
            "identifier": args.identifier.upper(),
            "box_origin": args.box_origin,
            "ligand_resname": args.ligand_resname,
            "residues": list(args.residues),
            "uniprot_id": args.uniprot_id.upper() if args.uniprot_id else None,
            "padding_a": args.padding_a,
        }
        with _logged(step_logger, "prepare_docking_setup", parameters) as handle:
            request = BoxRequest(
                origin=args.box_origin,
                ligand_resname=args.ligand_resname,
                residues=list(args.residues),
                padding_a=args.padding_a,
            )
            try:
                setup = workspace.setup(
                    kind=args.kind, identifier=args.identifier, request=request,
                    uniprot_id=args.uniprot_id,
                )
            except LLMBadRequestError as exc:
                handle.set_output({"status": "refused"})
                return _refusal([str(exc)], parameters=parameters, now=now)
            head, lists = _setup_view(setup)
            lists["notes"] = [
                SCORE_NOTE,
                "Nothing has been scored yet. Dock compounds against this setup with dock_compound.",
            ]
            handle.set_output({"status": setup.status, "redock_rmsd_a": setup.redock_rmsd_a})
            return _output(
                head,
                lists=lists,
                tail={
                    "evidence_tier": PREDICTION_TIER,
                    "licence": LICENCE,
                    "commercial_use_ok": COMMERCIAL_USE_OK,
                    "note": NO_TOXICITY_NOTE,
                    "provenance": _provenance({**parameters, "engine": setup.vina_version}, now),
                },
            )

    return Tool(
        name="prepare_docking_setup",
        description=(
            "Prepare a receptor for docking and build the search box, then run the redocking control. "
            "Waters, ions and other heteroatoms are removed and listed. The box comes either from a "
            "co-crystallised ligand you name (box_origin='ligand') or from pocket residues you name in "
            "UniProt numbering (box_origin='residues'), which are checked against the UniProt sequence "
            "first; a whole-protein box is refused. When the box holds a co-crystallised ligand, that "
            "ligand is re-docked and the RMSD to its known pose reported: above the configured limit the "
            "setup is refused and no compound may be scored against it. Nothing is scored here."
        ),
        input_model=PrepareSetupInput,
        fn=run,
        timeout_s=1_800.0,
    )


def make_dock_compound_tool(
    workspace: DockingWorkspace, *, now: Now = _utcnow, step_logger: StepLogger | None = None
) -> Tool:
    """Build `dock_compound`: score one SMILES string against a verified setup."""

    def run(args: BaseModel, ctx: ToolContext) -> dict[str, Any]:
        assert isinstance(args, DockCompoundInput)
        parameters = {
            "kind": args.kind,
            "identifier": args.identifier.upper(),
            "smiles": args.smiles,
            "exhaustiveness": args.exhaustiveness,
        }
        with _logged(step_logger, "dock_compound", parameters) as handle:
            try:
                result = workspace.dock_smiles(
                    kind=args.kind, identifier=args.identifier, smiles=args.smiles,
                    exhaustiveness=args.exhaustiveness,
                )
            except LLMBadRequestError as exc:
                handle.set_output({"status": "refused"})
                return _refusal([str(exc)], parameters=parameters, now=now)
            head, lists = _result_view(result, workspace.get_setup(args.kind, args.identifier))
            lists["notes"] = [
                SCORE_NOTE,
                "One score is not a ranking. Score the other compounds of the screen in this same box, "
                "with this same seed and exhaustiveness, before saying anything about order.",
            ]
            if not head["redock_control_ran"]:
                lists["notes"].append(
                    "No redocking control was run on this setup, so its box has never been shown to "
                    "reproduce a pose known to be right. Say so beside the number."
                )
            handle.set_output({"status": result.status, "best_score": result.best_score})
            return _output(
                head,
                lists=lists,
                tail={
                    "evidence_tier": PREDICTION_TIER,
                    "licence": LICENCE,
                    "commercial_use_ok": COMMERCIAL_USE_OK,
                    "note": NO_TOXICITY_NOTE,
                    "provenance": _provenance(
                        {
                            **parameters,
                            "inchikey": result.inchikey,
                            "engine": result.vina_version,
                            "seed": result.seed,
                            "exhaustiveness_used": result.exhaustiveness,
                            "box_center": list(result.box.center),
                            "box_size": list(result.box.size),
                        },
                        now,
                    ),
                },
            )

    return Tool(
        name="dock_compound",
        description=(
            "Score one compound, given as a SMILES string, against a receptor and box you prepared with "
            "prepare_docking_setup. Returns the AutoDock Vina score in kcal/mol, the poses, the seed and "
            "the exhaustiveness used. A Vina score is a scoring-function number, not a measured binding "
            "affinity and not a prediction that the compound does anything: it orders compounds against "
            "each other under exactly this box and preparation. Report it as 'scores X kcal/mol under "
            "AutoDock Vina, ranked Nth of M in this screen', never as anything stronger."
        ),
        input_model=DockCompoundInput,
        fn=run,
        timeout_s=900.0,
    )


def make_docking_tools(
    workspace: DockingWorkspace, *, now: Now = _utcnow, step_logger: StepLogger | None = None
) -> list[Tool]:
    """All three of agent 10's docking tools, sharing one workspace (so a setup is remembered)."""
    return [
        make_list_docking_sites_tool(workspace, now=now, step_logger=step_logger),
        make_prepare_docking_setup_tool(workspace, now=now, step_logger=step_logger),
        make_dock_compound_tool(workspace, now=now, step_logger=step_logger),
    ]
