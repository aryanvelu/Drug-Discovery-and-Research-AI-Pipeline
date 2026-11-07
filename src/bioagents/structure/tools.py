"""Model-callable tools for agent 6 (contract sections 14.1 and 14.2).

Five `database`-tier source tools from piece 14.1: `resolve_protein`, `check_residue_numbering`,
`find_structures`, `map_residue`, `fetch_structure`. Four `computational_prediction`-tier geometry tools
from piece 14.2: `measure_geometry`, `interface_contacts`, `get_confidence`, `evaluate_claim`. Every
argument is validated before anything runs (rule 4) and every result carries provenance (source, tool
version, parameters, timestamp).

The verdict is decided by code in `bioagents.structure.verdict`, never by the model, and is worded only
`consistent_with`, `inconsistent_with` or `inconclusive`. The geometry tools take a structure's
`identifier`, exactly as `fetch_structure` does (its `kind` is read from the identifier), and read coordinates only from the file that
`fetch_structure_file` wrote into the server-side directory: no path from the model is ever opened.

Deliberately absent (contract section 14.3): `submit_prediction` (needs a rented GPU the owner has not
approved, and the AlphaFold 3 weights terms restrict who may run them) and `predict_mutation_effect`
(across 1,154 mutations the correlation between predicted-structure change and stability change was near
zero, so a wild-type versus mutant prediction is never evidence).
"""
from __future__ import annotations

import logging
import re
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, computed_field, field_validator, model_validator
from pydantic_core import to_json

from bioagents.steplog import StepLogger
from bioagents.structure.geometry import (
    DEFAULT_THRESHOLDS,
    GEMMI_VERSION,
    ConfidenceThresholds,
    ResidueTarget,
    StructureFileStore,
    get_confidence,
    interface_contacts,
    measure_geometry,
)
from bioagents.structure.numbering import STOP_MESSAGE, check_residue_numbering
from bioagents.structure.sources import (
    _PDB_ID_RE,
    TOOL_VERSION,
    ResidueMapping,
    StructureHit,
    StructureHttp,
    afdb_predictions,
    fetch_protein,
    fetch_structure_file,
    find_structures,
    map_residue,
    pdb_entry_hit,
)
from bioagents.structure.verdict import (
    CONTACT_RELATIONS,
    DEFAULT_TOLERANCE_A,
    NUMERIC_RELATIONS,
    Claim,
    evaluate_claim,
)
from bioagents.tools import Tool, ToolContext
from bioagents.tools.registry import MAX_CONTENT_CHARS

logger = logging.getLogger(__name__)

EVIDENCE_TIER = "database"  # identities, sequences and resolutions are curated database facts
MEASUREMENT_TIER = "computational_prediction"  # anything we measure or decide is our own output
# The registry cuts tool content at MAX_CONTENT_CHARS, which would leave invalid JSON, so output is built
# to stay inside this budget and says when it had to drop items.
MAX_OUTPUT_CHARS = MAX_CONTENT_CHARS - 1_000
_MAX_TITLE_CHARS = 300
_MAX_SEQUENCE_PREVIEW = 60
_PREDICTION_NOTE = (
    "AlphaFold models are computational predictions. Never present one as established fact, and report "
    "its confidence next to any measurement made on it."
)

def _uniprot_field() -> Any:
    """A fresh UniProt-accession field (a FieldInfo must not be shared between models)."""
    return Field(
        min_length=6, max_length=16, pattern=r"^[A-Za-z0-9-]+$",
        description="e.g. P10636, or isoform P10636-8.",
    )


def _without_titles(node: Any) -> Any:
    """A copy of a JSON schema with every `title` keyword removed (property names are kept)."""
    if isinstance(node, list):
        return [_without_titles(item) for item in node]
    if not isinstance(node, dict):
        return node
    out: dict[str, Any] = {}
    for key, value in node.items():
        if key in ("properties", "$defs") and isinstance(value, dict):
            out[key] = {name: _without_titles(sub) for name, sub in value.items()}
        elif key != "title":
            out[key] = _without_titles(value)
    return out


class ToolInput(BaseModel):
    """Base for agent 6's argument models: the advertised schema carries no pydantic `title`s.

    Titles repeat each field name, and the model-level descriptions repeat docstrings (the top-level
    model's and any nested model's in `$defs`), which the tool's own description covers; all of them
    cost strict-grammar size for nothing (contract 18.40 item 2). Field descriptions are kept.
    Validation is untouched: only `model_json_schema` changes.
    """

    @classmethod
    def model_json_schema(cls, *args: Any, **kwargs: Any) -> dict[str, Any]:  # type: ignore[override]
        """The pydantic schema, minus `title` keywords and the top-level docstring description."""
        schema = _without_titles(super().model_json_schema(*args, **kwargs))
        schema.pop("description", None)
        for definition in (schema.get("$defs") or {}).values():  # nested models' docstrings, likewise
            if isinstance(definition, dict):
                definition.pop("description", None)
        return schema


def structure_kind(identifier: str) -> Literal["experimental", "predicted"]:
    """experimental for a PDB entry id (1OGS, pdb_00001ogs); predicted for anything else.

    The two identifier spaces are disjoint (a PDB id is 4 characters starting with a digit, or `pdb_`
    plus 8; a UniProt accession is 6 or 10 characters starting with a letter; an AlphaFold DB id starts
    with `AF-`), so the kind is read from the identifier instead of being a second argument that could
    disagree with it.
    """
    return "experimental" if _PDB_ID_RE.fullmatch((identifier or "").strip()) else "predicted"


def _utcnow() -> datetime:
    """Current UTC time (injectable in the factories so tests can fix the timestamp)."""
    return datetime.now(UTC)


Now = Callable[[], datetime]


def _provenance(source: str, parameters: dict[str, Any], now: Now) -> dict[str, Any]:
    """Provenance block for one tool result: where it came from, with what arguments, when."""
    return {
        "source": source,
        "tool_version": TOOL_VERSION,
        "parameters": parameters,
        "timestamp": now().isoformat(),
    }


def _short(text: str | None, limit: int = _MAX_TITLE_CHARS) -> str | None:
    """Trim free text from an external API so one long title cannot fill the tool output budget."""
    if text is None:
        return None
    return text if len(text) <= limit else text[: limit - 3] + "..."


def _hit_view(hit: StructureHit) -> dict[str, Any]:
    """What the model sees of one structure hit."""
    return {
        "kind": hit.kind,
        "identifier": hit.identifier,
        "method": _short(hit.method, 100),
        "resolution_a": hit.resolution_a,
        "chains": hit.chains[:50],
        "title": _short(hit.title),
        "file_format": hit.file_format,
        "version": hit.version,
        "mutated_residues": hit.mutated_residues[:50],
        "is_prediction": hit.kind == "predicted",
    }


def _mapping_view(mapping: ResidueMapping, uniprot_residue: str | None) -> dict[str, Any]:
    """One residue mapping plus whether the structure residue agrees with UniProt."""
    known = mapping.residue_one_letter != "X"
    return {
        "pdb_id": mapping.pdb_id,
        "chain": mapping.chain,
        "author_residue_number": mapping.author_residue_number,
        "pdb_sequence_index": mapping.pdb_sequence_index,
        "uniprot_position": mapping.uniprot_position,
        "residue_one_letter": mapping.residue_one_letter,
        "observed": mapping.observed,
        "uniprot_residue": uniprot_residue,
        "matches_uniprot": (
            None if not known or uniprot_residue is None else mapping.residue_one_letter == uniprot_residue
        ),
    }


# --------------------------------------------------------------------------------------------------
# Argument models (rule 4: validated before the tool function runs)
# --------------------------------------------------------------------------------------------------


class ResolveProteinInput(ToolInput):
    """Arguments for resolve_protein."""

    model_config = ConfigDict(extra="forbid", strict=True)

    uniprot_id: str = _uniprot_field()


class CheckNumberingInput(ToolInput):
    """Arguments for check_residue_numbering.

    An isoform frame is checked by passing the isoform id as `uniprot_id` (e.g. P10636-8 for 2N4R tau):
    `uniprot_id` already accepts one, so the former separate `isoform` argument was a second way to say
    the same thing and is gone (contract 18.40 item 2).
    """

    model_config = ConfigDict(extra="forbid", strict=True)

    uniprot_id: str = _uniprot_field()
    wild_type: str = Field(
        min_length=1, max_length=1, pattern=r"^[ACDEFGHIKLMNPQRSTVWYacdefghiklmnpqrstvwy]$",
        description="Wild-type letter, e.g. P in P301L.",
    )
    position: int = Field(ge=1, le=100_000, description="Position, e.g. 301 in P301L.")


class FindStructuresInput(ToolInput):
    """Arguments for find_structures. AlphaFold DB models are always listed, after the PDB entries."""

    model_config = ConfigDict(extra="forbid", strict=True)

    uniprot_id: str = _uniprot_field()
    max_results: int = Field(default=5, ge=1, le=10, description="Most structures to return.")


class MapResidueInput(ToolInput):
    """Arguments for map_residue."""

    model_config = ConfigDict(extra="forbid", strict=True)

    pdb_id: str = Field(
        min_length=4, max_length=12, pattern=r"^[A-Za-z0-9_]+$", description="PDB entry id, e.g. 1TUP.",
    )
    uniprot_id: str = _uniprot_field()
    uniprot_position: int = Field(ge=1, le=100_000, description="UniProt position.")


class _StructureInput(ToolInput):
    """A structure named the way fetch_structure names it; its kind is read from the identifier."""

    model_config = ConfigDict(extra="forbid", strict=True)

    identifier: str = Field(
        min_length=4, max_length=40, pattern=r"^[A-Za-z0-9_.-]+$",
        description="PDB id, UniProt accession or AlphaFold id.",
    )

    @computed_field  # type: ignore[prop-decorator]
    @property
    def kind(self) -> Literal["experimental", "predicted"]:
        """experimental for a PDB entry id, predicted otherwise (see `structure_kind`)."""
        return structure_kind(self.identifier)


class FetchStructureInput(_StructureInput):
    """Arguments for fetch_structure."""

    model_config = ConfigDict(extra="forbid", strict=True)


# --------------------------------------------------------------------------------------------------
# Tool factories
# --------------------------------------------------------------------------------------------------


def make_resolve_protein_tool(http: StructureHttp, *, now: Now = _utcnow) -> Tool:
    """Build `resolve_protein`: the UniProt sequence of record, with the version and release."""

    def run(args: BaseModel, ctx: ToolContext) -> dict[str, Any]:
        assert isinstance(args, ResolveProteinInput)
        protein = fetch_protein(http, args.uniprot_id)
        return {
            "uniprot_id": protein.uniprot_id,
            "sequence_length": len(protein.sequence),
            "sequence_preview": protein.sequence[:_MAX_SEQUENCE_PREVIEW],
            "sequence_version": protein.sequence_version,
            "release": protein.release,
            "isoforms": protein.isoforms[:50],
            "signal_peptide_end": protein.signal_peptide_end,
            "evidence_tier": EVIDENCE_TIER,
            # Contract 14.1: the sequence version and release belong in provenance, so a stored result says
            # exactly which sequence the numbering was judged against. They stay at the top level too.
            "provenance": _provenance(
                "UniProt REST",
                {
                    "uniprot_id": protein.uniprot_id,
                    "sequence_version": protein.sequence_version,
                    "release": protein.release,
                },
                now,
            ),
            "notes": (
                "The full sequence stays on the server; only its length and first residues are shown. "
                "Residue positions are 1-based UniProt numbering."
            ),
        }

    return Tool(
        name="resolve_protein",
        description=(
            "Look up a protein in UniProt by accession (e.g. P10636) or isoform id (e.g. P10636-8) and "
            "return its sequence length, sequence version, UniProt release, named isoforms and signal "
            "peptide length. UniProt is the sequence of record for all residue numbering. This does not "
            "resolve gene symbols."
        ),
        input_model=ResolveProteinInput,
        fn=run,
        timeout_s=60.0,
    )


def make_check_residue_numbering_tool(http: StructureHttp, *, now: Now = _utcnow) -> Tool:
    """Build `check_residue_numbering`: the guard that must pass before any measurement."""

    def run(args: BaseModel, ctx: ToolContext) -> dict[str, Any]:
        assert isinstance(args, CheckNumberingInput)
        protein = fetch_protein(http, args.uniprot_id)  # an isoform id checks that isoform's frame
        check = check_residue_numbering(protein, args.wild_type, args.position)
        result: dict[str, Any] = {
            "ok": check.ok,
            "reason": check.reason,
            "expected": check.expected,
            "found": check.found,
            "candidate_frames": check.candidate_frames,
            "isoform_used": check.isoform_used,
            "may_measure": check.ok,
            "sequence_length": len(protein.sequence),
            "sequence_version": protein.sequence_version,
            "release": protein.release,
            "evidence_tier": EVIDENCE_TIER,
            "provenance": _provenance(
                "UniProt REST",
                {
                    "uniprot_id": protein.uniprot_id,
                    "wild_type": args.wild_type.upper(),
                    "position": args.position,
                    "sequence_version": protein.sequence_version,
                    "release": protein.release,
                },
                now,
            ),
        }
        if not check.ok:
            result["stop"] = True
            result["message"] = STOP_MESSAGE
        return result

    return Tool(
        name="check_residue_numbering",
        description=(
            "Check that the paper's wild-type residue really is that residue at that position of the "
            "UniProt sequence (for example P301 of tau, or N370 of GBA1). To check an isoform's frame, "
            "pass the isoform id as uniprot_id (e.g. P10636-8 for 2N4R tau). This must return ok=true "
            "before any distance or contact is measured. If it returns ok=false, stop: the result lists "
            "candidate numbering frames (canonical, mature-protein offset, named isoforms) and the run "
            "may only continue once the paper's own numbering statement is cited."
        ),
        input_model=CheckNumberingInput,
        fn=run,
        timeout_s=60.0,
    )


def make_find_structures_tool(http: StructureHttp, *, now: Now = _utcnow) -> Tool:
    """Build `find_structures`: experimental PDB entries first, then AlphaFold DB models."""

    def run(args: BaseModel, ctx: ToolContext) -> dict[str, Any]:
        assert isinstance(args, FindStructuresInput)
        # AlphaFold DB is always asked as well: with predictions switchable off, a run could see count 0,
        # report not_found, and never learn that a model exists (contract 18.40 item 2).
        hits = find_structures(http, args.uniprot_id, include_predicted=True, max_results=args.max_results)
        return {
            "uniprot_id": args.uniprot_id.upper(),
            "count": len(hits),
            "structures": [_hit_view(hit) for hit in hits],
            "evidence_tier": EVIDENCE_TIER,
            "provenance": _provenance(
                "RCSB PDB Search and Data APIs; AlphaFold DB API",
                {
                    "uniprot_id": args.uniprot_id.upper(),
                    "include_predicted": True,
                    "max_results": args.max_results,
                },
                now,
            ),
            "notes": (
                "Ordered by source priority: experimental PDB entries (best resolution first), then "
                "AlphaFold DB. An empty list means no structure was found, not that none exists. "
                + _PREDICTION_NOTE
            ),
        }

    return Tool(
        name="find_structures",
        description=(
            "List structures for a protein: experimental PDB entries (with method and resolution) first, "
            "then AlphaFold DB predicted models. An empty list means nothing was found for that "
            "accession. Predicted models are flagged is_prediction=true and are never evidence on their "
            "own."
        ),
        input_model=FindStructuresInput,
        fn=run,
        timeout_s=180.0,
    )


def make_map_residue_tool(http: StructureHttp, *, now: Now = _utcnow) -> Tool:
    """Build `map_residue`: the SIFTS mapping of a UniProt position onto a PDB entry's chains."""

    def run(args: BaseModel, ctx: ToolContext) -> dict[str, Any]:
        assert isinstance(args, MapResidueInput)
        mappings = map_residue(http, args.pdb_id, args.uniprot_id, args.uniprot_position)
        protein = fetch_protein(http, args.uniprot_id)
        uniprot_residue = (
            protein.sequence[args.uniprot_position - 1]
            if 1 <= args.uniprot_position <= len(protein.sequence)
            else None
        )
        views = [_mapping_view(mapping, uniprot_residue) for mapping in mappings]
        warnings: list[str] = []
        if not views:
            warnings.append(
                "No SIFTS mapping covers this UniProt position in that entry: the residue is not part of "
                "the modelled construct, so nothing may be measured on it here."
            )
        if any(view["matches_uniprot"] is False for view in views):
            warnings.append(
                "At least one chain has a different residue than UniProt at this position (engineered "
                "mutation, variant construct or a numbering problem). Do not measure until it is resolved."
            )
        if any(view["matches_uniprot"] is None for view in views):
            warnings.append(
                "PDBe gave no residue-level detail for at least one chain, so its residue identity and "
                "observed status are unconfirmed; treat such a chain as inconclusive."
            )
        if any(view["observed"] is False for view in views):
            warnings.append("At least one mapped residue is not observed in the structure.")
        return {
            "pdb_id": args.pdb_id.upper(),
            "uniprot_id": args.uniprot_id.upper(),
            "uniprot_position": args.uniprot_position,
            "uniprot_residue": uniprot_residue,
            "count": len(views),
            "mappings": views,
            "warnings": warnings,
            "evidence_tier": EVIDENCE_TIER,
            "provenance": _provenance(
                "PDBe REST v2 SIFTS mappings; UniProt REST",
                {
                    "pdb_id": args.pdb_id.upper(),
                    "uniprot_id": args.uniprot_id.upper(),
                    "uniprot_position": args.uniprot_position,
                    "sequence_version": protein.sequence_version,
                    "release": protein.release,
                },
                now,
            ),
            "notes": (
                "author_residue_number is the number used in the coordinate file. The mapping comes from "
                "SIFTS via PDBe, never from arithmetic on the sequence."
            ),
        }

    return Tool(
        name="map_residue",
        description=(
            "Map a UniProt residue position onto the chains of a PDB entry using the SIFTS mapping, and "
            "say for each chain which author residue number it is, whether the residue is observed, and "
            "whether it matches UniProt. An empty mapping list means that position is not in the entry. "
            "Read the warnings before measuring anything."
        ),
        input_model=MapResidueInput,
        fn=run,
        timeout_s=120.0,
    )


def make_fetch_structure_tool(
    http: StructureHttp, dest_dir: str | Path, *, now: Now = _utcnow
) -> Tool:
    """Build `fetch_structure`: download one structure file into the server-side directory `dest_dir`."""
    directory = Path(dest_dir)

    def run(args: BaseModel, ctx: ToolContext) -> dict[str, Any]:
        assert isinstance(args, FetchStructureInput)
        if args.kind == "experimental":
            # No accession: the chain list it would buy is not part of this tool's result, and
            # map_residue gives the chains per residue from SIFTS anyway.
            hit = pdb_entry_hit(http, args.identifier)
        else:
            candidates = afdb_predictions(http, args.identifier)
            wanted = args.identifier.upper()
            hit = next(
                (candidate for candidate in candidates if candidate.identifier.upper() == wanted),
                candidates[0] if candidates else None,
            )
            if hit is None:
                raise ValueError("AlphaFold DB has no model for that identifier")
        path = fetch_structure_file(http, hit, directory)
        return {
            "kind": hit.kind,
            "identifier": hit.identifier,
            "file_name": path.name,
            "path": str(path),
            "bytes": path.stat().st_size,
            "file_format": hit.file_format,
            "version": hit.version,
            "title": _short(hit.title),
            "evidence_tier": EVIDENCE_TIER,
            "provenance": _provenance(
                "RCSB PDB file service" if hit.kind == "experimental" else "AlphaFold DB",
                {"identifier": hit.identifier, "url": hit.url, "version": hit.version},
                now,
            ),
            "notes": (
                "The file is on the server for later analysis; nothing has been measured. "
                + (_PREDICTION_NOTE if hit.kind == "predicted" else "")
            ).strip(),
        }

    return Tool(
        name="fetch_structure",
        description=(
            "Download one structure file (mmCIF, or PDB format when that is all AlphaFold DB offers) to "
            "the server for later analysis. Give a PDB entry id (e.g. 1OGS) for an experimental entry, or "
            "a UniProt accession or AlphaFold model id (e.g. P04062, AF-P04062-F1) for an AlphaFold DB "
            "predicted model; the kind is read from the identifier. The download location is fixed by "
            "the server. Nothing is measured here."
        ),
        input_model=FetchStructureInput,
        fn=run,
        timeout_s=300.0,
    )


def make_structure_tools(http: StructureHttp, dest_dir: str | Path, *, now: Now = _utcnow) -> list[Tool]:
    """All five of agent 6's source tools, ready to register."""
    return [
        make_resolve_protein_tool(http, now=now),
        make_check_residue_numbering_tool(http, now=now),
        make_find_structures_tool(http, now=now),
        make_map_residue_tool(http, now=now),
        make_fetch_structure_tool(http, dest_dir, now=now),
    ]


# --------------------------------------------------------------------------------------------------
# Piece 14.2: geometry and the verdict
# --------------------------------------------------------------------------------------------------

_CHAIN_FIELD_PATTERN = r"^[A-Za-z0-9_]{1,8}$"
_MEASUREMENT_NOTE = (
    "Every copy and every model in the file was measured and the range is reported, not one number. "
    "Each distance carries the confidence of both of its residues. A distance with counts=false did not "
    "pass the confidence gate and is not evidence in either direction."
)
_VERDICT_NOTE = (
    "The verdict is decided by code from the measurements, not by you, and is only ever "
    "'consistent_with', 'inconsistent_with' or 'inconclusive'. Never restate it as proof or validation."
)


# One residue as the paper names it, in UniProt numbering, optionally pinned to one chain of the file:
# "N409" or "N409:A". It replaces three arguments per residue (wild type, position, chain), which is
# what lets agent 6's registry fit the strict-tool limits (contract 18.40 item 2). The letter is still
# one of the 20 standard residues and the chain still an author chain id; the position bound is 99999.
_RESIDUE_RE = re.compile(
    r"^(?P<wt>[ACDEFGHIKLMNPQRSTVWYacdefghiklmnpqrstvwy])(?P<pos>[1-9][0-9]{0,4})"
    r"(?::(?P<chain>[A-Za-z0-9_]{1,8}))?$"
)


def _residue_field(description: str) -> Any:
    """A fresh residue field: wild-type letter, UniProt position and an optional `:chain`.

    The format is enforced by `MeasureGeometryInput._residue_format` against `_RESIDUE_RE` rather than by
    a `pattern=`, which would be copied into the advertised schema as a 70-character hint per field.
    """
    return Field(description=description)


def _check_residue(value: str) -> str:
    """Rule 4: refuse anything that is not a residue string ("N409" or "N409:A")."""
    if _RESIDUE_RE.fullmatch(value) is None:
        raise ValueError(
            "a residue is a standard wild-type letter plus a UniProt position 1-99999, optionally "
            "followed by :chain, e.g. N409 or N409:A"
        )
    return value


def _residue_part(residue: str, part: str) -> str | None:
    """One named part of a validated residue string (`_check_residue` guarantees it parses)."""
    match = _RESIDUE_RE.fullmatch(residue)
    if match is None:  # unreachable after validation; refuse rather than guess
        raise ValueError(f"not a residue: {residue!r}")
    return match.group(part)


def _chain_field(description: str, *, optional: bool) -> Any:
    """A fresh chain-identifier field, as written in the coordinate file (author chain id)."""
    kwargs: dict[str, Any] = {"max_length": 8, "pattern": _CHAIN_FIELD_PATTERN, "description": description}
    if optional:
        return Field(default=None, **kwargs)
    return Field(min_length=1, **kwargs)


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


def _head_first(data: dict[str, Any], keys: tuple[str, ...]) -> dict[str, Any]:
    """Re-order a result so the status- and verdict-bearing keys serialise before any long body."""
    head = {key: data.pop(key) for key in keys if key in data}
    return {**head, **data}


_MAX_REASONS = 20
_MAX_REASON_CHARS = 240
# Hard item caps per list, applied before the budget fit, so one structure with 40 models and 50 chain
# copies cannot squeeze the status fields or the provenance out of the result.
_MAX_LIST_ITEMS = {
    "measurements": 60,
    "contacts": 80,
    "sites_a": 20,
    "sites_b": 20,
    "numbering": 4,
    "chains": 30,
    "warnings": 10,
    "independent_support": 10,
}


def _clip_reasons(reasons: Any) -> list[str]:
    """At most 20 reasons of at most 240 characters each: a reason must be readable, not a wall of text."""
    if not isinstance(reasons, list):
        return []
    return [
        text if len(text) <= _MAX_REASON_CHARS else text[: _MAX_REASON_CHARS - 3] + "..."
        for text in (str(reason) for reason in reasons[:_MAX_REASONS])
    ]


class MeasureGeometryInput(_StructureInput):
    """Arguments for measure_geometry: two residues in UniProt numbering, in a structure already fetched.

    Each residue is one string, "N409" or "N409:A" (pinned to chain A). The parts are exposed as the
    computed fields `wild_type_a`, `position_a`, `chain_a` (and `_b`), so the numbering gate, the
    geometry targets, provenance and the recorded arguments read exactly what they read before.
    """

    model_config = ConfigDict(extra="forbid", strict=True)

    uniprot_id: str = _uniprot_field()
    residue_a: str = _residue_field("e.g. N409, or N409:A for chain A only.")
    residue_b: str = _residue_field("Second residue, same form.")
    distance_type: Literal["closest_heavy_atom", "ca", "centroid"] = Field(
        default="closest_heavy_atom", description="closest_heavy_atom for contact claims.",
    )

    @field_validator("residue_a", "residue_b")
    @classmethod
    def _residue_format(cls, value: str) -> str:
        """Each residue must parse; the gate and the geometry read its parts."""
        return _check_residue(value)

    @computed_field  # type: ignore[prop-decorator]
    @property
    def wild_type_a(self) -> str:
        """First residue's wild-type letter, as written."""
        return str(_residue_part(self.residue_a, "wt"))

    @computed_field  # type: ignore[prop-decorator]
    @property
    def position_a(self) -> int:
        """First residue's UniProt position."""
        return int(str(_residue_part(self.residue_a, "pos")))

    @computed_field  # type: ignore[prop-decorator]
    @property
    def chain_a(self) -> str | None:
        """First residue's chain, or None for every chain carrying it."""
        return _residue_part(self.residue_a, "chain")

    @computed_field  # type: ignore[prop-decorator]
    @property
    def wild_type_b(self) -> str:
        """Second residue's wild-type letter, as written."""
        return str(_residue_part(self.residue_b, "wt"))

    @computed_field  # type: ignore[prop-decorator]
    @property
    def position_b(self) -> int:
        """Second residue's UniProt position."""
        return int(str(_residue_part(self.residue_b, "pos")))

    @computed_field  # type: ignore[prop-decorator]
    @property
    def chain_b(self) -> str | None:
        """Second residue's chain, or None for every chain carrying it."""
        return _residue_part(self.residue_b, "chain")


class InterfaceContactsInput(_StructureInput):
    """Arguments for interface_contacts."""

    model_config = ConfigDict(extra="forbid", strict=True)

    chain_a: str = _chain_field("One chain, as the file names it.", optional=False)
    chain_b: str = _chain_field("The other chain; not chain_a.", optional=False)
    cutoff_a: float = Field(
        default=DEFAULT_THRESHOLDS.contact_cutoff_a, ge=1.0, le=20.0, description="Contact cutoff, angstroms.",
    )


class GetConfidenceInput(_StructureInput):
    """Arguments for get_confidence."""

    model_config = ConfigDict(extra="forbid", strict=True)

    chain: str | None = _chain_field("Only this chain.", optional=True)


class EvaluateClaimInput(MeasureGeometryInput):
    """Arguments for evaluate_claim: the same two residues, plus the paper's claim as numbers.

    There is no tolerance argument: "about" uses the code's `DEFAULT_TOLERANCE_A`, so the model cannot
    widen "about" until any distance agrees with the claim (contract 18.40 item 2).
    """

    model_config = ConfigDict(extra="forbid", strict=True)

    claim_statement: str = Field(min_length=1, max_length=600, description="The paper's words.")
    relation: Literal[
        "less_than", "at_most", "about", "at_least", "greater_than", "in_contact", "not_in_contact"
    ] = Field(description="Distance vs the number.")
    claimed_distance_a: float | None = Field(
        default=None, gt=0.0, le=1000.0, description="Angstroms; null for contact.",
    )
    compares_wild_type_and_mutant: bool = Field(default=False, description="Wild type vs mutant claim.")
    independent_support: list[str] = Field(default=[], max_length=10, description="PMIDs, DOIs, chunk ids.")

    @model_validator(mode="after")
    def _distance_matches_relation(self) -> EvaluateClaimInput:
        """Rule 4: a numeric claim needs its number, and a contact claim must not carry one."""
        if self.relation in NUMERIC_RELATIONS and self.claimed_distance_a is None:
            raise ValueError(f"relation {self.relation} needs claimed_distance_a")
        if self.relation in CONTACT_RELATIONS and self.claimed_distance_a is not None:
            raise ValueError(
                f"relation {self.relation} takes no claimed_distance_a: the contact cutoff is used"
            )
        return self


def _targets(args: MeasureGeometryInput) -> tuple[ResidueTarget, ResidueTarget]:
    """The two claimed residues as geometry targets."""
    return (
        ResidueTarget(wild_type=args.wild_type_a, uniprot_position=args.position_a, chain=args.chain_a),
        ResidueTarget(wild_type=args.wild_type_b, uniprot_position=args.position_b, chain=args.chain_b),
    )


def _geometry_parameters(args: MeasureGeometryInput, thresholds: ConfidenceThresholds) -> dict[str, Any]:
    """The parameters that produced a measurement, for provenance."""
    return {
        "kind": args.kind,
        "identifier": args.identifier.upper(),
        "uniprot_id": args.uniprot_id.upper(),
        "residue_a": f"{args.wild_type_a.upper()}{args.position_a}",
        "residue_b": f"{args.wild_type_b.upper()}{args.position_b}",
        "chain_a": args.chain_a,
        "chain_b": args.chain_b,
        "distance_type": args.distance_type,
        "reader": f"gemmi {GEMMI_VERSION}",
        "thresholds": thresholds.model_dump(),
    }


_GEOMETRY_SOURCE = (
    "Coordinates from the RCSB PDB file service or AlphaFold DB (downloaded by fetch_structure); "
    "measured locally with gemmi"
)
_GEOMETRY_HEAD = (
    "status", "stop", "message", "forces_inconclusive", "usable_measurements",
    "requires_independent_literature_support", "reasons",
)
_VERDICT_HEAD = (
    "verdict", "confidence", "wording", "reasons", "measurements_counted", "measurements_total",
)


def _geometry_output(
    report_dump: dict[str, Any],
    *,
    head: tuple[str, ...],
    long_keys: tuple[str, ...],
    tail: dict[str, Any],
) -> dict[str, Any]:
    """One geometry result: status first, then the tail (notes, provenance), then the long lists.

    The tail is added *before* the lists are fitted, so the budget check sees the whole result and the
    provenance can never be the part that falls off the end.
    """
    capped: dict[str, tuple[list[Any], bool]] = {}
    for key in long_keys:
        items = list(report_dump.pop(key, []))
        limit = _MAX_LIST_ITEMS.get(key, 50)
        capped[key] = (items[:limit], len(items) > limit)
    report_dump["reasons"] = _clip_reasons(report_dump.get("reasons"))
    output = _head_first(report_dump, head)
    output.update(tail)
    for key, (items, over_limit) in capped.items():
        _fit(output, key, items)
        if over_limit:
            output[f"{key}_truncated"] = True
    return output


def make_measure_geometry_tool(
    http: StructureHttp,
    dest_dir: str | Path,
    *,
    store: StructureFileStore | None = None,
    thresholds: ConfidenceThresholds = DEFAULT_THRESHOLDS,
    now: Now = _utcnow,
    step_logger: StepLogger | None = None,
) -> Tool:
    """Build `measure_geometry`: one residue-residue distance, in every copy and model, with confidence."""
    files = store or StructureFileStore(http, dest_dir)

    def run(args: BaseModel, ctx: ToolContext) -> dict[str, Any]:
        assert isinstance(args, MeasureGeometryInput)
        target_a, target_b = _targets(args)
        report = measure_geometry(
            http, files, uniprot_id=args.uniprot_id, kind=args.kind, identifier=args.identifier,
            target_a=target_a, target_b=target_b, distance_type=args.distance_type,
            thresholds=thresholds, step_logger=step_logger,
        )
        return _geometry_output(
            report.model_dump(),
            head=_GEOMETRY_HEAD,
            long_keys=("measurements", "sites_a", "sites_b", "numbering", "warnings"),
            tail={
                "evidence_tier": MEASUREMENT_TIER,
                "note": _MEASUREMENT_NOTE,
                "provenance": _provenance(
                    _GEOMETRY_SOURCE, _geometry_parameters(args, thresholds), now
                ),
            },
        )

    return Tool(
        name="measure_geometry",
        description=(
            "Measure the distance between two residues (given in UniProt numbering) in a structure you "
            "have fetched, named by the same identifier you gave fetch_structure. Write each residue as "
            "its wild-type letter as the paper states it plus its UniProt position (R273), adding :A to "
            "measure it only in chain A of the file (R273:A). The residue-numbering guard runs first and "
            "stops the measurement if the "
            "paper's wild-type residue is not that residue in UniProt. Every chain copy and every model "
            "is measured and the range is reported, with pLDDT beside every distance for a predicted "
            "model. A distance with counts=false did not pass the confidence gate. This tool gives no "
            "verdict: use evaluate_claim for that."
        ),
        input_model=MeasureGeometryInput,
        fn=run,
        timeout_s=300.0,
    )


def make_interface_contacts_tool(
    http: StructureHttp,
    dest_dir: str | Path,
    *,
    store: StructureFileStore | None = None,
    thresholds: ConfidenceThresholds = DEFAULT_THRESHOLDS,
    now: Now = _utcnow,
    step_logger: StepLogger | None = None,
) -> Tool:
    """Build `interface_contacts`: the residue contacts between two chains, per model, with confidence."""
    files = store or StructureFileStore(http, dest_dir)

    def run(args: BaseModel, ctx: ToolContext) -> dict[str, Any]:
        assert isinstance(args, InterfaceContactsInput)
        report = interface_contacts(
            files, kind=args.kind, identifier=args.identifier, chain_a=args.chain_a,
            chain_b=args.chain_b, cutoff_a=args.cutoff_a, thresholds=thresholds, step_logger=step_logger,
        )
        return _geometry_output(
            report.model_dump(),
            head=("status", "usable", "requires_independent_literature_support", "reasons",
                  "contact_count_min", "contact_count_max"),
            long_keys=("contacts", "warnings"),
            tail={
                "evidence_tier": MEASUREMENT_TIER,
                "note": _MEASUREMENT_NOTE,
                "provenance": _provenance(
                    _GEOMETRY_SOURCE,
                    {
                        "kind": args.kind, "identifier": args.identifier.upper(),
                        "chain_a": args.chain_a, "chain_b": args.chain_b, "cutoff_a": args.cutoff_a,
                        "reader": f"gemmi {GEMMI_VERSION}",
                    },
                    now,
                ),
            },
        )

    return Tool(
        name="interface_contacts",
        description=(
            "List the residue-residue contacts between two chains of a structure you have fetched, in "
            "every model, with each residue's confidence. For a predicted complex the result is marked "
            "unusable as evidence: a precomputed predicted complex needs independent literature support, "
            "and PAE and ipTM are not available in this version."
        ),
        input_model=InterfaceContactsInput,
        fn=run,
        timeout_s=300.0,
    )


def make_get_confidence_tool(
    http: StructureHttp,
    dest_dir: str | Path,
    *,
    store: StructureFileStore | None = None,
    thresholds: ConfidenceThresholds = DEFAULT_THRESHOLDS,
    now: Now = _utcnow,
    step_logger: StepLogger | None = None,
) -> Tool:
    """Build `get_confidence`: what confidence a structure actually carries, and what it does not."""
    files = store or StructureFileStore(http, dest_dir)

    def run(args: BaseModel, ctx: ToolContext) -> dict[str, Any]:
        assert isinstance(args, GetConfidenceInput)
        report = get_confidence(
            files, kind=args.kind, identifier=args.identifier, chain=args.chain,
            thresholds=thresholds, step_logger=step_logger,
        )
        return _geometry_output(
            report.model_dump(),
            head=("status", "metric", "reasons"),
            long_keys=("chains", "warnings"),
            tail={
                "evidence_tier": MEASUREMENT_TIER,
                "provenance": _provenance(
                    _GEOMETRY_SOURCE,
                    {
                        "kind": args.kind, "identifier": args.identifier.upper(), "chain": args.chain,
                        "reader": f"gemmi {GEMMI_VERSION}", "thresholds": thresholds.model_dump(),
                    },
                    now,
                ),
            },
        )

    return Tool(
        name="get_confidence",
        description=(
            "Report the confidence of a structure you have fetched: per-chain pLDDT for an AlphaFold "
            "model, or method, resolution and B-factors for an experimental entry. B-factors are NOT "
            "pLDDT. PAE and ipTM are published separately and are unavailable in this version, so a "
            "cross-chain or inter-domain measurement on a predicted model cannot be confident."
        ),
        input_model=GetConfidenceInput,
        fn=run,
        timeout_s=180.0,
    )


def make_evaluate_claim_tool(
    http: StructureHttp,
    dest_dir: str | Path,
    *,
    store: StructureFileStore | None = None,
    thresholds: ConfidenceThresholds = DEFAULT_THRESHOLDS,
    now: Now = _utcnow,
    step_logger: StepLogger | None = None,
) -> Tool:
    """Build `evaluate_claim`: measure, then let code alone decide consistent / inconsistent / inconclusive."""
    files = store or StructureFileStore(http, dest_dir)

    def run(args: BaseModel, ctx: ToolContext) -> dict[str, Any]:
        assert isinstance(args, EvaluateClaimInput)
        claim = Claim(
            statement=args.claim_statement,
            relation=args.relation,
            distance_a=args.claimed_distance_a,
            tolerance_a=DEFAULT_TOLERANCE_A,  # set in code, never by the model
            compares_wild_type_and_mutant=args.compares_wild_type_and_mutant,
        )
        target_a, target_b = _targets(args)
        report = measure_geometry(
            http, files, uniprot_id=args.uniprot_id, kind=args.kind, identifier=args.identifier,
            target_a=target_a, target_b=target_b, distance_type=args.distance_type,
            thresholds=thresholds, step_logger=step_logger,
        )
        evaluation = evaluate_claim(
            claim, report, independent_support=args.independent_support, thresholds=thresholds
        )
        return _geometry_output(
            evaluation.model_dump(),
            head=_VERDICT_HEAD,
            long_keys=("measurements", "warnings", "independent_support"),
            tail={
                "evidence_tier": MEASUREMENT_TIER,
                "geometry_status": report.status,
                "note": f"{_VERDICT_NOTE} {_MEASUREMENT_NOTE}",
                "provenance": _provenance(
                    _GEOMETRY_SOURCE,
                    {
                        **_geometry_parameters(args, thresholds),
                        "relation": args.relation,
                        "claimed_distance_a": args.claimed_distance_a,
                        "tolerance_a": claim.tolerance_a,
                    },
                    now,
                ),
            },
        )

    return Tool(
        name="evaluate_claim",
        description=(
            "Check a paper's structural claim against a structure you have fetched and return the verdict, "
            "which code decides from the measurements: 'consistent_with', 'inconsistent_with' or "
            "'inconclusive'. The residues are written as for measure_geometry (N409, or N409:A for chain "
            "A only). Give the claim as a relation and a distance, not as prose: claimed_distance_a is the "
            "distance in angstroms the paper states, and null for in_contact / not_in_contact, which use "
            "the configured contact cutoff. 'about' uses a fixed tolerance set in code. Set "
            "compares_wild_type_and_mutant true when the claim is about a difference between a wild-type "
            "and a mutant structure: no tool predicts a mutant structure, so such a claim is always "
            "inconclusive. independent_support lists PMIDs, PMCIDs, DOIs or retrieved chunk ids that "
            "support the interaction independently of the structure; it is required before a cross-chain "
            "measurement on a predicted model means anything. Weak evidence (an unobserved residue, pLDDT "
            "below 50, copies that disagree, a predicted complex with no independent literature support, "
            "or a wild-type versus mutant comparison) always returns 'inconclusive'. Report the verdict "
            "word unchanged and claim nothing stronger than it."
        ),
        input_model=EvaluateClaimInput,
        fn=run,
        timeout_s=300.0,
    )


def make_geometry_tools(
    http: StructureHttp,
    dest_dir: str | Path,
    *,
    thresholds: ConfidenceThresholds = DEFAULT_THRESHOLDS,
    now: Now = _utcnow,
    step_logger: StepLogger | None = None,
) -> list[Tool]:
    """All four of agent 6's geometry tools, sharing one coordinate-file store."""
    files = StructureFileStore(http, dest_dir)
    shared: dict[str, Any] = {
        "store": files, "thresholds": thresholds, "now": now, "step_logger": step_logger,
    }
    return [
        make_measure_geometry_tool(http, dest_dir, **shared),
        make_interface_contacts_tool(http, dest_dir, **shared),
        make_get_confidence_tool(http, dest_dir, **shared),
        make_evaluate_claim_tool(http, dest_dir, **shared),
    ]
