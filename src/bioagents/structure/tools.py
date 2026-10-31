"""Model-callable tools for agent 6's sources and numbering guard (contract section 14.1).

Five tools, all `database` tier: `resolve_protein`, `check_residue_numbering`, `find_structures`,
`map_residue`, `fetch_structure`. Every argument is validated before anything runs (rule 4) and every
result carries provenance (source, tool version, parameters, timestamp).

Deliberately absent (contract section 14.3): `submit_prediction` (needs a rented GPU the owner has not
approved, and the AlphaFold 3 weights terms restrict who may run them) and `predict_mutation_effect`
(across 1,154 mutations the correlation between predicted-structure change and stability change was near
zero, so a wild-type versus mutant prediction is never evidence). Geometry and verdicts are piece 4.4.
"""
from __future__ import annotations

import logging
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from bioagents.structure.numbering import STOP_MESSAGE, check_residue_numbering
from bioagents.structure.sources import (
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
from bioagents.tools import Tool, ToolContext

logger = logging.getLogger(__name__)

EVIDENCE_TIER = "database"  # identities, sequences and resolutions are curated database facts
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
        description="UniProt accession, optionally with an isoform suffix, e.g. P10636 or P10636-8.",
    )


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


class ResolveProteinInput(BaseModel):
    """Arguments for resolve_protein."""

    model_config = ConfigDict(extra="forbid", strict=True)

    uniprot_id: str = _uniprot_field()


class CheckNumberingInput(BaseModel):
    """Arguments for check_residue_numbering."""

    model_config = ConfigDict(extra="forbid", strict=True)

    uniprot_id: str = _uniprot_field()
    wild_type: str = Field(
        min_length=1, max_length=1, pattern=r"^[ACDEFGHIKLMNPQRSTVWYacdefghiklmnpqrstvwy]$",
        description="The paper's wild-type residue as one letter, e.g. P in P301L.",
    )
    position: int = Field(ge=1, le=100_000, description="The paper's residue position, e.g. 301 in P301L.")
    isoform: str | None = Field(
        default=None, min_length=6, max_length=16, pattern=r"^[A-Za-z0-9-]+$",
        description="Check against this isoform instead, e.g. P10636-8 for 2N4R tau numbering.",
    )


class FindStructuresInput(BaseModel):
    """Arguments for find_structures."""

    model_config = ConfigDict(extra="forbid", strict=True)

    uniprot_id: str = _uniprot_field()
    include_predicted: bool = Field(default=True, description="Also list AlphaFold DB predicted models.")
    max_results: int = Field(default=5, ge=1, le=10, description="Most structures to return.")


class MapResidueInput(BaseModel):
    """Arguments for map_residue."""

    model_config = ConfigDict(extra="forbid", strict=True)

    pdb_id: str = Field(
        min_length=4, max_length=12, pattern=r"^[A-Za-z0-9_]+$",
        description="PDB entry id, 4-character (1TUP) or 12-character (pdb_00001tup).",
    )
    uniprot_id: str = _uniprot_field()
    uniprot_position: int = Field(ge=1, le=100_000, description="Position in UniProt numbering.")


class FetchStructureInput(BaseModel):
    """Arguments for fetch_structure."""

    model_config = ConfigDict(extra="forbid", strict=True)

    kind: Literal["experimental", "predicted"] = Field(
        description="experimental for a PDB entry, predicted for an AlphaFold DB model."
    )
    identifier: str = Field(
        min_length=4, max_length=40, pattern=r"^[A-Za-z0-9_.-]+$",
        description="PDB entry id for experimental, UniProt accession or AlphaFold model id for predicted.",
    )
    uniprot_id: str | None = Field(
        default=None, min_length=6, max_length=16, pattern=r"^[A-Za-z0-9-]+$",
        description="Optional: for an experimental entry, also list the chains carrying this protein.",
    )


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
        target = args.isoform or args.uniprot_id
        protein = fetch_protein(http, target)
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
            "UniProt sequence (for example P301 of tau, or N370 of GBA1). This must return ok=true "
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
        hits = find_structures(
            http, args.uniprot_id,
            include_predicted=args.include_predicted, max_results=args.max_results,
        )
        return {
            "uniprot_id": args.uniprot_id.upper(),
            "count": len(hits),
            "structures": [_hit_view(hit) for hit in hits],
            "evidence_tier": EVIDENCE_TIER,
            "provenance": _provenance(
                "RCSB PDB Search and Data APIs; AlphaFold DB API",
                {
                    "uniprot_id": args.uniprot_id.upper(),
                    "include_predicted": args.include_predicted,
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
            hit = pdb_entry_hit(http, args.identifier, args.uniprot_id)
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
            "the server for later analysis. Give kind='experimental' with a PDB entry id, or "
            "kind='predicted' with a UniProt accession or AlphaFold model id. The download location is "
            "fixed by the server. Nothing is measured here."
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
