"""Model-callable compound tools for agent 11, round 1 (contract 16.1).

`resolve_compound` (identity), `find_chembl_targets` (UniProt accession -> ChEMBL target ids) and
`target_bioactivity` (ChEMBL activity rows, counted and summarised).

What these tools refuse to do, and why:

* They never pick between compounds. A name that matches several structures comes back as `ambiguous` with
  the candidates and their InChIKeys, because a name is not an identifier (contract 16.0).
* They never read a censored value as a number. `Kd > 10000 nM` means no measurable binding at that
  concentration; such rows are listed with what the limit means, counted in `censored_excluded`, and kept
  out of every median.
* They never put binding and functional values in one median: `by_type` counts the rows per assay type and
  the medians are reported per assay type, each with its row count and range.
* They never let a human statement rest on a non-human row: those rows are counted and reported separately.
* "Not found in ChEMBL" is reported as exactly that, never as a lack of activity.

The model supplies a compound name, an InChIKey, a ChEMBL id, a UniProt accession, an assay-type letter and a
row budget. It never supplies a URL, a path, a SMILES, a formula or code; every URL is built here.

Output rules (`.claude/skills/write-a-tool`): arguments validated before the body runs, provenance and
evidence tier on every result, every internal step logged against the run's own id, `status` and the reasons
serialised first, and the output fitted to the registry budget after the notes and provenance are in place,
so a refusal can never be truncated away.
"""
from __future__ import annotations

import logging
from collections.abc import Callable
from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator
from pydantic_core import to_json

from bioagents.compounds.chembl import (
    CHEMBL_SOURCE,
    DEFAULT_MAX_ROWS,
    MAX_ROWS_HARD_CAP,
    activities_for_target,
    activity_count,
    censored_rows,
    chembl_release,
    choose_compound,
    compound_candidates,
    exclusion_counts,
    flagged_rows,
    max_rows_cap,
    medians_by_assay_type,
    standard_type_counts,
    summarise_bioactivity,
    target_records,
)
from bioagents.compounds.models import (
    ASSAY_TYPE_NOTE,
    ASSAY_TYPES,
    CENSORED_NOTE,
    CHEMBL_ID_PATTERN,
    COMPOUND_NAME_PATTERN,
    DATABASE_TIER,
    DISCLAIMER,
    IDENTITY_NOTE,
    MEDIAN_NOTE,
    NOT_FOUND_NOTE,
    ORGANISM_NOTE,
    SHARE_ALIKE_NOTE,
    UNIPROT_PATTERN,
    VALIDITY_NOTE,
    Activity,
    AmbiguousCompound,
    BioactivitySummary,
    Compound,
    CompoundRefusal,
    Licence,
    checked_statement,
    combined_licence,
)
from bioagents.compounds.pubchem import PUBCHEM_SOURCE, inchikey_agreement, pubchem_identity
from bioagents.config import Settings
from bioagents.genomics.cache import GenomicsHTTPClient
from bioagents.llm.errors import LLMError
from bioagents.steplog.logger import StepLogger
from bioagents.steplog.record import utcnow
from bioagents.tools import Tool, ToolContext
from bioagents.tools.registry import MAX_CONTENT_CHARS

logger = logging.getLogger(__name__)

TOOL_VERSION = "bioagents.compounds/0.1"
# The registry cuts tool content at MAX_CONTENT_CHARS, which would leave invalid JSON, so output is built to
# stay inside this budget and says when it had to drop items.
MAX_OUTPUT_CHARS = MAX_CONTENT_CHARS - 1_000
MAX_TEXT_CHARS = 300
MAX_LISTED = 20
MAX_ROWS_SHOWN = 60
MAX_CANDIDATES_SHOWN = 15
MAX_STATEMENTS = 12

# Serialised first: if anything is cut, the status, the reason and the licence survive.
_HEAD_KEYS: tuple[str, ...] = (
    "status",
    "message",
    "refusal_kind",
    "may_continue",
    "candidates",
    "statements",
    "evidence_tier",
    "licence",
    "commercial_use_ok",
    "share_alike",
    "disclaimer",
    "notes",
    "provenance",
)
# The long bodies, in the order they are trimmed when the budget is tight: rows go before the flagged and
# censored examples, which go before the counts.
_TRIMMABLE_KEYS: tuple[str, ...] = ("rows", "flagged_rows", "censored_rows", "targets", "standard_types")

Clock = Callable[[], datetime]
LoggerFactory = Callable[[str], StepLogger]

AssayTypeChoice = Literal["all", "B", "F", "A", "T", "P"]


# ----------------------------------------------------------------------------- inputs (rule 4)


class ResolveCompoundInput(BaseModel):
    """Arguments the model may pass to resolve_compound."""

    model_config = ConfigDict(extra="forbid", strict=True)

    text: str = Field(
        min_length=1,
        max_length=128,
        pattern=COMPOUND_NAME_PATTERN,
        description=(
            "An InChIKey (BSYNRYMUTXBXSQ-UHFFFAOYSA-N), a ChEMBL id (CHEMBL25) or a compound name "
            "('aspirin', 'donepezil'). SMILES strings and molecular formulae are not accepted."
        ),
    )

    @field_validator("text")
    @classmethod
    def _not_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("must not be blank")
        return value


class FindChemblTargetsInput(BaseModel):
    """Arguments the model may pass to find_chembl_targets."""

    model_config = ConfigDict(extra="forbid", strict=True)

    uniprot_id: str = Field(
        min_length=6,
        max_length=10,
        pattern=UNIPROT_PATTERN,
        description="UniProt accession of the protein, e.g. P05067 (APP) or P37840 (SNCA).",
    )


class TargetBioactivityInput(BaseModel):
    """Arguments the model may pass to target_bioactivity."""

    model_config = ConfigDict(extra="forbid", strict=True)

    target_chembl_id: str = Field(
        min_length=7,
        max_length=18,
        pattern=CHEMBL_ID_PATTERN,
        description="ChEMBL target id from find_chembl_targets, e.g. CHEMBL4361.",
    )
    assay_type: AssayTypeChoice = Field(
        default="all",
        description=(
            "Which assay type's rows to list: B binding, F functional, A ADMET, T toxicity, "
            "P physicochemical, or 'all'. Counts and medians are always reported for every type."
        ),
    )
    max_rows: int = Field(
        default=DEFAULT_MAX_ROWS,
        ge=1,
        le=MAX_ROWS_HARD_CAP,
        description="How many activity rows to read (ordered by ChEMBL activity id). The total is reported.",
    )


# ----------------------------------------------------------------------------- output helpers


def _clip(text: Any, limit: int = MAX_TEXT_CHARS) -> str:
    """Shorten free text echoed back to the model."""
    value = " ".join(str(text).split())
    return value if len(value) <= limit else value[: limit - 3] + "..."


def _quote(label: Any, limit: int = 200) -> str:
    """A data label made safe to sit inside our double-quoted attribution."""
    return _clip(label, limit).replace('"', "'")


def _quoted_list(labels: list[str], limit: int = 60) -> str:
    """Data labels as a comma-separated list of double-quoted values (quoted data is wording-exempt)."""
    return ", ".join('"' + _quote(label, limit) + '"' for label in labels)


def _json_chars(value: Any) -> int:
    """Length of the JSON the registry will make of `value`."""
    return len(to_json(value, fallback=str, inf_nan_mode="null").decode("utf-8"))


def _fit(output: dict[str, Any]) -> dict[str, Any]:
    """Head keys first, then the rest, then the long bodies; bodies shrink from the end until the JSON fits."""
    ordered: dict[str, Any] = {key: output[key] for key in _HEAD_KEYS if key in output}
    ordered.update({k: v for k, v in output.items() if k not in ordered and k not in _TRIMMABLE_KEYS})
    for key in _TRIMMABLE_KEYS:
        if key in output:
            ordered[key] = output[key]
    for key in _TRIMMABLE_KEYS:
        if _json_chars(ordered) <= MAX_OUTPUT_CHARS:
            break
        value = ordered.get(key)
        if isinstance(value, list) and value:
            while value and _json_chars(ordered) > MAX_OUTPUT_CHARS:
                value.pop()
                ordered[f"{key}_truncated"] = True
        elif isinstance(value, dict) and value:
            ordered[key] = {"dropped": "this part did not fit the tool output budget"}
            ordered[f"{key}_truncated"] = True
    if _json_chars(ordered) > MAX_OUTPUT_CHARS:
        # Everything droppable is gone and the head alone is still too long: shorten the statements rather
        # than hand back JSON the registry would cut in the middle of a string.
        logger.warning("a compound tool result did not fit the output budget even after trimming")
        ordered["statements"] = [_clip(s, 200) for s in ordered.get("statements", [])[:4]]
        ordered["statements_truncated"] = True
    # A count that describes a list we just shortened has to shrink with it. The model reads the count to
    # decide whether it has seen everything, so a stale one is worse than no count at all.
    for key in _TRIMMABLE_KEYS:
        count_key = f"{key}_listed"
        value = ordered.get(key)
        if count_key in ordered and isinstance(value, list):
            ordered[count_key] = len(value)
    return ordered


class _Support:
    """Clients, settings, step logging and the clock shared by the compound tools."""

    def __init__(
        self,
        http: GenomicsHTTPClient,
        *,
        settings: Settings | None,
        logger_factory: LoggerFactory | None,
        now: Clock,
    ) -> None:
        self.http = http
        self.settings = settings
        self.logger_factory = logger_factory
        self.now = now
        self._loggers: dict[str, StepLogger] = {}

    def settings_for(self, ctx: ToolContext) -> Settings:
        """Run settings first, then the factory's, then the defaults."""
        return ctx.settings or self.settings or Settings()

    def step_logger(self, ctx: ToolContext) -> StepLogger | None:
        """One StepLogger per run id, so every internal step is logged against its own run (rule 6)."""
        if self.logger_factory is None:
            return None
        if ctx.run_id not in self._loggers:
            try:
                self._loggers[ctx.run_id] = self.logger_factory(ctx.run_id)
            except Exception as exc:  # logging must never break a tool
                logger.warning("could not build a step logger (%s)", type(exc).__name__)
                return None
        return self._loggers[ctx.run_id]

    def step(
        self,
        ctx: ToolContext,
        kind: Literal["tool", "guard"],
        name: str,
        inputs: dict[str, Any],
        runner: Callable[[], Any],
    ) -> Any:
        """Run one internal step, timing and logging it with its inputs and outcome (rule 6)."""
        step_logger = self.step_logger(ctx)
        if step_logger is None:
            return runner()
        with step_logger.timed(kind, name, inputs) as handle:
            value = runner()
            handle.set_output(_step_output(value))
            return value

    def provenance(self, source: str, parameters: dict[str, Any], release: str | None) -> dict[str, Any]:
        """Source, tool version, parameters, timestamp and the data release of one result."""
        return {
            "source": source,
            "tool_version": TOOL_VERSION,
            "parameters": parameters,
            "timestamp": self.now().isoformat(),
            "release": release,
        }

    def result(
        self,
        status: str,
        message: str,
        *,
        licence: Licence,
        provenance: dict[str, Any],
        statements: list[str] | None = None,
        notes: list[str] | None = None,
        body: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """One tool result in the fixed shape: status first, wording checked, fitted to the budget."""
        output: dict[str, Any] = {
            "status": status,
            "message": _clip(message, 1_200),
            "statements": [checked_statement(text) for text in (statements or [])[:MAX_STATEMENTS]],
            "evidence_tier": DATABASE_TIER,
            "licence": licence.licence,
            "commercial_use_ok": licence.commercial_use_ok,
            "share_alike": SHARE_ALIKE_NOTE if "chembl" in licence.licence.lower() else None,
            "disclaimer": DISCLAIMER,
            "notes": notes or [],
            "provenance": provenance,
        }
        output.update(body or {})
        return _fit(output)

    def refusal(
        self, exc: CompoundRefusal, *, licence: Licence, provenance: dict[str, Any]
    ) -> dict[str, Any]:
        """A refusal as tool output: the reason and the candidates first, nothing chosen.

        The reason goes in `message`, which is clipped but not wording-checked: a refusal must reach the
        model even when the text it quotes back contains a word our own statements may not use.
        """
        body: dict[str, Any] = {"refusal_kind": exc.status, "may_continue": False}
        if exc.candidates:
            body["candidates"] = [_compound_view(c) for c in exc.candidates[:MAX_CANDIDATES_SHOWN]]
            body["candidate_count"] = len(exc.candidates)
        return self.result(
            "refused" if exc.status != "ambiguous" else "ambiguous",
            exc.message,
            licence=licence,
            provenance=provenance,
            notes=[IDENTITY_NOTE],
            body=body,
        )

    def error(self, exc: Exception, *, licence: Licence, provenance: dict[str, Any]) -> dict[str, Any]:
        """A failed lookup reported as a failure, never as "not found"."""
        logger.warning("compound tool failed (%s)", type(exc).__name__)
        return self.result(
            "error",
            f"The lookup failed ({type(exc).__name__}: {_clip(exc, 300)}). Nothing can be concluded from it: "
            "this is a failure to read the source, not a result.",
            licence=licence,
            provenance=provenance,
        )


def _step_output(value: Any) -> Any:
    """A short, loggable description of what an internal step produced (never the whole payload)."""
    if isinstance(value, list):
        return {"items": len(value)}
    if isinstance(value, Compound):
        return {"inchikey": value.inchikey, "chembl_id": value.chembl_id}
    if isinstance(value, tuple):
        return {"parts": [_step_output(part) for part in value]}
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return {"type": type(value).__name__}


def _compound_view(compound: Compound) -> dict[str, Any]:
    """What the model sees of one compound: identity first, ChEMBL's own labels after."""
    return {
        "inchikey": compound.inchikey,
        "chembl_id": compound.chembl_id,
        "pref_name": _clip(compound.pref_name, 120) if compound.pref_name else None,
        "smiles": _clip(compound.smiles, 400),
        "max_phase": compound.max_phase,
        "first_approval": compound.first_approval,
        "molecule_type": compound.molecule_type,
        "withdrawn_flag": compound.withdrawn,
    }


# ----------------------------------------------------------------------------- resolve_compound


def _identity_statements(compound: Compound, kind: str, text: str) -> list[str]:
    """Fixed-template statements about one resolved compound (ChEMBL's own fields, attributed)."""
    statements = [
        f'ChEMBL resolves "{_quote(text, 120)}" to InChIKey {compound.inchikey} '
        f"({compound.chembl_id or 'no ChEMBL id'}, match by {kind}).",
    ]
    if kind == "fuzzy_search":
        statements.append(
            "The match came from ChEMBL's full-text search, not from an exact name or synonym: check the "
            "structure before using it."
        )
    if compound.max_phase is not None:
        statements.append(
            f"ChEMBL max_phase {compound.max_phase:g}: ChEMBL's own record of the highest clinical phase "
            "this molecule reached for any indication (4 = approved somewhere). It says nothing about any "
            "particular target or disease."
        )
    if compound.first_approval:
        statements.append(f"ChEMBL first_approval: {compound.first_approval}.")
    if compound.withdrawn:
        statements.append("ChEMBL flags this molecule as withdrawn in at least one jurisdiction.")
    return statements


def make_resolve_compound_tool(support: _Support) -> Tool:
    """Build `resolve_compound`: a name, ChEMBL id or InChIKey to one compound identity, or a refusal."""

    def run(args: BaseModel, ctx: ToolContext) -> dict[str, Any]:
        assert isinstance(args, ResolveCompoundInput)
        text = args.text.strip()
        licence = combined_licence("chembl", "pubchem")
        provenance = support.provenance(f"{CHEMBL_SOURCE} + {PUBCHEM_SOURCE}", {"text": _clip(text, 128)}, None)
        try:
            release = support.step(ctx, "tool", "chembl_release", {}, lambda: chembl_release(support.http))
            provenance["release"] = release
            candidates, kind = support.step(
                ctx, "tool", "chembl_compound_candidates", {"text": _clip(text, 128)},
                lambda: compound_candidates(support.http, text),
            )
            compound = choose_compound(candidates, text=text, kind=kind)
        except CompoundRefusal as exc:
            return support.refusal(exc, licence=licence, provenance=provenance)
        except (LLMError, ValueError) as exc:
            return support.error(exc, licence=licence, provenance=provenance)
        if compound is None:
            return _pubchem_only(support, ctx, text, provenance)
        try:
            found = support.step(
                ctx, "tool", "pubchem_identity", {"inchikey": compound.inchikey},
                lambda: pubchem_identity(support.http, compound.inchikey),
            )
            pubchem_compound, cids = found if found is not None else (None, [])
            cross_check = "checked" if pubchem_compound is not None else "absent"
        except AmbiguousCompound as exc:  # two PubChem records for one InChIKey: report, never merge
            pubchem_compound, cids, cross_check = None, [], "ambiguous"
            logger.info("PubChem cross-check was ambiguous: %s", exc.message)
        except (LLMError, ValueError) as exc:
            pubchem_compound, cids, cross_check = None, [], "unavailable"
            logger.info("PubChem cross-check unavailable (%s)", type(exc).__name__)
        agreement = inchikey_agreement(compound, pubchem_compound, cross_check)
        return support.result(
            "ok",
            f"Resolved to InChIKey {compound.inchikey}.",
            licence=licence,
            provenance=provenance,
            statements=[*_identity_statements(compound, kind, text), *agreement],
            notes=[IDENTITY_NOTE],
            body={
                "query": _clip(text, 128),
                "match_kind": kind,
                "compound": _compound_view(compound),
                "chembl_records_with_this_structure": len(candidates),
                "pubchem": {
                    # "absent" means PubChem answered and had nothing; "unavailable" means we could not
                    # read PubChem at all; "ambiguous" means it answered with several structures. An empty
                    # cids list below means nothing on its own without this field.
                    "cross_check": cross_check,
                    "cids": cids[:MAX_LISTED],
                    "inchikey": pubchem_compound.inchikey if pubchem_compound else None,
                    "title": _clip(pubchem_compound.pref_name, 120) if pubchem_compound and pubchem_compound.pref_name else None,
                    "note": (
                        "PubChem is used here for identity only: it says nothing about clinical phase, "
                        "withdrawal or activity."
                    ),
                },
            },
        )

    return Tool(
        name="resolve_compound",
        description=(
            "Resolve a compound name, ChEMBL id or InChIKey to one compound, identified by its InChIKey, with "
            "ChEMBL's own max_phase, first approval and withdrawn flag, cross-checked against PubChem. A name "
            "that matches several different structures is REFUSED with the candidates listed: names are not "
            "identifiers. status='not_found' means neither ChEMBL nor PubChem lists it, nothing more. Do this "
            "before any other compound tool and carry the InChIKey afterwards."
        ),
        input_model=ResolveCompoundInput,
        fn=run,
        timeout_s=180.0,
    )


def _pubchem_only(
    support: _Support, ctx: ToolContext, text: str, provenance: dict[str, Any]
) -> dict[str, Any]:
    """ChEMBL has no such compound: try PubChem, which is public domain, for identity alone."""
    licence = combined_licence("pubchem")
    try:
        found = support.step(
            ctx, "tool", "pubchem_identity", {"text": _clip(text, 128)},
            lambda: pubchem_identity(support.http, text),
        )
    except CompoundRefusal as exc:
        return support.refusal(exc, licence=licence, provenance=provenance)
    except (LLMError, ValueError) as exc:
        return support.error(exc, licence=licence, provenance=provenance)
    if found is None:
        return support.result(
            "not_found",
            f'Neither ChEMBL nor PubChem lists "{_quote(text, 120)}". {NOT_FOUND_NOTE}',
            licence=combined_licence("chembl", "pubchem"),
            provenance=provenance,
            statements=[f'No ChEMBL or PubChem record matched "{_quote(text, 120)}".'],
            notes=[IDENTITY_NOTE, NOT_FOUND_NOTE],
            body={"query": _clip(text, 128), "match_kind": "none"},
        )
    compound, cids = found
    return support.result(
        "ok",
        f"ChEMBL has no record for this text; PubChem identifies it as InChIKey {compound.inchikey}.",
        licence=licence,
        provenance=provenance,
        statements=[
            f'PubChem resolves "{_quote(text, 120)}" to InChIKey {compound.inchikey} (CID '
            f"{cids[0] if cids else 'unknown'}).",
            "ChEMBL has no molecule record for this text, so no ChEMBL bioactivity can be read for it. "
            + NOT_FOUND_NOTE,
        ],
        notes=[IDENTITY_NOTE],
        body={
            "query": _clip(text, 128),
            "match_kind": "pubchem_name",
            "compound": _compound_view(compound),
            "pubchem": {"cids": cids[:MAX_LISTED], "inchikey": compound.inchikey},
            "chembl": {"found": False, "note": NOT_FOUND_NOTE},
        },
    )


# ----------------------------------------------------------------------------- find_chembl_targets


def make_find_chembl_targets_tool(support: _Support) -> Tool:
    """Build `find_chembl_targets`: the ChEMBL targets whose components include a UniProt accession."""

    def run(args: BaseModel, ctx: ToolContext) -> dict[str, Any]:
        assert isinstance(args, FindChemblTargetsInput)
        licence = combined_licence("chembl")
        provenance = support.provenance(CHEMBL_SOURCE, {"uniprot_id": args.uniprot_id}, None)
        try:
            release = support.step(ctx, "tool", "chembl_release", {}, lambda: chembl_release(support.http))
            provenance["release"] = release
            records = support.step(
                ctx, "tool", "chembl_target_records", {"uniprot_id": args.uniprot_id},
                lambda: target_records(support.http, args.uniprot_id),
            )
        except (LLMError, ValueError) as exc:
            return support.error(exc, licence=licence, provenance=provenance)
        if not records:
            return support.result(
                "not_found",
                f"ChEMBL lists no target whose components include UniProt {args.uniprot_id}. {NOT_FOUND_NOTE}",
                licence=licence,
                provenance=provenance,
                statements=[f"No ChEMBL target has UniProt {args.uniprot_id} as a component in {release}."],
                notes=[NOT_FOUND_NOTE],
                body={"uniprot_id": args.uniprot_id, "n_targets": 0},
            )
        kinds = sorted({(record["target_type"] or "unspecified") for record in records})
        organisms = sorted({(record["organism"] or "unspecified") for record in records})
        statements = [
            f"{release} lists {len(records)} target(s) with UniProt {args.uniprot_id} as a component, "
            f"of type(s) {_quoted_list(kinds)}.",
            "A PROTEIN COMPLEX or PROTEIN-PROTEIN INTERACTION target is not the single protein: activity "
            "measured against one is not activity against the other. Choose the target that matches the "
            "question and say which one was used.",
        ]
        if organisms != ["Homo sapiens"]:
            statements.append(f"Target organism(s) present: {_quoted_list(organisms)}. " + ORGANISM_NOTE)
        return support.result(
            "ok",
            f"{len(records)} ChEMBL target(s) for UniProt {args.uniprot_id}; none of them is chosen here.",
            licence=licence,
            provenance=provenance,
            statements=statements,
            notes=[ORGANISM_NOTE],
            body={"uniprot_id": args.uniprot_id, "n_targets": len(records), "targets": records},
        )

    return Tool(
        name="find_chembl_targets",
        description=(
            "List the ChEMBL targets whose components include a UniProt accession, with each target's type "
            "(SINGLE PROTEIN, PROTEIN COMPLEX, PROTEIN-PROTEIN INTERACTION, ...) and organism. One accession "
            "usually maps to several targets and this tool never picks one: pass the chosen target id to "
            "target_bioactivity and report which it was. status='not_found' means ChEMBL lists no such "
            "target, not that the protein is undruggable."
        ),
        input_model=FindChemblTargetsInput,
        fn=run,
        timeout_s=180.0,
    )


# ----------------------------------------------------------------------------- target_bioactivity


def _row_view(activity: Activity) -> dict[str, Any]:
    """One activity row as the model sees it: the relation and what it means come before the number."""
    return {
        "molecule_chembl_id": activity.molecule_chembl_id,
        "standard_type": activity.standard_type,
        "standard_relation": activity.standard_relation or None,
        "censored": activity.censored,
        "censored_meaning": activity.censored_meaning,
        "standard_value": activity.standard_value,
        "standard_units": activity.standard_units,
        "pchembl_value": activity.pchembl_value,
        "usable_in_median": activity.usable_pchembl is not None,
        "assay_type": activity.assay_type,
        "assay_type_label": ASSAY_TYPES.get(activity.assay_type, "not in ChEMBL's documented set"),
        "target_organism": activity.target_organism,
        "human_target": activity.human,
        "data_validity_comment": activity.data_validity_comment,
        "document_chembl_id": activity.document_chembl_id,
        "assay_description": _clip(activity.assay_description, 200),
    }


def _bioactivity_statements(
    *,
    release: str,
    target: str,
    rows: list[Activity],
    summary: BioactivitySummary,
    human_medians: dict[str, dict[str, Any]],
    non_human_medians: dict[str, dict[str, Any]],
    counts: dict[str, int],
    total_in_chembl: int,
) -> list[str]:
    """Fixed-template statements about one target's rows: counts, censoring, medians, organisms, flags."""
    truncated = len(rows) < total_in_chembl
    statements = [
        f"{release}: read {len(rows)} activity row(s) for {target} covering "
        f"{summary.n_compounds} distinct compound(s); ChEMBL holds {total_in_chembl} row(s) for this target."
    ]
    if truncated:
        statements.append(
            f"This is the first {len(rows)} row(s) by ChEMBL activity id, not the whole set: every count and "
            "median below describes those rows only."
        )
    if summary.censored_excluded:
        statements.append(
            f"{summary.censored_excluded} of {len(rows)} row(s) are censored (relation '>' or '<'). "
            + CENSORED_NOTE
        )
    if counts["data_validity_comment"]:
        statements.append(f"{counts['data_validity_comment']} row(s) carry a ChEMBL data_validity_comment. " + VALIDITY_NOTE)
    binding = human_medians.get("B")
    if binding:
        statements.append(
            f"Human binding (assay_type B) rows with an uncensored pChEMBL value: {binding['n_usable_rows']}, "
            f"median pChEMBL {binding['median_pchembl']:g}, range {binding['min_pchembl']:g} to "
            f"{binding['max_pchembl']:g}."
        )
    else:
        statements.append(
            "No human binding (assay_type B) row has an uncensored, unflagged pChEMBL value, so no binding "
            "median is reported. That is a gap in the data, not a measurement."
        )
    others = [key for key in human_medians if key != "B"]
    if others:
        parts = ", ".join(
            f"{key} ({human_medians[key]['label']}) median {human_medians[key]['median_pchembl']:g} over "
            f"{human_medians[key]['n_usable_rows']} row(s)"
            for key in others
        )
        statements.append(f"Human medians for the other assay types, kept separate: {parts}. " + ASSAY_TYPE_NOTE)
    if counts["non_human"]:
        organisms = ", ".join(
            '"' + _quote(name, 60) + f'" ({count})'
            for name, count in summary.organisms.items()
            if name.lower() != "homo sapiens"
        )
        statements.append(
            f"{counts['non_human']} row(s) have a target organism other than Homo sapiens: {organisms}. "
            + ORGANISM_NOTE
        )
        if non_human_medians:
            parts = ", ".join(
                f"{key} median {non_human_medians[key]['median_pchembl']:g} over "
                f"{non_human_medians[key]['n_usable_rows']} row(s)"
                for key in sorted(non_human_medians)
            )
            statements.append(f"Non-human medians, reported separately and not usable for a human claim: {parts}.")
    if counts["no_pchembl_value"]:
        statements.append(
            f"{counts['no_pchembl_value']} row(s) have no pChEMBL value at all (ChEMBL could not convert the "
            "value, or the row is censored). No pChEMBL value was computed here for any of them."
        )
    return statements


def make_target_bioactivity_tool(support: _Support) -> Tool:
    """Build `target_bioactivity`: one ChEMBL target's activity rows, counted, censored rows kept apart."""

    def run(args: BaseModel, ctx: ToolContext) -> dict[str, Any]:
        assert isinstance(args, TargetBioactivityInput)
        licence = combined_licence("chembl")
        settings = support.settings_for(ctx)
        limit = min(args.max_rows, max_rows_cap(settings))
        parameters = {
            "target_chembl_id": args.target_chembl_id,
            "assay_type": args.assay_type,
            "max_rows": limit,
        }
        provenance = support.provenance(CHEMBL_SOURCE, parameters, None)
        try:
            release = support.step(ctx, "tool", "chembl_release", {}, lambda: chembl_release(support.http))
            provenance["release"] = release
            total = support.step(
                ctx, "tool", "chembl_activity_count", {"target_chembl_id": args.target_chembl_id},
                lambda: activity_count(support.http, args.target_chembl_id),
            )
            rows = support.step(
                ctx, "tool", "chembl_activities_for_target", parameters,
                lambda: activities_for_target(support.http, args.target_chembl_id, max_rows=limit),
            )
        except (LLMError, ValueError) as exc:
            return support.error(exc, licence=licence, provenance=provenance)
        if not rows:
            return support.result(
                "not_found",
                f"{release} holds no activity row for {args.target_chembl_id}. {NOT_FOUND_NOTE}",
                licence=licence,
                provenance=provenance,
                statements=[
                    f"No activity row for {args.target_chembl_id} in {release} "
                    f"(ChEMBL reports {total} row(s) for this target)."
                ],
                notes=[NOT_FOUND_NOTE],
                body={"target_chembl_id": args.target_chembl_id, "rows_read": 0, "rows_in_chembl": total},
            )
        summary = summarise_bioactivity(rows)
        human_medians = medians_by_assay_type(rows, human=True)
        non_human_medians = medians_by_assay_type(rows, human=False)
        counts = exclusion_counts(rows)
        listed = rows if args.assay_type == "all" else [r for r in rows if r.assay_type == args.assay_type]
        statements = _bioactivity_statements(
            release=release,
            target=args.target_chembl_id,
            rows=rows,
            summary=summary,
            human_medians=human_medians,
            non_human_medians=non_human_medians,
            counts=counts,
            total_in_chembl=total,
        )
        return support.result(
            "ok",
            f"{len(rows)} activity row(s) read for {args.target_chembl_id} of {total} in ChEMBL; "
            f"{summary.censored_excluded} censored row(s) are excluded from every median.",
            licence=licence,
            provenance=provenance,
            statements=statements,
            notes=[CENSORED_NOTE, ASSAY_TYPE_NOTE, MEDIAN_NOTE, VALIDITY_NOTE, ORGANISM_NOTE],
            body={
                "target_chembl_id": args.target_chembl_id,
                "rows_in_chembl": total,
                "rows_read": len(rows),
                # "read_truncated" is about ChEMBL's total; "rows_truncated", if present, is added by the
                # output fitter and only means the echoed sample of rows was shortened.
                "read_truncated": len(rows) < total,
                "summary": summary.model_dump(),
                "medians_human": human_medians,
                "medians_non_human": non_human_medians,
                "exclusions": counts,
                "assay_type_filter": args.assay_type,
                "rows_matching_filter": len(listed),
                "rows_listed": min(len(listed), MAX_ROWS_SHOWN),
                "row_order": "ChEMBL activity id; the list is not ranked by value",
                "standard_types": standard_type_counts(rows),
                "censored_rows": [_row_view(r) for r in censored_rows(rows)[:MAX_LISTED]],
                "flagged_rows": [_row_view(r) for r in flagged_rows(rows)[:MAX_LISTED]],
                "rows": [_row_view(r) for r in listed[:MAX_ROWS_SHOWN]],
            },
        )

    return Tool(
        name="target_bioactivity",
        description=(
            "ChEMBL activity rows for one target id, with every value's standard_relation. A row with '>' or "
            "'<' is CENSORED: 'Kd > 10000 nM' means no measurable binding at that concentration, so the "
            "number is a limit and never a measurement. Censored rows are listed and counted but excluded "
            "from every median, as are rows ChEMBL flagged with a data_validity_comment. Binding (B) and "
            "functional (F) rows never share a median; medians are reported per assay type with their row "
            "count and range, human and non-human separately. Reports how many rows ChEMBL holds in total, "
            "so a partial read can never look complete. status='not_found' means ChEMBL has no row for this "
            "target, not that nothing is active against it."
        ),
        input_model=TargetBioactivityInput,
        fn=run,
        timeout_s=600.0,
    )


# ----------------------------------------------------------------------------- factory


def make_compound_tools(
    http: GenomicsHTTPClient,
    *,
    settings: Settings | None = None,
    logger_factory: LoggerFactory | None = None,
    now: Clock = utcnow,
) -> list[Tool]:
    """The three compound tools of piece 6.1, in the order an agent would normally use them."""
    support = _Support(http, settings=settings, logger_factory=logger_factory, now=now)
    return [
        make_resolve_compound_tool(support),
        make_find_chembl_targets_tool(support),
        make_target_bioactivity_tool(support),
    ]
