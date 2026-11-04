"""ChEMBL REST client: compound identity, targets for a UniProt accession, activity rows and summaries.

Contract 16.1. Endpoints and field behaviour verified live on 2026-11-03 against
`https://www.ebi.ac.uk/chembl/api/data` (release ChEMBL_37, released 2026-05-01, from `/status.json`):

* `/molecule.json?pref_name__iexact=aspirin` -> CHEMBL25; `pref_name__iexact=paracetamol` -> 0 hits, while
  `molecule_synonyms__molecule_synonym__iexact=paracetamol` -> CHEMBL112. A name needs the synonym step.
* `/molecule/search.json?q=aspirin` -> CHEMBL25 **and** CHEMBL5314595 (a different structure), which is why a
  fuzzy name match that spans several InChIKeys is refused instead of resolved.
* Collection endpoints are used throughout, never `/molecule/{id}.json`: the detail endpoint answered HTTP 500
  for CHEMBL112 during the check, while `/molecule.json?molecule_chembl_id=CHEMBL112` answered 200, and an
  unknown id on a collection endpoint returns an empty list with `total_count` 0 instead of an error.
* `/activity.json?target_chembl_id=CHEMBL4361` -> 10,772 rows, the first of them `standard_relation ">"`,
  `standard_value "10000.0"`, `pchembl_value null`, `assay_type "B"`: the censored row the whole piece is
  built around. `standard_value`, `pchembl_value` and `max_phase` arrive as JSON **strings**.
* `data_validity_comment__isnull=false` on the same target -> 83 rows, e.g. "Outside typical range" with
  `standard_value "41999000.0"` and no pChEMBL value.
* `standard_relation__isnull=true` rows exist (standard_type "Activity", no value at all).
* `/target.json?target_components__accession=P37840` -> 4 ChEMBL targets (one SINGLE PROTEIN and three
  PROTEIN-PROTEIN INTERACTION), so a UniProt accession never maps to exactly one target.
* `limit` caps at 1000 per page; `order_by=activity_id` gives stable paging; `page_meta.total_count` is the
  denominator. Transient HTTP 500s from EBI were seen during the check, which the shared client retries.

ChEMBL data is CC BY-SA 3.0 (see `models.LICENCES`); every result carries the share-alike note.
"""
from __future__ import annotations

import logging
import random
import re
import statistics
import time
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from bioagents.compounds.models import (
    ASSAY_TYPES,
    BINDING_ASSAY_TYPE,
    CHEMBL_ID_PATTERN,
    HUMAN_ORGANISM,
    UNIPROT_PATTERN,
    UNSPECIFIED_ORGANISM,
    Activity,
    AmbiguousCompound,
    BioactivitySummary,
    Compound,
    MatchKind,
    NoStructure,
    classify_compound_text,
)
from bioagents.compounds.pubchem import PUBCHEM_HOST
from bioagents.config import Settings
from bioagents.genomics.cache import GenomicsHTTPClient, HttpCache
from bioagents.llm.retry import RetryPolicy

logger = logging.getLogger(__name__)

CHEMBL_HOST = "www.ebi.ac.uk"
CHEMBL_BASE = f"https://{CHEMBL_HOST}/chembl/api/data"
# The model never supplies a URL (contract 16.0): only these two hosts can be reached at all.
COMPOUND_HOSTS: frozenset[str] = frozenset({CHEMBL_HOST, PUBCHEM_HOST})

PAGE_LIMIT = 1_000  # ChEMBL's maximum rows per page
DEFAULT_MAX_ROWS = 2_000  # contract 16.1 / Settings.chembl_max_rows (16.8)
MAX_ROWS_HARD_CAP = 10_000
MAX_NAME_CANDIDATES = 25  # how many molecules a name lookup may return before we stop reading

MOLECULE_FIELDS = (
    "molecule_chembl_id",
    "pref_name",
    "max_phase",
    "first_approval",
    "molecule_type",
    "withdrawn_flag",
    "molecule_structures",
)
ACTIVITY_FIELDS = (
    "molecule_chembl_id",
    "target_chembl_id",
    "standard_type",
    "standard_relation",
    "standard_value",
    "standard_units",
    "pchembl_value",
    "assay_type",
    "assay_description",
    "target_organism",
    "data_validity_comment",
    "document_chembl_id",
)
TARGET_FIELDS = ("target_chembl_id", "pref_name", "target_type", "organism")

CHEMBL_SOURCE = "ChEMBL REST API (www.ebi.ac.uk/chembl/api/data)"


def compounds_http_client(
    settings: Settings,
    cache: HttpCache | None = None,
    *,
    transport: Any | None = None,
    timeout_s: float = 60.0,
    retry: RetryPolicy = RetryPolicy(),
    sleep: Callable[[float], None] = time.sleep,
    clock: Callable[[], float] = time.monotonic,
    rng: Callable[[], float] = random.random,
) -> GenomicsHTTPClient:
    """The shared genomics HTTP client restricted to ChEMBL and PubChem (contract 16.0).

    The default spacing of the shared client is just under three requests a second, which stays inside
    PubChem's documented limit of five requests a second and is polite to EBI, whose ChEMBL REST
    documentation states no numeric limit.
    """
    return GenomicsHTTPClient(
        cache,
        contact_email=settings.ncbi_email,
        transport=transport,
        timeout_s=timeout_s,
        retry=retry,
        allowed_hosts=COMPOUND_HOSTS,
        sleep=sleep,
        clock=clock,
        rng=rng,
    )


def max_rows_cap(settings: Settings | None) -> int:
    """`Settings.chembl_max_rows` (contract 16.8), or the contract's 2,000 when no settings are given."""
    if settings is None:
        return DEFAULT_MAX_ROWS
    value = settings.chembl_max_rows
    if isinstance(value, int) and 0 < value <= MAX_ROWS_HARD_CAP:
        return value
    logger.warning("chembl_max_rows %r is outside 1..%d; the default stands", value, MAX_ROWS_HARD_CAP)
    return DEFAULT_MAX_ROWS


# ------------------------------------------------------------------------------- argument checks (rule 4)


def check_chembl_id(value: str) -> str:
    """A ChEMBL id, upper-cased; raises ValueError for anything else (never reaches a URL otherwise)."""
    cleaned = (value or "").strip().upper()
    if not re.fullmatch(CHEMBL_ID_PATTERN, cleaned):
        raise ValueError(f"not a ChEMBL id: {value!r}")
    return cleaned


def check_uniprot_id(value: str) -> str:
    """A UniProt accession, upper-cased; raises ValueError for anything else."""
    cleaned = (value or "").strip().upper()
    if not re.fullmatch(UNIPROT_PATTERN, cleaned):
        raise ValueError(f"not a UniProt accession: {value!r}")
    return cleaned


# ------------------------------------------------------------------------------- low-level reads


def _as_float(value: Any) -> float | None:
    """A ChEMBL numeric field (often a JSON string) as a float, or None when absent or unparseable."""
    if value is None or isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if number == number and number not in (float("inf"), float("-inf")) else None


def _as_int(value: Any) -> int | None:
    """A ChEMBL integer field as an int, or None."""
    number = _as_float(value)
    return int(number) if number is not None else None


def _as_text(value: Any, *, limit: int = 2_000) -> str | None:
    """A ChEMBL string field, whitespace-collapsed and length-capped, or None when empty."""
    if value is None:
        return None
    text = " ".join(str(value).split())
    return text[:limit] or None


def collection(
    http: GenomicsHTTPClient, resource: str, params: Mapping[str, Any], *, key: str
) -> tuple[list[dict[str, Any]], int]:
    """One page of a ChEMBL collection endpoint: (the records under `key`, `page_meta.total_count`).

    An unknown id or name returns an empty list with a total of 0: "not found in ChEMBL", never an error.
    """
    payload = http.get_json(f"{CHEMBL_BASE}/{resource}.json", params)
    if not isinstance(payload, dict):
        raise ValueError("ChEMBL returned a body that is not a JSON object")
    records = payload.get(key)
    meta = payload.get("page_meta")
    total = _as_int(meta.get("total_count")) if isinstance(meta, dict) else None
    rows = [row for row in records if isinstance(row, dict)] if isinstance(records, list) else []
    return rows, total if total is not None else len(rows)


def chembl_release(http: GenomicsHTTPClient) -> str:
    """The ChEMBL release behind every value we quote, read now from `/status.json`."""
    payload = http.get_json(f"{CHEMBL_BASE}/status.json", use_cache=False)
    version = _as_text(payload.get("chembl_db_version")) if isinstance(payload, dict) else None
    date = _as_text(payload.get("chembl_release_date")) if isinstance(payload, dict) else None
    if not version:
        return "ChEMBL (release not stated by /status.json)"
    return f"{version} (released {date})" if date else version


# ------------------------------------------------------------------------------- compound identity


def _compound_from_doc(doc: dict[str, Any]) -> Compound | None:
    """One Compound from a molecule record, or None when ChEMBL stores no structure for it.

    No structure means no InChIKey, and the InChIKey is the identity (contract 16.0), so such a record is
    not turned into a compound: biotherapeutics and undisclosed structures land here.
    """
    structures = doc.get("molecule_structures")
    if not isinstance(structures, dict):
        return None
    inchikey = (_as_text(structures.get("standard_inchi_key")) or "").upper()
    smiles = _as_text(structures.get("canonical_smiles"), limit=4_000)
    if not inchikey or not smiles:
        return None
    try:
        return Compound(
            chembl_id=_as_text(doc.get("molecule_chembl_id")),
            inchikey=inchikey,
            smiles=smiles,
            pref_name=_as_text(doc.get("pref_name"), limit=200),
            max_phase=_as_float(doc.get("max_phase")),
            first_approval=_as_int(doc.get("first_approval")),
            molecule_type=_as_text(doc.get("molecule_type"), limit=100),
            withdrawn=bool(doc.get("withdrawn_flag")),
        )
    except ValueError as exc:  # a malformed InChIKey or id: report it, never pass it on
        logger.warning("ChEMBL molecule record rejected by validation: %s", exc)
        return None


def _molecules(
    http: GenomicsHTTPClient, params: Mapping[str, Any], *, resource: str = "molecule"
) -> tuple[list[Compound], int]:
    """(compounds, how many records had no usable structure) for one molecule query."""
    query = {"limit": MAX_NAME_CANDIDATES, "only": ",".join(MOLECULE_FIELDS), **params}
    rows, _ = collection(http, resource, query, key="molecules")
    compounds: list[Compound] = []
    skipped = 0
    for row in rows:
        compound = _compound_from_doc(row)
        if compound is None:
            skipped += 1
            continue
        compounds.append(compound)
    return compounds, skipped


def _distinct_inchikeys(compounds: Sequence[Compound]) -> list[str]:
    """The distinct InChIKeys among candidates, in the order ChEMBL returned them."""
    return list(dict.fromkeys(compound.inchikey for compound in compounds))


def compound_candidates(http: GenomicsHTTPClient, text: str) -> tuple[list[Compound], MatchKind]:
    """Every ChEMBL molecule the text could mean, and how the match was made.

    The ladder is exact first and fuzzy last: InChIKey or ChEMBL id, then exact preferred name, then exact
    synonym, then ChEMBL's full-text molecule search. It stops at the first step that matches anything, so a
    fuzzy hit is never mixed with an exact one. Nothing is chosen here (see `choose_compound`).
    """
    kind = classify_compound_text(text)
    cleaned = text.strip()
    if kind == "inchikey":
        found, skipped = _molecules(http, {"molecule_structures__standard_inchi_key": cleaned.upper()})
        return _checked(found, skipped, cleaned), "inchikey"
    if kind == "chembl_id":
        found, skipped = _molecules(http, {"molecule_chembl_id": check_chembl_id(cleaned)})
        return _checked(found, skipped, cleaned), "chembl_id"
    name_steps: tuple[tuple[MatchKind, str, dict[str, Any]], ...] = (
        ("pref_name", "molecule", {"pref_name__iexact": cleaned}),
        ("synonym", "molecule", {"molecule_synonyms__molecule_synonym__iexact": cleaned}),
        ("fuzzy_search", "molecule/search", {"q": cleaned}),
    )
    for step, resource, params in name_steps:
        found, skipped = _molecules(http, params, resource=resource)
        if found or skipped:
            return _checked(found, skipped, cleaned), step
    return [], "none"


def _checked(found: list[Compound], skipped: int, text: str) -> list[Compound]:
    """Candidates as they are, unless every match lacked a structure, which is a refusal."""
    if not found and skipped:
        raise NoStructure(
            f"Refused: ChEMBL has {skipped} record(s) for {text!r} but stores no structure for any of them, "
            "so there is no InChIKey and no identity. Biotherapeutics and undisclosed structures look like "
            "this; they are not handled by this tool."
        )
    return found


def choose_compound(candidates: Sequence[Compound], *, text: str, kind: MatchKind) -> Compound | None:
    """The one compound the candidates agree on, or None when there are none; refuses to pick between several.

    "Several" means several distinct InChIKeys: duplicate ChEMBL records of the *same* structure are one
    compound, and the lowest ChEMBL id is used as its label.
    """
    if not candidates:
        return None
    keys = _distinct_inchikeys(candidates)
    if len(keys) > 1:
        # At most MAX_NAME_CANDIDATES records are read, so a long hit list is reported as "at least".
        how_many = f"at least {len(keys)}" if len(candidates) >= MAX_NAME_CANDIDATES else str(len(keys))
        raise AmbiguousCompound(
            f"Refused: {text!r} matches {how_many} different structures in ChEMBL ({kind} match), so no one "
            "compound is meant. The candidates are listed with their InChIKeys; ask again with the InChIKey "
            "of the one intended.",
            candidates=list(candidates),
        )
    same = [compound for compound in candidates if compound.inchikey == keys[0]]
    return sorted(same, key=lambda compound: (compound.pref_name is None, _id_number(compound)))[0]


def _id_number(compound: Compound) -> int:
    """The numeric part of a ChEMBL id, for a deterministic choice between duplicate records."""
    raw = (compound.chembl_id or "").removeprefix("CHEMBL")
    return int(raw) if raw.isdigit() else 2**62


def resolve_compound(http: GenomicsHTTPClient, text: str) -> Compound | None:
    """Resolve an InChIKey, ChEMBL id or compound name to one ChEMBL compound; None if ChEMBL has none.

    Raises `AmbiguousCompound` (with the candidates) when a name means several structures, `NoStructure` when
    the only matches have no structure, and `InvalidCompoundQuery` when the text is not one of the three
    accepted forms. None means "not in ChEMBL", never "not a compound".
    """
    candidates, kind = compound_candidates(http, text)
    return choose_compound(candidates, text=text.strip(), kind=kind)


# ------------------------------------------------------------------------------- targets


def target_records(http: GenomicsHTTPClient, uniprot_id: str) -> list[dict[str, Any]]:
    """Every ChEMBL target whose components include this UniProt accession.

    Each record has `target_chembl_id`, `pref_name`, `target_type` and `organism`. One accession maps to
    several targets (a SINGLE PROTEIN plus PROTEIN-PROTEIN INTERACTION targets for alpha-synuclein, checked
    live), and a complex target is not the protein: nothing here picks one.
    """
    accession = check_uniprot_id(uniprot_id)
    rows, _ = collection(
        http,
        "target",
        {"target_components__accession": accession, "limit": 50, "only": ",".join(TARGET_FIELDS)},
        key="targets",
    )
    records: list[dict[str, Any]] = []
    for row in rows:
        target_id = _as_text(row.get("target_chembl_id"))
        if not target_id:
            continue
        records.append(
            {
                "target_chembl_id": target_id,
                "pref_name": _as_text(row.get("pref_name"), limit=300),
                "target_type": _as_text(row.get("target_type"), limit=100),
                "organism": _as_text(row.get("organism"), limit=100),
                "uniprot_accession": accession,
            }
        )
    return records


def target_chembl_ids(http: GenomicsHTTPClient, uniprot_id: str) -> list[str]:
    """The ChEMBL target ids for a UniProt accession, in ChEMBL's order; empty means "not in ChEMBL"."""
    return [record["target_chembl_id"] for record in target_records(http, uniprot_id)]


# ------------------------------------------------------------------------------- activities


def _activity_from_doc(doc: dict[str, Any]) -> Activity | None:
    """One Activity from an activity record, or None when it names no molecule or target.

    `standard_relation` is copied exactly as ChEMBL gives it, and `pchembl_value` is copied, never computed:
    ChEMBL leaves it null for censored and non-convertible rows and that is the honest value.
    """
    molecule = _as_text(doc.get("molecule_chembl_id"), limit=20)
    target = _as_text(doc.get("target_chembl_id"), limit=20)
    if not molecule or not target:
        return None
    assay_type = (_as_text(doc.get("assay_type"), limit=4) or "U").upper()
    if assay_type not in ASSAY_TYPES:
        logger.info("ChEMBL assay_type %r is not in the documented set; kept as given", assay_type)
    return Activity(
        molecule_chembl_id=molecule,
        target_chembl_id=target,
        standard_type=_as_text(doc.get("standard_type"), limit=100) or "",
        standard_relation=_as_text(doc.get("standard_relation"), limit=4) or "",
        standard_value=_as_float(doc.get("standard_value")),
        standard_units=_as_text(doc.get("standard_units"), limit=50),
        pchembl_value=_as_float(doc.get("pchembl_value")),
        assay_type=assay_type,
        assay_description=_as_text(doc.get("assay_description"), limit=1_000) or "",
        target_organism=_as_text(doc.get("target_organism"), limit=200),
        data_validity_comment=_as_text(doc.get("data_validity_comment"), limit=300),
        document_chembl_id=_as_text(doc.get("document_chembl_id"), limit=20),
    )


def activity_count(http: GenomicsHTTPClient, target_chembl_id: str) -> int:
    """How many activity rows ChEMBL holds for this target: the denominator for any truncated read."""
    target = check_chembl_id(target_chembl_id)
    _, total = collection(
        http,
        "activity",
        {"target_chembl_id": target, "limit": 1, "only": "molecule_chembl_id"},
        key="activities",
    )
    return total


def activities_for_target(
    http: GenomicsHTTPClient, target_chembl_id: str, *, max_rows: int = DEFAULT_MAX_ROWS
) -> list[Activity]:
    """Up to `max_rows` activity rows for one ChEMBL target, ordered by activity id so paging is stable.

    A read that stops at `max_rows` is a *sample* of the target's rows; `activity_count` gives the total, and
    every summary built from a truncated read must say so.
    """
    target = check_chembl_id(target_chembl_id)
    if not isinstance(max_rows, int) or isinstance(max_rows, bool) or max_rows < 1:
        raise ValueError("max_rows must be an integer >= 1")
    if max_rows > MAX_ROWS_HARD_CAP:
        raise ValueError(f"max_rows must be <= {MAX_ROWS_HARD_CAP}")
    rows: list[Activity] = []
    offset = 0
    total: int | None = None
    while len(rows) < max_rows:
        page, total = collection(
            http,
            "activity",
            {
                "target_chembl_id": target,
                "order_by": "activity_id",
                "limit": min(PAGE_LIMIT, max_rows - len(rows)),
                "offset": offset,
                "only": ",".join(ACTIVITY_FIELDS),
            },
            key="activities",
        )
        if not page:
            break
        for doc in page:
            activity = _activity_from_doc(doc)
            if activity is not None:
                rows.append(activity)
        offset += len(page)
        if total is not None and offset >= total:
            break
    logger.info("read %d activity row(s) for %s of %s in ChEMBL", len(rows), target, total)
    return rows


# ------------------------------------------------------------------------------- summaries


def _usable(activities: Sequence[Activity], *, assay_type: str | None, human: bool | None) -> list[float]:
    """pChEMBL values that may enter a median, for one assay type and organism scope."""
    values: list[float] = []
    for activity in activities:
        if assay_type is not None and activity.assay_type != assay_type:
            continue
        if human is not None and activity.human is not human:
            continue
        value = activity.usable_pchembl
        if value is not None:
            values.append(value)
    return values


def summarise_bioactivity(activities: Sequence[Activity]) -> BioactivitySummary:
    """Count one target's activity rows and take the median of its human binding pChEMBL values.

    What is excluded from the median, and why:

    * censored rows (`>`/`<`): their number is a limit, not a measurement, and they are counted in
      `censored_excluded` so they are never silently gone;
    * rows ChEMBL flagged with a `data_validity_comment`;
    * rows with no pChEMBL value, which ChEMBL could not convert;
    * functional, ADMET, toxicity and physicochemical rows, which are different quantities (`by_type` keeps
      the counts apart, and `medians_by_assay_type` gives each one its own median);
    * non-human rows, which are counted in `organisms` and never enter a human number.

    Raises ValueError if the rows come from more than one target: a mixed median would be meaningless.
    """
    targets = {activity.target_chembl_id for activity in activities}
    if len(targets) > 1:
        raise ValueError(f"activities come from {len(targets)} targets; summarise one target at a time")
    human_binding = _usable(activities, assay_type=BINDING_ASSAY_TYPE, human=True)
    return BioactivitySummary(
        target_chembl_id=next(iter(targets), ""),
        n_activities=len(activities),
        n_compounds=len({activity.molecule_chembl_id for activity in activities}),
        by_type=dict(Counter(activity.assay_type for activity in activities).most_common()),
        median_pchembl=round(statistics.median(human_binding), 3) if human_binding else None,
        censored_excluded=sum(1 for activity in activities if activity.censored),
        organisms=dict(
            Counter(
                (activity.target_organism or UNSPECIFIED_ORGANISM) for activity in activities
            ).most_common()
        ),
    )


def medians_by_assay_type(
    activities: Sequence[Activity], *, human: bool = True
) -> dict[str, dict[str, Any]]:
    """Per assay type: how many rows a median rests on, the median pChEMBL and its range.

    Keeping binding and functional medians apart is the point; the range is always reported with the median,
    so one number is never shown without the spread it came from.
    """
    out: dict[str, dict[str, Any]] = {}
    for assay_type in sorted({activity.assay_type for activity in activities}):
        values = _usable(activities, assay_type=assay_type, human=human)
        if not values:
            continue
        out[assay_type] = {
            "label": ASSAY_TYPES.get(assay_type, "not in ChEMBL's documented set"),
            "n_usable_rows": len(values),
            "median_pchembl": round(statistics.median(values), 3),
            "min_pchembl": round(min(values), 3),
            "max_pchembl": round(max(values), 3),
            "organism_scope": HUMAN_ORGANISM if human else f"not {HUMAN_ORGANISM}",
        }
    return out


def exclusion_counts(activities: Sequence[Activity]) -> dict[str, int]:
    """Why rows did not enter a median, counted: nothing is dropped without being counted somewhere."""
    counts = {
        "rows": len(activities),
        "censored": 0,
        "censored_with_pchembl_value_ignored": 0,
        "data_validity_comment": 0,
        "no_relation": 0,
        "no_pchembl_value": 0,
        "non_human": 0,
        "usable_human": 0,
        "usable_non_human": 0,
    }
    for activity in activities:
        if activity.censored:
            counts["censored"] += 1
            if activity.pchembl_value is not None:
                counts["censored_with_pchembl_value_ignored"] += 1
        if activity.flagged:
            counts["data_validity_comment"] += 1
        if not activity.standard_relation:
            counts["no_relation"] += 1
        if activity.pchembl_value is None:
            counts["no_pchembl_value"] += 1
        if not activity.human:
            counts["non_human"] += 1
        if activity.usable_pchembl is not None:
            counts["usable_human" if activity.human else "usable_non_human"] += 1
    return counts


def standard_type_counts(activities: Sequence[Activity]) -> dict[str, int]:
    """How many rows each ChEMBL `standard_type` (Ki, IC50, Kd, Potency, ...) contributes."""
    return dict(Counter(activity.standard_type or "unspecified" for activity in activities).most_common())


def censored_rows(activities: Sequence[Activity]) -> list[Activity]:
    """The censored rows, so they can be shown as the limits they are."""
    return [activity for activity in activities if activity.censored]


def flagged_rows(activities: Sequence[Activity]) -> list[Activity]:
    """The rows ChEMBL attached a data_validity_comment to."""
    return [activity for activity in activities if activity.flagged]
