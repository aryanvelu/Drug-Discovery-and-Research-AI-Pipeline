"""GEO series search and metadata inspection, with our own SOFT parser (contract 13.1).

Facts from `research/02-genomics-mrna-singlecell.md` (verified live 2026-10-29/30), not from memory:

* Series search: E-utilities `db=gds`, `esearch` then `esummary`, which returns accession, title, summary,
  taxon, gdstype, n_samples, the sample list, PubMed IDs, ftplink and supplementary-file types. Verified
  filters: `"Homo sapiens"[Organism]`, `gse[Entry Type]`.
* Sample metadata: the GEO text view
  `https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=<GSE>&targ=<...>&view=brief&form=text`
  returns SOFT-format text; the series matrix file is the heavy alternative (57 MB gz for GSE48350).
* NCBI-generated RNA-seq counts exist for some human RNA-seq series at
  `https://www.ncbi.nlm.nih.gov/geo/download/?type=rnaseq_counts&acc=<GSE>&format=file`
  `&file=<GSE>_raw_counts_GRCh38.p13_NCBI.tsv.gz` (HTTP 200 when present, 404 when not).
* GEO metadata really is messy: GSE7621 keeps the disease label in an UNNAMED characteristics line
  ("Old Control" / "Parkinson's Disease"), and GSE48350 has four brain regions per individual plus the
  undocumented code "individual: 12, AA". Unnamed lines are therefore kept, never dropped.

GEOparse is deliberately not used (stale, and we want to own the failure handling); this parser is ours.
"""
from __future__ import annotations

import logging
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from bioagents.genomics.cache import GenomicsHTTPClient, sha256_hex

logger = logging.getLogger(__name__)

ESEARCH_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi"
ESUMMARY_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi"
GEO_ACC_URL = "https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi"
GEO_DOWNLOAD_URL = "https://www.ncbi.nlm.nih.gov/geo/download/"

HUMAN_FILTER = '"Homo sapiens"[Organism]'
SERIES_FILTER = "gse[Entry Type]"

ACCESSION_RE = re.compile(r"^GSE[0-9]{1,9}$")
MAX_QUERY_CHARS = 500
MAX_SEARCH_RESULTS = 50
MAX_COMBINATIONS = 100  # the model sees at most this many distinct value combinations
MAX_GROUPING_LEVELS = 20  # a field with more distinct values than this is an identifier, not a group label

# Field-name hints, used for warnings here and for the blocks in groups.py. Matching is substring-based on
# the normalised field name, so "subject id" and "individual" both count as a subject field.
SUBJECT_FIELD_HINTS = ("subject", "individual", "donor", "patient", "participant", "animal", "case_id")
REGION_FIELD_HINTS = ("region", "tissue", "source_name", "brain_area", "area", "structure", "site_of_origin")
BATCH_FIELD_HINTS = (
    "platform_id", "batch", "scan_date", "hybridi", "chip", "slide", "run", "lane", "plate",
    "center", "centre", "date", "library_prep", "sequencing_batch",
)
RIN_FIELD_HINTS = ("rin", "rna_integrity")
PMI_FIELD_HINTS = ("pmi", "post_mortem", "postmortem")
AGE_FIELD_HINTS = ("age",)
SEX_FIELD_HINTS = ("sex", "gender")
CELL_LINE_HINTS = (
    "cell line", "cell-line", "ipsc", "ips cell", "induced pluripotent", "sh-sy5y", "hek293", "hek 293",
    "organoid", "immortalized", "immortalised", "lcl", "primary culture", "cultured cells", "neuroblastoma",
)
# A value such as "12, AA" or "AA" with no legend in the sample rows (GSE48350): a code we cannot interpret.
_CODE_VALUE_RE = re.compile(r"^(?:[0-9]+\s*,\s*)?[A-Z]{1,4}[0-9]{0,3}$")


class SeriesSummary(BaseModel):
    """One GEO series as `esummary` describes it."""

    accession: str
    title: str
    summary: str
    taxon: str
    gdstype: str
    n_samples: int
    pmids: list[str]
    supp_types: list[str]
    platform_ids: list[str] = []


class SampleRecord(BaseModel):
    """One GSM: its title, its characteristics lines verbatim, and every SOFT attribute we parsed."""

    gsm: str
    title: str
    characteristics: list[str]
    platform_id: str | None
    raw: dict[str, str]


class SeriesDetail(BaseModel):
    """A series plus its samples, the distinct metadata value combinations, and dataset-level warnings."""

    summary: SeriesSummary
    samples: list[SampleRecord]
    value_combinations: list[dict[str, str]]
    has_ncbi_counts: bool
    warnings: list[str]
    # Added beyond the contract's field list (reported as a deviation): SHA-256 of the metadata bytes this
    # detail was parsed from. `propose_groups` needs it for `GroupProposal.data_hash`, and nothing else
    # carries the file through.
    data_hash: str = ""


def _check_query(query: str) -> str:
    """A non-empty search query of at most 500 characters, with no control characters."""
    if not isinstance(query, str):
        raise ValueError("query must be a string")
    cleaned = " ".join(query.split())
    if not cleaned:
        raise ValueError("query must not be empty")
    if len(cleaned) > MAX_QUERY_CHARS:
        raise ValueError(f"query must be at most {MAX_QUERY_CHARS} characters")
    return cleaned


def check_accession(accession: str) -> str:
    """A GEO series accession such as GSE48350, upper-cased; raises ValueError otherwise."""
    if not isinstance(accession, str):
        raise ValueError("accession must be a string")
    upper = accession.strip().upper()
    if not ACCESSION_RE.fullmatch(upper):
        raise ValueError("accession must look like GSE48350")
    return upper


def build_series_term(query: str) -> str:
    """Add the verified human and series filters to a free-text GEO query unless they are already there."""
    term = _check_query(query)
    lowered = term.lower()
    if "[organism]" not in lowered:
        term = f"({term}) AND {HUMAN_FILTER}"
    if "[entry type]" not in lowered:
        term = f"{term} AND {SERIES_FILTER}"
    return term


def _as_int(value: Any, default: int = 0) -> int:
    """An esummary field that may be an int or a numeric string."""
    try:
        return int(str(value).strip())
    except (TypeError, ValueError):
        return default


def _split_list(value: Any) -> list[str]:
    """A semicolon- or comma-separated esummary field as a list of trimmed strings."""
    if isinstance(value, list):
        return [str(item).strip() for item in value if str(item).strip()]
    if not isinstance(value, str):
        return []
    return [part.strip() for part in re.split(r"[;,]", value) if part.strip()]


def _summary_from_esummary(entry: dict[str, Any]) -> SeriesSummary | None:
    """Build a SeriesSummary from one `esummary` record; None when it is not a GSE."""
    accession = str(entry.get("accession") or "").strip().upper()
    if not ACCESSION_RE.fullmatch(accession):
        return None
    platforms = [f"GPL{part.lstrip('GPLgpl')}" for part in _split_list(entry.get("gpl"))]
    return SeriesSummary(
        accession=accession,
        title=str(entry.get("title") or ""),
        summary=str(entry.get("summary") or ""),
        taxon=str(entry.get("taxon") or ""),
        gdstype=str(entry.get("gdstype") or ""),
        n_samples=_as_int(entry.get("n_samples")),
        pmids=[str(pmid) for pmid in _split_list(entry.get("pubmedids"))],
        supp_types=_split_list(entry.get("suppfile")),
        platform_ids=platforms,
    )


def search_geo_series(
    http: GenomicsHTTPClient, query: str, *, max_results: int = 20, min_samples: int = 6
) -> list[SeriesSummary]:
    """Search GEO for human expression series matching `query`, keeping those with at least `min_samples` samples."""
    if not isinstance(max_results, int) or isinstance(max_results, bool) or not 1 <= max_results <= MAX_SEARCH_RESULTS:
        raise ValueError(f"max_results must be an int in 1..{MAX_SEARCH_RESULTS}")
    if not isinstance(min_samples, int) or isinstance(min_samples, bool) or min_samples < 0:
        raise ValueError("min_samples must be an int >= 0")
    term = build_series_term(query)
    # Ask for more than we need: small series are dropped below, and the filter is ours, not NCBI's.
    retmax = min(100, max_results * 3)
    search = http.get_json(ESEARCH_URL, {"db": "gds", "term": term, "retmode": "json", "retmax": retmax})
    uids = []
    if isinstance(search, dict):
        result = search.get("esearchresult")
        if isinstance(result, dict):
            uids = [str(uid) for uid in result.get("idlist") or [] if str(uid).isdigit()]
    if not uids:
        return []  # nothing matched this query: not a statement about the biology
    payload = http.get_json(ESUMMARY_URL, {"db": "gds", "id": ",".join(uids), "retmode": "json"})
    result = payload.get("result") if isinstance(payload, dict) else None
    if not isinstance(result, dict):
        raise ValueError("GEO esummary returned no result object")
    found: list[SeriesSummary] = []
    for uid in uids:
        entry = result.get(uid)
        if not isinstance(entry, dict):
            continue
        summary = _summary_from_esummary(entry)
        if summary is None or summary.n_samples < min_samples:
            continue
        found.append(summary)
        if len(found) >= max_results:
            break
    return found


def ncbi_counts_url(accession: str) -> str:
    """URL of the NCBI-generated raw counts matrix for a series (it exists only for some RNA-seq series)."""
    acc = check_accession(accession)
    return (
        f"{GEO_DOWNLOAD_URL}?type=rnaseq_counts&acc={acc}&format=file"
        f"&file={acc}_raw_counts_GRCh38.p13_NCBI.tsv.gz"
    )


def parse_soft(text: str) -> tuple[dict[str, list[str]], list[SampleRecord]]:
    """Parse GEO SOFT text into (series attributes, sample records); unnamed lines are kept verbatim.

    SOFT lines are `^ENTITY = value` (start of a block) and `!Key = value` (an attribute of that block).
    Keys repeat, so every attribute is collected as a list.
    """
    series: dict[str, list[str]] = {}
    samples: list[SampleRecord] = []
    current: dict[str, list[str]] | None = None
    current_gsm: str | None = None

    def flush() -> None:
        if current_gsm is not None and current is not None:
            samples.append(_sample_from_attributes(current_gsm, current))

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith("^"):
            entity, _, value = line[1:].partition("=")
            name = entity.strip().upper()
            value = value.strip()
            if name == "SAMPLE":
                flush()
                current_gsm = value.upper()
                current = {}
            elif name in ("SERIES", "PLATFORM", "DATABASE"):
                flush()
                current_gsm = None
                current = series if name == "SERIES" else {}
            else:
                flush()
                current_gsm = None
                current = {}
            continue
        if line.startswith("!") and current is not None:
            key, sep, value = line[1:].partition("=")
            if not sep:
                continue
            field = key.strip().lower()
            for prefix in ("sample_", "series_", "platform_"):
                if field.startswith(prefix):
                    field = field[len(prefix) :]
                    break
            current.setdefault(field, []).append(value.strip())
    flush()
    return series, samples


def _sample_from_attributes(gsm: str, attributes: dict[str, list[str]]) -> SampleRecord:
    """One SampleRecord from the attributes of a `^SAMPLE` block."""
    characteristics = [
        value
        for key, values in attributes.items()
        if key.startswith("characteristics")
        for value in values
    ]
    platforms = attributes.get("platform_id") or []
    raw = {key: " | ".join(values) for key, values in attributes.items()}
    return SampleRecord(
        gsm=gsm,
        title=(attributes.get("title") or [""])[0],
        characteristics=characteristics,
        platform_id=platforms[0] if platforms else None,
        raw=raw,
    )


def _normalise_field(name: str) -> str:
    """A characteristics key as a field name: lower case, spaces and punctuation collapsed to underscores."""
    cleaned = re.sub(r"[^a-z0-9]+", "_", name.strip().lower()).strip("_")
    return cleaned or "unnamed"


def sample_fields(sample: SampleRecord) -> dict[str, str]:
    """Field -> verbatim value for one sample, the vocabulary group rules may refer to.

    Characteristics of the form "key: value" become `key`; a line with no key (GSE7621's "Old Control")
    is kept under `characteristic_<n>` with the whole line as its value, because that is where the disease
    label sometimes lives. A repeated key becomes `key_2`, `key_3`, ... so every value stays verbatim.
    """
    fields: dict[str, str] = {}

    def put(name: str, value: str) -> None:
        if name not in fields:
            fields[name] = value
            return
        index = 2
        while f"{name}_{index}" in fields:
            index += 1
        fields[f"{name}_{index}"] = value

    for position, line in enumerate(sample.characteristics, start=1):
        key, sep, value = line.partition(":")
        if sep and key.strip() and len(key) <= 64:
            put(_normalise_field(key), value.strip())
        else:
            put(f"characteristic_{position}", line.strip())
    if sample.title:
        put("title", sample.title)
    source = sample.raw.get("source_name_ch1") or sample.raw.get("source_name")
    if source:
        put("source_name", source)
    if sample.platform_id:
        put("platform_id", sample.platform_id)
    return fields


def field_value_counts(samples: Sequence[SampleRecord]) -> dict[str, dict[str, int]]:
    """For every metadata field, how many samples carry each value (in first-seen order)."""
    counts: dict[str, dict[str, int]] = {}
    for sample in samples:
        for field, value in sample_fields(sample).items():
            counts.setdefault(field, {})
            counts[field][value] = counts[field].get(value, 0) + 1
    return counts


def grouping_fields(samples: Sequence[SampleRecord]) -> list[str]:
    """Fields that could label groups: at least two values, few enough to be a label, not one per sample."""
    counts = field_value_counts(samples)
    total = len(samples)
    chosen: list[str] = []
    for field, values in counts.items():
        distinct = len(values)
        if distinct < 2 or distinct > MAX_GROUPING_LEVELS:
            continue
        if total and distinct == total:  # one value per sample: an identifier, not a group
            continue
        chosen.append(field)
    return chosen


def value_combinations(samples: Sequence[SampleRecord]) -> list[dict[str, str]]:
    """Distinct combinations of the grouping fields, capped so a big series cannot flood the model."""
    fields = grouping_fields(samples)
    combos: list[dict[str, str]] = []
    seen: set[tuple[tuple[str, str], ...]] = set()
    for sample in samples:
        values = sample_fields(sample)
        combo = {field: values[field] for field in fields if field in values}
        key = tuple(sorted(combo.items()))
        if key in seen:
            continue
        seen.add(key)
        combos.append(combo)
        if len(combos) >= MAX_COMBINATIONS:
            break
    return combos


def _matches_hint(field: str, hints: Sequence[str]) -> bool:
    """True when a field name contains one of the hint substrings."""
    return any(hint in field for hint in hints)


def subject_field(samples: Sequence[SampleRecord]) -> str | None:
    """The field that identifies the donor, if the series has one."""
    for field in field_value_counts(samples):
        if _matches_hint(field, SUBJECT_FIELD_HINTS):
            return field
    return None


def _series_warnings(
    summary: SeriesSummary, samples: Sequence[SampleRecord], series: dict[str, list[str]]
) -> list[str]:
    """Dataset-level warnings: things a human must see before any group is proposed."""
    warnings: list[str] = []
    if not samples:
        warnings.append("no sample records were parsed from the GEO metadata")
    if samples and summary.n_samples and len(samples) != summary.n_samples:
        warnings.append(
            f"esummary lists {summary.n_samples} samples but {len(samples)} sample records were parsed"
        )
    platforms = sorted({sample.platform_id for sample in samples if sample.platform_id})
    if len(platforms) > 1:
        warnings.append(f"samples span several platforms: {', '.join(platforms)}")
    if samples and not any(sample.characteristics for sample in samples):
        warnings.append("no sample characteristics lines: group labels cannot be read from this metadata")
    haystack = " ".join(
        [summary.title.lower(), summary.summary.lower()]
        + [line.lower() for sample in samples for line in sample.characteristics]
        + [" ".join(values).lower() for values in series.values()]
    )
    hits = sorted({hint for hint in CELL_LINE_HINTS if hint in haystack})
    if hits:
        warnings.append(f"series mentions cell lines or cultured cells ({', '.join(hits)}): not primary tissue")
    if summary.taxon and "homo sapiens" not in summary.taxon.lower():
        warnings.append(f"taxon is {summary.taxon}: this project covers human biology only")
    counts = field_value_counts(samples)
    unnamed = [field for field in counts if field.startswith("characteristic_")]
    if unnamed:
        warnings.append(
            f"{len(unnamed)} characteristics line(s) have no field name and are kept verbatim: "
            f"{', '.join(sorted(unnamed)[:5])}"
        )
    subject = subject_field(samples)
    if subject:
        repeated = sum(1 for value, count in counts.get(subject, {}).items() if count > 1)
        if repeated:
            warnings.append(
                f"{repeated} value(s) of '{subject}' appear on more than one sample: repeated measures per donor"
            )
    warnings.extend(code_field_warnings(counts))
    for label, hints in (
        ("RIN", RIN_FIELD_HINTS),
        ("PMI", PMI_FIELD_HINTS),
        ("age", AGE_FIELD_HINTS),
        ("sex", SEX_FIELD_HINTS),
    ):
        if samples and not any(_matches_hint(field, hints) for field in counts):
            warnings.append(f"{label} is not reported in the sample metadata (not imputed)")
    return warnings


def code_field_warnings(counts: dict[str, dict[str, int]]) -> list[str]:
    """Warn about fields whose every value is an undocumented code (GSE48350's "individual: 12, AA")."""
    warnings: list[str] = []
    for field, values in counts.items():
        if _matches_hint(field, SEX_FIELD_HINTS) or _matches_hint(field, BATCH_FIELD_HINTS):
            continue  # "M"/"F" and "GPL570" look like codes but are documented by the field name
        if _matches_hint(field, SUBJECT_FIELD_HINTS) and not any("," in value for value in values):
            continue  # plain donor ids are expected; a compound code such as "12, AA" is not
        if len(values) < 2:
            continue  # one value for the whole series is a constant, not an unexplained code
        codes = [value for value in values if _CODE_VALUE_RE.fullmatch(value.strip())]
        if codes and len(codes) == len(values):
            warnings.append(
                f"field '{field}' holds undocumented codes with no legend ({', '.join(sorted(codes)[:5])})"
            )
    return warnings


def inspect_geo_series(http: GenomicsHTTPClient, accession: str, cache_dir: Path) -> SeriesDetail:
    """Fetch and parse one series' metadata: samples, distinct value combinations, warnings, counts availability.

    The raw metadata bytes are written to `cache_dir` and hashed into `SeriesDetail.data_hash`, so a later
    statistics run can prove it is looking at the same metadata a human confirmed.
    """
    acc = check_accession(accession)
    directory = Path(cache_dir)
    text = http.get_text(
        GEO_ACC_URL, {"acc": acc, "targ": "all", "view": "brief", "form": "text"}, accept="text/plain"
    )
    raw_bytes = text.encode("utf-8")
    data_hash = sha256_hex(raw_bytes)
    try:
        directory.mkdir(parents=True, exist_ok=True)
        (directory / f"{acc}.soft.txt").write_bytes(raw_bytes)
    except OSError as exc:
        logger.warning("could not store %s metadata on disk (%s)", acc, type(exc).__name__)
    series, samples = parse_soft(text)
    by_gsm: dict[str, SampleRecord] = {}
    for sample in samples:  # de-duplicate by GSM (research: identity guard)
        by_gsm.setdefault(sample.gsm, sample)
    samples = list(by_gsm.values())
    summary = _summary_from_series_block(acc, series, len(samples))
    warnings = _series_warnings(summary, samples, series)
    has_counts, counts_warning = _ncbi_counts_available(http, acc)
    if counts_warning:
        warnings.append(counts_warning)
    return SeriesDetail(
        summary=summary,
        samples=samples,
        value_combinations=value_combinations(samples),
        has_ncbi_counts=has_counts,
        warnings=warnings,
        data_hash=data_hash,
    )


def _summary_from_series_block(acc: str, series: dict[str, list[str]], n_samples: int) -> SeriesSummary:
    """A SeriesSummary built from the SOFT series block (the text view, not esummary)."""
    def first(field: str) -> str:
        values = series.get(field) or []
        return values[0] if values else ""

    taxids = series.get("sample_taxid") or series.get("platform_taxid") or []
    return SeriesSummary(
        accession=acc,
        title=first("title"),
        summary=" ".join(series.get("summary") or []),
        taxon=_taxon_label(taxids),
        gdstype=" ".join(series.get("type") or []),
        n_samples=len(series.get("sample_id") or []) or n_samples,
        pmids=[pmid for pmid in series.get("pubmed_id") or [] if pmid.isdigit()],
        supp_types=[],
        platform_ids=[p.upper() for p in series.get("platform_id") or []],
    )


def _taxon_label(taxids: Sequence[str]) -> str:
    """The SOFT series block gives NCBI taxon IDs, not names: 9606 is human."""
    names = []
    for taxid in taxids:
        cleaned = taxid.strip()
        if not cleaned:
            continue
        names.append("Homo sapiens (9606)" if cleaned == "9606" else f"taxid {cleaned}")
    seen: list[str] = []
    for name in names:
        if name not in seen:
            seen.append(name)
    return "; ".join(seen)


def _ncbi_counts_available(http: GenomicsHTTPClient, accession: str) -> tuple[bool, str | None]:
    """Whether NCBI publishes a uniform counts matrix for this series; a failed check warns instead of lying."""
    try:
        return http.exists(ncbi_counts_url(accession)), None
    except Exception as exc:  # a failed check must not be read as "no counts exist"
        logger.info("could not check NCBI counts for %s (%s)", accession, type(exc).__name__)
        return False, "could not check whether NCBI-generated counts exist for this series"
