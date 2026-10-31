"""Case/control group proposals: pure code that blocks rather than guesses (contract 13.1).

This is the safety-critical part of agent 5. The model may suggest which metadata values it thinks label
cases and controls; everything here is deterministic code, and nothing here can confirm a proposal:

* `propose_groups` only ever returns `status="proposed"`.
* `confirm_proposal` is for a human-facing caller (the UI/CLI). No model-callable tool exposes it, and
  piece 13.2's statistics tools must refuse a proposal that is not `confirmed` or whose hashes have moved.

Guard thresholds come from `research/02-genomics-mrna-singlecell.md` (they are the project's proposals,
not published standards): a hard floor of 3 samples per group, "exploratory, underpowered" below 6,
Cramer's V >= 0.8 with a batch field blocks and >= 0.5 warns, repeated donor measurements are refused in
v1, and missing RIN/PMI/age/sex is reported but never imputed.
"""
from __future__ import annotations

import hashlib
import json
import logging
import math
from collections.abc import Sequence
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, Field, field_validator

from bioagents.genomics.geo import (
    AGE_FIELD_HINTS,
    BATCH_FIELD_HINTS,
    CELL_LINE_HINTS,
    PMI_FIELD_HINTS,
    RIN_FIELD_HINTS,
    SEX_FIELD_HINTS,
    SeriesDetail,
    SampleRecord,
    code_field_warnings,
    field_value_counts,
    REGION_FIELD_HINTS,
    SUBJECT_FIELD_HINTS,
    sample_fields,
)

logger = logging.getLogger(__name__)

MIN_SAMPLES_PER_GROUP = 3  # hard floor: below this nothing may be computed at all
UNDERPOWERED_BELOW = 6  # 3..5 per group is "exploratory, underpowered" (Schurch et al., PMID 27022035)
COLLINEARITY_BLOCK_V = 0.8
COLLINEARITY_WARN_V = 0.5
MAX_EVIDENCE_WORDS = 40  # the project's quote limit
MAX_EVIDENCE_STRINGS = 12
MAX_EQUALS_VALUES = 50


class GroupRule(BaseModel):
    """"Samples whose `field` equals one of `equals` are the `label` group" - exact, verbatim matching."""

    label: str = Field(min_length=1, max_length=64)
    field: str = Field(min_length=1, max_length=128)
    equals: list[str] = Field(min_length=1, max_length=MAX_EQUALS_VALUES)

    @field_validator("label", "field")
    @classmethod
    def _not_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("must not be blank")
        return value

    @field_validator("equals")
    @classmethod
    def _values_usable(cls, values: list[str]) -> list[str]:
        for value in values:
            if not isinstance(value, str) or not value.strip():
                raise ValueError("every value must be a non-empty string")
            if len(value) > 500:
                raise ValueError("a metadata value of more than 500 characters is not a group label")
        return values


class GroupProposal(BaseModel):
    """A proposed case/control split, with everything a human needs to confirm or refuse it."""

    proposal_id: str
    accession: str
    case: GroupRule
    control: GroupRule
    covariates: list[str] = []
    status: Literal["proposed", "confirmed", "rejected"] = "proposed"
    proposal_hash: str
    data_hash: str
    sample_counts: dict[str, int]
    blocks: list[str]
    warnings: list[str]
    evidence: list[str]
    # Added beyond the contract's field list (reported as a deviation): who confirmed the proposal, so the
    # audit trail survives. Only `confirm_proposal` sets it.
    confirmed_by: str | None = None

    def usable(self) -> bool:
        """True only for a confirmed proposal with no blocks: the one state statistics may run on."""
        return self.status == "confirmed" and not self.blocks


def _canonical(value: Any) -> str:
    """Stable JSON for hashing: sorted keys, no insignificant whitespace."""
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def metadata_hash(detail: SeriesDetail) -> str:
    """Hash of the metadata a proposal was built from: the metadata file bytes when known.

    `inspect_geo_series` records the SHA-256 of the downloaded metadata bytes in `SeriesDetail.data_hash`.
    For a detail built by other means (a test fixture) the samples are hashed canonically instead, so the
    value is still stable and still changes when the metadata changes.
    """
    if detail.data_hash:
        return detail.data_hash
    samples = [
        {"gsm": sample.gsm, "title": sample.title, "characteristics": sample.characteristics, "raw": sample.raw}
        for sample in detail.samples
    ]
    return _sha256(_canonical({"accession": detail.summary.accession, "samples": samples}))


def clip_words(text: str, max_words: int = MAX_EVIDENCE_WORDS) -> str:
    """The first `max_words` whitespace-separated words of a metadata string, verbatim."""
    words = text.split()
    return " ".join(words[:max_words])


def cramers_v(labels: Sequence[str], values: Sequence[str]) -> float:
    """Cramer's V between two categorical vectors of the same length; 0.0 when either has one level."""
    if len(labels) != len(values):
        raise ValueError("labels and values must have the same length")
    row_levels = sorted(set(labels))
    col_levels = sorted(set(values))
    n = len(labels)
    if n == 0 or len(row_levels) < 2 or len(col_levels) < 2:
        return 0.0
    row_index = {level: i for i, level in enumerate(row_levels)}
    col_index = {level: i for i, level in enumerate(col_levels)}
    table = np.zeros((len(row_levels), len(col_levels)), dtype=float)
    for label, value in zip(labels, values, strict=True):
        table[row_index[label], col_index[value]] += 1.0
    expected = np.outer(table.sum(axis=1), table.sum(axis=0)) / n
    with np.errstate(divide="ignore", invalid="ignore"):
        terms = np.where(expected > 0, (table - expected) ** 2 / expected, 0.0)
    chi2 = float(terms.sum())
    denominator = n * min(len(row_levels) - 1, len(col_levels) - 1)
    if denominator <= 0:
        return 0.0
    return float(min(1.0, math.sqrt(chi2 / denominator)))


def _matching(samples: Sequence[SampleRecord], rule: GroupRule) -> list[SampleRecord]:
    """Samples whose metadata has `rule.field` exactly equal to one of `rule.equals` (verbatim, case-sensitive)."""
    wanted = set(rule.equals)
    return [sample for sample in samples if sample_fields(sample).get(rule.field) in wanted]


_MAX_LISTED_VALUES = 5  # values quoted in a block message; the rest are counted


def _missing_values(counts: dict[str, dict[str, int]], rule: GroupRule) -> list[str]:
    """Requested values that do not appear verbatim under that field anywhere in the metadata."""
    present = counts.get(rule.field, {})
    return [value for value in rule.equals if value not in present]


def _field_values(samples: Sequence[SampleRecord], field: str) -> list[str]:
    """One field's value per sample, with "" for a sample that does not report it."""
    return [sample_fields(sample).get(field, "") for sample in samples]


def _candidate_batch_fields(samples: Sequence[SampleRecord], covariates: Sequence[str]) -> list[str]:
    """Fields that could confound a comparison: platform, batch, dates, plus any requested covariate."""
    fields = [field for field in field_value_counts(samples) if any(hint in field for hint in BATCH_FIELD_HINTS)]
    for covariate in covariates:
        if covariate not in fields:
            fields.append(covariate)
    return fields


def _collinearity_testable(samples: Sequence[SampleRecord], field: str) -> Literal["yes", "constant", "too_many"]:
    """Whether Cramer's V between the groups and this field would mean anything.

    A field with one value cannot confound anything. A continuous or identifier-like field (age, PMI,
    donor id) has nearly one value per sample, where Cramer's V is always ~1 and would block every
    comparison, so it is reported for human judgement instead of tested.
    """
    distinct = len({sample_fields(sample).get(field, "") for sample in samples})
    if distinct < 2:
        return "constant"
    if distinct > max(2, len(samples) // 2):
        return "too_many"
    return "yes"


def _evidence_strings(samples: Sequence[SampleRecord], rule: GroupRule) -> list[str]:
    """Verbatim metadata lines that show why those samples matched, each at most 40 words.

    The strings are the metadata text itself (whitespace collapsed, cut at 40 words), with nothing added,
    so a reader can find them in the series record.
    """
    out: list[str] = []
    wanted = set(rule.equals)
    for sample in samples[:MAX_EVIDENCE_STRINGS]:
        lines = [line for line in sample.characteristics if any(value in line for value in wanted)]
        if not lines and sample_fields(sample).get(rule.field) in wanted:
            lines = [sample_fields(sample)[rule.field]]
        for line in lines:
            clipped = clip_words(line)
            if clipped and clipped not in out:
                out.append(clipped)
    return out[:MAX_EVIDENCE_STRINGS]


def subject_fields(samples: Sequence[SampleRecord]) -> list[str]:
    """Every field that could identify the donor, not just the first one.

    One field is not enough: a series can carry both a per-sample identifier that happens to match a hint
    (`individual_slide_barcode`) and the real donor field (`donor`). Picking only the first would test the
    identifier, find no repeats, and let a repeated donor through. Each candidate is checked instead.
    """
    return [field for field in field_value_counts(samples) if _matches_subject_hint(field)]


def _matches_subject_hint(field: str) -> bool:
    return any(hint in field for hint in SUBJECT_FIELD_HINTS)


def _repeated_donor_blocks(
    selected: Sequence[SampleRecord], subject: str | None, group_of: dict[str, str]
) -> list[str]:
    """Block when one donor contributes several selected samples and the selection is not one region."""
    blocks: list[str] = []
    if subject is None:
        return blocks
    by_subject: dict[str, list[SampleRecord]] = {}
    for sample in selected:
        value = sample_fields(sample).get(subject, "")
        if value:
            by_subject.setdefault(value, []).append(sample)
    repeated = {value: group for value, group in by_subject.items() if len(group) > 1}
    if not repeated:
        return blocks
    region_fields = [field for field in field_value_counts(selected) if any(h in field for h in REGION_FIELD_HINTS)]
    multi_region = [
        field for field in region_fields if len({sample_fields(s).get(field, "") for s in selected}) > 1
    ]
    example = sorted(repeated)[:3]
    if multi_region:
        blocks.append(
            f"{len(repeated)} donor(s) contribute several selected samples across different values of "
            f"{', '.join(sorted(multi_region))} (e.g. {subject} = {', '.join(example)}): repeated measures. "
            "Restrict the selection to one region, or wait for a mixed model (not available in v1)."
        )
    else:
        blocks.append(
            f"{len(repeated)} donor(s) appear on several selected samples (e.g. {subject} = "
            f"{', '.join(example)}): replicates are not independent samples."
        )
    both = sorted(
        value
        for value, group in by_subject.items()
        if len({group_of[sample.gsm] for sample in group}) > 1
    )
    if both:
        blocks.append(f"the same subject appears in both groups: {subject} = {', '.join(both[:5])}")
    return blocks


def propose_groups(
    detail: SeriesDetail, case: GroupRule, control: GroupRule, covariates: Sequence[str] = ()
) -> GroupProposal:
    """Match the two rules against the series metadata and report blocks, warnings and verbatim evidence.

    Pure code: no LLM, no network. The returned proposal is always `status="proposed"` - statistics may run
    only after a human confirms it with `confirm_proposal`.
    """
    if not isinstance(detail, SeriesDetail):
        raise ValueError("detail must be a SeriesDetail from inspect_geo_series")
    covariate_list = [c.strip() for c in covariates if isinstance(c, str) and c.strip()]
    samples = detail.samples
    counts = field_value_counts(samples)
    blocks: list[str] = []
    warnings: list[str] = []

    if case.label == control.label:
        blocks.append("case and control have the same label; they must be distinguishable")
    for role, rule in (("case", case), ("control", control)):
        if rule.field not in counts:
            blocks.append(
                f"the {role} field {rule.field!r} is not in this series' metadata "
                f"(fields present: {', '.join(sorted(counts)[:15])})"
            )
            continue
        missing = _missing_values(counts, rule)
        if missing:
            # Name the first few verbatim and count the rest: 50 long values would make this one block larger
            # than a tool result may be, and a block that cannot be shown is a block that cannot be acted on.
            shown = ", ".join(repr(value) for value in missing[:_MAX_LISTED_VALUES])
            extra = len(missing) - _MAX_LISTED_VALUES
            more = f" and {extra} further value(s)" if extra > 0 else ""
            blocks.append(
                f"the {role} value(s) {shown}{more} do not appear verbatim "
                f"under {rule.field!r} in this metadata"
            )
    for covariate in covariate_list:
        if covariate not in counts:
            blocks.append(f"covariate field {covariate!r} is not in this series' metadata")

    case_samples = _matching(samples, case)
    control_samples = _matching(samples, control)
    case_gsms = [sample.gsm for sample in case_samples]
    control_gsms = [sample.gsm for sample in control_samples]
    overlap = sorted(set(case_gsms) & set(control_gsms))
    if overlap:
        blocks.append(f"{len(overlap)} sample(s) match both groups: {', '.join(overlap[:5])}")
    for role, group in (("case", case_samples), ("control", control_samples)):
        if len(group) < MIN_SAMPLES_PER_GROUP:
            blocks.append(
                f"the {role} group has {len(group)} sample(s); at least {MIN_SAMPLES_PER_GROUP} are required"
            )
        elif len(group) < UNDERPOWERED_BELOW:
            warnings.append(f"the {role} group has {len(group)} samples: exploratory, underpowered")

    selected = case_samples + [s for s in control_samples if s.gsm not in set(case_gsms)]
    group_of = {sample.gsm: case.label for sample in case_samples}
    for sample in control_samples:
        group_of.setdefault(sample.gsm, control.label)
    for gsm in overlap:
        group_of[gsm] = f"{case.label}+{control.label}"

    platforms = sorted({sample.platform_id for sample in selected if sample.platform_id})
    if len(platforms) > 1:
        blocks.append(f"the selected samples mix platforms ({', '.join(platforms)}): not comparable as one set")

    subjects = subject_fields(samples)
    for subject in subjects:
        blocks.extend(_repeated_donor_blocks(selected, subject, group_of))
    if not subjects:
        warnings.append("no subject/donor field was found, so repeated donors cannot be ruled out")

    labels = [group_of[sample.gsm] for sample in selected]
    for field in _candidate_batch_fields(selected, covariate_list):
        values = _field_values(selected, field)
        if not any(values):
            continue
        if "" in values:
            warnings.append(
                f"{values.count('')} selected sample(s) do not report {field!r}; values are never imputed"
            )
        testable = _collinearity_testable(selected, field)
        if testable == "constant":
            continue  # one value for every selected sample: it cannot confound the comparison
        if testable == "too_many":
            warnings.append(
                f"{field!r} has nearly one value per sample (continuous or an identifier), so confounding "
                "with the groups was not tested here and must be judged by a human"
            )
            continue
        v = cramers_v(labels, values)
        if v >= COLLINEARITY_BLOCK_V:
            blocks.append(
                f"group assignment is collinear with {field!r} (Cramer's V = {v:.2f}): the comparison would "
                "measure that field, not the disease"
            )
        elif v >= COLLINEARITY_WARN_V:
            warnings.append(f"group assignment is partly confounded with {field!r} (Cramer's V = {v:.2f})")

    warnings.extend(_quality_warnings(selected, detail))
    warnings.extend(code_field_warnings(field_value_counts(selected)))
    warnings.extend(f"series: {warning}" for warning in detail.warnings)

    data_hash = metadata_hash(detail)
    proposal_hash = _sha256(
        _canonical(
            {
                "accession": detail.summary.accession,
                "case": case.model_dump(),
                "control": control.model_dump(),
                "covariates": covariate_list,
                "case_samples": sorted(case_gsms),
                "control_samples": sorted(control_gsms),
                "data_hash": data_hash,
            }
        )
    )
    return GroupProposal(
        proposal_id=f"{detail.summary.accession}-{proposal_hash[:16]}",
        accession=detail.summary.accession,
        case=case,
        control=control,
        covariates=covariate_list,
        status="proposed",  # never anything else from this function
        proposal_hash=proposal_hash,
        data_hash=data_hash,
        sample_counts={
            "case": len(case_gsms),
            "control": len(control_gsms),
            "overlap": len(overlap),
            "selected": len(selected),
            "series_samples": len(samples),
        },
        blocks=_dedupe(blocks),
        warnings=_dedupe(warnings),
        evidence=_dedupe(_evidence_strings(case_samples, case) + _evidence_strings(control_samples, control)),
    )


def _quality_warnings(selected: Sequence[SampleRecord], detail: SeriesDetail) -> list[str]:
    """Missing covariates and culture-model flags for the selected samples."""
    warnings: list[str] = []
    fields = field_value_counts(selected)
    for label, hints in (
        ("RIN", RIN_FIELD_HINTS),
        ("PMI", PMI_FIELD_HINTS),
        ("age", AGE_FIELD_HINTS),
        ("sex", SEX_FIELD_HINTS),
    ):
        if not any(any(hint in field for hint in hints) for field in fields):
            warnings.append(f"{label} is missing from the selected samples (reported, never imputed)")
    haystack = " ".join(
        [detail.summary.title.lower(), detail.summary.summary.lower()]
        + [line.lower() for sample in selected for line in sample.characteristics]
    )
    hits = sorted({hint for hint in CELL_LINE_HINTS if hint in haystack})
    if hits:
        warnings.append(
            f"cell line or cultured material mentioned ({', '.join(hits)}): results would not describe "
            "primary human tissue"
        )
    return warnings


def _dedupe(items: Sequence[str]) -> list[str]:
    """The items in order, without repeats."""
    seen: list[str] = []
    for item in items:
        if item not in seen:
            seen.append(item)
    return seen


def confirm_proposal(proposal: GroupProposal, *, confirmed_by: str) -> GroupProposal:
    """Mark a proposal confirmed. HUMAN-FACING ONLY: no model-callable tool may ever call this.

    Raises ValueError if the proposal has blocks, is not in `proposed` status, or has no confirming person.
    """
    if not isinstance(proposal, GroupProposal):
        raise ValueError("confirm_proposal needs a GroupProposal")
    who = confirmed_by.strip() if isinstance(confirmed_by, str) else ""
    if not who:
        raise ValueError("confirmed_by must name the person confirming the proposal")
    if proposal.status != "proposed":
        raise ValueError(f"only a proposed group split can be confirmed (status is {proposal.status!r})")
    if proposal.blocks:
        raise ValueError(f"this proposal is blocked and cannot be confirmed: {proposal.blocks[0]}")
    logger.info("group proposal %s confirmed", proposal.proposal_id)
    return proposal.model_copy(update={"status": "confirmed", "confirmed_by": who})


def reasons_not_usable(proposal: GroupProposal, detail: SeriesDetail) -> list[str]:
    """Why statistics must not run on this proposal (piece 13.2 refuses on any reason returned here)."""
    reasons: list[str] = []
    if proposal.status != "confirmed":
        reasons.append(f"the group split is {proposal.status}, not confirmed by a human")
    if proposal.blocks:
        reasons.append("the group split still has blocking problems")
    if proposal.accession != detail.summary.accession:
        reasons.append("the proposal was made for a different series")
    if proposal.data_hash != metadata_hash(detail):
        reasons.append("the series metadata changed since the split was confirmed (data_hash mismatch)")
    rebuilt = propose_groups(detail, proposal.case, proposal.control, proposal.covariates)
    if rebuilt.proposal_hash != proposal.proposal_hash:
        reasons.append("the rules no longer select the same samples (proposal_hash mismatch)")
    # Re-derived from the metadata, because `proposal_hash` covers the rules and the sample ids but not the
    # blocks: a proposal whose `blocks` were dropped on the way here must not become usable.
    if rebuilt.blocks and not proposal.blocks:
        reasons.append(f"the metadata blocks this split: {rebuilt.blocks[0]}")
    return reasons
