"""Age bands parsed from CELLxGENE development_stage, and donors with mixed labels (contract 15.12, agent 9 fixes).

Pinned: each HsapDv form maps to the band holding its whole age range ("N-year-old stage", "N year-old and over
stage", "N-M year-old stage", "<ordinal> decade stage", each with an optional "human"); a stage that cannot be read
or that spans two bands stays blank (never imputed) and is reported in the notes; the banding note is always there;
the age band is used as a covariate when 2-5 bands are present; a donor whose labels are mixed anywhere in the
file is left out of a cell type's pseudobulk even when its cells of that type all carry one label.

Synthetic H5AD files in tmp_path; no network.
"""
from __future__ import annotations

from typing import Any

import pytest

from bioagents.config import Settings
from bioagents.singlecell.pseudobulk import (
    AGE_BAND_NOTE,
    AGE_BANDS,
    COVARIATE_FIELDS,
    age_band,
    pseudobulk_counts,
    pseudobulk_de,
)
from tests.singlecell.harness import ScEnv
from tests.singlecell.helpers import APOE_ENSEMBL, DATASET_ID, VERSION_ID, cxg_record
from tests.singlecell.pb_helpers import Donor, standard_donors, write_donor_file

MG, AS = "microglial cell", "astrocyte"
DS = "ds-version-1"
BAND = {i + 1: label for i, (_, _, label) in enumerate(AGE_BANDS)}
AGE_KEY = COVARIATE_FIELDS["development_stage"]


def test_the_bands_and_the_covariate_name_are_as_documented():
    assert [label for _, _, label in AGE_BANDS] == [
        "age band 1: under 60", "age band 2: 60-69", "age band 3: 70-79", "age band 4: 80 and over"]
    assert AGE_KEY == "age band (development_stage)"


@pytest.mark.parametrize(
    ("stage", "band"),
    [
        ("80-year-old stage", 4),
        ("80 year-old stage", 4),
        ("95-year-old stage", 4),
        ("80 year-old and over stage", 4),
        ("80-year-old and over stage", 4),
        ("85 year-old and over human stage", 4),
        ("79-year-old stage", 3),
        ("70-year-old stage", 3),
        ("69-year-old stage", 2),
        ("60-year-old stage", 2),
        ("59-year-old stage", 1),
        ("25-year-old human stage", 1),
        ("60-69 year-old stage", 2),
        ("70-79-year-old stage", 3),
        ("71 - 75 year-old human stage", 3),
        ("seventh decade stage", 2),
        ("eighth decade human stage", 3),
        ("ninth decade stage", 4),
        ("tenth decade stage", 4),
        ("sixth decade stage", 1),
        ("first decade stage", 1),
        ("  80-year-old   stage ", 4),  # spacing does not matter
        ("80-Year-Old Stage", 4),
    ],
)
def test_each_parsed_development_stage_form_maps_to_its_band(stage, band):
    assert age_band(stage) == BAND[band]


@pytest.mark.parametrize(
    "stage",
    [
        "unknown",
        "",
        "adult stage",
        "human adult stage",
        "late adult stage",
        "55-65 year-old stage",  # spans bands 1 and 2
        "65-75 year-old stage",  # spans bands 2 and 3
        "75 year-old and over stage",  # open range starting below the top band
        "69-60 year-old stage",  # reversed range
        "80-year-old",  # no "stage"
        "eleventh decade stage",
        "80-month-old stage",
    ],
)
def test_unreadable_or_band_spanning_stages_stay_blank(stage):
    assert age_band(stage) == ""


def test_age_band_of_a_non_string_is_blank():
    assert age_band(None) == ""  # type: ignore[arg-type]


# --------------------------------------------------------------------------- through pseudobulk_counts


def counts_for(path, cell_type: str = MG, settings: Settings | None = None):
    return pseudobulk_counts(path, cell_type=cell_type, dataset_id=DS, settings=settings or Settings())


def with_stages(stages: list[str]) -> list[Donor]:
    donors = standard_donors(3, 3, cells={MG: 12})
    return [Donor(d.donor_id, d.disease, d.cells, sex=d.sex, stage=stage) for d, stage in zip(donors, stages)]


def test_banded_covariates_and_the_banding_note(tmp_path):
    stages = ["65-year-old stage", "seventh decade stage", "75-year-old stage",
              "80 year-old and over stage", "81-year-old stage", "50-year-old human stage"]
    pb = counts_for(write_donor_file(tmp_path / "f.h5ad", with_stages(stages)))
    age = pb.covariates[AGE_KEY]
    assert [age[d] for d in ("C00", "C01", "C02", "N00", "N01", "N02")] == [
        BAND[2], BAND[2], BAND[3], BAND[4], BAND[4], BAND[1]]
    assert AGE_BAND_NOTE in pb.notes
    assert not any("gave no age band" in n for n in pb.notes)
    assert "age (development_stage)" not in pb.covariates  # the raw-stage covariate is gone


def test_unknown_and_band_spanning_stages_stay_blank_and_are_reported(tmp_path):
    stages = ["unknown", "55-65 year-old stage", "75-year-old stage",
              "80-year-old stage", "81-year-old stage", "62-year-old stage"]
    pb = counts_for(write_donor_file(tmp_path / "f.h5ad", with_stages(stages)))
    age = pb.covariates[AGE_KEY]
    assert age["C00"] == "" and age["C01"] == ""
    assert age["C02"] == BAND[3] and age["N02"] == BAND[2]
    assert AGE_BAND_NOTE in pb.notes
    blank_note = next(n for n in pb.notes if "gave no age band" in n)
    assert "2 donor(s)" in blank_note and "never imputed" in blank_note
    assert "'unknown'" in blank_note and "'55-65 year-old stage'" in blank_note


def _age_used(covariates_used: list[str]) -> bool:
    # genomics.stats names design columns formula-safely: "age band (development_stage)" -> "cov_age_band_...".
    return any(name.startswith("cov_age_band") for name in covariates_used)


def test_the_age_band_is_a_covariate_when_two_to_five_bands_are_present(tmp_path):
    donors = standard_donors(6, 6, cells={MG: 20})
    # Bands 2, 3 and 4, each on two case and two control donors (genomics.stats needs <= n/3 levels, both groups).
    stages = [f"{age}-year-old stage" for age in (65, 66, 75, 76, 82, 83, 67, 68, 77, 78, 84, 85)]
    donors = [Donor(d.donor_id, d.disease, d.cells, sex=d.sex, stage=s) for d, s in zip(donors, stages)]
    pb = counts_for(write_donor_file(tmp_path / "f.h5ad", donors, seed=5))
    assert len(set(pb.covariates[AGE_KEY].values())) == 3
    de, _ = pseudobulk_de(pb, case_label="dementia", control_label="normal", genes=[APOE_ENSEMBL],
                          settings=Settings())
    assert _age_used(de.covariates_used), (de.covariates_used, de.covariates_skipped)
    assert not any(skip.startswith(AGE_KEY) for skip in de.covariates_skipped), de.covariates_skipped


def test_a_single_band_is_not_a_usable_covariate(tmp_path):
    donors = standard_donors(4, 4, cells={MG: 20})
    donors = [Donor(d.donor_id, d.disease, d.cells, sex=d.sex, stage="80 year-old and over stage") for d in donors]
    pb = counts_for(write_donor_file(tmp_path / "f.h5ad", donors, seed=5))
    de, _ = pseudobulk_de(pb, case_label="dementia", control_label="normal", genes=[APOE_ENSEMBL],
                          settings=Settings())
    assert not _age_used(de.covariates_used)
    assert any(skip.startswith(AGE_KEY) and "one value" in skip for skip in de.covariates_skipped)


# --------------------------------------------------------------------------- mixed labels over the whole donor


def test_a_donor_mixed_only_outside_the_tested_cell_type_is_still_excluded(tmp_path):
    donors = standard_donors(3, 3, cells={MG: 12, AS: 6})
    # All 12 microglia say "dementia"; the 6 astrocytes say "normal": mixed over the donor, not within microglia.
    donors.append(Donor("MIXED", "dementia", {MG: 12, AS: 6}, cell_diseases=["dementia"] * 12 + ["normal"] * 6))
    pb = counts_for(write_donor_file(tmp_path / "f.h5ad", donors))
    assert "MIXED" in pb.excluded_mixed_labels
    assert "MIXED" not in pb.frame.columns and "MIXED" not in pb.donor_disease


def test_a_donor_with_one_label_throughout_is_kept(tmp_path):
    donors = standard_donors(3, 3, cells={MG: 12, AS: 6})
    donors.append(Donor("SAME", "dementia", {MG: 12, AS: 6}))
    pb = counts_for(write_donor_file(tmp_path / "f.h5ad", donors))
    assert "SAME" in pb.frame.columns and pb.excluded_mixed_labels == []


def test_a_mixed_donor_with_no_cells_of_the_tested_type_is_not_listed_for_it(tmp_path):
    donors = standard_donors(3, 3, cells={MG: 12, AS: 6})
    donors.append(Donor("ASONLY", "dementia", {AS: 6}, cell_diseases=["dementia"] * 3 + ["normal"] * 3))
    pb = counts_for(write_donor_file(tmp_path / "f.h5ad", donors))
    assert "ASONLY" not in pb.excluded_mixed_labels  # it never had microglia, so it was not "left out" of them


# --------------------------------------------------------------------------- through the sc_pseudobulk_de tool


def test_the_tool_reports_blank_age_stages_in_pseudobulk_notes(tmp_path):
    donors = standard_donors(4, 4, cells={MG: 20, AS: 8})
    stages = ["unknown", "65-year-old stage", "75-year-old stage", "82-year-old stage",
              "66-year-old stage", "76-year-old stage", "81-year-old stage", "55-65 year-old stage"]
    donors = [Donor(d.donor_id, d.disease, d.cells, sex=d.sex, stage=s) for d, s in zip(donors, stages)]
    body = write_donor_file(tmp_path / "src" / "f.h5ad", donors).read_bytes()
    env = ScEnv(tmp_path / "env", records=[cxg_record(filesize=len(body), primary_cell_count=100)],
                files={VERSION_ID: body})
    try:
        _, loaded = env.run_json("load_sc_dataset", {"dataset_id": DATASET_ID, "genes": ["APOE"]})
        assert loaded["status"] == "ok", loaded
        _, out = env.run_json("sc_pseudobulk_de", {"handle_id": loaded["handle_id"], "cell_type": MG,
                                                   "case_label": "dementia", "control_label": "normal",
                                                   "genes": []})
    finally:
        env.close()
    assert out["status"] == "ok", out.get("reasons")
    notes: list[Any] = out["pseudobulk"]["notes"]
    assert AGE_BAND_NOTE in notes
    blank = next(n for n in notes if "gave no age band" in n)
    assert "2 donor(s)" in blank and "'unknown'" in blank
