"""Standardisation and descriptors, computed with the real RDKit (contract 16.2, 16.9).

RDKit is local, deterministic computation, so it runs for real here: a mocked RDKit would test nothing.

The attacks: getting an unparseable or atom-less SMILES to come back as a molecule, getting a salt
standardised without the dropped counter-ion being reported, and getting the hydrogen-bond counts confused
with ChEMBL's own (aspirin: ours 4 acceptors, ChEMBL's 3), which contract 16.9 forbids merging.
"""
from __future__ import annotations

import pytest

from bioagents.compounds.properties import (
    COMMERCIAL_USE_OK,
    DECIMALS,
    DEFINITIONS,
    LICENCE,
    MAX_SMILES_CHARS,
    PREDICTION_TIER,
    Descriptors,
    InvalidSmilesError,
    check_smiles_text,
    descriptors,
    descriptors_of,
    standardise,
    standardise_smiles,
)
from tests.compounds.helpers import ASPIRIN_INCHIKEY, ASPIRIN_SMILES

AMMONIA_INCHIKEY = "QGZKDVFQNNGYKY-UHFFFAOYSA-N"
ASPIRIN_ANOTHER_WAY = "OC(=O)c1ccccc1OC(C)=O"
SODIUM_ASPIRIN = "CC(=O)Oc1ccccc1C(=O)[O-].[Na+]"


# ----------------------------------------------------------------------------- the live-verified numbers


def test_aspirins_descriptors_match_the_values_the_contract_verified():
    computed = descriptors(ASPIRIN_SMILES)

    assert computed.inchikey == ASPIRIN_INCHIKEY
    assert computed.mw == pytest.approx(180.16, abs=0.01)
    assert computed.logp == pytest.approx(1.31, abs=0.01)
    assert computed.tpsa == pytest.approx(63.6, abs=0.05)
    assert computed.heavy_atoms == 13
    assert computed.arom_rings == 1
    assert computed.formal_charge == 0
    assert 0.0 <= computed.qed <= 1.0
    assert 0.0 <= computed.fsp3 <= 1.0
    assert computed.rotb >= 0


def test_the_hydrogen_bond_counts_are_the_lipinski_ones_not_chembls():
    """Contract 16.9: aspirin is hbd 1 / hba 4 here. ChEMBL's own `hba` field says 3; the two are
    different definitions and must never be compared or merged."""
    computed = descriptors(ASPIRIN_SMILES)

    assert computed.hbd == 1
    assert computed.hba == 4
    assert computed.hba != 3
    assert "Lipinski hydrogen-bond donors" in DEFINITIONS["hbd"]
    assert "Lipinski hydrogen-bond acceptors" in DEFINITIONS["hba"]
    assert "nitrogen plus oxygen atoms" in DEFINITIONS["hba"]


def test_the_definition_of_every_descriptor_ships_with_the_model():
    computed = descriptors(ASPIRIN_SMILES)
    described = set(computed.model_dump()) - {"inchikey"}

    assert described == set(DEFINITIONS)
    assert "not a measured logP" in DEFINITIONS["logp"]


def test_a_descriptor_set_has_exactly_the_twelve_fields_of_the_contract():
    assert set(Descriptors.model_fields) == {
        "inchikey", "mw", "logp", "tpsa", "hbd", "hba", "rotb", "arom_rings",
        "heavy_atoms", "fsp3", "formal_charge", "qed",
    }
    with pytest.raises(Exception):
        Descriptors(inchikey=ASPIRIN_INCHIKEY, mw=1.0, extra_field=2)  # type: ignore[call-arg]


def test_our_own_numbers_are_a_computational_prediction_under_a_bsd_licence():
    assert PREDICTION_TIER == "computational_prediction"
    assert LICENCE == "RDKit: BSD-3-Clause"
    assert COMMERCIAL_USE_OK is True


def test_values_are_rounded_so_a_rerun_gives_the_same_number():
    first, second = descriptors(ASPIRIN_SMILES), descriptors(ASPIRIN_SMILES)

    assert first == second
    for value in (first.mw, first.logp, first.tpsa, first.fsp3, first.qed):
        assert round(value, DECIMALS) == value


def test_the_same_molecule_written_differently_gives_the_same_numbers():
    assert descriptors(ASPIRIN_ANOTHER_WAY) == descriptors(ASPIRIN_SMILES)
    assert standardise_smiles(ASPIRIN_ANOTHER_WAY) == standardise_smiles(ASPIRIN_SMILES)


# ----------------------------------------------------------------------------- refusals


@pytest.mark.parametrize(
    "smiles",
    [
        "C1CC",             # an unclosed ring
        "C(C",              # an unclosed branch
        "c1ccccc",          # an unclosed aromatic ring
        "C1CC2CC1",         # a ring bond that is never closed
        ")CC",              # a branch that was never opened
        "N(C)(C)(C)(C)C",   # a valence error
        "CC(C)(C)(C)(C)C",  # five bonds on one carbon
    ],
)
def test_an_unparseable_smiles_is_refused_rather_than_becoming_an_empty_molecule(smiles):
    with pytest.raises(InvalidSmilesError, match="cannot parse"):
        standardise(smiles)
    with pytest.raises(InvalidSmilesError):
        descriptors(smiles)


def test_atomic_number_notation_is_real_smiles_and_not_a_query_leak():
    """`[#6]` passes the character filter because RDKit reads it as carbon, not as a SMARTS primitive:
    it standardises to a bare carbon atom. Nothing query-like survives; `*` and `;` are what the filter
    stops."""
    assert standardise_smiles("[#6]") == "[C]"
    assert descriptors("[#6]").heavy_atoms == 1


@pytest.mark.parametrize("smiles", ["", "   ", "\n", "\t"])
def test_an_empty_smiles_is_refused_because_rdkit_would_parse_it_into_no_atoms(smiles):
    with pytest.raises(InvalidSmilesError, match="not a compound"):
        standardise(smiles)


@pytest.mark.parametrize(
    "smiles",
    ["*", "[*]", "C*C", "CC(*)C", "[C;H3]", "CC~CC", "CC O", "CC\tC", "C,C", "c1ccccc1!", "CC;DROP"],
)
def test_a_wildcard_or_a_query_pattern_never_reaches_rdkit(smiles):
    with pytest.raises(InvalidSmilesError, match="does not accept"):
        standardise(smiles)


@pytest.mark.parametrize("smiles", [None, 42, 3.5, True, ["CC"], {"smiles": "CC"}, b"CC"])
def test_something_that_is_not_a_string_is_refused_by_type(smiles):
    with pytest.raises(InvalidSmilesError, match="must be a string"):
        check_smiles_text(smiles)


def test_a_smiles_longer_than_the_cap_is_refused_with_its_length():
    too_long = "C" * (MAX_SMILES_CHARS + 1)

    with pytest.raises(InvalidSmilesError, match=f"{MAX_SMILES_CHARS + 1} characters"):
        standardise(too_long)
    assert check_smiles_text("C" * MAX_SMILES_CHARS) == "C" * MAX_SMILES_CHARS


@pytest.mark.parametrize("smiles", ["[H][H]", "[H+]", "[2H][2H]", "[H][H].[H][H]"])
def test_a_molecule_left_with_no_heavy_atoms_is_a_refusal_not_an_empty_result(smiles):
    with pytest.raises(InvalidSmilesError, match="no heavy atoms left"):
        standardise(smiles)


def test_a_refusal_message_never_echoes_back_a_wall_of_the_callers_input():
    with pytest.raises(InvalidSmilesError) as caught:
        standardise("C1CC" + "C" * 200)
    assert len(str(caught.value)) < 400


# ----------------------------------------------------------------------------- salts and counter-ions


def test_ammonium_chloride_standardises_to_ammonia_and_reports_the_dropped_chloride():
    """Contract 16.9's worked example: the largest fragment is ammonia, and dropping HCl changes the
    material, so the counter-ion must be reported, never silently removed."""
    result = standardise("[NH4+].[Cl-]")

    assert result.smiles == "N"
    assert result.inchikey == AMMONIA_INCHIKEY
    assert result.fragments_removed == 1
    assert result.removed_fragments == ["[Cl-]"]
    assert result.neutralised is True
    assert any("were dropped" in warning for warning in result.warnings)
    assert any("no carbon atom" in warning for warning in result.warnings)


def test_two_counter_ions_are_counted_twice_not_once():
    result = standardise("[Cl-].[Cl-].[NH4+]")

    assert result.fragments_removed == 2
    assert result.removed_fragments == ["[Cl-]", "[Cl-]"]


def test_a_salt_and_its_free_acid_share_an_inchikey_but_the_salt_says_what_was_dropped():
    salt = standardise(SODIUM_ASPIRIN)
    free = standardise(ASPIRIN_SMILES)

    assert salt.inchikey == free.inchikey == ASPIRIN_INCHIKEY
    assert salt.smiles == free.smiles
    assert salt.removed_fragments == ["[Na+]"]
    assert salt.neutralised is True
    assert free.removed_fragments == [] and free.neutralised is False
    assert descriptors_of(salt) == descriptors_of(free)


def test_a_purely_inorganic_salt_still_reports_what_it_lost():
    result = standardise("[Na+].[Cl-]")

    assert result.fragments_removed == 1
    assert result.removed_fragments == ["[Na+]"]
    assert any("no carbon atom" in warning for warning in result.warnings)


def test_many_dropped_fragments_are_counted_in_full_but_listed_in_part():
    result = standardise(".".join(["[Cl-]"] * 12 + ["CCO"]))

    assert result.fragments_removed == 12
    assert len(result.removed_fragments) == 10  # listed in part, counted in full


# ----------------------------------------------------------------------------- the two entry points


def test_standardise_smiles_returns_canonical_smiles_only():
    value = standardise_smiles(SODIUM_ASPIRIN)

    assert isinstance(value, str)
    assert value == ASPIRIN_SMILES
    assert value != ASPIRIN_INCHIKEY  # the InChIKey comes from `standardise`, not from this function
    assert standardise(SODIUM_ASPIRIN).inchikey == ASPIRIN_INCHIKEY


def test_standardise_returns_the_inchikey_and_what_changed():
    result = standardise(SODIUM_ASPIRIN)

    assert set(result.model_dump()) == {
        "smiles", "inchikey", "input_smiles", "fragments_removed",
        "removed_fragments", "neutralised", "warnings",
    }
    assert result.input_smiles == SODIUM_ASPIRIN


def test_surrounding_whitespace_is_trimmed_rather_than_refused():
    assert standardise_smiles(f"  {ASPIRIN_SMILES}\n") == ASPIRIN_SMILES
