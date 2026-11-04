"""Compound identity: the InChIKey, never a name (contract 16.0, 16.1).

The attacks here: getting a name to become an identity, getting an ambiguous name resolved to one of its
candidates, getting two ChEMBL records for one structure counted as two compounds, and getting "not listed
in this source" to read as "inactive" or "no evidence".
"""
from __future__ import annotations

import pytest
from pydantic import ValidationError

from bioagents.compounds.chembl import (
    choose_compound,
    compound_candidates,
    check_uniprot_id,
    resolve_compound,
    target_chembl_ids,
    target_records,
)
from bioagents.compounds.models import (
    AmbiguousCompound,
    Compound,
    InvalidCompoundQuery,
    NoStructure,
    classify_compound_text,
)
from bioagents.compounds.pubchem import (
    inchikey_agreement,
    pubchem_cids,
    pubchem_identity,
)
from tests.genomics.helpers import json_response
from tests.compounds.helpers import (
    APP_UNIPROT,
    ASPIRIN_DOC,
    ASPIRIN_CID,
    ASPIRIN_INCHIKEY,
    ASPIRIN_SMILES,
    OTHER_CID,
    OTHER_DOC,
    OTHER_INCHIKEY,
    OTHER_SMILES,
    PUBCHEM_NOT_FOUND,
    SNCA_TARGETS,
    SNCA_UNIPROT,
    chembl_routes,
    molecule_doc,
    page,
    pubchem_cid_payload,
    pubchem_property_payload,
    pubchem_row,
)

# ----------------------------------------------------------------------------- a name is not an identity


def test_a_compound_cannot_exist_without_an_inchikey():
    with pytest.raises(ValidationError):
        Compound(chembl_id="CHEMBL25", smiles=ASPIRIN_SMILES, pref_name="aspirin")  # type: ignore[call-arg]


@pytest.mark.parametrize(
    "bad_key",
    ["aspirin", "", "BSYNRYMUTXBXSQ", "bsynrymutxbxsq-uhffffaoysa-n", "BSYNRYMUTXBXSQ-UHFFFAOYSA",
     "BSYNRYMUTXBXS-UHFFFAOYSA-N", "BSYNRYMUTXBXSQ-UHFFFAOYSA-NN", "BSYNRYMUTXBXSQ_UHFFFAOYSA_N"],
)
def test_only_a_well_formed_inchikey_can_be_an_identity(bad_key):
    with pytest.raises(ValidationError):
        Compound(inchikey=bad_key, smiles=ASPIRIN_SMILES)


def test_a_compound_with_no_smiles_is_refused():
    with pytest.raises(ValidationError):
        Compound(inchikey=ASPIRIN_INCHIKEY, smiles="")


@pytest.mark.parametrize(
    "text, kind",
    [
        (ASPIRIN_INCHIKEY, "inchikey"),
        (ASPIRIN_INCHIKEY.lower(), "inchikey"),
        ("CHEMBL25", "chembl_id"),
        ("chembl25", "chembl_id"),
        ("aspirin", "name"),
        ("(R)-thalidomide", "name"),
        ("2,4-dinitrophenol", "name"),
        ("beta-D-glucose", "name"),
    ],
)
def test_the_three_accepted_forms_of_a_compound_query(text, kind):
    assert classify_compound_text(text) == kind


@pytest.mark.parametrize(
    "text",
    [
        "",
        "   ",
        ASPIRIN_SMILES,                 # a SMILES is a structure, not an identifier
        "C1=CC=CC=C1",
        "CC(=O)O",
        "O=C(C)Oc1ccccc1C(=O)O",
        "C#N",
        "CC%10CC",
        "C/C=C/C",
        'as"pirin',
        "aspirin\\",
        "a" * 129,
    ],
)
def test_a_structure_string_or_formula_is_never_accepted_as_a_name(text):
    with pytest.raises(InvalidCompoundQuery):
        classify_compound_text(text)


@pytest.mark.parametrize("text", ["C9H8O4", "aspirin; DROP TABLE chunks", "potent selective inhibitor"])
def test_text_the_name_filter_lets_through_is_still_only_a_name(make_http, text):
    """`COMPOUND_NAME_PATTERN` cannot tell "C9H8O4" or a sentence from a real name such as "ATP", so these
    pass the filter. What must hold is that they stay *names*: they are looked up, they find nothing, and
    nothing is invented from them. The refusal text's claim that molecular formulae are "not accepted" is
    therefore about SMILES-style syntax only.
    """
    assert classify_compound_text(text) == "name"
    http, router = make_http(chembl_routes(molecules=[], search=[]))

    assert resolve_compound(http, text) is None
    assert {request.url.host for request in router.requests} == {"www.ebi.ac.uk"}
    assert all(request.method == "GET" for request in router.requests)


# ----------------------------------------------------------------------------- ambiguity


def ambiguous_routes() -> dict:
    """ChEMBL knows the name only through its full-text search, which returns two different structures."""
    return chembl_routes(molecules=[], search=[ASPIRIN_DOC, OTHER_DOC])


def test_a_name_matching_several_structures_is_refused_with_its_candidates(make_http):
    http, _ = make_http(ambiguous_routes())

    with pytest.raises(AmbiguousCompound) as caught:
        resolve_compound(http, "aspirin")

    refusal = caught.value
    assert refusal.status == "ambiguous"
    assert "2 different structures" in refusal.message
    assert sorted(c.inchikey for c in refusal.candidates) == sorted([ASPIRIN_INCHIKEY, OTHER_INCHIKEY])
    assert "fuzzy_search" in refusal.message


def test_the_fuzzy_step_is_only_reached_when_the_exact_steps_find_nothing(make_http):
    """The ladder stops at the first step that matches, so a fuzzy hit never mixes with an exact one."""
    http, router = make_http(chembl_routes(molecules=[ASPIRIN_DOC], search=[ASPIRIN_DOC, OTHER_DOC]))

    candidates, kind = compound_candidates(http, "aspirin")

    assert kind == "pref_name"
    assert [c.inchikey for c in candidates] == [ASPIRIN_INCHIKEY]
    assert not any("molecule/search" in target for target in router.targets)


def test_a_long_candidate_list_is_reported_as_at_least_n(make_http):
    """Only MAX_NAME_CANDIDATES records are read, so the count must not be stated as exact."""
    docs = [
        molecule_doc(chembl_id=f"CHEMBL{900 + index}", inchikey=f"{chr(65 + index) * 14}-UHFFFAOYSA-N")
        for index in range(25)
    ]
    http, _ = make_http(chembl_routes(molecules=docs))

    with pytest.raises(AmbiguousCompound) as caught:
        resolve_compound(http, "inhibitor")
    assert "at least 25 different structures" in caught.value.message


def test_duplicate_chembl_records_of_one_structure_collapse_to_one_compound(make_http):
    duplicate = molecule_doc(chembl_id="CHEMBL1001", pref_name="ACETYLSALICYLIC ACID")
    http, _ = make_http(chembl_routes(molecules=[duplicate, ASPIRIN_DOC]))

    compound = resolve_compound(http, "aspirin")

    assert compound is not None
    assert compound.inchikey == ASPIRIN_INCHIKEY
    assert compound.chembl_id == "CHEMBL25"  # the lowest id labels the structure, deterministically


def test_a_record_without_a_preferred_name_never_labels_a_structure():
    anonymous = Compound(chembl_id="CHEMBL1", inchikey=ASPIRIN_INCHIKEY, smiles=ASPIRIN_SMILES)
    named = Compound(chembl_id="CHEMBL25", inchikey=ASPIRIN_INCHIKEY, smiles=ASPIRIN_SMILES, pref_name="ASPIRIN")

    chosen = choose_compound([anonymous, named], text="aspirin", kind="pref_name")
    assert chosen is not None and chosen.chembl_id == "CHEMBL25"


def test_choosing_from_nothing_is_none_not_a_guess():
    assert choose_compound([], text="aspirin", kind="none") is None


# ----------------------------------------------------------------------------- no structure


def test_a_record_chembl_stores_no_structure_for_is_refused_not_invented(make_http):
    """A biotherapeutic has no InChIKey, so it has no identity here: that is a refusal, not an empty result."""
    http, _ = make_http(chembl_routes(molecules=[molecule_doc(structures=False)]))

    with pytest.raises(NoStructure) as caught:
        resolve_compound(http, "aducanumab")
    assert caught.value.status == "no_structure"
    assert "no InChIKey" in caught.value.message


def test_a_record_with_a_key_but_no_smiles_is_also_without_a_structure(make_http):
    http, _ = make_http(chembl_routes(molecules=[molecule_doc(smiles=None)]))

    with pytest.raises(NoStructure):
        resolve_compound(http, "aducanumab")


def test_a_malformed_inchikey_from_chembl_is_dropped_rather_than_passed_on(make_http):
    http, _ = make_http(chembl_routes(molecules=[molecule_doc(inchikey="NOT-A-KEY"), ASPIRIN_DOC]))

    compound = resolve_compound(http, "aspirin")
    assert compound is not None and compound.inchikey == ASPIRIN_INCHIKEY


# ----------------------------------------------------------------------------- not found


def test_nothing_in_chembl_is_none_and_never_a_structure(make_http):
    http, _ = make_http(chembl_routes(molecules=[], search=[]))

    assert resolve_compound(http, "not-a-real-compound") is None


def test_chembl_string_typed_numbers_become_the_right_python_types(make_http):
    http, _ = make_http(chembl_routes(molecules=[molecule_doc(max_phase="4.0", first_approval="1950")]))

    compound = resolve_compound(http, "aspirin")

    assert compound is not None
    assert compound.max_phase == 4.0 and isinstance(compound.max_phase, float)
    assert compound.first_approval == 1950 and isinstance(compound.first_approval, int)
    assert compound.withdrawn is False


# ----------------------------------------------------------------------------- PubChem


def test_pubchem_answers_a_name_chembl_does_not_know(make_http):
    http, _ = make_http(
        chembl_routes(
            molecules=[],
            pubchem_cids=json_response(pubchem_cid_payload(ASPIRIN_CID)),
            pubchem_properties=json_response(pubchem_property_payload(pubchem_row())),
        )
    )
    found = pubchem_identity(http, "aspirin")

    assert found is not None
    compound, cids = found
    assert compound.inchikey == ASPIRIN_INCHIKEY
    assert compound.chembl_id is None  # a PubChem record is not a ChEMBL record
    assert cids == [ASPIRIN_CID]


def test_a_pubchem_name_matching_two_structures_is_refused(make_http):
    http, _ = make_http(
        chembl_routes(
            pubchem_cids=json_response(pubchem_cid_payload(ASPIRIN_CID, OTHER_CID)),
            pubchem_properties=json_response(
                pubchem_property_payload(
                    pubchem_row(),
                    pubchem_row(cid=OTHER_CID, inchikey=OTHER_INCHIKEY, smiles=OTHER_SMILES, title="Paracetamol"),
                )
            ),
        )
    )
    with pytest.raises(AmbiguousCompound) as caught:
        pubchem_identity(http, "analgesic")
    assert "2 different structures in PubChem" in caught.value.message
    assert len(caught.value.candidates) == 2


def test_two_pubchem_cids_for_one_structure_collapse(make_http):
    http, _ = make_http(
        chembl_routes(
            pubchem_cids=json_response(pubchem_cid_payload(9999, ASPIRIN_CID)),
            pubchem_properties=json_response(
                pubchem_property_payload(pubchem_row(cid=9999), pubchem_row(cid=ASPIRIN_CID))
            ),
        )
    )
    found = pubchem_identity(http, "aspirin")
    assert found is not None
    compound, cids = found
    assert compound.inchikey == ASPIRIN_INCHIKEY
    assert cids == [ASPIRIN_CID, 9999]


def test_a_404_from_pubchem_means_not_listed_not_an_error(make_http):
    http, _ = make_http(chembl_routes(pubchem_cids=PUBCHEM_NOT_FOUND))

    assert pubchem_cids(http, "not-a-real-compound") == []
    assert pubchem_identity(http, "not-a-real-compound") is None


def test_pubchem_is_never_queried_by_a_chembl_id(make_http):
    http, router = make_http(chembl_routes())

    with pytest.raises(ValueError, match="not queried by ChEMBL id"):
        pubchem_cids(http, "CHEMBL25")
    assert router.requests == []


def test_a_pubchem_record_without_a_key_cannot_identify_anything(make_http):
    http, _ = make_http(
        chembl_routes(
            pubchem_cids=json_response(pubchem_cid_payload(ASPIRIN_CID)),
            pubchem_properties=json_response(pubchem_property_payload({"CID": ASPIRIN_CID, "Title": "Aspirin"})),
        )
    )
    assert pubchem_identity(http, "aspirin") is None


@pytest.mark.parametrize(
    "other, expected",
    [
        (ASPIRIN_INCHIKEY, "lists the same InChIKey"),
        ("BSYNRYMUTXBXSQ-UHFFFAOYSA-M", "shares its skeleton block"),
        (OTHER_INCHIKEY, "not describing the same structure"),
    ],
)
def test_a_disagreeing_cross_check_is_reported_and_never_merged(other, expected):
    chembl = Compound(chembl_id="CHEMBL25", inchikey=ASPIRIN_INCHIKEY, smiles=ASPIRIN_SMILES)
    pubchem = Compound(inchikey=other, smiles=ASPIRIN_SMILES)

    [note] = inchikey_agreement(chembl, pubchem)
    assert expected in note
    assert chembl.inchikey == ASPIRIN_INCHIKEY  # the reading is never changed by the cross-check


def test_no_cross_check_is_said_so_rather_than_assumed_to_agree():
    chembl = Compound(chembl_id="CHEMBL25", inchikey=ASPIRIN_INCHIKEY, smiles=ASPIRIN_SMILES)
    [note] = inchikey_agreement(chembl, None)
    assert "not cross-checked" in note


# ----------------------------------------------------------------------------- targets


def test_one_uniprot_accession_maps_to_several_chembl_targets_and_none_is_chosen(make_http):
    http, _ = make_http(chembl_routes(targets=SNCA_TARGETS))

    records = target_records(http, SNCA_UNIPROT)

    assert [record["target_chembl_id"] for record in records] == ["CHEMBL4361", "CHEMBL4523954"]
    assert {record["target_type"] for record in records} == {"SINGLE PROTEIN", "PROTEIN-PROTEIN INTERACTION"}
    assert all(record["uniprot_accession"] == SNCA_UNIPROT for record in records)
    assert target_chembl_ids(http, SNCA_UNIPROT) == ["CHEMBL4361", "CHEMBL4523954"]


def test_no_chembl_target_for_an_accession_is_an_empty_list(make_http):
    http, _ = make_http(chembl_routes(targets=[]))
    assert target_chembl_ids(http, APP_UNIPROT) == []


def test_a_target_record_without_an_id_is_skipped(make_http):
    http, _ = make_http(chembl_routes(targets=[{"pref_name": "mystery", "organism": "Homo sapiens"}]))
    assert target_records(http, SNCA_UNIPROT) == []


@pytest.mark.parametrize(
    "accession", ["", "P3784", "SNCA", "P37840-1", "ENSG00000145335", "p 37840", None, "CHEMBL4361"]
)
def test_a_bad_uniprot_accession_never_reaches_a_url(make_http, accession):
    http, router = make_http(chembl_routes(targets=SNCA_TARGETS))

    with pytest.raises(ValueError, match="not a UniProt accession"):
        target_records(http, accession)
    assert router.requests == []


def test_a_lower_case_accession_is_cleaned_rather_than_refused():
    assert check_uniprot_id(" p37840 ") == "P37840"


# ----------------------------------------------------------------------------- malformed bodies


def test_a_body_that_is_not_a_json_object_is_an_error_not_an_empty_result(make_http):
    http, _ = make_http(chembl_routes(molecules=json_response([1, 2, 3])))

    with pytest.raises(ValueError, match="not a JSON object"):
        resolve_compound(http, "aspirin")


def test_a_page_without_records_is_not_found_rather_than_a_crash(make_http):
    http, _ = make_http(chembl_routes(molecules=json_response({"page_meta": {"total_count": 0}}), search=[]))
    assert resolve_compound(http, "aspirin") is None


def test_records_of_the_wrong_shape_are_ignored(make_http):
    http, _ = make_http(chembl_routes(molecules=json_response(page("molecules", []) | {"molecules": ["x", None]})))
    assert resolve_compound(http, "aspirin") is None
