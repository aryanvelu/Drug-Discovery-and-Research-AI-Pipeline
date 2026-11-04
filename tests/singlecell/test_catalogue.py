"""CELLxGENE discovery (contract 15.5): records parsed without guessing, labels matched exactly, the index
fetched only from the curation API host.

Attacks: non-human, tombstoned or malformed records turned into datasets; an asset URL on another host or
over http accepted; a disease filter that rewords labels; the API client reaching another host.
"""
from __future__ import annotations

import httpx
import pytest

from bioagents.singlecell import filter_datasets, find_datasets, get_dataset, make_cellxgene_client
from bioagents.singlecell.catalogue import dataset_from_record, label_matches
from tests.genomics.helpers import Router
from tests.singlecell.helpers import API_HOST, ASSET_HOST, DATASET_ID, VERSION_ID, cxg_record, json_response


@pytest.fixture
def client_for(tmp_path, fake_time):
    clients = []

    def make(records):
        router = Router({f"{API_HOST}/curation/v1/datasets": lambda r: json_response(records)})
        client = make_cellxgene_client(tmp_path / "idx", transport=httpx.MockTransport(router), sleep=fake_time.sleep)
        clients.append(client)
        return client, router

    yield make
    for client in clients:
        client.close()


def test_a_normal_record_becomes_a_dataset_with_declared_size_and_url():
    dataset = dataset_from_record(cxg_record(filesize=510_959_572))
    assert dataset is not None
    assert dataset.h5ad_bytes == 510_959_572
    assert dataset.h5ad_url == f"https://{ASSET_HOST}/{VERSION_ID}.h5ad"
    assert dataset.donor_count == 3
    assert dataset.diseases == ["dementia", "normal"]


@pytest.mark.parametrize(
    "mutation",
    [
        {"organism": [{"label": "Mus musculus", "ontology_term_id": "NCBITaxon:10090"}]},
        {"tombstone": True},
        {"dataset_id": None},
        {"collection_id": ""},
        {"cell_count": "100"},
        {"cell_count": True},
        {"assets": []},
        {"assets": [{"filetype": "H5AD", "filesize": 10, "url": f"http://{ASSET_HOST}/{VERSION_ID}.h5ad"}]},
        {"assets": [{"filetype": "H5AD", "filesize": 10, "url": f"https://evil.example.org/{VERSION_ID}.h5ad"}]},
        {"assets": [{"filetype": "H5AD", "filesize": 0, "url": f"https://{ASSET_HOST}/{VERSION_ID}.h5ad"}]},
        {"assets": [{"filetype": "H5AD", "filesize": "10", "url": f"https://{ASSET_HOST}/{VERSION_ID}.h5ad"}]},
        {"assets": [{"filetype": "H5AD", "filesize": True, "url": f"https://{ASSET_HOST}/{VERSION_ID}.h5ad"}]},
    ],
)
def test_unusable_records_are_skipped_not_guessed(mutation):
    record = cxg_record()
    record.update(mutation)
    assert dataset_from_record(record) is None


def test_label_matching_is_exact_up_to_case_and_compound_parts():
    assert label_matches(["dementia || Alzheimer disease"], "dementia")
    assert label_matches(["dementia || Alzheimer disease"], "alzheimer disease")
    assert not label_matches(["dementia"], "Alzheimer disease")
    assert not label_matches(["dementia"], "dement")
    assert not label_matches(["frontotemporal dementia"], "dementia")
    assert label_matches([], None)


def test_filter_keeps_labels_unchanged():
    datasets = [dataset_from_record(cxg_record(diseases=("dementia", "normal")))]
    found = filter_datasets(datasets, tissue=None, disease="dementia", cell_type=None)
    assert found[0].diseases == ["dementia", "normal"]
    assert filter_datasets(datasets, tissue=None, disease="Alzheimer disease", cell_type=None) == []


def test_find_datasets_reads_only_the_curation_index(client_for):
    client, router = client_for([cxg_record()])
    found = find_datasets(client, tissue="middle temporal gyrus", disease=None, cell_type=None)
    assert [d.dataset_id for d in found] == [DATASET_ID]
    assert router.targets == [f"{API_HOST}/curation/v1/datasets"]


@pytest.mark.parametrize("bad", [0, 51, True, "5"])
def test_find_datasets_validates_max_results(client_for, bad):
    client, router = client_for([cxg_record()])
    with pytest.raises(ValueError):
        find_datasets(client, tissue=None, disease=None, cell_type=None, max_results=bad)
    assert router.requests == []


def test_index_that_is_not_a_list_is_an_error(client_for):
    client, _ = client_for({"datasets": []})
    with pytest.raises(ValueError):
        get_dataset(client, DATASET_ID)


def test_cellxgene_client_refuses_other_hosts(client_for):
    client, router = client_for([])
    for url in ("https://rest.genenames.org/fetch/symbol/APOE", f"https://{ASSET_HOST}/{VERSION_ID}.h5ad",
                f"http://{API_HOST}/curation/v1/datasets"):
        with pytest.raises(ValueError):
            client.get_json(url)
    assert router.requests == []


def test_get_dataset_by_version_id_too(client_for):
    client, _ = client_for([cxg_record()])
    assert get_dataset(client, VERSION_ID).dataset_id == DATASET_ID
    assert get_dataset(client, "00000000-0000-4000-8000-000000000000") is None
