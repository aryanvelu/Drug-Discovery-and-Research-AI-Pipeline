"""bioagents.structure.sources: UniProt, RCSB, PDBe and AlphaFold DB access (contract 14.1, 14.4, 9.3).

Covered here: the descriptive User-Agent that AlphaFold DB demands, AlphaFold file URLs used only as the
API returned them, the file-host allow-list, the retry/backoff rules of section 9.3, the download size cap,
and the SIFTS rules (drop an inconsistent segment, fail closed when the residue listing is unavailable).
"""
from __future__ import annotations

import httpx
import pytest

from bioagents.llm.errors import (
    LLMAuthError,
    LLMBadRequestError,
    LLMConnectionError,
    LLMRateLimitError,
    LLMServerError,
    LLMTimeoutError,
)
from bioagents.llm.retry import RetryPolicy
from bioagents.structure import (
    ALLOWED_FILE_HOSTS,
    UNIPROT_BASE,
    ResourceNotFound,
    StructureHit,
    StructureHttp,
    afdb_entry_accession,
    afdb_predictions,
    fetch_protein,
    fetch_structure_file,
    find_structures,
    map_residue,
    pdb_entry_hit,
    split_accession,
)

from . import helpers as h
from .conftest import (
    AFDB_GBA_ENTRY,
    AFDB_GBA_FILE_URL,
    CIF_BODY,
    CONTACT,
    RCSB_1OGS_FILE_URL,
    Api,
)

TAU_JSON_URL = f"{UNIPROT_BASE}/uniprotkb/P10636.json"


# --------------------------------------------------------------------------------------------------
# The client itself: contact address and User-Agent (AFDB answers 403 to a default agent)
# --------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("contact", ["", "   ", None, "not-an-email", "two addresses@example.org", "a@b c"])
def test_client_refuses_to_run_without_a_usable_contact_address(contact):
    with pytest.raises(ValueError, match="contact email"):
        StructureHttp(contact, transport=httpx.MockTransport(Api()))  # type: ignore[arg-type]


@pytest.mark.parametrize("kwargs", [{"timeout_s": 0}, {"timeout_s": -1}, {"min_interval_s": -0.1}, {"max_file_bytes": 0}])
def test_client_validates_its_own_settings(kwargs):
    with pytest.raises(ValueError):
        StructureHttp(CONTACT, transport=httpx.MockTransport(Api()), **kwargs)


def test_every_request_carries_a_descriptive_user_agent(http, api, tmp_path):
    """Project name plus a contact address, on metadata *and* on file downloads (contract 14.1)."""
    hits = find_structures(http, h.GBA_ID, max_results=3)
    fetch_structure_file(http, hits[-1], tmp_path / "files")  # the AlphaFold model
    fetch_structure_file(http, hits[0], tmp_path / "files")  # an experimental entry
    assert len(api.requests) > 5
    for agent, url in zip(api.user_agents, api.urls, strict=True):
        assert "Drug-Discovery-and-Research-AI-Pipeline" in agent, url
        assert CONTACT in agent, url


def test_alphafold_requests_specifically_carry_the_user_agent(http, api, tmp_path):
    hits = afdb_predictions(http, h.GBA_ID)
    fetch_structure_file(http, hits[0], tmp_path / "files")
    afdb = [r for r in api.requests if r.url.host == "alphafold.ebi.ac.uk"]
    assert len(afdb) == 2, [str(r.url) for r in afdb]
    for request in afdb:
        assert CONTACT in request.headers["user-agent"]


def test_an_injected_client_still_gets_our_user_agent(api):
    inner = httpx.Client(transport=httpx.MockTransport(api), headers={"User-Agent": "python-httpx/0.28"})
    with StructureHttp(CONTACT, client=inner, min_interval_s=0.0) as http:
        fetch_protein(http, h.TAU_ID)
    assert CONTACT in api.user_agents[0]
    assert "python-httpx" not in api.user_agents[0]


def test_a_403_is_reported_as_something_to_check_and_is_not_retried(make_http, fake_time):
    api = Api()
    api.script = [httpx.Response(403, text="Forbidden")]
    http, _ = make_http(api)
    with pytest.raises(LLMAuthError, match="User-Agent"):
        fetch_protein(http, h.TAU_ID)
    assert len(api.requests) == 1
    assert fake_time.sleeps == []


# --------------------------------------------------------------------------------------------------
# UniProt: sequence of record, version, release, isoforms, signal peptide
# --------------------------------------------------------------------------------------------------


def test_fetch_protein_records_the_version_and_release_for_provenance(http):
    tau = fetch_protein(http, h.TAU_ID)
    assert tau.uniprot_id == "P10636"
    assert tau.sequence_version == 5
    assert tau.release == h.UNIPROT_RELEASE


def test_release_falls_back_to_unknown_rather_than_being_invented(make_http):
    api = Api().seed_proteins()
    api.uniprot_release = None
    http, _ = make_http(api)
    assert fetch_protein(http, h.TAU_ID).release == "unknown"


def test_displayed_isoform_is_not_listed_as_an_alternative(http):
    """The "Displayed" isoform is the canonical sequence we already hold."""
    assert fetch_protein(http, h.TAU_ID).isoforms == ["P10636-8"]


def test_isoform_fetch_uses_the_fasta_endpoint_and_leaves_the_signal_peptide_unset(http, api):
    isoform = fetch_protein(http, "P10636-8")
    assert len(isoform.sequence) == 441
    assert isoform.uniprot_id == "P10636-8"
    assert isoform.signal_peptide_end is None, "canonical feature positions do not carry over to an isoform"
    assert api.urls == [TAU_JSON_URL, f"{UNIPROT_BASE}/uniprotkb/P10636-8.fasta"]


def test_an_entry_with_no_sequence_version_records_zero_not_a_guess(make_http):
    api = Api()
    entry = h.uniprot_entry(h.APOE_SEQUENCE)
    entry.pop("entryAudit")
    api.uniprot_json["P02649"] = entry
    http, _ = make_http(api)
    assert fetch_protein(http, "P02649").sequence_version == 0


@pytest.mark.parametrize(
    "entry",
    [
        {"sequence": {"value": ""}},
        {"sequence": {}},
        {"sequence": "MKV"},
        {},
        {"sequence": {"value": "MKV*XZ"}},
        {"sequence": {"value": "mkv 1"}},
    ],
)
def test_an_unusable_uniprot_entry_is_a_bad_response_not_a_silent_empty_sequence(make_http, entry):
    api = Api()
    api.uniprot_json["P02649"] = entry
    http, _ = make_http(api)
    with pytest.raises(LLMBadRequestError):
        fetch_protein(http, "P02649")


def test_a_non_json_body_is_a_bad_request_error(make_http):
    api = Api()
    api.script = [httpx.Response(200, text="<html>maintenance</html>")]
    http, _ = make_http(api)
    with pytest.raises(LLMBadRequestError, match="did not return JSON"):
        fetch_protein(http, h.TAU_ID)


def test_unknown_accession_raises_resource_not_found(http):
    with pytest.raises(ResourceNotFound, match="404"):
        fetch_protein(http, "P99999")


@pytest.mark.parametrize(
    "bad", ["", "   ", "P1", "notanaccession", "P10636-", "P10636-ABC", "P10636-1234", "../etc/passwd", "P10", None]
)
def test_an_identifier_that_is_not_a_uniprot_accession_is_refused_before_any_request(http, api, bad):
    with pytest.raises(ValueError, match="UniProt accession"):
        fetch_protein(http, bad)  # type: ignore[arg-type]
    assert api.requests == []


def test_accession_splitting(http):
    assert split_accession("P10636") == ("P10636", None)
    assert split_accession(" p10636-8 ") == ("P10636", "8")


def test_a_fasta_body_that_is_not_a_sequence_is_rejected(make_http):
    api = Api().seed_proteins()
    api.uniprot_fasta["P10636-8"] = ""
    http, _ = make_http(api)
    with pytest.raises(LLMBadRequestError, match="usable FASTA"):
        fetch_protein(http, "P10636-8")


# --------------------------------------------------------------------------------------------------
# Retry, backoff and rate limiting (contract 9.3)
# --------------------------------------------------------------------------------------------------


def test_retries_wait_longer_after_each_failure(make_http, fake_time):
    api = Api().seed_proteins()
    api.script = [httpx.Response(500, text="boom"), httpx.Response(503, text="boom")]
    http, _ = make_http(api)
    assert fetch_protein(http, h.TAU_ID).sequence_version == 5
    # rng is fixed at 0.5, so the jitter factor is exactly 1: the bare exponential 1s, 2s, (4s)
    assert fake_time.sleeps == [1.0, 2.0]
    assert len(api.requests) == 3


def test_backoff_is_capped_at_max_delay(make_http, fake_time):
    api = Api()
    api.script = [httpx.Response(500) for _ in range(6)]
    http, _ = make_http(api, retry=RetryPolicy(max_attempts=6, base_delay_s=10.0, max_delay_s=25.0, jitter=0.0))
    with pytest.raises(LLMServerError):
        fetch_protein(http, h.TAU_ID)
    assert fake_time.sleeps == [10.0, 20.0, 25.0, 25.0, 25.0]


def test_the_last_error_is_raised_after_max_attempts(make_http, fake_time):
    api = Api()
    api.script = [httpx.Response(500) for _ in range(4)]
    http, _ = make_http(api)
    with pytest.raises(LLMServerError, match="HTTP 500"):
        fetch_protein(http, h.TAU_ID)
    assert len(api.requests) == 4, "max_attempts=4 means four attempts in total"
    assert len(fake_time.sleeps) == 3


def test_a_429_with_retry_after_waits_at_least_that_long(make_http, fake_time):
    api = Api().seed_proteins()
    api.script = [httpx.Response(429, headers={"retry-after": "5"})]
    http, _ = make_http(api)
    assert fetch_protein(http, h.TAU_ID).sequence_version == 5
    assert fake_time.sleeps == [5.0], "the server's 5s beats our 1s first backoff"


def test_a_retry_after_above_the_policy_maximum_gives_up_without_waiting(make_http, fake_time):
    api = Api()
    api.script = [httpx.Response(429, headers={"retry-after": "120"})]
    http, _ = make_http(api, retry=RetryPolicy(max_attempts=4, max_delay_s=30.0))
    with pytest.raises(LLMRateLimitError, match="429"):
        fetch_protein(http, h.TAU_ID)
    assert fake_time.sleeps == [], "waiting two minutes is worse than failing fast"
    assert len(api.requests) == 1


@pytest.mark.parametrize("header", ["not-a-number", "", "-5", "inf", "nan", "Wed, 21 Oct 2026 07:28:00 GMT"])
def test_an_unusable_retry_after_header_falls_back_to_our_own_backoff(make_http, fake_time, header):
    api = Api().seed_proteins()
    api.script = [httpx.Response(429, headers={"retry-after": header})]
    http, _ = make_http(api)
    assert fetch_protein(http, h.TAU_ID).sequence_version == 5
    assert fake_time.sleeps == [1.0]


@pytest.mark.parametrize(
    "failure, expected",
    [
        (httpx.ReadTimeout("slow"), LLMTimeoutError),
        (httpx.ConnectTimeout("slow"), LLMTimeoutError),
        (httpx.ConnectError("refused"), LLMConnectionError),
        (httpx.ReadError("reset"), LLMConnectionError),
    ],
)
def test_transport_failures_are_typed_and_retried(make_http, fake_time, failure, expected):
    api = Api()
    api.script = [failure for _ in range(4)]
    http, _ = make_http(api)
    with pytest.raises(expected):
        fetch_protein(http, h.TAU_ID)
    assert len(fake_time.sleeps) == 3


def test_a_transport_failure_that_then_succeeds_is_retried(make_http, fake_time):
    api = Api().seed_proteins()
    api.script = [httpx.ConnectError("refused")]
    http, _ = make_http(api)
    assert fetch_protein(http, h.TAU_ID).sequence_version == 5
    assert fake_time.sleeps == [1.0]


@pytest.mark.parametrize("status", [400, 404, 401, 403, 422])
def test_client_errors_are_never_retried(make_http, fake_time, status):
    api = Api()
    api.script = [httpx.Response(status, text="no")]
    http, _ = make_http(api)
    with pytest.raises(LLMBadRequestError if status in (400, 404, 422) else LLMAuthError):
        fetch_protein(http, h.TAU_ID)
    assert len(api.requests) == 1
    assert fake_time.sleeps == []


def test_error_messages_name_the_host_but_not_the_query_string(make_http):
    api = Api()
    api.script = [httpx.Response(500)]
    http, _ = make_http(api, retry=RetryPolicy(max_attempts=1))
    with pytest.raises(LLMServerError) as caught:
        http.get_json(TAU_JSON_URL, params={"fields": "sequence"})
    assert "rest.uniprot.org" in str(caught.value)
    assert "fields=sequence" not in str(caught.value)


def test_requests_to_one_host_are_spaced_out(make_http, fake_time):
    http, api = make_http(Api().seed_proteins(), min_interval_s=0.2)
    fetch_protein(http, h.TAU_ID)
    fetch_protein(http, h.GBA_ID)
    assert len(api.requests) == 2
    assert fake_time.sleeps == [pytest.approx(0.2)], "the second request to rest.uniprot.org waits for its slot"


def test_spacing_is_per_host(make_http, fake_time):
    http, api = make_http(Api().seed_proteins().seed_gba_structures(), min_interval_s=0.2)
    fetch_protein(http, h.GBA_ID)
    afdb_predictions(http, h.GBA_ID)
    assert fake_time.sleeps == [], "different hosts do not have to wait for each other"


# --------------------------------------------------------------------------------------------------
# AlphaFold DB: URLs only as returned, 404 means the version moved
# --------------------------------------------------------------------------------------------------


def test_afdb_hit_uses_the_url_the_api_returned(http):
    hits = afdb_predictions(http, h.GBA_ID)
    assert [hit.identifier for hit in hits] == [AFDB_GBA_ENTRY]
    assert hits[0].url == AFDB_GBA_FILE_URL
    assert hits[0].version == "6"
    assert hits[0].kind == "predicted"
    assert hits[0].file_format == "mmcif"
    assert hits[0].resolution_a is None


def test_an_afdb_entry_without_a_file_url_is_skipped_never_constructed(http, api, caplog):
    import logging

    caplog.set_level(logging.WARNING, logger="bioagents.structure.sources")
    hits = afdb_predictions(http, h.GBA_ID)
    assert "AF-P04062-F2" not in [hit.identifier for hit in hits]
    assert "carried no file URL" in caplog.text
    assert not any("F2" in url for url in api.urls_on("alphafold.ebi.ac.uk"))


def test_no_file_url_is_ever_constructed(http, api, tmp_path):
    """The only AlphaFold file URL requested is the exact one the API handed us (contract 14.1)."""
    hits = find_structures(http, h.GBA_ID, max_results=3)
    fetch_structure_file(http, hits[-1], tmp_path / "files")
    file_urls = [url for url in api.urls_on("alphafold.ebi.ac.uk") if "/files/" in url]
    assert file_urls == [AFDB_GBA_FILE_URL]
    assert api.unexpected == [], f"a URL was requested that the API never returned: {api.unexpected}"


def test_the_constructed_url_detector_itself_works(http, api, tmp_path):
    """Guard-rail for the test above: a URL the API never returned is noticed, not silently served."""
    constructed = "https://alphafold.ebi.ac.uk/files/AF-P04062-F1-model_v4.cif"
    assert constructed not in api.files
    with pytest.raises(ResourceNotFound):
        fetch_structure_file(http, rogue_hit(constructed), tmp_path / "files")
    assert api.unexpected == [constructed]


def test_a_404_on_an_afdb_file_is_reported_as_a_moved_version(http, api, tmp_path):
    hit = afdb_predictions(http, h.GBA_ID)[0]
    api.files.clear()  # the model version moved on since the metadata call
    with pytest.raises(ResourceNotFound) as caught:
        fetch_structure_file(http, hit, tmp_path / "files")
    message = str(caught.value)
    assert "version moved" in message
    assert "fetch the metadata again" in message
    assert list((tmp_path / "files").iterdir()) == [], "no partial or empty file is left behind"


def test_a_404_on_afdb_metadata_means_no_model_not_an_error(http):
    assert afdb_predictions(http, "P02649") == []


def test_afdb_accepts_a_single_object_as_well_as_a_list(make_http):
    api = Api()
    api.afdb["P02649"] = h.afdb_item("AF-P02649-F1", cif_url="https://alphafold.ebi.ac.uk/files/x.cif")
    http, _ = make_http(api)
    assert [hit.identifier for hit in afdb_predictions(http, "P02649")] == ["AF-P02649-F1"]


def test_afdb_prefers_mmcif_then_pdb(make_http):
    api = Api()
    api.afdb["P02649"] = [
        h.afdb_item("AF-P02649-F1", pdb_url="https://alphafold.ebi.ac.uk/files/only.pdb", latest_version=4)
    ]
    http, _ = make_http(api)
    hit = afdb_predictions(http, "P02649")[0]
    assert (hit.file_format, hit.url) == ("pdb", "https://alphafold.ebi.ac.uk/files/only.pdb")


def test_an_afdb_url_that_is_not_https_is_not_used(make_http):
    api = Api()
    api.afdb["P02649"] = [h.afdb_item("AF-P02649-F1", cif_url="http://alphafold.ebi.ac.uk/files/x.cif")]
    http, _ = make_http(api)
    assert afdb_predictions(http, "P02649") == []


@pytest.mark.parametrize("bad", ["", "   ", "../../etc/passwd", "a/b", "x" * 41, "P04062?x=1"])
def test_an_afdb_identifier_that_is_not_an_identifier_is_refused(http, api, bad):
    with pytest.raises(ValueError, match="AlphaFold DB identifier"):
        afdb_predictions(http, bad)
    assert api.requests == []


def test_a_predicted_hit_is_titled_as_a_prediction(http):
    hit = afdb_predictions(http, h.GBA_ID)[0]
    assert hit.title == "AlphaFold DB predicted model of glucosylceramidase"
    assert hit.method == "AlphaFold prediction"


# --------------------------------------------------------------------------------------------------
# find_structures: source priority
# --------------------------------------------------------------------------------------------------


def test_experimental_entries_come_first_best_resolution_first(http):
    hits = find_structures(http, h.GBA_ID, max_results=3)
    assert [hit.identifier for hit in hits] == ["2NT0", "1OGS", AFDB_GBA_ENTRY]
    assert [hit.kind for hit in hits] == ["experimental", "experimental", "predicted"]
    assert hits[0].resolution_a == 1.8
    assert hits[1].resolution_a == 2.0
    assert hits[1].version == "1.3"


def test_the_prediction_keeps_the_last_slot_even_when_experimental_entries_fill_the_list(http, api):
    """max_results=2 leaves one slot for an experimental entry and one for the AlphaFold fallback."""
    hits = find_structures(http, h.GBA_ID, max_results=2)
    assert len(hits) == 2
    assert [hit.kind for hit in hits] == ["experimental", "predicted"]
    assert hits[-1].identifier == AFDB_GBA_ENTRY


def test_the_resolution_sort_applies_inside_what_rcsb_ranked_highest(http, api):
    """A documented limit: `max_results` cuts the RCSB relevance ranking *before* metadata is fetched.

    RCSB is asked for only as many entries as can be returned (312 entries exist for tau, and fetching
    metadata for all of them is not an option), so `resolution_a` orders the shortlist rather than every
    entry for the protein. Nothing is misstated - every hit reports its own resolution - but asking for one
    structure does not guarantee the best-resolution structure in the PDB.
    """
    one = find_structures(http, h.GBA_ID, include_predicted=False, max_results=1)
    assert [hit.identifier for hit in one] == ["1OGS"], "the first entry RCSB ranked, not the sharpest one"
    assert one[0].resolution_a == 2.0
    both = find_structures(http, h.GBA_ID, include_predicted=False, max_results=2)
    assert [hit.identifier for hit in both] == ["2NT0", "1OGS"], "with room for both, resolution decides"
    rows = [b for b in api.bodies if b][0]
    assert b'"rows":1' in rows.replace(b" ", b""), "only one entry was asked for"


def test_predictions_can_be_switched_off(http):
    hits = find_structures(http, h.GBA_ID, include_predicted=False, max_results=5)
    assert [hit.kind for hit in hits] == ["experimental", "experimental"]


def test_experimental_chains_come_from_sifts(http):
    hits = find_structures(http, h.GBA_ID, max_results=3)
    assert {hit.identifier: hit.chains for hit in hits if hit.kind == "experimental"} == {
        "1OGS": ["A", "B"],
        "2NT0": [],
    }


def test_experimental_file_url_is_the_documented_static_file_service(http):
    hits = find_structures(http, h.GBA_ID, include_predicted=False, max_results=2)
    assert [hit.url for hit in hits] == [
        "https://files.rcsb.org/download/2nt0.cif",
        "https://files.rcsb.org/download/1ogs.cif",
    ]
    assert {hit.file_format for hit in hits} == {"mmcif"}


def test_entries_without_a_resolution_sort_last(make_http):
    api = Api().seed_proteins()
    api.rcsb_search = h.rcsb_search_result("7XYZ", "1OGS")
    api.rcsb_entries["7xyz"] = h.rcsb_entry("Cryo-EM map", method="ELECTRON MICROSCOPY", resolution=None)
    api.rcsb_entries["1ogs"] = h.rcsb_entry("Crystal", resolution=2.0)
    api.pdbe_mappings["7xyz"] = h.pdbe_mappings("7xyz", h.GBA_ID, [])
    api.pdbe_mappings["1ogs"] = h.pdbe_mappings("1ogs", h.GBA_ID, [])
    http, _ = make_http(api)
    hits = find_structures(http, h.GBA_ID, include_predicted=False, max_results=5)
    assert [hit.identifier for hit in hits] == ["1OGS", "7XYZ"]
    assert hits[1].resolution_a is None


def test_no_structures_at_all_is_an_empty_list_not_an_error(make_http):
    api = Api().seed_proteins()
    http, _ = make_http(api)
    assert find_structures(http, h.APOE_ID) == []


@pytest.mark.parametrize("max_results", [0, -1, 51, 100])
def test_find_structures_validates_max_results(http, max_results):
    with pytest.raises(ValueError, match="max_results"):
        find_structures(http, h.GBA_ID, max_results=max_results)


def test_an_isoform_id_searches_experimental_entries_on_its_base_accession(http, api):
    """RCSB and SIFTS index the canonical accession, so the suffix is dropped for those calls only.

    AlphaFold DB is the exception: it serves one model per isoform, so the isoform id is asked for there
    (the test below). Verified live 2026-11-07.
    """
    find_structures(http, "P04062-1", include_predicted=True, max_results=2)
    structure_urls = [
        url for url in api.urls if "rcsb.org" in url or "/pdbe/" in url or "uniprotkb" in url
    ]
    assert structure_urls, "the experimental lookup did not happen at all"
    assert all("P04062-1" not in url for url in structure_urls)


def test_an_isoform_id_asks_alphafold_for_that_isoforms_own_model(make_http):
    """The isoform's own model is the only structure numbered in the frame the guard checked."""
    api = Api().seed_proteins()
    api.afdb["P10636-8"] = [
        h.afdb_item(
            "AF-P10636-8-F1",
            cif_url="https://alphafold.ebi.ac.uk/files/AF-P10636-8-F1-model_v6.cif",
            latest_version=6,
            description="microtubule-associated protein tau",
        )
    ]
    http, _ = make_http(api)
    hits = find_structures(http, h.TAU_ISOFORM_ID, include_predicted=True, max_results=5)
    predicted = [hit for hit in hits if hit.kind == "predicted"]
    assert [hit.identifier for hit in predicted] == ["AF-P10636-8-F1"]
    assert "NUMBERING FRAME" not in predicted[0].title, "the frames agree: nothing to label"
    assert any(url.endswith("/prediction/P10636-8") for url in api.urls)


def test_an_isoform_without_a_model_falls_back_to_canonical_and_labels_the_frame(make_http):
    """A 404 for the isoform must not end in silence: the canonical model is offered, labelled.

    Verified live 2026-11-07: `/api/prediction/P10636-99` (and P04062-9, P02649-2, Q9NZC2-7) answer 404,
    so this fallback is a real case, not a hypothetical one.
    """
    api = Api().seed_proteins()
    api.afdb[h.TAU_ID] = [
        h.afdb_item(
            "AF-P10636-F1",
            cif_url="https://alphafold.ebi.ac.uk/files/AF-P10636-F1-model_v6.cif",
            latest_version=6,
        )
    ]
    http, _ = make_http(api)
    hits = find_structures(http, h.TAU_ISOFORM_ID, include_predicted=True, max_results=5)
    predicted = [hit for hit in hits if hit.kind == "predicted"]
    assert [hit.identifier for hit in predicted] == ["AF-P10636-F1"], "the structure is still offered"
    title = predicted[0].title
    assert title.startswith("[OTHER NUMBERING FRAME:"), "a label that a cut title could hide is no label"
    assert "P10636-8" in title and "P10636," in title
    assert any(url.endswith("/prediction/P10636-8") for url in api.urls), "the isoform was tried first"


def test_an_experimental_entry_listed_for_an_isoform_is_labelled_too(http):
    """SIFTS cannot place an isoform position, so those entries carry the same warning."""
    hits = find_structures(http, "P04062-1", include_predicted=False, max_results=2)
    assert hits, "the experimental entries are still listed"
    for hit in hits:
        assert hit.title.startswith("[OTHER NUMBERING FRAME:")
        assert "all_isoforms" not in hit.title  # that detail belongs in the geometry refusal
        assert "P04062-1" in hit.title and "canonical P04062" in hit.title


def test_the_entry_in_the_requested_frame_is_offered_first(make_http):
    """AFDB returns every isoform model for a plain accession (nine for P10636, verified live).

    Only one predicted slot survives the cap, so the canonical entry must not lose it to an isoform
    model: that would hand a canonical request a structure its own frame check will refuse.
    """
    api = Api().seed_proteins()
    api.afdb[h.TAU_ID] = [
        h.afdb_item("AF-P10636-9-F1", cif_url="https://alphafold.ebi.ac.uk/files/AF-P10636-9-F1.cif"),
        h.afdb_item("AF-P10636-8-F1", cif_url="https://alphafold.ebi.ac.uk/files/AF-P10636-8-F1.cif"),
        h.afdb_item("AF-P10636-F1", cif_url="https://alphafold.ebi.ac.uk/files/AF-P10636-F1.cif"),
    ]
    http, _ = make_http(api)
    hits = find_structures(http, h.TAU_ID, include_predicted=True, max_results=3)
    assert [hit.identifier for hit in hits][0] == "AF-P10636-F1"
    assert "NUMBERING FRAME" not in hits[0].title
    # The others are still offered, and they say which frame they are in.
    assert [hit.identifier for hit in hits[1:]] == ["AF-P10636-9-F1", "AF-P10636-8-F1"]
    assert all(hit.title.startswith("[OTHER NUMBERING FRAME:") for hit in hits[1:])


def test_a_canonical_request_labels_nothing(http):
    """The accepted twin: when the frames agree no title is touched."""
    hits = find_structures(http, h.GBA_ID, include_predicted=True, max_results=5)
    assert hits
    assert all("NUMBERING FRAME" not in hit.title for hit in hits)
    assert any(hit.kind == "predicted" for hit in hits)


@pytest.mark.parametrize(
    "identifier, expected",
    [
        ("AF-P10636-F1", "P10636"),
        ("AF-P10636-8-F1", "P10636-8"),
        ("af-p10636-8-f1", "P10636-8"),
        ("AF-A0A024R161-F1", "A0A024R161"),
        ("1OGS", None),
        ("", None),
        ("AF-P10636", None),
        ("P10636-8", None),
    ],
)
def test_afdb_entry_accession_reads_the_frame_out_of_an_entry_id(identifier, expected):
    """One place reads a numbering frame out of an AFDB entry id; geometry's check uses this too."""
    assert afdb_entry_accession(identifier) == expected


def test_a_pdb_entry_with_no_title_gets_a_plain_label_not_an_invented_one(make_http):
    api = Api()
    api.rcsb_entries["1ogs"] = {"exptl": [{"method": "X-RAY DIFFRACTION"}]}
    api.pdbe_mappings["1ogs"] = h.pdbe_mappings("1ogs", h.GBA_ID, [])
    http, _ = make_http(api)
    hit = pdb_entry_hit(http, "1ogs", h.GBA_ID)
    assert hit.title == "PDB entry 1OGS"
    assert hit.resolution_a is None and hit.version is None


@pytest.mark.parametrize("bad", ["", "ogs", "1og", "1ogs1", "pdb_1234", "../1ogs", "1ogs.cif", None])
def test_a_bad_pdb_id_is_refused_before_any_request(http, api, bad):
    with pytest.raises(ValueError, match="PDB identifier"):
        pdb_entry_hit(http, bad)  # type: ignore[arg-type]
    assert api.requests == []


def test_a_missing_chain_mapping_leaves_chains_empty_instead_of_failing(make_http):
    api = Api().seed_proteins()
    api.rcsb_entries["1ogs"] = h.rcsb_entry("Crystal", resolution=2.0)
    http, _ = make_http(api)  # no pdbe_mappings entry: that call 404s
    hit = pdb_entry_hit(http, "1ogs", h.GBA_ID)
    assert hit.chains == []
    assert hit.identifier == "1OGS"


# --------------------------------------------------------------------------------------------------
# map_residue: SIFTS only, never interpolated, fail closed
# --------------------------------------------------------------------------------------------------


def test_map_residue_uses_the_sifts_offset(http):
    mappings = map_residue(http, "1ogs", h.GBA_ID, 409)
    assert len(mappings) == 1
    mapping = mappings[0]
    assert (mapping.pdb_id, mapping.chain) == ("1OGS", "A")
    assert mapping.author_residue_number == 370
    assert mapping.pdb_sequence_index == 370
    assert mapping.uniprot_position == 409
    assert mapping.residue_one_letter == "N"
    assert mapping.observed is True


def test_a_segment_whose_spans_disagree_in_length_is_dropped_not_interpolated(http, caplog):
    import logging

    caplog.set_level(logging.WARNING, logger="bioagents.structure.sources")
    chains = [mapping.chain for mapping in map_residue(http, "1ogs", h.GBA_ID, 409)]
    assert chains == ["A"], "chain B's author span is one residue short, so its offset is not constant"
    assert "not a constant offset" in caplog.text
    assert "skipping it instead of interpolating" in caplog.text


@pytest.mark.parametrize(
    "segment",
    [
        h.sifts_segment("A", unp_start=40, unp_end=536, pdb_end=400),
        h.sifts_segment("A", unp_start=536, unp_end=40),
        {**h.sifts_segment("A", unp_start=40, unp_end=536), "unp_start": "40"},
        {**h.sifts_segment("A", unp_start=40, unp_end=536), "unp_end": None},
        {**h.sifts_segment("A", unp_start=40, unp_end=536), "start": {}},
        {**h.sifts_segment("A", unp_start=40, unp_end=536), "end": "nope"},
        {**h.sifts_segment("A", unp_start=40, unp_end=536), "unp_start": True},
    ],
)
def test_an_unusable_segment_yields_no_mapping(make_http, segment):
    api = Api().seed_proteins()
    api.pdbe_mappings["1ogs"] = h.pdbe_mappings("1ogs", h.GBA_ID, [segment])
    api.pdbe_residues[("1ogs", "A")] = h.pdbe_residue_listing("1ogs", "A", [(370, "ASN", 1.0)])
    http, _ = make_http(api)
    assert map_residue(http, "1ogs", h.GBA_ID, 409) == []


def test_a_position_outside_every_segment_has_no_mapping(http):
    assert map_residue(http, "1ogs", h.GBA_ID, 10) == []
    assert map_residue(http, "2nt0", h.GBA_ID, 409) == []


def test_map_residue_fails_closed_when_the_residue_listing_call_fails(make_http):
    """No residue listing means residue "X" and observed=False, so the caller cannot trust it."""
    api = Api().seed_proteins()
    api.pdbe_mappings["1ogs"] = h.pdbe_mappings(
        "1ogs", h.GBA_ID, [h.sifts_segment("A", unp_start=40, unp_end=536)]
    )
    http, _ = make_http(api)  # no residue listing seeded: that call 404s
    mapping = map_residue(http, "1ogs", h.GBA_ID, 409)[0]
    assert mapping.residue_one_letter == "X"
    assert mapping.observed is False
    assert mapping.author_residue_number == 370, "the SIFTS offset itself is still usable"


def test_a_residue_listing_that_is_not_json_also_fails_closed(make_http):
    api = Api().seed_proteins()
    api.pdbe_mappings["1ogs"] = h.pdbe_mappings(
        "1ogs", h.GBA_ID, [h.sifts_segment("A", unp_start=40, unp_end=536)]
    )

    def respond(request: httpx.Request) -> httpx.Response:
        assert "/residue_listing/" in request.url.path
        return httpx.Response(200, text="<html>down</html>")

    api.script = [api.route, respond]
    http, _ = make_http(api)
    mapping = map_residue(http, "1ogs", h.GBA_ID, 409)[0]
    assert (mapping.residue_one_letter, mapping.observed) == ("X", False)


@pytest.mark.parametrize(
    "name, letter", [("ASN", "N"), ("MSE", "M"), ("UNK", "X"), ("", "X"), ("asn", "N"), ("DA", "X")]
)
def test_three_letter_residue_names_are_translated_or_left_unknown(make_http, name, letter):
    api = Api().seed_proteins()
    api.pdbe_mappings["1ogs"] = h.pdbe_mappings(
        "1ogs", h.GBA_ID, [h.sifts_segment("A", unp_start=40, unp_end=536)]
    )
    api.pdbe_residues[("1ogs", "A")] = h.pdbe_residue_listing("1ogs", "A", [(370, name, 1.0)])
    http, _ = make_http(api)
    assert map_residue(http, "1ogs", h.GBA_ID, 409)[0].residue_one_letter == letter


def test_an_unobserved_residue_is_reported_as_unobserved(make_http):
    api = Api().seed_proteins()
    api.pdbe_mappings["1ogs"] = h.pdbe_mappings(
        "1ogs", h.GBA_ID, [h.sifts_segment("A", unp_start=40, unp_end=536)]
    )
    api.pdbe_residues[("1ogs", "A")] = h.pdbe_residue_listing("1ogs", "A", [(370, "ASN", 0.0)])
    http, _ = make_http(api)
    mapping = map_residue(http, "1ogs", h.GBA_ID, 409)[0]
    assert mapping.observed is False
    assert mapping.residue_one_letter == "N"


def test_the_residue_listing_is_fetched_once_per_chain(make_http):
    api = Api().seed_proteins()
    segments = [
        h.sifts_segment("A", unp_start=40, unp_end=300),
        h.sifts_segment("A", unp_start=301, unp_end=536, pdb_start=262, author_start=262),
    ]
    api.pdbe_mappings["1ogs"] = h.pdbe_mappings("1ogs", h.GBA_ID, segments)
    api.pdbe_residues[("1ogs", "A")] = h.pdbe_residue_listing("1ogs", "A", [(370, "ASN", 1.0)])
    http, _ = make_http(api)
    assert len(map_residue(http, "1ogs", h.GBA_ID, 409)) == 1
    listings = [url for url in api.urls if "/residue_listing/" in url]
    assert len(listings) == 1


@pytest.mark.parametrize("position", [0, -5, 1.5, "409", True, None])
def test_map_residue_validates_the_position_before_any_request(http, api, position):
    with pytest.raises(ValueError, match="uniprot_position"):
        map_residue(http, "1ogs", h.GBA_ID, position)  # type: ignore[arg-type]
    assert api.requests == []


def test_map_residue_reads_only_the_segments_of_the_protein_it_was_asked_about(make_http):
    """A multi-protein entry must not map a UniProt position through the other protein's segment.

    Any complex -- the common case for APP, TREM2 and LRRK2 -- lists several accessions under one PDB
    entry. Chain B here carries a different protein whose segment is a different offset, so without the
    accession filter position 409 would also come back as author residue 908 of chain B: a confident
    number for the wrong chain of the wrong protein.
    """
    api = Api().seed_proteins()
    api.pdbe_mappings["1ogs"] = h.pdbe_mappings(
        "1ogs",
        {
            h.GBA_ID: [h.sifts_segment("A", unp_start=40, unp_end=536)],
            h.APOE_ID: [
                h.sifts_segment("B", unp_start=1, unp_end=500, pdb_start=500, author_start=500, entity_id=2)
            ],
        },
    )
    for chain, number in (("A", 370), ("B", 908)):
        api.pdbe_residues[("1ogs", chain)] = h.pdbe_residue_listing(
            "1ogs", chain, [(number, "ASN", 1.0)]
        )
    http, _ = make_http(api)
    mapped = map_residue(http, "1ogs", h.GBA_ID, 409)
    assert [(m.chain, m.author_residue_number) for m in mapped] == [("A", 370)]
    # And the other protein's own position is mapped through its own segment, not through GBA1's.
    other = map_residue(http, "1ogs", h.APOE_ID, 409)
    assert [(m.chain, m.author_residue_number) for m in other] == [("B", 908)]


def test_map_residue_sorts_by_chain_then_residue(make_http):
    api = Api().seed_proteins()
    segments = [
        h.sifts_segment("C", unp_start=40, unp_end=536),
        h.sifts_segment("A", unp_start=40, unp_end=536),
        h.sifts_segment("B", unp_start=40, unp_end=536),
    ]
    api.pdbe_mappings["1ogs"] = h.pdbe_mappings("1ogs", h.GBA_ID, segments)
    for chain in "ABC":
        api.pdbe_residues[("1ogs", chain)] = h.pdbe_residue_listing("1ogs", chain, [(370, "ASN", 1.0)])
    http, _ = make_http(api)
    assert [m.chain for m in map_residue(http, "1ogs", h.GBA_ID, 409)] == ["A", "B", "C"]


# --------------------------------------------------------------------------------------------------
# Downloads: host allow-list, size cap, no partial file
# --------------------------------------------------------------------------------------------------


def rogue_hit(url: str) -> StructureHit:
    return StructureHit(kind="predicted", identifier="X1", title="rogue", url=url, file_format="mmcif")


@pytest.mark.parametrize(
    "url",
    [
        "https://evil.example/AF-P04062-F1-model_v6.cif",
        "https://alphafold.ebi.ac.uk.evil.example/files/x.cif",
        "https://files.rcsb.org.evil.example/download/1ogs.cif",
        "http://files.rcsb.org/download/1ogs.cif",
        "ftp://files.rcsb.org/download/1ogs.cif",
        "https://localhost/1ogs.cif",
        "https://127.0.0.1/1ogs.cif",
        "file:///etc/passwd",
    ],
)
def test_a_file_host_outside_the_allow_list_is_refused(http, api, tmp_path, url):
    with pytest.raises(ValueError, match="not an allowed structure file host"):
        fetch_structure_file(http, rogue_hit(url), tmp_path / "files")
    assert api.requests == []
    assert list((tmp_path / "files").iterdir()) == []


def test_the_allow_list_is_the_three_services_we_use():
    assert ALLOWED_FILE_HOSTS == frozenset({"files.rcsb.org", "alphafold.ebi.ac.uk", "www.ebi.ac.uk"})


def test_a_downloaded_file_is_written_byte_for_byte_without_being_parsed(http, api, tmp_path):
    api.files[AFDB_GBA_FILE_URL] = b"\x00\x01not even text\xff"
    hit = afdb_predictions(http, h.GBA_ID)[0]
    path = fetch_structure_file(http, hit, tmp_path / "files")
    assert path.read_bytes() == b"\x00\x01not even text\xff", "this piece stores coordinates, never parses them"


def test_file_names_come_from_the_identifier_and_version_not_the_url(http, tmp_path):
    hits = find_structures(http, h.GBA_ID, max_results=3)
    predicted = fetch_structure_file(http, hits[-1], tmp_path / "files")
    experimental = fetch_structure_file(http, hits[0], tmp_path / "files")
    assert predicted.name == "AF-P04062-F1_v6.cif"
    assert experimental.name == "2NT0_v1.cif"
    assert predicted.read_bytes() == CIF_BODY


def test_the_download_size_cap_leaves_no_partial_file(make_http, tmp_path):
    api = Api().seed_proteins().seed_gba_structures()
    api.files[AFDB_GBA_FILE_URL] = b"x" * 5000
    http, _ = make_http(api, max_file_bytes=1000)
    hit = afdb_predictions(http, h.GBA_ID)[0]
    with pytest.raises(LLMBadRequestError, match="1000-byte limit"):
        fetch_structure_file(http, hit, tmp_path / "files")
    assert list((tmp_path / "files").iterdir()) == [], "neither the file nor a .part remains"


def test_a_download_timeout_leaves_no_partial_file_and_is_retried(make_http, fake_time, tmp_path):
    api = Api().seed_proteins().seed_gba_structures()
    http, _ = make_http(api)
    hit = afdb_predictions(http, h.GBA_ID)[0]
    api.script = [httpx.ReadTimeout("slow"), httpx.ReadTimeout("slow"), httpx.ReadTimeout("slow"),
                  httpx.ReadTimeout("slow")]
    with pytest.raises(LLMTimeoutError):
        fetch_structure_file(http, hit, tmp_path / "files")
    assert fake_time.sleeps == [1.0, 2.0, 4.0]
    assert list((tmp_path / "files").iterdir()) == []


def test_a_server_error_on_a_download_is_retried_then_succeeds(make_http, fake_time, tmp_path):
    api = Api().seed_proteins().seed_gba_structures()
    http, _ = make_http(api)
    hit = afdb_predictions(http, h.GBA_ID)[0]
    api.script = [httpx.Response(500, text="boom")]
    path = fetch_structure_file(http, hit, tmp_path / "files")
    assert path.read_bytes() == CIF_BODY
    assert fake_time.sleeps == [1.0]
    assert not list((tmp_path / "files").glob("*.part"))


def test_downloading_the_same_hit_twice_overwrites_atomically(http, tmp_path):
    hit = afdb_predictions(http, h.GBA_ID)[0]
    first = fetch_structure_file(http, hit, tmp_path / "files")
    second = fetch_structure_file(http, hit, tmp_path / "files")
    assert first == second
    assert sorted(p.name for p in (tmp_path / "files").iterdir()) == ["AF-P04062-F1_v6.cif"]


def test_a_hostile_identifier_cannot_escape_the_destination_directory(http, api, tmp_path):
    api.files[RCSB_1OGS_FILE_URL] = CIF_BODY
    hit = StructureHit(
        kind="experimental", identifier="../../escape", title="x", url=RCSB_1OGS_FILE_URL, file_format="mmcif"
    )
    path = fetch_structure_file(http, hit, tmp_path / "files")
    assert path.parent == (tmp_path / "files").resolve()
    assert ".." not in path.name
