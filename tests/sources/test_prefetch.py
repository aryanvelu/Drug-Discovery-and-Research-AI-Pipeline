"""Per-gene prefetch: the right sources, on its own threads, and never a raised failure.

The clients are stand-ins and the data-layer functions are replaced, because what is being tested is the
prefetch -- which sources it asks for, in what order, what it records, and what it does when one of them
fails. Each job imports its data-layer function when it runs, which is what makes replacing the function
by name enough.
"""
from __future__ import annotations

from typing import Any

import pytest

from bioagents.genomics.ids import GeneIdentity
from bioagents.sources import prefetch as pf

TREM2 = GeneIdentity(hgnc_id="HGNC:17761", symbol="TREM2", ensembl_id="ENSG00000095970",
                     uniprot_ids=["Q9NZC2"])
NO_PROTEIN = GeneIdentity(hgnc_id="HGNC:1", symbol="NOPROT", ensembl_id="ENSG00000000001", uniprot_ids=[])


class Clients:
    identity = "identity-client"
    opentargets = "opentargets-client"
    reactome_content = "reactome-client"
    chembl = "chembl-client"
    string = "string-client"


class Mapping:
    def __init__(self, ids: list[str]) -> None:
        self.string_ids = ids


@pytest.fixture
def sources(monkeypatch: pytest.MonkeyPatch) -> dict[str, list[Any]]:
    """Replace every data layer the prefetch calls; the dict records what each was asked for."""
    asked: dict[str, list[Any]] = {name: [] for name in
                                   ("identity", "opentargets", "reactome", "chembl", "string_ids", "string")}

    def identity(http: Any, term: str, **kw: Any) -> GeneIdentity | None:
        asked["identity"].append((http, term))
        return {"TREM2": TREM2, "NOPROT": NO_PROTEIN}.get(term)

    def target_profile(http: Any, ensembl_id: str, **kw: Any) -> Any:
        asked["opentargets"].append((http, ensembl_id))
        return object()

    def pathways_for_uniprot(http: Any, accession: str, **kw: Any) -> list[Any]:
        asked["reactome"].append((http, accession))
        return [object(), object()]

    def target_records(http: Any, uniprot_id: str) -> list[Any]:
        asked["chembl"].append((http, uniprot_id))
        return [{"target_chembl_id": "CHEMBL1"}]

    def resolve_string_ids(http: Any, symbols: Any, **kw: Any) -> Mapping:
        asked["string_ids"].append((http, list(symbols), kw))
        return Mapping(["9606.ENSP1"])

    def interaction_partners(http: Any, ids: Any, **kw: Any) -> list[Any]:
        asked["string"].append((http, list(ids)))
        return [object()]

    monkeypatch.setattr("bioagents.genomics.ids.resolve_gene_identity", identity)
    monkeypatch.setattr("bioagents.targets.opentargets.target_profile", target_profile)
    monkeypatch.setattr("bioagents.pathways.reactome.pathways_for_uniprot", pathways_for_uniprot)
    monkeypatch.setattr("bioagents.compounds.chembl.target_records", target_records)
    monkeypatch.setattr("bioagents.pathways.string_db.resolve_string_ids", resolve_string_ids)
    monkeypatch.setattr("bioagents.pathways.string_db.interaction_partners", interaction_partners)
    return asked


def run_prefetch(genes: list[str], **kw: Any) -> pf.GenePrefetch:
    prefetch = pf.GenePrefetch(object(), clients=Clients())
    prefetch.start(genes, **kw)
    prefetch.wait(10.0)
    return prefetch


def statuses(prefetch: pf.GenePrefetch) -> dict[str, str]:
    return {f"{o.gene}/{o.source}": o.status for o in prefetch.outcomes}


def test_one_gene_warms_every_gene_keyed_source(sources: dict[str, list[Any]]) -> None:
    prefetch = run_prefetch(["TREM2"])
    assert statuses(prefetch) == {f"TREM2/{source}": "ok" for source in pf.PREFETCH_SOURCES}
    assert sources["identity"] == [("identity-client", "TREM2")]
    assert sources["opentargets"] == [("opentargets-client", "ENSG00000095970")]
    assert sources["reactome"] == [("reactome-client", "Q9NZC2")]
    assert sources["chembl"] == [("chembl-client", "Q9NZC2")]
    assert sources["string"] == [("string-client", ["9606.ENSP1"])]


def test_a_symbol_hgnc_does_not_resolve_stops_after_the_identity_lookup(
        sources: dict[str, list[Any]]) -> None:
    prefetch = run_prefetch(["NOTAGENE"])
    assert statuses(prefetch) == {"NOTAGENE/identity": "skipped"}
    assert sources["opentargets"] == [] and sources["string"] == []


def test_a_gene_with_no_protein_skips_the_sources_that_need_one(sources: dict[str, list[Any]]) -> None:
    prefetch = run_prefetch(["NOPROT"])
    assert statuses(prefetch) == {"NOPROT/identity": "ok", "NOPROT/opentargets": "ok",
                                  "NOPROT/reactome": "skipped", "NOPROT/chembl": "skipped",
                                  "NOPROT/string": "ok"}
    assert sources["reactome"] == [] and sources["chembl"] == []


def test_one_failing_source_is_recorded_and_the_others_still_run(
        sources: dict[str, list[Any]], monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(http: Any, ensembl_id: str, **kw: Any) -> Any:
        raise RuntimeError("Open Targets is down")

    monkeypatch.setattr("bioagents.targets.opentargets.target_profile", boom)
    prefetch = run_prefetch(["TREM2"])
    assert statuses(prefetch)["TREM2/opentargets"] == "failed"
    assert statuses(prefetch)["TREM2/reactome"] == "ok" and statuses(prefetch)["TREM2/string"] == "ok"
    assert [o.detail for o in prefetch.outcomes if o.source == "opentargets"] == ["RuntimeError"]


def test_an_identity_failure_is_recorded_and_raises_nothing(
        sources: dict[str, list[Any]], monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(http: Any, term: str, **kw: Any) -> Any:
        raise RuntimeError("HGNC is down")

    monkeypatch.setattr("bioagents.genomics.ids.resolve_gene_identity", boom)
    prefetch = run_prefetch(["TREM2"])
    assert statuses(prefetch) == {"TREM2/identity": "failed"}


def test_repeated_and_blank_symbols_are_asked_for_once_and_the_rest_are_capped(
        sources: dict[str, list[Any]]) -> None:
    prefetch = pf.GenePrefetch(object(), clients=Clients())
    started = prefetch.start(["TREM2", " TREM2 ", "", "NOPROT", "NOTAGENE"], limit=2)
    prefetch.wait(10.0)
    assert started == ("TREM2", "NOPROT")
    # One thread per gene, so the two lookups are asked for in no fixed order -- only which, and how many.
    assert sorted(term for _http, term in sources["identity"]) == ["NOPROT", "TREM2"]


def test_nothing_to_prefetch_starts_no_thread(sources: dict[str, list[Any]]) -> None:
    prefetch = pf.GenePrefetch(object(), clients=Clients())
    assert prefetch.start([]) == () and prefetch.outcomes == []
    assert sources["identity"] == []


def test_a_stored_body_is_attributed_to_the_gene_being_prefetched(
        sources: dict[str, list[Any]], monkeypatch: pytest.MonkeyPatch) -> None:
    """The gene is set per job, on the job's own thread, which is the only place it can be read from."""
    seen: list[str | None] = []

    def target_profile(http: Any, ensembl_id: str, **kw: Any) -> Any:
        from bioagents.sources.cache import _GENE

        seen.append(_GENE.get())
        return object()

    monkeypatch.setattr("bioagents.targets.opentargets.target_profile", target_profile)
    run_prefetch(["TREM2"])
    assert seen == ["TREM2"]


def test_clients_that_cannot_be_built_start_nothing(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(pf, "_build_clients", lambda deps: (_ for _ in ()).throw(RuntimeError("no pool")))
    assert pf.GenePrefetch(object()).start(["TREM2"]) == ()


def test_no_test_can_build_the_real_clients_and_fetch_a_gene(sources: dict[str, list[Any]]) -> None:
    """The suite-wide fixture in tests/conftest.py, asserted where it can be seen.

    Nothing is patched here: a prefetch given no clients of its own cannot build any, so even a test that
    hands agent 19 a real client pool -- the production configuration -- reaches no source.
    """
    assert pf.GenePrefetch(object()).start(["TREM2"]) == ()
    assert sources["identity"] == []
    # The accepted twin: the prefetch still runs for a caller that brings its own clients. Waited for,
    # so its thread cannot outlive the fixture that replaced the data layers it calls.
    twin = pf.GenePrefetch(object(), clients=Clients())
    assert twin.start(["TREM2"]) == ("TREM2",)
    twin.wait(5.0)
    assert sources["identity"] == [(Clients.identity, "TREM2")]
