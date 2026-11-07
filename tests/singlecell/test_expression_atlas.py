"""Piece 5.8: CELLxGENE Gene Expression across the body (contract 17.2, 17.5) and the `expression_across_body` tool.

No network: `POST /wmg/v2/query` and `/wmg/v2/filters` are answered by an httpx.MockTransport router, HGNC by the
shared mocked handler, sleeping is a fake clock.

The default answer is built so each rule is visible in the ranking:
  brain: microglial cell 3000/5000 (0.6, api pc 0.6); macrophage 600/2000 = 0.3 with an inflated api pc 0.9;
         leukocyte 3600/6000 = 0.6, an ancestor no dataset annotates in brain (rollup only, dropped);
         CL:1001603 with no label (a redundant chain duplicate, dropped); astrocyte 150/151 with mean 50 (below the
         200-expressing-cell floor); CL:0002453 whose label is its own id (unnamed, flagged).
  lung:  alveolar macrophage 2500/5000 = 0.5 (mean 0.1); CL:0000000 300/1200 = 0.25 with mean 9.9;
         T cell 700/1000 = 0.7 but api pc 0.2 (ranking must use the lower, 0.2).
  skin:  tissue with 50 expressing cells (below the floor).
  UBERON:9999999: tissue with no label and no cell count (unresolved; since piece 9.7 never ranked, counted).
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import httpx
import pytest

from bioagents.genomics.ids import GeneIdentity
from bioagents.llm.errors import LLMBadRequestError, LLMServerError
from bioagents.llm.retry import RetryPolicy
from bioagents.singlecell import expression_atlas as ea
from bioagents.singlecell.expression_atlas import (
    ATLAS_COMMERCIAL_USE_OK,
    ATLAS_LICENCE,
    ATLAS_MIN_CELLS,
    WMG_FILTERS_URL,
    WMG_HOSTS,
    WMG_QUERY_URL,
    AtlasRefused,
    expression_across_body,
    make_atlas_client,
)
from bioagents.singlecell.tools import SingleCellSupport, make_singlecell_tools
from bioagents.tools import ToolContext
from bioagents.tools.registry import MAX_CONTENT_CHARS, ToolRegistry, strict_budget
from tests.genomics.helpers import Router
from tests.singlecell.harness import FROZEN_NOW, ScEnv
from tests.singlecell.helpers import TREM2_ENSEMBL, json_response

TREM2 = GeneIdentity(hgnc_id="HGNC:17761", symbol="TREM2", ensembl_id=TREM2_ENSEMBL)
BRAIN, LUNG, SKIN, NOLABEL = "UBERON:0000955", "UBERON:0002048", "UBERON:0002097", "UBERON:9999999"
MICROGLIA, MACRO, LEUKO, DUP, ASTRO, UNNAMED = (
    "CL:0000129", "CL:0000235", "CL:0000738", "CL:1001603", "CL:0000127", "CL:0002453")
ALV, HIGHMEAN, TCELL = "CL:0000583", "CL:0000000", "CL:0000624"
SNAP = "snap-2026-10-01"
API = "api.cellxgene.cziscience.com"
FORBIDDEN_WORDING = re.compile(r"\b(functions?\s+in|regulat\w*|role|drives?|causes?|not\s+expressed|absent)\b",
                               re.IGNORECASE)


# ------------------------------------------------------------------------------------------ payload builders


def ct(n: Any, pc: Any, me: Any = 1.0, tpc: Any = 0.01) -> dict[str, Any]:
    return {"aggregated": {"me": me, "n": n, "pc": pc, "tpc": tpc}}


def tissue(n: Any, tpc: Any, me: Any = 1.0, **cell_types: dict[str, Any]) -> dict[str, Any]:
    return {"tissue_stats": {"aggregated": {"me": me, "n": n, "tpc": tpc}}, **cell_types}


def label(name: str, total: Any) -> dict[str, Any]:
    return {"aggregated": {"name": name, "total_count": total, "order": 0}}


def default_summary() -> dict[str, Any]:
    return {
        BRAIN: tissue(5000, 0.05, **{
            MICROGLIA: ct(3000, 0.6, me=2.0), MACRO: ct(600, 0.9), LEUKO: ct(3600, 0.7), DUP: ct(3000, 0.6),
            ASTRO: ct(150, 0.99, me=50.0), UNNAMED: ct(400, 0.4)}),
        LUNG: tissue(4000, 0.08, **{ALV: ct(2500, 0.5, me=0.1), HIGHMEAN: ct(300, 0.25, me=9.9),
                                    TCELL: ct(700, 0.2)}),
        SKIN: tissue(50, 0.9),
        NOLABEL: tissue(1000, 0.01),
    }


def default_labels() -> dict[str, Any]:
    return {
        BRAIN: {"tissue_stats": label("brain", 100_000), MICROGLIA: label("microglial cell", 5000),
                MACRO: label("macrophage", 2000), LEUKO: label("leukocyte", 6000),
                ASTRO: label("astrocyte", 151), UNNAMED: label(UNNAMED, 1000)},
        LUNG: {"tissue_stats": label("lung", 50_000), ALV: label("alveolar macrophage", 5000),
               HIGHMEAN: label("cell", 1200), TCELL: label("T cell", 1000)},
        SKIN: {"tissue_stats": label("skin of body", 30_000)},
    }


ANNOTATED = {BRAIN: [MICROGLIA, MACRO, ASTRO, UNNAMED, DUP], LUNG: [ALV, HIGHMEAN, TCELL], SKIN: []}


def query_payload(*, snapshot: str | None = SNAP, gene: str = TREM2_ENSEMBL, summary: Any = None,
                  labels: Any = None, symbol: str = "TREM2") -> dict[str, Any]:
    body: dict[str, Any] = {
        "expression_summary": {gene: default_summary() if summary is None else summary},
        "term_id_labels": {"genes": [{gene: symbol}],
                           "cell_types": default_labels() if labels is None else labels},
    }
    if snapshot is not None:
        body["snapshot_id"] = snapshot
    return body


class Wmg:
    """A recording CELLxGENE Gene Expression API: query answer, per-tissue annotated cell types, snapshots."""

    def __init__(self, query: Any = None, *, annotated: dict[str, list[str]] | None = None,
                 filter_snapshots: list[str] | None = None, query_status: int = 200) -> None:
        self.query = query_payload() if query is None else query
        self.annotated = ANNOTATED if annotated is None else annotated
        self.filter_snapshots = list(filter_snapshots or [])
        self.query_status = query_status
        self.bodies: list[tuple[str, Any]] = []
        self.router = Router({f"{API}/wmg/v2/query": self._query, f"{API}/wmg/v2/filters": self._filters})

    def _query(self, request: httpx.Request) -> httpx.Response:
        self.bodies.append(("query", json.loads(request.content)))
        if self.query_status != 200:
            return httpx.Response(self.query_status)
        return json_response(self.query)

    def _filters(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        self.bodies.append(("filters", body))
        tissue_id = body["filter"]["tissue_ontology_term_ids"][0]
        snapshot = self.filter_snapshots.pop(0) if self.filter_snapshots else self.query.get("snapshot_id", SNAP)
        terms = [{cid: f"name of {cid}"} for cid in self.annotated.get(tissue_id, [])]
        return json_response({"snapshot_id": snapshot, "filter_dims": {"cell_type_terms": terms,
                                                                       "tissue_terms": [{tissue_id: "t"}]}})

    def count(self, kind: str) -> int:
        return sum(1 for k, _ in self.bodies if k == kind)


class FakeSleep:
    def __init__(self) -> None:
        self.calls: list[float] = []

    def __call__(self, seconds: float) -> None:
        self.calls.append(seconds)


def client(tmp_path: Path, wmg: Wmg, sleep: FakeSleep | None = None):
    return make_atlas_client(tmp_path / "wmg-cache", transport=httpx.MockTransport(wmg.router),
                             retry=RetryPolicy(max_attempts=2), sleep=sleep or FakeSleep())


def run(tmp_path: Path, wmg: Wmg | None = None, **kw: Any):
    wmg = wmg or Wmg()
    http = client(tmp_path, wmg)
    try:
        return expression_across_body(http, TREM2, **kw), wmg
    finally:
        http.close()


def row(result, cell_type_id: str, tissue_id: str | None = None):
    return next(r for r in result.top_cell_types
                if r.cell_type_id == cell_type_id and (tissue_id is None or r.tissue_id == tissue_id))


# ------------------------------------------------------------------------------------------ request shape and hosts


def test_the_query_and_filters_bodies_are_the_verified_shapes(tmp_path):
    result, wmg = run(tmp_path)
    assert result.status == "ok"
    kind, body = wmg.bodies[0]
    assert kind == "query"
    # Contract 19.7 amendment: healthy donors only (PATO:0000461, 'normal') by default, on the query...
    assert body == {"filter": {"gene_ontology_term_ids": [TREM2_ENSEMBL], "organism_ontology_term_id":
                               "NCBITaxon:9606", "disease_ontology_term_ids": ["PATO:0000461"]},
                    "is_rollup": True}
    filters = [b for k, b in wmg.bodies if k == "filters"]
    assert filters and all(b["filter"]["organism_ontology_term_id"] == "NCBITaxon:9606" for b in filters)
    assert all(len(b["filter"]["tissue_ontology_term_ids"]) == 1 for b in filters)
    # ...and on every annotation lookup, so the within-tissue view matches the rows it checks.
    for b in filters:
        assert b == {"filter": {"gene_ontology_term_ids": [TREM2_ENSEMBL], "organism_ontology_term_id":
                                "NCBITaxon:9606", "tissue_ontology_term_ids": b["filter"]["tissue_ontology_term_ids"],
                                "disease_ontology_term_ids": ["PATO:0000461"]}}
    assert all(r.method == "POST" for r in wmg.router.requests)


def test_only_the_cellxgene_api_host_is_allowed():
    assert WMG_HOSTS == frozenset({"api.cellxgene.cziscience.com"})
    assert WMG_QUERY_URL.startswith("https://api.cellxgene.cziscience.com/")
    assert WMG_FILTERS_URL.startswith("https://api.cellxgene.cziscience.com/")


@pytest.mark.parametrize("url", [
    "https://evil.example.org/wmg/v2/query",
    "http://api.cellxgene.cziscience.com/wmg/v2/query",
    "https://api.cellxgene.cziscience.com.evil.org/wmg/v2/query",
    "https://datasets.cellxgene.cziscience.com/wmg/v2/query",
    "https://rest.genenames.org/fetch/symbol/TREM2",
])
def test_a_post_to_any_other_host_or_scheme_is_refused_before_any_request(tmp_path, url):
    wmg = Wmg()
    http = client(tmp_path, wmg)
    try:
        with pytest.raises(ValueError):
            http.post_json(url, {"filter": {}})
    finally:
        http.close()
    assert wmg.router.requests == []


def test_server_errors_are_retried_with_backoff_then_raised(tmp_path):
    wmg = Wmg(query_status=500)
    sleep = FakeSleep()
    http = client(tmp_path, wmg, sleep)
    try:
        with pytest.raises(LLMServerError):
            expression_across_body(http, TREM2)
    finally:
        http.close()
    assert wmg.count("query") == 2 and len(sleep.calls) >= 1


def test_a_client_error_is_not_retried(tmp_path):
    wmg = Wmg(query_status=404)
    http = client(tmp_path, wmg)
    try:
        with pytest.raises(LLMBadRequestError):
            expression_across_body(http, TREM2)
    finally:
        http.close()
    assert wmg.count("query") == 1


@pytest.mark.parametrize("ensembl", ["", "TREM2", "ENSMUSG00000023992", "ENSG0000009597", "ENSG000000959700"])
def test_a_gene_without_a_human_ensembl_id_is_refused_before_any_request(tmp_path, ensembl):
    wmg = Wmg()
    http = client(tmp_path, wmg)
    try:
        with pytest.raises(AtlasRefused):
            expression_across_body(http, GeneIdentity(hgnc_id="HGNC:1", symbol="X", ensembl_id=ensembl))
    finally:
        http.close()
    assert wmg.router.requests == []


def test_a_versioned_ensembl_id_is_sent_unversioned(tmp_path):
    wmg = Wmg()
    http = client(tmp_path, wmg)
    try:
        result = expression_across_body(http, TREM2.model_copy(update={"ensembl_id": TREM2_ENSEMBL + ".17"}))
    finally:
        http.close()
    assert result.gene_ensembl_id == TREM2_ENSEMBL
    assert wmg.bodies[0][1]["filter"]["gene_ontology_term_ids"] == [TREM2_ENSEMBL]


# ------------------------------------------------------------------------------------------ parsing and ranking


def test_labels_and_symbol_come_from_term_id_labels(tmp_path):
    result, _ = run(tmp_path)
    assert result.source_symbol == "TREM2"
    tissues = {t.tissue_id: t for t in result.top_tissues}
    assert tissues[BRAIN].tissue_label == "brain" and tissues[BRAIN].label_resolved is True
    assert tissues[BRAIN].n_cells == 100_000 and tissues[BRAIN].frac_expressing == 0.05
    assert row(result, MICROGLIA).tissue_label == "brain"
    assert row(result, MICROGLIA).cell_type_label == "microglial cell"


def test_frac_expressing_is_n_over_n_cells_computed_in_code_with_the_api_pc_beside_it(tmp_path):
    result, _ = run(tmp_path)
    macro = row(result, MACRO)
    assert macro.frac_expressing == pytest.approx(600 / 2000)
    assert macro.api_pc == 0.9 and macro.denominator_mismatch is True
    assert macro.rank_fraction == pytest.approx(0.3)
    microglia = row(result, MICROGLIA)
    assert microglia.frac_expressing == pytest.approx(0.6) and microglia.denominator_mismatch is False


def test_ranking_uses_the_lower_of_our_fraction_and_the_api_pc(tmp_path):
    result, _ = run(tmp_path)
    order = [(r.tissue_id, r.cell_type_id) for r in result.top_cell_types]
    assert order == [(BRAIN, MICROGLIA), (LUNG, ALV), (BRAIN, UNNAMED), (BRAIN, MACRO), (LUNG, HIGHMEAN),
                     (LUNG, TCELL)]
    tcell = row(result, TCELL)
    # n / n_cells is 0.7 (it would rank first), but the API's own fraction is 0.2: the lower one is used.
    assert tcell.frac_expressing == pytest.approx(0.7) and tcell.api_pc == 0.2
    assert tcell.denominator_mismatch is True


def test_a_high_mean_row_never_outranks_a_higher_fraction(tmp_path):
    result, _ = run(tmp_path)
    order = [r.cell_type_id for r in result.top_cell_types]
    assert order.index(ALV) < order.index(HIGHMEAN)  # mean 0.1 at 0.5 beats mean 9.9 at 0.25
    assert ASTRO not in order  # mean 50 at 99% of 151 cells, but only 150 expressing cells: below the floor


def test_the_floor_is_on_expressing_cells_and_small_rows_are_counted_not_ranked(tmp_path):
    result, _ = run(tmp_path)
    assert result.min_expressing_cells == ATLAS_MIN_CELLS == 200
    assert result.counts["cell_type_rows_below_floor"] == 1
    assert result.counts["tissues_below_floor"] == 1
    assert SKIN not in {t.tissue_id for t in result.top_tissues}
    assert all(r.n_expressing >= 200 for r in result.top_cell_types)
    assert any("fewer than 200 expressing cells" in n for n in result.notes)


def test_a_row_at_exactly_the_floor_is_kept(tmp_path):
    summary = default_summary()
    summary[LUNG][ALV] = ct(200, 0.04)
    result, _ = run(tmp_path, Wmg(query_payload(summary=summary)))
    assert row(result, ALV).n_expressing == 200


def test_a_lower_floor_lets_the_small_row_in(tmp_path):
    result, _ = run(tmp_path, min_cells=100)
    assert row(result, ASTRO).frac_expressing == pytest.approx(150 / 151)


def test_unlabelled_duplicates_and_rollup_only_ancestors_are_removed(tmp_path):
    result, wmg = run(tmp_path)
    ids = {r.cell_type_id for r in result.top_cell_types}
    assert DUP not in ids and LEUKO not in ids
    assert result.counts["cell_type_rows_unlabelled_duplicates_dropped"] == 1
    assert result.counts["cell_type_rows_rollup_only_dropped"] == 1
    assert set(result.tissues_checked_for_annotation) == {BRAIN, LUNG}
    assert any("descendants" in n for n in result.notes)


def test_a_row_with_more_expressing_cells_than_cells_is_never_ranked(tmp_path):
    summary = default_summary()
    summary[LUNG][ALV] = ct(6000, 0.5)  # 6000 expressing of 5000 cells
    result, _ = run(tmp_path, Wmg(query_payload(summary=summary)))
    assert ALV not in {r.cell_type_id for r in result.top_cell_types}


@pytest.mark.parametrize("bad", [True, "300", None, -5, 3.5, float("nan")])
def test_a_row_with_a_non_integer_count_is_skipped_never_filled_in(tmp_path, bad):
    summary = default_summary()
    summary[LUNG][ALV] = ct(bad, 0.5)
    result, _ = run(tmp_path, Wmg(query_payload(summary=summary)))
    assert ALV not in {r.cell_type_id for r in result.top_cell_types}


def test_a_tissue_with_more_expressing_cells_than_cells_is_never_ranked(tmp_path):
    # The cell-type rows have this guard (n > total is skipped); a tissue row must not slip through either.
    summary = default_summary()
    summary[SKIN] = tissue(40_000, 0.95)  # skin's label says 30,000 cells in total
    result, _ = run(tmp_path, Wmg(query_payload(summary=summary)))
    assert SKIN not in {t.tissue_id for t in result.top_tissues}, [t.model_dump() for t in result.top_tissues]


@pytest.mark.parametrize("tpc", [1.7, -0.2])
def test_a_tissue_fraction_outside_zero_to_one_is_never_ranked_or_stated(tmp_path, tpc):
    summary = default_summary()
    summary[SKIN] = tissue(900, tpc)
    result, _ = run(tmp_path, Wmg(query_payload(summary=summary)))
    assert SKIN not in {t.tissue_id for t in result.top_tissues}
    assert not any("170.0%" in s or "-20.0%" in s for s in result.statements)


def test_an_ontology_id_given_as_its_own_label_is_flagged(tmp_path):
    result, _ = run(tmp_path)
    unnamed = row(result, UNNAMED)
    assert unnamed.label_resolved is False and unnamed.cell_type_label == UNNAMED
    statement = next(s for s in result.statements if UNNAMED in s)
    assert "an ontology id; CELLxGENE gave no name" in statement
    assert row(result, MICROGLIA).label_resolved is True


def test_a_tissue_without_a_label_keeps_its_id_and_is_flagged(tmp_path):
    # NOLABEL has no term_id_labels entry, so neither a name nor a cell count: since piece 9.7 it cannot be shown
    # to clear the tissue-cell floor, so it is never ranked and is counted, not silently dropped.
    result, _ = run(tmp_path)
    assert NOLABEL not in {t.tissue_id for t in result.top_tissues}
    assert result.counts["tissues_without_cell_count"] == 1
    # The parser still keeps its id as the label and flags it (what this test checked before 9.7).
    parsed, _ = ea.parse_tissues(default_summary(), default_labels())
    nolabel = next(t for t in parsed if t.tissue_id == NOLABEL)
    assert nolabel.tissue_label == NOLABEL and nolabel.label_resolved is False and nolabel.n_cells is None
    assert nolabel.wilson_lower_95 is None


def test_a_tissue_without_a_name_but_with_a_cell_count_keeps_its_id_flagged_and_is_ranked(tmp_path):
    summary = default_summary()
    summary[NOLABEL] = tissue(1000, 0.1)
    labels = default_labels()
    labels[NOLABEL] = {"tissue_stats": {"aggregated": {"total_count": 10_000}}}  # a count, no name
    result, _ = run(tmp_path, Wmg(query_payload(summary=summary, labels=labels)))
    nolabel = next(t for t in result.top_tissues if t.tissue_id == NOLABEL)
    assert nolabel.tissue_label == NOLABEL and nolabel.label_resolved is False and nolabel.n_cells == 10_000
    assert result.counts["tissues_without_cell_count"] == 0


def test_tissues_are_ranked_by_wilson_lower_bound_above_the_tissue_cell_floor(tmp_path):
    # Piece 9.7: by Wilson lower bound (lung 4,000/50,000 above brain 5,000/100,000), never by raw fraction; skin
    # is under the 200-expressing-cell floor, NOLABEL has no cell count (excluded and counted).
    result, _ = run(tmp_path)
    assert [t.tissue_id for t in result.top_tissues] == [LUNG, BRAIN]
    lung, brain = result.top_tissues
    assert lung.wilson_lower_95 == pytest.approx(ea.wilson_lower_bound(4000, 50_000))
    assert brain.wilson_lower_95 == pytest.approx(ea.wilson_lower_bound(5000, 100_000))
    assert lung.wilson_lower_95 > brain.wilson_lower_95
    assert result.counts["tissues_without_cell_count"] == 1
    assert result.counts["tissues_below_tissue_cell_floor"] == 0
    assert result.counts["tissues_below_floor"] == 1


@pytest.mark.parametrize("top_n", [0, 26, -1, True, 2.0, "10"])
def test_top_n_outside_one_to_twenty_five_is_refused(tmp_path, top_n):
    wmg = Wmg()
    http = client(tmp_path, wmg)
    try:
        with pytest.raises(ValueError):
            expression_across_body(http, TREM2, top_n=top_n)
    finally:
        http.close()
    assert wmg.router.requests == []


def test_top_n_limits_both_lists(tmp_path):
    result, _ = run(tmp_path, top_n=2)
    assert len(result.top_cell_types) == 2 and len(result.top_tissues) == 2


def test_the_annotation_check_budget_stops_the_list_and_says_so(tmp_path):
    result, wmg = run(tmp_path, max_filter_calls=1)
    assert {r.tissue_id for r in result.top_cell_types} == {BRAIN}  # lung was never checked, so never listed
    assert wmg.count("filters") == 1
    assert any("annotation check is limited to 1" in r for r in result.reasons)


# ------------------------------------------------------------------------------------------ snapshot rules


def test_the_snapshot_id_is_recorded_on_the_result_and_in_every_statement(tmp_path):
    result, _ = run(tmp_path)
    assert result.snapshot_id == SNAP
    assert result.statements and all(SNAP in s for s in result.statements)


def test_a_filters_answer_from_another_snapshot_is_asked_again_and_used_when_it_matches(tmp_path):
    wmg = Wmg(filter_snapshots=["snap-old", SNAP])
    result, _ = run(tmp_path, wmg)
    assert result.status == "ok"
    first_tissue = wmg.bodies[1][1]["filter"]["tissue_ontology_term_ids"][0]
    assert wmg.bodies[2][0] == "filters"
    assert wmg.bodies[2][1]["filter"]["tissue_ontology_term_ids"][0] == first_tissue


def test_a_filters_answer_still_from_another_snapshot_refuses(tmp_path):
    wmg = Wmg(filter_snapshots=["snap-old", "snap-old"])
    with pytest.raises(AtlasRefused, match="different CELLxGENE snapshot"):
        run(tmp_path, wmg)
    assert wmg.count("filters") == 2


def test_a_query_answer_without_a_snapshot_is_refused_and_never_cached(tmp_path):
    wmg = Wmg(query_payload(snapshot=None))
    http = client(tmp_path, wmg)
    try:
        for _ in range(2):
            with pytest.raises(ValueError, match="snapshot_id"):
                expression_across_body(http, TREM2)
    finally:
        http.close()
    assert wmg.count("query") == 2  # asked again: nothing was cached
    assert list((tmp_path / "wmg-cache").glob("*.body")) == []


def test_an_answer_with_a_snapshot_is_cached_and_reused(tmp_path):
    wmg = Wmg()
    http = client(tmp_path, wmg)
    try:
        first = expression_across_body(http, TREM2)
        n_requests = len(wmg.router.requests)
        second = expression_across_body(http, TREM2)
    finally:
        http.close()
    assert len(wmg.router.requests) == n_requests  # served from the cache
    assert first.model_dump() == second.model_dump()


@pytest.mark.parametrize("snapshot", ["", 12345, None])
def test_post_json_caches_only_answers_that_name_a_snapshot(tmp_path, snapshot):
    payload = {"snapshot_id": snapshot, "expression_summary": {}}
    wmg = Wmg(payload)
    http = client(tmp_path, wmg)
    try:
        http.post_json(WMG_QUERY_URL, {"x": 1})
        http.post_json(WMG_QUERY_URL, {"x": 1})
    finally:
        http.close()
    if snapshot:
        assert wmg.count("query") == 1
    else:
        assert wmg.count("query") == 2
        assert list((tmp_path / "wmg-cache").glob("*.body")) == []


# ------------------------------------------------------------------------------------------ not found, wrong gene


@pytest.mark.parametrize("summary", [{}, None])
def test_a_gene_the_source_does_not_list_is_not_found_in_source_never_not_expressed(tmp_path, summary):
    payload = query_payload()
    payload["expression_summary"] = {} if summary == {} else {TREM2_ENSEMBL: {}}
    result, wmg = run(tmp_path, Wmg(payload))
    assert result.status == "not_found_in_source"
    assert result.top_cell_types == [] and result.top_tissues == [] and result.statements == []
    text = " ".join(result.reasons)
    assert "says nothing about whether the gene is expressed" in text
    assert not re.search(r"\b(is|are)\s+not\s+expressed\b|\babsent\b", text, re.IGNORECASE)
    assert result.snapshot_id == SNAP and result.evidence_tier == "database"
    assert wmg.count("filters") == 0


def test_an_answer_about_another_gene_is_refused(tmp_path):
    with pytest.raises(AtlasRefused, match="not the gene asked for"):
        run(tmp_path, Wmg(query_payload(gene="ENSG00000130203")))


def test_an_answer_that_mixes_the_asked_gene_with_another_is_refused(tmp_path):
    payload = query_payload()
    payload["expression_summary"]["ENSG00000130203"] = default_summary()
    with pytest.raises(AtlasRefused):
        run(tmp_path, Wmg(payload))


def test_a_different_source_symbol_is_noted_beside_the_hgnc_symbol(tmp_path):
    result, _ = run(tmp_path, Wmg(query_payload(symbol="TREM-2")))
    assert result.source_symbol == "TREM-2"
    assert any("CELLxGENE names this gene 'TREM-2'" in n for n in result.notes)
    assert all(s.startswith("TREM2 ") for s in result.statements)


# ------------------------------------------------------------------------------------------ wording and labels


def test_statements_are_descriptive_and_never_claim_function(tmp_path):
    result, _ = run(tmp_path)
    assert result.statements
    for statement in result.statements:
        assert " is detected in " in statement
        assert not FORBIDDEN_WORDING.search(statement), statement
    microglia = next(s for s in result.statements if "'microglial cell'" in s)
    assert "60.0% of cells labelled 'microglial cell' in brain" in microglia
    assert "3,000 of 5,000 cells" in microglia


def test_the_result_is_database_tier_with_commercial_use_not_allowed(tmp_path):
    result, _ = run(tmp_path)
    assert result.evidence_tier == "database"
    assert result.commercial_use_ok is False and ATLAS_COMMERCIAL_USE_OK is False
    assert result.licence == ATLAS_LICENCE and "Commercial use not verified" in ATLAS_LICENCE
    assert any("not found in this source, never 'not expressed'" in n for n in result.notes)
    assert any("ln(CPTT+1)" in n and "expressing cells only" in n for n in result.notes)


# ------------------------------------------------------------------------------------------ the tool


class AtlasToolEnv:
    def __init__(self, tmp_path: Path, wmg: Wmg | None = None) -> None:
        self.env = ScEnv(tmp_path, records=[])
        self.wmg = wmg or Wmg()
        self.atlas = make_atlas_client(tmp_path / "wmg-cache", transport=httpx.MockTransport(self.wmg.router),
                                       retry=RetryPolicy(max_attempts=2), sleep=self.env.fake.sleep)
        support = SingleCellSupport(self.env.http, self.env.cxg_http, self.env.cache_dir, self.env.settings,
                                    atlas_http=self.atlas, now=lambda: FROZEN_NOW)
        self.registry = ToolRegistry()
        for tool in make_singlecell_tools(support):
            self.registry.register(tool)

    def run(self, args: Any):
        try:
            return self.registry.execute("expression_across_body", args, ToolContext(run_id="run-atlas"))
        finally:
            self.atlas.close()
            self.env.close()


def test_the_tool_answers_with_status_first_snapshot_in_provenance_and_database_tier(tmp_path):
    env = AtlasToolEnv(tmp_path)
    result = env.run({"gene": "TREM2", "top_n": 10})
    assert result.ok
    out = json.loads(result.content)
    assert list(out)[:6] == ["status", "reasons", "evidence_tier", "licence", "commercial_use_ok", "provenance"]
    assert out["status"] == "ok" and out["evidence_tier"] == "database"
    assert out["licence"] == ATLAS_LICENCE and out["commercial_use_ok"] is False
    assert out["snapshot_id"] == SNAP and out["provenance"]["snapshot_id"] == SNAP
    assert out["provenance"]["endpoint"] == WMG_QUERY_URL
    assert out["gene"]["hgnc_id"] == "HGNC:17761" and out["gene"]["cellxgene_symbol"] == "TREM2"
    assert out["top_cell_types"][0]["cell_type_id"] == MICROGLIA


def test_a_huge_answer_still_fits_the_budget_as_valid_json(tmp_path):
    summary: dict[str, Any] = {}
    labels: dict[str, Any] = {}
    annotated: dict[str, list[str]] = {}
    for t in range(400):
        tid = f"UBERON:{1000000 + t:07d}"
        cells = {f"CL:{2000000 + c:07d}": ct(5000 + c, 0.5 - c / 1000) for c in range(30)}
        summary[tid] = tissue(9000 + t, 0.3 + t / 10_000, **cells)
        labels[tid] = {"tissue_stats": label("a tissue with a really rather long descriptive name " * 3, 10**6),
                       **{cid: label("a cell type with a long descriptive name " * 3, 10_000) for cid in cells}}
        annotated[tid] = list(cells)
    env = AtlasToolEnv(tmp_path, Wmg(query_payload(summary=summary, labels=labels), annotated=annotated))
    result = env.run({"gene": "TREM2", "top_n": 25})
    assert result.ok
    assert len(result.content) <= MAX_CONTENT_CHARS
    out = json.loads(result.content)  # valid JSON: never cut mid-way
    assert list(out)[0] == "status" and out["status"] == "ok"
    assert out["snapshot_id"] == SNAP


def test_an_unknown_gene_is_not_found_in_source_and_the_atlas_is_never_asked(tmp_path):
    env = AtlasToolEnv(tmp_path)
    result = env.run({"gene": "NOTAGENE1", "top_n": 10})
    out = json.loads(result.content)
    assert result.ok and out["status"] == "not_found_in_source"
    assert "says nothing about whether the gene is expressed" in out["reasons"][0]
    assert env.wmg.router.requests == []


def test_a_server_failure_is_an_error_result_not_an_exception(tmp_path):
    env = AtlasToolEnv(tmp_path, Wmg(query_status=503))
    result = env.run({"gene": "TREM2", "top_n": 10})
    assert result.ok
    out = json.loads(result.content)
    assert out["status"] == "error" and "LLMServerError" in out["reasons"][0]
    assert out["evidence_tier"] == "database" and out["commercial_use_ok"] is False


def test_a_snapshot_mismatch_is_a_refused_result(tmp_path):
    env = AtlasToolEnv(tmp_path, Wmg(filter_snapshots=["snap-old", "snap-older"]))
    out = json.loads(env.run({"gene": "TREM2", "top_n": 10}).content)
    assert out["status"] == "refused" and "different CELLxGENE snapshot" in out["reasons"][0]
    assert "top_cell_types" not in out


def test_a_source_without_the_gene_is_not_found_in_source_through_the_tool(tmp_path):
    payload = query_payload()
    payload["expression_summary"] = {}
    out = json.loads(AtlasToolEnv(tmp_path, Wmg(payload)).run({"gene": "TREM2", "top_n": 10}).content)
    assert out["status"] == "not_found_in_source" and out["top_cell_types"] == []
    assert out["snapshot_id"] == SNAP


@pytest.mark.parametrize("args", [
    {"gene": "TREM2", "top_n": 0},
    {"gene": "TREM2", "top_n": 26},
    {"gene": "TREM2", "top_n": "10"},
    {"gene": "TREM2", "top_n": True},
    {"gene": "TREM2", "top_n": 10.0},
    {"gene": "TREM2"},
    {"top_n": 10},
    {"gene": "TREM2", "top_n": 10, "url": "https://evil.example"},
    {"gene": "TREM2", "top_n": 10, "organism": "NCBITaxon:10090"},
    {"gene": "../../etc/passwd", "top_n": 10},
    {"gene": "TREM2 OR 1=1", "top_n": 10},
    {"gene": "", "top_n": 10},
    {"gene": ["TREM2"], "top_n": 10},
])
def test_bad_arguments_are_rejected_before_any_request(tmp_path, args):
    env = AtlasToolEnv(tmp_path)
    result = env.run(args)
    assert not result.ok and result.error_kind == "invalid_arguments"
    assert env.wmg.router.requests == [] and env.env.api.requests == []


def test_the_tool_is_strict_and_the_registry_fits_the_budget(tmp_path):
    env = AtlasToolEnv(tmp_path)
    specs = env.registry.specs()
    env.atlas.close()
    env.env.close()
    by_name = {s.name: s for s in specs}
    assert by_name["expression_across_body"].strict is True
    assert by_name["compare_cell_types"].strict is True
    assert strict_budget(specs).fits
    schema = by_name["expression_across_body"].input_schema
    assert schema["additionalProperties"] is False and set(schema["required"]) == {"gene", "top_n"}


def test_the_default_support_builds_its_atlas_client_under_the_cache_dir_with_the_allow_list(tmp_path):
    env = ScEnv(tmp_path, records=[])
    try:
        atlas = env.support.atlas_client()
        assert atlas is env.support.atlas_client()  # built once
        with pytest.raises(ValueError, match="host not allowed"):
            atlas.post_json("https://rest.genenames.org/x", {})
        atlas.close()
    finally:
        env.close()
    assert ea.ATLAS_CACHE_TTL_S > 0
