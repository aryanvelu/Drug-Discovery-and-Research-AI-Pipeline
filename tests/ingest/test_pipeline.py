"""The deterministic ingest pipeline (contract 12.2) with fakes: no network, no database, no LLM.

Everything but the edges is real: the real PubMed/PMC parsers, chunker, tagger and store SQL builders run; only
HTTP (httpx.MockTransport), the connection (FakeStore) and the embedder are faked.
"""
from __future__ import annotations

import json
from typing import Any

import httpx
import psycopg
import pytest

from bioagents.config import EARLIEST_PUB_YEAR, EMBEDDING_DIM, MAX_RESULTS_CAP, MIN_PUB_YEAR
from bioagents.ingest import IngestReport, build_gene_query, ingest_gene, ingest_query
from bioagents.ingest import pipeline as pipeline_module
from bioagents.ingest.pipeline import DISEASE_SCOPE, HUMAN_SCOPE_EXCLUSION
from bioagents.literature import pubmed as pubmed_module
from bioagents.retrieval.guard import verify_quote
from bioagents.steplog import MemorySink, StepLogger
from tests.ingest.helpers import (
    CC_BY,
    BadLengthEmbedder,
    CountingEmbedder,
    FakeNCBI,
    FakeStore,
    abstract_xml,
    jats_body,
    paper,
    xml_response,
)
from tests.literature.helpers import esearch_xml, pubmed_set
from tests.retrieval.helpers import FakeConnection

QUERY = '("LRRK2"[Title/Abstract]) AND (Alzheimer*[Title/Abstract])'
ABSTRACT = "LRRK2 levels were elevated in patient cerebrospinal fluid samples."


class Run:
    """One ingest_query call with a fake NCBI service and a fake document store."""

    def __init__(
        self,
        make_ncbi: Any,
        *,
        papers: list[str] | None = None,
        search_ids: list[str] | None = None,
        store: FakeStore | None = None,
        embedder: Any = None,
        query: Any = QUERY,
        max_results: int = 10,
        min_year: int = MIN_PUB_YEAR,
        logger: StepLogger | None = None,
        **service: Any,
    ) -> None:
        if papers is not None:
            service.setdefault("articles", pubmed_set(*papers))
        if search_ids is not None:
            service.setdefault("search_ids", search_ids)
        self.store = store if store is not None else FakeStore()
        self.conn = FakeConnection(self.store)
        self.client, self.ncbi = make_ncbi(**service)
        self.embedder = embedder if embedder is not None else CountingEmbedder()
        self.report = ingest_query(
            self.conn, self.client, self.embedder, query,
            max_results=max_results, min_year=min_year, logger=logger,
        )

    @property
    def documents(self) -> list[dict[str, Any]]:
        return self.store.documents

    @property
    def chunks(self) -> list[dict[str, Any]]:
        return self.store.chunks


def one_paper(make_ncbi: Any, **kwargs: Any) -> Run:
    return Run(make_ncbi, papers=[paper("40000001", abstract=ABSTRACT)], search_ids=["40000001"], **kwargs)


# ============================================================================== build_gene_query


def test_the_gene_query_covers_symbol_aliases_disease_and_human_scope() -> None:
    query = build_gene_query("LRRK2", ["PARK8"])
    assert query.startswith('("LRRK2"[Title/Abstract] OR "PARK8"[Title/Abstract])')
    assert DISEASE_SCOPE in query
    assert query.endswith(HUMAN_SCOPE_EXCLUSION)
    assert "animals[MeSH Terms] NOT humans[MeSH Terms]" in query


def test_a_gene_without_aliases_still_builds_a_query() -> None:
    assert build_gene_query("APOE").startswith('("APOE"[Title/Abstract])')


def test_terms_that_differ_only_in_case_are_not_repeated() -> None:
    gene_clause = build_gene_query("APOE", ["ApoE", "apoe", "APOE4"]).split(" AND (")[0]
    assert gene_clause == '("APOE"[Title/Abstract] OR "APOE4"[Title/Abstract])'  # PubMed is case-insensitive


@pytest.mark.parametrize("term", ['APOE"', "APOE[Title]", "(APOE)", "APOE]", "", "   ", None, 7, ["APOE"]])
def test_terms_that_could_change_the_query_meaning_are_refused(term) -> None:
    with pytest.raises(ValueError):
        build_gene_query("APOE", [term])
    with pytest.raises(ValueError):
        build_gene_query(term)


def test_terms_are_trimmed_but_otherwise_untouched() -> None:
    assert '"alpha-synuclein"[Title/Abstract]' in build_gene_query(" alpha-synuclein ")


# ============================================================================== argument validation


@pytest.mark.parametrize("max_results", [0, -1, MAX_RESULTS_CAP + 1, 10**6, True, False, 3.0, "3", None])
def test_max_results_outside_one_to_the_cap_is_refused_before_any_request(make_ncbi, max_results) -> None:
    client, service = make_ncbi()
    with pytest.raises(ValueError, match="max_results"):
        ingest_query(FakeConnection(FakeStore()), client, CountingEmbedder(), QUERY, max_results=max_results)
    assert service.requests == []


@pytest.mark.parametrize("max_results", [1, 11, 100, MAX_RESULTS_CAP])
def test_max_results_inside_the_cap_reaches_the_search(make_ncbi, max_results) -> None:
    run = Run(make_ncbi, search_ids=[], max_results=max_results)
    assert run.ncbi.calls("esearch.fcgi", "pubmed")[0]["retmax"] == str(max_results)
    assert run.report.failures == []


@pytest.mark.parametrize("query", ["", "   ", "\n", None, 42, ["a query"]])
def test_an_empty_or_non_string_query_is_refused(make_ncbi, query) -> None:
    client, service = make_ncbi()
    with pytest.raises(ValueError, match="query"):
        ingest_query(FakeConnection(FakeStore()), client, CountingEmbedder(), query)
    assert service.requests == []


def test_the_cap_has_one_definition_shared_by_the_pipeline_and_the_search() -> None:
    """Both modules read `config.MAX_RESULTS_CAP`; a local copy that drifted from it would fail here."""
    assert pipeline_module.MAX_RESULTS_CAP == MAX_RESULTS_CAP
    assert pubmed_module.MAX_RESULTS_CAP == MAX_RESULTS_CAP


# ============================================================================== year and count limits


def test_the_publication_year_floor_is_part_of_the_search(make_ncbi) -> None:
    run = one_paper(make_ncbi)
    (search,) = run.ncbi.calls("esearch.fcgi", "pubmed")
    assert search["mindate"] == str(MIN_PUB_YEAR) and search["datetype"] == "pdat"
    assert search["term"] == QUERY and search["retmax"] == "10"


def test_a_paper_published_before_the_floor_is_dropped_after_parsing(make_ncbi) -> None:
    """The year limit is enforced again on the parsed record, not only in the query."""
    run = Run(
        make_ncbi,
        papers=[paper("40000001", abstract=ABSTRACT, year=str(MIN_PUB_YEAR - 1))],
        search_ids=["40000001"],
    )
    assert run.report.found == 1
    assert run.report.new_documents == 0 and run.report.chunks == 0
    assert run.documents == [] and run.chunks == []
    assert run.embedder.calls == []  # nothing is embedded for a paper outside the scope


def test_a_paper_from_the_floor_year_is_still_inside_the_scope(make_ncbi) -> None:
    run = Run(
        make_ncbi, papers=[paper("40000001", abstract=ABSTRACT, year=str(MIN_PUB_YEAR))], search_ids=["40000001"]
    )
    assert run.report.new_documents == 1


def test_a_lower_min_year_is_passed_to_the_search_and_keeps_older_papers(make_ncbi) -> None:
    """`min_year` is how a gene whose foundational papers predate the default cutoff gets them."""
    run = Run(
        make_ncbi,
        papers=[paper("40000001", abstract=ABSTRACT, year=str(MIN_PUB_YEAR - 5))],
        search_ids=["40000001"],
        min_year=EARLIEST_PUB_YEAR,
    )
    assert run.ncbi.calls("esearch.fcgi", "pubmed")[0]["mindate"] == str(EARLIEST_PUB_YEAR)
    assert run.report.new_documents == 1 and run.report.chunks == 1


@pytest.mark.parametrize("min_year", [EARLIEST_PUB_YEAR - 1, 0, 3001, "2020", True, None])
def test_a_min_year_outside_the_allowed_range_never_reaches_ncbi(make_ncbi, min_year) -> None:
    """The search layer refuses it before the request; the run reports the failure instead of finding nothing."""
    run = Run(make_ncbi, search_ids=[], min_year=min_year)
    assert run.ncbi.requests == []
    assert len(run.report.failures) == 1 and "min_year" in run.report.failures[0]
    assert run.report.found == 0 and run.report.new_documents == 0


def test_max_results_is_passed_to_the_search(make_ncbi) -> None:
    run = Run(make_ncbi, papers=[paper("40000001", abstract=ABSTRACT)], search_ids=["40000001"], max_results=3)
    assert run.ncbi.calls("esearch.fcgi", "pubmed")[0]["retmax"] == "3"


def test_more_ids_than_asked_for_are_cut_before_anything_is_fetched(make_ncbi) -> None:
    """NCBI returning extra ids must not raise the paper budget of one call."""
    ids = [f"4000000{i}" for i in range(1, 6)]
    run = Run(
        make_ncbi,
        papers=[paper(pmid, abstract=ABSTRACT) for pmid in ids],
        search_ids=ids,
        max_results=2,
    )
    assert run.report.found == 2
    fetched = run.ncbi.calls("efetch.fcgi", "pubmed")[0]["id"].split(",")
    assert fetched == ids[:2]
    assert run.report.new_documents == 2


def test_no_results_is_reported_as_nothing_found_not_as_a_failure(make_ncbi) -> None:
    run = Run(make_ncbi, search_ids=[])
    assert run.report == IngestReport(
        query=QUERY, found=0, new_documents=0, skipped_existing=0, full_text_documents=0, chunks=0, failures=[]
    )
    assert run.ncbi.calls("efetch.fcgi", "pubmed") == []  # no fetch without ids


# ============================================================================== licence gate for full text


def test_full_text_is_used_when_the_licence_allows_it(make_ncbi) -> None:
    run = Run(
        make_ncbi,
        papers=[paper("40000001", abstract=ABSTRACT, pmcid="PMC777")],
        search_ids=["40000001"],
        oa_uids={"777"},
        jats={"777": jats_body(license_url=CC_BY, sections=(("Results", "The APOE4 allele was enriched in carriers."),))},
    )
    assert run.report.full_text_documents == 1 and run.report.new_documents == 1
    assert run.report.chunks == 2  # abstract plus one body section
    assert run.documents[0]["source"] == "pmc"
    assert run.documents[0]["has_full_text"] is True
    assert run.documents[0]["license"] == "CC BY 4.0"
    assert [c["section"] for c in run.chunks] == ["abstract", "results"]
    assert "APOE4 allele was enriched" in run.chunks[1]["text"]


def test_a_real_pmc_article_is_ingested_with_its_sections(make_ncbi, load_fixture) -> None:
    run = Run(
        make_ncbi,
        papers=[paper("40000001", abstract=ABSTRACT, pmcid="PMC12467174")],
        search_ids=["40000001"],
        oa_uids={"12467174"},
        jats={"12467174": load_fixture("sample_pmc_jats.xml")},
    )
    assert run.report.full_text_documents == 1
    assert run.report.chunks > 2
    assert run.documents[0]["license"] == "CC BY 4.0"
    assert {c["section"] for c in run.chunks} <= {"abstract", "introduction", "methods", "results", "discussion", "other"}


def test_a_paper_outside_the_open_access_subset_falls_back_to_the_abstract(make_ncbi) -> None:
    run = Run(
        make_ncbi,
        papers=[paper("40000001", abstract=ABSTRACT, pmcid="PMC777")],
        search_ids=["40000001"],
        oa_uids=set(),
        jats={},  # a PMC efetch would be an unexpected request and fail the test
    )
    assert run.report.full_text_documents == 0 and run.report.new_documents == 1
    assert run.report.chunks == 1
    assert run.documents[0]["source"] == "pubmed" and run.documents[0]["has_full_text"] is False
    assert run.report.failures == []
    assert run.ncbi.calls("efetch.fcgi", "pmc") == []


def test_an_open_access_paper_without_a_creative_commons_licence_falls_back_to_the_abstract(make_ncbi) -> None:
    run = Run(
        make_ncbi,
        papers=[paper("40000001", abstract=ABSTRACT, pmcid="PMC777")],
        search_ids=["40000001"],
        oa_uids={"777"},
        jats={"777": jats_body(license_url=None, sections=(("Results", "Body text that may not be reused."),))},
    )
    assert run.report.full_text_documents == 0
    assert run.report.chunks == 1
    assert run.documents[0]["has_full_text"] is False
    assert "may not be reused" not in json.dumps(run.store.chunk_texts)


def test_a_real_author_manuscript_is_not_treated_as_reusable(make_ncbi, load_fixture) -> None:
    run = Run(
        make_ncbi,
        papers=[paper("40000001", abstract=ABSTRACT, pmcid="PMC10803068")],
        search_ids=["40000001"],
        oa_uids={"10803068"},
        jats={"10803068": load_fixture("sample_pmc_jats_author_manuscript_non_oa.xml")},
    )
    assert run.report.full_text_documents == 0 and run.report.chunks == 1
    assert run.chunks[0]["text"] == ABSTRACT


def test_a_paper_without_a_pmcid_is_never_looked_up_in_pmc(make_ncbi) -> None:
    run = one_paper(make_ncbi)
    assert run.ncbi.calls("esearch.fcgi", "pmc") == []
    assert run.report.full_text_documents == 0 and run.report.chunks == 1


def test_a_failed_full_text_fetch_keeps_the_abstract_and_is_reported(make_ncbi) -> None:
    run = Run(
        make_ncbi,
        papers=[paper("40000001", abstract=ABSTRACT, pmcid="PMC777")],
        search_ids=["40000001"],
        oa_uids={"777"},
        jats={"777": lambda request: xml_response("<error/>", 500)},
    )
    assert run.report.new_documents == 1 and run.report.chunks == 1
    assert run.report.full_text_documents == 0
    assert len(run.report.failures) == 1
    assert "abstract only, full text failed" in run.report.failures[0]
    assert "PMID 40000001" in run.report.failures[0]


# ============================================================================== one paper cannot stop the others


def three_papers() -> list[str]:
    return [
        paper("40000001", abstract="First paper about LRRK2 in patients."),
        paper("40000002", abstract="Second paper about APOE4 carriers."),
        paper("40000003", abstract="Third paper about MAPT pathology."),
    ]


def test_a_database_failure_on_one_paper_does_not_stop_the_others(make_ncbi) -> None:
    def fail_second_chunk(sql: str, params: Any) -> None:
        if sql.strip().startswith("INSERT INTO chunks") and params["document_id"] == 2:
            raise psycopg.OperationalError(
                "connection to server at 127.0.0.1 failed; dbname=bioagents password=super-secret"
            )

    run = Run(
        make_ncbi,
        papers=three_papers(),
        search_ids=["40000001", "40000002", "40000003"],
        store=FakeStore(on_execute=fail_second_chunk),
    )
    assert run.report.new_documents == 2
    assert run.report.chunks == 2
    assert len(run.report.failures) == 1
    assert run.report.failures[0] == "PMID 40000002: database error (OperationalError)"
    assert "secret" not in run.report.failures[0] and "127.0.0.1" not in run.report.failures[0]
    assert [c["document_id"] for c in run.chunks] == [1, 3]


def test_each_paper_is_committed_on_its_own(make_ncbi) -> None:
    def fail_second_chunk(sql: str, params: Any) -> None:
        if sql.strip().startswith("INSERT INTO chunks") and params["document_id"] == 2:
            raise psycopg.OperationalError("boom")

    run = Run(
        make_ncbi,
        papers=three_papers(),
        search_ids=["40000001", "40000002", "40000003"],
        store=FakeStore(on_execute=fail_second_chunk),
    )
    # One commit for the gene terms, one after each "already indexed?" check, one per stored paper.
    assert run.conn.events.count("commit") == 1 + 3 + 2
    assert run.conn.events.count("rollback") == 1
    assert run.conn.events[-1] == "commit", "the third paper is committed after the second one failed"


def test_an_embedding_of_the_wrong_size_fails_each_paper_without_stopping_the_run(make_ncbi) -> None:
    run = Run(
        make_ncbi,
        papers=three_papers(),
        search_ids=["40000001", "40000002", "40000003"],
        embedder=BadLengthEmbedder(),
    )
    assert run.report.new_documents == 0 and run.chunks == []
    assert len(run.report.failures) == 3
    assert all(f"expected {EMBEDDING_DIM}" in failure for failure in run.report.failures)


def test_a_paper_with_neither_abstract_nor_licensed_full_text_is_not_stored(make_ncbi) -> None:
    run = Run(
        make_ncbi,
        papers=[paper("40000001", abstract=None), paper("40000002", abstract=ABSTRACT)],
        search_ids=["40000001", "40000002"],
    )
    assert run.report.new_documents == 1
    assert run.report.failures == ["PMID 40000001: no abstract or licensed full text to index; not stored"]
    assert [d["pmid"] for d in run.documents] == ["40000002"]


# ============================================================================== failures of the whole run


def test_a_failed_search_is_reported_and_never_looks_like_an_empty_result(make_ncbi) -> None:
    run = Run(make_ncbi, search=httpx.Response(400, content=b"bad request"))
    assert run.report.found == 0 and run.report.new_documents == 0
    assert len(run.report.failures) == 1 and run.report.failures[0].startswith("PubMed search:")
    assert run.documents == []


def test_an_ncbi_error_inside_a_200_response_is_reported(make_ncbi) -> None:
    run = Run(make_ncbi, search=esearch_xml([], extra="<ERROR>Invalid db name</ERROR>"))
    assert run.report.failures and "PubMed search" in run.report.failures[0]
    assert run.report.found == 0


def test_a_failure_to_load_gene_terms_stops_the_run_before_any_request(make_ncbi) -> None:
    def fail_genes(sql: str, params: Any) -> None:
        if "FROM genes" in sql:
            raise psycopg.OperationalError("password=hunter2 host=127.0.0.1")

    run = Run(make_ncbi, papers=three_papers(), search_ids=["40000001"], store=FakeStore(on_execute=fail_genes))
    assert run.report.failures == ["loading gene terms: database error (OperationalError)"]
    assert run.ncbi.requests == []
    assert run.conn.events == ["rollback"]


def test_a_metadata_fetch_failure_is_reported_once(make_ncbi) -> None:
    run = Run(make_ncbi, search_ids=["40000001"], articles=lambda request: xml_response("<broken", 200))
    assert run.report.found == 1 and run.report.new_documents == 0
    assert len(run.report.failures) == 1 and "PubMed search" in run.report.failures[0]


# ============================================================================== idempotence


def test_a_paper_that_already_has_chunks_is_skipped_without_spending_anything(make_ncbi) -> None:
    run = one_paper(make_ncbi, store=FakeStore(indexed={"40000001"}))
    assert run.report.skipped_existing == 1
    assert run.report.new_documents == 0 and run.report.chunks == 0
    assert run.embedder.calls == [], "a skipped paper must cost no embedding call"
    assert run.documents == [] and run.chunks == []
    assert len(run.ncbi.requests) == 2  # search and metadata only


def test_a_known_paper_is_skipped_by_its_pmcid_too(make_ncbi) -> None:
    run = Run(
        make_ncbi,
        papers=[paper("40000001", abstract=ABSTRACT, pmcid="PMC777")],
        search_ids=["40000001"],
        store=FakeStore(indexed={"PMC777"}),
    )
    assert run.report.skipped_existing == 1 and run.embedder.calls == []


# ============================================================================== what is stored


def test_the_stored_chunk_text_is_quotable_from_the_abstract(make_ncbi) -> None:
    run = one_paper(make_ncbi)
    (chunk,) = run.chunks
    assert chunk["text"] == ABSTRACT
    assert verify_quote("elevated in patient cerebrospinal fluid", chunk["text"]).ok
    assert chunk["evidence_tier"] == "literature"


def test_structured_abstract_parts_become_abstract_sections_with_their_text_untouched(make_ncbi) -> None:
    structured = paper("40000001", abstract=None)
    structured = structured.replace(
        "<AuthorList>",
        f"<Abstract>{abstract_xml(('BACKGROUND', 'Background text about LRRK2.'), ('RESULTS', 'Results text.'))}</Abstract><AuthorList>",
    )
    run = Run(make_ncbi, papers=[structured], search_ids=["40000001"])
    assert [c["section"] for c in run.chunks] == ["abstract", "abstract"]
    assert [c["text"] for c in run.chunks] == ["Background text about LRRK2.", "Results text."]
    assert run.documents[0]["abstract"] == "Background text about LRRK2.\n\nResults text."


def test_chunks_are_tagged_with_the_genes_named_in_the_text(make_ncbi) -> None:
    run = Run(
        make_ncbi,
        papers=[paper("40000001", title="A study of carriers", abstract="The APOE4 allele was enriched.")],
        search_ids=["40000001"],
    )
    assert run.chunks[0]["gene_ids"] == ["HGNC:613"]


def test_a_gene_in_the_title_tags_every_chunk_of_that_paper(make_ncbi) -> None:
    run = Run(
        make_ncbi,
        papers=[paper("40000001", title="LRRK2 and neurodegeneration", abstract="No gene is named in this text.")],
        search_ids=["40000001"],
        oa_uids={"778"},
    )
    assert run.chunks[0]["gene_ids"] == ["HGNC:18618"]


def test_chunk_indexes_and_document_ids_line_up(make_ncbi) -> None:
    run = Run(
        make_ncbi,
        papers=[paper("40000001", abstract=ABSTRACT, pmcid="PMC777")],
        search_ids=["40000001"],
        oa_uids={"777"},
        jats={"777": jats_body(sections=(("Methods", "Methods text here."), ("Results", "Results text here.")))},
    )
    assert [c["chunk_index"] for c in run.chunks] == [0, 1, 2]
    assert {c["document_id"] for c in run.chunks} == {1}


def test_the_report_echoes_the_query_it_ran(make_ncbi) -> None:
    run = one_paper(make_ncbi)
    assert run.report.query == QUERY


# ================================================ the chunker is given this run's embedder (contract 18.18)


class TokenLimitedEmbedder:
    """A `CountingEmbedder` that also owns a tokenizer and a hard limit, as `LocalEmbedder` does.

    Four tokens per word against a 200-token window -- nothing like the chunker's 1.7 words-per-token
    estimate -- and `embed` **refuses** text over the limit instead of truncating it, exactly as the local
    bge embedder must (contract 18.12). So a pipeline that chunked without consulting its embedder does not
    merely produce slightly large chunks: the paper lands in `report.failures` and the index stays empty.
    """

    TOKENS_PER_WORD = 4

    def __init__(self, max_tokens: int = 200, dim: int = EMBEDDING_DIM) -> None:
        self.dim = dim
        self._inner = CountingEmbedder(dim)
        self._max_tokens = max_tokens
        self.refused: list[int] = []

    @property
    def max_tokens(self) -> int:
        return self._max_tokens

    @property
    def calls(self) -> list[list[str]]:
        return self._inner.calls

    def count_tokens(self, text: str) -> int:
        return len(text.split()) * self.TOKENS_PER_WORD

    def embed(self, texts: list[str]) -> list[list[float]]:
        for index, text in enumerate(texts):
            count = self.count_tokens(text)
            if count > self._max_tokens:
                self.refused.append(count)
                raise ValueError(f"texts[{index}] is {count} tokens, over the {self._max_tokens}-token limit")
        return self._inner.embed(texts)


def _long_body(sentences: int = 60) -> str:
    return " ".join(f"The APOE4 allele was enriched in cohort {i} of carriers." for i in range(sentences))


def test_chunks_are_sized_by_the_embedder_that_will_embed_them(make_ncbi) -> None:
    """The pipeline hands `chunk_sections` its own embedder, so no chunk can be one the embedder refuses."""
    embedder = TokenLimitedEmbedder()
    run = Run(
        make_ncbi,
        papers=[paper("40000001", abstract=ABSTRACT, pmcid="PMC777")],
        search_ids=["40000001"],
        oa_uids={"777"},
        jats={"777": jats_body(sections=(("Results", _long_body()),))},
        embedder=embedder,
    )
    assert run.report.failures == [], "a chunk the embedder refuses loses the whole paper"
    assert run.report.new_documents == 1 and run.report.chunks > 1
    assert embedder.refused == []
    for chunk in run.chunks:
        assert embedder.count_tokens(chunk["text"]) <= embedder.max_tokens


def test_the_chunker_is_called_with_the_pipelines_embedder(make_ncbi, monkeypatch) -> None:
    """Pinned by identity as well as by behaviour: the argument at pipeline.py's `chunk_sections` call."""
    seen: list[Any] = []
    real = pipeline_module.chunk_sections

    def spy(sections: Any, **kwargs: Any) -> Any:
        seen.append(kwargs.get("embedder"))
        return real(sections, **kwargs)

    monkeypatch.setattr(pipeline_module, "chunk_sections", spy)
    run = one_paper(make_ncbi)
    assert seen == [run.embedder]


# ============================================================================== step logging (rule 6)


def test_every_step_is_logged_with_tool_inputs_duration_and_output(make_ncbi) -> None:
    sink = MemorySink()
    logger = StepLogger(run_id="11111111-1111-1111-1111-111111111111", sinks=[sink])
    Run(make_ncbi, papers=three_papers(), search_ids=["40000001", "40000002", "40000003"], logger=logger)
    names = [r.name for r in sink.records]
    assert names == ["pubmed_search", "ingest_document", "ingest_document", "ingest_document"]
    search = sink.records[0]
    assert search.kind == "tool"
    assert search.inputs == {"query": QUERY, "max_results": 10, "min_year": MIN_PUB_YEAR}
    assert search.output == {"pmids": ["40000001", "40000002", "40000003"], "articles": 3}
    assert search.duration_ms >= 0 and search.error is None
    assert [r.inputs["pmid"] for r in sink.records[1:]] == ["40000001", "40000002", "40000003"]
    assert sink.records[-1].output == {"chunks_so_far": 3, "new_documents_so_far": 3}
    assert [r.step_index for r in sink.records] == [0, 1, 2, 3]


def test_the_logged_search_inputs_name_the_year_floor_that_was_used(make_ncbi) -> None:
    sink = MemorySink()
    logger = StepLogger(run_id="11111111-1111-1111-1111-111111111111", sinks=[sink])
    Run(make_ncbi, search_ids=[], min_year=EARLIEST_PUB_YEAR, logger=logger)
    assert sink.records[0].inputs == {"query": QUERY, "max_results": 10, "min_year": EARLIEST_PUB_YEAR}


def test_a_failing_paper_is_logged_with_its_error(make_ncbi) -> None:
    def fail_second_chunk(sql: str, params: Any) -> None:
        if sql.strip().startswith("INSERT INTO chunks") and params["document_id"] == 2:
            raise psycopg.OperationalError("boom")

    sink = MemorySink()
    logger = StepLogger(run_id="11111111-1111-1111-1111-111111111111", sinks=[sink])
    Run(
        make_ncbi,
        papers=three_papers(),
        search_ids=["40000001", "40000002", "40000003"],
        store=FakeStore(on_execute=fail_second_chunk),
        logger=logger,
    )
    failed = [r for r in sink.records if r.error]
    assert len(failed) == 1 and failed[0].inputs["pmid"] == "40000002"
    assert "OperationalError" in failed[0].error


def test_ingestion_works_without_a_logger(make_ncbi) -> None:
    assert one_paper(make_ncbi, logger=None).report.new_documents == 1


# ============================================================================== ingest_gene


def test_an_unknown_gene_is_refused(make_ncbi) -> None:
    client, service = make_ncbi()
    with pytest.raises(ValueError, match="unknown gene"):
        ingest_gene(FakeConnection(FakeStore()), client, CountingEmbedder(), "NOTAGENE")
    assert service.requests == []


def test_a_known_gene_is_ingested_with_the_query_built_from_its_symbol_and_aliases(make_ncbi) -> None:
    store = FakeStore()
    conn = FakeConnection(store)
    client, service = make_ncbi(search_ids=["40000001"], articles=pubmed_set(paper("40000001", abstract=ABSTRACT)))
    report = ingest_gene(conn, client, CountingEmbedder(), "APOE", max_results=2)
    term = service.calls("esearch.fcgi", "pubmed")[0]["term"]
    assert '"APOE"[Title/Abstract]' in term and '"APOE4"[Title/Abstract]' in term
    assert HUMAN_SCOPE_EXCLUSION in term
    assert service.calls("esearch.fcgi", "pubmed")[0]["retmax"] == "2"
    assert report.new_documents == 1


def test_a_gene_can_be_named_by_its_hgnc_id(make_ncbi) -> None:
    client, service = make_ncbi(search_ids=[], articles=pubmed_set())
    report = ingest_gene(FakeConnection(FakeStore()), client, CountingEmbedder(), "HGNC:613")
    assert '"APOE"[Title/Abstract]' in service.calls("esearch.fcgi", "pubmed")[0]["term"]
    assert report.found == 0


def test_ingest_gene_validates_max_results_too(make_ncbi) -> None:
    client, service = make_ncbi()
    with pytest.raises(ValueError, match="max_results"):
        ingest_gene(
            FakeConnection(FakeStore()), client, CountingEmbedder(), "APOE", max_results=MAX_RESULTS_CAP + 1
        )
    assert service.requests == []


def test_ingest_gene_passes_a_year_floor_of_its_own_to_the_search(make_ncbi) -> None:
    client, service = make_ncbi(search_ids=[], articles=pubmed_set())
    report = ingest_gene(
        FakeConnection(FakeStore()), client, CountingEmbedder(), "APOE",
        max_results=MAX_RESULTS_CAP, min_year=EARLIEST_PUB_YEAR,
    )
    search = service.calls("esearch.fcgi", "pubmed")[0]
    assert search["mindate"] == str(EARLIEST_PUB_YEAR) and search["retmax"] == str(MAX_RESULTS_CAP)
    assert report.found == 0 and report.failures == []
