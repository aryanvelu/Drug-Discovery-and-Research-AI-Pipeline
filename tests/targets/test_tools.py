"""The three model-callable Open Targets tools: rule 4, injection surface, budget and rule 6.

`get_known_drugs` carries most of the behavioural load here because it is the one tool of the three whose
body currently runs; `get_target_profile` and `get_disease_targets` raise before they reach the network
(see `test_regression_indirect_flag.py`), so their output shape is attacked through the module's own view
and budget helpers instead.

The injection surface is the point of the schema tests: Open Targets is a GraphQL endpoint, so the one
thing no tool may accept is a query, a fragment or a field list. `enableIndirect` is configuration, never
a model argument, and that is asserted against every advertised schema rather than against one of them.
"""
from __future__ import annotations

from collections.abc import Callable
from typing import Any

import httpx
import pytest

from bioagents.genomics.cache import GenomicsHTTPClient
from bioagents.llm.retry import RetryPolicy
from bioagents.steplog.sinks import MemorySink
from bioagents.targets.models import (
    CHEMBL_SHARE_ALIKE_NOTE,
    DISCLAIMER,
    NOT_FOUND_NOTE,
    PARTIAL_LIST_NOTE,
    SCORE_NOTE,
    Association,
    DatatypeScore,
    TargetProfile,
    banned_words,
)
from bioagents.targets.opentargets import OpenTargetsHTTPClient
from bioagents.targets.tools import (
    MAX_OUTPUT_CHARS,
    DiseaseTargetsInput,
    KnownDrugsInput,
    TargetProfileInput,
    _association_view,
    _fit,
    _liability_view,
    _ordered,
    _ROW_FLOOR,
    _tractability_view,
    make_target_tools,
)
from bioagents.tools import ToolContext
from bioagents.tools.registry import MAX_CONTENT_CHARS, ToolRegistry

from tests.genomics.helpers import Router, hgnc_docs, hgnc_gene, json_response
from tests.targets import payloads as p
from tests.targets.conftest import content_of, logger_factory_for

ALL_TOOLS = ("get_target_profile", "get_disease_targets", "get_known_drugs")


def _args(name: str, **overrides: Any) -> dict[str, Any]:
    base = {
        "get_target_profile": {"gene": "APOE"},
        "get_disease_targets": {"disease_id": p.AD_ID},
        "get_known_drugs": {"gene": "APOE"},
    }[name]
    return {**base, **overrides}


# ------------------------------------------------------------------ what is advertised


def test_the_three_tools_of_the_contract_are_registered(registry: ToolRegistry) -> None:
    """Contract 16.10 fixes these names so round 2 can depend on them."""
    assert sorted(spec.name for spec in registry.specs()) == sorted(ALL_TOOLS)


def test_no_tool_accepts_a_graphql_query_a_fragment_or_a_field_list(registry: ToolRegistry) -> None:
    """The whole injection surface of this piece: the model supplies identifiers, never a query."""
    for spec in registry.specs():
        properties = set(spec.input_schema["properties"])
        for forbidden in (
            "query", "graphql", "gql", "fragment", "fragments", "fields", "field_list", "select",
            "operationName", "variables", "body", "url", "endpoint", "path", "filter",
        ):
            assert forbidden not in properties, f"{spec.name} exposes {forbidden}"
        assert spec.input_schema["additionalProperties"] is False


def test_the_rollup_flag_is_not_reachable_from_any_tool_schema(registry: ToolRegistry) -> None:
    """Contract 16.10: "The flag is configuration, never a model-supplied argument"."""
    for spec in registry.specs():
        properties = set(spec.input_schema["properties"])
        for forbidden in ("enable_indirect", "enableIndirect", "indirect", "rollup", "direct"):
            assert forbidden not in properties, f"{spec.name} exposes {forbidden}"


def test_the_tool_descriptions_state_the_caveats_the_contract_requires(registry: ToolRegistry) -> None:
    for spec in registry.specs():
        assert "Open Targets" in spec.description
        if spec.name in ("get_target_profile", "get_disease_targets"):
            assert "NOT causality" in spec.description
            assert "genetic_literature" in spec.description
            assert "co-mention" in spec.description
        if spec.name == "get_target_profile":
            assert "without risk" in spec.description
        if spec.name == "get_known_drugs":
            assert "CC BY-SA 3.0" in spec.description


def test_input_models_are_strict_and_forbid_extra_fields() -> None:
    for model in (TargetProfileInput, DiseaseTargetsInput, KnownDrugsInput):
        assert model.model_config.get("extra") == "forbid"
        assert model.model_config.get("strict") is True


# ------------------------------------------------------------------ rule 4


@pytest.mark.parametrize("name", ALL_TOOLS)
@pytest.mark.parametrize(
    "extra",
    [
        {"query": "query { target(ensemblId: \"ENSG1\") { id } }"},
        {"graphql": "{ __schema { types { name } } }"},
        {"fragment": "... on Target { id }"},
        {"fields": ["id", "approvedSymbol"]},
        {"enable_indirect": True},
        {"indirect": False},
        {"url": "https://api.platform.opentargets.org/api/v4/graphql"},
        {"variables": {"ensemblId": "ENSG00000130203"}},
    ],
)
def test_an_extra_field_is_rejected_before_the_tool_body_runs(
    registry: ToolRegistry, api: p.OpenTargetsApi, ctx: ToolContext, name: str, extra: dict
) -> None:
    result = registry.execute(name, _args(name, **extra), ctx)
    assert result.ok is False
    assert result.error_kind == "invalid_arguments"
    assert api.requests == [], "nothing may be asked of Open Targets on a rejected call"


@pytest.mark.parametrize(
    "args",
    [
        {"gene": ""},
        {"gene": "   "},
        {"gene": "A" * 65},
        {"gene": "APOE; DROP TABLE genes"},
        {"gene": "APOE OR 1=1"},
        {"gene": "../../etc/passwd"},
        {"gene": "{ target { id } }"},
        {"gene": 613},
        {"gene": None},
        {},
        {"gene": "APOE", "max_associations": 0},
        {"gene": "APOE", "max_associations": 101},
        {"gene": "APOE", "max_associations": "25"},
        {"gene": "APOE", "max_associations": 2.5},
    ],
)
def test_get_target_profile_rejects_bad_arguments(
    registry: ToolRegistry, api: p.OpenTargetsApi, ctx: ToolContext, args: dict
) -> None:
    result = registry.execute("get_target_profile", args, ctx)
    assert result.error_kind == "invalid_arguments"
    assert api.requests == []


@pytest.mark.parametrize(
    "args",
    [
        {"disease_id": "Alzheimer disease"},
        {"disease_id": "MONDO"},
        {"disease_id": "_0004975"},
        {"disease_id": "MONDO_0004975; DROP TABLE"},
        {"disease_id": "query { disease { id } }"},
        {"disease_id": "MONDO_0004975", "max_targets": 0},
        {"disease_id": "MONDO_0004975", "max_targets": 101},
        {"disease_id": "MONDO_0004975", "max_targets": True},
        {"disease_id": 4975},
        {},
    ],
)
def test_get_disease_targets_rejects_bad_arguments(
    registry: ToolRegistry, api: p.OpenTargetsApi, ctx: ToolContext, args: dict
) -> None:
    result = registry.execute("get_disease_targets", args, ctx)
    assert result.error_kind == "invalid_arguments"
    assert api.requests == []


@pytest.mark.parametrize(
    "args",
    [
        {"gene": ""},
        {"gene": "APOE", "max_rows": 0},
        {"gene": "APOE", "max_rows": 201},
        {"gene": "APOE", "max_rows": -5},
        {"gene": "APOE", "max_rows": "50"},
        {"gene": ["APOE"]},
    ],
)
def test_get_known_drugs_rejects_bad_arguments(
    registry: ToolRegistry, api: p.OpenTargetsApi, ctx: ToolContext, args: dict
) -> None:
    result = registry.execute("get_known_drugs", args, ctx)
    assert result.error_kind == "invalid_arguments"
    assert api.requests == []


@pytest.mark.parametrize("name", ALL_TOOLS)
def test_arguments_that_are_not_an_object_are_rejected(
    registry: ToolRegistry, api: p.OpenTargetsApi, ctx: ToolContext, name: str
) -> None:
    for raw in ("APOE", ["APOE"], 7, None):
        assert registry.execute(name, raw, ctx).error_kind == "invalid_arguments"
    assert api.requests == []


def test_the_factory_refuses_the_wrong_client_in_either_slot(
    ot_http: OpenTargetsHTTPClient, identity_http: GenomicsHTTPClient
) -> None:
    """The Open Targets client's allow-list holds one host, so it must not be used for HGNC."""
    with pytest.raises(TypeError, match="OpenTargetsHTTPClient"):
        make_target_tools(identity_http, identity_http)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="shared genomics client"):
        make_target_tools(ot_http, ot_http)  # type: ignore[arg-type]


# ------------------------------------------------------------------ get_known_drugs, end to end


def test_known_drugs_reports_its_rows_with_the_total_and_the_release(
    registry: ToolRegistry, ctx: ToolContext, make_ot_http: Callable[..., OpenTargetsHTTPClient]
) -> None:
    output = content_of(registry.execute("get_known_drugs", {"gene": "APOE", "max_rows": 50}, ctx))
    assert list(output)[0] == "status"
    assert output["status"] == "ok"
    assert output["release"] == p.RELEASE
    assert output["drug_rows_total"] == 82
    assert output["drug_rows_shown"] == 1
    assert output["drug_rows_total"] > output["drug_rows_shown"], "a capped list keeps its denominator"
    assert output["gene"] == {
        "hgnc_id": p.APOE_HGNC, "symbol": p.APOE_SYMBOL, "ensembl_id": p.APOE_ENSEMBL
    }
    assert output["licence"].startswith("Open Targets Platform data: CC0 1.0")
    assert "CC BY-SA 3.0" in output["licence"]
    assert CHEMBL_SHARE_ALIKE_NOTE in output["notes"]
    assert PARTIAL_LIST_NOTE in output["notes"]
    assert output["evidence_tier"] == "database"
    assert output["disclaimer"] == DISCLAIMER
    assert output["provenance"]["release"] == p.RELEASE
    assert output["provenance"]["parameters"]["ensembl_id"] == p.APOE_ENSEMBL
    assert output["provenance"]["endpoint"].endswith("/api/v4/graphql")


def test_a_drug_row_is_not_a_statement_of_effect(registry: ToolRegistry, ctx: ToolContext) -> None:
    output = content_of(registry.execute("get_known_drugs", {"gene": "APOE"}, ctx))
    statement = output["statements"][0]
    assert "82 drug or clinical-candidate row(s)" in statement
    assert "it is not a statement about that drug's effect on any disease" in statement
    assert banned_words(statement) == []
    row = output["drugs"][0]
    assert row["drug_chembl_id"] == "CHEMBL1201572"
    assert row["max_clinical_stage_for_this_target"] == "Phase IV"
    assert "release" not in row and "rows_total" not in row, "the release is reported once, at the top"


def test_no_drug_on_record_is_not_evidence_that_the_target_is_undrugged(
    registry: ToolRegistry, ctx: ToolContext, api: p.OpenTargetsApi
) -> None:
    api.drugs = p.drugs_block(total=0, rows=[])
    output = content_of(registry.execute("get_known_drugs", {"gene": "APOE"}, ctx))
    assert output["status"] == "not_found"
    assert "records no drug or clinical candidate" in output["message"]
    assert NOT_FOUND_NOTE in output["notes"]
    assert output["drug_rows_total"] == 0
    assert output["drug_rows_shown"] == 0
    assert output["release"] == p.RELEASE


def test_a_gene_open_targets_does_not_list_is_said_plainly(
    registry: ToolRegistry, ctx: ToolContext, api: p.OpenTargetsApi
) -> None:
    api.drugs = None
    output = content_of(registry.execute("get_known_drugs", {"gene": "APOE"}, ctx))
    assert output["status"] == "not_found"
    assert f"does not list {p.APOE_ENSEMBL} at all" in output["message"]
    assert NOT_FOUND_NOTE in output["notes"]


def test_a_gene_hgnc_cannot_resolve_stops_before_open_targets_is_asked(
    make_ot_http: Callable[..., OpenTargetsHTTPClient],
    make_identity_http: Callable[..., tuple[GenomicsHTTPClient, Router]],
    ctx: ToolContext,
) -> None:
    api = p.OpenTargetsApi()
    routes = {
        "rest.genenames.org/fetch/": json_response(hgnc_docs()),
        "rest.genenames.org/search/": json_response(hgnc_docs()),
    }
    identity, _router = make_identity_http(routes)
    registry = ToolRegistry()
    for tool in make_target_tools(make_ot_http(api), identity):
        registry.register(tool)
    output = content_of(registry.execute("get_known_drugs", {"gene": "NOTAGENE"}, ctx))
    assert output["status"] == "not_found"
    assert "was not resolved to a gene by HGNC, so Open Targets was not asked" in output["message"]
    assert api.requests == []


def test_a_gene_with_no_ensembl_id_is_refused_because_open_targets_is_keyed_by_it(
    make_ot_http: Callable[..., OpenTargetsHTTPClient],
    make_identity_http: Callable[..., tuple[GenomicsHTTPClient, Router]],
    ctx: ToolContext,
) -> None:
    api = p.OpenTargetsApi()
    routes = {
        "rest.genenames.org/fetch/symbol": json_response(
            hgnc_docs(hgnc_gene(symbol="APOE", hgnc_id=p.APOE_HGNC, ensembl_id=None))
        ),
    }
    identity, _router = make_identity_http(routes)
    registry = ToolRegistry()
    for tool in make_target_tools(make_ot_http(api), identity):
        registry.register(tool)
    output = content_of(registry.execute("get_known_drugs", {"gene": "APOE"}, ctx))
    assert output["status"] == "refused"
    assert "no Ensembl gene id" in output["message"]
    assert api.requests == []


# ------------------------------------------------------------------ a failure is never "not found"


def test_an_hgnc_failure_is_reported_as_an_error_not_as_not_found(
    make_ot_http: Callable[..., OpenTargetsHTTPClient],
    make_identity_http: Callable[..., tuple[GenomicsHTTPClient, Router]],
    ctx: ToolContext,
) -> None:
    identity, _router = make_identity_http(
        {"rest.genenames.org": httpx.ConnectError("HGNC is down")},
        retry=RetryPolicy(max_attempts=1),
    )
    registry = ToolRegistry()
    for tool in make_target_tools(make_ot_http(p.OpenTargetsApi()), identity):
        registry.register(tool)
    output = content_of(registry.execute("get_known_drugs", {"gene": "APOE"}, ctx))
    assert output["status"] == "error"
    assert output["status"] != "not_found"
    assert "it is a failed request, not an absence of data" in output["message"]
    assert output["error_type"] == "LLMConnectionError"
    assert output["error_detail"]
    assert NOT_FOUND_NOTE in output["notes"]


@pytest.mark.parametrize(
    ("script", "error_type"),
    [
        ([httpx.Response(400, json={"errors": [{"message": "bad field"}]})], "LLMBadRequestError"),
        ([httpx.Response(500), httpx.Response(500)], "LLMServerError"),
        ([httpx.Response(503), httpx.Response(503)], "LLMServerError"),
        ([p.graphql_response(None, errors=[{"message": "Cannot query field 'drug'"}])], "ValueError"),
        ([p.graphql_response({"target": p.drugs_block()})], "ValueError"),  # no meta: no release
        ([httpx.Response(200, text="<html>maintenance</html>")], "ValueError"),
        ([httpx.Response(200, json=["not", "an", "object"])], "ValueError"),
        ([httpx.ReadTimeout("slow"), httpx.ReadTimeout("slow")], "LLMTimeoutError"),
    ],
    ids=["http-400", "http-500", "http-503", "graphql-errors", "no-meta", "html", "not-an-object",
         "timeout"],
)
def test_every_open_targets_failure_comes_back_status_first_as_an_error(
    make_ot_http: Callable[..., OpenTargetsHTTPClient],
    identity_http: GenomicsHTTPClient,
    ctx: ToolContext,
    script: list,
    error_type: str,
) -> None:
    """A failed request is a failure, never "Open Targets lists none" (contract 16.0)."""
    api = p.OpenTargetsApi(script=script)
    registry = ToolRegistry()
    for tool in make_target_tools(make_ot_http(api, retry=RetryPolicy(max_attempts=2)), identity_http):
        registry.register(tool)
    result = registry.execute("get_known_drugs", {"gene": "APOE"}, ctx)
    assert result.ok is True, "an expected failure is a result, not a raised exception"
    output = content_of(result)
    assert list(output)[0] == "status"
    assert output["status"] == "error"
    assert output["error_type"] == error_type
    assert output["release"] is None
    assert NOT_FOUND_NOTE in output["notes"]
    assert output["licence"]


def test_an_error_detail_full_of_banned_words_does_not_break_the_wording_guard(
    make_ot_http: Callable[..., OpenTargetsHTTPClient],
    identity_http: GenomicsHTTPClient,
    ctx: ToolContext,
) -> None:
    """The exception's own text is data: it travels in `error_detail`, which is not word-checked."""
    api = p.OpenTargetsApi(
        script=[
            p.graphql_response(
                None, errors=[{"message": "this proves the field causes a benign pathogenic failure"}]
            )
        ]
    )
    registry = ToolRegistry()
    for tool in make_target_tools(make_ot_http(api), identity_http):
        registry.register(tool)
    output = content_of(registry.execute("get_known_drugs", {"gene": "APOE"}, ctx))
    assert output["status"] == "error"
    assert "proves" in output["error_detail"]
    assert banned_words(output["message"]) == []


# ------------------------------------------------------------------ rule 6


def test_every_step_is_logged_against_the_runs_own_id(
    make_ot_http: Callable[..., OpenTargetsHTTPClient],
    identity_http: GenomicsHTTPClient,
    sink: MemorySink,
) -> None:
    api = p.OpenTargetsApi()
    registry = ToolRegistry()
    for tool in make_target_tools(
        make_ot_http(api), identity_http, logger_factory=logger_factory_for(sink)
    ):
        registry.register(tool)
    registry.execute("get_known_drugs", {"gene": "APOE"}, ToolContext(run_id="run-A"))
    names = [record.name for record in sink.records]
    assert "resolve_gene" in names
    assert "opentargets_known_drugs" in names
    assert {record.run_id for record in sink.records} == {"run-A"}
    for record in sink.records:
        assert record.inputs, "a step with no inputs cannot be audited"
        assert isinstance(record.duration_ms, int) and record.duration_ms >= 0
    lookup = next(record for record in sink.records if record.name == "opentargets_known_drugs")
    assert lookup.inputs == {"ensembl_id": p.APOE_ENSEMBL, "max_rows": 50}


def test_two_runs_get_their_own_logger_and_their_own_step_numbering(
    make_ot_http: Callable[..., OpenTargetsHTTPClient],
    identity_http: GenomicsHTTPClient,
    sink: MemorySink,
) -> None:
    """Contract 15.10: one StepLogger per run, or step_index restarts and rows are lost."""
    api = p.OpenTargetsApi()
    registry = ToolRegistry()
    for tool in make_target_tools(
        make_ot_http(api), identity_http, logger_factory=logger_factory_for(sink)
    ):
        registry.register(tool)
    registry.execute("get_known_drugs", {"gene": "APOE"}, ToolContext(run_id="run-A"))
    registry.execute("get_known_drugs", {"gene": "APOE"}, ToolContext(run_id="run-B"))
    per_run: dict[str, list[int]] = {}
    for record in sink.records:
        per_run.setdefault(record.run_id, []).append(record.step_index)
    assert set(per_run) == {"run-A", "run-B"}
    for indexes in per_run.values():
        assert indexes == sorted(indexes)
        assert len(set(indexes)) == len(indexes), "one run must not reuse a step index"


def test_a_broken_logger_factory_never_breaks_a_lookup(
    make_ot_http: Callable[..., OpenTargetsHTTPClient],
    identity_http: GenomicsHTTPClient,
    ctx: ToolContext,
) -> None:
    def explode(run_id: str):
        raise RuntimeError("no sink today")

    registry = ToolRegistry()
    for tool in make_target_tools(
        make_ot_http(p.OpenTargetsApi()), identity_http, logger_factory=explode
    ):
        registry.register(tool)
    output = content_of(registry.execute("get_known_drugs", {"gene": "APOE"}, ctx))
    assert output["status"] == "ok"


def test_tools_built_without_a_logger_factory_still_work(
    registry: ToolRegistry, ctx: ToolContext
) -> None:
    assert content_of(registry.execute("get_known_drugs", {"gene": "APOE"}, ctx))["status"] == "ok"


# ------------------------------------------------------------------ the views


def _association(**kwargs) -> Association:
    defaults = {
        "disease_id": p.HLP3_ID,
        "disease_name": p.HLP3_NAME,
        "score": p.HLP3_SCORE,
        "datatype_scores": [DatatypeScore(id=k, score=v) for k, v in p.HLP3_DATATYPES.items()],
    }
    return Association(**{**defaults, **kwargs})


def test_an_association_view_never_shows_a_score_without_its_breakdown() -> None:
    view = _association_view(_association(), p.RELEASE, subject=p.APOE_SYMBOL)
    assert view["score"] == pytest.approx(p.HLP3_SCORE)
    assert view["datatype_scores"] == {
        "genetic_association": 0.936, "genetic_literature": 0.847,
        "animal_model": 0.553, "literature": 0.350,
    }
    assert view["text_mined_datatypes"] == ["genetic_literature", "literature"]
    assert "TEXT-MINED" in view["statement"]
    assert view["disease_id"] == p.HLP3_ID


def test_a_tractability_view_shows_only_the_true_buckets_quoted() -> None:
    profile = TargetProfile(
        ensembl_id=p.APOE_ENSEMBL, symbol=p.APOE_SYMBOL, release=p.RELEASE,
        tractability=p.tractability(true_buckets=2, assessed=5),
    )
    rows = _tractability_view(profile)
    assert len(rows) == 2
    assert all(row["value"] is True for row in rows)
    assert rows[0]["label_quoted_from_open_targets"] == "Approved Drug"


def test_a_liability_view_counts_long_study_text_rather_than_echoing_it() -> None:
    view = _liability_view(p.liability(studies=10), p.RELEASE)
    assert view["studies_total"] == 10
    assert len(view["studies_shown"]) == 3
    assert view["biosamples_count"] == 1
    assert view["attribution"] == f"quoted from Open Targets {p.RELEASE}; not this agent's assessment"
    assert view["event_quoted_from_open_targets"] == "hepatotoxicity"


# ------------------------------------------------------------------ the output budget


def _big_profile_payload(*, n_associations: int = 100, n_liabilities: int = 20) -> dict[str, Any]:
    """A payload the shape `get_target_profile` builds, deliberately far over the output budget."""
    associations = [
        _association_view(
            _association(disease_id=f"MONDO_{index:07d}", disease_name=f"a disease named {index} " * 4),
            p.RELEASE,
            subject=p.APOE_SYMBOL,
        )
        for index in range(n_associations)
    ]
    profile = TargetProfile(
        ensembl_id=p.APOE_ENSEMBL, symbol=p.APOE_SYMBOL, release=p.RELEASE,
        tractability=p.tractability(), safety_liabilities=[p.liability() for _ in range(n_liabilities)],
    )
    return {
        "status": "ok",
        "message": f"Open Targets {p.RELEASE} profile for \"APOE\".",
        "statements": ["a statement about the counts", "a statement about tractability"],
        "notes": [SCORE_NOTE, PARTIAL_LIST_NOTE],
        "evidence_tier": "database",
        "licence": "CC0 1.0",
        "commercial_use_ok": True,
        "release": p.RELEASE,
        "disclaimer": DISCLAIMER,
        "gene": {"hgnc_id": p.APOE_HGNC, "symbol": p.APOE_SYMBOL, "ensembl_id": p.APOE_ENSEMBL},
        "biotype": "protein_coding",
        "associations_total": p.APOE_ASSOCIATIONS_TOTAL,
        "associations_shown": n_associations,
        "known_drugs_count": 3,
        "safety_liabilities_count": n_liabilities,
        "tractability_assessed": 5,
        "provenance": {"source": "Open Targets", "release": p.RELEASE, "parameters": {"gene": "APOE"}},
        "associations": associations,
        "tractability": _tractability_view(profile),
        "safety_liabilities": [_liability_view(row, p.RELEASE) for row in profile.safety_liabilities],
    }


def test_trimming_never_drops_all_associations_while_keeping_liabilities() -> None:
    """The real bug this guards: 100 association rows were dropped while 20 liabilities survived."""
    payload = _big_profile_payload()
    assert len(str(payload)) > MAX_OUTPUT_CHARS, "the fixture must really be over budget"
    output = _fit(payload)
    assert len(output["associations"]) >= _ROW_FLOOR["associations"] >= 1
    assert len(output["safety_liabilities"]) >= _ROW_FLOOR["safety_liabilities"] >= 1
    assert output["associations"], "the point of the tool must not be trimmed to nothing"


def test_trimming_keeps_the_status_the_notes_the_counts_and_the_provenance() -> None:
    output = _fit(_big_profile_payload())
    assert list(output)[0] == "status"
    assert output["status"] == "ok"
    assert SCORE_NOTE in output["notes"]
    assert output["statements"]
    assert output["release"] == p.RELEASE
    assert output["disclaimer"] == DISCLAIMER
    assert output["provenance"]["release"] == p.RELEASE
    assert output["associations_total"] == p.APOE_ASSOCIATIONS_TOTAL
    assert output["safety_liabilities_count"] == 20
    assert output["evidence_tier"] == "database"


def test_a_trimmed_list_reports_how_many_rows_went_and_corrects_its_shown_count() -> None:
    payload = _big_profile_payload()
    output = _fit(payload)
    assert output["associations_truncated"] is True
    assert output["associations_omitted"] > 0
    assert output["associations_shown"] == len(output["associations"])
    assert output["associations_shown"] < 100, "a trimmed list must not report the full page size"
    assert output["associations_shown"] + output["associations_omitted"] == 100


def test_a_trimmed_association_keeps_its_whole_breakdown() -> None:
    """Rows are dropped entire: a score is never shown with its breakdown trimmed off."""
    output = _fit(_big_profile_payload())
    for row in output["associations"]:
        assert row["datatype_scores"]
        assert "statement" in row and row["statement"]


def test_the_trimmed_output_fits_the_registry_budget() -> None:
    from pydantic_core import to_json

    output = _fit(_big_profile_payload())
    serialised = to_json(output, fallback=str, inf_nan_mode="null").decode("utf-8")
    assert len(serialised) <= MAX_OUTPUT_CHARS
    assert len(serialised) <= MAX_CONTENT_CHARS


def test_a_payload_inside_the_budget_is_left_alone() -> None:
    payload = _big_profile_payload(n_associations=1, n_liabilities=1)
    output = _fit(payload)
    assert len(output["associations"]) == 1
    assert "associations_truncated" not in output
    assert output["associations_shown"] == 1


def test_ordered_puts_the_status_and_the_caveats_before_the_long_bodies() -> None:
    keys = list(_ordered(_big_profile_payload(n_associations=2, n_liabilities=1)))
    assert keys[0] == "status"
    for head in ("message", "statements", "notes", "evidence_tier", "licence", "release", "provenance"):
        assert keys.index(head) < keys.index("associations"), f"{head} must serialise before the body"
    assert keys.index("safety_liabilities") < keys.index("associations")
    assert keys.index("associations") < keys.index("tractability")


def test_a_known_drugs_result_stays_inside_the_registry_budget(
    make_ot_http: Callable[..., OpenTargetsHTTPClient],
    identity_http: GenomicsHTTPClient,
    ctx: ToolContext,
) -> None:
    """200 verbose drug rows must not push the status or the provenance off the end."""
    rows = [
        p.drug_row(chembl_id=f"CHEMBL{index:07d}", name=f"a drug with a long name {index}" * 3,
                   mechanisms=5, diseases=5)
        for index in range(200)
    ]
    api = p.OpenTargetsApi(drugs=p.drugs_block(total=4_000, rows=rows))
    registry = ToolRegistry()
    for tool in make_target_tools(make_ot_http(api), identity_http):
        registry.register(tool)
    result = registry.execute("get_known_drugs", {"gene": "APOE", "max_rows": 200}, ctx)
    assert "[truncated]" not in result.content
    assert len(result.content) <= MAX_CONTENT_CHARS
    output = content_of(result)
    assert output["status"] == "ok"
    assert output["drug_rows_total"] == 4_000
    assert output["drugs"], "a result with no rows at all would read as 'there are none'"
    assert output["drug_rows_shown"] == len(output["drugs"])
    assert "provenance" in output and output["provenance"]["release"] == p.RELEASE
