"""GraphQL payload builders for the bioagents.targets tests, and the one mocked endpoint.

Every number here was verified live against the running Open Targets API and recorded in contract 16.4 and
16.10 on 2026-11-03, so a test that changes one of them is changing a fact, not a fixture:

* `meta { dataVersion { year month iteration } }` -> year "26", month "09", iteration null, so the data
  release is reported as `26.09`;
* APOE (ENSG00000130203) / hyperlipoproteinemia type 3 (MONDO_0018473) scores 0.803482924412336 overall,
  from genetic_association 0.936, genetic_literature 0.847, animal_model 0.553, literature 0.350;
* Alzheimer disease (MONDO_0004975) has 12,918 directly associated targets and 13,006 with the descendant
  rollup, and APP scores 0.815 direct versus 0.874 indirect;
* APOE itself has 2,836 associated diseases direct.

`OpenTargetsApi` is the whole endpoint: one POST, answered by looking at the fixed operation name in the
query it was sent. It records every request body, which is how the tests prove the query is a constant of
ours and never built from a model argument.
"""
from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from typing import Any

import httpx

# --------------------------------------------------------------------------------- verified constants

RELEASE = "26.09"

APOE_ENSEMBL = "ENSG00000130203"
APOE_SYMBOL = "APOE"
APOE_HGNC = "HGNC:613"
APOE_ASSOCIATIONS_TOTAL = 2_836

HLP3_ID = "MONDO_0018473"
HLP3_NAME = "hyperlipoproteinemia type 3"
HLP3_SCORE = 0.803482924412336
HLP3_DATATYPES: dict[str, float] = {
    "genetic_association": 0.936,
    "genetic_literature": 0.847,
    "animal_model": 0.553,
    "literature": 0.350,
}

AD_ID = "MONDO_0004975"
AD_NAME = "Alzheimer disease"
AD_TARGETS_DIRECT = 12_918
AD_TARGETS_INDIRECT = 13_006
APP_ENSEMBL = "ENSG00000142192"
APP_SYMBOL = "APP"
APP_SCORE_DIRECT = 0.815
APP_SCORE_INDIRECT = 0.874

# A real disease name that contains a banned word. Quoted source material is data, not our claim.
BPH_ID = "EFO_0000284"
BPH_NAME = "benign prostatic hyperplasia"


# ------------------------------------------------------------------------------------------- blocks


def meta(*, year: str | None = "26", month: str | None = "09", iteration: Any = None) -> dict[str, Any]:
    """The `meta` block every one of our queries asks for; the release comes only from here."""
    version: dict[str, Any] = {"year": year, "month": month, "iteration": iteration}
    return {"dataVersion": version}


def datatype_rows(scores: Mapping[str, float] | None = None) -> list[dict[str, Any]]:
    """A `datatypeScores` breakdown, in Open Targets' own order."""
    return [{"id": name, "score": value} for name, value in (scores or HLP3_DATATYPES).items()]


def association_row(
    *,
    disease_id: str = HLP3_ID,
    name: str = HLP3_NAME,
    score: float = HLP3_SCORE,
    scores: Mapping[str, float] | None = None,
    datatype_scores: Any = "default",
) -> dict[str, Any]:
    """One row of `Target.associatedDiseases`. Pass `datatype_scores=None` to model a missing breakdown."""
    row: dict[str, Any] = {"score": score, "disease": {"id": disease_id, "name": name}}
    row["datatypeScores"] = datatype_rows(scores) if datatype_scores == "default" else datatype_scores
    return row


def target_row(
    *,
    target_id: str = APP_ENSEMBL,
    symbol: str = APP_SYMBOL,
    score: float = APP_SCORE_DIRECT,
    scores: Mapping[str, float] | None = None,
    datatype_scores: Any = "default",
) -> dict[str, Any]:
    """One row of `Disease.associatedTargets`."""
    row: dict[str, Any] = {"score": score, "target": {"id": target_id, "approvedSymbol": symbol}}
    row["datatypeScores"] = datatype_rows(scores) if datatype_scores == "default" else datatype_scores
    return row


def tractability(*, true_buckets: int = 2, assessed: int = 5) -> list[dict[str, Any]]:
    """Open Targets' own tractability assessment, some buckets true and some false."""
    labels = [
        ("SM", "Approved Drug"),
        ("SM", "Druggable Family"),
        ("AB", "UniProt loc high conf"),
        ("SM", "Predicted Tractable"),
        ("PR", "Literature"),
    ]
    rows: list[dict[str, Any]] = []
    for index, (modality, label) in enumerate(labels[:assessed]):
        rows.append({"modality": modality, "label": label, "value": index < true_buckets})
    return rows


def liability(
    *, event: str = "hepatotoxicity", datasource: str = "Open Targets", studies: int = 2
) -> dict[str, Any]:
    """One `safetyLiabilities` row, as verbose as the real ones are."""
    return {
        "event": event,
        "eventId": "EFO_0001421",
        "datasource": datasource,
        "literature": "12345678",
        "url": "https://platform.opentargets.org/evidence",
        "effects": [{"direction": "activation", "dosing": "chronic"}],
        "biosamples": [{"tissueLabel": "liver", "tissueId": "UBERON_0002107",
                        "cellLabel": "hepatocyte", "cellFormat": "primary"}],
        "studies": [
            {"name": f"study {index}", "description": "a long description " * 20, "type": "in vivo"}
            for index in range(studies)
        ],
    }


def target_block(
    *,
    ensembl_id: str = APOE_ENSEMBL,
    symbol: str = APOE_SYMBOL,
    biotype: str = "protein_coding",
    tractability_rows: Any = "default",
    safety_rows: Sequence[dict[str, Any]] = (),
    drug_count: int = 3,
    associations: Any = "default",
    associations_count: int = APOE_ASSOCIATIONS_TOTAL,
) -> dict[str, Any]:
    """A `data.target` block as `TARGET_PROFILE_QUERY` returns it."""
    return {
        "id": ensembl_id,
        "approvedSymbol": symbol,
        "biotype": biotype,
        "tractability": tractability() if tractability_rows == "default" else tractability_rows,
        "safetyLiabilities": list(safety_rows),
        "drugAndClinicalCandidates": {"count": drug_count},
        "associatedDiseases": {
            "count": associations_count,
            "rows": [association_row()] if associations == "default" else list(associations),
        },
    }


def disease_block(
    *,
    disease_id: str = AD_ID,
    name: str = AD_NAME,
    total: int = AD_TARGETS_DIRECT,
    rows: Any = "default",
) -> dict[str, Any]:
    """A `data.disease` block as `DISEASE_TARGETS_QUERY` returns it."""
    return {
        "id": disease_id,
        "name": name,
        "associatedTargets": {
            "count": total,
            "rows": [target_row()] if rows == "default" else list(rows),
        },
    }


def drug_row(
    *,
    chembl_id: str = "CHEMBL1201572",
    name: str = "ALIROCUMAB",
    drug_type: str = "Antibody",
    stage: str = "Phase IV",
    mechanisms: int = 1,
    diseases: int = 2,
) -> dict[str, Any]:
    """One `drugAndClinicalCandidates.rows` entry."""
    return {
        "id": f"{chembl_id}-row",
        "maxClinicalStage": stage,
        "drug": {
            "id": chembl_id,
            "name": name,
            "drugType": drug_type,
            "maximumClinicalStage": stage,
            "mechanismsOfAction": {
                "rows": [
                    {"mechanismOfAction": f"mechanism {index}", "actionType": "INHIBITOR"}
                    for index in range(mechanisms)
                ]
            },
        },
        "diseases": [
            {
                "diseaseFromSource": f"source label {index}",
                "disease": {"id": f"EFO_000000{index}", "name": f"disease {index}"},
            }
            for index in range(diseases)
        ],
    }


def drugs_block(
    *, ensembl_id: str = APOE_ENSEMBL, symbol: str = APOE_SYMBOL, total: int = 82, rows: Any = "default"
) -> dict[str, Any]:
    """A `data.target` block as `KNOWN_DRUGS_QUERY` returns it."""
    return {
        "id": ensembl_id,
        "approvedSymbol": symbol,
        "drugAndClinicalCandidates": {
            "count": total,
            "rows": [drug_row()] if rows == "default" else list(rows),
        },
    }


# ------------------------------------------------------------------------------------- the endpoint


def graphql_response(data: Any, *, errors: Any = None, status: int = 200) -> httpx.Response:
    """A GraphQL HTTP response body."""
    payload: dict[str, Any] = {}
    if data is not None or errors is None:
        payload["data"] = data
    if errors is not None:
        payload["errors"] = errors
    return httpx.Response(
        status, content=json.dumps(payload).encode("utf-8"), headers={"content-type": "application/json"}
    )


class OpenTargetsApi:
    """The one Open Targets GraphQL endpoint, in memory, recording every request body.

    Each operation is answered from the blocks given to the constructor, or by a `script` of responses
    popped in order (for retry and error-path tests). A response item may also be an exception, which is
    raised like a transport failure.
    """

    OPERATIONS = {
        "BioagentsTargetProfile": "target",
        "BioagentsDiseaseTargets": "disease",
        "BioagentsKnownDrugs": "drugs",
        "BioagentsRelease": "release",
    }

    def __init__(
        self,
        *,
        target: Any = "default",
        disease: Any = "default",
        drugs: Any = "default",
        meta_block: Any = "default",
        script: Sequence[Any] = (),
    ) -> None:
        self.target = target_block() if target == "default" else target
        self.disease = disease_block() if disease == "default" else disease
        self.drugs = drugs_block() if drugs == "default" else drugs
        self.meta_block = meta() if meta_block == "default" else meta_block
        self.script = list(script)
        self.requests: list[httpx.Request] = []
        self.bodies: list[dict[str, Any]] = []

    # -- what the tests assert on ------------------------------------------------------------------

    @property
    def queries(self) -> list[str]:
        """The `query` string of every request, which must always be one of our module constants."""
        return [str(body.get("query", "")) for body in self.bodies]

    @property
    def variables(self) -> list[dict[str, Any]]:
        return [dict(body.get("variables") or {}) for body in self.bodies]

    @property
    def methods(self) -> list[str]:
        return [request.method for request in self.requests]

    def operation_of(self, body: Mapping[str, Any]) -> str:
        query = str(body.get("query", ""))
        for name, operation in self.OPERATIONS.items():
            if name in query:
                return operation
        raise AssertionError(f"the test API was sent a query it does not know: {query[:120]!r}")

    # -- the transport handler ---------------------------------------------------------------------

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        body = json.loads(request.content or b"{}")
        self.bodies.append(body)
        if self.script:
            item = self.script.pop(0)
            if isinstance(item, BaseException):
                raise item
            if callable(item):
                return item(request)
            return item
        operation = self.operation_of(body)
        if operation == "release":
            return graphql_response({"meta": self.meta_block})
        data: dict[str, Any] = {"meta": self.meta_block}
        if operation == "target":
            data["target"] = self.target
        elif operation == "disease":
            data["disease"] = self.disease
        else:
            data["target"] = self.drugs
        return graphql_response(data)
