"""Shared fakes for the wave 6 agentic layers: agents 10, 11 and 12 (docs/CONTRACT.md 16, 16.5-16.7).

Nothing here touches the network, a database, a real model or a real Vina binary. The edges are:

* `FakeLLMClient` for the model (scripted responses, every request recorded);
* `FakeConnectionFactory` from `tests.retrieval.helpers` for Postgres;
* `httpx.MockTransport` for Open Targets;
* `StubWorkspace` for the docking engine, so `screen()` and agent 10 can be driven to any outcome -
  a control that passes, a control that fails, no control at all, a refused setup, no binary - without
  RDKit writing a PDBQT or a subprocess being started.
"""
from __future__ import annotations

import json
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import httpx

from bioagents.docking.models import (
    DockingBatch,
    DockingBox,
    DockingError,
    DockingResult,
    DockingSetup,
    Pose,
    VinaUnavailableError,
    VINA_INSTALL_MESSAGE,
)
from bioagents.llm.fake import text_response, tool_call_response
from bioagents.llm.types import LLMRequest, LLMResponse, ToolCall
from bioagents.targets.opentargets import opentargets_http_client
from bioagents.tools.registry import strict_budget

# ----------------------------------------------------------------------------- scripted model turns

_ids = iter(range(1, 10_000))


def call(name: str, **arguments: Any) -> ToolCall:
    """One tool call with a unique id."""
    return ToolCall(id=f"call_{next(_ids)}", name=name, input=arguments)


def turn(*calls: ToolCall, text: str = "") -> LLMResponse:
    """One assistant turn that asks for tool calls."""
    return tool_call_response(*calls, text=text)


def done(text: str = "Finished.") -> LLMResponse:
    """An end_turn response."""
    return text_response(text)


def refusal(text: str = "I will not help with that.") -> LLMResponse:
    """A Claude refusal: a normal 200 response with stop_reason 'refusal' (contract section 7)."""
    return text_response(text, stop_reason="refusal", stop_details={"category": "policy"})


def search(query: str = "docking pocket literature", **arguments: Any) -> ToolCall:
    return call("vector_search", query=query, **arguments)


# ----------------------------------------------------------------------------- reading the transcript


def tool_result_blocks(request: LLMRequest) -> list[dict[str, Any]]:
    """Every tool_result block the model was sent, in order, as of this request."""
    found: list[dict[str, Any]] = []
    for message in request.messages:
        if message.role == "user" and isinstance(message.content, list):
            found.extend(block for block in message.content if block.get("type") == "tool_result")
    return found


def blocks(requests: Sequence[LLMRequest]) -> list[dict[str, Any]]:
    """The tool results of a whole run (needs one LLM call after the last tool call)."""
    return tool_result_blocks(requests[-1]) if requests else []


def payload(block: Mapping[str, Any]) -> Any:
    """The JSON a tool result carried."""
    return json.loads(block["content"])


def rejection(block: Mapping[str, Any]) -> list[str]:
    """Assert a submission was rejected by the guard (a normal result, accepted false) and return why."""
    assert block["is_error"] is False, block["content"]
    body = payload(block)
    assert body["accepted"] is False, body
    assert isinstance(body["failures"], list) and body["failures"]
    return [str(failure) for failure in body["failures"]]


def any_rejection(block: Mapping[str, Any]) -> list[str]:
    """A submission may be refused by argument validation (rule 4) or by the guard (rule 5); either counts."""
    if block["is_error"] is True:
        assert block["content"], "an error result must say what was wrong"
        return [str(block["content"])]
    return rejection(block)


def accepted(block: Mapping[str, Any]) -> None:
    """Assert a submission passed the guard."""
    assert block["is_error"] is False, block["content"]
    body = payload(block)
    assert body["accepted"] is True, body


# ----------------------------------------------------------------------------- Claude 5.x request rules

# Claude 5.x rejects all of these (contract section 7): they must not even be representable.
FORBIDDEN_REQUEST_FIELDS = (
    "temperature",
    "top_p",
    "top_k",
    "tool_choice",
    "budget_tokens",
    "thinking",
    "prefill",
)


def assert_claude5_rules(requests: Sequence[LLMRequest]) -> None:
    """Every request obeys the Claude 5.x rules: no sampling knobs, no forced tools, no prefill."""
    assert requests, "the run made no LLM call"
    for request in requests:
        dumped = request.model_dump()
        for field in FORBIDDEN_REQUEST_FIELDS:
            assert field not in dumped, f"{field} must never be sent to Claude 5.x"
        assert request.timeout_s > 0, "every call needs a timeout (rule 3)"
        assert request.max_tokens >= 1
        # Contract 15.13: tools are sent strict only while the API's strict-tool limits allow; the strict
        # ones must fit the budget.
        assert strict_budget(list(request.tools)).fits, "strict tools must stay within the API's limits"
        # submit_report is the critical tool and is always sent strict. Until agents 10-12 marked it
        # `critical=True`, it lost the budget race and was the ONE tool downgraded in all three agents --
        # the tool that runs the citation guard and decides what may be reported was the only one whose
        # schema the API did not enforce. Asserting only that the budget `fits` could not catch that.
        strict_by_name = {spec.name: spec.strict for spec in request.tools}
        if "submit_report" in strict_by_name:
            assert strict_by_name["submit_report"] is True, (
                "submit_report must be sent strict: mark the Tool critical=True so specs() keeps it "
                "first when the strict-tool limits force a downgrade"
            )
        assert request.messages[0].role == "user"
        # An assistant prefill would be the last message; the loop always ends on a user message.
        assert request.messages[-1].role == "user", "no assistant prefill may be sent"


def assert_assistant_content_replayed(
    requests: Sequence[LLMRequest], responses: Sequence[LLMResponse]
) -> None:
    """The assistant blocks are appended back unchanged, in order (contract section 7)."""
    sent = [
        message.content
        for message in requests[-1].messages
        if message.role == "assistant"
    ]
    expected = [response.assistant_content for response in responses[: len(sent)]]
    assert sent == expected, "assistant content must be replayed verbatim"


# ----------------------------------------------------------------------------- Open Targets over httpx


def ot_client(handler: Callable[[httpx.Request], httpx.Response]) -> Any:
    """An OpenTargetsHTTPClient wired to a MockTransport, with no disk cache and no real sleeping."""
    return opentargets_http_client(
        None,
        transport=httpx.MockTransport(handler),
        min_interval_s=0.0,
        sleep=lambda _seconds: None,
        rng=lambda: 0.5,
    )


def graphql_router(answers: Mapping[str, Any]) -> Callable[[httpx.Request], httpx.Response]:
    """Answer a GraphQL POST by the operation name found in the query string."""

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        query = str(body.get("query", ""))
        for name, answer in answers.items():
            if name in query:
                if isinstance(answer, BaseException):
                    raise answer
                if isinstance(answer, httpx.Response):
                    return answer
                return httpx.Response(200, json=answer)
        raise AssertionError(f"no canned answer for query {query[:120]!r}")

    return handler


# ----------------------------------------------------------------------------- docking engine stub


def fake_inchikey(tag: str) -> str:
    """A syntactically valid InChIKey built from a short tag (14-10-1 upper-case letters)."""
    head = "".join(ch for ch in tag.upper() if ch.isalpha())
    return f"{(head + 'A' * 14)[:14]}-UHFFFAOYSA-N"


BOX = DockingBox(
    center=(10.0, 20.0, 30.0),
    size=(18.0, 18.0, 18.0),
    origin="ligand",
    reference="co-crystallised ligand STI chain A",
    padding_a=4.0,
)
VINA_VERSION = "AutoDock Vina v1.2.7"


def ok_setup(
    receptor: str = "1TUP",
    *,
    kind: str = "experimental",
    rmsd: float | None = 0.9,
    warnings: Sequence[str] = (),
    uniprot_id: str | None = "P05067",
    uniprot_chains: Sequence[str] = ("A",),
) -> DockingSetup:
    """A verified setup: a box from a co-crystallised ligand and a redocking control that passed.

    It also carries the accession SIFTS mapped onto the receptor's chains. Without that tie a score
    cannot be filed under a gene at all, so a fixture that omits it tests the refusal, not the finding.
    """
    return DockingSetup(
        status="ok",
        receptor=receptor,
        receptor_kind=kind,  # type: ignore[arg-type]
        uniprot_id=uniprot_id,
        uniprot_chains=list(uniprot_chains),
        receptor_pdbqt=Path("/nonexistent/receptor.pdbqt"),
        box=BOX,
        redock_rmsd_a=rmsd,
        redock_ligand="STI",
        redock_rmsd_max_a=2.0,
        vina_version=VINA_VERSION,
        wording="Receptor prepared with a box from a co-crystallised ligand.",
        warnings=list(warnings),
    )


def refused_setup(receptor: str = "1TUP", reason: str = "the redocking control reproduced only 4 A") -> DockingSetup:
    """A setup the redocking control refused: nothing may ever be scored against it."""
    return DockingSetup(
        status="refused",
        receptor=receptor,
        receptor_kind="experimental",
        redock_rmsd_max_a=2.0,
        wording="No score may be produced from this receptor: the setup was refused.",
        refusal_reasons=[reason],
    )


class StubWorkspace:
    """A `DockingWorkspace` stand-in: no RDKit, no subprocess, scores taken from a table.

    `compounds` maps a SMILES string to `(inchikey, score)`; a score of None means the engine ran and
    produced no pose, which is a failure and never a good score.
    """

    def __init__(
        self,
        compounds: Mapping[str, tuple[str, float | None]],
        *,
        setup: DockingSetup | None = None,
        unavailable: bool = False,
        seed: int = 0,
        exhaustiveness: int = 8,
        stopped_because: str | None = None,
    ) -> None:
        self.compounds = dict(compounds)
        self._setup = setup
        self.unavailable = unavailable
        self.seed = seed
        self.exhaustiveness = exhaustiveness
        self.stopped_because = stopped_because
        self.batches: list[list[str]] = []
        self.single: list[str] = []

    # -- plumbing the real workspace exposes ------------------------------------------------------

    def binary_path(self) -> Path:
        if self.unavailable:
            raise VinaUnavailableError(VINA_INSTALL_MESSAGE)
        return Path("/opt/vina/vina_1.2.7")

    def version(self) -> str:
        return VINA_VERSION

    def get_setup(self, kind: str, identifier: str) -> DockingSetup | None:
        if self._setup is None:
            return None
        if self._setup.receptor.strip().upper() != identifier.strip().upper():
            return None
        return self._setup

    def describe_sites(self, **_kwargs: Any) -> list[Any]:
        return []

    # -- docking ---------------------------------------------------------------------------------

    def _result(self, smiles: str) -> DockingResult:
        inchikey, score = self.compounds.get(smiles, (fake_inchikey(smiles), None))
        receptor = self._setup.receptor if self._setup is not None else ""
        if score is None:
            return DockingResult(
                status="failed",
                inchikey=inchikey,
                receptor=receptor,
                box=BOX,
                exhaustiveness=self.exhaustiveness,
                seed=self.seed,
                vina_version=VINA_VERSION,
                wording="No score was produced.",
                refusal_reasons=["the engine produced no pose in this box"],
            )
        return DockingResult(
            status="ok",
            inchikey=inchikey,
            receptor=receptor,
            box=BOX,
            poses=[Pose(rank=1, score_kcal_mol=score, rmsd_lb=0.0, rmsd_ub=0.0)],
            best_score=score,
            exhaustiveness=self.exhaustiveness,
            seed=self.seed,
            vina_version=VINA_VERSION,
            wording="Scores a number under AutoDock Vina.",
        )

    def dock_smiles(self, *, kind: str, identifier: str, smiles: str, exhaustiveness: int | None = None) -> DockingResult:
        setup = self.get_setup(kind, identifier)
        if setup is None or setup.status != "ok":
            # The real workspace refuses the same way: no verified setup, no score (contract 16.3).
            raise DockingError(
                "no verified docking setup exists for that receptor: prepare one first, so the box and the "
                "redocking control are in place before anything is scored"
            )
        self.single.append(smiles)
        self.binary_path()
        return self._result(smiles)

    def dock_smiles_many(
        self,
        *,
        kind: str,
        identifier: str,
        smiles: Sequence[str],
        max_ligands: int,
        total_budget_s: float,
        exhaustiveness: int | None = None,
    ) -> DockingBatch:
        wanted = list(smiles)[:max_ligands]
        self.batches.append(wanted)
        self.binary_path()
        results = [self._result(text) for text in wanted]
        completed = [item for item in results if item.status == "ok"]
        return DockingBatch(
            status="ok" if self.stopped_because is None else "partial",
            n_requested=len(wanted),
            n_attempted=len(wanted),
            n_completed=len(completed),
            n_failed=len(wanted) - len(completed),
            stopped_because=self.stopped_because,
            results=results,
            wording=f"{len(completed)} of {len(wanted)} compounds were scored.",
        )
