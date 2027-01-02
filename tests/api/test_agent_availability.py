"""`GET /v1/agents` must tell a caller which agents this deployment can actually run.

The bug these tests exist to prevent is a listing that promises a run the run path then refuses: the UI
shows a form for `dock`, a researcher fills it in, waits, and gets a 503 saying the Vina binary is not
installed -- which in the planned container it never will be. The fix is one predicate
(`runner.unavailable_reason`) that the listing reports and `AgentRunner.run` refuses on, so the two
cannot say different things.

What these tests deliberately do **not** accept as evidence (docs/BENCHMARKS.md section 6: a green suite
proves something only about the code it runs):

* They never check `_check_available` on its own. Every agreement test calls `AgentRunner.run`, because
  it is `run` that a caller reaches and `run` that must refuse. A gate moved out of `run` into a method
  nobody calls would pass a test written against the method and fail these.
* They never hand-write the list of fourteen agents. Every enumeration comes from `REQUEST_MODELS`, and
  every capability from `CAPABILITIES`, so an agent or a capability added later is covered the day it is
  added rather than the day someone remembers this file.
* They check both directions: that a missing capability marks the agents that need it, and that it
  marks **only** those. An over-wide gate would refuse correct runs, which is the failure mode CLAUDE.md
  records as having misfired a dozen times -- it looks like the agent being useless rather than wrong.

No model, no database and no network: the availability answer is read off `Settings` alone, and the one
POST made here is refused before any wiring is built.
"""
from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from pydantic import BaseModel

from bioagents.api import runner as runner_module
from bioagents.api.app import create_app
from bioagents.api.auth import ApiKeyStore
from bioagents.api.runner import CAPABILITIES, AgentRunner, AgentUnavailable, unavailable_reason
from bioagents.api.schemas import REQUEST_MODELS, StrictModel
from bioagents.config import Settings

API_KEY = "t" * 40
AUTH = {"Authorization": f"Bearer {API_KEY}"}

# Enough to pass every request model's own validation; nothing here is ever sent anywhere.
SAMPLE_TEXT = "Is TREM2 a good therapeutic target for Alzheimer disease?"
SAMPLE_GENE = "TREM2"


# --------------------------------------------------------------------------------- settings and fakes


def _no_database() -> Any:
    raise AssertionError("these tests must not open a database connection")


def _no_llm(_settings: Settings) -> Any:
    raise AssertionError("these tests must not build a model client")


def _no_embedder() -> Any:
    raise AssertionError("these tests must not load the embedder")


def settings_with(tmp_path: Path, *, ncbi: bool = True, vina: bool = True) -> Settings:
    """Settings for a deployment configured for all, some or none of the capabilities.

    The Vina path points at a real file in `tmp_path` so this is a configuration difference and not an
    accident of the path not existing: `Settings.vina_binary` is None or a path, and the gate reads
    exactly that.
    """
    binary = tmp_path / "vina"
    binary.write_text("#!/bin/sh\nexit 1\n", encoding="utf-8")
    return Settings(
        ncbi_email="someone@example.org" if ncbi else None,
        vina_binary=binary if vina else None,
    )


def payload_for(agent: str) -> StrictModel:
    """A minimal valid request body for one agent, built from the agent's own published schema.

    Derived, not hand-written: the required fields come from `model_json_schema()`, so an agent whose
    inputs change does not quietly fall out of these tests. A required field that is not a plain string
    fails here loudly rather than being skipped.
    """
    model = REQUEST_MODELS[agent]
    schema = model.model_json_schema()
    values: dict[str, Any] = {}
    for field in schema.get("required", ()):
        declared = schema["properties"][field]
        assert declared.get("type") == "string", (
            f"{agent}.{field} is no longer a string; this helper needs a value for it"
        )
        values[field] = SAMPLE_GENE if field == "gene" else SAMPLE_TEXT
    return model(**values)


class _StubReport(BaseModel):
    """What a stubbed agent hands back: the shape `run` reads (a status and a findings list)."""

    status: str = "ok"
    findings: list[Any] = []


class GatedRunner(AgentRunner):
    """A real `AgentRunner` with everything *after* the availability gate replaced by a stub.

    The point is that `run` itself is exercised -- its argument check, its gate, its run-row handling --
    while no agent, model, database or HTTP client is built. `ran` records which agents got past the
    gate, so a test can assert that an agent the listing called available really does proceed.
    """

    def __init__(self, settings: Settings) -> None:
        super().__init__(settings, conn_factory=_no_database, llm_factory=_no_llm,
                         embedder_factory=_no_embedder, curate=False)
        self.ran: list[str] = []

    def _create_run_row(self, agent: str, inputs: dict[str, Any], caller: str,
                        user_id: str | None = None) -> str | None:
        return "00000000-0000-0000-0000-000000000001"

    def _finish_run_row(self, run_id: str, status: str, output: dict[str, Any]) -> None:
        return None

    def _build_logger(self, run_id: str | None, *, to_postgres: bool | None = None) -> tuple[Any, Any, Any]:
        from bioagents.steplog import MemorySink, StepLogger

        memory = MemorySink()
        return StepLogger(run_id=run_id or "stub", sinks=[memory]), memory, None

    def _run_ask(self, payload: Any, *, caller: str, user_id: str | None = None,
                 on_run_id: Any = None) -> Any:
        self.ran.append("ask")
        return runner_module.RunOutcome(agent="ask", status="ok", result={}, usage=self._empty_usage(),
                                        run_id=None)

    @staticmethod
    def _empty_usage() -> Any:
        from bioagents.api.schemas import UsageSummary

        return UsageSummary()


@pytest.fixture
def stubbed_handlers(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Replace every per-agent handler with a stub, so `run` can be called for all fourteen agents."""

    def make(name: str) -> Any:
        def handler(self: GatedRunner, _payload: Any, _logger: Any) -> Any:
            self.ran.append(name)
            return _StubReport()

        return handler

    monkeypatch.setattr(runner_module, "_HANDLERS",
                        {name: make(name) for name in runner_module._HANDLERS})
    yield


def client_for(settings: Settings) -> TestClient:
    """The whole app over these settings, with one API key and nothing read from the real environment."""
    app = create_app(
        settings,
        api_keys=ApiKeyStore.parse(f"test:{API_KEY}"),
        conn_factory=_no_database,
        environ={},
    )
    return TestClient(app)


def listed(client: TestClient) -> dict[str, dict[str, Any]]:
    """`GET /v1/agents`, keyed by agent name."""
    response = client.get("/v1/agents", headers=AUTH)
    assert response.status_code == 200, response.text
    body = response.json()
    return {entry["name"]: entry for entry in body["result"]["agents"]}


def marked_unavailable_from(entries: dict[str, dict[str, Any]]) -> set[str]:
    """The names the listing marked as unrunnable here."""
    return {name for name, entry in entries.items() if not entry["available"]}


# ------------------------------------------------------------------------------------ the listing


def test_a_fully_configured_deployment_lists_every_agent_as_available(tmp_path: Path) -> None:
    with client_for(settings_with(tmp_path)) as client:
        entries = listed(client)
    assert set(entries) == set(REQUEST_MODELS)
    assert len(entries) == 14
    assert marked_unavailable_from(entries) == set()
    assert all(entry["available"] is True for entry in entries.values())
    assert all(entry["unavailable_reason"] is None for entry in entries.values())


def test_without_an_ncbi_contact_only_the_agents_that_need_one_are_marked(tmp_path: Path) -> None:
    with client_for(settings_with(tmp_path, ncbi=False)) as client:
        entries = listed(client)
    # Written out, not derived from the capability: a test that reads the same constant the code reads
    # would still pass if someone widened that constant to block an agent that needs no NCBI contact.
    # T20 widened it from {"ask"} to these five, because variant, transcripts, structure and dock all
    # build the structure client, which refuses an anonymous contact exactly as the NCBI client does --
    # so they were listed available and then 500'd. The literal list is the point: it must be edited
    # deliberately, with a reason, and never derived from the thing it checks.
    assert marked_unavailable_from(entries) == {"ask", "dock", "structure", "transcripts", "variant"}
    assert set(runner_module.NCBI_CONTACT.agents) == {"ask", "dock", "structure", "transcripts", "variant"}
    assert entries["ask"]["unavailable_reason"] == runner_module.NCBI_CONTACT.reason
    # The accepted twin: every other agent is still offered, with no reason attached.
    for name, entry in entries.items():
        if name not in runner_module.NCBI_CONTACT.agents:
            assert entry["available"] is True, name
            assert entry["unavailable_reason"] is None, name


def test_without_the_vina_binary_only_dock_is_marked(tmp_path: Path) -> None:
    with client_for(settings_with(tmp_path, vina=False)) as client:
        entries = listed(client)
    assert marked_unavailable_from(entries) == {"dock"}
    assert set(runner_module.VINA_BINARY.agents) == {"dock"}
    assert entries["dock"]["unavailable_reason"] == runner_module.VINA_BINARY.reason
    assert entries["compound"]["available"] is True  # also a small-molecule agent, and it needs no binary


def test_a_deployment_with_nothing_configured_marks_both_and_still_lists_all_fourteen(
    tmp_path: Path,
) -> None:
    with client_for(settings_with(tmp_path, ncbi=False, vina=False)) as client:
        entries = listed(client)
    assert len(entries) == 14, "an unrunnable agent is marked, never dropped from the list"
    assert marked_unavailable_from(entries) == {"ask", "dock", "structure", "transcripts", "variant"}


def test_the_descriptor_stays_additive_for_a_client_that_knows_nothing_about_availability(
    tmp_path: Path,
) -> None:
    """Nothing a pre-T10 client reads has been removed or renamed, and the defaults mean "runnable"."""
    with client_for(settings_with(tmp_path, vina=False)) as client:
        entries = listed(client)
    for name, entry in entries.items():
        assert set(entry) == {"name", "description", "path", "input_schema", "available",
                              "unavailable_reason"}
        assert entry["path"] == f"/v1/agents/{name}/run"
        assert isinstance(entry["description"], str) and entry["description"]
        assert isinstance(entry["input_schema"], dict) and entry["input_schema"]


# ------------------------------------------------------------- the listing and the run path agree


@pytest.mark.parametrize("agent", sorted(REQUEST_MODELS))
@pytest.mark.parametrize(
    ("ncbi", "vina"),
    [(True, True), (False, True), (True, False), (False, False)],
    ids=["all-configured", "no-ncbi", "no-vina", "nothing-configured"],
)
def test_the_listing_and_the_run_path_agree_for_every_agent(
    agent: str, ncbi: bool, vina: bool, tmp_path: Path, stubbed_handlers: None
) -> None:
    """For all 14 agents and all four configurations: what `/v1/agents` says is what `run` does.

    `run` is the method under test, not `_check_available`: a caller reaches `run`, so the gate has to
    be there. When the listing says available, `run` must get past the gate (the stub records it); when
    it says unavailable, `run` must raise `AgentUnavailable` carrying the very sentence that was listed.
    """
    settings = settings_with(tmp_path, ncbi=ncbi, vina=vina)
    with client_for(settings) as client:
        entry = listed(client)[agent]

    runner = GatedRunner(settings)
    payload = payload_for(agent)

    if entry["available"]:
        assert entry["unavailable_reason"] is None
        outcome = runner.run(agent, payload, caller="test")
        assert runner.ran == [agent], "the listing said available, so the run must have started"
        assert outcome.agent == agent
    else:
        with pytest.raises(AgentUnavailable) as raised:
            runner.run(agent, payload, caller="test")
        assert str(raised.value) == entry["unavailable_reason"]
        assert runner.ran == [], "the run was refused, so nothing should have been started"


@pytest.mark.parametrize("capability", CAPABILITIES, ids=lambda cap: sorted(cap.agents)[0])
def test_each_capability_blocks_exactly_the_agents_it_names(
    capability: runner_module.Capability, tmp_path: Path
) -> None:
    """One capability missing marks its own agents and no others, in the listing and in the runner."""
    missing = settings_with(tmp_path, ncbi=capability is not runner_module.NCBI_CONTACT,
                            vina=capability is not runner_module.VINA_BINARY)
    blocked = {name for name in REQUEST_MODELS if unavailable_reason(name, missing) is not None}
    assert blocked == set(capability.agents)
    with client_for(missing) as client:
        assert marked_unavailable_from(listed(client)) == set(capability.agents)


def test_every_capability_names_agents_this_api_serves() -> None:
    """A capability guarding an unknown agent name would gate nothing and be reported about nothing."""
    for capability in CAPABILITIES:
        assert capability.agents, "a capability with no agents blocks nothing"
        assert set(capability.agents) <= set(REQUEST_MODELS), capability.requirement


# ----------------------------------------------------------------------- the reason leaks nothing


def _every_reason(tmp_path: Path) -> list[str]:
    nothing = settings_with(tmp_path, ncbi=False, vina=False)
    reasons = [capability.reason for capability in CAPABILITIES]
    reasons += [capability.requirement for capability in CAPABILITIES]
    with client_for(nothing) as client:
        reasons += [entry["unavailable_reason"] for entry in listed(client).values()
                    if entry["unavailable_reason"] is not None]
    return reasons


def test_no_reason_carries_a_filesystem_path_a_host_or_a_configured_value(tmp_path: Path) -> None:
    """The reason names the missing capability and the variable that supplies it, and nothing else.

    A variable's *name* is in the public deployment docs, so `NCBI_EMAIL` and `VINA_BINARY` are fine. A
    path, a hostname, an address or whatever the variable happens to be set to is not: anyone who can
    list the agents reads these sentences.
    """
    configured = settings_with(tmp_path)
    secrets = [
        str(configured.vina_binary),
        str(tmp_path),
        "someone@example.org",
        configured.database_url,
    ]
    reasons = _every_reason(tmp_path)
    assert reasons, "there should be reasons to inspect"
    for reason in reasons:
        assert "/" not in reason, f"a reason looks like it carries a path: {reason!r}"
        assert "\\" not in reason
        assert "@" not in reason, f"a reason looks like it carries an address: {reason!r}"
        for secret in secrets:
            assert secret not in reason
        # Readable prose, not a dump of configuration.
        assert reason[0].islower() or reason[0].isupper()
        assert len(reason) < 200


# ------------------------------------------------------------------- the run endpoint is unchanged


def test_posting_to_an_unavailable_agent_still_answers_503_with_the_same_sentence(
    tmp_path: Path,
) -> None:
    """The listing is an early warning; the run endpoint is still the enforcement, and still a 503."""
    with client_for(settings_with(tmp_path, vina=False)) as client:
        listed_reason = listed(client)["dock"]["unavailable_reason"]
        response = client.post("/v1/agents/dock/run", headers=AUTH,
                               json=payload_for("dock").model_dump(mode="json"))
    assert response.status_code == 503
    body = response.json()
    assert body["type"] == "unavailable"
    assert body["detail"] == listed_reason


def test_listing_the_agents_still_needs_a_key(tmp_path: Path) -> None:
    """Availability says what this deployment is configured for, so it is not readable unauthenticated."""
    with client_for(settings_with(tmp_path, vina=False)) as client:
        assert client.get("/v1/agents").status_code == 401
