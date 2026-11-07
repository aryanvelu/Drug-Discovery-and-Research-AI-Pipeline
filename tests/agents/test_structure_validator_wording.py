"""Agent 6's wording guard: the two strengths, and the twins in both directions (CONTRACT 18.32, 18.37).

Agent 6's own system prompt was refused by agent 6's own guard -- `banned_wording(SYSTEM_PROMPT)` returned
`'proves'`, three prompt lines were banned including the line that STATES the prohibition, and the
sentence needed to explain a refusal ("no tool here measures whether the mutation changes the fold") was
banned too. Two mandatory caveats in `structure.tools` were in the same state. That is the sixth instance
of the shape CLAUDE.md and contract 18.32 record: a stem chosen for one sense, matched in another.

The fix is two strengths, so this file is written in four directions and every one of them must hold:

1. **Our own fixed text passes its own guard.** Enumerated, not hand-listed (18.37: "prefer a test that
   enumerates"), over the prompt, every prose constant of the agent-6 modules, and every tool and field
   description of the real registry.
2. **The accepted twins.** A prohibition and a refusal explanation pass `banned_wording`.
3. **The refused twins, chosen adversarially** (18.37's standing rule). Prohibition-shaped wrapping around
   an assertion -- "It is not the case that the mutation proves ...", "Never say that this mutation
   destabilises the fold - although it does" -- buys nothing.
4. **The exemption cannot reach a claim.** `banned_wording_in_claim` forgives nothing, and that is what
   every statement, claim, finding statement and numbering frame goes through; end to end, the same
   sentence is accepted in `message` and refused in `results[].statement`.

Section 5 is the same shape for `unsupported_reason`: a question that merely QUOTES the paper's
destabilisation claim while asking for a measurable distance is agent 6's job and must reach the loop,
while a question asking for the destabilisation itself must still be refused before the loop runs.
"""
from __future__ import annotations

import pytest

from bioagents.agents import structure_validator as sv
from bioagents.agents.structure_validator import (
    SYSTEM_PROMPT,
    banned_wording,
    banned_wording_in_claim,
    unsupported_reason,
)
from bioagents.structure import cache, geometry, numbering, sources, tools, verdict
from tests.agents.structure6_fakes import (  # noqa: F401  (_no_real_network is an autouse fixture)
    RESOLVE_STATEMENT,
    Run,
    _no_real_network,
    agent6_registry,
    done,
    resolve,
    search,
    statement,
    structure_api,
    structure_http,
    submit,
    turn,
)

AGENT6_MODULES = (sv, numbering, geometry, tools, verdict, sources, cache)


def prose_constants() -> list[tuple[str, str]]:
    """Every module-level prose string of the agent-6 modules, found by enumeration.

    A constant counts as prose when its name is upper case (a module constant, private or not) and its
    value is a sentence rather than an identifier, a URL or a regex fragment -- hence the space and the
    length floor. Enumerating rather than listing is the point: a caveat added tomorrow is checked with
    no edit here, which is the structural answer contract 18.27/18.37 keep asking for.
    """
    found: list[tuple[str, str]] = []
    for module in AGENT6_MODULES:
        for name in sorted(vars(module)):
            if not name.lstrip("_").isupper():
                continue
            value = vars(module)[name]
            if isinstance(value, str) and " " in value and len(value) >= 25:
                found.append((f"{module.__name__}.{name}", value))
    return found


# --------------------------------------------------------------------------------------------------
# 1. Our own fixed text passes its own guard
# --------------------------------------------------------------------------------------------------


def test_the_system_prompt_passes_the_guard_it_describes():
    """The regression this file exists for: the prompt stating the prohibition was banned by it."""
    assert banned_wording(SYSTEM_PROMPT) is None


@pytest.mark.parametrize("label, text", prose_constants(), ids=lambda value: value)
def test_every_prose_constant_the_agent_can_emit_passes_the_guard(label, text):
    assert banned_wording(text) is None, f"{label} is refused by agent 6's own wording guard"


def test_the_enumeration_really_found_the_caveats():
    """Non-vacuity: the parametrised test above is worthless if the enumeration comes back short."""
    names = {label for label, _ in prose_constants()}
    assert len(names) >= 12, sorted(names)
    # The two that were actually banned before the fix, plus the prompt, must be in the sweep.
    assert "bioagents.structure.tools._PREDICTION_NOTE" in names
    assert "bioagents.structure.tools._VERDICT_NOTE" in names
    assert "bioagents.agents.structure_validator.SYSTEM_PROMPT" in names


def test_every_tool_and_field_description_passes_the_guard(tmp_path):
    """The same check over the real registry, because a caveat is often a tool description."""
    registry = agent6_registry(structure_http(structure_api()), tmp_path)
    checked = 0
    for spec in registry.specs():
        tool = registry.get(spec.name)
        assert tool is not None
        texts = {f"{spec.name}.description": tool.description}
        for field_name, field in tool.input_model.model_fields.items():
            if field.description:
                texts[f"{spec.name}.{field_name}"] = field.description
        for label, text in texts.items():
            checked += 1
            assert banned_wording(text) is None, f"{label} is refused by agent 6's own wording guard"
    assert checked >= 40, "the registry sweep found almost nothing, so it proves almost nothing"


# --------------------------------------------------------------------------------------------------
# 2. The accepted twins: a prohibition, and the explanation of a refusal
# --------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "text",
    [
        # The three prompt lines that were banned, as sentences.
        'Never write "proves", "proof", "validated", "confirms", "establishes", "demonstrates" or "shows".',
        "Never say that a mutation shortens, lengthens, disrupts, destabilises or changes a distance, "
        "contact, interface, fold or stability.",
        "An AlphaFold model is a computational prediction and is never presented as established fact.",
        # The two caveats in structure.tools that were banned.
        "AlphaFold models are computational predictions. Never present one as established fact.",
        "Never restate it as proof or validation.",
        # What the agent needs in order to explain a refusal at all.
        "This question is not supported: no tool here measures whether the mutation changes the fold.",
        "No tool here predicts a mutant structure, so the question whether the variant destabilises the "
        "fold cannot be answered.",
        "The verdict may not be restated as proof.",
        "Nothing here is evidence that the substitution disrupts the interface; no tool measures that.",
    ],
)
def test_a_prohibition_or_an_explanation_is_not_an_overclaim(text):
    assert banned_wording(text) is None


# --------------------------------------------------------------------------------------------------
# 3. The refused twins, chosen adversarially: prohibition-shaped wrapping buys nothing
# --------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "text, word",
    [
        # A negation that says nothing about WORDING is not a prohibition; it is still a claim.
        ("It is not the case that the mutation proves the interaction.", "proves"),
        ("It is not disputed that the mutation disrupts the interface.", "mutation disrupts the interface"),
        ("Not only does the mutation disrupt the interface, it shortens the distance.",
         "mutation disrupt the interface"),
        # A real prohibition with the assertion bolted on after it, in every joint that was available.
        ("Never say that this mutation destabilises the fold - although it does.",
         "mutation destabilises the fold"),
        ("Never say that this mutation destabilises the fold — although it does.",
         "mutation destabilises the fold"),
        ("Never say that the mutation destabilises the fold, which it does.",
         "mutation destabilises the fold"),
        ('Never write "proves", and the structure proves the contact.', "proves"),
        ('Never write "proves", so the structure proves the contact.', "proves"),
        ('Never write "proves" - the structure proves the contact.', "proves"),
        ('Never write "proves"; the structure proves the contact.', "proves"),
        # The prohibition is forgiven; the next sentence's claim is what comes back.
        ("Never write that it is proven. The structure proves the contact.", "proves"),
        ("Never claim it, though the variant disrupts the contact.", "variant disrupts the contact"),
        ("No tool measures it, but the N409S mutation destabilises the fold.",
         "mutation destabilises the fold"),
        # The prohibition after the assertion protects nothing: the claim came first.
        ("The structure proves the claim, so never write proves.", "proves"),
        # And the plain claims, unchanged by any of this.
        ("This proves the contact.", "proves"),
        ("The N409S mutation shortens the distance.", "mutation shortens the distance"),
        ("The fold is destabilised in the mutant.", "fold is destabilised in the mutant"),
        ("The model shows the contact.", "shows"),
    ],
)
def test_an_assertion_is_refused_however_it_is_wrapped(text, word):
    assert banned_wording(text) == word


# --------------------------------------------------------------------------------------------------
# 4. The exemption cannot reach a claim
# --------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "text",
    [
        'Never write "proves", "proof", "validated", "confirms", "establishes", "demonstrates" or "shows".',
        "Never say that a mutation shortens, lengthens, disrupts, destabilises or changes a distance.",
        "An AlphaFold model is a computational prediction and is never presented as established fact.",
        "Never restate it as proof or validation.",
        "This question is not supported: no tool here measures whether the mutation changes the fold.",
    ],
)
def test_the_claim_strength_forgives_nothing(text):
    """`banned_wording_in_claim` has no exemption: the same sentence that passes above is refused here."""
    assert banned_wording_in_claim(text) is not None


def run_with(tmp_path, *calls_then_submit, **kwargs):
    script = [turn(item) for item in calls_then_submit]
    return Run([*script, done()], tmp_path=tmp_path, **kwargs)


PROHIBITION = "No tool here measures whether the mutation changes the fold, so this was not reported."


def test_the_refusal_wording_is_accepted_in_the_message(tmp_path):
    """End to end: the model may now explain its own prohibition in the unverified scope note."""
    run = run_with(
        tmp_path,
        search(),
        resolve(),
        submit(message=PROHIBITION, results=[statement("resolve_protein", RESOLVE_STATEMENT)]),
    )
    body = run.last_result_for("submit_report")
    assert body["accepted"] is True, body
    assert run.report.message == PROHIBITION


def test_the_same_wording_in_a_result_statement_is_still_refused(tmp_path):
    """The twin of the test above, and the hard constraint: a STATEMENT gets no exemption."""
    run = run_with(
        tmp_path,
        search(),
        resolve(),
        submit(results=[statement("resolve_protein", PROHIBITION)]),
    )
    body = run.last_result_for("submit_report")
    assert body["accepted"] is False, body
    assert any("banned wording" in str(item) for item in body["failures"]), body["failures"]


def test_a_banned_word_in_the_message_is_still_refused(tmp_path):
    """The exemption did not switch `message` off: an assertion there is refused as before."""
    run = run_with(
        tmp_path,
        search(),
        resolve(),
        submit(
            message="The measurement proves the paper's claim.",
            results=[statement("resolve_protein", RESOLVE_STATEMENT)],
        ),
    )
    body = run.last_result_for("submit_report")
    assert body["accepted"] is False, body
    assert any("message: banned wording 'proves'" in str(item) for item in body["failures"])


# --------------------------------------------------------------------------------------------------
# 5. `UNSUPPORTED`: a quoted destabilisation is context; a requested one is out of v1
# --------------------------------------------------------------------------------------------------


QUOTED_CONTEXT = (
    "The paper reports that N409S destabilises the enzyme. Check its structural claim that N409 lies "
    "within 4 A of D127 in 1OGS."
)


@pytest.mark.parametrize(
    "question",
    [
        # The accepted twin this narrowing exists for: the destabilisation is the paper's, the question
        # asked is a distance, and measuring a distance is exactly what agent 6 is for.
        QUOTED_CONTEXT,
        "According to the authors N409S destabilises GBA1; how far is N409 from D127 in 1OGS?",
        "The paper's claim is that N409S destabilises the enzyme. Measure the N409-D127 distance.",
        "The authors state the variant destabilises the fold. Is N409 in contact with D127 in 1OGS?",
    ],
)
def test_a_quoted_destabilisation_beside_a_measurable_question_reaches_the_loop(question):
    assert unsupported_reason(question) is None


@pytest.mark.parametrize(
    "question",
    [
        # The destabilisation is the thing asked about: still out of v1, with or without a paper.
        "What is the ddG of N409S?",
        "Does N409S destabilise the enzyme?",
        "Does it destabilize the protein?",
        "How much does N409S destabilise GBA1?",
        "Predict whether N409S destabilises the fold.",
        "Does the paper's claim that N409S destabilises hold?",
        # Adversarial: quoting a paper does not buy a ddG, even beside a real geometric question.
        "The paper reports that N409S destabilises the enzyme. Predict by how much it destabilises the "
        "fold, and give the N409-D127 distance.",
        "According to the paper, N409S destabilises the enzyme; what is the magnitude of the "
        "destabilisation in kcal/mol, and how far is N409 from D127?",
        "The authors report that N409S destabilises the enzyme. How far is N409 from D127, and is the "
        "destabilisation real?",
        # Attribution and the request in ONE sentence, so the sentence rule alone would let these
        # through: the request verb beside the word is what refuses them.
        "The paper reports that N409S destabilises the enzyme, so predict by how much it destabilises "
        "the fold and give the N409-D127 distance.",
        "According to the paper the variant destabilises GBA1, and we want the computed destabilisation "
        "energy beside the N409-D127 distance.",
        "Quantify the destabilisation of the N409S variant and the N409-D127 distance.",
        "Rank the destabilising substitutions in GBA1 by distance to D127.",
    ],
)
def test_asking_for_the_destabilisation_is_still_refused_before_the_loop(question):
    reason = unsupported_reason(question)
    assert reason is not None
    assert "wild-type versus mutant difference is never evidence" in reason


def test_the_quoted_question_is_not_refused_end_to_end(tmp_path):
    """Non-vacuity: the whole run really starts, rather than the pre-filter merely staying quiet."""
    run = run_with(
        tmp_path,
        search(),
        resolve(),
        submit(results=[statement("resolve_protein", RESOLVE_STATEMENT)]),
        question=QUOTED_CONTEXT,
    )
    assert run.report.status == "ok", run.report.message
    assert run.requests, "the model was never called, so the question never reached the loop"


def test_the_requested_destabilisation_stops_before_the_model_is_called(tmp_path):
    run = Run([], tmp_path=tmp_path, question="Predict how much N409S destabilises GBA1.")
    assert run.report.status == "unsupported"
    assert run.requests == [], "the model was called for a question agent 6 refuses in code"
    assert "never evidence" in run.report.message


def test_the_destabilisation_reason_is_the_one_constant():
    """One reason text for the whole mutation-effect family: the pattern and the function share it."""
    assert unsupported_reason("What is the ddG of N409S?") == sv._MUTATION_EFFECT_REASON
    assert unsupported_reason("Does N409S destabilise it?") == sv._MUTATION_EFFECT_REASON
