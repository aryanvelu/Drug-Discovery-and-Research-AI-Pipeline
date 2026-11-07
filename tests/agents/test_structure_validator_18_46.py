"""Agent 6's wording guard after contract 18.46 (commit 190ac8c): attacked in both directions.

18.46 added four things to `bioagents.agents.structure_validator`:

1. `_NAMED_EFFECT_RE` (both strengths): a named protein change (R273H, p.R273H, Arg273His, p.Arg273His)
   as the subject of an effect verb on a structure noun, with only auxiliaries between, plus the passive
   "the distance is shortened by N409S".
2. `_ANAPHOR_EFFECT_RE` via `_anaphoric_effect` (claim strength only): "it" / "this" / "that" at a clause
   start, or "the change", as the subject -- only when a mutation was named EARLIER in the text.
3. `predicted_instead_of_experimental_because` moved to the forgiving strength (`banned_wording`).
4. `_NEGATED_OVERCLAIM` / `_denied_overclaim_spans` (forgiving strength only): one overclaim verb under a
   direct negation is forgiven, unless a contrast or re-assertion follows in the same sentence.

CLAUDE.md "What wave 8 taught": every wording guard needs an accepted twin with the same letters, and an
over-wide guard refuses correct output. So every rule below is tested refused AND accepted, and section 6
pins each condition of each new regex with a sentence only that condition decides: the shipped regex is
rebuilt from the module's own fragments (asserted equal to the shipped pattern, so the rebuild is
faithful), one alternation is deleted, and the sentence is shown to flip.

Tests marked ``KNOWN BUG (18.46 ...)`` in their docstrings FAIL on purpose against 190ac8c: each is a
real over-wide or under-wide case found while attacking the change. They are left failing, not weakened,
per the test-writer rules; see the report that accompanies this file.
"""
from __future__ import annotations

import re

import pytest

from bioagents.agents import structure_validator as sv
from bioagents.agents.structure_validator import (
    SYSTEM_PROMPT,
    banned_wording,
    banned_wording_in_claim,
)
from tests.agents.structure6_fakes import (  # noqa: F401  (_no_real_network is an autouse fixture)
    EVALUATE_STATEMENT,
    PRIORITY_REASON,
    RESOLVE_STATEMENT,
    Run,
    _no_real_network,
    done,
    evaluate,
    find,
    resolve,
    search,
    statement,
    submit,
    turn,
)


def both(text: str) -> tuple[str | None, str | None]:
    """(forgiving result, claim-strength result) for one sentence."""
    return banned_wording(text), banned_wording_in_claim(text)


# --------------------------------------------------------------------------------------------------
# 1. Named protein change as the subject (both strengths)
# --------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "text, caught",
    [
        # The four notations.
        ("R273H shortens the distance to D281.", "R273H shortens the distance"),
        ("p.R273H disrupts the interface.", "p.R273H disrupts the interface"),
        ("Arg273His alters the contact with DNA.", "Arg273His alters the contact"),
        ("p.Arg273His destabilises the fold.", "p.Arg273His destabilises the fold"),
        # Auxiliaries, negation and adverbs in the run-up.
        ("R273H is predicted to shorten the distance.", "R273H is predicted to shorten the distance"),
        ("R273H would disrupt the interface.", "R273H would disrupt the interface"),
        ("N409S likely disrupts the contact.", "N409S likely disrupts the contact"),
        ("R273H does not shorten the distance.", "R273H does not shorten the distance"),
        # The one optional noun.
        ("The R273H change disrupts the contact.", "R273H change disrupts the contact"),
        # Lower case is still a name (the regex is case-insensitive).
        ("r273h shortens the distance.", "r273h shortens the distance"),
        # Passive, with "by" and "in", with and without the article.
        ("The distance is shortened by N409S.", "distance is shortened by N409S"),
        ("The fold is destabilised in p.Arg273His.", "fold is destabilised in p.Arg273His"),
        ("The interface is disrupted by the R273H change.", "interface is disrupted by the R273H"),
    ],
)
def test_a_named_change_asserted_to_alter_a_structure_is_refused_at_both_strengths(text, caught):
    assert sv._NAMED_EFFECT_RE.search(text).group(0) == caught
    forgiving, claim = both(text)
    assert forgiving == caught
    assert claim == caught


@pytest.mark.parametrize(
    "text",
    [
        # Measurement and location sentences that name a variant: agent 6's daily output.
        "R273H lies 4.2 Å from the interface.",
        "R273H lies 4.2 A from the interface, with pLDDT 91 beside that distance.",
        "N409S lies in a loop that shifts conformation between the two entries.",
        "N370S is N409S because the signal peptide changes the numbering of the structure.",
        "p.Arg273His sits at the DNA-binding interface of 1TSR.",
        "In 1OGS the residue mutated in N409S is 5 A from F370.",
        # Identifiers that look letter-digit-ish but are not protein changes.
        "P04062 changes conformation between the two entries.",
        "1OGS shifts the contact relative to 2V3D.",
        "AF-P04637-F1 changes conformation in the loop.",
        "Q9Y6K9 alters the interface between the two chains.",
        # A residue without a mutant is not a change.
        "R273 shortens nothing; it lies at the interface.",
        "Residue R273 alters its conformation between the two entries.",
    ],
)
def test_naming_a_variant_or_an_identifier_without_asserting_an_effect_passes_both(text):
    assert both(text) == (None, None)


@pytest.mark.parametrize(
    "token", ["P04062", "1OGS", "AF-P04637-F1", "R273", "Q9Y6K9", "A0A024R161", "6M0J"]
)
def test_accessions_pdb_and_alphafold_ids_and_bare_residues_are_not_names(token):
    assert sv._MUTATION_NAMED_RE.search(token) is None


@pytest.mark.parametrize("token", ["R273H", "p.R273H", "Arg273His", "p.Arg273His", "G2019S", "A53T"])
def test_real_protein_changes_are_names(token):
    assert sv._MUTATION_NAMED_RE.search(token) is not None


def test_a_prohibition_naming_the_change_is_forgiven_only_at_the_forgiving_strength():
    """Twin pair: the mention frame still covers the new pattern, and the claim strength still does not."""
    text = "No tool here measures whether R273H shortens the distance."
    assert banned_wording(text) is None
    assert banned_wording_in_claim(text) == "R273H shortens the distance"


# --------------------------------------------------------------------------------------------------
# 2. Anaphoric subject after a named change (claim strength only)
# --------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "text, caught",
    [
        ("N409S was modelled. It shortens the distance.", "It shortens the distance"),
        ("R273H sits at the interface; this disrupts the contact.", "this disrupts the contact"),
        ("The mutant was not modelled. It shortens the distance.", "It shortens the distance"),
        ("N409S was modelled and it shortens the distance.", "and it shortens the distance"),
        ("N409S was modelled, so it would likely disrupt the interface.",
         "so it would likely disrupt the interface"),
        ("The R273H substitution was modelled. The change disrupts the contact.",
         "The change disrupts the contact"),
        ("N409S was modelled, and the distance is shortened by it.", "distance is shortened by it"),
        ("p.Arg273His was read. That alters the packing.", "That alters the packing"),
    ],
)
def test_an_anaphoric_effect_after_a_named_mutation_is_refused_in_a_claim(text, caught):
    assert banned_wording_in_claim(text) == caught


@pytest.mark.parametrize(
    "text",
    [
        "N409S was modelled. It shortens the distance.",
        "R273H sits at the interface; this disrupts the contact.",
        "The R273H substitution was modelled. The change disrupts the contact.",
        "N409S was modelled, and the distance is shortened by it.",
    ],
)
def test_the_same_anaphoric_sentence_is_not_refused_at_the_forgiving_strength(text):
    """The anaphor rule is claim strength only (18.46): `message` and the priority reason do not run it."""
    assert banned_wording(text) is None


@pytest.mark.parametrize(
    "text",
    [
        # No mutation named anywhere before the pronoun.
        "D127 forms a salt bridge with R273; it stabilises the interface.",
        "Within AF-P04637-F1, R273 lies 4.2 A from D281; it stabilises the interface.",
        "1OGS was read at 2.0 A resolution. It changes conformation relative to 2V3D.",
        # A mutation named only AFTER the pronoun sentence.
        "It shortens the distance in the wild-type model, and N409S was not modelled.",
        # The pronoun refers to a measurement or a residue, with no effect verb.
        "N409S was modelled. It lies 4.2 Å from the interface.",
        "N409S was modelled. This distance was measured on the wild-type model.",
        # A noun between the determiner and the verb: the contact, not the mutation, is the subject.
        "N409S was modelled. This contact stabilises the fold.",
        # A relative "that" is not a clause-opening subject.
        "N409S lies in a loop that shifts conformation between the two entries.",
    ],
)
def test_an_anaphor_without_an_earlier_mutation_or_without_an_effect_passes_in_a_claim(text):
    assert banned_wording_in_claim(text) is None


@pytest.mark.parametrize(
    "text",
    [
        # Numbering frames go through `banned_wording_in_claim`, and this is the pronoun form of the
        # accepted twin "N370S is N409S because the signal peptide changes the numbering of the structure".
        "The legacy name N370S counts from the mature chain; this changes the numbering of the structure "
        "by 39 residues.",
        # A2A (the adenosine receptor) matches the letter-digit-letter shape, so it counts as a "named
        # mutation" and arms the anaphor rule for an ordinary conformational observation.
        "The A2A receptor was resolved at 2.1 A; it changes conformation on agonist binding.",
        # T4L (T4 lysozyme, a common crystallisation fusion) has the same shape.
        "The construct carries T4L in place of intracellular loop 3; it stabilises the packing.",
    ],
)
def test_known_bug_over_wide_anaphor_refuses_a_non_mutation_sentence(text):
    """KNOWN BUG (18.46 over-wide): each sentence is a correct, non-mutation statement, refused today.

    Cause: `_MUTATION_NAMED_RE` accepts any letter-digit-letter token as a "named change" (A2A, T4L, and
    the renumbered legacy name N370S, which here is the subject of a numbering sentence), and the anaphor
    then reads "this changes ... structure" / "it changes conformation" as a mutation effect. Left failing.
    """
    assert banned_wording_in_claim(text) is None


def test_known_bug_t4l_style_tokens_count_as_a_named_change():
    """KNOWN BUG (18.46 over-wide): the brief lists "T4L"-style tokens as must-not-be-names; they are."""
    assert sv._MUTATION_NAMED_RE.search("the T4L fusion") is None
    assert sv._MUTATION_NAMED_RE.search("the A2A receptor") is None


# --------------------------------------------------------------------------------------------------
# 3. Negation exemption (forgiving strength only)
# --------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "text",
    [
        "The entry does not resolve residues 400-420, so it cannot confirm the contact.",
        "The entry does not establish the interface.",
        "The model has not been validated for this construct.",
        "The contact isn't confirmed by the entry.",
        "The entry can't confirm the contact.",
        "The contact could not be confirmed in 1OGS.",
        "The deposited construct did not demonstrate the interface.",
    ],
)
def test_a_negation_directly_on_an_overclaim_verb_is_forgiven(text):
    assert banned_wording(text) is None


@pytest.mark.parametrize(
    "text",
    [
        "The entry does not resolve residues 400-420, so it cannot confirm the contact.",
        "The model has not been validated for this construct.",
    ],
)
def test_the_negation_exemption_never_reaches_a_claim(text):
    assert banned_wording_in_claim(text) is not None


@pytest.mark.parametrize(
    "text, word",
    [
        # A bare "not" is not a negation on the verb.
        ("The AlphaFold model not only proves the interaction, it measures it.", "proves"),
        ("The model does not merely confirm the contact but proves it.", "confirm"),
        # Re-assertion or contrast after the denial retracts it.
        ("The entry cannot confirm the contact, but it does.", "confirm"),
        ("The entry cannot confirm the contact, though in fact it does.", "confirm"),
        # A second overclaim bolted on after the forgiven one.
        ("The entry cannot confirm the contact and the model proves the interaction.", "proves"),
        ("The entry cannot confirm it, so the AlphaFold model demonstrates it.", "demonstrates"),
        # Exactly one word forgiven: a second overclaim verb in the same clause is still caught.
        ("The entry cannot confirm or establish the contact.", "establish"),
        # The plain overclaim, unchanged.
        ("The AlphaFold model proves the interaction.", "proves"),
        ("The experimental entry validated a different construct.", "validated"),
    ],
)
def test_the_negation_exemption_does_not_forgive_an_assertion(text, word):
    assert banned_wording(text) == word


def test_the_negation_exemption_does_not_cover_a_named_mutation_effect():
    """A denied effect is still a wild-type versus mutant statement, and the exemption is overclaim-only."""
    assert banned_wording("R273H does not shorten the distance.") == "R273H does not shorten the distance"


def test_known_bug_a_retraction_after_a_semicolon_is_not_seen():
    """KNOWN BUG (18.46 under-wide): the re-assertion search stops at `_SENTENCE_END`, which includes ";".

    So "cannot confirm the contact; in fact it does" keeps its denial forgiven although the second clause
    retracts it (the comma form, "..., though in fact it does", IS refused above). The same boundary is
    used by the older `_mention_spans`; only the forgiving strength (message, priority reason) is exposed.
    """
    assert banned_wording("The entry cannot confirm the contact; in fact it does.") == "confirm"


def test_known_bug_a_later_it_does_not_is_read_as_a_reassertion():
    """KNOWN BUG (18.46 over-wide): "because it does not resolve..." is a second denial, not a re-assertion.

    `_REASSERTION` matches the do-support "it does" with no look at a following "not", so the natural
    priority-reason wording below has its "cannot confirm" un-forgiven and is refused as 'confirm'.
    """
    assert banned_wording(
        "The PDB entry cannot confirm the contact because it does not resolve residue 409."
    ) is None


# --------------------------------------------------------------------------------------------------
# 4. The priority-reason field end to end, and `message`, through the real submit_report tool
# --------------------------------------------------------------------------------------------------


def run_with(tmp_path, *calls_then_submit, **kwargs):
    script = [turn(item) for item in calls_then_submit]
    return Run([*script, done()], tmp_path=tmp_path, **kwargs)


def submit_body(run):
    return run.last_result_for("submit_report")


NEGATED_REASON = (
    "The experimental entry does not resolve residues 400-420, so it cannot confirm the contact, and "
    "the AlphaFold DB model was read instead."
)


def test_a_negated_priority_reason_is_accepted_on_the_real_priority_path(tmp_path):
    """find lists an experimental entry, the verdict is on the model, so the reason is required and read."""
    run = run_with(
        tmp_path,
        search(),
        find(),
        evaluate(),
        submit(results=[statement("evaluate_claim", EVALUATE_STATEMENT)], because=NEGATED_REASON),
    )
    body = submit_body(run)
    assert body["accepted"] is True, body
    assert run.report.predicted_instead_of_experimental_because == NEGATED_REASON


@pytest.mark.parametrize(
    "because, word",
    [
        ("The AlphaFold model proves the interaction, so it was read instead.", "proves"),
        ("The entry cannot confirm the contact, but it does, so the model was read.", "confirm"),
        ("R273H shortens the distance, so the AlphaFold DB model was read.", "R273H shortens the distance"),
    ],
)
def test_an_asserted_overclaim_in_the_priority_reason_is_refused(tmp_path, because, word):
    run = run_with(
        tmp_path,
        search(),
        find(),
        evaluate(),
        submit(results=[statement("evaluate_claim", EVALUATE_STATEMENT)], because=because),
    )
    body = submit_body(run)
    assert body["accepted"] is False, body
    assert f"predicted_instead_of_experimental_because: banned wording {word!r}" in body["failures"]


def test_the_fixture_priority_reason_still_passes(tmp_path):
    """Regression: the reason every existing test uses is untouched by the strength change."""
    assert banned_wording(PRIORITY_REASON) is None
    run = run_with(
        tmp_path,
        search(),
        find(),
        evaluate(),
        submit(results=[statement("evaluate_claim", EVALUATE_STATEMENT)], because=PRIORITY_REASON),
    )
    assert submit_body(run)["accepted"] is True


ANAPHOR_TEXT = "The mutant was not modelled. It shortens the distance."


def test_the_anaphoric_sentence_is_accepted_in_message_end_to_end(tmp_path):
    run = run_with(
        tmp_path,
        search(),
        resolve(),
        submit(message=ANAPHOR_TEXT, results=[statement("resolve_protein", RESOLVE_STATEMENT)]),
    )
    assert submit_body(run)["accepted"] is True, submit_body(run)


def test_the_same_anaphoric_sentence_in_a_result_statement_is_refused_end_to_end(tmp_path):
    run = run_with(
        tmp_path,
        search(),
        resolve(),
        submit(results=[statement("resolve_protein", f"{RESOLVE_STATEMENT} {ANAPHOR_TEXT}")]),
    )
    body = submit_body(run)
    assert body["accepted"] is False, body
    assert any("It shortens the distance" in str(item) for item in body["failures"]), body["failures"]


# --------------------------------------------------------------------------------------------------
# 5. Regression: our own fixed text still passes its own guard
# --------------------------------------------------------------------------------------------------


def test_the_system_prompt_still_passes_the_forgiving_guard():
    assert banned_wording(SYSTEM_PROMPT) is None


@pytest.mark.parametrize("text", [RESOLVE_STATEMENT, EVALUATE_STATEMENT])
def test_the_fixture_statements_still_pass_the_claim_strength(text):
    assert banned_wording_in_claim(text) is None


# --------------------------------------------------------------------------------------------------
# 6. Mutation tests: each condition pinned by a sentence only it decides
# --------------------------------------------------------------------------------------------------

P, A, M = sv._PROTEIN_CHANGE, sv._AUXILIARY, sv._MUT
EA, EP, SN = sv._EFFECT_ACTIVE, sv._EFFECT_PASSIVE, sv._STRUCTURE_NOUN


def named_active(*, protein: str = P, noun: bool = True, aux_max: int = 4) -> str:
    optional_noun = rf"(?:\s+(?:change|{M}))?" if noun else ""
    return rf"\b{protein}{optional_noun}(?:\s+{A}){{0,{aux_max}}}\s+{EA}\b[^.;]{{0,40}}?\b{SN}\b"


def named_passive(*, preps: str = r"(?:by|in)", article: bool = True) -> str:
    the = r"(?:the\s+)?" if article else ""
    return rf"\b{SN}\b[^.;]{{0,40}}?\b{EP}\s+{preps}\s+{the}{P}\b"


ONE_LETTER_ONLY = rf"(?:p\.)?{sv._AA1}\d{{1,5}}{sv._AA1}"


def compile_(pattern: str) -> re.Pattern[str]:
    return re.compile(pattern, re.IGNORECASE)


def test_the_named_rebuild_is_the_shipped_pattern():
    """Faithfulness: every mutant below differs from the shipped regex by the one deletion it names."""
    assert f"{named_active()}|{named_passive()}" == sv._NAMED_EFFECT_RE.pattern


@pytest.mark.parametrize(
    "mutant, sentence",
    [
        ("no passive branch", "The distance is shortened by N409S."),
        ("passive without 'in'", "The fold is destabilised in p.Arg273His."),
        ("passive without the article", "The interface is disrupted by the R273H change."),
        ("no auxiliary run-up", "R273H is predicted to shorten the distance."),
        # "change" is itself an effect verb, so the short form ("The R273H change disrupts the contact")
        # is caught even with the optional noun deleted; only a run-up past 40 characters pins it.
        ("no optional noun",
         "The R273H change is predicted to disrupt the carefully measured salt-bridge contact."),
        ("one-letter codes only", "Arg273His shortens the distance."),
    ],
)
def test_each_named_condition_is_the_only_thing_refusing_its_sentence(mutant, sentence):
    builds = {
        "no passive branch": named_active(),
        "passive without 'in'": f"{named_active()}|{named_passive(preps='by')}",
        "passive without the article": f"{named_active()}|{named_passive(article=False)}",
        "no auxiliary run-up": f"{named_active(aux_max=0)}|{named_passive()}",
        "no optional noun": f"{named_active(noun=False)}|{named_passive()}",
        "one-letter codes only": f"{named_active(protein=ONE_LETTER_ONLY)}|{named_passive()}",
    }
    # No other pattern catches it, so the shipped named regex is the line of defence ...
    assert sv._MUTANT_EFFECT_RE.search(sentence) is None
    assert sv.OVERCLAIM_RE.search(sentence) is None
    assert sv._NAMED_EFFECT_RE.search(sentence) is not None
    assert banned_wording_in_claim(sentence) is not None
    # ... and the mutant lets it through.
    assert compile_(builds[mutant]).search(sentence) is None


def test_the_p_dot_prefix_is_redundant_for_detection():
    """Observation, not a bug: `\\b` already matches between "." and "R", so deleting `(?:p\\.)?` changes
    whether "p.R273H shortens the distance" is caught not at all, only the matched text. Documented so the
    mutation table above does not pretend to pin it."""
    no_prefix = compile_(named_active(protein=rf"(?:{sv._AA1}\d{{1,5}}{sv._AA1})"))
    assert no_prefix.search("p.R273H shortens the distance.").group(0) == "R273H shortens the distance"


ANAPHOR_START = sv._ANAPHOR_START


def anaphor(*, start: str = ANAPHOR_START, change: bool = True, passive: bool = True) -> str:
    subject = rf"(?:{start}(?:it|this|that)" + (r"|\b(?:the|this|that)\s+change)" if change else ")")
    active = rf"{subject}(?:\s+{A}){{0,4}}\s+{EA}\b[^.;]{{0,40}}?\b{SN}\b"
    passive_branch = rf"|\b{SN}\b[^.;]{{0,40}}?\b{EP}\s+by\s+(?:it|this|that|the\s+change)\b"
    return active + (passive_branch if passive else "")


def anaphoric_with(pattern: str, text: str, *, earlier_only: bool = True) -> str | None:
    """`_anaphoric_effect` with a substitute regex and, optionally, the "earlier" condition removed."""
    for match in compile_(pattern).finditer(text):
        end = match.start() if earlier_only else len(text)
        if sv._MUTATION_NAMED_RE.search(text, 0, end) is not None:
            return match.group(0).strip()
    return None


def test_the_anaphor_rebuild_is_the_shipped_pattern():
    assert anaphor() == sv._ANAPHOR_EFFECT_RE.pattern
    # And the rebuilt function agrees with the shipped one on a refused and an accepted sentence.
    for text in ("N409S was modelled. It shortens the distance.", "D127 binds R273; it stabilises the fold."):
        assert anaphoric_with(anaphor(), text) == sv._anaphoric_effect(text)


def test_the_anaphor_call_is_the_only_thing_refusing_a_pronoun_claim():
    """Deleting `return _anaphoric_effect(...)` from banned_wording_in_claim lets this through."""
    text = "N409S was modelled. It shortens the distance."
    assert all(pattern.search(text) is None for pattern in sv._WORDING_PATTERNS)
    assert banned_wording_in_claim(text) == "It shortens the distance"


@pytest.mark.parametrize(
    "mutant, sentence",
    [
        ("no conjunction start", "N409S was modelled and it shortens the distance."),
        ("no 'the change' subject", "The R273H substitution was modelled. The change disrupts the contact."),
        ("no passive branch", "N409S was modelled, and the distance is shortened by it."),
    ],
)
def test_each_anaphor_branch_is_the_only_thing_refusing_its_sentence(mutant, sentence):
    builds = {
        "no conjunction start": anaphor(start=r"(?:^|(?<=[.;:!?,(])\s*)"),
        "no 'the change' subject": anaphor(change=False),
        "no passive branch": anaphor(passive=False),
    }
    assert all(pattern.search(sentence) is None for pattern in sv._WORDING_PATTERNS)
    assert banned_wording_in_claim(sentence) is not None
    assert anaphoric_with(builds[mutant], sentence) is None


def test_the_earlier_mention_condition_is_what_accepts_a_later_named_mutation():
    """Deleting "EARLIER" (searching the whole text) would refuse this accepted sentence."""
    text = "It shortens the distance in the wild-type model, and N409S was not modelled."
    assert banned_wording_in_claim(text) is None
    assert anaphoric_with(anaphor(), text, earlier_only=False) == "It shortens the distance"


def test_the_clause_start_condition_is_what_accepts_a_relative_that():
    """Deleting `_ANAPHOR_START` (any "that" is a subject) would refuse the brief's accepted twin."""
    text = "N409S lies in a loop that shifts conformation between the two entries."
    assert banned_wording_in_claim(text) is None
    assert anaphoric_with(anaphor(start=r"\b"), text) == "that shifts conformation"


def denied_spans_with(text: str, *, reassertion: bool = True, whole_sentence: bool = False) -> list:
    spans = []
    for match in sv._NEGATED_OVERCLAIM.finditer(text):
        end_match = sv._SENTENCE_END.search(text, match.end())
        sentence_end = end_match.start() if end_match is not None else len(text)
        if reassertion and sv._REASSERTION.search(text, match.end(), sentence_end) is not None:
            continue
        spans.append((match.end(), sentence_end if whole_sentence else match.end() + 1))
    return spans


def forgiving_with(text: str, spans: list) -> str | None:
    spans = sv._mention_spans(text) + spans
    for pattern in sv._WORDING_PATTERNS:
        for match in pattern.finditer(text):
            if not any(start <= match.start() < end for start, end in spans):
                return match.group(0)
    return None


def test_the_negation_rebuild_matches_the_shipped_spans():
    for text in ("The entry cannot confirm the contact.", "It cannot confirm the contact, but it does."):
        assert denied_spans_with(text) == sv._denied_overclaim_spans(text)


def test_the_reassertion_check_is_what_refuses_a_retracted_denial():
    text = "The entry cannot confirm the contact, but it does."
    assert banned_wording(text) == "confirm"
    assert forgiving_with(text, denied_spans_with(text, reassertion=False)) is None


def test_the_one_character_span_is_what_refuses_a_bolted_on_overclaim():
    for text, word in (
        ("The entry cannot confirm the contact and the model proves the interaction.", "proves"),
        ("The entry cannot confirm or establish the contact.", "establish"),
    ):
        assert banned_wording(text) == word
        assert forgiving_with(text, denied_spans_with(text, whole_sentence=True)) is None


def test_the_be_been_allowance_is_what_accepts_has_not_been_validated():
    text = "The model has not been validated for this construct."
    assert banned_wording(text) is None
    without_been = re.compile(
        sv._NEGATED_OVERCLAIM.pattern.replace(r"(?:\s+(?:be|been))?", ""), re.IGNORECASE
    )
    assert without_been.pattern != sv._NEGATED_OVERCLAIM.pattern
    assert without_been.search(text) is None
    assert forgiving_with(text, []) == "validated"


def test_the_negation_list_has_no_bare_not():
    """Adding a bare "not" would forgive "... not proven ..." style assertions wrapped in a contrast."""
    assert sv._NEGATED_OVERCLAIM.search("The interaction is not proven.") is not None  # via "is not"
    assert sv._NEGATED_OVERCLAIM.search("Proven, not validated, by the model.") is None
    assert banned_wording("Proven, not validated, by the model.") == "Proven"


# --------------------------------------------------------------------------------------------------
# 7. Under-wide probes
# --------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "text",
    [
        # Past tense: `_EFFECT_ACTIVE` has no -ed forms and the passive branch needs "by"/"in".
        "R273H shortened the distance to D281.",
        "In the model, Arg273His disrupted the contact.",
        "The N409S mutation disrupted the interface.",  # pre-existing in _MUTANT_EFFECT_RE as well
        # A raising verb outside `_AUXILIARY`.
        "R273H appears to disrupt the contact.",
    ],
)
def test_known_bug_under_wide_named_effect_misses_past_tense_and_raising_verbs(text):
    """KNOWN BUG (18.46 under-wide): each is the forbidden mutation-effect claim, and passes today."""
    assert banned_wording_in_claim(text) is not None
