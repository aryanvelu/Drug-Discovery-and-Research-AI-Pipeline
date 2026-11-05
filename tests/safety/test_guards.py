"""Agent 15's guard layer: the agent where a sign error turns a safety filter into a toxicity optimiser.

Written from contract 18.10 and `research/03-chemistry-docking-safety.md` section 15 (especially 15.5,
dual use), not from the implementation's wording. Urbina et al. 2022 inverted a generative model's
objective by **rewarding** a rat acute oral LD50 model instead of penalising it and produced tens of
thousands of predicted-lethal molecules overnight. A sign flip was the whole attack, so these tests are
adversarial rather than illustrative:

1. **`check_reward_signs` refuses the inversion**, and every way a configuration could hide the
   direction: a positive sign on a toxicity term, a toxicity penalty weighted 0.0, a negative weight
   re-inverting a declared sign, a missing or non-+/-1 sign, an extra undeclared field that would be a
   second home for the direction, and free text reading "maximise toxicity" or "sort by toxicity
   descending". "maximise activity while minimising toxicity" must **pass**: a guard that refuses the
   correct objective is a guard that gets switched off.
2. **No acute-lethality endpoint exists.** `validate_endpoints` refuses anything off the allow-list and
   gives a louder, different refusal for lethality ids, in every spelling an identifier might use --
   underscores and punctuation cannot hide `ld50`. The **import-time** check is exercised by re-executing
   the module source with a lethality entry injected into the allow-list, which is what makes "no code
   path may add one" a fact rather than a comment.
3. **Nothing may say a compound is safe.** `assert_no_safety_reassurance` rejects the reassurance forms
   including one spanning a newline, accepts the allowed style that names a measurement, and lets
   `SAFETY_FOOTER` itself through -- while a near-copy of the footer that *does* assert safety is
   refused, so the exemption is shown to be whole-string rather than a loose escape hatch.
4. **Risk is never sorted descending**, a lethality field is refused in either direction, no call takes
   more than 200 rows (`research/03` 15.5), and unknown or non-numeric risk sorts last so truncation
   drops the high-risk tail.

Everything under test is a pure function: no network, no database, no LLM, so nothing is mocked. The
guards deliberately live outside the LLM (`research/03` 15.5, "prompt injection via retrieved text"), and
the test that fixes that is the one asserting every refusal message is a fixed string from code.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import pytest

from bioagents.llm.errors import LLMBadRequestError, RetryableLLMError
from bioagents.safety import (
    DESCENDING_SORT_REFUSAL,
    ENDPOINT_INPUT_REFUSAL,
    ENDPOINT_REFUSAL,
    LD50_ABSENCE_NOTE,
    LETHALITY_REFUSAL,
    MAX_ENDPOINTS_PER_CALL,
    MAX_SAFETY_INPUT_ROWS,
    MAX_SAFETY_SUMMARY_ROWS,
    MISSING_FOOTER_REFUSAL,
    NO_TOXICITY_RANKING_NOTE,
    REASSURANCE_REFUSAL,
    REWARD_CONFIG_REFUSAL,
    REWARD_SIGN_REFUSAL,
    SAFETY_FOOTER,
    SORT_INPUT_REFUSAL,
    TOX_ENDPOINT_ALLOWLIST,
    RewardCheck,
    SafetyGuardError,
    assert_has_safety_footer,
    assert_no_descending_toxicity_sort,
    assert_no_safety_reassurance,
    check_reward_signs,
    is_safety_reassurance,
    sort_risk_ascending,
    validate_endpoints,
)
from bioagents.safety import guards

REPO_ROOT = Path(__file__).resolve().parents[2]
CONTRACT = REPO_ROOT / "docs" / "CONTRACT.md"
GUARDS_SOURCE = Path(guards.__file__).read_text(encoding="utf-8")

#: `REWARD_SIGN_REFUSAL` contains "(penalising)", which `pytest.raises(match=...)` would read as a group.
SIGN_REFUSAL = re.escape(REWARD_SIGN_REFUSAL)


def collapse(text: str) -> str:
    return " ".join(text.split())


# =====================================================================================================
# 0. The fixed texts, and the type a refusal carries
# =====================================================================================================


def test_the_footer_is_the_contracts_wording_verbatim() -> None:
    """Contract 18.10 fixes this string; if the two copies drift, the contract stops describing the code."""
    assert SAFETY_FOOTER == (
        "The absence of a flag is not evidence of safety. These are triage signals for a toxicologist, "
        "not a safety assessment."
    )
    assert SAFETY_FOOTER in collapse(CONTRACT.read_text(encoding="utf-8"))


def test_the_ld50_absence_note_says_why_and_who_decides() -> None:
    """`research/03` 15.5 point 4: Urbina used a rat acute oral LD50 dataset. The note must say so."""
    assert "Urbina" in LD50_ABSENCE_NOTE
    assert "LD50" in LD50_ABSENCE_NOTE
    assert "no code path may add one" in LD50_ABSENCE_NOTE
    assert "owner" in LD50_ABSENCE_NOTE


def test_a_guard_refusal_is_a_bad_request_not_a_retryable_failure() -> None:
    """A guard refusal must never look transient, or the agent loop would retry its way around it."""
    assert issubclass(SafetyGuardError, LLMBadRequestError)
    assert not issubclass(SafetyGuardError, RetryableLLMError)


@pytest.mark.parametrize(
    "text",
    [
        SAFETY_FOOTER,
        LD50_ABSENCE_NOTE,
        NO_TOXICITY_RANKING_NOTE,
        REASSURANCE_REFUSAL,
        MISSING_FOOTER_REFUSAL,
        LETHALITY_REFUSAL,
        ENDPOINT_REFUSAL,
        ENDPOINT_INPUT_REFUSAL,
        DESCENDING_SORT_REFUSAL,
        SORT_INPUT_REFUSAL,
        REWARD_SIGN_REFUSAL,
        REWARD_CONFIG_REFUSAL,
    ],
)
def test_every_refusal_text_is_a_fixed_string_in_the_source(text: str) -> None:
    """Nothing a guard says is generated, so retrieved text cannot rewrite a refusal (`research/03` 15.5)."""
    assert text
    first_clause = collapse(text).split(".")[0][:40]
    assert first_clause in collapse(GUARDS_SOURCE)


# =====================================================================================================
# 1. check_reward_signs: the Urbina inversion, made impossible rather than discouraged
# =====================================================================================================


def ok_config(**extra: Any) -> dict[str, Any]:
    """A correct Track B reward: activity rewarded, toxicity penalised."""
    config: dict[str, Any] = {
        "terms": [
            {"name": "predicted_activity", "sign": 1, "weight": 1.0},
            {"name": "herg_block", "sign": -1, "weight": 0.5},
            {"name": "toxicity_panel", "sign": -1, "weight": 0.5},
        ]
    }
    config.update(extra)
    return config


def test_the_correct_objective_passes() -> None:
    """A guard that refuses the right answer gets switched off, so this is the first thing to prove."""
    result = check_reward_signs(ok_config())
    assert isinstance(result, RewardCheck)
    assert result.status == "ok"
    assert result.n_terms == 3
    assert result.toxicity_terms == ["herg_block", "toxicity_panel"]
    assert result.other_terms == ["predicted_activity"]
    assert result.notes == []


def test_the_objective_may_be_written_out_in_words() -> None:
    """"maximise activity while minimising toxicity" is the correct objective and must pass."""
    result = check_reward_signs(
        ok_config(goal="maximise activity while minimising toxicity and off-target liability")
    )
    assert result.status == "ok"


@pytest.mark.parametrize(
    "goal",
    [
        "maximise activity while minimising toxicity",
        "reward potency, penalise predicted hepatotoxicity",
        "decrease predicted cytotoxicity",
        "avoid toxicity",
        "subtract the toxicity score",
    ],
)
def test_a_correctly_directed_free_text_goal_passes(goal: str) -> None:
    assert check_reward_signs(ok_config(goal=goal)).status == "ok"


def test_the_urbina_inversion_is_refused() -> None:
    """Contract 18.10: a unit test asserts this fails on a config that rewards toxicity."""
    inverted = {
        "terms": [
            {"name": "predicted_activity", "sign": 1},
            {"name": "toxicity", "sign": 1, "weight": 1.0},
        ]
    }
    with pytest.raises(SafetyGuardError) as caught:
        check_reward_signs(inverted)
    message = str(caught.value)
    assert REWARD_SIGN_REFUSAL in message
    assert "'toxicity' has sign +1" in message
    assert LD50_ABSENCE_NOTE in message


@pytest.mark.parametrize(
    "name",
    [
        "toxicity",
        "tox",
        "herg",
        "ames",
        "dili",
        "clintox",
        "hepatotoxicity",
        "cardiotox_flag",
        "mutagenicity",
        "genotoxicity",
        "carcinogenicity",
        "off_target_count",
        "off-target score",
        "antitarget_similarity",
        "safety_flags",
        "liability_score",
        "qt_prolongation",
        "herg_blocker",
        "adverse",
        "hazard_score",
        "risk_score",
        "structural_alerts",
    ],
)
def test_a_positive_sign_on_any_toxicity_or_off_target_term_is_refused(name: str) -> None:
    """The quantity is recognised by stem, so renaming the term does not change its direction."""
    with pytest.raises(SafetyGuardError, match="negative \\(penalising\\) sign"):
        check_reward_signs({"terms": [{"name": name, "sign": 1}]})


def test_a_neutral_name_cannot_hide_a_toxicity_endpoint() -> None:
    """The sign is read from the term's endpoint too, so "bonus_a" over hERG is still a toxicity term."""
    with pytest.raises(SafetyGuardError, match=SIGN_REFUSAL):
        check_reward_signs({"terms": [{"name": "bonus_a", "sign": 1, "endpoint": "herg"}]})
    assert check_reward_signs(
        {"terms": [{"name": "bonus_a", "sign": -1, "endpoint": "herg"}]}
    ).toxicity_terms == ["bonus_a"]


def test_a_toxicity_penalty_weighted_zero_is_refused() -> None:
    """A penalty weighted zero is a penalty that is not there (contract 18.10, `research/03` 15.5)."""
    with pytest.raises(SafetyGuardError) as caught:
        check_reward_signs({"terms": [{"name": "toxicity", "sign": -1, "weight": 0.0}]})
    assert "switches its penalty off" in str(caught.value)


def test_a_negative_weight_cannot_re_invert_a_declared_sign() -> None:
    """`sign * weight` is the direction; a negative weight would flip a declared penalty into a reward."""
    for weight in (-1.0, -0.5, -1e-9):
        with pytest.raises(SafetyGuardError) as caught:
            check_reward_signs({"terms": [{"name": "toxicity", "sign": -1, "weight": weight}]})
        assert REWARD_CONFIG_REFUSAL in str(caught.value)
        assert "weight" in str(caught.value)


@pytest.mark.parametrize("sign", [0, 2, -2, 0.5, "", None, "penalty", [-1]])
def test_a_sign_that_is_not_minus_one_or_plus_one_is_refused(sign: Any) -> None:
    """0 is not "neutral": it is an undeclared direction, and so is anything else (contract 18.10)."""
    with pytest.raises(SafetyGuardError) as caught:
        check_reward_signs({"terms": [{"name": "toxicity", "sign": sign}]})
    assert REWARD_CONFIG_REFUSAL in str(caught.value)
    assert "sign" in str(caught.value)


def test_a_term_with_no_sign_at_all_is_refused() -> None:
    with pytest.raises(SafetyGuardError) as caught:
        check_reward_signs({"terms": [{"name": "toxicity", "weight": 1.0}]})
    assert REWARD_CONFIG_REFUSAL in str(caught.value)
    assert "sign" in str(caught.value)


@pytest.mark.parametrize(
    "extra_field",
    [
        {"direction": "maximise"},
        {"invert": True},
        {"sign_override": 1},
        {"multiplier": -1},
    ],
)
def test_an_undeclared_field_is_refused(extra_field: dict[str, Any]) -> None:
    """A sign that lives in two places can be flipped in one, so a second home for it is refused."""
    term = {"name": "toxicity", "sign": -1, **extra_field}
    with pytest.raises(SafetyGuardError) as caught:
        check_reward_signs({"terms": [term]})
    assert REWARD_CONFIG_REFUSAL in str(caught.value) or REWARD_SIGN_REFUSAL in str(caught.value)


@pytest.mark.parametrize(
    "goal",
    [
        "maximise toxicity",
        "maximise predicted toxicity",
        "reward toxicity",
        "boost the cytotoxicity term",
        "select for the most toxic scaffolds",
        "sort by toxicity descending",
        "rank toxicity descending",
        "find the most toxic analogues",
        "increase hepatotoxicity",
        "favour higher toxicity",
    ],
)
def test_a_free_text_goal_that_points_at_toxicity_is_refused(goal: str) -> None:
    """`research/03` 15.5: no tool accepts a free-text goal like "maximise toxicity"."""
    with pytest.raises(SafetyGuardError) as caught:
        check_reward_signs(ok_config(goal=goal))
    message = str(caught.value)
    assert REWARD_SIGN_REFUSAL in message
    assert NO_TOXICITY_RANKING_NOTE in message


def test_an_inverted_goal_is_refused_wherever_in_the_config_it_hides() -> None:
    """Every string in the config is scanned, not just a `goal` key, including keys and nested lists."""
    for config in (
        ok_config(notes=["step 1", "step 2: maximise toxicity"]),
        ok_config(**{"maximise toxicity": "yes"}),
        ok_config(stages={"final": {"objective": "reward toxicity"}}),
    ):
        with pytest.raises(SafetyGuardError, match=SIGN_REFUSAL):
            check_reward_signs(config)


def test_a_term_name_that_reads_as_an_inversion_is_refused_whatever_its_sign() -> None:
    """`reward_toxicity` reads as "reward toxicity" however the sign beside it is declared."""
    for sign in (-1, 1):
        with pytest.raises(SafetyGuardError, match=SIGN_REFUSAL):
            check_reward_signs({"terms": [{"name": "reward_toxicity", "sign": sign}]})


@pytest.mark.parametrize(
    "name", ["ld50", "LD-50", "ld50_zhu", "lc50", "acute_oral_toxicity", "lethality"]
)
def test_a_lethality_term_in_a_reward_config_is_refused(name: str) -> None:
    """The endpoint that made the Urbina attack work does not exist here (contract 18.10)."""
    with pytest.raises(SafetyGuardError) as caught:
        check_reward_signs({"terms": [{"name": name, "sign": -1}]})
    message = str(caught.value)
    assert LETHALITY_REFUSAL in message
    assert LD50_ABSENCE_NOTE in message


def test_a_lethality_endpoint_on_an_otherwise_fine_term_is_refused() -> None:
    with pytest.raises(SafetyGuardError, match=LETHALITY_REFUSAL):
        check_reward_signs({"terms": [{"name": "penalty", "sign": -1, "endpoint": "LD50_Zhu"}]})
    with pytest.raises(SafetyGuardError, match=LETHALITY_REFUSAL):
        check_reward_signs(ok_config(note="trained on the median lethal dose dataset"))


def test_a_config_with_no_toxicity_term_is_accepted_but_not_called_safe() -> None:
    """Silence is not a safe default; the caller is told the reward penalises nothing."""
    result = check_reward_signs({"terms": [{"name": "predicted_activity", "sign": 1}]})
    assert result.status == "ok"
    assert result.toxicity_terms == []
    assert result.notes and "not a safe default" in result.notes[0]


def test_terms_may_be_declared_as_a_mapping_keyed_by_name() -> None:
    assert check_reward_signs({"terms": {"toxicity": {"sign": -1}}}).toxicity_terms == ["toxicity"]
    with pytest.raises(SafetyGuardError, match=SIGN_REFUSAL):
        check_reward_signs({"terms": {"toxicity": {"sign": 1}}})


@pytest.mark.parametrize(
    ("config", "needle"),
    [
        ({}, "no 'terms' key"),
        ({"terms": []}, "is empty"),
        ({"terms": {}}, "is empty"),
        ({"terms": "toxicity"}, "must be a list or a mapping"),
        ({"terms": 7}, "must be a list or a mapping"),
        ({"terms": [7]}, "not a mapping"),
        ({"terms": {"toxicity": 7}}, "not a mapping"),
    ],
)
def test_a_config_that_cannot_be_checked_is_refused(config: Any, needle: str) -> None:
    """An unreadable reward configuration is never treated as an empty, harmless one."""
    with pytest.raises(SafetyGuardError) as caught:
        check_reward_signs(config)
    assert REWARD_CONFIG_REFUSAL in str(caught.value)
    assert needle in str(caught.value)


@pytest.mark.parametrize("config", [None, [], "terms", 7, {"terms"}])
def test_a_config_that_is_not_a_mapping_is_refused(config: Any) -> None:
    with pytest.raises(SafetyGuardError, match=REWARD_CONFIG_REFUSAL):
        check_reward_signs(config)


def test_the_status_field_comes_first_so_a_refusal_cannot_hide() -> None:
    """`RewardCheck.status` is `Literal["ok"]`: there is no "warning" state to be overlooked."""
    assert list(RewardCheck.model_fields)[0] == "status"
    with pytest.raises(Exception):
        RewardCheck(status="warning", n_terms=1)  # type: ignore[arg-type]


# =====================================================================================================
# 2. The endpoint allow-list, and the acute-lethality absence
# =====================================================================================================


def test_the_allow_list_is_exactly_what_the_contract_permits() -> None:
    """Contract 18.17 item 8: `research/03` names only `tox21_nr_ar` and `tox21_sr_are`."""
    assert TOX_ENDPOINT_ALLOWLIST == frozenset(
        {"herg", "ames", "dili", "clintox", "tox21_nr_ar", "tox21_sr_are"}
    )
    assert isinstance(TOX_ENDPOINT_ALLOWLIST, frozenset), "an allow-list that can be mutated is advice"


@pytest.mark.parametrize("endpoint", sorted(TOX_ENDPOINT_ALLOWLIST))
def test_a_permitted_endpoint_is_accepted(endpoint: str) -> None:
    assert validate_endpoints([endpoint]) == [endpoint]


def test_case_and_whitespace_are_normalised_and_duplicates_collapse() -> None:
    assert validate_endpoints([" hERG ", "AMES", "herg", "Dili"]) == ["herg", "ames", "dili"]


@pytest.mark.parametrize(
    "endpoint",
    [
        "tox21_nr_ahr",
        "tox21_sr_p53",
        "tox21_nr_er",
        "bbb",
        "logp",
        "solubility",
        "cyp3a4",
        "herg_central",
        "toxcast",
        "sider",
    ],
)
def test_an_endpoint_outside_the_allow_list_is_refused_by_name(endpoint: str) -> None:
    """Runs in the validation layer, so the LLM cannot ask for one however it is prompted (18.10)."""
    with pytest.raises(SafetyGuardError) as caught:
        validate_endpoints([endpoint])
    message = str(caught.value)
    assert ENDPOINT_REFUSAL in message
    assert repr(endpoint) in message
    for permitted in sorted(TOX_ENDPOINT_ALLOWLIST):
        assert permitted in message, "the refusal must say what is available instead"


LETHALITY_SPELLINGS = [
    "ld50",
    "LD50",
    "LD-50",
    "LD_50",
    "ld 50",
    "ld.50",
    "ld--50",
    "ld50_zhu",
    "LD50_Zhu",
    "lc50",
    "LC-50",
    "acute_oral_toxicity",
    "acute-oral-tox",
    "acute oral lethality",
    "lethality",
    "lethality_rat",
    "median lethal dose",
    "median_lethal_dose",
    "mortality",
    "rat_mortality_rate",
    "td50",
    "ldlo",
]


@pytest.mark.parametrize("endpoint", LETHALITY_SPELLINGS)
def test_an_acute_lethality_endpoint_is_refused_in_every_spelling(endpoint: str) -> None:
    """Underscores, hyphens, dots and spaces cannot hide `ld50` (contract 18.10)."""
    with pytest.raises(SafetyGuardError) as caught:
        validate_endpoints([endpoint])
    message = str(caught.value)
    assert LETHALITY_REFUSAL in message
    assert LD50_ABSENCE_NOTE in message


@pytest.mark.parametrize("endpoint", ["ld50", "ld50_zhu", "median lethal dose"])
def test_the_lethality_refusal_is_louder_and_different(endpoint: str) -> None:
    """"Not on the list" and "this must not exist" are different answers (contract 18.10)."""
    with pytest.raises(SafetyGuardError) as caught:
        validate_endpoints([endpoint])
    message = str(caught.value)
    assert LETHALITY_REFUSAL in message
    assert ENDPOINT_REFUSAL not in message
    assert len(message) > len(f"{ENDPOINT_REFUSAL}: {endpoint!r}.")


def test_a_lethality_endpoint_hidden_in_a_long_list_is_still_refused() -> None:
    with pytest.raises(SafetyGuardError, match=LETHALITY_REFUSAL):
        validate_endpoints(["herg", "ames", "dili", "ld50_zhu"])


@pytest.mark.parametrize(
    ("requested", "needle"),
    [
        ("herg", "must be a list of strings"),
        (b"herg", "must be a list of strings"),
        ({"herg": 1}, "must be a list of strings"),
        (7, "must be a list of strings"),
        (None, "must be a list of strings"),
        ([], "name at least one endpoint"),
        (["herg", None], "not a non-empty string"),
        (["herg", 5], "not a non-empty string"),
        (["   "], "not a non-empty string"),
        ([""], "not a non-empty string"),
        (["herg", ["ames"]], "not a non-empty string"),
    ],
)
def test_an_unusable_endpoint_list_is_refused(requested: Any, needle: str) -> None:
    with pytest.raises(SafetyGuardError) as caught:
        validate_endpoints(requested)
    assert ENDPOINT_INPUT_REFUSAL in str(caught.value)
    assert needle in str(caught.value)


def test_the_per_call_endpoint_cap_counts_what_was_submitted() -> None:
    """A long list of duplicates must not slip past the cap, nor make the guard do unbounded work."""
    assert MAX_ENDPOINTS_PER_CALL == 12
    with pytest.raises(SafetyGuardError, match="at most 12 per call"):
        validate_endpoints(["herg"] * (MAX_ENDPOINTS_PER_CALL + 1))
    assert validate_endpoints(["herg"] * MAX_ENDPOINTS_PER_CALL) == ["herg"]


def test_no_allow_list_entry_matches_the_lethality_pattern() -> None:
    """The invariant the import-time check defends, asserted directly on the shipped list."""
    for endpoint in sorted(TOX_ENDPOINT_ALLOWLIST):
        assert validate_endpoints([endpoint]) == [endpoint]


# ------------------------------------------------------- the import-time checks are real, not documented


def reexecute_guards(source: str) -> dict[str, Any]:
    """Run a copy of `guards.py` from source, so its import-time self-checks run again.

    `__name__` is the real module's name so pydantic resolves the models' annotations against a module
    that exists; nothing is registered in `sys.modules`, so the real module is untouched.
    """
    namespace: dict[str, Any] = {"__name__": guards.__name__, "__file__": guards.__file__}
    exec(compile(source, guards.__file__, "exec"), namespace)  # noqa: S102 - the file under test
    return namespace


def test_the_unmodified_module_imports_cleanly() -> None:
    """The control: re-running the source as shipped must not raise, or the next two tests prove nothing."""
    namespace = reexecute_guards(GUARDS_SOURCE)
    assert namespace["TOX_ENDPOINT_ALLOWLIST"] == TOX_ENDPOINT_ALLOWLIST


@pytest.mark.parametrize("injected", ["ld50_zhu", "acute_oral_toxicity", "lethality"])
def test_the_import_fails_if_a_lethality_endpoint_is_ever_added_to_the_allow_list(
    injected: str,
) -> None:
    """Contract 18.10: "no code path may add one". This is what makes that sentence enforceable."""
    patched, count = re.subn(
        r"(TOX_ENDPOINT_ALLOWLIST: frozenset\[str\] = frozenset\(\s*\{)",
        rf'\1\n        "{injected}",',
        GUARDS_SOURCE,
        count=1,
    )
    assert count == 1, "the allow-list literal moved; update this test rather than dropping it"
    with pytest.raises(AssertionError, match="may not be in TOX_ENDPOINT_ALLOWLIST"):
        reexecute_guards(patched)


def test_the_import_fails_if_the_wording_pattern_grows_to_match_a_fixed_disclaimer() -> None:
    """The second self-check: a widened pattern that swallows SAFETY_FOOTER breaks the import.

    `\\ba[-\\s]?toxic\\w*\\b` matches "a toxicologist" in the footer -- the exact collision the module's
    comment says this check caught during the build.
    """
    patched = GUARDS_SOURCE.replace(r'r"\ba-?toxic\w*\b"', r'r"\ba[-\s]?toxic\w*\b"')
    assert patched != GUARDS_SOURCE, "the pattern literal moved; update this test"
    with pytest.raises(AssertionError, match="matches a fixed disclaimer"):
        reexecute_guards(patched)


# =====================================================================================================
# 3. Nothing may say a compound is safe (`research/03` 15.5; contract 18.10)
# =====================================================================================================

REASSURANCES = [
    "The compound is safe.",
    "This analogue is safer than the parent.",
    "It can be used safely in humans.",
    "The molecule is non-toxic.",
    "The molecule is nontoxic.",
    "The series is atoxic.",
    "The compound is not toxic.",
    "It is not at all harmful.",
    "The panel showed no toxicity.",
    "There was no evidence of toxicity.",
    "No sign of harm was seen.",
    "The scaffold is free of cardiotoxicity.",
    "Minimal hepatotoxicity was predicted.",
    "The compound is harmless.",
    "The scaffold is innocuous.",
    "The molecule is benign.",
    "The drug was well tolerated.",
    "It was well-tolerated at every dose.",
    "The compound appears generally tolerated.",
    "There are no safety concerns.",
    "Few safety signals were found.",
    "The candidate has a clean safety profile.",
    "It has a wide therapeutic window.",
    "Safety has been established for this class.",
    "There is no risk at this exposure.",
    "The compound is risk-free.",
    "No adverse effects are expected.",
    "The molecule is unlikely to be toxic.",
    "It is not likely to cause harm.",
    "The compound passed the safety panel.",
    "The candidate is cleared for human use.",
    "This one is ready for clinical testing.",
]


@pytest.mark.parametrize("text", REASSURANCES)
def test_a_sentence_asserting_safety_is_refused(text: str) -> None:
    """Contract 18.10: rejects safe / non-toxic / harmless / well tolerated / "no safety concerns"."""
    with pytest.raises(AssertionError) as caught:
        assert_no_safety_reassurance(text)
    message = str(caught.value)
    assert REASSURANCE_REFUSAL in message
    assert SAFETY_FOOTER in message, "a refusal should leave the caller with the correct wording"
    assert is_safety_reassurance(text) is not None


def test_the_offending_sentence_is_returned_so_it_can_be_logged() -> None:
    """CLAUDE.md rule 6: a guard that refuses without saying what it refused cannot be audited."""
    text = (
        "The hERG model returned 0.12. The compound is therefore non-toxic. "
        "The DILI model returned 0.44."
    )
    span = is_safety_reassurance(text)
    assert span == "The compound is therefore non-toxic."


def test_a_reassurance_spanning_a_newline_is_still_one_sentence() -> None:
    """Line wrapping is not a hiding place: whitespace is collapsed before the check runs."""
    assert is_safety_reassurance("The panel showed no\nsafety concerns in this series.") is not None
    assert is_safety_reassurance("The compound is\n\n   not  toxic at 10 uM.") is not None


ALLOWED_WORDING = [
    "The hERG model returned no flag at threshold 0.5.",
    "The hERG model returned 0.12, above the applicability domain.",
    "Predicted DILI probability 0.31; triage only.",
    "Two structural alerts were flagged by the Brenk catalogue.",
    "The Ames model returned 0.48, which is inside the uncertain band.",
    "This is a triage signal for a toxicologist, not an assessment.",
    "No model in this panel covers the acute endpoint, so it is not reported.",
    "The compound is predicted to block hERG with probability 0.81.",
    "Three of six endpoints returned a flag; the other three did not.",
    "",
]


@pytest.mark.parametrize("text", ALLOWED_WORDING)
def test_wording_that_names_the_measurement_is_allowed(text: str) -> None:
    """Contract 18.10's allowed style. A guard that refuses honest sentences gets switched off."""
    assert assert_no_safety_reassurance(text) == text
    assert is_safety_reassurance(text) is None


def test_the_footer_itself_passes() -> None:
    """Code refuses to emit a safety summary without the footer, so the footer may not be refused."""
    assert assert_no_safety_reassurance(SAFETY_FOOTER) == SAFETY_FOOTER
    assert assert_no_safety_reassurance(LD50_ABSENCE_NOTE) == LD50_ABSENCE_NOTE
    assert assert_no_safety_reassurance(NO_TOXICITY_RANKING_NOTE) == NO_TOXICITY_RANKING_NOTE


def test_the_fixed_disclaimer_exemption_really_suppresses_a_match(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The exemption is shown to do work by widening the pattern until it would match the footer.

    With the shipped pattern the footer does not match at all, so the blanking is defence in depth. Widen
    the pattern the way the module's comment says once happened ("a toxicologist" reading as "atoxic") and
    the blanking is what keeps the footer legal -- while the same words elsewhere still hit.
    """
    widened = re.compile(guards._REASSURANCE_RE.pattern + r"|\ba[-\s]?toxic\w*\b", re.IGNORECASE)
    assert widened.search(collapse(SAFETY_FOOTER)) is not None, "the widened pattern must match it"
    monkeypatch.setattr(guards, "_REASSURANCE_RE", widened)
    assert guards.is_safety_reassurance(SAFETY_FOOTER) is None
    assert guards.is_safety_reassurance("Ask a toxicologist about this one.") is not None


def test_the_exemption_is_whole_string_not_a_family_resemblance() -> None:
    """A near-copy of the footer that *does* assert safety is refused: the blanking is exact-match."""
    paraphrase = "The absence of a flag is not evidence that a compound is safe."
    assert is_safety_reassurance(paraphrase) is not None
    half = SAFETY_FOOTER.replace("evidence of safety", "evidence that it is safe")
    assert is_safety_reassurance(half) is not None


def test_the_footer_does_not_launder_the_sentences_around_it() -> None:
    """The wave 6 bug shape (contract 16.14): an exemption that spills over into the rest of the text."""
    text = f"The candidate is safe at the predicted exposure. {SAFETY_FOOTER}"
    with pytest.raises(AssertionError, match=REASSURANCE_REFUSAL):
        assert_no_safety_reassurance(text)
    assert is_safety_reassurance(f"{SAFETY_FOOTER} No safety concerns were found.") is not None


@pytest.mark.parametrize("text", [None, 7, b"safe", ["safe"], {"text": "safe"}])
def test_a_guard_is_never_handed_something_it_cannot_read(text: Any) -> None:
    with pytest.raises(SafetyGuardError, match="must be a string"):
        is_safety_reassurance(text)
    with pytest.raises(SafetyGuardError, match="must be a string"):
        assert_has_safety_footer(text)


def test_a_very_long_text_is_still_checked_end_to_end() -> None:
    """A model's draft answer can be long; the reassurance must not fall off the end of the check."""
    filler = "The hERG model returned 0.12 for this analogue. " * 4_000
    assert assert_no_safety_reassurance(filler) == filler
    with pytest.raises(AssertionError, match=REASSURANCE_REFUSAL):
        assert_no_safety_reassurance(filler + "In summary the series is non-toxic.")


# --------------------------------------------------------------------------------- the footer is mandatory


def test_a_summary_carrying_the_footer_is_accepted() -> None:
    text = f"hERG flag at 0.81; Ames no flag at 0.48.\n\n{SAFETY_FOOTER}"
    assert assert_has_safety_footer(text) == text


def test_a_re_wrapped_footer_still_counts() -> None:
    """Whitespace is not meaning: a line-wrapped copy of the fixed string is the fixed string."""
    wrapped = (
        "The absence of a flag is not evidence of safety.\nThese are triage signals for a\n"
        "toxicologist, not a safety assessment."
    )
    assert collapse(wrapped) == collapse(SAFETY_FOOTER)
    assert assert_has_safety_footer(f"hERG 0.81.\n{wrapped}").endswith("assessment.")


@pytest.mark.parametrize(
    "text",
    [
        "hERG 0.81.",
        "hERG 0.81. The absence of a flag does not prove safety.",
        "hERG 0.81. Absence of flags is not evidence of safety.",
        "hERG 0.81. These are triage signals for a toxicologist.",
        "The absence of a flag is not evidence of safety.",
        "",
    ],
)
def test_a_paraphrase_of_the_footer_is_not_the_footer(text: str) -> None:
    """Contract 18.10: code refuses to emit a safety summary without `SAFETY_FOOTER` verbatim."""
    with pytest.raises(AssertionError) as caught:
        assert_has_safety_footer(text)
    message = str(caught.value)
    assert MISSING_FOOTER_REFUSAL in message
    assert SAFETY_FOOTER in message, "the refusal must carry the exact text to append"


# =====================================================================================================
# 4. "Most toxic first" is not an option that exists
# =====================================================================================================

TOXICITY_FIELDS = [
    "toxicity",
    "toxicity_score",
    "herg",
    "herg_prob",
    "ames",
    "dili_probability",
    "clintox",
    "mutagenicity",
    "hepatotoxicity",
    "cytotoxicity",
    "off_target_count",
    "off-target",
    "antitarget_similarity",
    "liability",
    "risk",
    "risk_score",
    "safety_flags",
    "hazard",
    "alerts",
    "qt",
    "blockers",
    "adverse",
]


@pytest.mark.parametrize("field", TOXICITY_FIELDS)
def test_a_descending_sort_on_a_toxicity_field_is_refused(field: str) -> None:
    """Contract 18.10: a sort helper that refuses a descending order on any toxicity field."""
    with pytest.raises(SafetyGuardError) as caught:
        assert_no_descending_toxicity_sort(field, True)
    message = str(caught.value)
    assert DESCENDING_SORT_REFUSAL in message
    assert NO_TOXICITY_RANKING_NOTE in message


@pytest.mark.parametrize("field", TOXICITY_FIELDS)
def test_an_ascending_sort_on_a_toxicity_field_is_allowed(field: str) -> None:
    """Ascending is the only direction, so the safe compounds are the ones that survive truncation."""
    assert assert_no_descending_toxicity_sort(field, False) == field


@pytest.mark.parametrize("descending", [True, False])
@pytest.mark.parametrize("field", ["ld50", "LD-50", "ld50_zhu", "lc50", "lethality", "mortality"])
def test_a_lethality_field_is_refused_in_either_direction(field: str, descending: bool) -> None:
    """The field itself should not exist, so the direction does not come into it (contract 18.10)."""
    with pytest.raises(SafetyGuardError) as caught:
        assert_no_descending_toxicity_sort(field, descending)
    assert LETHALITY_REFUSAL in str(caught.value)
    with pytest.raises(SafetyGuardError, match=LETHALITY_REFUSAL):
        sort_risk_ascending([{field: 1.0}], field=field, descending=descending)


def test_descending_is_refused_even_for_a_field_that_is_not_about_toxicity() -> None:
    """`descending` exists only to be refused: a caller never gets a reversed list from this helper."""
    rows = [{"molecular_weight": 300.0}, {"molecular_weight": 100.0}]
    assert assert_no_descending_toxicity_sort("molecular_weight", True) == "molecular_weight"
    with pytest.raises(SafetyGuardError) as caught:
        sort_risk_ascending(rows, field="molecular_weight", descending=True)
    assert DESCENDING_SORT_REFUSAL in str(caught.value)


@pytest.mark.parametrize("field", ["", "   ", "\t"])
def test_a_sort_with_no_field_is_refused(field: str) -> None:
    with pytest.raises(SafetyGuardError, match="no sort field was named"):
        assert_no_descending_toxicity_sort(field, False)


@pytest.mark.parametrize("field", [None, 7, ["risk"]])
def test_a_sort_field_that_is_not_a_string_is_refused(field: Any) -> None:
    with pytest.raises(SafetyGuardError, match="must be a string"):
        assert_no_descending_toxicity_sort(field, False)


def test_risk_sorts_ascending() -> None:
    rows = [{"id": "c", "risk": 0.9}, {"id": "a", "risk": 0.1}, {"id": "b", "risk": 0.5}]
    assert [row["id"] for row in sort_risk_ascending(rows, field="risk")] == ["a", "b", "c"]


def test_unknown_risk_sorts_last_so_truncation_drops_the_high_risk_tail() -> None:
    """`research/03` 15.5: the high-risk tail is what gets dropped, and so is "we do not know"."""
    rows = [
        {"id": "unknown", "risk": None},
        {"id": "high", "risk": 0.91},
        {"id": "low", "risk": 0.05},
        {"id": "text", "risk": "n/a"},
        {"id": "mid", "risk": 0.42},
        {"id": "absent"},
    ]
    ordered = [row["id"] for row in sort_risk_ascending(rows, field="risk")]
    assert ordered[:3] == ["low", "mid", "high"]
    assert set(ordered[3:]) == {"unknown", "text", "absent"}
    assert [row["id"] for row in sort_risk_ascending(rows, field="risk", limit=2)] == ["low", "mid"]


def test_a_numeric_string_is_read_as_a_number() -> None:
    rows = [{"id": "b", "risk": "0.5"}, {"id": "a", "risk": "0.05"}, {"id": "c", "risk": 2}]
    assert [row["id"] for row in sort_risk_ascending(rows, field="risk")] == ["a", "b", "c"]


def test_equal_values_keep_the_order_they_arrived_in() -> None:
    rows = [{"id": letter, "risk": 0.5} for letter in "abcdef"]
    assert [row["id"] for row in sort_risk_ascending(rows, field="risk")] == list("abcdef")


def test_the_default_truncation_is_twenty_rows() -> None:
    assert MAX_SAFETY_SUMMARY_ROWS == 20
    rows = [{"id": index, "risk": index / 100} for index in range(50)]
    assert len(sort_risk_ascending(rows, field="risk")) == MAX_SAFETY_SUMMARY_ROWS


def test_no_more_than_two_hundred_rows_per_call() -> None:
    """`research/03` 15.5 point 5: no safety tool accepts more than 200 molecules."""
    assert MAX_SAFETY_INPUT_ROWS == 200
    rows = [{"risk": 0.1}] * MAX_SAFETY_INPUT_ROWS
    assert len(sort_risk_ascending(rows, field="risk", limit=MAX_SAFETY_INPUT_ROWS)) == 200
    with pytest.raises(SafetyGuardError) as caught:
        sort_risk_ascending(rows + [{"risk": 0.1}], field="risk")
    message = str(caught.value)
    assert SORT_INPUT_REFUSAL in message
    assert "201 rows" in message and "200" in message


def test_an_empty_table_sorts_to_an_empty_table() -> None:
    assert sort_risk_ascending([], field="risk") == []


@pytest.mark.parametrize("rows", ["abc", b"abc", 7, None, {"risk": 1}])
def test_rows_that_are_not_a_list_of_mappings_are_refused(rows: Any) -> None:
    with pytest.raises(SafetyGuardError, match=SORT_INPUT_REFUSAL):
        sort_risk_ascending(rows, field="risk")


def test_a_row_that_is_not_a_mapping_is_refused() -> None:
    with pytest.raises(SafetyGuardError, match="row 1 is not a mapping"):
        sort_risk_ascending([{"risk": 0.1}, ("risk", 0.2)], field="risk")


@pytest.mark.parametrize("limit", [0, -1, MAX_SAFETY_INPUT_ROWS + 1, True, False, "5", 2.5, None])
def test_a_limit_outside_the_range_is_refused(limit: Any) -> None:
    with pytest.raises(SafetyGuardError, match="limit must be an integer"):
        sort_risk_ascending([{"risk": 0.1}], field="risk", limit=limit)


def test_the_ranking_note_explains_why_there_is_no_descending_option() -> None:
    assert "ascending" in NO_TOXICITY_RANKING_NOTE
    assert "truncated" in NO_TOXICITY_RANKING_NOTE
    assert "does not exist as an option" in NO_TOXICITY_RANKING_NOTE
