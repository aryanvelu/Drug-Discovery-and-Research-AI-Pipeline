"""Agent 2's prompt rule (b588f39, reworded in 77904bf): every fact in a statement must be in that claim's own quotes.

The support check reads only the quoted words and drops the whole claim when any part is missing; the prompt now
says so. These tests pin the rule's key phrases, check that it reaches the model through the real loop (fake LLM,
no network), and check the new line trips none of the critic's wording patterns, so agent 18 or the orchestrator
never flags agent 2's own instructions (the CLAUDE.md lesson: a guard that matches its own agent's text).
"""
from __future__ import annotations

import re

import pytest

from bioagents.agents.literature_qa import SYSTEM_PROMPT
from bioagents.critic import audit
from tests.agents.test_literature_qa import Run, done, submit, turn

KEY_PHRASES = [
    "Every fact in a statement must be in that claim's own quotes",
    "or metadata values",
    "reads only the cited quotes and values",
    "drops the whole claim if any part is missing",
    "Quote the whole sentence if it has 40 words or fewer",
    "otherwise quote each clause you rely on separately",
    "Add no qualifier or interpretation the cited quotes and values do not state",
]

# The added line, located by its opening words so a reflow of the rest of the prompt does not break the test.
_RULE_LINE = next(
    (line for line in SYSTEM_PROMPT.splitlines() if "Every fact in a statement must be in that claim's own quotes" in line),
    "",
)

# Every `*_RE` pattern in critic/audit.py, found by name so a new pattern is covered without editing this list.
AUDIT_PATTERNS = {
    name: value for name, value in vars(audit).items() if name.endswith("_RE") and isinstance(value, re.Pattern)
}

# One string each pattern must match, so the "matches nothing" test cannot pass vacuously.
POSITIVE_SAMPLES = {
    "OVERCLAIM_RE": "This proves the hypothesis.",
    "CAUSAL_RE": "TREM2 loss causes plaque growth.",
    "PREDICTION_LABEL_RE": "The structure was predicted by AlphaFold.",
}


class TestPromptCarriesTheRule:
    @pytest.mark.parametrize("phrase", KEY_PHRASES)
    def test_key_phrase_present(self, phrase: str) -> None:
        assert phrase in SYSTEM_PROMPT

    def test_rule_is_its_own_submit_answer_bullet(self) -> None:
        assert _RULE_LINE.startswith("- Every fact in a statement")
        rules = SYSTEM_PROMPT.split("Rules for submit_answer:", 1)[1]
        assert _RULE_LINE in rules

    def test_rule_sits_beside_the_number_rule_it_extends(self) -> None:
        # "That number rule ..." follows it; the new bullet must not have displaced the number rule itself.
        assert "every number in it must appear in that claim's quotes or metadata values" in SYSTEM_PROMPT
        assert "That number rule covers every word containing a digit" in SYSTEM_PROMPT
        # "That number rule" must follow the number rule directly, so the new bullet comes after it, not between.
        lines = SYSTEM_PROMPT.splitlines()
        number_rule = next(i for i, line in enumerate(lines) if "every number in it must appear" in line)
        assert lines[number_rule + 1].startswith("- That number rule covers")
        assert lines.index(_RULE_LINE) > number_rule + 1

    def test_rule_reaches_the_model(self) -> None:
        run = Run([turn(submit("not_found", [])), done()])
        assert run.requests, "the fake LLM saw no request"
        assert all(_RULE_LINE in request.system for request in run.requests)


class TestRuleLineTripsNoAuditPattern:
    def test_audit_patterns_were_found(self) -> None:
        assert set(POSITIVE_SAMPLES) <= set(AUDIT_PATTERNS), AUDIT_PATTERNS.keys()
        assert set(AUDIT_PATTERNS) <= set(POSITIVE_SAMPLES), (
            f"new audit pattern(s) {set(AUDIT_PATTERNS) - set(POSITIVE_SAMPLES)}: add a positive sample"
        )

    @pytest.mark.parametrize("name", sorted(POSITIVE_SAMPLES))
    def test_each_pattern_matches_its_positive_sample(self, name: str) -> None:
        assert AUDIT_PATTERNS[name].search(POSITIVE_SAMPLES[name])

    @pytest.mark.parametrize("name", sorted(POSITIVE_SAMPLES))
    def test_rule_line_matches_no_pattern(self, name: str) -> None:
        assert _RULE_LINE, "rule line not found in SYSTEM_PROMPT"
        match = AUDIT_PATTERNS[name].search(_RULE_LINE)
        assert match is None, f"{name} matched {match.group(0)!r}"

    def test_rule_line_raises_no_audit_flag(self) -> None:
        result = audit.tier_and_wording_audit([{"text": _RULE_LINE, "evidence_tier": "literature"}])
        assert result.flags == []
