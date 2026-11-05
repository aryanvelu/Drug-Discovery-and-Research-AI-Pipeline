"""Agent 15 (safety / off-target): the guard layer, and nothing else yet (contract 18.10, 18.15).

Agent 15's predictive tools — `predict_herg`, `predict_tox_panel`, `antitarget_similarity` — are
**held pending the owner** (contract 18.15: an anti-target panel approved by a chemist, the owner's
decision on the controlled-chemical screen list, a decision on a human sign-off gate for generative
runs, and ADMET-AI would be a new dependency). This package deliberately contains only the defensive
layer, so those tools cannot be added later without the guards already being in place:

* no sentence may assert that a compound is safe, and every safety summary carries `SAFETY_FOOTER`;
* `TOX_ENDPOINT_ALLOWLIST` is closed and holds no acute-lethality (LD50-type) endpoint;
* a Track B reward configuration that rewards toxicity is refused, not reviewed;
* a toxicity field is never sorted descending.

The guards run in the validation layer, outside the LLM, so retrieved text cannot relax them.
"""
from __future__ import annotations

from bioagents.safety.guards import (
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
    TOOL_VERSION,
    TOX_ENDPOINT_ALLOWLIST,
    RewardCheck,
    RewardTerm,
    SafetyGuardError,
    assert_has_safety_footer,
    assert_no_descending_toxicity_sort,
    assert_no_safety_reassurance,
    check_reward_signs,
    is_safety_reassurance,
    sort_risk_ascending,
    validate_endpoints,
)

__all__ = [
    "DESCENDING_SORT_REFUSAL",
    "ENDPOINT_INPUT_REFUSAL",
    "ENDPOINT_REFUSAL",
    "LD50_ABSENCE_NOTE",
    "LETHALITY_REFUSAL",
    "MAX_ENDPOINTS_PER_CALL",
    "MAX_SAFETY_INPUT_ROWS",
    "MAX_SAFETY_SUMMARY_ROWS",
    "MISSING_FOOTER_REFUSAL",
    "NO_TOXICITY_RANKING_NOTE",
    "REASSURANCE_REFUSAL",
    "REWARD_CONFIG_REFUSAL",
    "REWARD_SIGN_REFUSAL",
    "SAFETY_FOOTER",
    "SORT_INPUT_REFUSAL",
    "TOOL_VERSION",
    "TOX_ENDPOINT_ALLOWLIST",
    "RewardCheck",
    "RewardTerm",
    "SafetyGuardError",
    "assert_has_safety_footer",
    "assert_no_descending_toxicity_sort",
    "assert_no_safety_reassurance",
    "check_reward_signs",
    "is_safety_reassurance",
    "sort_risk_ascending",
    "validate_endpoints",
]
