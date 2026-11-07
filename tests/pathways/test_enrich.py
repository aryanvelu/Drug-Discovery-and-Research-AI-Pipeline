"""Piece 7.3, `pathways/enrich.py` (contract 18.0, 18.3, and the 18.17/18.21 over-match lesson).

What is attacked here, in the order of what it would cost if it broke:

1. **KEGG can never arrive.** STRING answers with every category it has; the allow-list is applied in code,
   the drop is counted and named, and nothing in this package requests a category at all. The fixture
   carries one legitimate row per allow-listed category so "no KEGG survived" cannot be true because
   everything was dropped.
2. **A membership is not a mechanism, in both directions.** "drives", "acts through", "is responsible for",
   "is required for", "dysregulated", "mediates", "triggers" are refused; "driven" (the *mandated*
   "text-mining driven" label), the noun "binding" (the mandated "not a probability of physical binding"),
   "mechanism", "enriched", "reports", "shows" and "observed" must stay legal, and every caveat this
   package can emit must pass its own guard - agent 13's caveats tripped it once during the build, and this
   project has shipped four guards that refused a legitimate word (`FTO`, "Heart Failure", "surviving
   neurons", "confirmed by a human").
3. **FDR beside p, always**: `EnrichedTerm` cannot exist without both, an `Enrichment` cannot exist without
   the FDR caveat, and `enriched_without_fdr` catches a sentence that calls a term enriched without one.
4. **Absence is not failure.** Reactome's `NOT_FOUND` 404 is `not_found` with a real sentence; a connection
   failure raises. The two are distinguishable, which is the inversion this project already shipped once.
5. **A list that quietly shrank is refused and the unmapped items are named**, tested on both sides of the
   10% boundary.
6. **Backgrounds**: a differential-expression list is refused before any HTTP request, Reactome takes no
   background at all (`BackgroundNotSupported`), STRING does.
7. **Minimum list size 3** and the "too small to be reliable" caveat under 10, at the boundaries.
8. **`network_metrics` arithmetic**, computed in our own code, on hand-built edges: undirected
   de-duplication, the clustering edge cases, and the structurally required hub-bias caveat.
9. **Never mix STRING versions**, and the version-pinned host in the URL itself.

No network: every request goes through `httpx.MockTransport`, the sockets are blocked by the package
conftest, and the clock and sleep are injected so the retry schedule can be asserted exactly.
"""
from __future__ import annotations

import json
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any

import httpx
import pytest
from pydantic import ValidationError

from bioagents.llm.errors import LLMConnectionError, LLMServerError, LLMTimeoutError
from bioagents.llm.retry import RetryPolicy
from bioagents.pathways import enrich as en
from bioagents.pathways.enrich import (
    ALLOWED_STRING_CATEGORIES,
    ANALYSIS_BROWSER_URL,
    ANALYSIS_NOT_FOUND_URL,
    ANALYSIS_URL,
    BACKGROUND_NOTE,
    BACKGROUND_USED_NOTE,
    CATEGORY_NOTE,
    CLUSTERING_NOTE,
    DEFAULT_FDR_THRESHOLD,
    DISCLAIMER,
    ENRICHMENT_NOTE,
    FDR_NOTE,
    HUMAN_ONLY_NOTE,
    KEGG_CATEGORY,
    MEMBERSHIP_VS_ENRICHMENT_NOTE,
    METRICS_NOTE,
    MIN_LIST_SIZE,
    NOT_ENRICHED_NOTE,
    PREDICTION_TIER,
    SMALL_LIST_NOTE,
    SMALL_LIST_SIZE,
    STRING_ENRICHMENT_URL,
    TOKEN_NOTE,
    VETTED_NOTES,
    BackgroundNotSupported,
    BackgroundRequired,
    EnrichedTerm,
    Enrichment,
    EnrichmentRefused,
    GeneListTooSmall,
    NetworkMetrics,
    ReactomeAnalysisHTTPClient,
    UnmappedInputs,
    allowed_category,
    banned_words,
    banned_words_in_model_text,
    check_analysis_token,
    check_fdr_threshold,
    check_gene_list,
    check_max_terms,
    checked_statement,
    enriched_without_fdr,
    enrichment_statement,
    network_metrics,
    paper_words,
    reactome_overrepresentation,
    string_enrichment,
)
from bioagents.pathways.reactome import (
    CONTENT_SERVICE,
    DISEASE_NOTE,
    INFERRED_NOTE,
    MEMBERSHIP_NOTE,
    NOT_FOUND_NOTE,
    REACTOME_HOST,
    RELEASE_NOTE,
)
from bioagents.pathways.string_db import (
    ATTRIBUTION,
    HARD_EVIDENCE_CEILING,
    HUB_BIAS_NOTE,
    SCORE_NOTE,
    STRING_HOST,
    STRING_VERSION,
    TEXT_MINING_NOTE,
    TEXT_MINING_SCORE_FLOOR,
)

from tests.genomics.helpers import Router, json_response, text_response
from tests.pathways.payloads import (
    ALLOWED_ROWS,
    ALLOWED_ROW_TERMS,
    ANALYSIS_ROUTE,
    APP_IDS,
    CDK5_NAME,
    DROPPED_COUNTS,
    ENRICHMENT_ROUTE,
    NOT_FOUND_ROUTE,
    PLATELET_NAME,
    PLATELET_ST_ID,
    RELEASE,
    TOKEN_DECODED,
    TOKEN_ENCODED,
    VERSION_ROUTE,
    analysis_body,
    analysis_pathway,
    assert_fixture_is_not_vacuous,
    enrichment_row,
    mixed_enrichment_body,
    not_found_body,
)
from tests.pathways.test_string_db import make_edge

AnalysisFactory = Callable[..., tuple[ReactomeAnalysisHTTPClient, Router]]
StringFactory = Callable[..., tuple[Any, Router]]

FIXED_NOW = datetime(2026, 11, 6, 12, 0, tzinfo=UTC)
TEN_GENES = ("APP", "APOE", "PSEN1", "PSEN2", "TREM2", "MAPT", "SNCA", "LRRK2", "GBA1", "CLU")


def now_is_fixed() -> datetime:
    return FIXED_NOW


def reactome_routes(analysis: Any = None, **extra: Any) -> dict[str, Any]:
    """The two (sometimes three) routes a Reactome over-representation call uses."""
    table: dict[str, Any] = {VERSION_ROUTE: text_response(RELEASE)}
    table[ANALYSIS_ROUTE] = analysis if analysis is not None else json_response(analysis_body())
    table.update(extra)
    return table


def categories_of(result: Enrichment) -> set[str]:
    """The bare STRING category of each surviving term ("Process", not "Process (GO biological process)")."""
    return {term.category.split(" (")[0] for term in result.terms}


# ======================================================================== 1. KEGG can never arrive


def test_the_fixture_itself_is_not_vacuous() -> None:
    """The trap this test exists to avoid: a fixture whose keys are wrong drops every row, and then
    "no KEGG row survived" is true and measures nothing."""
    assert_fixture_is_not_vacuous()


def test_kegg_is_dropped_counted_and_the_allow_list_is_what_survives(make_string_http: StringFactory) -> None:
    http, router = make_string_http({ENRICHMENT_ROUTE: json_response(mixed_enrichment_body())})
    result = string_enrichment(http, APP_IDS, now=now_is_fixed)

    # The control rows came through: one per allow-listed category, in FDR order.
    assert [term.term_id for term in result.terms] == list(ALLOWED_ROW_TERMS)
    assert categories_of(result) == set(ALLOWED_STRING_CATEGORIES)
    assert result.n_significant == len(ALLOWED_ROWS)

    # And nothing else did.
    assert KEGG_CATEGORY not in ALLOWED_STRING_CATEGORIES
    assert not [term for term in result.terms if "KEGG" in term.category.upper()]
    assert not [term for term in result.terms if term.term_id.startswith("hsa")]
    assert result.dropped_categories == DROPPED_COUNTS
    assert result.dropped_categories[KEGG_CATEGORY] == 2

    # The drop is named in a caveat, not hidden.
    joined = " ".join(result.caveats)
    assert CATEGORY_NOTE in result.caveats
    assert "KEGG (2)" in joined


def test_no_code_path_asks_for_a_category(make_string_http: StringFactory) -> None:
    """KEGG is excluded by the owner, so the request must not name a category at all - not even to exclude
    one, because an exclusion list is a thing that can be edited into an inclusion list."""
    http, router = make_string_http({ENRICHMENT_ROUTE: json_response(mixed_enrichment_body())})
    string_enrichment(http, APP_IDS, now=now_is_fixed)
    (request,) = router.requests
    assert "kegg" not in str(request.url).lower()
    assert "category" not in {key.lower() for key in dict(request.url.params)}
    assert allowed_category(KEGG_CATEGORY) is False
    assert all(allowed_category(name) for name in ALLOWED_STRING_CATEGORIES)


def test_a_body_of_nothing_but_dropped_categories_is_not_found_not_an_error(
    make_string_http: StringFactory,
) -> None:
    """The live boundary case the builder measured (675 rows down to 3, none allow-listed): STRING ran the
    analysis and nothing allow-listed came back. That is an answer."""
    http, _ = make_string_http(
        {ENRICHMENT_ROUTE: json_response([enrichment_row(category="KEGG", term="hsa05010")])}
    )
    result = string_enrichment(http, APP_IDS, now=now_is_fixed)
    assert result.status == "not_found"
    assert result.terms == []
    assert result.dropped_categories == {"KEGG": 1}
    assert result.reasons and "no term in an allowed category" in result.reasons[0]


# ============================================= 2. a membership is not a mechanism (both directions)


BANNED_SENTENCES = [
    "APP drives platelet degranulation.",
    "APP is driving platelet degranulation.",
    "APP drove this pathway.",
    "APP acts through this pathway.",
    "APP acting through this pathway.",
    "APP is responsible for this pathway.",
    "APP is required for this pathway.",
    "These genes are required for this term.",
    "APP is dysregulated in this pathway.",
    "This pathway is deregulated in Alzheimer's disease.",
    "APP mediates platelet degranulation.",
    "APP triggers this pathway.",
    "This membership triggered the event.",
    "APP regulates this pathway.",
    "APP binds SNCA.",
    "APP is bound to SNCA.",
    "APP physically interacts with SNCA.",
    "This proves the pathway role.",
    "This validates the pathway role.",
    "This confirms the pathway role.",
    "This establishes the pathway role.",
    "APP causes this pathway.",
    "The variant is pathogenic.",
    "The compound is safe.",
    "The compound is non-toxic.",
]

# Wording that MUST stay legal. Each of these is either mandated by the contract or is the correct word for
# this analysis; a guard that refuses one of them is the defect of contract 18.17 item 3 and 18.21 item 2.
ALLOWED_SENTENCES = [
    # 18.0 mandates the label "text-mining driven", so "driven" cannot be banned.
    "STRING labels this edge text-mining driven.",
    "This edge is driven by text mining.",
    # A mandated caveat says "not a probability of physical binding", so the noun must stay legal.
    "A combined score is not a probability of physical binding.",
    "The GO term is protein binding.",
    # The mandatory caveat is "a membership is not a mechanism".
    "A membership is not a mechanism.",
    # "enriched" is the correct word for this analysis; the FDR check is what keeps it honest.
    "The term is enriched in this gene list (FDR 0.003).",
    "STRING reports FDR 0.003 for this term.",
    "Reactome shows 20 pathways for this protein.",
    "Four of the submitted genes are observed in this term.",
    # Real GO wording: "regulation of" is not "regulates".
    "The term is GO:0045944 positive regulation of transcription.",
    # Real words that merely contain a banned stem.
    "Safety was not assessed here.",
    "The caller provided a background list of 20 genes.",
    "This is an improvement on the previous release.",
    "Because the list is short, the caveat applies.",
    "Degree is computed over the retrieved subgraph.",
    "STRING has hub and literature bias, so a high degree may mean a protein is well studied.",
    # A real Reactome pathway name, quoted and attributed: two banned verbs that must stay sayable.
    f'Reactome v98 lists UniProt P05067 in R-HSA-8862803 ("{CDK5_NAME}").',
]


@pytest.mark.parametrize("sentence", BANNED_SENTENCES, ids=lambda text: text[:40])
def test_a_mechanism_claim_is_refused(sentence: str) -> None:
    assert banned_words(sentence), sentence
    with pytest.raises(ValueError, match="banned wording"):
        checked_statement(sentence)


@pytest.mark.parametrize("sentence", ALLOWED_SENTENCES, ids=lambda text: text[:40])
def test_mandated_and_ordinary_wording_is_not_refused(sentence: str) -> None:
    """The over-match direction. This project has shipped four guards that refused a legitimate word."""
    assert banned_words(sentence) == [], sentence
    assert checked_statement(sentence) == sentence


ALL_CAVEATS = {
    "ENRICHMENT_NOTE": ENRICHMENT_NOTE,
    "FDR_NOTE": FDR_NOTE,
    "BACKGROUND_NOTE": BACKGROUND_NOTE,
    "BACKGROUND_USED_NOTE": BACKGROUND_USED_NOTE,
    "SMALL_LIST_NOTE": SMALL_LIST_NOTE,
    "CATEGORY_NOTE": CATEGORY_NOTE,
    "NOT_ENRICHED_NOTE": NOT_ENRICHED_NOTE,
    "TOKEN_NOTE": TOKEN_NOTE,
    "MEMBERSHIP_VS_ENRICHMENT_NOTE": MEMBERSHIP_VS_ENRICHMENT_NOTE,
    "METRICS_NOTE": METRICS_NOTE,
    "CLUSTERING_NOTE": CLUSTERING_NOTE,
    "HUMAN_ONLY_NOTE": HUMAN_ONLY_NOTE,
    "DISCLAIMER": DISCLAIMER,
    "MEMBERSHIP_NOTE": MEMBERSHIP_NOTE,
    "INFERRED_NOTE": INFERRED_NOTE,
    "DISEASE_NOTE": DISEASE_NOTE,
    "RELEASE_NOTE": RELEASE_NOTE,
    "NOT_FOUND_NOTE": NOT_FOUND_NOTE,
    "SCORE_NOTE": SCORE_NOTE,
    "TEXT_MINING_NOTE": TEXT_MINING_NOTE,
    "HUB_BIAS_NOTE": HUB_BIAS_NOTE,
    "ATTRIBUTION": ATTRIBUTION,
}


@pytest.mark.parametrize("name", sorted(ALL_CAVEATS))
def test_every_mandatory_caveat_passes_this_package_s_own_wording_guard(name: str) -> None:
    """Agent 13's own caveats tripped its own guard once during the build: three of them *deny* the banned
    verbs ("it does not say the protein drives the pathway"). Every caveat the package can emit is checked
    here, so a new one that cannot be said fails in a test rather than at the first run."""
    assert banned_words(ALL_CAVEATS[name]) == [], name


def test_the_vetted_notes_are_exactly_the_ones_that_need_blanking() -> None:
    """A note is in VETTED_NOTES because it quotes the banned verbs in order to deny them. Checking the
    unblanked text proves the exemption is doing work rather than being decoration."""
    needs_blanking = {
        name
        for name, text in ALL_CAVEATS.items()
        if en.BANNED_WORDS_RE.search(text) is not None
    }
    assert needs_blanking, "the blanking exemption would be measuring nothing"
    vetted_names = {name for name, text in ALL_CAVEATS.items() if text in VETTED_NOTES}
    assert needs_blanking <= vetted_names, sorted(needs_blanking - vetted_names)


def test_the_release_note_is_the_one_mandatory_caveat_paper_words_would_refuse() -> None:
    """A finding, reported rather than worked around: `RELEASE_NOTE` ends "... may still exist in the
    literature" and is **not** in `VETTED_NOTES`, so `paper_words` reports "literature" for it.

    Nothing breaks today - RELEASE_NOTE travels in `notes`, which no guard checks - so this is latent, not
    live. It matters because a model that copies the note unquoted into a `pathway_statement` is refused
    for repeating our own mandatory caveat; the legal route (quoting it from the tool result) is tested in
    `tests/agents/test_pathway_analyst.py`. If the exemption is widened to cover RELEASE_NOTE, this test
    should be deleted with that change.
    """
    assert RELEASE_NOTE not in VETTED_NOTES
    assert paper_words(RELEASE_NOTE) == ["literature"]
    # Every caveat that a *checked* statement path really does carry is clean, which is why it is latent.
    for name in (
        "MEMBERSHIP_NOTE", "ENRICHMENT_NOTE", "SCORE_NOTE", "TEXT_MINING_NOTE", "HUB_BIAS_NOTE",
        "NOT_ENRICHED_NOTE", "MEMBERSHIP_VS_ENRICHMENT_NOTE", "FDR_NOTE", "INFERRED_NOTE", "DISEASE_NOTE",
    ):
        assert paper_words(ALL_CAVEATS[name]) == [], name


def test_the_past_participle_of_a_banned_verb_is_banned_too() -> None:
    """Fixed 2026-11-06 (was a strict xfail). "APP-mediated platelet degranulation" is the same mechanism
    claim as "APP mediates platelet degranulation", so the stem covers the past participle. The accepted
    twins - a real term name that contains the word - are the tests below."""
    assert banned_words("APP-mediated platelet degranulation is listed by Reactome.")
    assert banned_words_in_model_text("APP-mediated platelet degranulation.") == ["mediated"]


# -------------------------------------- the accepted twin: a retrieved term name contains the banned word
#
# Contract 18.32's standing requirement: every wording guard needs an accepted twin, a legitimate sentence
# with the same letters, asserted to pass. These names are real and were verified live on 2026-11-06:
# R-HSA-8856828 is "Clathrin-mediated endocytosis", GO:0006898 is "receptor-mediated endocytosis", and
# Reactome's disease sub-tree is full of "Defective <gene> causes <disease>" (R-HSA-3595177 "Defective
# CHSY1 causes TPBS"). Each pair below differs only in whether the run really retrieved the name.

CLATHRIN_NAME = "Clathrin-mediated endocytosis"
CLATHRIN_ST_ID = "R-HSA-8856828"
GO_ENDOCYTOSIS_NAME = "receptor-mediated endocytosis"
DEFECTIVE_NAME = "Defective GALT causes galactosemia"


def _recorded_pathway_result(name: str, st_id: str) -> str:
    """One `reactome_pathways_for_gene` result as `PathwayRunState.texts()` records it: JSON, with `name`."""
    return json.dumps(
        {
            "status": "ok",
            "pathways": [{"st_id": st_id, "name": name, "evidence_tier": "database"}],
            "reactome_release": RELEASE,
        }
    )


def _recorded_term_result(name: str, term_id: str) -> str:
    """One `string_enrichment` result as it is recorded: the term name under `name`, with its FDR."""
    return json.dumps(
        {
            "status": "ok",
            "terms": [{"term_id": term_id, "name": name, "p_value": 0.0001, "fdr": 0.003}],
        }
    )


def test_a_retrieved_pathway_name_containing_a_banned_word_is_sayable_unquoted() -> None:
    """The twin that the fix exists for: a membership answer MUST be able to name the pathway it found, and
    the model naming it in prose is not a mechanism claim - the name is Reactome's words."""
    evidence = [_recorded_pathway_result(CLATHRIN_NAME, CLATHRIN_ST_ID)]
    sentence = f"APP is listed in {CLATHRIN_NAME} (Reactome {CLATHRIN_ST_ID})."
    assert banned_words_in_model_text(sentence, evidence) == []


def test_the_same_pathway_name_is_refused_when_no_tool_returned_it() -> None:
    """One word of difference from the test above: provenance. Without a recorded result the name is just
    the model's own wording, so the exemption buys nothing (the rule of contract 16.14)."""
    sentence = f"APP is listed in {CLATHRIN_NAME} (Reactome {CLATHRIN_ST_ID})."
    assert banned_words_in_model_text(sentence, []) == ["mediated"]


def test_a_retrieved_go_term_name_containing_a_banned_word_is_sayable() -> None:
    evidence = [_recorded_term_result(GO_ENDOCYTOSIS_NAME, "GO:0006898")]
    sentence = f"The gene list overlaps {GO_ENDOCYTOSIS_NAME} (GO:0006898, FDR 0.003)."
    assert banned_words_in_model_text(sentence, evidence) == []
    assert banned_words_in_model_text(sentence, []) == ["mediated"]


def test_a_real_reactome_disease_pathway_name_is_sayable_when_retrieved() -> None:
    """A live instance the exemption closes as a side effect, not only the `mediated` case it was asked for:
    `caus(e|es|ed|al|ing)` refuses Reactome's whole "Defective <gene> causes <disease>" naming convention,
    so before this fix the agent could not report a disease pathway it had actually retrieved."""
    evidence = [_recorded_pathway_result(DEFECTIVE_NAME, "R-HSA-5609975")]
    sentence = f"Reactome v{RELEASE} lists GALT in {DEFECTIVE_NAME} (R-HSA-5609975)."
    assert banned_words_in_model_text(sentence, evidence) == []
    assert banned_words_in_model_text(sentence, []) == ["causes"]


def test_a_banned_verb_added_beside_a_retrieved_term_name_still_fails() -> None:
    """The widening exemption may not become a hole (18.32's note on instance 5): the NAME is blanked, the
    sentence the model built round it is not."""
    evidence = [_recorded_pathway_result(CLATHRIN_NAME, CLATHRIN_ST_ID)]
    assert banned_words_in_model_text(f"APP drives {CLATHRIN_NAME}.", evidence) == ["drives"]
    assert banned_words_in_model_text(
        f"APP-mediated platelet degranulation, unlike {CLATHRIN_NAME}.", evidence
    ) == ["mediated"]


def test_a_substring_of_a_retrieved_term_name_exempts_nothing() -> None:
    """Why whole names only, and the thing a future reader will want to undo: "triggers multiple
    neurodegenerative pathways" is a substring of a real Reactome name, so a substring match would let the
    model assemble the mechanism claim out of the database's parts and attribute it to nobody."""
    assert banned_words_in_model_text(
        "APP causes galactosemia.", [_recorded_pathway_result(DEFECTIVE_NAME, "R-HSA-5609975")]
    ) == ["causes"]
    assert banned_words_in_model_text(
        "APP triggers multiple neurodegenerative pathways.",
        [_recorded_pathway_result(CDK5_NAME, "R-HSA-8862803")],
    ) == ["triggers"]


def test_a_retrieved_name_is_matched_verbatim_and_not_case_folded() -> None:
    """The conservative direction, recorded so it is not a surprise: a name retyped rather than copied is
    not evidence that it is the name. The model has two legal routes - copy it, or quote it."""
    evidence = [_recorded_pathway_result(CLATHRIN_NAME, CLATHRIN_ST_ID)]
    assert banned_words_in_model_text("APP is listed in clathrin-mediated endocytosis.", evidence) == [
        "mediated"
    ]


def test_a_term_name_that_is_only_a_banned_word_blanks_nothing() -> None:
    """The degenerate case the length and leftover-word gates close: a `name` field holding nothing but a
    banned verb may not license the model's own use of it."""
    evidence = [json.dumps({"status": "ok", "terms": [{"term_id": "GO:1", "name": "binds"}]})]
    assert banned_words_in_model_text("APP binds SNCA.", evidence) == ["binds"]
    assert en.retrieved_term_names(evidence) == []


def test_only_term_name_fields_are_read_never_a_string_annotation() -> None:
    """`annotation` is STRING's UniProt function blurb and is saturated with "mediates"/"regulates"; reading
    it would hand the model a mechanism-phrase donor. `statement` is this package's own vetted prose. A
    model may still QUOTE either verbatim - that is the 16.14 route - but it may not say them as its own."""
    evidence = [
        json.dumps(
            {
                "status": "ok",
                "mapped": [{"string_id": "9606.ENSP00000284981", "annotation": "mediated by clathrin"}],
                "statement": "APP is mediated by nothing",
            }
        )
    ]
    assert en.retrieved_term_names(evidence) == []
    assert banned_words_in_model_text("APP is mediated by clathrin.", evidence) == ["mediated"]


def test_evidence_that_is_not_a_recorded_tool_result_contributes_no_term_names() -> None:
    """A verified quote is a plain string, not JSON; it keeps the quoted-span route and donates no name."""
    assert en.retrieved_term_names([f"name: {CLATHRIN_NAME}", "", "not json at all"]) == []
    assert banned_words_in_model_text(
        f'Reactome lists "{CLATHRIN_NAME}" for APP.', [f"name: {CLATHRIN_NAME}"]
    ) == []


def test_a_banned_verb_added_beside_a_vetted_caveat_still_fails() -> None:
    """The exemption must not become a hole: blanking a fixed caveat may not blank the sentence around it."""
    assert banned_words(f"{MEMBERSHIP_NOTE} APP drives platelet degranulation.") == ["drives"]
    assert banned_words_in_model_text(f"{SCORE_NOTE} APP binds SNCA.") == ["binds"]


def test_a_partial_copy_of_a_vetted_caveat_is_refused() -> None:
    """The conservative direction of the blanking exemption, recorded so it is not a surprise.

    A vetted note is blanked only as a whole fixed string, so a model that copies HALF of MEMBERSHIP_NOTE
    has the note's own banned verbs checked as its own words and is refused. That fails safe - it refuses
    rather than permits - and the model has two legal routes: copy the note whole, or quote it verbatim
    from a recorded tool result. Both are tested.
    """
    half = "it does not say the protein drives the pathway, acts through it, or is required for it"
    assert half in MEMBERSHIP_NOTE
    assert banned_words_in_model_text(half) == ["acts through", "drives", "is required for"]
    assert banned_words_in_model_text(MEMBERSHIP_NOTE) == []
    assert banned_words_in_model_text(f'The caveat says "{half}".', [MEMBERSHIP_NOTE]) == []


def test_quotation_marks_alone_do_not_make_a_phrase_data() -> None:
    """The wave 6 rule (contract 16.14): for model text a quoted span counts only when it is verbatim in a
    recorded tool result. The accepted twin differs only in whether the evidence contains the span."""
    sentence = f'The pathway "{CDK5_NAME}" is listed for APP.'
    assert banned_words_in_model_text(sentence, []) == ["deregulated", "triggers"]
    assert banned_words_in_model_text(sentence, [f'...{CDK5_NAME}...']) == []


def test_a_fabricated_quote_is_not_exempt_even_next_to_a_real_one() -> None:
    evidence = [f"name: {PLATELET_NAME}"]
    good = f'Reactome lists "{PLATELET_NAME}" for this protein.'
    bad = f'Reactome lists "{PLATELET_NAME}" and "APP drives it" for this protein.'
    assert banned_words_in_model_text(good, evidence) == []
    assert banned_words_in_model_text(bad, evidence) == ["drives"]


# ------------------------------------ a quoted span is a whole VALUE of a result, never a piece of its JSON
#
# Fixed 2026-11-06 (audit): the exemption used to be `inner in text` over the serialised result, so any
# substring of the JSON was data. Every result carries a `provenance` key, which spells `proven`, and STRING
# results carry keys such as `safety`/`safe`-prefixed fields, so one tool call exempted those words. The span
# check now lives in `bioagents.tools.evidence` in one copy for agents 11-14 and asks for a whole value.

#: STRING's UniProt function blurb. `_TERM_NAME_KEYS` deliberately excludes it from the unquoted term-name
#: route (it is a mechanism-phrase donor), which leaves the QUOTED route - and that route must still work.
STRING_ANNOTATION = (
    "Amyloid-beta precursor protein: functions as a cell surface receptor and mediates neurite growth in a "
    "concentration-dependent manner."
)


def _recorded_neighbour_result(annotation: str) -> str:
    """One `string_neighbours` result as it is recorded, with the provenance every result carries."""
    return json.dumps(
        {
            "status": "ok",
            "mapped": [{"string_id": "9606.ENSP00000284981", "annotation": annotation}],
            "safety_liabilities_count": 0,
            "provenance": {
                "source": "STRING",
                "tool_version": "0.1",
                "parameters": {"gene": "APP", "species": 9606},
                "timestamp": "2026-11-06T09:00:00+00:00",
            },
        }
    )


def test_a_whole_annotation_quoted_from_a_recorded_result_is_still_data() -> None:
    """The accepted twin of the narrowing: the span is the WHOLE value STRING returned, so it is exempt."""
    evidence = [_recorded_neighbour_result(STRING_ANNOTATION)]
    assert banned_words_in_model_text(f'STRING records: "{STRING_ANNOTATION}"', evidence) == []
    assert banned_words_in_model_text(f"STRING records: {STRING_ANNOTATION}", evidence) == ["mediates"]


def test_a_phrase_cut_out_of_a_recorded_value_is_not_data() -> None:
    """The rejected twin: half a value is the model's selection, which is how a blurb becomes a claim."""
    evidence = [_recorded_neighbour_result(STRING_ANNOTATION)]
    assert banned_words_in_model_text('APP "mediates neurite growth".', evidence) == ["mediates"]


def test_the_provenance_of_a_result_exempts_nothing() -> None:
    """The defect itself, on agent 13: `proven` is a substring of `provenance`, and `safe` of a key name."""
    evidence = [_recorded_neighbour_result(STRING_ANNOTATION)]
    assert banned_words_in_model_text('STRING shows APP is "safe".', evidence) == ["safe"]
    assert banned_words_in_model_text('STRING has "proven" this edge.', evidence) == ["proven"]
    assert banned_words_in_model_text('this is a "safety_liabilities_count" matter.', evidence) == []


def test_a_gene_the_model_asked_about_does_not_become_quotable() -> None:
    """The echo twin: the parameters a result echoes back are the question, not a finding."""
    evidence = [_recorded_neighbour_result(STRING_ANNOTATION)]
    assert banned_words_in_model_text('STRING was asked about "APP", which "drives" this.', evidence) == [
        "drives"
    ]


def test_with_no_evidence_at_all_nothing_is_exempt() -> None:
    """Fails closed, in both spellings of "no evidence": the default and an empty list."""
    sentence = f'STRING records: "{STRING_ANNOTATION}"'
    assert banned_words_in_model_text(sentence) == ["mediates"]
    assert banned_words_in_model_text(sentence, []) == ["mediates"]


# ------------------------------------------- what a database lists vs what papers report (18.5)


def test_literature_wording_is_separated_but_the_mandated_phrases_survive() -> None:
    assert paper_words("A 2021 study reports that APP is in this pathway.") == ["study"]
    assert paper_words("Published papers describe this pathway.") == ["papers", "published"]
    # The three phrases the contract REQUIRES, which name papers without reporting what a paper found.
    assert paper_words("This edge is text-mining driven: co-mention in papers.") == []
    assert paper_words("STRING has hub and literature bias.") == []
    assert paper_words("The two proteins are mentioned together in the literature.") == []
    assert paper_words(TEXT_MINING_NOTE) == []
    assert paper_words(HUB_BIAS_NOTE) == []
    # And a database sentence that uses the correct verbs is not refused for using them.
    assert paper_words("STRING v12.5 reports FDR 0.003 and shows 12 edges; 4 genes were observed.") == []


# ========================================================================= 3. FDR beside p, always


@pytest.mark.parametrize("missing", ["p_value", "fdr"])
def test_an_enriched_term_cannot_exist_without_both_statistics(missing: str) -> None:
    fields: dict[str, Any] = {
        "source": "string",
        "term_id": "GO:0061900",
        "name": "glial cell activation",
        "category": "Process",
        "p_value": 0.001,
        "fdr": 0.01,
        "genes_found": 4,
        "genes_in_term": 130,
        "source_version": STRING_VERSION,
    }
    del fields[missing]
    with pytest.raises(ValidationError, match=missing):
        EnrichedTerm(**fields)
    assert EnrichedTerm.model_fields[missing].is_required()


def test_an_enrichment_without_its_fdr_caveat_is_not_an_enrichment() -> None:
    base: dict[str, Any] = {
        "source": "test",
        "source_version": "1",
        "retrieved_at": FIXED_NOW,
        "licence": "CC0",
        "commercial_use_ok": True,
    }
    with pytest.raises(ValidationError, match="FDR caveat"):
        Enrichment(caveats=["a computational prediction, nothing more"], **base)
    with pytest.raises(ValidationError, match="prediction-tier caveat"):
        Enrichment(caveats=["the FDR is reported"], **base)
    ok = Enrichment(caveats=[FDR_NOTE, ENRICHMENT_NOTE], **base)  # the accepted twin
    assert ok.evidence_tier == PREDICTION_TIER


def test_a_statement_about_a_term_always_carries_the_fdr() -> None:
    term = EnrichedTerm(
        source="string", term_id="GO:0061900", name="glial cell activation", category="Process",
        p_value=0.000417, fdr=0.00123, genes_found=4, genes_in_term=130, source_version=STRING_VERSION,
    )
    sentence = enrichment_statement(term)
    assert "FDR 0.00123" in sentence and "raw p 0.000417" in sentence
    assert enriched_without_fdr(sentence) is False
    above = term.model_copy(update={"fdr": 0.4})
    assert "is NOT enriched at FDR 0.05" in enrichment_statement(above)
    assert above.significant(DEFAULT_FDR_THRESHOLD) is False
    assert term.significant(DEFAULT_FDR_THRESHOLD) is True


def test_enriched_without_fdr_catches_the_sentence_and_not_its_twin() -> None:
    assert enriched_without_fdr("This pathway is enriched (p = 0.0004).") is True
    assert enriched_without_fdr("This pathway is over-represented (p = 0.0004).") is True
    assert enriched_without_fdr("This pathway is enriched (FDR 0.0012, raw p 0.0004).") is False
    assert enriched_without_fdr("This pathway is enriched (q-value 0.0012).") is False
    assert enriched_without_fdr("Reactome lists APP in R-HSA-114608.") is False


def test_terms_are_sorted_by_fdr_ascending(make_string_http: StringFactory) -> None:
    rows = [
        enrichment_row(category="Process", term="GO:3", fdr=0.03, p_value=0.003),
        enrichment_row(category="Process", term="GO:1", fdr=0.01, p_value=0.001),
        enrichment_row(category="Process", term="GO:2", fdr=0.02, p_value=0.002),
    ]
    http, _ = make_string_http({ENRICHMENT_ROUTE: json_response(rows)})
    result = string_enrichment(http, APP_IDS, now=now_is_fixed)
    assert [term.fdr for term in result.terms] == [0.01, 0.02, 0.03]


def test_a_term_above_the_threshold_is_not_counted_as_significant(make_string_http: StringFactory) -> None:
    rows = [
        enrichment_row(category="Process", term="GO:1", fdr=0.049),
        enrichment_row(category="Process", term="GO:2", fdr=0.051),
    ]
    http, _ = make_string_http({ENRICHMENT_ROUTE: json_response(rows)})
    result = string_enrichment(http, APP_IDS, now=now_is_fixed)
    assert result.n_significant == 1 and len(result.terms) == 2
    assert result.status == "ok"
    assert [statement for statement in result.statements if "GO:2" in statement] == []


# ====================================================== 4. absence vs failure (the shipped inversion)


def test_a_reactome_analysis_with_no_pathway_is_not_found_with_a_real_sentence(
    make_analysis_http: AnalysisFactory,
) -> None:
    http, _ = make_analysis_http(
        reactome_routes(json_response(analysis_body([], pathways_found=0)))
    )
    result = reactome_overrepresentation(http, TEN_GENES, now=now_is_fixed)
    assert result.status == "not_found"
    assert result.terms == []
    assert result.reasons and "ran the over-representation analysis" in result.reasons[0]
    assert NOT_ENRICHED_NOTE in result.reasons[0]


def test_a_connection_failure_raises_and_is_never_read_as_an_absence(
    make_analysis_http: AnalysisFactory,
) -> None:
    http, _ = make_analysis_http(
        reactome_routes(httpx.ConnectError("no route to host"))
    )
    with pytest.raises(LLMConnectionError):
        reactome_overrepresentation(http, TEN_GENES, now=now_is_fixed)


def test_a_timeout_and_a_server_error_raise_too(make_analysis_http: AnalysisFactory) -> None:
    http, _ = make_analysis_http(reactome_routes(httpx.ReadTimeout("slow")))
    with pytest.raises(LLMTimeoutError):
        reactome_overrepresentation(http, TEN_GENES, now=now_is_fixed)
    other, _ = make_analysis_http(reactome_routes(json_response({"error": 1}, status=500)))
    with pytest.raises(LLMServerError):
        reactome_overrepresentation(other, TEN_GENES, now=now_is_fixed)


def test_the_two_outcomes_are_distinguishable_from_the_same_call_site(
    make_analysis_http: AnalysisFactory,
) -> None:
    """One call site, two fixtures differing only in what the service did: an answer, and a failure."""
    absent, _ = make_analysis_http(reactome_routes(json_response(analysis_body([], pathways_found=0))))
    answer = reactome_overrepresentation(absent, TEN_GENES, now=now_is_fixed)
    broken, _ = make_analysis_http(reactome_routes(httpx.ConnectError("down")))
    with pytest.raises(LLMConnectionError):
        reactome_overrepresentation(broken, TEN_GENES, now=now_is_fixed)
    assert answer.status == "not_found"  # and the failure produced no Enrichment at all


def test_a_server_error_is_retried_with_exponential_backoff(
    make_analysis_http: AnalysisFactory, fake_time: Any
) -> None:
    """Rule 3 on the one POST this piece added: two retries, the wait doubling (jitter pinned to 1.0), and
    the third attempt's answer used."""
    http, router = make_analysis_http(
        reactome_routes(
            [
                json_response({"error": 1}, status=500),
                json_response({"error": 1}, status=500),
                json_response(analysis_body()),
            ]
        ),
        retry=RetryPolicy(max_attempts=3, base_delay_s=1.0),
    )
    result = reactome_overrepresentation(http, TEN_GENES, now=now_is_fixed)
    assert result.status == "ok"
    assert fake_time.sleeps == [1.0, 2.0]  # not flat, and not instant
    assert router.methods.count("POST") == 3


def test_the_retries_are_bounded_and_then_the_failure_is_raised(
    make_analysis_http: AnalysisFactory, fake_time: Any
) -> None:
    http, router = make_analysis_http(
        reactome_routes([json_response({"error": 1}, status=500) for _ in range(4)]),
        retry=RetryPolicy(max_attempts=3, base_delay_s=1.0),
    )
    with pytest.raises(LLMServerError):
        reactome_overrepresentation(http, TEN_GENES, now=now_is_fixed)
    assert fake_time.sleeps == [1.0, 2.0]
    assert router.methods.count("POST") == 3  # three attempts, not four


def test_one_retry_is_enough_when_the_second_attempt_answers(
    make_analysis_http: AnalysisFactory, fake_time: Any
) -> None:
    http, _ = make_analysis_http(
        reactome_routes(
            [json_response({"error": 1}, status=500), json_response(analysis_body())]
        ),
        retry=RetryPolicy(max_attempts=3, base_delay_s=1.0),
    )
    result = reactome_overrepresentation(http, TEN_GENES, now=now_is_fixed)
    assert result.status == "ok"
    assert fake_time.sleeps == [1.0]


# ============================================= 5. the >10% unmapped refusal names what it dropped


def test_just_under_the_ten_percent_boundary_the_analysis_runs(
    make_analysis_http: AnalysisFactory,
) -> None:
    """One unmapped of ten is exactly 10%, which is not *more* than the limit: the analysis runs and the
    count travels with the result."""
    http, _ = make_analysis_http(
        reactome_routes(
            json_response(analysis_body(identifiers_not_found=1)),
            **{NOT_FOUND_ROUTE: json_response(not_found_body("NOTAGENE123"))},
        )
    )
    result = reactome_overrepresentation(http, TEN_GENES, now=now_is_fixed)
    assert result.status == "ok"
    assert result.n_genes_unmapped == 1
    assert result.genes_unmapped == ("NOTAGENE123",)


def test_just_over_the_boundary_it_refuses_and_names_the_unmapped_items(
    make_analysis_http: AnalysisFactory,
) -> None:
    http, _ = make_analysis_http(
        reactome_routes(
            json_response(analysis_body(identifiers_not_found=2)),
            **{NOT_FOUND_ROUTE: json_response(not_found_body("NOTAGENE123", "ALSOFAKE9"))},
        )
    )
    with pytest.raises(UnmappedInputs) as caught:
        reactome_overrepresentation(http, TEN_GENES, now=now_is_fixed)
    message = str(caught.value)
    assert "mapped only 8 of 10" in message
    assert "NOTAGENE123" in message and "ALSOFAKE9" in message
    assert caught.value.unmapped == ["NOTAGENE123", "ALSOFAKE9"]
    assert isinstance(caught.value, EnrichmentRefused)


def test_the_token_is_percent_decoded_before_it_reaches_a_url_path(
    make_analysis_http: AnalysisFactory,
) -> None:
    http, router = make_analysis_http(
        reactome_routes(
            json_response(analysis_body(identifiers_not_found=1)),
            **{NOT_FOUND_ROUTE: json_response(not_found_body("NOTAGENE123"))},
        )
    )
    result = reactome_overrepresentation(http, TEN_GENES, now=now_is_fixed)
    assert result.analysis_token == TOKEN_ENCODED  # recorded as the service wrote it
    assert result.analysis_url == ANALYSIS_BROWSER_URL.format(token=TOKEN_ENCODED)
    assert TOKEN_NOTE in result.caveats
    not_found_requests = [r for r in router.requests if "/token/" in r.url.path]
    assert len(not_found_requests) == 1
    assert "%3D" not in not_found_requests[0].url.path  # decoded, not double-encoded
    assert check_analysis_token(TOKEN_ENCODED) == TOKEN_DECODED


def test_an_unreadable_token_is_refused_rather_than_put_in_a_path() -> None:
    for bad in ["", "   ", "short", "../../etc/passwd", "a" * 200, "tok en"]:
        with pytest.raises(ValueError, match="not a Reactome analysis token"):
            check_analysis_token(bad)


# ================================================================================ 6. background rules


def test_reactome_refuses_a_background_argument_before_any_request(
    make_analysis_http: AnalysisFactory,
) -> None:
    """Verified against the AnalysisService's own OpenAPI document: it has no background parameter."""
    http, router = make_analysis_http(reactome_routes())
    with pytest.raises(BackgroundNotSupported) as caught:
        reactome_overrepresentation(http, TEN_GENES, background=["APP", "APOE", "MAPT"], now=now_is_fixed)
    assert "takes no background gene list" in str(caught.value)
    assert "string_enrichment" in str(caught.value)
    assert router.requests == []


def test_a_differential_expression_list_is_refused_before_any_request(
    make_analysis_http: AnalysisFactory,
) -> None:
    http, router = make_analysis_http(reactome_routes())
    with pytest.raises(BackgroundRequired) as caught:
        reactome_overrepresentation(http, TEN_GENES, from_differential_expression=True, now=now_is_fixed)
    assert "came out of a statistical test" in str(caught.value)
    assert router.requests == []


def test_string_refuses_a_statistics_list_with_no_background(make_string_http: StringFactory) -> None:
    http, router = make_string_http({ENRICHMENT_ROUTE: json_response(mixed_enrichment_body())})
    with pytest.raises(BackgroundRequired):
        string_enrichment(http, APP_IDS, from_differential_expression=True, now=now_is_fixed)
    assert router.requests == []


def test_string_accepts_a_background_and_says_which_reference_it_used(
    make_string_http: StringFactory,
) -> None:
    background = ("9606.ENSP00000111111", "9606.ENSP00000222222", "9606.ENSP00000333333")
    http, router = make_string_http({ENRICHMENT_ROUTE: json_response(list(ALLOWED_ROWS))})
    result = string_enrichment(
        http, APP_IDS, background=background, from_differential_expression=True, now=now_is_fixed
    )
    assert result.background_size == 3
    assert BACKGROUND_USED_NOTE in result.caveats and BACKGROUND_NOTE not in result.caveats
    (request,) = router.requests
    sent = dict(request.url.params)["background_string_identifiers"]
    assert set(sent.split("\r")) == set(background)

    # The accepted twin without a background states the opposite caveat, so the assertion above is not free.
    plain_http, _ = make_string_http({ENRICHMENT_ROUTE: json_response(list(ALLOWED_ROWS))})
    plain = string_enrichment(plain_http, APP_IDS, now=now_is_fixed)
    assert plain.background_size is None
    assert BACKGROUND_NOTE in plain.caveats and BACKGROUND_USED_NOTE not in plain.caveats


def test_a_background_of_symbols_is_refused_rather_than_sent(make_string_http: StringFactory) -> None:
    http, router = make_string_http({ENRICHMENT_ROUTE: json_response(list(ALLOWED_ROWS))})
    with pytest.raises(ValueError, match="not resolved STRING protein ids"):
        string_enrichment(
            http, APP_IDS, background=["APP", "APOE", "MAPT"], from_differential_expression=True,
            now=now_is_fixed,
        )
    assert router.requests == []


# ======================================================== 7. minimum list size, and the small caveat


@pytest.mark.parametrize("n_genes, refused", [(2, True), (3, False)])
def test_three_genes_is_the_floor(n_genes: int, refused: bool) -> None:
    genes = list(TEN_GENES[:n_genes])
    if refused:
        with pytest.raises(GeneListTooSmall, match="at least 3 genes"):
            check_gene_list(genes)
    else:
        assert check_gene_list(genes) == genes
    assert MIN_LIST_SIZE == 3


@pytest.mark.parametrize("n_genes, flagged", [(9, True), (10, False)])
def test_under_ten_genes_carries_the_too_small_caveat(
    make_string_http: StringFactory, n_genes: int, flagged: bool
) -> None:
    ids = tuple(f"9606.ENSP0000{index:06d}" for index in range(n_genes))
    http, _ = make_string_http({ENRICHMENT_ROUTE: json_response(list(ALLOWED_ROWS))})
    result = string_enrichment(http, ids, now=now_is_fixed)
    assert (SMALL_LIST_NOTE in result.caveats) is flagged
    assert ("too small to be reliable" in " ".join(result.caveats)) is flagged
    assert SMALL_LIST_SIZE == 10


def test_a_duplicate_is_not_a_fourth_gene() -> None:
    with pytest.raises(GeneListTooSmall):
        check_gene_list(["APP", "APOE", "APP", "APOE"])
    assert check_gene_list(["APP", "APOE", "APP", "MAPT"]) == ["APP", "APOE", "MAPT"]


def test_an_over_long_list_is_refused_with_the_reason() -> None:
    """100 is the cap. Note which guard fires: `check_identifiers` (piece 7.2) refuses first, so
    `check_gene_list`'s own over-long branch is unreachable - see the test-writer's report."""
    with pytest.raises(ValueError, match="at most 100 per call"):
        check_gene_list([f"GENE{index}" for index in range(101)])
    assert len(check_gene_list([f"GENE{index}" for index in range(100)])) == 100
    assert en.MAX_LIST_SIZE == 100


@pytest.mark.parametrize("value", [0, 1.5, -0.1, "0.05", True, None])
def test_the_fdr_threshold_is_validated(value: Any) -> None:
    with pytest.raises(ValueError):
        check_fdr_threshold(value)


@pytest.mark.parametrize("value", [0.05, 1.0, 1, 0.000001])
def test_a_usable_fdr_threshold_is_accepted(value: Any) -> None:
    assert check_fdr_threshold(value) == float(value)


@pytest.mark.parametrize("value", [0, 101, -1, 2.5, True, "25"])
def test_max_terms_is_validated(value: Any) -> None:
    with pytest.raises(ValueError):
        check_max_terms(value)


@pytest.mark.parametrize("value", [1, 25, 100])
def test_a_usable_max_terms_is_accepted(value: int) -> None:
    assert check_max_terms(value) == value


# ============================================================== 8. STRING channels and text mining


def test_text_mining_driven_is_true_when_text_mining_is_the_largest_channel() -> None:
    """The live LRRK2-SNCA row: escore 0.802 looks experimental, tscore 0.93 is larger."""
    assert make_edge().text_mining_driven is True
    assert make_edge().dominant_channel == "tscore"


def test_a_tie_counts_as_text_mining_driven() -> None:
    assert make_edge(escore=0.9, tscore=0.9).text_mining_driven is True


@pytest.mark.parametrize(
    "tscore, escore, dscore, expected",
    [
        (TEXT_MINING_SCORE_FLOOR, 0.3, 0.09, True),       # 0.7 and 0.39 < 0.4: the second clause
        (TEXT_MINING_SCORE_FLOOR - 0.01, 0.3, 0.09, False),  # just under the floor
        (TEXT_MINING_SCORE_FLOOR, 0.2, 0.2, False),       # escore + dscore == 0.4, not < 0.4
        (TEXT_MINING_SCORE_FLOOR, 0.2, 0.199, True),      # just under the ceiling
        (0.0, 0.3, 0.09, False),                          # no text mining at all
    ],
)
def test_the_second_text_mining_clause_at_its_boundaries(
    tscore: float, escore: float, dscore: float, expected: bool
) -> None:
    edge = make_edge(ascore=0.95, tscore=tscore, escore=escore, dscore=dscore)
    assert edge.dominant_channel == "ascore"  # another channel is larger, which is the case this catches
    assert edge.text_mining_driven is expected
    assert HARD_EVIDENCE_CEILING == 0.4


def test_there_is_no_accessor_that_returns_the_combined_score_alone() -> None:
    """A combined score is not a probability of physical binding, so it never travels without its channels."""
    edge_type = type(make_edge())
    properties = {
        name
        for name in dir(edge_type)
        if not name.startswith(("_", "model_"))
        and isinstance(getattr(edge_type, name, None), property)
    }
    assert properties == {"channels", "dominant_channel", "text_mining_driven",
                          "has_experimental_channel", "pair"}
    assert set(make_edge().channels) == {
        "nscore", "fscore", "pscore", "ascore", "escore", "dscore", "tscore"
    }


# =============================================================== 9. never mix STRING versions, and the host


def test_every_url_is_version_pinned() -> None:
    assert STRING_ENRICHMENT_URL == f"https://{STRING_HOST}/api/json/enrichment"
    assert STRING_HOST == "version-12-5.string-db.org"
    assert httpx.URL(STRING_ENRICHMENT_URL).host == STRING_HOST
    assert "version-12-5" in STRING_ENRICHMENT_URL
    assert httpx.URL(ANALYSIS_URL).host == REACTOME_HOST
    assert ANALYSIS_URL == f"{CONTENT_SERVICE.replace('/ContentService', '/AnalysisService')}/identifiers/projection"
    assert "/AnalysisService/" in ANALYSIS_NOT_FOUND_URL


def test_the_request_actually_goes_to_the_pinned_host(make_string_http: StringFactory) -> None:
    http, router = make_string_http({ENRICHMENT_ROUTE: json_response(list(ALLOWED_ROWS))})
    string_enrichment(http, APP_IDS, now=now_is_fixed)
    assert [request.url.host for request in router.requests] == [STRING_HOST]


def test_network_metrics_refuses_edges_from_two_string_versions() -> None:
    edges = [make_edge(), make_edge(string_id_b="9606.ENSP00000999999", string_version="12.0")]
    with pytest.raises(ValueError, match="more than one STRING version"):
        network_metrics(edges)
    # The accepted twin: the same two edges, both on 12.5.
    same = [make_edge(), make_edge(string_id_b="9606.ENSP00000999999", preferred_name_b="X")]
    assert network_metrics(same).string_version == STRING_VERSION


def test_every_term_and_edge_records_its_source_version(make_string_http: StringFactory) -> None:
    http, _ = make_string_http({ENRICHMENT_ROUTE: json_response(list(ALLOWED_ROWS))})
    result = string_enrichment(http, APP_IDS, now=now_is_fixed)
    assert result.source_version == STRING_VERSION
    assert {term.source_version for term in result.terms} == {STRING_VERSION}
    assert make_edge().string_version == STRING_VERSION


# ====================================================================== 10. network_metrics arithmetic


def edge(a: str, b: str, score: float = 0.9, **over: Any) -> Any:
    """One edge between two short node ids, so the arithmetic can be read at a glance."""
    return make_edge(
        string_id_a=f"9606.ENSP0000000000{a}",
        string_id_b=f"9606.ENSP0000000000{b}",
        preferred_name_a=f"P{a}",
        preferred_name_b=f"P{b}",
        score=score,
        **over,
    )


def by_name(metrics: NetworkMetrics) -> dict[str, Any]:
    return {node.name: node for node in metrics.nodes}


def test_a_triangle_has_degree_two_and_clustering_one() -> None:
    metrics = network_metrics([edge("1", "2"), edge("2", "3"), edge("3", "1")], top_n=10)
    assert (metrics.n_nodes, metrics.n_edges) == (3, 3)
    assert {node.degree for node in metrics.nodes} == {2}
    assert {node.local_clustering for node in metrics.nodes} == {1.0}


def test_a_star_has_a_hub_of_degree_three_and_clustering_zero() -> None:
    metrics = network_metrics([edge("1", "2"), edge("1", "3"), edge("1", "4")], top_n=10)
    nodes = by_name(metrics)
    assert nodes["P1"].degree == 3 and nodes["P1"].local_clustering == 0.0
    assert [nodes[name].degree for name in ("P2", "P3", "P4")] == [1, 1, 1]
    assert {nodes[name].local_clustering for name in ("P2", "P3", "P4")} == {0.0}
    assert metrics.nodes[0].name == "P1"  # highest degree first


def test_a_node_with_one_neighbour_has_no_pairs_and_reports_zero() -> None:
    metrics = network_metrics([edge("1", "2")], top_n=10)
    assert (metrics.n_nodes, metrics.n_edges) == (2, 1)
    assert {node.local_clustering for node in metrics.nodes} == {0.0}
    assert CLUSTERING_NOTE in metrics.caveats


def test_an_empty_edge_list_is_not_found_with_a_sentence_that_says_what_to_do() -> None:
    metrics = network_metrics([], top_n=10)
    assert metrics.status == "not_found"
    assert (metrics.n_nodes, metrics.n_edges, metrics.nodes) == (0, 0, [])
    assert metrics.reasons and "string_neighbours" in metrics.reasons[0]
    assert "an empty network is not a statement" in metrics.reasons[0]


def test_the_same_undirected_edge_twice_is_one_edge() -> None:
    metrics = network_metrics([edge("1", "2", 0.9), edge("2", "1", 0.9)], top_n=10)
    assert metrics.n_edges == 1
    assert {node.degree for node in metrics.nodes} == {1}
    assert {node.weighted_degree for node in metrics.nodes} == {0.9}


def test_a_self_loop_is_ignored() -> None:
    metrics = network_metrics([edge("1", "1"), edge("1", "2")], top_n=10)
    assert metrics.n_edges == 1 and metrics.n_nodes == 2


def test_degree_weighted_degree_and_clustering_on_a_hand_built_graph() -> None:
    """Edges: 1-2 (0.9), 2-3 (0.8), 3-1 (0.7), 1-4 (0.6). Node 1 has neighbours {2,3,4}: three pairs, of
    which only 2-3 is connected, so clustering is 1/3."""
    metrics = network_metrics(
        [edge("1", "2", 0.9), edge("2", "3", 0.8), edge("3", "1", 0.7), edge("1", "4", 0.6)], top_n=10
    )
    nodes = by_name(metrics)
    assert (metrics.n_nodes, metrics.n_edges) == (4, 4)
    assert nodes["P1"].degree == 3
    assert nodes["P1"].weighted_degree == pytest.approx(2.2)
    assert nodes["P1"].local_clustering == pytest.approx(0.3333, abs=1e-4)
    assert nodes["P2"].degree == 2 and nodes["P2"].weighted_degree == pytest.approx(1.7)
    assert nodes["P2"].local_clustering == 1.0
    assert nodes["P4"].degree == 1 and nodes["P4"].local_clustering == 0.0
    assert [node.name for node in metrics.nodes] == ["P1", "P2", "P3", "P4"]


def test_top_n_truncates_the_rows_but_not_the_counts() -> None:
    metrics = network_metrics([edge("1", "2"), edge("1", "3"), edge("1", "4")], top_n=2)
    assert (metrics.n_nodes, metrics.nodes_shown) == (4, 2)
    assert len(metrics.nodes) == 2


def test_the_channel_counts_per_node_are_carried() -> None:
    mined = edge("1", "2", 0.9, escore=0.0, tscore=0.9, ascore=0.1)
    experimental = edge("1", "3", 0.8, escore=0.8, tscore=0.0, ascore=0.1)
    metrics = network_metrics([mined, experimental], top_n=10)
    assert mined.text_mining_driven is True and experimental.text_mining_driven is False
    nodes = by_name(metrics)
    assert (nodes["P1"].text_mining_driven_edges, nodes["P1"].experimental_edges) == (1, 1)
    assert (nodes["P2"].text_mining_driven_edges, nodes["P2"].experimental_edges) == (1, 0)
    assert (nodes["P3"].text_mining_driven_edges, nodes["P3"].experimental_edges) == (0, 1)


def test_the_hub_bias_caveat_is_structurally_required() -> None:
    with pytest.raises(ValidationError, match="hub-bias caveat"):
        NetworkMetrics(n_nodes=0, n_edges=0, string_version=STRING_VERSION, caveats=[METRICS_NOTE])
    ok = NetworkMetrics(
        n_nodes=0, n_edges=0, string_version=STRING_VERSION, caveats=[METRICS_NOTE, HUB_BIAS_NOTE]
    )
    assert ok.evidence_tier == PREDICTION_TIER
    assert HUB_BIAS_NOTE in network_metrics([edge("1", "2")]).caveats


@pytest.mark.parametrize("value", [0, 51, -1, True, 2.5, "10", None])
def test_top_n_is_validated(value: Any) -> None:
    with pytest.raises(ValueError, match="top_n"):
        network_metrics([edge("1", "2")], top_n=value)


@pytest.mark.parametrize("value", [1, 10, 50])
def test_a_usable_top_n_is_accepted(value: int) -> None:
    assert network_metrics([edge("1", "2")], top_n=value).status == "ok"


def test_edges_must_be_a_sequence_of_edges() -> None:
    with pytest.raises(TypeError, match="sequence of Edge"):
        network_metrics("9606.ENSP00000284981")


def test_the_thresholds_the_queries_used_travel_with_the_metrics() -> None:
    metrics = network_metrics([edge("1", "2")], required_scores=[700, 400, 700])
    assert metrics.required_scores == (400, 700)
    assert METRICS_NOTE in metrics.caveats


# =========================================================================== 11. tiers and provenance


def test_everything_this_module_produces_is_a_computational_prediction(
    make_string_http: StringFactory, make_analysis_http: AnalysisFactory
) -> None:
    http, _ = make_string_http({ENRICHMENT_ROUTE: json_response(list(ALLOWED_ROWS))})
    enrichment = string_enrichment(http, APP_IDS, now=now_is_fixed)
    assert enrichment.evidence_tier == PREDICTION_TIER
    assert {term.evidence_tier for term in enrichment.terms} == {PREDICTION_TIER}
    assert network_metrics([edge("1", "2")]).evidence_tier == PREDICTION_TIER
    reactome_http, _ = make_analysis_http(reactome_routes())
    assert reactome_overrepresentation(
        reactome_http, TEN_GENES, now=now_is_fixed
    ).evidence_tier == PREDICTION_TIER


def test_a_membership_and_an_enrichment_are_never_reported_in_one_sentence(
    make_string_http: StringFactory,
) -> None:
    http, _ = make_string_http({ENRICHMENT_ROUTE: json_response(list(ALLOWED_ROWS))})
    result = string_enrichment(http, APP_IDS, now=now_is_fixed)
    assert MEMBERSHIP_VS_ENRICHMENT_NOTE in result.caveats
    assert ENRICHMENT_NOTE in result.caveats and FDR_NOTE in result.caveats
    assert result.licence.startswith("STRING data")
    assert result.commercial_use_ok is True
    assert result.retrieved_at == FIXED_NOW
    assert result.disclaimer == DISCLAIMER


def test_the_reactome_result_carries_its_release_licence_and_counts(
    make_analysis_http: AnalysisFactory,
) -> None:
    rows = [
        analysis_pathway(st_id=PLATELET_ST_ID, name=PLATELET_NAME, fdr=0.001),
        analysis_pathway(st_id="R-HSA-8862803", name=CDK5_NAME, fdr=0.02, in_disease=True),
    ]
    http, _ = make_analysis_http(
        reactome_routes(json_response(analysis_body(rows, pathways_found=125)))
    )
    result = reactome_overrepresentation(http, TEN_GENES, now=now_is_fixed)
    assert result.status == "ok"
    assert result.source_version == RELEASE
    assert result.terms_total == 125
    assert result.n_significant == 2
    assert result.licence.startswith("Reactome data")
    assert result.commercial_use_ok is True
    assert MEMBERSHIP_NOTE in result.caveats
    # The real pathway name with two banned verbs is reported, because it is quoted and attributed.
    assert any(CDK5_NAME in statement for statement in result.statements)
    assert {term.category for term in result.terms} == {"Reactome pathway"}


def test_a_non_human_row_is_dropped_rather_than_reported(
    make_analysis_http: AnalysisFactory, make_string_http: StringFactory
) -> None:
    http, _ = make_analysis_http(
        reactome_routes(
            json_response(analysis_body([analysis_pathway(tax_id="10090")], pathways_found=1))
        )
    )
    assert reactome_overrepresentation(http, TEN_GENES, now=now_is_fixed).terms == []
    string_http, _ = make_string_http(
        {ENRICHMENT_ROUTE: json_response([enrichment_row(taxon=10090)])}
    )
    assert string_enrichment(string_http, APP_IDS, now=now_is_fixed).terms == []


def test_a_row_whose_statistic_is_not_a_probability_is_dropped(make_string_http: StringFactory) -> None:
    """A value outside [0, 1] means the field is not the one we think it is: drop it, never repair it."""
    rows = [
        enrichment_row(category="Process", term="GO:BAD", fdr=12.0),
        enrichment_row(category="Process", term="GO:GOOD", fdr=0.01),
    ]
    http, _ = make_string_http({ENRICHMENT_ROUTE: json_response(rows)})
    result = string_enrichment(http, APP_IDS, now=now_is_fixed)
    assert [term.term_id for term in result.terms] == ["GO:GOOD"]


def test_the_warnings_reactome_sends_are_quoted_not_paraphrased(
    make_analysis_http: AnalysisFactory,
) -> None:
    http, _ = make_analysis_http(
        reactome_routes(
            json_response(analysis_body(warnings=("Missing header. Using a default one.",)))
        )
    )
    result = reactome_overrepresentation(http, TEN_GENES, now=now_is_fixed)
    assert any('"Missing header. Using a default one."' in caveat for caveat in result.caveats)


def test_the_posted_body_carries_an_explicit_header_and_the_genes(
    make_analysis_http: AnalysisFactory,
) -> None:
    http, router = make_analysis_http(reactome_routes())
    reactome_overrepresentation(http, TEN_GENES, now=now_is_fixed)
    (post,) = [request for request in router.requests if request.method == "POST"]
    lines = post.content.decode("utf-8").splitlines()
    assert lines[0] == en.ANALYSIS_HEADER  # so no identifier can ever be eaten as a header
    assert lines[1:] == list(TEN_GENES)
    assert post.headers["content-type"] == "text/plain"


def test_the_analysis_post_is_not_cached(make_analysis_http: AnalysisFactory, tmp_path: Any) -> None:
    """Its answer carries a token that expires; serving a stale token as fresh provenance would point a
    reader at an analysis they cannot open."""
    from bioagents.genomics.cache import HttpCache

    cache = HttpCache(tmp_path / "cache")
    router = Router(reactome_routes(json_response(analysis_body())))
    http, _ = make_analysis_http(router, cache=cache)
    reactome_overrepresentation(http, TEN_GENES, now=now_is_fixed)
    reactome_overrepresentation(http, TEN_GENES, now=now_is_fixed)
    assert router.methods.count("POST") == 2


def test_the_wrong_client_type_is_refused_at_the_call(make_reactome_http: Any) -> None:
    """`post_text` only exists on the analysis subclass; a plain content-service client must not get here
    and be discovered as a missing attribute deep inside the call."""
    http, _ = make_reactome_http({VERSION_ROUTE: text_response(RELEASE)})
    with pytest.raises(TypeError, match="ReactomeAnalysisHTTPClient"):
        reactome_overrepresentation(http, TEN_GENES, now=now_is_fixed)
    with pytest.raises(TypeError, match="StringHTTPClient"):
        string_enrichment(http, APP_IDS, now=now_is_fixed)


def test_string_recognising_nothing_is_an_absence_not_a_result(make_string_http: StringFactory) -> None:
    http, _ = make_string_http(
        {ENRICHMENT_ROUTE: json_response([{"Error": "nothing found"}], status=404)}
    )
    result = string_enrichment(http, APP_IDS, now=now_is_fixed)
    assert result.status == "not_found"
    assert result.reasons and "recognises none of the submitted identifiers" in result.reasons[0]
    assert "not a result" in result.reasons[0]
