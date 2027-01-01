"""Build the web UI's demo-mode fixtures from this repo's own test samples (ticket T26).

The Vercel deployment of `web/` is a **$0 demo**: no Postgres, no local embedding model, no Anthropic
spend. For it to be worth showing, it has to serve something real, and the one thing that can be made
real with no backend at all is the chart layer -- `src/bioagents/viz/` turns an agent's numbers into a
`ChartSpec` with pure functions, no network, no database and no model call.

So this script calls the **actual** chart builders over the **actual** sample payloads in
`tests/viz/samples.py` and writes the resulting specs, wrapped in the API's own envelope shape, to
`web/demo/*.json`. Nothing is hand-written: every coordinate, every caption, every excluded row and
every reason comes out of `bioagents.viz`.

**What these fixtures are, stated once here and again in the UI itself.** They are *sample outputs*:
fixture-derived examples of the real pipeline's output shape. They are **not** recordings of live
agent runs. No agent ran to produce them, no model was called, and the numbers in them are the
numbers `tests/viz/samples.py` uses to test the builders. The notice this module writes into every
file says exactly that, and `web/lib/demo.ts` repeats it on every page of the demo. A portfolio piece
that overstates what it is, is worse than one that is modest and exact.

Three consequences of generating rather than writing them:

* **The honesty invariants come along for free.** A row the builders put in `ChartSpec.excluded` --
  a gene whose FDR DESeq2 withheld, a cell type with no measurement, a screen whose redock control
  did not pass -- is excluded in the shipped fixture too, with its reason. `web/tests/demo-mode.test.ts`
  re-checks that in the committed JSON, in both directions.
* **`usage` is null, not zero.** No model was called, so there is no token count and no cost. Zeros
  would claim the run was free; null is what the UI already renders as "no cost reported".
* **The agent list is the real one.** `agents.json` is built from `bioagents.api.schemas`'
  `REQUEST_MODELS` and `AGENT_DESCRIPTIONS`, so the demo's forms are generated from the same JSON
  schemas a live deployment would publish, and no agent name is hand-typed into the UI.

Run it from the repository root:

    PYTHONPATH=src:. python -m bioagents.bench.demo_fixtures

`tests/` has to be importable, which is why `.` is on the path: the samples are test data on purpose
(they are what the builders are tested against), and copying them into `src/` would create a second
copy to keep in step. The script imports nothing from `tests/` at module import time, so neither the
API nor any agent gains a dependency on the test tree.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from bioagents.viz import ChartSpec

#: Repeated in every generated file and, in the same words, on every page of the demo UI.
#: `web/lib/demo.ts` holds the copy a visitor reads; this is the copy a reader of the JSON sees.
NOTICE: str = (
    "Sample output. These are fixture-derived examples of the real pipeline's output shape, not "
    "results of a live run. They were produced by calling this repository's own chart builders "
    "(src/bioagents/viz/) over its own test sample data (tests/viz/samples.py). No agent ran, no "
    "model was called and no database was read."
)

#: How to regenerate, written into the files so nobody has to guess.
COMMAND: str = "PYTHONPATH=src:. python -m bioagents.bench.demo_fixtures"

#: Where the samples come from, named in the files for the same reason.
PROVENANCE: str = "tests/viz/samples.py + src/bioagents/viz builders; no network, no database, no model call"


def _api_version() -> str:
    """The envelope version a live deployment stamps, read from the API rather than retyped."""
    from bioagents.api.schemas import API_VERSION

    return str(API_VERSION)


# --------------------------------------------------------------------------------- the agent list


def build_agents() -> list[dict[str, Any]]:
    """`GET /v1/agents`'s `result.agents`, built from the API's own request models.

    `available` is true for every agent here and `unavailable_reason` is null, which is the one place
    this fixture differs from a live listing: availability depends on a deployment's configuration
    (an NCBI contact address, a Vina binary) and there is no deployment behind a demo. The forms the
    UI builds are the real ones, generated from the same `model_json_schema()` a live API publishes.
    """
    from bioagents.api.schemas import AGENT_DESCRIPTIONS, REQUEST_MODELS

    agents: list[dict[str, Any]] = []
    for name, model in REQUEST_MODELS.items():
        agents.append(
            {
                "name": name,
                "description": AGENT_DESCRIPTIONS[name],
                "path": f"/v1/agents/{name}/run",
                "input_schema": model.model_json_schema(),
                "available": True,
                "unavailable_reason": None,
            }
        )
    return agents


# ------------------------------------------------------------------------------------- one run


def _claim(statement: str, *, tier: str, source: str, refs: Sequence[int] = (1,)) -> dict[str, Any]:
    """One verified claim, cited to the sample's own source record rather than to a publication.

    The citation is `kind: "record"` -- a database-record citation -- because that is what these
    numbers actually are: rows in this repository's test fixtures, traceable to a named source. A
    quote citation would have to quote a paper, and inventing one would be fabricating a citation.
    """
    return {
        "statement": statement,
        "ref_numbers": list(refs),
        "evidence_tier": tier,
        "citations": [
            {
                "kind": "record",
                "source_ref": source,
                "claim_text": statement,
                "evidence_tier": tier,
            }
        ],
    }


def _dropped(reason: str) -> dict[str, Any]:
    """The sample's one dropped claim.

    Every demo run carries one, because dropped claims are not an error log in this platform -- they
    are a result, and the UI shows them in full under the kept claims. A demo with none would hide
    the most characteristic thing the pipeline does.
    """
    return {
        "claim": {
            "statement": (
                "An example of a claim the pipeline discarded; it is part of the sample, not a finding."
            ),
            "ref_numbers": [],
            "evidence_tier": "literature",
        },
        "reason": reason,
    }


def _reference(number: int, text: str) -> dict[str, Any]:
    """A numbered reference with no DOI and no URL asserted.

    These samples cite data sources, not papers. A formatted reference string is never parsed into a
    DOI anywhere in this project, and a DOI invented for a demo would be a fabricated citation, so
    the record says what it is and links to nothing.
    """
    return {"number": number, "text": text, "url": None, "doi": None}


def _envelope(
    *,
    run_id: str,
    agent: str,
    status: str,
    result: Mapping[str, Any],
    api_version: str,
) -> dict[str, Any]:
    """One `RunEnvelope`, in the shape `src/bioagents/api/schemas.py` defines.

    `usage` is null on purpose: no model was called, so there are no tokens and no cost. The UI
    already renders a null usage as "this run reported no cost", which is true here; zeros would say
    the run was free, which is a different and false statement.
    """
    return {
        "api_version": api_version,
        "status": status,
        "result": {"agent": agent, "sample_output": NOTICE, **result},
        "usage": None,
        "run_id": run_id,
    }


# ------------------------------------------------------------------------------- the demo runs


def _spec(builder: Callable[..., ChartSpec], payload: Any, **kwargs: Any) -> dict[str, Any]:
    """Call one real builder and return its spec as the JSON the UI reads."""
    return builder(payload, **kwargs).model_dump(mode="json")


def build_runs(api_version: str) -> dict[str, dict[str, Any]]:
    """One recorded-shape run per chart builder, keyed by the run id its permalink uses.

    The six builders are enumerated from `tests.viz.samples.BUILDERS` rather than listed, so a
    seventh builder added later shows up as a missing entry here instead of silently going undemoed:
    `_check_every_builder_is_demoed` raises if one has no run.
    """
    from tests.viz import samples as s

    runs: dict[str, dict[str, Any]] = {}

    # --- agent 5, differential expression: a volcano plot -------------------------------------
    volcano = _spec(s.viz.volcano_spec, s.de_result())
    runs["demo-genomics-volcano"] = _envelope(
        run_id="demo-genomics-volcano",
        agent="genomics",
        status="ok",
        api_version=api_version,
        result={
            "question": "Is APOE differentially expressed in Alzheimer's disease in GSE5281?",
            "differential_expression": s.de_result(),
            "charts": [volcano],
            "claims": [
                _claim(
                    "In this sample result, APOE has a log2 fold change of 1.42 at an FDR of 1.1e-05 "
                    "in the Alzheimer disease vs control contrast of GSE5281.",
                    tier="computational_prediction",
                    source="GSE5281 (DESeq2), tests/viz/samples.py",
                ),
                _claim(
                    "In the same sample result TREM2 is not significant: log2 fold change 0.18, FDR "
                    "0.62, above the alpha of 0.05 the result declares.",
                    tier="computational_prediction",
                    source="GSE5281 (DESeq2), tests/viz/samples.py",
                ),
            ],
            "dropped_claims": [
                _dropped(
                    "The gene whose FDR DESeq2 withheld was excluded from the plot, so no claim about "
                    "its significance can be made: an unmeasured value is not a non-significant one."
                )
            ],
            "references": [
                _reference(
                    1,
                    "GSE5281 differential-expression sample (method DESeq2, alpha 0.05), as held in "
                    "tests/viz/samples.py. A test fixture, not a publication: no DOI is asserted.",
                )
            ],
        },
    )

    # --- agent 9, single cell: a bar per author cell type --------------------------------------
    celltype = _spec(s.viz.cell_type_expression_spec, s.cell_type_result(), gene="APOE")
    runs["demo-singlecell-celltypes"] = _envelope(
        run_id="demo-singlecell-celltypes",
        agent="singlecell",
        status="ok",
        api_version=api_version,
        result={
            "question": "Which cell types express APOE in the middle temporal gyrus?",
            "results": [s.cell_type_result()],
            "charts": [celltype],
            "claims": [
                _claim(
                    "In this sample result APOE's mean log-normalised expression is 2.5 in astrocytes "
                    "across 4 donors and 1.1 in microglia from a single donor.",
                    tier="database",
                    source="SEA-AD-MTG-v1, tests/viz/samples.py",
                ),
                _claim(
                    "The microglia bar carries no error bar, because one donor supports no spread; "
                    "the chart says so rather than drawing a fabricated one.",
                    tier="database",
                    source="SEA-AD-MTG-v1, tests/viz/samples.py",
                ),
            ],
            "dropped_claims": [
                _dropped(
                    "The cell type with no measured expression carries no number, so a claim about its "
                    "level has nothing to cite."
                )
            ],
            "references": [
                _reference(
                    1,
                    "SEA-AD middle temporal gyrus sample rows (CC BY 4.0, non-commercial use only), as "
                    "held in tests/viz/samples.py. A test fixture, not a publication.",
                )
            ],
        },
    )

    # --- agent 10, docking: a horizontal bar per compound --------------------------------------
    docking = _spec(s.viz.docking_score_spec, s.docking_report())
    runs["demo-dock-scores"] = _envelope(
        run_id="demo-dock-scores",
        agent="dock",
        status="ok",
        api_version=api_version,
        result={
            "question": "How do two reference compounds score against receptor 7XYZ?",
            "docking": s.docking_report(),
            "charts": [docking],
            "claims": [
                _claim(
                    "In this sample result AutoDock Vina 1.2.5 scores the first compound at "
                    "-9.2 kcal/mol and the second at -7.4 kcal/mol against receptor 7XYZ.",
                    tier="computational_prediction",
                    source="AutoDock Vina 1.2.5 on 7XYZ, tests/viz/samples.py",
                ),
                _claim(
                    "A Vina score is a scoring-function estimate and is consistent with, not evidence "
                    "of, a measured binding affinity.",
                    tier="computational_prediction",
                    source="AutoDock Vina 1.2.5 on 7XYZ, tests/viz/samples.py",
                ),
            ],
            "dropped_claims": [
                _dropped(
                    "The compound the engine returned no score for cannot be ranked, so it is listed "
                    "beside the chart rather than drawn at the bottom of it."
                )
            ],
            "references": [
                _reference(
                    1,
                    "Docking sample scores (AutoDock Vina 1.2.5, receptor 7XYZ) as held in "
                    "tests/viz/samples.py. A test fixture, not a publication.",
                )
            ],
        },
    )

    # --- agent 12, target prioritisation: a stacked bar per target -----------------------------
    targets = _spec(s.viz.target_evidence_spec, s.target_ranking())
    runs["demo-targets-evidence"] = _envelope(
        run_id="demo-targets-evidence",
        agent="targets",
        status="ok",
        api_version=api_version,
        result={
            "question": "How does the evidence behind APP and APOE break down for Alzheimer disease?",
            "ranking": s.target_ranking(),
            "charts": [targets],
            "claims": [
                _claim(
                    "In this sample ranking APP scores 0.42, of which 0.28 comes from genetic "
                    "association and 0.14 from text-mined literature.",
                    tier="computational_prediction",
                    source="Open Targets 26.09 sample, tests/viz/samples.py",
                ),
                _claim(
                    "The weights behind this ordering are UNCALIBRATED placeholders, so the order of "
                    "targets is not a validated priority list. The caption says so on the chart.",
                    tier="computational_prediction",
                    source="Open Targets 26.09 sample, tests/viz/samples.py",
                ),
            ],
            "dropped_claims": [
                _dropped(
                    "The datatype Open Targets lists no evidence for contributes no segment, so it "
                    "supports no claim either way."
                )
            ],
            "references": [
                _reference(
                    1,
                    "Open Targets release 26.09 ranking sample for MONDO_0004975, as held in "
                    "tests/viz/samples.py. A test fixture, not a publication.",
                )
            ],
        },
    )

    # --- agent 13, pathways: a dot plot of over-represented terms ------------------------------
    pathways = _spec(s.viz.pathway_enrichment_spec, s.enrichment())
    runs["demo-pathways-enrichment"] = _envelope(
        run_id="demo-pathways-enrichment",
        agent="pathways",
        status="ok",
        api_version=api_version,
        result={
            "question": "Which Reactome pathways are over-represented in this gene list?",
            "enrichment": s.enrichment(),
            "charts": [pathways],
            "claims": [
                _claim(
                    "In this sample enrichment, amyloid fiber formation covers 5 of its 20 genes at an "
                    "FDR of 0.0012, below the result's own threshold of 0.05.",
                    tier="database",
                    source="Reactome 91 sample, tests/viz/samples.py",
                ),
                _claim(
                    "Haemostasis is above the threshold at an FDR of 0.31 and is drawn in its own "
                    "series with its own marker, not dropped from the plot.",
                    tier="database",
                    source="Reactome 91 sample, tests/viz/samples.py",
                ),
            ],
            "dropped_claims": [
                _dropped(
                    "A term with no FDR and a term with no gene counts cannot be placed on either axis, "
                    "so neither supports a claim about enrichment."
                )
            ],
            "references": [
                _reference(
                    1,
                    "Reactome release 91 enrichment sample (Reactome is CC BY 4.0), as held in "
                    "tests/viz/samples.py. A test fixture, not a publication.",
                )
            ],
        },
    )

    # --- agent 14, trials: counts by phase and by status ---------------------------------------
    by_phase = _spec(s.viz.trials_landscape_spec, s.landscape(), by="phase")
    by_status = _spec(s.viz.trials_landscape_spec, s.landscape(), by="status")
    runs["demo-trials-landscape"] = _envelope(
        run_id="demo-trials-landscape",
        agent="trials",
        status="ok",
        api_version=api_version,
        result={
            "question": "What does the registry landscape look like for this condition?",
            "landscape": s.landscape(),
            "charts": [by_phase, by_status],
            "claims": [
                _claim(
                    "In this sample landscape 10 registry records declare phase 2 and 4 declare "
                    "phase 3, out of 42 records read from a registry total of 57.",
                    tier="database",
                    source="ClinicalTrials.gov API 2.0.0 sample, tests/viz/samples.py",
                ),
                _claim(
                    "These are registry records, not results: a record may declare more than one "
                    "phase, which is why the phase counts need not sum to the record count.",
                    tier="database",
                    source="ClinicalTrials.gov API 2.0.0 sample, tests/viz/samples.py",
                ),
            ],
            "dropped_claims": [
                _dropped(
                    "One phase row carried an unreadable count, so it is excluded with that reason "
                    "rather than plotted as a zero."
                )
            ],
            "references": [
                _reference(
                    1,
                    "ClinicalTrials.gov landscape sample (API 2.0.0, data timestamp 2026-11-06), as "
                    "held in tests/viz/samples.py. A test fixture, not a publication.",
                )
            ],
        },
    )

    _check_every_builder_is_demoed(runs)
    return runs


def _check_every_builder_is_demoed(runs: Mapping[str, Mapping[str, Any]]) -> None:
    """Fail loudly when a chart builder has no demo run, rather than quietly shipping five of six.

    The builders are read off `bioagents.viz.__all__` by `tests.viz.samples`, so this is an
    enumeration and not a second hand-written list: the lesson of CLAUDE.md is that a green run over a
    hand-written list says nothing about what the list forgot. The match is by title, since a spec
    does not record which function made it.
    """
    from tests.viz import samples as s

    titles: set[str] = set()
    for envelope in runs.values():
        result = envelope.get("result", {})
        charts = result.get("charts", []) if isinstance(result, Mapping) else []
        for chart in charts:
            if isinstance(chart, Mapping):
                titles.add(str(chart.get("title", "")))

    missing: list[str] = []
    for name, sample in s.SAMPLES.items():
        expected = sample.spec(name).title
        if expected not in titles:
            missing.append(f"{name} (expected a chart titled {expected!r})")
    if missing:
        raise SystemExit(
            "every chart builder needs a demo run, and these have none: "
            + "; ".join(sorted(missing))
            + ". Add one to build_runs() in this file."
        )


# --------------------------------------------------------------------------- employer-facing labels

#: `tests/viz/samples.py` names its excluded rows with deliberately unnatural strings -- `FDRWITHHELD`,
#: `ZZ nothing measured` -- and its own comment says why: they are "short and distinctive, so [they] can
#: also be looked for in rendered SVG text". They are **leak sentinels**: the honesty tests search for
#: them in rendered output to prove an excluded row never reached a series. Renaming them at the source
#: would buy prettier demo pages by blunting the test that protects the invariant, so they stay.
#:
#: They do, however, reach the page. Two of them render as visible body text in the demo's excluded-rows
#: list, which is the part of the demo most worth showing -- the pipeline declining to plot what it could
#: not measure, and saying why. The behaviour is right; only the wording is wrong. So the sentinels are
#: swapped for readable equivalents **here, on the way out**, and nowhere else.
#:
#: Each replacement must describe the same thing the sentinel described. This map may make a label
#: readable; it may not make an excluded row look measured, or a withheld number look reported.
DISPLAY_NAMES: dict[str, str] = {
    "ZZZZZZZZZZZZZZ-UHFFFAOYSA-N": "Sample compound, not scored",
    "ZZ term with no counts": "Pathway term with no gene counts",
    "ZZ term with no FDR": "Pathway term with no FDR",
    "ZZ unreadable count": "Trial phase with an unreadable count",
    "ZZ nothing measured": "Cell type with no measurements",
    "FDRWITHHELD": "Sample gene B",
    "ABSENTGENE": "Sample gene C",
}

#: Sample constants that are shown to the reader unchanged, each with the reason it is not a sentinel.
#: An exemption list is a place defects hide, so this one is short, explicit and checked: every
#: upper-case string constant in `tests.viz.samples` must appear either here or in `DISPLAY_NAMES`.
LITERAL_SAMPLE_LABELS: dict[str, str] = {
    "ASPIRIN_INCHIKEY": "a real InChIKey for a real compound; it is an identifier, not a placeholder",
    "DONEPEZIL_INCHIKEY": "likewise -- donepezil is a real CNS drug and the key is its real one",
}


def _check_every_sample_label_is_classified() -> None:
    """Fail when `samples.py` grows a label this module has never been told about.

    Enumerated from the module rather than hand-listed, for the reason CLAUDE.md gives: a green run
    over a hand-written list says nothing about what the list forgot. A new sentinel added to
    `samples.py` must be either renamed for display or explicitly declared literal -- it cannot
    default into the demo unnoticed.
    """
    from tests.viz import samples as s

    unclassified: list[str] = []
    for name in dir(s):
        if not name.isupper():
            continue
        value = getattr(s, name)
        if not isinstance(value, str):
            continue
        if value in DISPLAY_NAMES or name in LITERAL_SAMPLE_LABELS:
            continue
        unclassified.append(f"{name} = {value!r}")
    if unclassified:
        raise SystemExit(
            "tests/viz/samples.py has label constants this module does not classify: "
            + "; ".join(sorted(unclassified))
            + ". Add each to DISPLAY_NAMES (if it is a sentinel that would read badly on the page) "
            "or to LITERAL_SAMPLE_LABELS (if it is a real identifier), in "
            "src/bioagents/bench/demo_fixtures.py."
        )


def _relabel(value: Any) -> Any:
    """Replace every sentinel with its readable form, everywhere in the structure.

    Substring replacement, not whole-string: the builders embed these labels in sentences, so the
    excluded-row reason reads "no FDR was reported for this term -- ZZ term with no FDR". Longest
    first, so no replacement can eat the prefix of another.
    """
    if isinstance(value, str):
        text = value
        for sentinel in sorted(DISPLAY_NAMES, key=len, reverse=True):
            if sentinel in text:
                text = text.replace(sentinel, DISPLAY_NAMES[sentinel])
        return text
    if isinstance(value, Mapping):
        return {key: _relabel(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_relabel(item) for item in value]
    return value


def _check_no_sentinel_survives(text: str, path: Path) -> None:
    """Refuse to ship a fixture that still contains a sentinel.

    Without this the map rots in silence: a builder starts emitting a label in a field `_relabel`
    does not reach, or a sentinel is spelled differently, and the demo quietly shows `ZZ ...` again.
    The check reads the serialised bytes, so it cannot be fooled by where in the structure the
    string sits.
    """
    found = sorted({sentinel for sentinel in DISPLAY_NAMES if sentinel in text})
    if found:
        raise SystemExit(
            f"{path} still contains test sentinels after relabelling: "
            + ", ".join(repr(sentinel) for sentinel in found)
            + ". _relabel() did not reach them -- fix the traversal, do not rename them in "
            "tests/viz/samples.py, where they are deliberate leak detectors."
        )


# ------------------------------------------------------------------------------------- writing


def _write(path: Path, payload: Mapping[str, Any]) -> int:
    """Write one fixture file, newline-terminated and stably ordered, and return its byte size."""
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(_relabel(payload), indent=2, sort_keys=False, ensure_ascii=False) + "\n"
    _check_no_sentinel_survives(text, path)
    path.write_text(text, encoding="utf-8")
    return len(text.encode("utf-8"))


def main(argv: Sequence[str] | None = None) -> int:
    """Write `agents.json` and `runs.json` into the output directory and report what was written."""
    parser = argparse.ArgumentParser(
        prog="python -m bioagents.bench.demo_fixtures",
        description="Generate the web UI's demo-mode fixtures from this repo's own chart builders.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("web/demo"),
        help="directory the JSON files are written to (default: web/demo)",
    )
    args = parser.parse_args(argv)

    _check_every_sample_label_is_classified()
    api_version = _api_version()
    agents = build_agents()
    runs = build_runs(api_version)

    header = {"notice": NOTICE, "generated_by": COMMAND, "generated_from": PROVENANCE}
    agents_bytes = _write(
        args.out / "agents.json",
        {**header, "api_version": api_version, "agents": agents},
    )
    runs_bytes = _write(args.out / "runs.json", {**header, "runs": runs})

    chart_count = sum(len(envelope["result"]["charts"]) for envelope in runs.values())
    print(f"wrote {args.out / 'agents.json'}: {len(agents)} agents, {agents_bytes} bytes")
    print(f"wrote {args.out / 'runs.json'}: {len(runs)} runs, {chart_count} charts, {runs_bytes} bytes")
    print("these are sample outputs built from test fixtures, not recordings of live agent runs")
    return 0


if __name__ == "__main__":  # pragma: no cover - exercised by running the script
    sys.exit(main())
