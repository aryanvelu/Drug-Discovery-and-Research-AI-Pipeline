"""Rendering a spec: what leaves this module must carry its caveats, and must be reproducible.

The assertions are about what a reader of the image can see, not about pixels:

* a spec with nothing to draw renders the "no data" panel, never a bare axis that reads as zero --
  and a spec whose source withdrew the result renders the panel even when it carries points;
* the caption (source and evidence tier) and the count of excluded rows are drawn under the axes, so
  an image that is pasted into a slide deck still says where the numbers came from;
* an excluded row's label never appears in a chart whose categories are drawn as text;
* the same spec renders byte-identical output, which is what makes any of the above testable at all.

SVG is the format asserted against because `svg.fonttype: none` keeps text as text, so the figure's
own words are in the bytes. PNG is checked for determinism and for being a PNG.

No file is written and no network is touched: both renderers return bytes.
"""
from __future__ import annotations

import threading

import pytest

from bioagents.viz import (
    ChartPoint,
    ChartSeries,
    ChartSpec,
    no_data_spec,
    render_png,
    render_svg,
    volcano_spec,
)
from bioagents.viz.data import MAX_NOTE_CHARS
from tests.viz.samples import (
    BUILDERS,
    EMPTY_CELL_TYPE,
    NO_FDR_TERM,
    SAMPLES,
    UNSCORED_COMPOUND,
    de_result,
    screen_report,
)

PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


def text_of(svg: bytes) -> str:
    """The SVG as text. With `svg.fonttype: none` every drawn string is in here verbatim."""
    return svg.decode("utf-8", errors="replace")


# ----------------------------------------------------------------------------- determinism


@pytest.mark.parametrize("name", sorted(BUILDERS))
def test_the_same_spec_renders_byte_identical_svg(name: str) -> None:
    """Without this, nothing else in this file could be asserted twice and believed once."""
    spec = SAMPLES[name].spec(name)
    assert render_svg(spec) == render_svg(spec)


@pytest.mark.parametrize("name", sorted(BUILDERS))
def test_the_same_spec_renders_byte_identical_png(name: str) -> None:
    spec = SAMPLES[name].spec(name)
    first = render_png(spec)
    assert first == render_png(spec)
    assert first.startswith(PNG_MAGIC)


def test_two_specs_built_from_the_same_data_render_identically() -> None:
    """Determinism of the whole path, not just of one object: build twice, render twice."""
    assert render_svg(volcano_spec(de_result())) == render_svg(volcano_spec(de_result()))


def test_an_empty_chart_renders_deterministically_too() -> None:
    spec = no_data_spec("bar", "Expression by cell type", "no cell-type row for APOE",
                        source="SEA-AD", tier="database")
    assert render_svg(spec) == render_svg(spec)
    assert render_png(spec) == render_png(spec)


def test_rendering_from_several_threads_gives_the_same_bytes_as_rendering_alone() -> None:
    """matplotlib's rcParams are process-global, so concurrent renders must still be reproducible."""
    spec = SAMPLES["volcano_spec"].spec("volcano_spec")
    expected = render_svg(spec)
    barrier = threading.Barrier(4)
    lock = threading.Lock()
    rendered: list[bytes] = []

    def draw() -> None:
        barrier.wait(timeout=30)
        drawn = render_svg(spec)
        with lock:
            rendered.append(drawn)

    threads = [threading.Thread(target=draw, name=f"render-{index}") for index in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=60)
        assert not thread.is_alive()
    assert rendered == [expected] * 4


# -------------------------------------------------------------------------- the "no data" panel


def test_a_spec_with_no_points_renders_the_no_data_panel() -> None:
    reason = "no cell-type row for APOE"
    svg = text_of(render_svg(no_data_spec("bar", "Expression by cell type", reason,
                                          source="SEA-AD", tier="database")))
    assert "No data to plot." in svg
    assert reason in svg
    assert "Evidence tier:" in svg


@pytest.mark.parametrize("name", sorted(BUILDERS))
def test_every_builders_empty_result_renders_the_panel_and_not_an_axis(name: str) -> None:
    spec = BUILDERS[name]({}, **SAMPLES[name].kwargs)
    assert spec.has_data is False
    svg = text_of(render_svg(spec))
    assert "No data to plot." in svg
    assert spec.empty_reason[:40] in svg


def test_a_spec_that_carries_points_but_states_an_empty_reason_still_renders_the_panel() -> None:
    """`empty_reason` means "this result was withdrawn", and it wins over whatever is in the series."""
    spec = ChartSpec(
        kind="bar", title="Withdrawn", caption="Source: a source. Evidence tier: database.",
        empty_reason="the source withdrew this result after publication",
        series=[ChartSeries(name="s", points=[ChartPoint(label="APOE", value=1.0)])],
    )
    svg = text_of(render_svg(spec))
    assert "No data to plot." in svg
    assert "withdrew this result" in svg


def test_a_populated_chart_does_not_claim_to_be_empty() -> None:
    """The accepted twin: the panel must not appear over a chart that has real data."""
    svg = text_of(render_svg(SAMPLES["volcano_spec"].spec("volcano_spec")))
    assert "No data to plot." not in svg


def test_a_screen_with_no_meaningful_ranking_renders_the_panel_and_a_meaningful_one_does_not() -> None:
    refused = text_of(render_svg(BUILDERS["docking_score_spec"](screen_report(meaningful=False))))
    drawn = text_of(render_svg(BUILDERS["docking_score_spec"](screen_report(meaningful=True))))
    assert "No data to plot." in refused
    assert "not meaningful" in refused
    assert "No data to plot." not in drawn


# -------------------------------------------------------------- the caveats travel with the image


@pytest.mark.parametrize("name", sorted(BUILDERS))
def test_every_rendered_chart_carries_its_source_and_evidence_tier(name: str) -> None:
    sample = SAMPLES[name]
    svg = text_of(render_svg(sample.spec(name)))
    assert "Source:" in svg
    assert "Evidence tier:" in svg
    assert sample.source_fragment in svg, f"{name} drew no sign of where its numbers came from"


@pytest.mark.parametrize("name", sorted(BUILDERS))
def test_a_chart_with_excluded_rows_says_how_many_and_why(name: str) -> None:
    spec = SAMPLES[name].spec(name)
    if not spec.excluded:
        # Only `trials_landscape_spec` lands here: a count row whose `n` is unreadable is dropped
        # silently (src/bioagents/viz/data.py:883-887) rather than excluded with a reason, so that
        # builder has no excluded rows to print. Reported, not worked around.
        pytest.skip(f"{name} records no excluded rows for an unusable row, so there is none to print")
    svg = text_of(render_svg(spec))
    assert f"{len(spec.excluded)} row(s) excluded and not plotted" in svg
    assert spec.excluded[0].reason[:30] in svg


def test_the_uncalibrated_sentence_reaches_the_image_and_a_calibrated_ranking_carries_none() -> None:
    from tests.viz.samples import target_ranking

    uncalibrated = text_of(render_svg(BUILDERS["target_evidence_spec"](target_ranking())))
    calibrated = text_of(render_svg(BUILDERS["target_evidence_spec"](
        target_ranking(weights_calibrated=True))))
    assert "UNCALIBRATED" in uncalibrated
    assert "UNCALIBRATED" not in calibrated


@pytest.mark.parametrize(
    ("name", "label"),
    [
        ("cell_type_expression_spec", EMPTY_CELL_TYPE),
        ("pathway_enrichment_spec", NO_FDR_TERM),
        ("docking_score_spec", UNSCORED_COMPOUND[:14]),
    ],
)
def test_an_excluded_rows_label_is_never_drawn_as_a_category(name: str, label: str) -> None:
    """These three kinds draw their categories as text, so a drawn row's label is in the bytes."""
    svg = text_of(render_svg(SAMPLES[name].spec(name)))
    assert label not in svg, f"{name} drew the label of a row it excluded"


@pytest.mark.parametrize(
    ("name", "label"),
    [
        ("cell_type_expression_spec", "Astrocyte"),
        ("pathway_enrichment_spec", "Amyloid fiber"),
        ("docking_score_spec", "BSYNRYMUTXBXSQ"),
    ],
)
def test_a_measured_rows_label_is_drawn(name: str, label: str) -> None:
    """The accepted twin for the check above: the rows that count are labelled in the image."""
    svg = text_of(render_svg(SAMPLES[name].spec(name)))
    assert label in svg


def test_a_dollar_sign_in_a_label_is_drawn_rather_than_parsed_as_mathtext() -> None:
    """Labels come from outside this codebase; a bare `$` would start mathtext and raise."""
    spec = ChartSpec(
        kind="bar", title="A $100 title", caption="Source: a source. Evidence tier: database.",
        series=[ChartSeries(name="cost", points=[ChartPoint(label="budget $1 per report", value=1.0)])],
    )
    svg = text_of(render_svg(spec))
    assert "No data to plot." not in svg
    assert "100" in svg


def test_a_very_long_caption_and_note_do_not_stop_a_render() -> None:
    spec = ChartSpec(
        kind="bar", title="T" * 300, caption="Source: " + "s" * 1_900,
        notes=["n" * MAX_NOTE_CHARS] * 6,
        series=[ChartSeries(name="s", points=[ChartPoint(label="APOE", value=1.0)])],
    )
    assert render_svg(spec).startswith(b"<?xml")
    assert render_png(spec).startswith(PNG_MAGIC)


# ------------------------------------------------------------------------------- the arguments


@pytest.mark.parametrize(
    "kwargs",
    [{"width_in": 0}, {"width_in": -1.0}, {"height_in": 0}, {"height_in": -2.0}, {"dpi": 0}, {"dpi": -100}],
    ids=["w0", "w-", "h0", "h-", "dpi0", "dpi-"],
)
def test_a_non_positive_size_is_refused(kwargs: dict[str, float]) -> None:
    spec = SAMPLES["volcano_spec"].spec("volcano_spec")
    with pytest.raises(ValueError):
        render_svg(spec, **kwargs)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        render_png(spec, **kwargs)  # type: ignore[arg-type]


def test_a_larger_figure_still_renders_deterministically() -> None:
    spec = SAMPLES["volcano_spec"].spec("volcano_spec")
    big = render_png(spec, width_in=10.0, height_in=7.0, dpi=120)
    assert big == render_png(spec, width_in=10.0, height_in=7.0, dpi=120)
    assert big != render_png(spec), "the size really is used"
