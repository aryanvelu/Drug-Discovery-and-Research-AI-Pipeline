"""Agent 17, calculation layer: power, effect sizes, RNA-seq power, plate layouts and controls (contract 19.1).

Every output is a `computational_prediction`. Power uses biological n only; a solved n is rounded up; a failed
solve raises instead of returning a number; every power result carries a sensitivity table. The agentic layer
(piece 9.4) is not here.
"""
from __future__ import annotations

from bioagents.design.controls import (
    ASSAYS,
    CONTROLS_VERSION,
    CURATION_NOTE,
    ControlsChecklist,
    controls_checklist,
)
from bioagents.design.effect_size import (
    EffectSizeChoice,
    EffectSizeConversion,
    EffectSizeError,
    EffectSizeSource,
    choose_effect_size,
    cohens_d_from_means,
    cohens_d_from_t,
    cohens_h,
    d_from_odds_ratio,
    reported_effect_size,
)
from bioagents.design.plate import PlateLayout, PlateLayoutError, plate_layout, usable_wells, well_name
from bioagents.design.power import (
    SENSITIVITY_MULTIPLIERS,
    PowerRequest,
    PowerResult,
    PowerSolveError,
    SensitivityRow,
    power_at,
    power_sample_size,
    sensitivity_table,
    solve_request,
)
from bioagents.design.rnaseq_power import (
    METHOD_LABEL,
    RnaSeqPowerError,
    RnaSeqPowerResult,
    rnaseq_sample_size,
)
from bioagents.design.tools import TOOL_VERSION, make_design_tools

__all__ = [
    "ASSAYS",
    "CONTROLS_VERSION",
    "CURATION_NOTE",
    "METHOD_LABEL",
    "SENSITIVITY_MULTIPLIERS",
    "TOOL_VERSION",
    "ControlsChecklist",
    "EffectSizeChoice",
    "EffectSizeConversion",
    "EffectSizeError",
    "EffectSizeSource",
    "PlateLayout",
    "PlateLayoutError",
    "PowerRequest",
    "PowerResult",
    "PowerSolveError",
    "RnaSeqPowerError",
    "RnaSeqPowerResult",
    "SensitivityRow",
    "choose_effect_size",
    "cohens_d_from_means",
    "cohens_d_from_t",
    "cohens_h",
    "controls_checklist",
    "d_from_odds_ratio",
    "make_design_tools",
    "plate_layout",
    "power_at",
    "power_sample_size",
    "reported_effect_size",
    "rnaseq_sample_size",
    "sensitivity_table",
    "solve_request",
    "usable_wells",
    "well_name",
]
