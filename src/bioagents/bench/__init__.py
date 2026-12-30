"""Benchmarking and profiling harness: measures a run without changing it (ticket T1).

Typical use, which touches no agent code:

    profiler = Profiler("targets", "baseline")
    with use_profiler(profiler):
        client = ProfilingLLMClient(claude_client, profiler, settings.model_prices_usd_per_mtok)
        with profiler.phase("retrieval"):
            ...
    profile = profiler.snapshot()
    print(format_profile(profile))
    print(format_table(compare(baseline_profile, profile)))
"""
from __future__ import annotations

from .profile import (
    Profiler,
    ProfilingLLMClient,
    ProfilingTransport,
    current_profiler,
    profiling_transport,
    use_profiler,
)
from .record import DBRecord, HTTPRecord, LLMCallRecord, PhaseTiming, RunProfile
from .report import compare, format_profile, format_table

__all__ = [
    "DBRecord",
    "HTTPRecord",
    "LLMCallRecord",
    "PhaseTiming",
    "Profiler",
    "ProfilingLLMClient",
    "ProfilingTransport",
    "RunProfile",
    "compare",
    "current_profiler",
    "format_profile",
    "format_table",
    "profiling_transport",
    "use_profiler",
]
