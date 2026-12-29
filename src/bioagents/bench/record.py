"""The structured record one profiled run produces (ticket T1).

A `RunProfile` is the whole measurement of a single agent run: when it started, how long it took in
wall-clock milliseconds, every model call with its token counts and estimated cost, every HTTP request
(host, method, status and duration only), every database operation, and the wall time accumulated per
named phase.

Three properties of these records matter more than their contents:

* **They only hold what is safe to keep.** An `HTTPRecord` carries the request's *host*, never the full
  URL, never a query string, never a header and never a body. The hosts this project talks to put API
  keys and contact addresses in the query string (`bioagents.genomics.cache` has a logging filter for
  exactly that reason), so a profile that stored URLs would be a second copy of every key.
* **They round-trip through JSON.** `RunProfile.to_json()` writes the stored fields and
  `RunProfile.from_json()` reads them back; the summary numbers are recomputed from the fields, never
  stored, so a profile read back from disk can never disagree with itself.
* **Summaries are derived, not asserted.** Every total, ratio and per-host breakdown below is a plain
  `@property` over the recorded calls. Nothing can set `total_cost_usd` to a number the individual
  calls do not add up to.

Durations are floats in milliseconds, because a fast cache read is a fraction of a millisecond and
rounding it to an integer would make a cached run look free rather than fast.
"""
from __future__ import annotations

import json
from datetime import UTC, datetime
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


def utcnow() -> datetime:
    """Return the current time as a timezone-aware UTC datetime."""
    return datetime.now(UTC)


class PhaseTiming(BaseModel):
    """Wall time accumulated under one phase name, and how many times that phase ran."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1)
    wall_ms: float = Field(ge=0.0)
    count: int = Field(ge=0)


class LLMCallRecord(BaseModel):
    """One model call: which model answered, what it cost in tokens and time, and how it stopped.

    `stop_reason` is the provider's own stop reason, or `"error"` when the call raised instead of
    answering (a failed call still consumed wall time, so it is recorded). `cost_usd` is None when the
    model has no price in the price table, which is the same "unknown, not free" convention
    `bioagents.orchestrator.models.call_cost_usd` uses, and also when the call raised: a failure
    reports no token usage, so what it was billed cannot be known here. Either way one unknown call
    makes `RunProfile.total_cost_usd` unknown, which is the point -- a run that errored halfway is not
    evidence that the change made things cheaper.
    """

    model_config = ConfigDict(extra="forbid")

    model: str
    input_tokens: int = Field(default=0, ge=0)
    output_tokens: int = Field(default=0, ge=0)
    cache_read_tokens: int = Field(default=0, ge=0)
    cache_write_tokens: int = Field(default=0, ge=0)
    duration_ms: float = Field(default=0.0, ge=0.0)
    stop_reason: str = ""
    # ge=0 for the same reason every token count has it: a spend must never be able to read as a
    # refund and quietly cancel out a real cost in total_cost_usd. None still means "unknown", which
    # is not the same as zero and must never be read as free.
    cost_usd: float | None = Field(default=None, ge=0)


class HTTPRecord(BaseModel):
    """One outbound HTTP request, reduced to what is safe to keep: host, method, status, duration.

    `status` is None when the request raised (timeout, connection error) instead of returning a
    response. `cache_hit` is True only when the request was answered from a cache; a request that
    reaches a transport at all is normally a miss, so the flag is set by whatever layer knows better
    (a caching transport that marks the response, or a disk cache calling `Profiler.record_http`).
    """

    model_config = ConfigDict(extra="forbid")

    host: str
    method: str
    status: int | None = None
    duration_ms: float = Field(default=0.0, ge=0.0)
    cache_hit: bool = False


class DBRecord(BaseModel):
    """One database operation: a caller-chosen operation name and how long it took."""

    model_config = ConfigDict(extra="forbid")

    operation: str
    duration_ms: float = Field(default=0.0, ge=0.0)


class RunProfile(BaseModel):
    """Everything measured about one run, plus the summary numbers derived from it.

    `agent` is the agent or entry point that ran (`"targets"`, `"report"`, ...) and `label` is the
    variant being measured, which is what makes two profiles comparable: `"baseline"` against
    `"cached-prefix"`, for instance. `steps` is the number of model calls, matching the meaning of
    `AgentResult.steps` elsewhere in the project.
    """

    model_config = ConfigDict(extra="forbid")

    agent: str
    label: str = ""
    started_at: datetime = Field(default_factory=utcnow)
    wall_ms: float = Field(default=0.0, ge=0.0)
    llm_calls: list[LLMCallRecord] = Field(default_factory=list)
    http: list[HTTPRecord] = Field(default_factory=list)
    db: list[DBRecord] = Field(default_factory=list)
    phases: list[PhaseTiming] = Field(default_factory=list)
    steps: int = Field(default=0, ge=0)

    # -- model usage ------------------------------------------------------------------

    @property
    def total_cost_usd(self) -> float | None:
        """Estimated USD for every model call, or None when any call's model has no price.

        None means "unknown", never "nothing": a run whose cost cannot be estimated must not be
        reported as cheaper than one whose cost can. This is the rule `estimate_cost` follows.
        """
        total = 0.0
        for call in self.llm_calls:
            if call.cost_usd is None:
                return None
            total += call.cost_usd
        return total

    @property
    def total_input_tokens(self) -> int:
        """Uncached input tokens over every model call."""
        return sum(call.input_tokens for call in self.llm_calls)

    @property
    def total_output_tokens(self) -> int:
        """Output tokens over every model call."""
        return sum(call.output_tokens for call in self.llm_calls)

    @property
    def cache_read_tokens(self) -> int:
        """Prompt tokens served from the provider's prompt cache."""
        return sum(call.cache_read_tokens for call in self.llm_calls)

    @property
    def cache_write_tokens(self) -> int:
        """Prompt tokens written into the provider's prompt cache."""
        return sum(call.cache_write_tokens for call in self.llm_calls)

    @property
    def cache_hit_ratio(self) -> float:
        """Share of prompt tokens read from cache: read / (read + uncached input); 0.0 when neither."""
        denominator = self.cache_read_tokens + self.total_input_tokens
        if denominator <= 0:
            return 0.0
        return self.cache_read_tokens / denominator

    @property
    def llm_wall_ms(self) -> float:
        """Wall time spent inside model calls."""
        return sum(call.duration_ms for call in self.llm_calls)

    # -- HTTP and database ------------------------------------------------------------

    @property
    def http_wall_ms(self) -> float:
        """Wall time spent inside HTTP requests."""
        return sum(item.duration_ms for item in self.http)

    @property
    def db_wall_ms(self) -> float:
        """Wall time spent inside database operations."""
        return sum(item.duration_ms for item in self.db)

    @property
    def http_by_host(self) -> dict[str, tuple[int, float]]:
        """Per host: how many requests went to it and how many milliseconds they took in total."""
        by_host: dict[str, tuple[int, float]] = {}
        for item in self.http:
            count, total_ms = by_host.get(item.host, (0, 0.0))
            by_host[item.host] = (count + 1, total_ms + item.duration_ms)
        return by_host

    @property
    def http_cache_hit_ratio(self) -> float:
        """Share of recorded HTTP requests that a cache answered; 0.0 when there were no requests."""
        if not self.http:
            return 0.0
        return sum(1 for item in self.http if item.cache_hit) / len(self.http)

    # -- summary and serialisation ----------------------------------------------------

    def metrics(self) -> dict[str, float | int | None]:
        """The comparable numbers of this run, as a flat name -> value mapping.

        Only scalars appear here, so two runs can be compared metric by metric. `http_by_host` is a
        breakdown rather than a metric and is shown by `report.format_profile` instead.
        """
        return {
            "wall_ms": self.wall_ms,
            "steps": self.steps,
            "llm_call_count": len(self.llm_calls),
            "llm_wall_ms": self.llm_wall_ms,
            "total_input_tokens": self.total_input_tokens,
            "total_output_tokens": self.total_output_tokens,
            "cache_read_tokens": self.cache_read_tokens,
            "cache_write_tokens": self.cache_write_tokens,
            "cache_hit_ratio": self.cache_hit_ratio,
            "total_cost_usd": self.total_cost_usd,
            "http_request_count": len(self.http),
            "http_wall_ms": self.http_wall_ms,
            "http_cache_hit_ratio": self.http_cache_hit_ratio,
            "db_operation_count": len(self.db),
            "db_wall_ms": self.db_wall_ms,
        }

    def to_dict(self) -> dict[str, Any]:
        """The stored fields as JSON-ready plain data (datetimes become ISO-8601 strings)."""
        return self.model_dump(mode="json")

    def to_json(self, *, indent: int | None = 2) -> str:
        """The stored fields as a JSON string; `from_json` reads exactly this back."""
        return json.dumps(self.to_dict(), indent=indent, sort_keys=True)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> RunProfile:
        """Rebuild a profile from `to_dict` output."""
        return cls.model_validate(data)

    @classmethod
    def from_json(cls, text: str) -> RunProfile:
        """Rebuild a profile from `to_json` output."""
        return cls.model_validate(json.loads(text))
