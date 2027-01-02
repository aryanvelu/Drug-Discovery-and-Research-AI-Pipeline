"""One command that runs any built agent: `python -m bioagents <agent> ...`.

Until now every agent was a Python function whose dependencies had to be wired by hand -- an LLM
client, a connection factory, an embedder, one or more rate-limited HTTP clients, a retrieval session,
a step logger and a cache directory, different for each agent. That is why the agents were testable
only through pytest or a hand-written harness. This module is the wiring, in one place, built from
`.env` through `Settings`.

What it does NOT do: it never changes what an agent decides. Every guard, refusal and citation check
lives in the agent and its tools. This is a front door, not a shortcut past them.

Since contract 18.42 it also records the run and hands findings to the curator: every agent run gets a
`runs` row (a UUID from `create_run`), its steps go to `run_steps` through a `PostgresSink` as well as to
`--log-file`, the row is always finished with the run's real status, and the findings agents 5-13 build
are passed to agent 4 (`curate`) inside a logged `guard:curate` step unless `--no-curate` is given. `ask`
does the same through the pipeline, which creates its own run and curates (12.6). If the database cannot
record the run, the agent still runs, and stderr says its steps are not stored and nothing is curated.
Since contract 18.43.4, a finding's gene that the gene table does not hold is first looked up in HGNC by
its HGNC id and, when HGNC verifies it, registered insert-only by the curator before curating.

Run `python -m bioagents --help` for the list, or `python -m bioagents <agent> --help` for one agent.
Every run keeps the step log (tool, inputs, duration, result -- project rule 6) and writes the same
steps as JSON lines to `--log-file` when asked.

Exit codes, so a scripted run can tell what happened: 0 when the agent answered (including an honest
"nothing relevant found"), 1 when the run did not deliver -- refused by a guard, outside the vetted
menu, out of steps, or failed -- 2 for a configuration or argument problem (and for `reembed` without
`--yes`, which reports what it would change and writes nothing), and 130 on Ctrl-C. The
classification lives in `_exit_code` below. The agent's status alone decides it: curation rejections
and a failed curation are printed, never fatal, and never turn a failed run into a success.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import logging
import os
import re
import sys
import uuid
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from bioagents.config import Settings, load_settings
from bioagents.http.pool import HttpClientPool

logger = logging.getLogger(__name__)

# Agents 1-14 and 17-19 all have an agentic layer and a subcommand here (17-19 since contract 19.14:
# `design`, `critique`, `report`). Agents 15 and 16 were cut on 2026-11-06
# (contract 18.36) -- their guard layers had no data layer and both data layers were blocked on
# owner-only approvals and accounts -- so there is no subcommand for either, and none is coming.
# `tools` is the one subcommand that needs neither the database nor an embedder: it calls a few tool
# layers directly against the live APIs, which is the cheapest way to see that a data source works.


@dataclass(frozen=True)
class Deps:
    """Everything an agent might need, built once and shared by the subcommands that use it.

    `http` is the process's HTTP client pool (ticket T8). When it is set, the `_*_http` helpers below
    build each source's client once and every subcommand and every agent-19 specialist shares it;
    when it is None they build a fresh client per call, which is what every caller did before the
    pool existed. `main` sets it for the length of one command.
    """

    settings: Settings
    cache_dir: Path
    work_dir: Path
    http: HttpClientPool | None = None


def _build_logger(run_id: str, log_file: str | None, conn_factory: Callable[[], Any] | None = None) -> tuple[Any, Any]:
    """A StepLogger on `run_id` writing to memory, to a JSONL file when one is named, and to Postgres when a
    connection factory is given; returns (logger, the PostgresSink or None) so the caller can close the sink.

    Each sink is written on its own and `StepLogger` swallows one sink's failure without skipping the others,
    so a database that drops out never takes `--log-file` down with it.
    """
    from bioagents.steplog import JsonlSink, MemorySink, PostgresSink, StepLogger

    sinks: list[Any] = [MemorySink()]
    if log_file:
        sinks.append(JsonlSink(Path(log_file)))
    postgres = PostgresSink(conn_factory) if conn_factory is not None else None
    if postgres is not None:
        sinks.append(postgres)
    return StepLogger(run_id=run_id, sinks=sinks), postgres


def _conn_factory(settings: Settings) -> Callable[[], Any]:
    """`ConnFactory` is `Callable[[], Connection]`: return the connection itself, not a context manager.

    Getting this wrong is easy and the symptom is obscure (`'_GeneratorContextManager' object has no
    attribute 'cursor'`), so it is done once, here.
    """
    from bioagents.db.connection import connect

    def factory() -> Any:
        return connect(settings=settings)

    return factory


def _embedder(settings: Settings) -> Any:
    """The embedder `Settings.embedder` selects: OpenAI by default, the local model if asked."""
    from bioagents.retrieval.embedder import make_embedder

    return make_embedder(settings)


def _http_cache(deps: Deps, name: str) -> Any:
    """A disk cache under the cache directory, one subdirectory per source."""
    from bioagents.genomics.cache import HttpCache

    path = deps.cache_dir / name
    path.mkdir(parents=True, exist_ok=True)
    return HttpCache(path)


def _shared(deps: Deps, name: str, factory: Callable[[], Any]) -> Any:
    """The pool's client for `name`, or a fresh one from `factory` when this `Deps` has no pool.

    Ticket T8: one client (one connection pool) per source per process instead of one per command and
    per specialist. `factory` is the construction that was there before, unchanged, so a pooled client
    and a fresh one are built identically -- the pool only decides how many exist and who closes them.
    """
    pool = deps.http
    return factory() if pool is None else pool.get(name, factory)


def _identity_http(deps: Deps) -> Any:
    """The client that may reach HGNC and UniProt. A bare `GenomicsHTTPClient` may not: its host
    allow-list does not include UniProt, which surfaces only as "UniProt could not be read" and leaves
    a gene/protein pair unchecked rather than failing loudly."""
    from bioagents.genomics.ids import identity_http_client

    return _shared(deps, "identity",
                   lambda: identity_http_client(settings=deps.settings, cache=_http_cache(deps, "identity")))


def _genomics_http(deps: Deps, name: str = "genomics") -> Any:
    from bioagents.genomics.cache import GenomicsHTTPClient

    def build() -> Any:
        return GenomicsHTTPClient(
            cache=_http_cache(deps, name),
            contact_email=deps.settings.ncbi_email,
            ncbi_api_key=deps.settings.ncbi_api_key,
        )

    # Keyed by the cache subdirectory, because that is the only thing that differs between two of these.
    return _shared(deps, f"genomics:{name}", build)


def _structure_http(deps: Deps) -> Any:
    """The UniProt/PDBe/AlphaFold/RCSB client.

    It takes `structure.cache.ResponseCache`, NOT `genomics.cache.HttpCache` -- two different cache
    types with different interfaces. Passing the genomics one does not fail at construction: it fails
    later inside `fetch_protein` with `'HttpCache' object has no attribute 'get'`, which agent 6
    reports as `guard_unavailable`. The run still refuses rather than measuring unchecked, so the
    failure is safe, but the refusal blames UniProt for a wiring mistake. Found by running the CLI.
    """
    from bioagents.structure.cache import ResponseCache
    from bioagents.structure.sources import StructureHttp

    def build() -> Any:
        path = deps.cache_dir / "structure"
        path.mkdir(parents=True, exist_ok=True)
        return StructureHttp(deps.settings.ncbi_email, cache=ResponseCache(path))

    return _shared(deps, "structure", build)


# The remaining sources, one helper each so that the CLI's subcommands and agent 19's specialist
# adapters build the same client from the same place -- and, with a pool, share one of them. Each body
# is the construction the subcommand did inline before ticket T8, moved and not otherwise changed.


def _chembl_http(deps: Deps) -> Any:
    """ChEMBL + PubChem (agents 10, 11, 12)."""
    from bioagents.compounds.chembl import compounds_http_client

    return _shared(deps, "chembl",
                   lambda: compounds_http_client(deps.settings, cache=_http_cache(deps, "chembl")))


def _opentargets_http(deps: Deps) -> Any:
    """Open Targets (agent 12)."""
    from bioagents.targets.opentargets import opentargets_http_client

    return _shared(deps, "opentargets", lambda: opentargets_http_client(cache=_http_cache(deps, "opentargets")))


def _string_http(deps: Deps) -> Any:
    """STRING, pinned to the version-12-5 host (agent 13)."""
    from bioagents.pathways.string_db import string_http_client

    return _shared(deps, "string", lambda: string_http_client(cache=_http_cache(deps, "string")))


def _reactome_http(deps: Deps) -> Any:
    """Reactome's analysis service (agent 13): not interchangeable with the content-service client."""
    from bioagents.pathways.enrich import reactome_analysis_client

    return _shared(deps, "reactome_analysis", lambda: reactome_analysis_client(cache=_http_cache(deps, "reactome")))


def _ctgov_http(deps: Deps) -> Any:
    """ClinicalTrials.gov only, spaced one request a second (agent 14)."""
    from bioagents.trials.ctgov import ctgov_http_client

    return _shared(deps, "ctgov", lambda: ctgov_http_client(cache=_http_cache(deps, "ctgov")))


def _variant_http(deps: Deps) -> Any:
    """Agent 7's normalisers, ClinVar, Ensembl and dbSNP (gnomAD has its own client)."""
    from bioagents.variants.normalise import variant_http_client

    return _shared(deps, "variants", lambda: variant_http_client(deps.settings, _http_cache(deps, "variants")))


def _gnomad_http(deps: Deps) -> Any:
    """gnomAD, spaced by `Settings.gnomad_min_interval_s` (agent 7)."""
    from bioagents.variants.gnomad import gnomad_http_client

    return _shared(deps, "gnomad", lambda: gnomad_http_client(deps.settings, _http_cache(deps, "gnomad")))


def _transcripts_http(deps: Deps) -> Any:
    """Ensembl REST, NCBI FTP and GTEx (agent 8); its cache is release-keyed, so it stays apart."""
    from bioagents.transcripts.ensembl import make_transcripts_client

    return _shared(deps, "transcripts", lambda: make_transcripts_client(deps.cache_dir / "transcripts_http"))


def _cellxgene_http(deps: Deps) -> Any:
    """The CELLxGENE curation API (agent 9)."""
    from bioagents.singlecell.catalogue import make_cellxgene_client

    return _shared(deps, "cellxgene", lambda: make_cellxgene_client(deps.cache_dir / "cellxgene"))


def _session() -> Any:
    from bioagents.retrieval.session import RetrievalSession

    return RetrievalSession()


def _llm(settings: Settings) -> Any:
    """The real Claude client, wrapped in the retry policy (rule 3)."""
    from bioagents.llm.anthropic_client import AnthropicClient
    from bioagents.llm.retry import RetryingClient

    # The key comes from the CLI's own settings (the repo's .env or --env-file). `AnthropicClient()` alone
    # re-reads ".env" relative to the current directory, so a run from any other directory had no key.
    secret = settings.anthropic_api_key
    return RetryingClient(AnthropicClient(api_key=secret.get_secret_value() if secret is not None else None))


# --------------------------------------------------------------- printing a report, and the exit code
#
# `_print_result` prints the report's OWN fields instead of a hardcoded list of names. The old list
# held nine names, four of which (`report`, `summary`, `narrative`, `qa`) exist on no report model,
# while `message` -- the field that carries the error or refusal explanation, and often the only
# output a failed run has -- was in no list at all. A `MedchemReport(status="error", message=...)`
# therefore printed one line, `status: error`, and said nothing about what went wrong. Agent 6's
# `verdicts`, agent 12's `rankings`, agent 14's `landscapes` and every agent's `claims` were hidden
# the same way. Iterating the model means a new agent cannot silently lose its output here.
#
# Layout: the one-line fields first (`status` and `message` at the top of them, then the model's own
# order), then the fields that need a block of their own -- the qualifiers a reader must see before
# the body first, as before, then the rest in the model's order.
_HEAD_FIELDS = ("status", "message")
_QUALIFIER_FIELDS = ("reasons", "caveats", "notes", "warnings")
# Printed last, after the answer and its references: what the citation guard removed, and why.
_TRAILING_FIELDS = ("dropped",)
# These models are large (a trials landscape or a docking screen is deeply nested), so the default
# output caps how much of one field it shows and points at `--json`, which stays the exact output.
_MAX_ITEMS = 10          # list entries shown per field
_MAX_LINES = 14          # lines shown per entry, and per nested blob
_MAX_DEPTH = 2           # how deep a nested model is expanded field by field before it is dumped


def _field_names(value: Any) -> list[str]:
    """The field names of a pydantic model or a dataclass, in declaration order; `[]` for anything else."""
    fields = getattr(type(value), "model_fields", None)  # pydantic v2 holds this on the class
    if isinstance(fields, dict):
        return list(fields)
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return [f.name for f in dataclasses.fields(value)]
    return []


def _is_empty(value: Any) -> bool:
    """True for nothing-to-show values. `False` and `0` are NOT empty: `commercial_use_ok: False`
    and `datasets_analysed: 0` are exactly the kind of fact that must not be hidden."""
    if value is None:
        return True
    if isinstance(value, str):
        return not value.strip()
    if isinstance(value, (list, tuple, set, frozenset, dict)):
        return len(value) == 0
    return False


# Readable output (contract 19.16). The default output is for a person, so records are written as
# sentences and `key: value` lines, never as JSON: a verified claim reads "statement [1][2]", a dropped
# claim shows its statement and why it was dropped, a reference reads "[1] Author et al. ... url". Nothing
# is hidden except the internal ids a claim carries for the citation guard (they are in `--json`, which
# stays the exact, complete output). Model-written text has control characters removed before it is
# printed, so an escape sequence inside a finding cannot drive the terminal.
_CLAIM_INTERNAL_KEYS = frozenset({"citation_ids", "document_ids", "gene_ids", "ref_numbers"})


def _safe(text: Any) -> str:
    """Model or source text for the terminal: printable characters, newlines and tabs only."""
    return "".join(ch for ch in str(text) if ch.isprintable() or ch in "\n\t")


def _plain(value: Any) -> Any:
    """A pydantic model or dataclass as dicts and lists; anything else unchanged."""
    if hasattr(value, "model_dump") and not isinstance(value, type):
        try:
            return value.model_dump(mode="json")
        except Exception:  # noqa: BLE001 - a model_construct()ed sentinel may not serialise; show what we can
            return {name: _plain(getattr(value, name, None)) for name in _field_names(value)}
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {f.name: _plain(getattr(value, f.name, None)) for f in dataclasses.fields(value)}
    if isinstance(value, (list, tuple, set, frozenset)):
        return [_plain(item) for item in value]
    if isinstance(value, dict):
        return {key: _plain(item) for key, item in value.items()}
    return value


def _key_values(data: dict[str, Any], indent: int = 0) -> list[str]:
    """A dict as `key: value` lines; nested dicts and lists of records indented beneath their key."""
    pad = " " * indent
    lines: list[str] = []
    for key, value in data.items():
        if _is_empty(value):
            continue
        if isinstance(value, dict):
            # Through `_readable_lines`, so a claim or reference held directly under a key gets its own
            # form (and its internal ids stay hidden) exactly as it does inside a list.
            lines.append(f"{pad}{_safe(key)}:")
            lines += [f"{pad}  {line}" for line in _readable_lines(value)]
        elif isinstance(value, list):
            if all(not isinstance(item, (dict, list)) for item in value):
                lines.append(f"{pad}{_safe(key)}: {', '.join(_safe(item) for item in value)}")
            else:
                lines.append(f"{pad}{_safe(key)}:")
                for item in value:
                    sub = _readable_lines(item)
                    lines.append(f"{pad}  - {sub[0] if sub else ''}")
                    lines += [f"{pad}    {line}" for line in sub[1:]]
        else:
            first, *more = _safe(value).splitlines() or [""]
            lines.append(f"{pad}{_safe(key)}: {first}")
            lines += [f"{pad}  {line}" for line in more]
    return lines


def _readable_lines(value: Any) -> list[str]:
    """One record as lines a person can read: claims, dropped claims and references get their own form."""
    data = _plain(value)
    if isinstance(data, dict):
        claim = data.get("claim")
        if isinstance(claim, dict) and isinstance(claim.get("statement"), str) and "reason" in data:
            # A dropped claim: its statement and why, then everything else it carried (its citations and
            # quotes are the evidence the reason is about), so nothing is lost.
            claim_rest = {k: v for k, v in claim.items() if k != "statement"}
            rest = {k: v for k, v in data.items() if k not in ("claim", "reason")}
            return [_safe(claim["statement"]), f"dropped: {_safe(data['reason'])}",
                    *_key_values(claim_rest), *_key_values(rest)]
        if isinstance(data.get("statement"), str):
            refs = data.get("ref_numbers")
            marks = "".join(f"[{_safe(n)}]" for n in refs) if isinstance(refs, list) else ""
            head = _safe(data["statement"]) + (f" {marks}" if marks else "")
            # Only a verified claim (it carries `ref_numbers`) has its citation-guard ids hidden; any other
            # record with a statement (a finding, a rejection) prints every field.
            hidden = _CLAIM_INTERNAL_KEYS if isinstance(refs, list) else frozenset()
            rest = {k: v for k, v in data.items() if k != "statement" and k not in hidden}
            return [head, *_key_values(rest)]
        if "number" in data and isinstance(data.get("text"), str):
            lines = [f"[{_safe(data['number'])}] {_safe(data['text'])}"]
            if data.get("url"):
                lines.append(_safe(data["url"]))
            # A reference's `document_id` is internal; any other key a reference-like record has is shown.
            rest = {k: v for k, v in data.items() if k not in ("number", "text", "url", "document_id")}
            return [*lines, *_key_values(rest)]
        return _key_values(data) or ["(empty)"]
    if isinstance(data, list):
        lines = []
        for item in data:
            sub = _readable_lines(item)
            lines.append(f"- {sub[0] if sub else ''}")
            lines += [f"  {line}" for line in sub[1:]]
        return lines
    return _safe(data).splitlines() or [""]


def _as_text(value: Any) -> str:
    """A string as it is (control characters removed), anything else as readable lines, never JSON."""
    if isinstance(value, str):
        return _safe(value)
    return "\n".join(_readable_lines(value))


def _clip(text: str, max_lines: int | None, pad: str = "") -> str:
    """Keep at most `max_lines` lines, saying how many were left out and where to see them."""
    lines = text.splitlines()
    if max_lines is None or len(lines) <= max_lines:
        return text
    kept = lines[:max_lines]
    kept.append(f"{pad}... {len(lines) - max_lines} more line(s); --json prints all")
    return "\n".join(kept)


def _bullet(item: Any, pad: str) -> str:
    lines = _as_text(item).splitlines() or [""]
    out = [f"{pad}- {lines[0]}"]
    out += [f"{pad}  {line}" for line in lines[1:_MAX_LINES]]
    if len(lines) > _MAX_LINES:
        out.append(f"{pad}  ... {len(lines) - _MAX_LINES} more line(s); --json prints all")
    return "\n".join(out)


def _needs_block(value: Any, depth: int) -> bool:
    """True when the field cannot be shown as `name: value` on one line."""
    if isinstance(value, (list, tuple, set, frozenset)):
        return True
    if depth < _MAX_DEPTH and _field_names(value):
        return True
    return "\n" in _as_text(value)


def _same(a: Any, b: Any) -> bool:
    """`a == b` for deciding a nested field repeats its parent's; any comparison error means "not the same"."""
    try:
        return bool(a == b)
    except Exception:  # noqa: BLE001 - e.g. numpy arrays; printing must never raise
        return False


def _print_field(name: str, value: Any, depth: int = 0, max_lines: int | None = _MAX_LINES,
                 parent: Any = None) -> None:
    if _is_empty(value):
        return
    pad = "  " * depth
    if isinstance(value, (list, tuple, set, frozenset)):
        items = list(value)
        print(f"\n{pad}{name} ({len(items)}):")
        for item in items[:_MAX_ITEMS]:
            print(_bullet(item, pad + "  "))
        if len(items) > _MAX_ITEMS:
            print(f"{pad}  ... {len(items) - _MAX_ITEMS} more item(s); --json prints all")
        return
    if depth < _MAX_DEPTH and _field_names(value):
        # A nested report (an answer, a pair check): print it like a small report, not as one blob.
        # A field the enclosing report already printed with the same value (the question, the run id) is
        # not repeated; when the values differ, both are printed.
        repeated = frozenset(n for n in _field_names(value) if n not in _HEAD_FIELDS
                             and n in _field_names(parent) and _same(getattr(value, n, None), getattr(parent, n, None)))
        print(f"\n{pad}{name}:")
        _print_fields(value, depth + 1, skip=repeated)
        return
    text = _as_text(value)
    if "\n" in text:
        print(f"\n{pad}{name}:")
        print(_clip(_indent(text, 2 * (depth + 1)), max_lines, pad + "  "))
    else:
        print(f"{pad}{name}: {text}")


def _print_fields(result: Any, depth: int = 0, skip: frozenset[str] = frozenset()) -> None:
    # `skip` names fields the caller prints itself (agent 18's items, below); every other field is printed.
    names = [n for n in _field_names(result) if n not in skip]
    head = [n for n in _HEAD_FIELDS if n in names]
    rest = [n for n in names if n not in head]
    values = {n: getattr(result, n, None) for n in names}
    # One-line fields first, `status` and `message` at the top of them; then the blocks, qualifiers
    # first. A field is never dropped: every name in `names` is in exactly one of the two passes.
    inline = [n for n in head + rest if not _needs_block(values[n], depth)]
    blocks = [n for n in head if n not in inline]
    blocks += [n for n in _QUALIFIER_FIELDS if n in rest and n not in inline]
    blocks += [n for n in rest if n not in inline and n not in blocks and n not in _TRAILING_FIELDS]
    blocks += [n for n in _TRAILING_FIELDS if n in rest and n not in inline]
    for name in inline + blocks:
        # The head fields are never clipped: the explanation of a failed run is the whole output.
        max_lines = None if name in _HEAD_FIELDS else _MAX_LINES
        _print_field(name, values[name], depth, max_lines, parent=result)


def _print_result(result: Any, as_json: bool, skip: frozenset[str] = frozenset()) -> None:
    """Show the agent's answer. `--json` prints the model dump so nothing is lost to formatting.

    `skip` (default output only) leaves out fields the caller renders itself; `--json` always dumps all.
    """
    if as_json:
        dump = result.model_dump(mode="json") if hasattr(result, "model_dump") else result
        print(json.dumps(dump, indent=2, default=str))
        return

    if _field_names(result):
        print()
        _print_fields(result, skip=skip)
        return
    # Not a model: a dict, a string, whatever an agent handed back. Show all of it.
    status = getattr(result, "status", None)
    if status is not None:
        print(f"\nstatus: {_safe(status)}")
    print(_indent(_as_text(result)))


def _indent(value: Any, width: int = 2) -> str:
    text = value if isinstance(value, str) else json.dumps(
        value.model_dump(mode="json") if hasattr(value, "model_dump") else value, indent=2, default=str
    )
    pad = " " * width
    return "\n".join(pad + line for line in str(text).splitlines())


# Exit codes. Every agent subcommand used to `return 0` whatever happened, so a script could not tell
# a refusal or a timeout from an answer. The three sets below are the union of the `status` Literals
# declared by the fourteen report models a subcommand can return -- `PipelineResult` (pipeline.py),
# `VariantReport`, `TranscriptReport`, `SingleCellReport`, `GenomicReport`, `StructureReport`,
# `DockingReport`, `MedchemReport`, `TargetPrioritisationReport`, `PathwayAnalysisReport`,
# `TrialsReport`, `ExperimentDesignReport`, `CritiqueResult`, `OrchestratorReport` -- and nothing else. A status none of them declares today is treated as a failure,
# never as a silent success, so a new value has to be classified here deliberately.
_STATUS_OK = frozenset({"ok"})
# The agent did its job and reported honestly that there was nothing to report (project rule 5), or
# that the numbers it got cannot support a conclusion. Not a failure.
_STATUS_NOTHING = frozenset({"not_found", "uninformative"})
# The run did not do what was asked: a guard refused it, the request is outside the vetted menu, the
# loop hit `max_steps`, or a call failed. Agent 19's `blocked` (agent 18 found a blocker, so the report
# was saved as BLOCKED, not finalised) and `budget_stopped` (the $ / step / call cap stopped it, so the
# report is partial) are not a delivered report either; their runs rows finish as `error` (contract 19.14).
_STATUS_FAILED = frozenset({"refused", "unsupported", "max_steps", "error", "blocked", "budget_stopped"})
EXIT_OK = 0
EXIT_FAILED = 1


def _exit_code(result: Any) -> int:
    """0 when the agent answered (including a clean "nothing found"), 1 when the run did not deliver."""
    status = getattr(result, "status", None)
    if status in _STATUS_OK or status in _STATUS_NOTHING:
        return EXIT_OK
    if status not in _STATUS_FAILED:
        print(f"unrecognised report status {status!r}; treating this run as failed "
              f"(classify it in bioagents.cli)", file=sys.stderr)
    return EXIT_FAILED


# ------------------------------------------------------- recording the run, and handing findings to agent 4
#
# Contract 18.42. Every CLI run used to log only to memory under a 12-hex-character id that was not a UUID
# and had no `runs` row, so it left nothing in `runs` / `run_steps` (rule 6), and agent 4 would have refused
# every finding as `invalid run id` -- had anything handed it one. Nothing did: `curate()` had one caller,
# `ask`, so the findings agents 5-13 build were printed and thrown away. Now a run is created before the
# agent starts, every step is written to Postgres on that run id, the runs row is always finished, and the
# report's findings go to the curator. None of this changes what the agent decided or the exit code.

_REFUSED_STATUSES = frozenset({"refused", "unsupported"})
_STATEMENT_CHARS = 160  # a rejected statement is shown clipped; its reason is always shown whole


def _final_run_status(result: Any) -> str:
    """The runs row's final status, from the report: how the run ended, not whether something was found."""
    status = getattr(result, "status", None)
    if status in _STATUS_OK or status in _STATUS_NOTHING:
        return "ok"  # an honest "nothing found" is a run that worked (rule 5)
    if status in _REFUSED_STATUSES:
        return "refused"
    if status == "max_steps":
        return "max_steps"
    return "error"


def _close_quietly(conn: Any) -> None:
    """Close a connection; a failure to close must not undo work that already committed."""
    try:
        conn.close()
    except Exception as exc:  # noqa: BLE001 - the type only, so the DSN cannot leak
        logger.warning("closing a database connection failed: %s", type(exc).__name__)


def _open_run(conn_factory: Callable[[], Any], settings: Settings, agent: str,
              inputs: dict[str, Any]) -> str | None:
    """Create the runs row and return its UUID, or None when the database cannot record it.

    A run that cannot be recorded still runs -- the agent decides for itself whether it can work without
    the database -- but the user is told on stderr that its steps are not stored and nothing is curated.
    Only the exception's type is shown: a driver message can carry the DSN and so the password.
    """
    from bioagents.steplog import create_run

    try:
        conn = conn_factory()
        try:
            return create_run(conn, agent, settings.agent_model, {"entry": "cli"}, inputs)
        finally:
            _close_quietly(conn)
    except Exception as exc:  # noqa: BLE001 - reported, and the run goes on unrecorded
        print(f"note: this run could not be recorded in the database ({type(exc).__name__}); its steps are "
              f"not stored there and its findings will not be curated.", file=sys.stderr)
        return None


def _close_run(conn_factory: Callable[[], Any], run_id: str, status: str, output: dict[str, Any]) -> None:
    """Finish the runs row on a fresh connection. A failure is reported (type only), never raised over the result."""
    from bioagents.steplog import finish_run

    try:
        conn = conn_factory()
        try:
            finish_run(conn, run_id, status, output)  # type: ignore[arg-type]
        finally:
            _close_quietly(conn)
    except Exception as exc:  # noqa: BLE001 - the agent's result is already printed; do not hide it
        logger.warning("could not finish run %s: %s", run_id, type(exc).__name__)
        print(f"note: the run row {run_id} could not be finished ({type(exc).__name__}).", file=sys.stderr)


def _curation_summary(result: Any) -> dict[str, Any]:
    """Counts and reasons for the runs row and the step log; never whole statements."""
    return {
        "accepted": len(result.accepted),
        "rejected": [reason for _, reason in result.rejected],
        "edges": result.edges,
        "chunks": result.chunks,
    }


def _hgnc_verified_gene(http: Any, hgnc_id: str) -> Any:
    """HGNC's own record for one HGNC id as a `VerifiedGene`, or a sentence saying why there is none.

    A deterministic HGNC `fetch/hgnc_id` by the exact id (the path `verify_gene_protein_pair` uses), with no
    symbol, alias or dossier fallback: only HGNC's record for that very id may register a gene (contract
    18.43.4, 18.45). The returned id must equal the one asked. The row is symbol only (18.45.1).
    """
    from pydantic import ValidationError

    from bioagents.agents.curator import VerifiedGene
    from bioagents.genomics.ids import _fetch_identity

    if not isinstance(hgnc_id, str) or not re.fullmatch(r"HGNC:[0-9]+", hgnc_id):
        return f"{hgnc_id!r} is not an HGNC id such as HGNC:620"
    try:
        identity = _fetch_identity(http, "hgnc_id", hgnc_id)
    except Exception as exc:  # noqa: BLE001 - the type only; the gene simply stays unregistered
        return f"HGNC could not be read ({type(exc).__name__})"
    if identity is None:
        return f"HGNC holds no gene {hgnc_id}"
    if identity.hgnc_id != hgnc_id:
        return f"HGNC answered {identity.hgnc_id} when asked for {hgnc_id}"
    if not identity.ensembl_id:
        return "HGNC lists no Ensembl gene id for it, and the gene table requires one"
    try:
        return VerifiedGene(
            source="hgnc", hgnc_id=identity.hgnc_id, symbol=identity.symbol, ensembl_id=identity.ensembl_id,
            uniprot_ids=list(identity.uniprot_ids),
        )
    except ValidationError as exc:
        fields = sorted({str(err["loc"][0]) for err in exc.errors() if err.get("loc")})
        return f"HGNC's record for it does not fit the gene table ({', '.join(fields) or 'invalid'})"


def _verify_unregistered_genes(conn: Any, findings: Sequence[Any], identity_http: Callable[[], Any],
                               step_logger: Any) -> dict[str, Any]:
    """For each finding's gene that the gene table does not hold: HGNC's verified record, or why there is none.

    Genes already registered cost no lookup. Each lookup is one logged `tool:hgnc_identity` step (rule 6).
    """
    from bioagents.dossier.store import resolve_gene

    ids = sorted({f.hgnc_id for f in findings if isinstance(getattr(f, "hgnc_id", None), str)})
    unknown = []
    for hgnc_id in ids:
        row = resolve_gene(conn, hgnc_id)
        if row is None or row["hgnc_id"] != hgnc_id:
            unknown.append(hgnc_id)
    conn.rollback()  # end the read transaction; the curator commits its own work
    if not unknown:
        return {}
    http = identity_http()
    genes: dict[str, Any] = {}
    for hgnc_id in unknown:
        with step_logger.timed("tool", "hgnc_identity", {"hgnc_id": hgnc_id}) as step:
            verified = _hgnc_verified_gene(http, hgnc_id)
            genes[hgnc_id] = verified
            if isinstance(verified, str):
                step.set_output({"outcome": "unverified", "reason": verified})
            else:
                step.set_output({"outcome": "verified", "symbol": verified.symbol,
                                 "ensembl_id": verified.ensembl_id})
    return genes


def curate_findings(conn_factory: Callable[[], Any], embedder: Any, findings: Sequence[Any],
                    step_logger: Any, *, identity_http: Callable[[], Any] | None = None) -> Any:
    """Hand findings to agent 4 inside one logged `guard:curate` step; the CurationResult, or None if it failed.

    The curator decides what is appended and why anything is refused; this only calls it. The connection is
    opened inside the step, so a database that cannot be reached is a `guard:curate` step with an error, not
    a silent gap. A failure is recorded on the step (the logger redacts it) and logged by type, so it can
    never hide the agent's result.

    With `identity_http` (a factory for the HGNC identity client, called only if needed), each finding's gene
    the gene table does not yet hold is looked up in HGNC by its id and offered to the curator, which
    registers it insert-only before curating (contract 18.43.4). Without it, unknown genes stay refused.
    Those lookups are their own `tool:hgnc_identity` steps, numbered before the `guard:curate` step that
    contains them (a step is numbered when it finishes).
    """
    from bioagents.agents.curator import curate

    try:
        with step_logger.timed("guard", "curate", {"findings": len(findings)}) as step:
            conn = conn_factory()
            try:
                genes = None
                if identity_http is not None:
                    try:
                        genes = _verify_unregistered_genes(conn, findings, identity_http, step_logger)
                    except Exception as exc:  # noqa: BLE001 - unknown genes then stay refused, with a reason
                        logger.warning("verifying unregistered genes failed: %s", type(exc).__name__)
                        conn.rollback()
                        genes = {}
                result = curate(conn, embedder, list(findings), genes=genes, step_logger=step_logger)
                step.set_output(_curation_summary(result))
            finally:
                _close_quietly(conn)
        return result
    except Exception as exc:  # noqa: BLE001 - the agent's result stands even if the write-back does not
        logger.warning("curation failed: %s", type(exc).__name__)
        return None


def print_curation(result: Any, stream: Any = None) -> None:
    """Accepted and rejected counts, then every rejection with its reason and the statement it refused."""
    out = stream if stream is not None else sys.stdout
    print(f"\ncuration (agent 4): {len(result.accepted)} accepted, {len(result.rejected)} rejected", file=out)
    for finding, reason in result.rejected:
        statement = " ".join(_safe(getattr(finding, "statement", "")).split())
        if len(statement) > _STATEMENT_CHARS:
            statement = statement[: _STATEMENT_CHARS - 3] + "..."
        print(f"  rejected [{_safe(getattr(finding, 'kind', '?'))}] {_safe(getattr(finding, 'hgnc_id', '?'))}: "
              f"{_safe(reason)}", file=out)
        print(f"    {statement}", file=out)


# ------------------------------------------------------- the gene/protein pair behind agents 6 and 10
#
# Agents 6 and 10 file their findings under the HGNC id the user typed, but they measure or dock a protein
# named by a UniProt accession. The dossier is append-only, so a typo would file a structure verdict or a
# docking score under the wrong gene for good. Before curating, each finding's (HGNC id, accession) pair is
# checked with the shared `verify_gene_protein_pair` (HGNC and UniProt must agree in both directions, the same
# check agent 11 runs). A pair that fails drops its findings; a check that cannot run curates nothing.

_ISOFORM_SUFFIX = re.compile(r"-[0-9]+$")
_PAIR_MESSAGE_CHARS = 500  # both services' readings, clipped: external text is never unbounded
_PAIR_UNAVAILABLE = object()


def _base_accession(accession: str) -> str:
    """The UniProt accession without an isoform suffix (P10636-8 -> P10636); the pair check takes no suffix.

    An isoform belongs to the gene of its canonical entry, so the pair is checked on the base accession.
    """
    return _ISOFORM_SUFFIX.sub("", accession.strip().upper())


def structure_finding_protein(finding: Any) -> str | None:
    """The accession an agent 6 finding measured (its payload's `uniprot_id`), or None when it names none."""
    payload = getattr(finding, "payload", None)
    value = payload.get("uniprot_id") if isinstance(payload, dict) else None
    return value if isinstance(value, str) and value.strip() else None


def _verify_pair(http: Any, hgnc_id: str, accession: str, step_logger: Any) -> Any:
    """One logged pair check: None when verified, a refusal sentence, or `_PAIR_UNAVAILABLE` when it could not run."""
    from bioagents.genomics.ids import verify_gene_protein_pair

    with step_logger.timed("tool", "verify_gene_protein_pair", {"hgnc_id": hgnc_id, "uniprot_id": accession}) as step:
        try:
            check = verify_gene_protein_pair(http, hgnc_id, accession)
        except ValueError as exc:  # an id that is not an HGNC id or an accession: the pair is not a pair
            step.set_output({"status": "invalid", "ok": False})
            return f"the pair {hgnc_id} / {accession} is not checkable: {exc}"[:_PAIR_MESSAGE_CHARS]
        except Exception as exc:  # noqa: BLE001 - the services could not be asked; never read as "fine"
            logger.warning("the gene/protein pair check could not run (%s)", type(exc).__name__)
            step.set_output({"status": "unavailable", "error": type(exc).__name__})
            return _PAIR_UNAVAILABLE
        step.set_output({"status": check.reason, "ok": check.ok, "checked": check.checked})
    if check.ok:
        return None
    if check.reason == "unavailable":
        return _PAIR_UNAVAILABLE
    return f"gene/protein pair refused ({check.reason}): {check.message}"[:_PAIR_MESSAGE_CHARS]


def check_gene_protein_pairs(findings: Sequence[Any], protein_of: Callable[[Any], str | None],
                             identity_http: Callable[[], Any], step_logger: Any) -> Any:
    """Split findings by whether their (HGNC id, protein) pair verifies: (kept, [(dropped, reason)]), or a sentence.

    The sentence means the check could not run (HGNC or UniProt unreachable, or no client): the caller must
    then curate nothing, because an unchecked pair is not a verified one (fail closed). Each distinct pair is
    checked once; each dropped finding is logged as its own `guard:gene_protein_pair` step.
    """
    try:
        http = identity_http()
    except Exception as exc:  # noqa: BLE001 - the type only; nothing is curated
        logger.warning("the identity client could not be built: %s", type(exc).__name__)
        return f"the identity client could not be built ({type(exc).__name__})"
    verdicts: dict[tuple[str, str], str | None] = {}
    kept: list[Any] = []
    dropped: list[tuple[Any, str]] = []
    for finding in findings:
        hgnc_id = getattr(finding, "hgnc_id", None)
        raw = protein_of(finding)
        accession = _base_accession(raw) if isinstance(raw, str) and raw.strip() else None
        reason: str | None
        if not isinstance(hgnc_id, str) or accession is None:
            reason = "the finding names no protein, so its gene/protein pair cannot be checked"
        else:
            if (hgnc_id, accession) not in verdicts:
                verdict = _verify_pair(http, hgnc_id, accession, step_logger)
                if verdict is _PAIR_UNAVAILABLE:
                    return (f"HGNC or UniProt could not be read, so the pair {hgnc_id} / {accession} could not "
                            f"be checked")
                verdicts[(hgnc_id, accession)] = verdict
            reason = verdicts[(hgnc_id, accession)]
        if reason is None:
            kept.append(finding)
            continue
        dropped.append((finding, reason))
        step_logger.log("guard", "gene_protein_pair",
                        {"hgnc_id": hgnc_id, "uniprot_id": raw, "kind": getattr(finding, "kind", None)},
                        output={"outcome": "dropped", "reason": reason})
    return kept, dropped


def _print_dropped(dropped: Sequence[tuple[Any, str]], protein_of: Callable[[Any], str | None],
                   out: Any) -> None:
    """Every finding the pair check dropped, with the protein it named and the reason."""
    print(f"\ngene/protein pair check: {len(dropped)} finding(s) dropped, not curated", file=out)
    for finding, reason in dropped:
        protein = protein_of(finding) or "no protein named"
        print(f"  dropped [{_safe(getattr(finding, 'kind', '?'))}] {_safe(getattr(finding, 'hgnc_id', '?'))} / "
              f"{_safe(protein)}: {_safe(reason)}", file=out)


def _curate_report(args: argparse.Namespace, conn_factory: Callable[[], Any], embedder: Any, result: Any,
                   run_id: str | None, step_logger: Any,
                   identity_http: Callable[[], Any] | None = None, *, run_status: str = "ok",
                   protein_of: Callable[[Any], str | None] | None = None) -> Any:
    """Curate the report's findings when allowed, print what happened, and return it for `runs.output`.

    Returns None when the report carries no findings to talk about, the curation summary dict when the
    curator ran, or a short label saying why it did not: "skipped (--no-curate)", "skipped (status ...)",
    "skipped (no run row)", "skipped (gene/protein pair unchecked)", "skipped (no finding passed the
    gene/protein pair check)" or "failed". Only a run whose final status is `ok` is curated, as `ask` does.
    With `protein_of`, each finding's (HGNC id, protein) pair is verified first (agents 6 and 10).
    """
    findings = getattr(result, "findings", None)
    if findings is None:
        return None  # agents 1 and 14 emit no findings, by design (18.42)
    out = sys.stderr if args.json else sys.stdout  # `--json` stdout stays exactly the model dump
    if not findings:
        print("\ncuration (agent 4): the report carries no findings", file=out)
        return None
    if getattr(args, "no_curate", False):
        print(f"\ncuration (agent 4): skipped by --no-curate; {len(findings)} finding(s) not filed", file=out)
        return "skipped (--no-curate)"
    if run_status != "ok":
        logger.info("curation skipped: the run ended %s", run_status)
        step_logger.log("guard", "curate", {"findings": len(findings)},
                        output={"outcome": "skipped", "reason": f"the run ended {run_status}, not ok"})
        print(f"\ncuration (agent 4): skipped, the run ended {run_status} (only an ok run is curated); "
              f"{len(findings)} finding(s) not filed", file=out)
        return f"skipped (status {run_status})"
    if run_id is None:
        print(f"\ncuration (agent 4): skipped, this run has no database row; {len(findings)} finding(s) "
              f"not filed", file=out)
        return "skipped (no run row)"
    pair_dropped: list[tuple[Any, str]] = []
    if protein_of is not None:
        checked = (check_gene_protein_pairs(findings, protein_of, identity_http, step_logger)
                   if identity_http is not None else "no identity client was given")
        if isinstance(checked, str):
            print(f"\ncuration (agent 4): skipped, {checked}; nothing is curated without a verified pair, "
                  f"{len(findings)} finding(s) not filed", file=out)
            return "skipped (gene/protein pair unchecked)"
        findings, pair_dropped = checked
        if pair_dropped:
            _print_dropped(pair_dropped, protein_of, out)
        if not findings:
            print("\ncuration (agent 4): skipped, no finding passed the gene/protein pair check", file=out)
            return "skipped (no finding passed the gene/protein pair check)"
    curation = curate_findings(conn_factory, embedder, findings, step_logger, identity_http=identity_http)
    if curation is None:
        print(f"\ncuration (agent 4): failed; {len(findings)} finding(s) not filed (see the step log)", file=out)
        return "failed"
    print_curation(curation, out)
    summary = _curation_summary(curation)
    if protein_of is not None:
        summary["pair_dropped"] = len(pair_dropped)
    return summary


def _run_recorded(args: argparse.Namespace, deps: Deps, agent: str, inputs: dict[str, Any],
                  conn_factory: Callable[[], Any], embedder: Any,
                  call: Callable[[Any], Any],
                  protein_of: Callable[[Any], str | None] | None = None,
                  printer: Callable[[Any, bool], None] | None = None,
                  require_run: bool = False) -> tuple[Any, int]:
    """Run one agent as a recorded run: runs row, Postgres + `--log-file` step log, result, curation, finish.

    `call(step_logger)` runs the agent. Returns (the agent's report, the exit code). The exit code is the
    agent's own status (`_exit_code`), decided before curation: curation rejections and curation failures
    are reported, never fatal, and cannot turn a failed run into a success either. The runs row is finished
    in a `finally`, so a crash or Ctrl-C still closes it, as `error`. `output["curation"]` reads
    "interrupted" until curation has finished, and a Ctrl-C during curation (when some findings may already
    be committed) finishes the row as `error`. `protein_of` turns on the gene/protein pair check.
    `printer(result, as_json)` replaces `_print_result` for a subcommand that renders a field itself.
    """
    run_id = _open_run(conn_factory, deps.settings, agent, inputs)
    if require_run and run_id is None:
        # Agent 19's ledger entries reference this runs row; without it every write fails and an empty report
        # would read as "nothing found" (review, 19.14). Stop before any model call instead.
        print(f"could not record the {agent} run in the database; nothing was run (check `doctor`)", file=sys.stderr)
        return None, 1
    step_logger, postgres = _build_logger(
        run_id or str(uuid.uuid4()), args.log_file, conn_factory if run_id else None
    )
    status: str = "error"
    output: dict[str, Any] = {"status": "error", "message": "the agent did not return a report"}
    try:
        result = call(step_logger)
        final_status = _final_run_status(result)
        status = final_status
        output = {"status": getattr(result, "status", None),
                  "findings": len(getattr(result, "findings", None) or []),
                  "curation": "interrupted"}  # replaced once curation has finished
        (printer or _print_result)(result, args.json)
        code = _exit_code(result)
        status = "error"  # a Ctrl-C from here on may leave some findings committed and others not
        curation = _curate_report(args, conn_factory, embedder, result, run_id, step_logger,
                                  identity_http=lambda: _identity_http(deps), run_status=final_status,
                                  protein_of=protein_of)
        if curation is None:
            output.pop("curation")
        else:
            output["curation"] = curation
        status = final_status
        return result, code
    finally:
        if postgres is not None:
            postgres.close()
        if run_id is not None:
            _close_run(conn_factory, run_id, status, output)


# --------------------------------------------------------------------------------- the subcommands


def cmd_ask(args: argparse.Namespace, deps: Deps) -> int:
    """Agents 1-4: ingest literature if thin, retrieve, answer with citations, curate findings.

    The pipeline creates and finishes its own runs row and calls the curator itself (contract 12.6), and it
    re-points a caller's logger at that row. So the CLI's part is the logger: it carries the Postgres sink
    (and `--log-file`), and the CLI closes that sink when the pipeline returns.
    """
    from bioagents.agents.pipeline import ask
    from bioagents.literature.ncbi import NCBIClient

    if not deps.settings.ncbi_email:
        print("NCBI_EMAIL must be set in .env (NCBI requires a contact address).", file=sys.stderr)
        return 2
    conn_factory = _conn_factory(deps.settings)
    # A placeholder UUID: the pipeline replaces it with the id `create_run` gives it, before any step.
    step_logger, postgres = _build_logger(str(uuid.uuid4()), args.log_file, conn_factory)
    try:
        result = ask(
            _llm(deps.settings),
            conn_factory,
            NCBIClient(deps.settings.ncbi_email),
            _embedder(deps.settings),
            args.question,
            settings=deps.settings,
            gene=args.gene,
            ingest_if_thin=args.ingest,
            logger=step_logger,
        )
    finally:
        if postgres is not None:
            postgres.close()
    _print_result(result, args.json)
    curation = getattr(result, "curation", None)
    if curation is not None:
        print_curation(curation, sys.stderr if args.json else sys.stdout)
    return _exit_code(result)


def cmd_variant(args: argparse.Namespace, deps: Deps) -> int:
    """Agent 7: a variant's evidence summary. ClinVar's own classification is quoted, never ours."""
    from bioagents.agents.variant_interpreter import interpret_variant

    conn_factory, embedder = _conn_factory(deps.settings), _embedder(deps.settings)
    _, code = _run_recorded(
        args, deps, "variant", {"query": args.query}, conn_factory, embedder,
        lambda step_logger: interpret_variant(
            _llm(deps.settings),
            conn_factory,
            embedder,
            # Agent 7's own clients, as orchestrator/adapters.py builds them: the variant client reaches the
            # normalisers, ClinVar, Ensembl and dbSNP, and gnomAD's client is spaced by
            # Settings.gnomad_min_interval_s, which the variant tools check before they are built.
            _variant_http(deps),
            _gnomad_http(deps),
            args.query,
            settings=deps.settings,
            session=_session(),
            logger=step_logger,
            structure_http=_structure_http(deps),
        ),
    )
    return code


def cmd_transcripts(args: argparse.Namespace, deps: Deps) -> int:
    """Agent 8: UTRs, isoforms, codon usage, RNA folding, tissue isoform usage."""
    from bioagents.agents.transcript_analyst import analyse_transcripts

    conn_factory, embedder = _conn_factory(deps.settings), _embedder(deps.settings)
    _, code = _run_recorded(
        args, deps, "transcripts", {"gene": args.gene, "question": args.question}, conn_factory, embedder,
        lambda step_logger: analyse_transcripts(
            _llm(deps.settings),
            conn_factory,
            embedder,
            # Agent 8's transcripts client (Ensembl REST, NCBI FTP, GTEx); the generic genomics client cannot
            # reach Ensembl. Its cache is kept apart from the agent's own background directory.
            _transcripts_http(deps),
            _identity_http(deps),
            args.question,
            gene=args.gene,  # keyword-only in analyse_transcripts; positional raised TypeError
            settings=deps.settings,
            session=_session(),
            cache_dir=deps.cache_dir / "transcripts",
            structure_http=_structure_http(deps),
            logger=step_logger,
        ),
    )
    return code


def cmd_singlecell(args: argparse.Namespace, deps: Deps) -> int:
    """Agent 9: per-cell-type expression and composition, using the dataset authors' own labels."""
    from bioagents.agents.singlecell_analyst import analyse_single_cell

    conn_factory, embedder = _conn_factory(deps.settings), _embedder(deps.settings)
    _, code = _run_recorded(
        args, deps, "singlecell", {"query": args.query}, conn_factory, embedder,
        lambda step_logger: analyse_single_cell(
            _llm(deps.settings),
            conn_factory,
            embedder,
            _genomics_http(deps),  # HGNC and GTEx
            # The CELLxGENE curation API, which the generic genomics client's host list lacks.
            _cellxgene_http(deps),
            args.query,
            settings=deps.settings,
            session=_session(),
            cache_dir=deps.cache_dir / "singlecell",
            logger=step_logger,
        ),
    )
    return code


def cmd_genomics(args: argparse.Namespace, deps: Deps) -> int:
    """Agent 5: differential expression on public data, with the case/control split confirmed first."""
    from bioagents.agents.genomic_analyst import analyse_genomics

    def confirm(proposal: Any) -> str | None:
        """The human confirmation step (contract 13.1, 18.13). Statistics cannot run without it.

        `--confirm-as NAME` names the person taking responsibility for the split. Without it the agent
        refuses and returns the proposals for a human to look at, which is the correct default: the
        model guessed case and control from messy GEO metadata and nobody has checked it.
        """
        if not args.confirm_as:
            return None
        print(f"\n  confirming group split {getattr(proposal, 'proposal_id', '?')} as {args.confirm_as!r}")
        return str(args.confirm_as)

    conn_factory, embedder = _conn_factory(deps.settings), _embedder(deps.settings)
    result, code = _run_recorded(
        args, deps, "genomics",
        {"gene": args.gene, "question": args.question, "confirm_as": args.confirm_as},
        conn_factory, embedder,
        lambda step_logger: analyse_genomics(
            _llm(deps.settings),
            conn_factory,
            embedder,
            _genomics_http(deps),
            args.question,
            gene=args.gene,
            settings=deps.settings,
            session=_session(),
            cache_dir=deps.cache_dir / "genomics",
            confirm=confirm,
            logger=step_logger,
        ),
    )
    proposals = getattr(result, "proposals", None)
    if proposals and not args.confirm_as:
        print("\n  group splits proposed but NOT confirmed, so no statistics ran:")
        for proposal in proposals:
            print(f"    {getattr(proposal, 'proposal_id', proposal)}")
        print("  re-run with --confirm-as 'Your Name' to take responsibility for a split.")
    return code


def cmd_structure(args: argparse.Namespace, deps: Deps) -> int:
    """Agent 6: check a paper's structural claim. The numbering guard runs before any measurement."""
    from bioagents.agents.structure_validator import ClaimSite, validate_structural_claim

    sites: list[Any] = []
    for raw in args.site or ():
        # "P04062:N409" or "P04062:N409:mature protein, signal peptide 1-39 removed"
        parts = raw.split(":", 2)
        if len(parts) < 2 or len(parts[1]) < 2:
            print(f"bad --site {raw!r}: expected ACCESSION:W123 or ACCESSION:W123:frame", file=sys.stderr)
            return 2
        accession, residue = parts[0], parts[1]
        try:
            position = int(residue[1:])
        except ValueError:
            print(f"bad --site {raw!r}: {residue[1:]!r} is not a position", file=sys.stderr)
            return 2
        kwargs: dict[str, Any] = {"uniprot_id": accession, "wild_type": residue[0], "position": position}
        if len(parts) == 3 and parts[2]:
            kwargs["numbering_frame"] = parts[2]
        sites.append(ClaimSite(**kwargs))

    conn_factory, embedder = _conn_factory(deps.settings), _embedder(deps.settings)
    # The `numbering_checks` records used to be echoed here because the printer's hardcoded field list
    # hid them; it prints every field of the report now, so the echo would only repeat them as reprs.
    _, code = _run_recorded(
        args, deps, "structure",
        {"question": args.question, "sites": list(args.site or ()), "hgnc_id": args.hgnc_id},
        conn_factory, embedder,
        lambda step_logger: validate_structural_claim(
            _llm(deps.settings),
            conn_factory,
            embedder,
            _structure_http(deps),
            args.question,
            settings=deps.settings,
            session=_session(),
            cache_dir=deps.cache_dir / "structure",
            sites=tuple(sites),
            hgnc_id=args.hgnc_id,
            logger=step_logger,
        ),
        protein_of=structure_finding_protein,  # the accession each verdict measured
    )
    return code


def cmd_dock(args: argparse.Namespace, deps: Deps) -> int:
    """Agent 10: dock a compound library into a box on a real structure, with a redock control."""
    from bioagents.agents.docking_agent import run_docking_screen

    if deps.settings.vina_binary is None:
        print("VINA_BINARY is not set in .env; every docking tool will refuse.", file=sys.stderr)
        return 2
    conn_factory, embedder = _conn_factory(deps.settings), _embedder(deps.settings)
    _, code = _run_recorded(
        args, deps, "dock",
        {"query": args.query, "smiles": list(args.smiles or ()), "hgnc_id": args.hgnc_id,
         "uniprot_id": args.uniprot_id},
        conn_factory, embedder,
        lambda step_logger: run_docking_screen(
            _llm(deps.settings),
            conn_factory,
            embedder,
            _structure_http(deps),
            _chembl_http(deps),
            args.query,
            settings=deps.settings,
            session=_session(),
            work_dir=deps.work_dir / "docking",
            library=tuple(args.smiles or ()),
            hgnc_id=args.hgnc_id,
            uniprot_id=args.uniprot_id,
            logger=step_logger,
        ),
        protein_of=lambda _finding: args.uniprot_id,  # every score is filed for the --uniprot-id protein
    )
    return code


def cmd_compound(args: argparse.Namespace, deps: Deps) -> int:
    """Agent 11: ChEMBL bioactivity, property rules, CNS/brain-penetration heuristics."""
    from bioagents.agents.medchem import analyse_compound

    conn_factory, embedder = _conn_factory(deps.settings), _embedder(deps.settings)
    _, code = _run_recorded(
        args, deps, "compound",
        {"request": args.request, "hgnc_id": args.hgnc_id, "uniprot_id": args.uniprot_id},
        conn_factory, embedder,
        lambda step_logger: analyse_compound(
            _llm(deps.settings),
            conn_factory,
            embedder,
            _chembl_http(deps),
            args.request,
            settings=deps.settings,
            session=_session(),
            gene_hgnc_id=args.hgnc_id,
            gene_uniprot_id=args.uniprot_id,
            identity_http=_identity_http(deps),
            logger=step_logger,
        ),
    )
    return code


def cmd_targets(args: argparse.Namespace, deps: Deps) -> int:
    """Agent 12: Open Targets evidence ranking, every association with its datatype breakdown."""
    from bioagents.agents.target_prioritiser import prioritise_targets

    conn_factory, embedder = _conn_factory(deps.settings), _embedder(deps.settings)
    _, code = _run_recorded(
        args, deps, "targets", {"query": args.query}, conn_factory, embedder,
        lambda step_logger: prioritise_targets(
            _llm(deps.settings),
            conn_factory,
            embedder,
            _opentargets_http(deps),
            _identity_http(deps),
            args.query,
            settings=deps.settings,
            session=_session(),
            logger=step_logger,
            chembl_http=_chembl_http(deps),
        ),
    )
    return code


def cmd_pathways(args: argparse.Namespace, deps: Deps) -> int:
    """Agent 13: which pathways a gene is listed in, and its STRING neighbourhood.

    Three separate HTTP clients, and they are not interchangeable: `reactome_analysis_client` is the
    one that can reach the AnalysisService (`reactome_http_client` alone cannot, so enrichment would
    fail), `string_http_client` is pinned to the version-12-5 host, and the identity client is the one
    allowed to reach HGNC. Each gets its own cache directory so one source's bodies cannot be served
    for another's.
    """
    from bioagents.agents.pathway_analyst import analyse_pathways

    conn_factory, embedder = _conn_factory(deps.settings), _embedder(deps.settings)
    _, code = _run_recorded(
        args, deps, "pathways", {"query": args.query}, conn_factory, embedder,
        lambda step_logger: analyse_pathways(
            _llm(deps.settings),
            conn_factory,
            embedder,
            _reactome_http(deps),
            _string_http(deps),
            _identity_http(deps),
            args.query,
            settings=deps.settings,
            session=_session(),
            logger=step_logger,
        ),
    )
    return code


def cmd_trials(args: argparse.Namespace, deps: Deps) -> int:
    """Agent 14: the registered-trial landscape for a condition.

    `ctgov_http_client` is allow-listed to clinicaltrials.gov only and carries that host's slower rate
    limit; a general genomics client would be refused when the tools are built, which is deliberate --
    the wrong client otherwise surfaces as "the registry could not be read".

    Remember what this answers: a registry record is what a sponsor entered, never a result. A
    terminated trial is reported with its `whyStopped` text as recorded, and an uninformative reason
    classifies as `unclear` -- never as a drug that failed. Agent 14 files no dossier findings, so this
    is a recorded run with nothing to curate.
    """
    from bioagents.agents.trials_analyst import analyse_trials

    conn_factory, embedder = _conn_factory(deps.settings), _embedder(deps.settings)
    _, code = _run_recorded(
        args, deps, "trials", {"question": args.question}, conn_factory, embedder,
        lambda step_logger: analyse_trials(
            _llm(deps.settings),
            conn_factory,
            embedder,
            _ctgov_http(deps),
            args.question,
            settings=deps.settings,
            session=_session(),
            logger=step_logger,
        ),
    )
    return code


# ------------------------------------------------------- agents 17-19 (contract 19.14)
#
# These three file no dossier findings (their reports carry no `findings` field), so `_run_recorded` records
# the run and has nothing to curate. Agent 19's specialists curate their own findings through the adapters.

_REVIEW_STATEMENT_CHARS = 300  # a reviewed statement is shown clipped; the finding and fix are shown whole


def _text_arg_problem(label: str, text: str, limit: int) -> str | None:
    """Why a free-text argument cannot be sent to the agent, or None: it must hold text and fit `limit`.

    The limit is the agent's own, imported from it, so the CLI refuses exactly what the agent would refuse,
    before a run row is opened or a model is called.
    """
    stripped = text.strip()
    if not stripped or not any(ch.isalnum() for ch in stripped):
        return f"the {label} is empty"
    if len(stripped) > limit:
        return f"the {label} is {len(stripped)} characters; the limit is {limit}"
    return None


def _item_value(item: Any, key: str) -> Any:
    """One field of a review item, which may be a dict (agent 19's `review_items`) or a model (agent 18's)."""
    return item.get(key) if isinstance(item, dict) else getattr(item, key, None)


def _clip_line(text: Any, limit: int) -> str:
    """One line of model-written text for the terminal: whitespace collapsed, control characters dropped (so an
    escape sequence in a finding is not interpreted by the terminal), clipped to `limit`."""
    one_line = " ".join("".join(ch for ch in str(text) if ch.isprintable() or ch.isspace()).split())
    return one_line if len(one_line) <= limit else one_line[: limit - 3] + "..."


def _print_review_items(title: str, items: Sequence[Any], empty: str = "no items") -> None:
    """Every agent 18 item in full: severity, check, which statement, the finding and the required fix."""
    if not items:
        print(f"\n{title}: {empty}")
        return
    print(f"\n{title} ({len(items)}):")
    for item in items:
        index = _item_value(item, "statement_index")
        where = f"statement {index}" if index is not None else "statement ?"
        print(f"  - [{_safe(_item_value(item, 'severity'))}] {where} ({_safe(_item_value(item, 'check'))}): "
              f"{_safe(_item_value(item, 'finding'))}")
        if _item_value(item, "required_fix"):
            print(f"      required fix: {_safe(_item_value(item, 'required_fix'))}")
        if _item_value(item, "statement"):
            print(f"      statement: {_clip_line(_item_value(item, 'statement'), _REVIEW_STATEMENT_CHARS)}")


def _print_critique(result: Any, as_json: bool) -> None:
    """Agent 18's result: every field as usual, but all items in full, then the blockers on their own."""
    if as_json:
        _print_result(result, True)
        return
    _print_result(result, False, skip=frozenset({"items"}))
    items = list(getattr(result, "items", None) or [])
    _print_review_items("items", items)
    blockers = [item for item in items if _item_value(item, "severity") == "blocker"]
    print(f"\nblockers ({len(blockers)}):" if blockers else "\nblockers: none")
    for item in blockers:
        print(f"  - statement {_safe(_item_value(item, 'statement_index'))} ({_safe(_item_value(item, 'check'))}): "
              f"{_safe(_item_value(item, 'finding'))}")


def _print_orchestrator_report(result: Any, as_json: bool) -> None:
    """Agent 19's report: every field as usual, the removed sentences (count, reason each), and agent 18's review.

    `review_items` is read with `getattr`, so this works whether or not the report model carries it yet;
    the generic printer is told to skip it so the items are not printed twice.
    """
    if as_json:
        _print_result(result, True)
        return
    _print_result(result, False, skip=frozenset({"review_items", "removed_sentences"}))
    removed = list(getattr(result, "removed_sentences", None) or [])
    print(f"\nsentences removed by code before review: {len(removed)}")
    for sentence in removed:
        print(f"  - [{_safe(_item_value(sentence, 'section'))}] {_safe(_item_value(sentence, 'reason'))}: "
              f"{_clip_line(_item_value(sentence, 'text'), _REVIEW_STATEMENT_CHARS)}")
    _print_review_items("agent 18 review", list(getattr(result, "review_items", None) or []),
                        empty="no items (none raised, or the review did not run: see status and message)")


def cmd_design(args: argparse.Namespace, deps: Deps) -> int:
    """Agent 17: a proposed experiment for one hypothesis. A proposal only; nothing runs and nothing is filed."""
    from bioagents.agents.experiment_designer import _GENE_PATTERN, _MAX_QUESTION_CHARS, design_experiment

    problem = _text_arg_problem("hypothesis", args.question, _MAX_QUESTION_CHARS)
    gene = args.gene.strip() if args.gene is not None else None
    if problem is None and gene is not None and not _GENE_PATTERN.fullmatch(gene):
        problem = "--gene must be a symbol or identifier (letters, digits, . : -), at most 32 characters"
    if problem:
        print(problem, file=sys.stderr)
        return 2
    question = args.question.strip()
    conn_factory, embedder = _conn_factory(deps.settings), _embedder(deps.settings)
    _, code = _run_recorded(
        args, deps, "design", {"question": question, "gene": gene}, conn_factory, embedder,
        lambda step_logger: design_experiment(
            _llm(deps.settings),
            conn_factory,
            embedder,
            question,
            gene=gene,
            settings=deps.settings,
            session=_session(),
            logger=step_logger,
        ),
    )
    return code


def cmd_critique(args: argparse.Namespace, deps: Deps) -> int:
    """Agent 18: challenge one claim. Citations are retraction-checked; a retracted or failing one blocks."""
    from bioagents.agents.hypothesis_critic import MAX_STATEMENT_CHARS, critique

    problem = _text_arg_problem("claim", args.claim, MAX_STATEMENT_CHARS)
    if problem:
        print(problem, file=sys.stderr)
        return 2
    claim = args.claim.strip()
    conn_factory, embedder = _conn_factory(deps.settings), _embedder(deps.settings)
    result, code = _run_recorded(
        args, deps, "critique", {"claim": claim}, conn_factory, embedder,
        lambda step_logger: critique(
            _llm(deps.settings),
            conn_factory,
            embedder,
            claim,
            settings=deps.settings,
            session=_session(),
            logger=step_logger,
            critic_http=None,  # agent 18 builds its Crossref + Europe PMC client from settings (mailto NCBI_EMAIL)
        ),
        printer=_print_critique,
    )
    # A blocked verdict (a retracted or failing citation) exits 1 like a blocked report, so a script can see it; the
    # runs row stays `ok` (the critique itself ran) with the verdict in its output (review, 19.14).
    if code == 0 and getattr(result, "verdict", None) == "blocked":
        return 1
    return code



def cmd_report(args: argparse.Namespace, deps: Deps) -> int:
    """Agent 19: route a question across the specialists and write a cited, reviewed markdown report.

    The run's own logger is the orchestrator's, so its `runs` row is the one the ledger entries, the
    specialists' relayed steps and their findings reference; the report file is named after it. The
    budget ($, steps, specialist calls) is enforced inside agent 19, never here.
    """
    from bioagents.agents.orchestrator import MAX_QUESTION_CHARS, write_report
    from bioagents.orchestrator.adapters import make_env

    problem = _text_arg_problem("question", args.question, MAX_QUESTION_CHARS)
    if problem:
        print(problem, file=sys.stderr)
        return 2
    question = args.question.strip()
    # Default beside the repo's .cache/ and .work/, not the current directory; reports/ is gitignored there.
    out_dir = Path(args.out_dir) if args.out_dir else Path(__file__).resolve().parents[2] / "reports"
    conn_factory, embedder = _conn_factory(deps.settings), _embedder(deps.settings)

    def call(step_logger: Any) -> Any:
        # The CLI's own `_llm` (the retrying client) is passed in rather than left to `make_env`'s default.
        # Specialists curate their findings as agent 19 runs them (make_env's default); the report itself
        # carries no findings, so there is no `--no-curate` here (it is offered only where findings are).
        env = make_env(deps, step_logger, llm=_llm(deps.settings), conn_factory=conn_factory, embedder=embedder)
        return write_report(question, env=env, settings=deps.settings, logger=step_logger, out_dir=out_dir)

    _, code = _run_recorded(
        args, deps, "report", {"question": question, "out_dir": str(out_dir)}, conn_factory, embedder,
        call, printer=_print_orchestrator_report, require_run=True,
    )
    return code


def cmd_tools(args: argparse.Namespace, deps: Deps) -> int:
    """Call the data layers against the live APIs. No database, no embedder, no Claude call.

    This is the cheapest way to see that a source works and that identity resolution is right, and it
    is the only subcommand that runs with an empty database and no API credit.
    """
    gene = args.gene
    print(f"gene: {gene}\n")

    from bioagents.genomics.ids import resolve_gene_identity, verify_gene_protein_pair

    http = _genomics_http(deps)
    identity = resolve_gene_identity(http, gene)
    if identity is None:
        print("  not resolved by HGNC")
        return 1
    print(f"  HGNC         {identity.hgnc_id}  symbol {identity.symbol}")
    print(f"  Ensembl      {identity.ensembl_id}")
    print(f"  UniProt      {list(identity.uniprot_ids)}")
    print(f"  Entrez       {identity.entrez_id}")

    if identity.uniprot_ids:
        accession = identity.uniprot_ids[0]
        pair = verify_gene_protein_pair(_identity_http(deps), identity.hgnc_id, accession)
        verdict = "verified" if pair.ok else f"REFUSED ({pair.reason})"
        checked = "" if pair.checked else "  [not checked: a source could not be read]"
        print(f"\n  gene/protein pair {identity.symbol} <-> {accession}: {verdict}{checked}")
        if pair.uniprot_entry:
            print(f"    UniProt says {pair.uniprot_id} is {pair.uniprot_entry}, gene {pair.uniprot_gene}")
        if pair.protein_name:
            print(f"    protein     {pair.protein_name}")
        if pair.message:
            print(f"    {pair.message}")

    if args.pathways:
        from bioagents.pathways import reactome_http_client, reactome_version, uniprot_pathways

        rhttp = _shared(deps, "reactome_content", lambda: reactome_http_client(cache=_http_cache(deps, "reactome")))
        print(f"\n  Reactome release {reactome_version(rhttp)}")
        if identity.uniprot_ids:
            lookup = uniprot_pathways(rhttp, identity.uniprot_ids[0])
            print(f"    status {lookup.status}, {len(lookup.pathways)} pathway(s), counts {lookup.counts}")
            for row in lookup.pathways[: args.limit]:
                flags = []
                if row.is_inferred:
                    flags.append("inferred")
                if row.is_in_disease:
                    flags.append("disease")
                suffix = f"  [{', '.join(flags)}]" if flags else ""
                print(f"      {row.st_id}  {row.display_name}{suffix}")

    if args.trials:
        from bioagents.trials import ct_data_version, search_studies

        thttp = _ctgov_http(deps)
        version = ct_data_version(thttp)
        print(f"\n  ClinicalTrials.gov API {version.api_version}, snapshot {version.data_timestamp}")
        if args.condition:
            page = search_studies(thttp, condition=args.condition, max_studies=args.limit)
            print(f"    query {args.condition!r}: totalCount {page.provenance.total_count}")
            for study in page.studies[: args.limit]:
                print(f"      {study.nct_id}  {study.overall_status}  phases={list(study.declared_phases)}")

    if args.associations:
        from bioagents.targets.opentargets import target_profile

        ohttp = _opentargets_http(deps)
        profile = target_profile(ohttp, identity.ensembl_id, max_associations=args.limit)
        if profile is None:
            print("\n  Open Targets does not list this target")
        else:
            print(f"\n  Open Targets release {profile.release}, {profile.associations_total} association(s)")
            for assoc in profile.associations[: args.limit]:
                breakdown = ", ".join(f"{d.id}={d.score:.3f}" for d in assoc.datatype_scores)
                print(f"      {assoc.score:.3f}  {assoc.disease_name}   [{breakdown}]")
    return 0


def _figure_gtex(deps: Deps, identity: Any, args: argparse.Namespace) -> Any:
    """GTEx medians per tissue for this gene, as a chart spec."""
    from bioagents.genomics.gtex import median_gene_expression
    from bioagents.genomics.ids import gtex_gencode_id
    from bioagents.viz import gtex_tissue_expression_spec

    http = _genomics_http(deps)
    gencode_id = gtex_gencode_id(http, identity.ensembl_id, args.gtex_dataset)
    if gencode_id is None:
        raise LookupError(f"GTEx {args.gtex_dataset} does not list {identity.ensembl_id}")
    expression = median_gene_expression(http, gencode_id, dataset_id=args.gtex_dataset)
    return gtex_tissue_expression_spec(expression, top_n=args.tissues)


def _figure_variants(deps: Deps, identity: Any, args: argparse.Namespace) -> Any:
    """The ClinVar records of the variants named on the command line, as a lollipop spec."""
    from bioagents.variants.clinvar import clinvar_lookup
    from bioagents.variants.models import DISCLAIMER, VariantQuery
    from bioagents.variants.normalise import normalise_variant, variant_http_client
    from bioagents.viz import variant_lollipop_spec

    http = _shared(deps, "variants",
                   lambda: variant_http_client(deps.settings, _http_cache(deps, "variants")))
    records: list[dict[str, Any]] = []
    transcript = ""
    for text in args.variant:
        variant = normalise_variant(
            http, VariantQuery(text=text, gene=identity.symbol, numbering=args.numbering),
            structure_http=_structure_http(deps),
        )
        if variant is None:
            print(f"    {text}: not found by the normalisers, so it has no allele to place")
            continue
        found, _release, _checked = clinvar_lookup(http, variant)
        transcript = transcript or (variant.transcript or "")
        records.append({
            "variant": variant.model_dump(mode="json"),
            "clinvar": [record.model_dump(mode="json") for record in found],
        })
    return variant_lollipop_spec({
        "gene": identity.symbol,
        "transcript": transcript,
        # ClinVar's own records, quoted: a curated external record is the `database` tier.
        "evidence_tier": "database",
        "disclaimer": DISCLAIMER,
        "evidence": records,
    })


def _figure_structure(deps: Deps, identity: Any, args: argparse.Namespace) -> Any:
    """The best structure this protein has, with a distance measured on it when two residues are named."""
    from bioagents.structure.geometry import ResidueTarget, StructureFileStore, measure_geometry
    from bioagents.structure.sources import find_structures
    from bioagents.viz import structure_view_spec

    if not identity.uniprot_ids:
        raise LookupError(f"HGNC lists no UniProt accession for {identity.symbol}")
    accession = identity.uniprot_ids[0]
    http = _structure_http(deps)
    hits = find_structures(http, accession)
    if not hits:
        raise LookupError(f"neither the PDB nor AlphaFold DB has a structure for {accession}")
    # Experimental entries come first, and many of them are a fragment: a residue the whole protein
    # has can be absent from the crystal, which stops the measurement rather than faking it.
    # `--predicted` asks for the AlphaFold model, which covers the sequence UniProt holds.
    wanted = "predicted" if args.predicted else "experimental"
    hit = next((candidate for candidate in hits if candidate.kind == wanted), hits[0])
    store = StructureFileStore(http, deps.cache_dir / "structures")
    if not args.residues:
        resolved, _path = store.resolve(hit.kind, hit.identifier, uniprot_id=accession)
        return structure_view_spec({"structure": resolved.model_dump(mode="json")})
    targets = [_residue_target(ResidueTarget, text) for text in args.residues[:2]]
    if len(targets) != 2:
        raise ValueError("--residues needs two residues, e.g. --residues R176 --residues C130")
    report = measure_geometry(
        http, store, uniprot_id=accession, kind=hit.kind, identifier=hit.identifier,
        target_a=targets[0], target_b=targets[1],
    )
    payload = report.model_dump(mode="json")
    payload["structure"] = store.resolve(
        hit.kind, hit.identifier, uniprot_id=accession)[0].model_dump(mode="json")
    return structure_view_spec(payload)


def _residue_target(target_type: Any, text: str) -> Any:
    """`R176` as the residue target agent 6's numbering guard checks (letter, then UniProt position)."""
    cleaned = (text or "").strip().upper()
    if len(cleaned) < 2 or not cleaned[1:].isdigit():
        raise ValueError(f"not a residue: {text!r} (expected a letter then a position, e.g. R176)")
    return target_type(wild_type=cleaned[0], uniprot_position=int(cleaned[1:]))


def _figure_publications(deps: Deps, identity: Any, args: argparse.Namespace) -> Any:
    """Publication years of the PubMed records this gene's query returns, as a timeline spec."""
    from bioagents.literature.ncbi import NCBIClient
    from bioagents.literature.pubmed import fetch_articles, search_pubmed
    from bioagents.viz import publication_year_spec

    key = deps.settings.ncbi_api_key
    client = NCBIClient(deps.settings.ncbi_email, key.get_secret_value() if key else None)
    query = args.query or f"{identity.symbol}[Title/Abstract]"
    pmids = search_pubmed(client, query, max_results=args.papers, min_year=args.min_year)
    articles = fetch_articles(client, pmids, min_year=args.min_year)
    return publication_year_spec({
        "evidence_tier": "literature",
        "source": f"PubMed, {query}, {args.min_year} onwards ({len(articles)} record(s) read)",
        "documents": [
            {"pub_year": article.pub_year, "title": article.title, "pmid": article.pmid}
            for article in articles
        ],
    })


def cmd_figures(args: argparse.Namespace, deps: Deps) -> int:
    """Build the four figure kinds from the live sources and write each as SVG and as its spec.

    No database, no embedder and no Claude call: every number comes from a source this project
    already reads. One figure per source -- GTEx medians by tissue, the ClinVar records of the
    variants named on the command line, the structure this protein has with a distance measured on
    it, and the publication years of the PubMed records the query returns.

    Each figure is written twice: `<name>.svg` is what a report embeds and `<name>.json` is the spec
    a browser draws, so the picture and the interactive figure provably carry the same numbers. A
    source that cannot be read loses its own figure and no other, and the exit code is 0 only when
    all four carry data.
    """
    from bioagents.genomics.ids import resolve_gene_identity
    from bioagents.viz import render_svg

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    identity = resolve_gene_identity(_genomics_http(deps), args.gene)
    if identity is None:
        print(f"{args.gene} is not a symbol HGNC resolves, so no figure can name a gene.")
        return 1
    print(f"gene: {identity.symbol}  HGNC {identity.hgnc_id}  Ensembl {identity.ensembl_id}")
    print(f"writing to {out_dir}\n")

    builders = (
        ("gtex-tissue-expression", _figure_gtex),
        ("variant-lollipop", _figure_variants),
        ("structure-view", _figure_structure),
        ("publications-per-year", _figure_publications),
    )
    with_data = 0
    for name, build in builders:
        try:
            spec = build(deps, identity, args)
        except Exception as exc:  # noqa: BLE001 - one source being down must not lose the others
            print(f"  {name}: not built ({type(exc).__name__}: {_safe_detail(exc)})")
            continue
        (out_dir / f"{name}.json").write_text(spec.model_dump_json(indent=2), encoding="utf-8")
        (out_dir / f"{name}.svg").write_bytes(render_svg(spec))
        drawn = sum(len(series.points) for series in spec.series)
        if spec.has_data and not spec.empty_reason:
            with_data += 1
            print(f"  {name}: {spec.kind}, {drawn} point(s) drawn, {len(spec.excluded)} excluded")
        else:
            print(f"  {name}: nothing to draw -- {spec.empty_reason}")
    print(f"\n{with_data} of {len(builders)} figures carry data.")
    return 0 if with_data == len(builders) else 1


def _safe_detail(exc: BaseException, limit: int = 90) -> str:
    """One short line about a failure, with anything secret-shaped masked first.

    `Settings.dsn()` puts the Postgres password into the connection string, and an API key can reach a
    client's error text, so a raw exception message is not safe to print. `redact_default` is the
    project's masking helper (rule 8); it masks `user:password@host`, `sk-...` and `Bearer ...`.
    Masking happens before the truncation, so a cut cannot leave half a secret behind.
    """
    from bioagents.steplog import redact_default

    return str(redact_default(str(exc)))[:limit]


def _chunk_embedding_column_dim(cur: Any) -> int | None:
    """The dimension of the chunks.embedding column as Postgres declares it (vector(N)), or None if it has none."""
    cur.execute(
        "SELECT format_type(atttypid, atttypmod) AS t FROM pg_attribute "
        "WHERE attrelid = 'chunks'::regclass AND attname = 'embedding' AND NOT attisdropped"
    )
    row = cur.fetchone()
    declared = (row["t"] if isinstance(row, dict) else row[0]) if row is not None else ""
    match = re.fullmatch(r"vector\((\d+)\)", declared or "")
    return int(match.group(1)) if match else None


def cmd_doctor(args: argparse.Namespace, deps: Deps) -> int:
    """Check what is actually ready: keys, database, migrations, embedder, Vina. No agent is run."""
    settings = deps.settings
    ok = True

    def line(label: str, good: bool, detail: str) -> None:
        nonlocal ok
        ok = ok and good
        print(f"  [{'ok' if good else 'XX'}] {label:22} {detail}")

    print("configuration")
    # Presence only. A key's value or length is never printed (CLAUDE.md).
    line("ANTHROPIC_API_KEY", bool(settings.anthropic_api_key), "set" if settings.anthropic_api_key else "missing")
    line("NCBI_EMAIL", bool(settings.ncbi_email), settings.ncbi_email or "missing (NCBI requires one)")
    line("embedder", True, f"{settings.embedder}, {settings.embedding_dim} dims")
    line("agent model", True, settings.agent_model)
    line("reasoning model", True, settings.reasoning_model)
    vina = settings.vina_binary
    line("VINA_BINARY", vina is not None and Path(vina).exists(),
         str(vina) if vina else "not set (agent 10 will refuse)")

    print("\ndatabase")
    try:
        from bioagents.db.connection import connect

        with connect(settings=settings) as conn, conn.cursor() as cur:
            cur.execute("SELECT version() AS v")
            line("postgres", True, "reachable")
            cur.execute("SELECT version FROM schema_migrations ORDER BY version")
            applied = [r["version"] if isinstance(r, dict) else r[0] for r in cur.fetchall()]
            from bioagents.db.migrate import DEFAULT_MIGRATIONS_DIR

            shipped = sorted(p.stem for p in Path(DEFAULT_MIGRATIONS_DIR).glob("*.sql"))
            missing = [v for v in shipped if v not in applied]
            line("migrations", not missing,
                 f"{len(applied)}/{len(shipped)} applied" + (f"; missing {missing}" if missing else ""))
            column_dim = _chunk_embedding_column_dim(cur)
            line("embedding column", column_dim == settings.embedding_dim,
                 f"chunks.embedding is vector({column_dim}), EMBEDDING_DIM is {settings.embedding_dim}"
                 + ("" if column_dim == settings.embedding_dim
                    else "; they must match (`reembed --yes` clears the index, migrates the column and embeds again)"))
            for table in ("documents", "chunks", "genes", "dossier_findings", "runs"):
                cur.execute(f"SELECT count(*) AS n FROM {table}")  # noqa: S608 - fixed names, not input
                row = cur.fetchone()
                count = row["n"] if isinstance(row, dict) else row[0]
                print(f"       {table:18} {count} row(s)")
    except Exception as exc:  # noqa: BLE001 - a doctor reports, it does not raise
        line("postgres", False, f"{type(exc).__name__}: {_safe_detail(exc)}")

    print("\nembedder")
    try:
        embedder = _embedder(settings)
        dim = getattr(embedder, "dim", None)
        line("embedder dim", dim == settings.embedding_dim,
             f"embedder.dim {dim}, EMBEDDING_DIM {settings.embedding_dim}"
             + ("" if dim == settings.embedding_dim else "; they must match"))
        # `embed` is the Embedder protocol's method; only LocalEmbedder also has `embed_documents`.
        vector = embedder.embed(["Amyloid precursor protein is cleaved by beta secretase."])
        line("embed", len(vector[0]) == settings.embedding_dim,
             f"{len(vector[0])} dims" + ("" if len(vector[0]) == settings.embedding_dim
                                         else f", expected EMBEDDING_DIM {settings.embedding_dim}"))
        if hasattr(embedder, "max_tokens"):
            print(f"       token window     {embedder.max_tokens}")
    except Exception as exc:  # noqa: BLE001
        line("embed", False, f"{type(exc).__name__}: {_safe_detail(exc)}")

    print("\nagents with an agentic layer: 1-4 (ask), 5 (genomics), 6 (structure), 7 (variant),")
    print("  8 (transcripts), 9 (singlecell), 10 (dock), 11 (compound), 12 (targets),")
    print("  13 (pathways), 14 (trials), 17 (design), 18 (critique), 19 (report).")
    print("  Agents 15 and 16 were cut on 2026-11-06 (contract 18.36).")
    print("  `tools <GENE>` reaches the data layers with no database and no model call.")
    return 0 if ok else 1


# `reembed` batches: one embedding call and one commit per batch. The ceiling keeps one failed call from
# throwing away a large amount of paid-for work, and keeps the request under the provider's batch limits.
REEMBED_DEFAULT_BATCH_SIZE = 64
REEMBED_MAX_BATCH_SIZE = 512


def _scalar(row: Any) -> Any:
    """The single value of a one-column row, whether the row arrived as a dict or a tuple."""
    if row is None:
        return None
    return next(iter(row.values())) if isinstance(row, dict) else row[0]


def _chunk_counts(cur: Any) -> tuple[int, int]:
    """(chunks in total, chunks whose embedding is NULL)."""
    cur.execute("SELECT count(*) AS n FROM chunks")
    total = int(_scalar(cur.fetchone()) or 0)
    cur.execute("SELECT count(*) AS n FROM chunks WHERE embedding IS NULL")
    return total, int(_scalar(cur.fetchone()) or 0)


def _pending_chunks(cur: Any, batch_size: int) -> list[tuple[int, str]]:
    """The next batch of chunks that still need an embedding, oldest id first."""
    cur.execute(
        "SELECT id, text FROM chunks WHERE embedding IS NULL ORDER BY id LIMIT %s", (batch_size,)
    )
    rows = cur.fetchall()
    return [(row["id"], row["text"]) if isinstance(row, dict) else (row[0], row[1]) for row in rows]


def _embed_pending(conn: Any, embedder: Any, dim: int, batch_size: int, pending: int) -> int:
    """Embed every chunk with a NULL embedding, one batch per commit; returns how many rows were written.

    Committing per batch is what makes an interrupted run resumable: the rows already written keep their
    vectors and the next run picks up the remaining NULLs. A batch whose vectors are the wrong length is an
    error, not something to store -- Postgres would refuse them anyway, and a silent skip would leave the
    index looking finished.
    """
    from pgvector import Vector

    done = 0
    while True:
        with conn.cursor() as cur:
            batch = _pending_chunks(cur, batch_size)
        conn.commit()  # do not hold a transaction open across the embedding call
        if not batch:
            return done
        vectors = embedder.embed([text for _, text in batch])
        if len(vectors) != len(batch):
            raise RuntimeError(f"embedder returned {len(vectors)} vectors for {len(batch)} chunks")
        with conn.cursor() as cur:
            for (chunk_id, _), vector in zip(batch, vectors, strict=True):
                if len(vector) != dim:
                    raise RuntimeError(f"embedding for chunk {chunk_id} has {len(vector)} dimensions, expected {dim}")
                cur.execute(
                    "UPDATE chunks SET embedding = %s WHERE id = %s",
                    (Vector([float(x) for x in vector]), chunk_id),
                )
        conn.commit()
        done += len(batch)
        print(f"  embedded {done}/{pending} chunk(s), batch size {batch_size}")


def cmd_reembed(args: argparse.Namespace, deps: Deps) -> int:
    """Clear every stored embedding, apply pending migrations, then embed every chunk again in batches.

    Clearing is destructive and irreversible (an embedding is only recoverable by paying to compute it
    again), so it happens only with `--yes`. Without it the command reports the counts it would change and
    exits non-zero, having written nothing.
    """
    settings = deps.settings
    batch_size = args.batch_size
    if not isinstance(batch_size, int) or isinstance(batch_size, bool) or not 1 <= batch_size <= REEMBED_MAX_BATCH_SIZE:
        print(f"--batch-size must be a whole number between 1 and {REEMBED_MAX_BATCH_SIZE}.", file=sys.stderr)
        return 2

    from bioagents.db.connection import connect
    from bioagents.db.migrate import apply_migrations

    # No server-side statement timeout: rebuilding the HNSW index and clearing a large table both run
    # longer than the 30 s default, and being cancelled halfway through a migration helps nobody.
    try:
        conn = connect(settings=settings, statement_timeout_ms=None)
    except Exception as exc:  # noqa: BLE001 - the connection string can carry the password
        print(f"cannot reach Postgres: {type(exc).__name__}: {_safe_detail(exc)}", file=sys.stderr)
        return 2

    try:
        with conn.cursor() as cur:
            total, pending = _chunk_counts(cur)
        stored = total - pending
        with conn.cursor() as cur:
            column_dim = _chunk_embedding_column_dim(cur)
        # A stored vector is only worthless when the column is about to change size. If the column is
        # already the target dimension, the vectors in it are valid and clearing them would pay to embed
        # the same text a second time.
        clearing = column_dim != settings.embedding_dim
        to_embed = total if clearing else pending
        print(f"embedder {settings.embedder}, {settings.embedding_dim} dims")
        print(f"chunks: {total} in total, {stored} with an embedding, {pending} without")
        if not args.yes:
            if clearing:
                print(f"\nchunks.embedding is vector({column_dim}), not vector({settings.embedding_dim}): "
                      f"would clear {stored} embedding(s), apply any pending migration and embed all "
                      f"{total} chunk(s) again in batches of {batch_size}.")
            else:
                print(f"\nchunks.embedding is already vector({column_dim}): would keep the {stored} stored "
                      f"embedding(s) and embed only the {pending} chunk(s) without one, in batches of "
                      f"{batch_size}.")
            print("nothing was changed. re-run with --yes to do it.")
            return 2

        # Built before anything is cleared: a missing key or a dimension mismatch must stop the run while
        # the existing vectors are still there.
        try:
            embedder = _embedder(settings)
        except Exception as exc:  # noqa: BLE001 - an auth error's text can carry part of the key
            print(f"cannot build the embedder: {type(exc).__name__}: {_safe_detail(exc)}", file=sys.stderr)
            print("nothing was changed.", file=sys.stderr)
            return 2
        dim = getattr(embedder, "dim", None)
        if dim != settings.embedding_dim:
            print(f"embedder dim {dim} does not match EMBEDDING_DIM {settings.embedding_dim}; "
                  "nothing was changed.", file=sys.stderr)
            return 2

        if clearing:
            with conn.cursor() as cur:
                cur.execute("UPDATE chunks SET embedding = NULL WHERE embedding IS NOT NULL")
            conn.commit()
            print(f"cleared {stored} embedding(s)")
        else:
            print(f"keeping {stored} stored embedding(s); only the {pending} without one are embedded")

        try:
            applied = apply_migrations(conn)
        except Exception as exc:  # noqa: BLE001 - the operator needs the recovery line, not a traceback
            conn.rollback()
            with conn.cursor() as cur:
                _, still_null = _chunk_counts(cur)
            print(f"\nmigration failed: {type(exc).__name__}: {_safe_detail(exc)}", file=sys.stderr)
            print(f"the embeddings were already cleared, so {still_null} chunk(s) now have none. Fix the "
                  "migration, then re-run `reembed --yes` to embed them.", file=sys.stderr)
            return 1
        print(f"migrations applied now: {', '.join(applied) if applied else 'none (already up to date)'}")

        try:
            written = _embed_pending(conn, embedder, settings.embedding_dim, batch_size, to_embed)
        except Exception as exc:  # noqa: BLE001 - report what is left unembedded rather than a traceback
            conn.rollback()
            with conn.cursor() as cur:
                _, still_null = _chunk_counts(cur)
            print(f"\nembedding failed: {type(exc).__name__}: {_safe_detail(exc)}", file=sys.stderr)
            print(f"{still_null} chunk(s) still have no embedding; re-run `reembed --yes` to continue "
                  "(only the NULL rows are embedded).", file=sys.stderr)
            return 1

        with conn.cursor() as cur:
            _, still_null = _chunk_counts(cur)
        print(f"re-embedded {written} chunk(s); {still_null} still without an embedding")
        return 0 if still_null == 0 else 1
    finally:
        conn.close()


# --------------------------------------------------------------------------------- argument parsing


def _add_no_curate(parser: argparse.ArgumentParser) -> None:
    """`--no-curate` on a subcommand whose agent builds dossier findings (agents 5-13)."""
    parser.add_argument("--no-curate", action="store_true",
                        help="print the report's findings but do not hand them to the curator (agent 4)")


def build_parser() -> argparse.ArgumentParser:
    from bioagents.genomics.ids import DEFAULT_GTEX_DATASET

    parser = argparse.ArgumentParser(
        prog="python -m bioagents",
        description="Run one agent of the Drug Discovery and Research AI Pipeline.",
    )
    parser.add_argument("--env-file", default=None, help="path to .env (default: the repo's)")
    parser.add_argument("--cache-dir", default=None, help="HTTP cache directory (default: .cache/)")
    parser.add_argument("--work-dir", default=None, help="scratch for docking files (default: .work/)")
    parser.add_argument("--log-file", default=None, help="also write the step log as JSON lines here")
    parser.add_argument("--json", action="store_true", help="print the full result as JSON")
    parser.add_argument("--quiet", action="store_true",
                        help="print only the result (no progress note, warnings and errors still shown)")
    parser.add_argument("-v", "--verbose", action="count", default=0,
                        help="-v prints progress logging as it happens (each tool call with its timing, each model API "
                             "request); -vv adds debug logging. The full step log is in --log-file and run_steps")
    subs = parser.add_subparsers(dest="command", required=True)

    doctor = subs.add_parser("doctor", help="check keys, database, migrations, embedder, Vina")
    doctor.set_defaults(func=cmd_doctor)

    reembed = subs.add_parser("reembed",
                              help="clear every stored embedding and embed every chunk again with the "
                                   "configured embedder (needs --yes; use after an embedder change)")
    reembed.add_argument("--yes", action="store_true",
                         help="do it. Without this flag the counts it would change are printed, nothing is "
                              "written, and the exit code is 2")
    reembed.add_argument("--batch-size", type=int, default=REEMBED_DEFAULT_BATCH_SIZE,
                         help=f"chunks per embedding call and per commit, 1-{REEMBED_MAX_BATCH_SIZE} "
                              f"(default: {REEMBED_DEFAULT_BATCH_SIZE})")
    reembed.set_defaults(func=cmd_reembed)

    tools = subs.add_parser("tools", help="call the data layers live (no database, no Claude call)")
    tools.add_argument("gene", help="a gene symbol, e.g. APOE")
    tools.add_argument("--pathways", action="store_true", help="also Reactome pathways")
    tools.add_argument("--trials", action="store_true", help="also ClinicalTrials.gov")
    tools.add_argument("--associations", action="store_true", help="also Open Targets associations")
    tools.add_argument("--condition", default=None, help="disease name for --trials (full name, not an abbreviation)")
    tools.add_argument("--limit", type=int, default=5)
    tools.set_defaults(func=cmd_tools)

    figures = subs.add_parser(
        "figures",
        help="build the four figure kinds from the live sources and write them as SVG and JSON "
             "(no database, no Claude call)",
    )
    figures.add_argument("gene", help="a gene symbol, e.g. APOE")
    figures.add_argument("--out", default="figures", help="directory to write into (default: figures)")
    figures.add_argument("--variant", action="append", default=[],
                         help="a variant for the lollipop, e.g. 'NM_000041.4:c.526C>T'; repeat it")
    figures.add_argument("--numbering", default="hgvs", choices=["hgvs", "genomic", "rsid", "legacy_protein"],
                         help="how --variant is written (default: hgvs)")
    figures.add_argument("--residues", action="append", default=[],
                         help="two residues to measure between, e.g. --residues R176 --residues C130")
    figures.add_argument("--predicted", action="store_true",
                         help="measure on the AlphaFold model rather than an experimental entry, which "
                              "is often a fragment that does not contain the residues asked for")
    figures.add_argument("--gtex-dataset", default=DEFAULT_GTEX_DATASET,
                         help=f"GTEx dataset id (default: {DEFAULT_GTEX_DATASET})")
    figures.add_argument("--tissues", type=int, default=25, help="how many tissues to draw (default: 25)")
    figures.add_argument("--query", default=None,
                         help="PubMed query for the timeline (default: the gene in title or abstract)")
    figures.add_argument("--papers", type=int, default=100,
                         help="how many PubMed records to read for the timeline (default: 100)")
    figures.add_argument("--min-year", type=int, default=2020,
                         help="earliest publication year to read (default: 2020)")
    figures.set_defaults(func=cmd_figures)

    ask = subs.add_parser("ask", help="agents 1-4: answer a question from the literature, with citations")
    ask.add_argument("question")
    ask.add_argument("--gene", default=None, help="gene the question is about")
    ask.add_argument(
        "--ingest",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="pull papers from PubMed first if the index is thin for this gene (default: on)",
    )
    ask.set_defaults(func=cmd_ask)

    variant = subs.add_parser("variant", help="agent 7: a variant's evidence summary")
    variant.add_argument("query", help='e.g. "What is known about APOE C130R?"')
    _add_no_curate(variant)
    variant.set_defaults(func=cmd_variant)

    transcripts = subs.add_parser("transcripts", help="agent 8: isoforms, UTRs, codon usage, folding")
    transcripts.add_argument("gene")
    transcripts.add_argument("question")
    _add_no_curate(transcripts)
    transcripts.set_defaults(func=cmd_transcripts)

    singlecell = subs.add_parser("singlecell", help="agent 9: per-cell-type expression and composition")
    singlecell.add_argument("query")
    _add_no_curate(singlecell)
    singlecell.set_defaults(func=cmd_singlecell)

    genomics = subs.add_parser("genomics", help="agent 5: differential expression on public data")
    genomics.add_argument("gene")
    genomics.add_argument("question")
    genomics.add_argument("--confirm-as", default=None, metavar="NAME",
                          help="confirm the proposed case/control split as this person; without it no "
                               "statistics run and the proposals come back for a human to check")
    _add_no_curate(genomics)
    genomics.set_defaults(func=cmd_genomics)

    structure = subs.add_parser("structure", help="agent 6: check a paper's structural claim")
    structure.add_argument("question")
    structure.add_argument("--site", action="append", metavar="ACC:W123[:frame]",
                           help="a residue the claim is about, in CANONICAL numbering, e.g. P04062:N409 "
                                "(repeatable). Add the frame the paper's own name used as a third part. "
                                "A legacy position is refused by the numbering guard, not silently read.")
    structure.add_argument("--hgnc-id", default=None,
                           help="the gene (e.g. HGNC:4177) the verdicts are filed under. Without it the agent "
                                "still checks the claim but files no dossier finding, so nothing is curated. "
                                "Before curating, HGNC and UniProt must agree that each measured protein "
                                "(an isoform by its canonical accession) belongs to this gene; a verdict "
                                "whose pair fails is dropped, and if the check cannot run nothing is curated")
    _add_no_curate(structure)
    structure.set_defaults(func=cmd_structure)

    dock = subs.add_parser("dock", help="agent 10: dock a library into a box on a real structure")
    dock.add_argument("query")
    dock.add_argument("--smiles", action="append", help="a compound to screen (repeatable)")
    dock.add_argument("--hgnc-id", default=None,
                      help="the gene the scores are filed under. Without it no score is filed (nothing is "
                           "curated); with it, a score is filed only where the gene-filing gate passes (16.15), "
                           "and is curated only when HGNC and UniProt verify the --hgnc-id / --uniprot-id "
                           "pair (if the check cannot run, nothing is curated)")
    dock.add_argument("--uniprot-id", default=None,
                      help="the gene's protein; without it no score is curated, since the pair cannot be checked")
    _add_no_curate(dock)
    dock.set_defaults(func=cmd_dock)

    compound = subs.add_parser("compound", help="agent 11: ChEMBL bioactivity and property rules")
    compound.add_argument("request", help='e.g. "What does ChEMBL record for donepezil?"')
    compound.add_argument("--hgnc-id", default=None,
                          help="gene for a compound-target pairing. Findings are filed only with --hgnc-id AND "
                               "--uniprot-id, and only when HGNC and UniProt verify that exact pair")
    compound.add_argument("--uniprot-id", default=None, help="its protein; the pair is verified first")
    _add_no_curate(compound)
    compound.set_defaults(func=cmd_compound)

    targets = subs.add_parser("targets", help="agent 12: Open Targets evidence ranking")
    targets.add_argument("query")
    _add_no_curate(targets)
    targets.set_defaults(func=cmd_targets)

    pathways = subs.add_parser("pathways", help="agent 13: Reactome membership and STRING network context")
    pathways.add_argument("query")
    _add_no_curate(pathways)
    pathways.set_defaults(func=cmd_pathways)

    trials = subs.add_parser("trials", help="agent 14: the ClinicalTrials.gov landscape for a condition")
    trials.add_argument("question")
    trials.set_defaults(func=cmd_trials)

    design = subs.add_parser("design", help="agent 17: propose an experiment for a hypothesis (a proposal only)")
    design.add_argument("question", help='the hypothesis, e.g. "TREM2 agonism increases microglial phagocytosis '
                                         'of amyloid-beta in human iPSC-derived microglia"')
    design.add_argument("--gene", default=None, metavar="SYMBOL",
                        help="the gene the hypothesis is about (passed as given, not resolved against HGNC)")
    design.set_defaults(func=cmd_design)

    critique = subs.add_parser("critique", help="agent 18: challenge a claim (retraction, citation and wording checks)")
    critique.add_argument("claim", help='e.g. "TREM2 variants such as R47H increase the risk of Alzheimer\'s disease"')
    critique.set_defaults(func=cmd_critique)

    report = subs.add_parser("report", help="agent 19: a cited, reviewed markdown report across the agents "
                                            "(budget about $1, 40 steps, 8 specialist calls)")
    report.add_argument("question", help='e.g. "Is TREM2 a good therapeutic target for Alzheimer\'s disease?"')
    report.add_argument("--out-dir", default=None,
                        help="directory the markdown report is written to (default: the repo's reports/, gitignored)")
    report.set_defaults(func=cmd_report)

    return parser


# Commands that answer at once and print their own lines; every agent command gets a one-line progress note.
_NO_PROGRESS_NOTE = frozenset({"doctor", "tools"})


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    verbosity = int(args.verbose or 0)
    # The default output is for a person (contract 19.16): the result, not the progress log. Progress
    # logging (tool calls with timings, HTTP requests, model loading) appears with -v; -vv adds debug.
    # main() is the process entry point, so the environment defaults below are left in place.
    logging.basicConfig(
        level=logging.DEBUG if verbosity >= 2 else (logging.INFO if verbosity == 1 else logging.WARNING),
        format="%(levelname)s %(name)s: %(message)s",
    )
    if verbosity == 0:
        # Read by the libraries when they load, which is after this point (every agent import is lazy).
        for name, value in (("TQDM_DISABLE", "1"), ("HF_HUB_DISABLE_PROGRESS_BARS", "1"),
                            ("TRANSFORMERS_VERBOSITY", "error"), ("TORCH_CPP_LOG_LEVEL", "ERROR")):
            os.environ.setdefault(name, value)
        # torch prints "Redirects are currently not supported in MacOs" through its own logger at WARNING.
        logging.getLogger("torch.distributed.elastic.multiprocessing.redirects").setLevel(logging.ERROR)
    if args.command not in _NO_PROGRESS_NOTE and not args.quiet and verbosity == 0:
        print(f"running {args.command} ... (this can take a minute; -v shows progress)", file=sys.stderr)
    # `load_settings` defaults to a bare ".env", i.e. relative to the current directory. The CLI must
    # work from anywhere, so resolve the repo's own .env explicitly; passing None would disable it and
    # silently report every key as missing.
    root = Path(__file__).resolve().parents[2]
    env_file = Path(args.env_file) if args.env_file else root / ".env"
    if not env_file.is_file():
        print(f"note: no .env at {env_file}; reading environment variables only.", file=sys.stderr)
    settings = load_settings(env_file)
    # One HTTP client per source for the whole command (ticket T8): the subcommand and, for `report`,
    # every specialist it runs share them, and the `with` closes every connection pool exactly once --
    # on a clean return, on an exception and on Ctrl-C alike.
    with HttpClientPool() as http:
        deps = Deps(
            settings=settings,
            cache_dir=Path(args.cache_dir) if args.cache_dir else root / ".cache",
            work_dir=Path(args.work_dir) if args.work_dir else root / ".work",
            http=http,
        )
        deps.cache_dir.mkdir(parents=True, exist_ok=True)
        deps.work_dir.mkdir(parents=True, exist_ok=True)
        try:
            return int(args.func(args, deps))
        except KeyboardInterrupt:
            print("\ninterrupted", file=sys.stderr)
            return 130
