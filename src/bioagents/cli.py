"""One command that runs any built agent: `python -m bioagents <agent> ...`.

Until now every agent was a Python function whose dependencies had to be wired by hand -- an LLM
client, a connection factory, an embedder, one or more rate-limited HTTP clients, a retrieval session,
a step logger and a cache directory, different for each agent. That is why the agents were testable
only through pytest or a hand-written harness. This module is the wiring, in one place, built from
`.env` through `Settings`.

What it does NOT do: it never changes what an agent decides. Every guard, refusal and citation check
lives in the agent and its tools. This is a front door, not a shortcut past them.

Run `python -m bioagents --help` for the list, or `python -m bioagents <agent> --help` for one agent.
Every run prints the step log (tool, inputs, duration, result -- project rule 6) unless `--quiet`, and
writes the same steps as JSON lines to `--log-file` when asked.

Exit codes, so a scripted run can tell what happened: 0 when the agent answered (including an honest
"nothing relevant found"), 1 when the run did not deliver -- refused by a guard, outside the vetted
menu, out of steps, or failed -- 2 for a configuration or argument problem, and 130 on Ctrl-C. The
classification lives in `_exit_code` below.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import logging
import sys
import uuid
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from bioagents.config import Settings, load_settings

logger = logging.getLogger(__name__)

# Agents 1-14 all have an agentic layer and a subcommand here. Agents 15 and 16 were cut on 2026-11-06
# (contract 18.36) -- their guard layers had no data layer and both data layers were blocked on
# owner-only approvals and accounts -- so there is no subcommand for either, and none is coming.
# `tools` is the one subcommand that needs neither the database nor an embedder: it calls a few tool
# layers directly against the live APIs, which is the cheapest way to see that a data source works.


@dataclass(frozen=True)
class Deps:
    """Everything an agent might need, built once and shared by the subcommands that use it."""

    settings: Settings
    cache_dir: Path
    work_dir: Path


def _utcnow_id() -> str:
    return uuid.uuid4().hex[:12]


def _build_logger(run_id: str, log_file: str | None, quiet: bool) -> Any:
    """A StepLogger writing to stdout (unless quiet) and to a JSONL file when one is named."""
    from bioagents.steplog import JsonlSink, MemorySink, StepLogger

    sinks: list[Any] = [MemorySink()]
    if log_file:
        sinks.append(JsonlSink(Path(log_file)))
    return StepLogger(run_id=run_id, sinks=sinks)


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
    """The embedder `Settings.embedder` selects: local bge by default, OpenAI if asked."""
    from bioagents.retrieval.embedder import make_embedder

    return make_embedder(settings)


def _http_cache(deps: Deps, name: str) -> Any:
    """A disk cache under the cache directory, one subdirectory per source."""
    from bioagents.genomics.cache import HttpCache

    path = deps.cache_dir / name
    path.mkdir(parents=True, exist_ok=True)
    return HttpCache(path)


def _identity_http(deps: Deps) -> Any:
    """The client that may reach HGNC and UniProt. A bare `GenomicsHTTPClient` may not: its host
    allow-list does not include UniProt, which surfaces only as "UniProt could not be read" and leaves
    a gene/protein pair unchecked rather than failing loudly."""
    from bioagents.genomics.ids import identity_http_client

    return identity_http_client(settings=deps.settings, cache=_http_cache(deps, "identity"))


def _genomics_http(deps: Deps, name: str = "genomics") -> Any:
    from bioagents.genomics.cache import GenomicsHTTPClient

    return GenomicsHTTPClient(
        cache=_http_cache(deps, name),
        contact_email=deps.settings.ncbi_email,
        ncbi_api_key=deps.settings.ncbi_api_key,
    )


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

    path = deps.cache_dir / "structure"
    path.mkdir(parents=True, exist_ok=True)
    return StructureHttp(deps.settings.ncbi_email, cache=ResponseCache(path))


def _session() -> Any:
    from bioagents.retrieval.session import RetrievalSession

    return RetrievalSession()


def _llm(settings: Settings) -> Any:
    """The real Claude client, wrapped in the retry policy (rule 3)."""
    from bioagents.llm.anthropic_client import AnthropicClient
    from bioagents.llm.retry import RetryingClient

    return RetryingClient(AnthropicClient())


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
# These models are large (a trials landscape or a docking screen is deeply nested), so the default
# output caps how much of one field it shows and points at `--json`, which stays the exact output.
_MAX_ITEMS = 10          # list entries shown per field
_MAX_LINES = 14          # lines shown per entry, and per nested blob
_MAX_DEPTH = 2           # how deep a nested model is expanded field by field before it is dumped
_ONE_LINE_CHARS = 100    # a small dict or model is shown as compact JSON on one line, not pretty-printed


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


def _as_text(value: Any) -> str:
    """A string, or JSON: compact while it fits on a line, pretty-printed when it does not."""
    if isinstance(value, str):
        return value
    dump = value.model_dump(mode="json") if hasattr(value, "model_dump") else value
    if isinstance(dump, (str, int, float, bool)) or dump is None:
        return str(value)
    compact = json.dumps(dump, default=str)
    if len(compact) <= _ONE_LINE_CHARS:
        return compact
    return json.dumps(dump, indent=2, default=str)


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


def _print_field(name: str, value: Any, depth: int = 0, max_lines: int | None = _MAX_LINES) -> None:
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
        print(f"\n{pad}{name}:")
        _print_fields(value, depth + 1)
        return
    text = _as_text(value)
    if "\n" in text:
        print(f"\n{pad}{name}:")
        print(_clip(_indent(text, 2 * (depth + 1)), max_lines, pad + "  "))
    else:
        print(f"{pad}{name}: {text}")


def _print_fields(result: Any, depth: int = 0) -> None:
    names = _field_names(result)
    head = [n for n in _HEAD_FIELDS if n in names]
    rest = [n for n in names if n not in head]
    values = {n: getattr(result, n, None) for n in names}
    # One-line fields first, `status` and `message` at the top of them; then the blocks, qualifiers
    # first. A field is never dropped: every name in `names` is in exactly one of the two passes.
    inline = [n for n in head + rest if not _needs_block(values[n], depth)]
    blocks = [n for n in head if n not in inline]
    blocks += [n for n in _QUALIFIER_FIELDS if n in rest and n not in inline]
    blocks += [n for n in rest if n not in inline and n not in blocks]
    for name in inline + blocks:
        # The head fields are never clipped: the explanation of a failed run is the whole output.
        max_lines = None if name in _HEAD_FIELDS else _MAX_LINES
        _print_field(name, values[name], depth, max_lines)


def _print_result(result: Any, as_json: bool) -> None:
    """Show the agent's answer. `--json` prints the model dump so nothing is lost to formatting."""
    if as_json:
        dump = result.model_dump(mode="json") if hasattr(result, "model_dump") else result
        print(json.dumps(dump, indent=2, default=str))
        return

    if _field_names(result):
        print()
        _print_fields(result)
        return
    # Not a model: a dict, a string, whatever an agent handed back. Show all of it.
    status = getattr(result, "status", None)
    if status is not None:
        print(f"\nstatus: {status}")
    print(_indent(result))


def _indent(value: Any, width: int = 2) -> str:
    text = value if isinstance(value, str) else json.dumps(
        value.model_dump(mode="json") if hasattr(value, "model_dump") else value, indent=2, default=str
    )
    pad = " " * width
    return "\n".join(pad + line for line in str(text).splitlines())


# Exit codes. Every agent subcommand used to `return 0` whatever happened, so a script could not tell
# a refusal or a timeout from an answer. The three sets below are the union of the `status` Literals
# declared by the eleven report models a subcommand can return -- `PipelineResult` (pipeline.py),
# `VariantReport`, `TranscriptReport`, `SingleCellReport`, `GenomicReport`, `StructureReport`,
# `DockingReport`, `MedchemReport`, `TargetPrioritisationReport`, `PathwayAnalysisReport`,
# `TrialsReport` -- and nothing else. A status none of them declares today is treated as a failure,
# never as a silent success, so a new value has to be classified here deliberately.
_STATUS_OK = frozenset({"ok"})
# The agent did its job and reported honestly that there was nothing to report (project rule 5), or
# that the numbers it got cannot support a conclusion. Not a failure.
_STATUS_NOTHING = frozenset({"not_found", "uninformative"})
# The run did not do what was asked: a guard refused it, the request is outside the vetted menu, the
# loop hit `max_steps`, or a call failed.
_STATUS_FAILED = frozenset({"refused", "unsupported", "max_steps", "error"})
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


# --------------------------------------------------------------------------------- the subcommands


def cmd_ask(args: argparse.Namespace, deps: Deps) -> int:
    """Agents 1-4: ingest literature if thin, retrieve, answer with citations, curate findings."""
    from bioagents.agents.pipeline import ask
    from bioagents.literature.ncbi import NCBIClient

    if not deps.settings.ncbi_email:
        print("NCBI_EMAIL must be set in .env (NCBI requires a contact address).", file=sys.stderr)
        return 2
    run_id = _utcnow_id()
    step_logger = _build_logger(run_id, args.log_file, args.quiet)
    result = ask(
        _llm(deps.settings),
        _conn_factory(deps.settings),
        NCBIClient(deps.settings.ncbi_email),
        _embedder(deps.settings),
        args.question,
        settings=deps.settings,
        gene=args.gene,
        ingest_if_thin=args.ingest,
        logger=step_logger,
    )
    _print_result(result, args.json)
    return _exit_code(result)


def cmd_variant(args: argparse.Namespace, deps: Deps) -> int:
    """Agent 7: a variant's evidence summary. ClinVar's own classification is quoted, never ours."""
    from bioagents.agents.variant_interpreter import interpret_variant
    from bioagents.variants.gnomad import GnomadHTTPClient

    result = interpret_variant(
        _llm(deps.settings),
        _conn_factory(deps.settings),
        _embedder(deps.settings),
        _genomics_http(deps),
        GnomadHTTPClient(cache=_http_cache(deps, "gnomad")),
        args.query,
        settings=deps.settings,
        session=_session(),
        logger=_build_logger(_utcnow_id(), args.log_file, args.quiet),
        structure_http=_structure_http(deps),
    )
    _print_result(result, args.json)
    return _exit_code(result)


def cmd_transcripts(args: argparse.Namespace, deps: Deps) -> int:
    """Agent 8: UTRs, isoforms, codon usage, RNA folding, tissue isoform usage."""
    from bioagents.agents.transcript_analyst import analyse_transcripts

    result = analyse_transcripts(
        _llm(deps.settings),
        _conn_factory(deps.settings),
        _embedder(deps.settings),
        _genomics_http(deps),
        _identity_http(deps),
        args.question,
        args.gene,
        settings=deps.settings,
        session=_session(),
        cache_dir=deps.cache_dir / "transcripts",
        structure_http=_structure_http(deps),
        logger=_build_logger(_utcnow_id(), args.log_file, args.quiet),
    )
    _print_result(result, args.json)
    return _exit_code(result)


def cmd_singlecell(args: argparse.Namespace, deps: Deps) -> int:
    """Agent 9: per-cell-type expression and composition, using the dataset authors' own labels."""
    from bioagents.agents.singlecell_analyst import analyse_single_cell

    result = analyse_single_cell(
        _llm(deps.settings),
        _conn_factory(deps.settings),
        _embedder(deps.settings),
        _genomics_http(deps),
        _genomics_http(deps, "cellxgene"),
        args.query,
        settings=deps.settings,
        session=_session(),
        cache_dir=deps.cache_dir / "singlecell",
        logger=_build_logger(_utcnow_id(), args.log_file, args.quiet),
    )
    _print_result(result, args.json)
    return _exit_code(result)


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

    result = analyse_genomics(
        _llm(deps.settings),
        _conn_factory(deps.settings),
        _embedder(deps.settings),
        _genomics_http(deps),
        args.question,
        gene=args.gene,
        settings=deps.settings,
        session=_session(),
        cache_dir=deps.cache_dir / "genomics",
        confirm=confirm,
        logger=_build_logger(_utcnow_id(), args.log_file, args.quiet),
    )
    _print_result(result, args.json)
    proposals = getattr(result, "proposals", None)
    if proposals and not args.confirm_as:
        print("\n  group splits proposed but NOT confirmed, so no statistics ran:")
        for proposal in proposals:
            print(f"    {getattr(proposal, 'proposal_id', proposal)}")
        print("  re-run with --confirm-as 'Your Name' to take responsibility for a split.")
    return _exit_code(result)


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

    result = validate_structural_claim(
        _llm(deps.settings),
        _conn_factory(deps.settings),
        _embedder(deps.settings),
        _structure_http(deps),
        args.question,
        settings=deps.settings,
        session=_session(),
        cache_dir=deps.cache_dir / "structure",
        sites=tuple(sites),
        hgnc_id=args.hgnc_id,
        logger=_build_logger(_utcnow_id(), args.log_file, args.quiet),
    )
    _print_result(result, args.json)
    # The `numbering_checks` records used to be echoed here because the printer's hardcoded field list
    # hid them; it prints every field of the report now, so the echo would only repeat them as reprs.
    return _exit_code(result)


def cmd_dock(args: argparse.Namespace, deps: Deps) -> int:
    """Agent 10: dock a compound library into a box on a real structure, with a redock control."""
    from bioagents.agents.docking_agent import run_docking_screen
    from bioagents.compounds.chembl import compounds_http_client

    if deps.settings.vina_binary is None:
        print("VINA_BINARY is not set in .env; every docking tool will refuse.", file=sys.stderr)
        return 2
    result = run_docking_screen(
        _llm(deps.settings),
        _conn_factory(deps.settings),
        _embedder(deps.settings),
        _structure_http(deps),
        compounds_http_client(deps.settings, cache=_http_cache(deps, "chembl")),
        args.query,
        settings=deps.settings,
        session=_session(),
        work_dir=deps.work_dir / "docking",
        library=tuple(args.smiles or ()),
        hgnc_id=args.hgnc_id,
        uniprot_id=args.uniprot_id,
        logger=_build_logger(_utcnow_id(), args.log_file, args.quiet),
    )
    _print_result(result, args.json)
    return _exit_code(result)


def cmd_compound(args: argparse.Namespace, deps: Deps) -> int:
    """Agent 11: ChEMBL bioactivity, property rules, CNS/brain-penetration heuristics."""
    from bioagents.agents.medchem import analyse_compound
    from bioagents.compounds.chembl import compounds_http_client

    result = analyse_compound(
        _llm(deps.settings),
        _conn_factory(deps.settings),
        _embedder(deps.settings),
        compounds_http_client(deps.settings, cache=_http_cache(deps, "chembl")),
        args.request,
        settings=deps.settings,
        session=_session(),
        gene_hgnc_id=args.hgnc_id,
        gene_uniprot_id=args.uniprot_id,
        identity_http=_identity_http(deps),
        logger=_build_logger(_utcnow_id(), args.log_file, args.quiet),
    )
    _print_result(result, args.json)
    return _exit_code(result)


def cmd_targets(args: argparse.Namespace, deps: Deps) -> int:
    """Agent 12: Open Targets evidence ranking, every association with its datatype breakdown."""
    from bioagents.agents.target_prioritiser import prioritise_targets
    from bioagents.compounds.chembl import compounds_http_client
    from bioagents.targets.opentargets import opentargets_http_client

    result = prioritise_targets(
        _llm(deps.settings),
        _conn_factory(deps.settings),
        _embedder(deps.settings),
        opentargets_http_client(cache=_http_cache(deps, "opentargets")),
        _identity_http(deps),
        args.query,
        settings=deps.settings,
        session=_session(),
        logger=_build_logger(_utcnow_id(), args.log_file, args.quiet),
        chembl_http=compounds_http_client(deps.settings, cache=_http_cache(deps, "chembl")),
    )
    _print_result(result, args.json)
    return _exit_code(result)


def cmd_pathways(args: argparse.Namespace, deps: Deps) -> int:
    """Agent 13: which pathways a gene is listed in, and its STRING neighbourhood.

    Three separate HTTP clients, and they are not interchangeable: `reactome_analysis_client` is the
    one that can reach the AnalysisService (`reactome_http_client` alone cannot, so enrichment would
    fail), `string_http_client` is pinned to the version-12-5 host, and the identity client is the one
    allowed to reach HGNC. Each gets its own cache directory so one source's bodies cannot be served
    for another's.
    """
    from bioagents.agents.pathway_analyst import analyse_pathways
    from bioagents.pathways.enrich import reactome_analysis_client
    from bioagents.pathways.string_db import string_http_client

    result = analyse_pathways(
        _llm(deps.settings),
        _conn_factory(deps.settings),
        _embedder(deps.settings),
        reactome_analysis_client(cache=_http_cache(deps, "reactome")),
        string_http_client(cache=_http_cache(deps, "string")),
        _identity_http(deps),
        args.query,
        settings=deps.settings,
        session=_session(),
        logger=_build_logger(_utcnow_id(), args.log_file, args.quiet),
    )
    _print_result(result, args.json)
    return _exit_code(result)


def cmd_trials(args: argparse.Namespace, deps: Deps) -> int:
    """Agent 14: the registered-trial landscape for a condition.

    `ctgov_http_client` is allow-listed to clinicaltrials.gov only and carries that host's slower rate
    limit; a general genomics client would be refused when the tools are built, which is deliberate --
    the wrong client otherwise surfaces as "the registry could not be read".

    Remember what this answers: a registry record is what a sponsor entered, never a result. A
    terminated trial is reported with its `whyStopped` text as recorded, and an uninformative reason
    classifies as `unclear` -- never as a drug that failed.
    """
    from bioagents.agents.trials_analyst import analyse_trials
    from bioagents.trials.ctgov import ctgov_http_client

    result = analyse_trials(
        _llm(deps.settings),
        _conn_factory(deps.settings),
        _embedder(deps.settings),
        ctgov_http_client(cache=_http_cache(deps, "ctgov")),
        args.question,
        settings=deps.settings,
        session=_session(),
        logger=_build_logger(_utcnow_id(), args.log_file, args.quiet),
    )
    _print_result(result, args.json)
    return _exit_code(result)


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

        rhttp = reactome_http_client(cache=_http_cache(deps, "reactome"))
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
        from bioagents.trials import ct_data_version, ctgov_http_client, search_studies

        thttp = ctgov_http_client(cache=_http_cache(deps, "ctgov"))
        version = ct_data_version(thttp)
        print(f"\n  ClinicalTrials.gov API {version.api_version}, snapshot {version.data_timestamp}")
        if args.condition:
            page = search_studies(thttp, condition=args.condition, max_studies=args.limit)
            print(f"    query {args.condition!r}: totalCount {page.provenance.total_count}")
            for study in page.studies[: args.limit]:
                print(f"      {study.nct_id}  {study.overall_status}  phases={list(study.declared_phases)}")

    if args.associations:
        from bioagents.targets.opentargets import opentargets_http_client, target_profile

        ohttp = opentargets_http_client(cache=_http_cache(deps, "opentargets"))
        profile = target_profile(ohttp, identity.ensembl_id, max_associations=args.limit)
        if profile is None:
            print("\n  Open Targets does not list this target")
        else:
            print(f"\n  Open Targets release {profile.release}, {profile.associations_total} association(s)")
            for assoc in profile.associations[: args.limit]:
                breakdown = ", ".join(f"{d.id}={d.score:.3f}" for d in assoc.datatype_scores)
                print(f"      {assoc.score:.3f}  {assoc.disease_name}   [{breakdown}]")
    return 0


def _safe_detail(exc: BaseException, limit: int = 90) -> str:
    """One short line about a failure, with anything secret-shaped masked first.

    `Settings.dsn()` puts the Postgres password into the connection string, and an API key can reach a
    client's error text, so a raw exception message is not safe to print. `redact_default` is the
    project's masking helper (rule 8); it masks `user:password@host`, `sk-...` and `Bearer ...`.
    Masking happens before the truncation, so a cut cannot leave half a secret behind.
    """
    from bioagents.steplog import redact_default

    return str(redact_default(str(exc)))[:limit]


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
        vector = embedder.embed_documents(["Amyloid precursor protein is cleaved by beta secretase."])
        line("embed", len(vector[0]) == settings.embedding_dim, f"{len(vector[0])} dims")
        if hasattr(embedder, "max_tokens"):
            print(f"       token window     {embedder.max_tokens}")
    except Exception as exc:  # noqa: BLE001
        line("embed", False, f"{type(exc).__name__}: {_safe_detail(exc)}")

    print("\nagents with an agentic layer: 1-4 (ask), 5 (genomics), 6 (structure), 7 (variant),")
    print("  8 (transcripts), 9 (singlecell), 10 (dock), 11 (compound), 12 (targets),")
    print("  13 (pathways), 14 (trials).")
    print("  Agents 15 and 16 were cut on 2026-11-06 (contract 18.36); 17-19 are not started.")
    print("  `tools <GENE>` reaches the data layers with no database and no model call.")
    return 0 if ok else 1


# --------------------------------------------------------------------------------- argument parsing


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m bioagents",
        description="Run one agent of the Drug Discovery and Research AI Pipeline.",
    )
    parser.add_argument("--env-file", default=None, help="path to .env (default: the repo's)")
    parser.add_argument("--cache-dir", default=None, help="HTTP cache directory (default: .cache/)")
    parser.add_argument("--work-dir", default=None, help="scratch for docking files (default: .work/)")
    parser.add_argument("--log-file", default=None, help="also write the step log as JSON lines here")
    parser.add_argument("--json", action="store_true", help="print the full result as JSON")
    parser.add_argument("--quiet", action="store_true", help="do not print step lines as they happen")
    parser.add_argument("-v", "--verbose", action="store_true", help="debug logging")
    subs = parser.add_subparsers(dest="command", required=True)

    doctor = subs.add_parser("doctor", help="check keys, database, migrations, embedder, Vina")
    doctor.set_defaults(func=cmd_doctor)

    tools = subs.add_parser("tools", help="call the data layers live (no database, no Claude call)")
    tools.add_argument("gene", help="a gene symbol, e.g. APOE")
    tools.add_argument("--pathways", action="store_true", help="also Reactome pathways")
    tools.add_argument("--trials", action="store_true", help="also ClinicalTrials.gov")
    tools.add_argument("--associations", action="store_true", help="also Open Targets associations")
    tools.add_argument("--condition", default=None, help="disease name for --trials (full name, not an abbreviation)")
    tools.add_argument("--limit", type=int, default=5)
    tools.set_defaults(func=cmd_tools)

    ask = subs.add_parser("ask", help="agents 1-4: answer a question from the literature, with citations")
    ask.add_argument("question")
    ask.add_argument("--gene", default=None, help="gene the question is about")
    ask.add_argument("--ingest", action="store_true", help="pull papers first if the index is thin")
    ask.set_defaults(func=cmd_ask)

    variant = subs.add_parser("variant", help="agent 7: a variant's evidence summary")
    variant.add_argument("query", help='e.g. "What is known about APOE C130R?"')
    variant.set_defaults(func=cmd_variant)

    transcripts = subs.add_parser("transcripts", help="agent 8: isoforms, UTRs, codon usage, folding")
    transcripts.add_argument("gene")
    transcripts.add_argument("question")
    transcripts.set_defaults(func=cmd_transcripts)

    singlecell = subs.add_parser("singlecell", help="agent 9: per-cell-type expression and composition")
    singlecell.add_argument("query")
    singlecell.set_defaults(func=cmd_singlecell)

    genomics = subs.add_parser("genomics", help="agent 5: differential expression on public data")
    genomics.add_argument("gene")
    genomics.add_argument("question")
    genomics.add_argument("--confirm-as", default=None, metavar="NAME",
                          help="confirm the proposed case/control split as this person; without it no "
                               "statistics run and the proposals come back for a human to check")
    genomics.set_defaults(func=cmd_genomics)

    structure = subs.add_parser("structure", help="agent 6: check a paper's structural claim")
    structure.add_argument("question")
    structure.add_argument("--site", action="append", metavar="ACC:W123[:frame]",
                           help="a residue the claim is about, in CANONICAL numbering, e.g. P04062:N409 "
                                "(repeatable). Add the frame the paper's own name used as a third part. "
                                "A legacy position is refused by the numbering guard, not silently read.")
    structure.add_argument("--hgnc-id", default=None, help="needed only to write dossier findings")
    structure.set_defaults(func=cmd_structure)

    dock = subs.add_parser("dock", help="agent 10: dock a library into a box on a real structure")
    dock.add_argument("query")
    dock.add_argument("--smiles", action="append", help="a compound to screen (repeatable)")
    dock.add_argument("--hgnc-id", default=None)
    dock.add_argument("--uniprot-id", default=None)
    dock.set_defaults(func=cmd_dock)

    compound = subs.add_parser("compound", help="agent 11: ChEMBL bioactivity and property rules")
    compound.add_argument("request", help='e.g. "What does ChEMBL record for donepezil?"')
    compound.add_argument("--hgnc-id", default=None, help="gene for a compound-target pairing")
    compound.add_argument("--uniprot-id", default=None, help="its protein; the pair is verified first")
    compound.set_defaults(func=cmd_compound)

    targets = subs.add_parser("targets", help="agent 12: Open Targets evidence ranking")
    targets.add_argument("query")
    targets.set_defaults(func=cmd_targets)

    pathways = subs.add_parser("pathways", help="agent 13: Reactome membership and STRING network context")
    pathways.add_argument("query")
    pathways.set_defaults(func=cmd_pathways)

    trials = subs.add_parser("trials", help="agent 14: the ClinicalTrials.gov landscape for a condition")
    trials.add_argument("question")
    trials.set_defaults(func=cmd_trials)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else (logging.WARNING if args.quiet else logging.INFO),
        format="%(levelname)s %(name)s: %(message)s",
    )
    # `load_settings` defaults to a bare ".env", i.e. relative to the current directory. The CLI must
    # work from anywhere, so resolve the repo's own .env explicitly; passing None would disable it and
    # silently report every key as missing.
    root = Path(__file__).resolve().parents[2]
    env_file = Path(args.env_file) if args.env_file else root / ".env"
    if not env_file.is_file():
        print(f"note: no .env at {env_file}; reading environment variables only.", file=sys.stderr)
    settings = load_settings(env_file)
    deps = Deps(
        settings=settings,
        cache_dir=Path(args.cache_dir) if args.cache_dir else root / ".cache",
        work_dir=Path(args.work_dir) if args.work_dir else root / ".work",
    )
    deps.cache_dir.mkdir(parents=True, exist_ok=True)
    deps.work_dir.mkdir(parents=True, exist_ok=True)
    try:
        return int(args.func(args, deps))
    except KeyboardInterrupt:
        print("\ninterrupted", file=sys.stderr)
        return 130
