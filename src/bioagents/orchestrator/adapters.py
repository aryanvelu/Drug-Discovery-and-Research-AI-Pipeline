"""Specialist adapters for agent 19 (contract 19.3): run one existing agent, ledger what it verified.

Each adapter calls the specialist's own entry point with the clients `bioagents.cli` builds for that
agent's subcommand (the CLI's construction helpers are imported, not copied; agent 6's `--site` parsing is
inline in the CLI, so `_parse_site` below mirrors it), except agents 7, 8 and 9, which get their own
host-limited clients (`variant_http_client` + `gnomad_http_client`, `make_transcripts_client`,
`make_cellxgene_client`, as `gene_profile.make_profile_clients` builds them): the generic genomics client the
CLI passes them cannot reach their hosts (found in agent 19's first live run). Nothing here re-implements a specialist:
every guard, refusal and citation check stays in the agent. The adapter then turns what the report
carries into ledger entries:

- a literature claim's quote citation -> `chunk_ref` (chunk id + verbatim quote), tier `literature`;
- a literature claim's metadata citation -> `metadata` (`document:<id>#<field>`), tier `literature`;
- a statement about a tool result tiered `database` -> `metadata`, tier `database`;
- a statement, verdict or score tiered `computational_prediction` (or with no tier of its own: agent 9's
  cell-type claims, agent 10's score claims, agent 12's assessments) -> `computation`;
- agent 17's plan numbers (its checked statements, the sample size, the effect size) -> `computation` on the
  design tool result each rests on;
- agent 18's critique items -> `critique` (unverified: the ledger has no code check for them yet). The critic
  adds no facts, so its counter-evidence is not ledgered; its verdict, blockers and items (`review_items`) go on
  the AgentResult.

Every entry is verified in code at once (`ledger.verify`) and stays in the ledger either way; the
orchestrator cites only verified ones. Raw tool outputs the reports also carry (agent 9 and 11 `results`,
agent 12 `rankings`, agent 13 memberships, agent 14 landscapes) are not ledgered: a model-written
statement about them is, and only after the specialist's guard accepted it.

HTTP clients are the process's, not the specialist's (ticket T8): every client above comes from the
CLI's `_*_http` helpers, which hand out one client -- one connection pool -- per source from
`Deps.http` when the run has one, so eight specialists share one set of clients instead of building
(and leaking) one set each. `run_specialist` holds a lease on the pool for the length of each specialist, so
the clients cannot be closed under a running one. Nothing about a request changes: same hosts, same
headers, same per-host spacing, same retries, same caches.

Runs: the specialist logs into the orchestrator's run (its steps are relayed to the orchestrator's step
logger, so they land under that run id in order), its findings carry that run id, and they go to agent 4
through the CLI's `curate_findings`, as every CLI run does (19's rule: specialists' findings still go
through agent 4). A refusal is a normal `AgentResult`. Its `usage` holds the specialist's token counts per
model, and `cost_usd` an estimate from them at `Settings.model_prices_usd_per_mtok` (None when the specialist
made no model call, or used a model with no price).
"""
from __future__ import annotations

import logging
from collections.abc import Callable, Iterable, Sequence
from contextlib import nullcontext
from dataclasses import dataclass
from typing import Any

from pydantic import ValidationError

from bioagents.cli import (
    Deps,
    _cellxgene_http,
    _chembl_http,
    _conn_factory,
    _ctgov_http,
    _embedder,
    _final_run_status,
    _genomics_http,
    _gnomad_http,
    _http_cache,  # kept: the adapters no longer build caches themselves, but callers reach it through here
    _identity_http,
    _llm,
    _opentargets_http,
    _reactome_http,
    _safe_detail,
    _session,
    _string_http,
    _structure_http,
    _transcripts_http,
    _variant_http,
    check_gene_protein_pairs,
    curate_findings,
    structure_finding_protein,
)
from bioagents.orchestrator import ledger
from bioagents.orchestrator.models import (
    AgentResult,
    NewLedgerEntry,
    SpecialistName,
    SpecialistTask,
    step_usage,
)
from bioagents.steplog import MemorySink, StepLogger, StepRecord

logger = logging.getLogger(__name__)

_SUMMARY_CHARS = 300
_DETAIL_CHARS = 200
_PREDICTION = "computational_prediction"


@dataclass(frozen=True)
class SpecialistEnv:
    """What every adapter needs, built once per orchestrator run.

    `step_logger` is the orchestrator run's logger: its `run_id` must be a `runs` row, because ledger
    entries, the specialist's findings and its relayed steps all reference it.
    """

    deps: Deps
    conn_factory: Callable[[], Any]
    embedder: Any
    llm: Any
    step_logger: StepLogger
    curate: bool = True


def make_env(deps: Deps, step_logger: StepLogger, *, llm: Any | None = None,
             conn_factory: Callable[[], Any] | None = None, embedder: Any | None = None,
             curate: bool = True) -> SpecialistEnv:
    """A SpecialistEnv with the CLI's real clients for anything not passed in (tests pass fakes)."""
    return SpecialistEnv(
        deps=deps,
        conn_factory=conn_factory if conn_factory is not None else _conn_factory(deps.settings),
        embedder=embedder if embedder is not None else _embedder(deps.settings),
        llm=llm if llm is not None else _llm(deps.settings),
        step_logger=step_logger,
        curate=curate,
    )


# ------------------------------------------------------------------------------------ step relay


class _RelaySink:
    """Re-logs each specialist step on the orchestrator's logger, so it gets that run's next step index."""

    def __init__(self, parent: StepLogger) -> None:
        self._parent = parent

    def write(self, record: StepRecord) -> None:
        self._parent.log(record.kind, record.name, record.inputs, output=record.output, error=record.error,
                         duration_ms=record.duration_ms, meta=record.meta)


class _LockedEmbedder:
    """One shared embedder, entered by one caller at a time (ticket T21, for concurrently dispatched specialists).

    The specialists of one report share the process's embedder: by default `LocalEmbedder`, one in-process
    bge/torch model, whose `encode` and `tokenizer` were written for one caller (and whose threading
    guarantees neither sentence-transformers nor this project documents). Nothing about a call changes here:
    same method, same arguments, same result, in each specialist's own order. Callers are only kept from
    entering the model at the same moment.

    Attribute access is forwarded, so `getattr(embedder, "embed_query", None)` (`retrieval/search.py:131`) and
    `getattr(embedder, "count_tokens", None)` (`ingest/chunker.py:222`) still find the method on an embedder
    that has one -- and still find nothing on one that does not (`OpenAIEmbedder`, `FakeEmbedder`), because
    the inner object's own `AttributeError` is what propagates.
    """

    def __init__(self, inner: Any, lock: Any) -> None:
        self._inner = inner
        self._lock = lock

    def __getattr__(self, name: str) -> Any:
        value = getattr(self._inner, name)  # an AttributeError here is the inner embedder's own answer
        if not callable(value):
            return value

        def guarded(*args: Any, **kwargs: Any) -> Any:
            with self._lock:
                return value(*args, **kwargs)

        return guarded


def locked_embedder(embedder: Any, lock: Any) -> Any:
    """`embedder` with every call serialised by `lock`; the embedder itself when there is no lock."""
    return embedder if lock is None else _LockedEmbedder(embedder, lock)


_USAGE_KEYS = ("input_tokens", "output_tokens", "cache_read_tokens", "cache_write_tokens")


def _add_usage(total: dict[str, int], usage: Any) -> None:
    if isinstance(usage, dict):
        for key in _USAGE_KEYS:
            value = usage.get(key)
            total[key] += value if isinstance(value, int) and not isinstance(value, bool) else 0


def _usage(records: Sequence[StepRecord]) -> dict[str, int]:
    """Token counts summed over the specialist's model calls (from each llm step's meta)."""
    total = dict.fromkeys(_USAGE_KEYS, 0)
    for record in records:
        if record.kind == "llm":
            _add_usage(total, record.meta.get("usage"))
    return total


def _ran_tools(records: Sequence[StepRecord]) -> frozenset[str]:
    """Tools that returned without error during the specialist's run."""
    return frozenset(r.name for r in records if r.kind == "tool" and r.error is None)


# ------------------------------------------------------------------------------- the entry points
#
# One function per specialist, each the body of the matching `cmd_*` in cli.py with `args` replaced by
# the checked task. A function returns the specialist's report, or an AgentResult when the CLI itself
# would have stopped before calling the agent (agent 10 without VINA_BINARY, a malformed agent 6 site).


def _call_literature_qa(env: SpecialistEnv, task: SpecialistTask, log: StepLogger) -> Any:
    from bioagents.agents.literature_qa import answer_question

    return answer_question(env.llm, env.conn_factory, env.embedder, task.question, settings=env.deps.settings,
                           session=_session(), logger=log, gene_id=task.hgnc_id)


def _call_genomics(env: SpecialistEnv, task: SpecialistTask, log: StepLogger) -> Any:
    from bioagents.agents.genomic_analyst import analyse_genomics

    def confirm(proposal: Any) -> str | None:
        """The human confirmation step (13.1, 18.13): only a name given in the task confirms a split."""
        if task.confirm_as is None:
            return None
        logger.info("confirming group split %s as %r", getattr(proposal, "proposal_id", "?"), task.confirm_as)
        return task.confirm_as

    deps = env.deps
    return analyse_genomics(env.llm, env.conn_factory, env.embedder, _genomics_http(deps), task.question,
                            gene=task.gene or "", settings=deps.settings, session=_session(),
                            cache_dir=deps.cache_dir / "genomics", confirm=confirm, logger=log)


def _parse_site(raw: str) -> Any:
    """`ACCESSION:W123[:frame]` as a ClaimSite, mirroring cli.cmd_structure (ValueError on a bad site)."""
    from bioagents.agents.structure_validator import ClaimSite

    parts = raw.split(":", 2)
    if len(parts) < 2 or len(parts[1]) < 2:
        raise ValueError(f"bad site {raw!r}: expected ACCESSION:W123 or ACCESSION:W123:frame")
    accession, residue = parts[0], parts[1]
    try:
        position = int(residue[1:])
    except ValueError as exc:
        raise ValueError(f"bad site {raw!r}: {residue[1:]!r} is not a position") from exc
    kwargs: dict[str, Any] = {"uniprot_id": accession, "wild_type": residue[0], "position": position}
    if len(parts) == 3 and parts[2]:
        kwargs["numbering_frame"] = parts[2]
    try:
        return ClaimSite(**kwargs)
    except ValidationError as exc:
        fields = sorted({str(err["loc"][0]) for err in exc.errors() if err.get("loc")})
        raise ValueError(f"bad site {raw!r}: invalid {', '.join(fields) or 'site'}") from exc


def _call_structure(env: SpecialistEnv, task: SpecialistTask, log: StepLogger) -> Any:
    from bioagents.agents.structure_validator import validate_structural_claim

    try:
        sites = tuple(_parse_site(raw) for raw in task.sites)
    except ValueError as exc:
        return AgentResult(agent="structure", status="error", summary="the task's sites could not be read",
                           error=str(exc))
    deps = env.deps
    return validate_structural_claim(env.llm, env.conn_factory, env.embedder, _structure_http(deps),
                                     task.question, settings=deps.settings, session=_session(),
                                     cache_dir=deps.cache_dir / "structure", sites=sites, hgnc_id=task.hgnc_id,
                                     logger=log)


def _call_variant(env: SpecialistEnv, task: SpecialistTask, log: StepLogger) -> Any:
    from bioagents.agents.variant_interpreter import interpret_variant

    # Agent 7's own clients (as gene_profile.make_profile_clients builds them): the variant client reaches the
    # normalisers, ClinVar, Ensembl and dbSNP, and gnomAD's client is spaced by Settings.gnomad_min_interval_s,
    # which the variant tools check before they are built. The generic genomics client passes neither check.
    deps = env.deps
    return interpret_variant(env.llm, env.conn_factory, env.embedder, _variant_http(deps), _gnomad_http(deps),
                             task.question, settings=deps.settings, session=_session(), logger=log,
                             structure_http=_structure_http(deps))


def _call_transcripts(env: SpecialistEnv, task: SpecialistTask, log: StepLogger) -> Any:
    from bioagents.agents.transcript_analyst import analyse_transcripts

    # `http` must be agent 8's transcripts client (Ensembl REST, NCBI FTP, GTEx; make_transcript_tools); the
    # generic genomics client cannot reach Ensembl. Its cache is kept apart from the background directory.
    deps = env.deps
    return analyse_transcripts(env.llm, env.conn_factory, env.embedder, _transcripts_http(deps),
                               _identity_http(deps),
                               task.question, gene=task.gene or "", settings=deps.settings, session=_session(),
                               cache_dir=deps.cache_dir / "transcripts", structure_http=_structure_http(deps),
                               logger=log)


def _call_singlecell(env: SpecialistEnv, task: SpecialistTask, log: StepLogger) -> Any:
    from bioagents.agents.singlecell_analyst import analyse_single_cell

    # `cxg_http` must reach the CELLxGENE curation API, which the generic genomics client's host list lacks.
    deps = env.deps
    return analyse_single_cell(env.llm, env.conn_factory, env.embedder, _genomics_http(deps),
                               _cellxgene_http(deps), task.question,
                               settings=deps.settings,
                               session=_session(), cache_dir=deps.cache_dir / "singlecell", logger=log)


def _call_dock(env: SpecialistEnv, task: SpecialistTask, log: StepLogger) -> Any:
    from bioagents.agents.docking_agent import run_docking_screen

    deps = env.deps
    if deps.settings.vina_binary is None:
        # The CLI stops here too. Agent 10 runs on local Vina only; there is no cloud path to fall back to.
        return AgentResult(agent="dock", status="refused",
                           summary="VINA_BINARY is not set, so agent 10 (local Vina only) did not run")
    return run_docking_screen(env.llm, env.conn_factory, env.embedder, _structure_http(deps),
                              _chembl_http(deps),
                              task.question, settings=deps.settings, session=_session(),
                              work_dir=deps.work_dir / "docking", library=tuple(task.smiles),
                              hgnc_id=task.hgnc_id, uniprot_id=task.uniprot_id, logger=log)


def _call_compound(env: SpecialistEnv, task: SpecialistTask, log: StepLogger) -> Any:
    from bioagents.agents.medchem import analyse_compound

    deps = env.deps
    return analyse_compound(env.llm, env.conn_factory, env.embedder, _chembl_http(deps),
                            task.question, settings=deps.settings, session=_session(),
                            gene_hgnc_id=task.hgnc_id, gene_uniprot_id=task.uniprot_id,
                            identity_http=_identity_http(deps), logger=log)


def _call_targets(env: SpecialistEnv, task: SpecialistTask, log: StepLogger) -> Any:
    from bioagents.agents.target_prioritiser import prioritise_targets

    deps = env.deps
    return prioritise_targets(env.llm, env.conn_factory, env.embedder, _opentargets_http(deps),
                              _identity_http(deps), task.question, settings=deps.settings, session=_session(),
                              logger=log, chembl_http=_chembl_http(deps))


def _call_pathways(env: SpecialistEnv, task: SpecialistTask, log: StepLogger) -> Any:
    from bioagents.agents.pathway_analyst import analyse_pathways

    deps = env.deps
    return analyse_pathways(env.llm, env.conn_factory, env.embedder, _reactome_http(deps), _string_http(deps),
                            _identity_http(deps),
                            task.question, settings=deps.settings, session=_session(), logger=log)


def _call_trials(env: SpecialistEnv, task: SpecialistTask, log: StepLogger) -> Any:
    from bioagents.agents.trials_analyst import analyse_trials

    deps = env.deps
    return analyse_trials(env.llm, env.conn_factory, env.embedder, _ctgov_http(deps),
                          task.question, settings=deps.settings, session=_session(), logger=log)


# Agents 17 and 18 have no CLI subcommand yet, so these two are built from their entry points' own defaults.


def _call_design(env: SpecialistEnv, task: SpecialistTask, log: StepLogger) -> Any:
    from bioagents.agents.experiment_designer import design_experiment

    return design_experiment(env.llm, env.conn_factory, env.embedder, task.question, gene=task.gene,
                             settings=env.deps.settings, session=_session(), logger=log)


def _call_critique(env: SpecialistEnv, task: SpecialistTask, log: StepLogger) -> Any:
    from bioagents.agents.hypothesis_critic import critique

    # A report (statements with citations) when the task carries statements, else `question` is the claim.
    target: Any = ([s.model_dump() for s in task.statements] if task.statements else task.question)
    # critic_http=None: agent 18 builds its Crossref + Europe PMC client from settings (mailto = NCBI_EMAIL).
    return critique(env.llm, env.conn_factory, env.embedder, target, settings=env.deps.settings,
                    session=_session(), logger=log, critic_http=None)


# --------------------------------------------------------------------- report -> ledger entries


def _clip(text: Any, limit: int) -> str:
    value = " ".join(str(text or "").split())
    return value if len(value) <= limit else value[: limit - 3] + "..."


def _citation_entries(statement: str, citations: Iterable[Any], producer: str) -> list[NewLedgerEntry]:
    """One literature entry per citation of a guarded statement: chunk_ref for a quote, metadata for a record field."""
    entries = []
    for citation in citations or ():
        if citation.kind == "quote":
            entries.append(NewLedgerEntry(kind="chunk_ref", source_ref=f"chunk:{citation.chunk_id}",
                                          claim_text=statement, quote=citation.quote, evidence_tier="literature",
                                          produced_by=producer))
        else:
            entries.append(NewLedgerEntry(kind="metadata", source_ref=f"document:{citation.document_id}#{citation.field}",
                                          claim_text=statement, quote=citation.value, evidence_tier="literature",
                                          produced_by=producer))
    return entries


def _claim_entries(report: Any, producer: str) -> list[NewLedgerEntry]:
    entries = []
    for claim in getattr(report, "claims", None) or ():
        entries.extend(_citation_entries(claim.statement, claim.citations, producer))
    return entries


def _tool_entry(statement: str, tool: str, detail: Any, tier: str, producer: str) -> NewLedgerEntry | None:
    """A statement resting on one tool result: metadata if database-tier, computation if a prediction."""
    detail_text = _clip(detail, _DETAIL_CHARS) if detail else ""
    source_ref = f"tool:{tool}" + (f":{detail_text}" if detail_text else "")
    if tier == "database":
        return NewLedgerEntry(kind="metadata", source_ref=source_ref, claim_text=statement,
                              evidence_tier="database", produced_by=producer)
    if tier == _PREDICTION:
        return NewLedgerEntry(kind="computation", source_ref=source_ref, claim_text=statement,
                              evidence_tier=_PREDICTION, produced_by=producer)
    logger.warning("%s statement from tool %s has tier %r; not ledgered", producer, tool, tier)
    return None


def _results(report: Any, producer: str, detail_attr: str | None = "target") -> list[NewLedgerEntry]:
    """Agents 5, 6, 8: `results` of ToolStatement (tool, [target,] statement, evidence_tier)."""
    entries = []
    for item in getattr(report, "results", None) or ():
        detail = getattr(item, detail_attr, None) if detail_attr else None
        entry = _tool_entry(item.statement, item.tool, detail, item.evidence_tier, producer)
        if entry is not None:
            entries.append(entry)
    return entries


def _extract_literature_qa(report: Any, producer: str) -> list[NewLedgerEntry]:
    return _claim_entries(report, producer)


def _extract_genomics(report: Any, producer: str) -> list[NewLedgerEntry]:
    return _claim_entries(report, producer) + _results(report, producer)


def _extract_transcripts(report: Any, producer: str) -> list[NewLedgerEntry]:
    return _claim_entries(report, producer) + _results(report, producer)


def _extract_structure(report: Any, producer: str) -> list[NewLedgerEntry]:
    entries = _claim_entries(report, producer) + _results(report, producer, detail_attr=None)
    for verdict in report.verdicts or ():
        # Verdicts are decided in code from evaluate_claim results; the confidence goes with the wording.
        text = f"{verdict.wording} [verdict {verdict.verdict}, confidence {verdict.confidence}]"
        detail = f"{verdict.structure_kind}:{verdict.structure_identifier}"
        entry = _tool_entry(text, "evaluate_claim", detail, _PREDICTION, producer)
        if entry is not None:
            entries.append(entry)
    return entries


def _extract_variant(report: Any, producer: str) -> list[NewLedgerEntry]:
    entries = _claim_entries(report, producer)
    evidence = getattr(report, "evidence", None)
    if evidence is None:
        return entries
    for item in evidence.items or ():
        entry = _tool_entry(item.statement, "summarise_evidence", f"{evidence.variant.hgvs_g}:{item.source}",
                            item.tier, producer)
        if entry is not None:
            entries.append(entry)
    return entries


def _extract_singlecell(report: Any, producer: str) -> list[NewLedgerEntry]:
    entries = _claim_entries(report, producer)
    for claim in report.cell_type_claims or ():
        # Expression summarised per author cell type by our own code: a computation, not a database fact.
        detail = f"{claim.handle_id}:{claim.gene}:{claim.cell_type}"
        entry = _tool_entry(claim.statement, claim.source_tool, detail, _PREDICTION, producer)
        if entry is not None:
            entries.append(entry)
        entries.extend(_citation_entries(claim.statement, claim.citations, producer))
    return entries


def _extract_dock(report: Any, producer: str) -> list[NewLedgerEntry]:
    entries = _claim_entries(report, producer)
    for claim in report.score_claims or ():
        entry = _tool_entry(claim.statement, claim.source_tool, f"{claim.receptor}:{claim.inchikey}", _PREDICTION,
                            producer)
        if entry is not None:
            entries.append(entry)
    return entries


def _medchem_tiers(report: Any) -> dict[str, str]:
    """Each tool's tier as its own results recorded it; a tool with no single database tier counts as a prediction."""
    seen: dict[str, set[str]] = {}
    for result in getattr(report, "results", None) or ():
        if isinstance(result, dict) and isinstance(result.get("tool"), str):
            seen.setdefault(result["tool"], set()).add(str(result.get("evidence_tier")))
    return {tool: ("database" if tiers == {"database"} else _PREDICTION) for tool, tiers in seen.items()}


def _extract_compound(report: Any, producer: str) -> list[NewLedgerEntry]:
    entries = _claim_entries(report, producer)
    tiers = _medchem_tiers(report)
    for claim in report.compound_claims or ():
        detail = claim.inchikey or claim.target_chembl_id
        entry = _tool_entry(claim.statement, claim.source_tool, detail, tiers.get(claim.source_tool, _PREDICTION),
                            producer)
        if entry is not None:
            entries.append(entry)
        entries.extend(_citation_entries(claim.statement, claim.citations, producer))
    return entries


def _target_pair_label(report: Any, target: str, disease_id: str) -> str:
    """`SYMBOL / disease name (disease id)` for one assessed pair, from the run's own ranked row when there is one.

    The model's assessment text often omits which pair it is about; the ledger entry must not, or the report
    cannot say which target-disease pair a score refers to."""
    from bioagents.agents.target_prioritiser import find_ranked_row

    row = find_ranked_row(getattr(report, "rankings", None) or (), target=target, disease_id=disease_id)
    if row is None:
        return f"{target} / {disease_id}"
    symbol = row.target_symbol or target
    name = row.disease_name.strip()
    return f"{symbol} / {name} ({row.disease_id})" if name else f"{symbol} / {row.disease_id}"


def _extract_targets(report: Any, producer: str) -> list[NewLedgerEntry]:
    entries = _claim_entries(report, producer)
    for item in report.assessments or ():
        # A reading of our own ranking, whose weights are uncalibrated: a computation. The claim names its pair.
        text = f"{_target_pair_label(report, item.target, item.disease_id)}: {item.statement}"
        entry = _tool_entry(text, "rank_targets", f"{item.target}:{item.disease_id}", _PREDICTION, producer)
        if entry is not None:
            entries.append(entry)
        entries.extend(_citation_entries(item.statement, item.citations, producer))
    return entries


def _extract_pathways(report: Any, producer: str) -> list[NewLedgerEntry]:
    entries = _claim_entries(report, producer)
    for item in report.pathway_statements or ():
        entry = _tool_entry(item.statement, item.source_tool, item.reference_id, item.evidence_tier, producer)
        if entry is not None:
            entries.append(entry)
        entries.extend(_citation_entries(item.statement, item.citations, producer))
    return entries


def _extract_trials(report: Any, producer: str) -> list[NewLedgerEntry]:
    entries = _claim_entries(report, producer)
    for item in report.statements or ():
        entry = _tool_entry(item.statement, item.tool, item.nct_id, item.evidence_tier, producer)
        if entry is not None:
            entries.append(entry)
    return entries


def _extract_design(report: Any, producer: str) -> list[NewLedgerEntry]:
    """Agent 17: literature claims, plus the plan's numbers as computations on the design tool that produced them.

    The plan's statements were checked by agent 17 against one tool result each (row-scoped, 17.6); the sample
    size sentence is written here from the plan's own checked fields, so its numbers are exactly the plan's.
    """
    entries = _claim_entries(report, producer)
    plan = getattr(report, "plan", None)
    if plan is None:
        return entries
    results = getattr(report, "results", None) or ()
    tools = {result.result_id: result.tool for result in results}
    outputs = {result.result_id: getattr(result, "output", None) or {} for result in results}
    sample_text = (f"Proposed sample size (computational prediction, nothing has been run): n_biological "
                   f"{plan.n_biological} and n_technical {plan.n_technical}, from {plan.sample_size_tool} result "
                   f"{plan.sample_size_result_id}.")
    # Per group or in total: the sample-size result says which (power: n_meaning; RNA-seq approximation: per group).
    sample = outputs.get(plan.sample_size_result_id, {})
    if sample.get("n_meaning"):
        sample_text += f" n_biological counts {sample['n_meaning']}"
        if sample.get("n_biological_total") is not None:
            sample_text += f"; n_biological_total {sample['n_biological_total']}"
        sample_text += "."
    elif sample.get("n_per_group") is not None and sample.get("n_total") is not None:
        sample_text += f" n_biological counts biological replicates per group; n_total {sample['n_total']}."
    candidates = [(sample_text, plan.sample_size_tool, plan.sample_size_result_id)]
    effect = plan.effect_size
    if effect.effect_size_result_id and effect.effect_size_result_id in tools:
        candidates.append((effect.statement, tools[effect.effect_size_result_id], effect.effect_size_result_id))
    # An effect size with no usable result of its own is not ledgered under the sample-size result.
    for statement in plan.statements or ():
        tool = tools.get(statement.result_ref)
        if tool is None:
            logger.warning("agent 17 statement names result %r, which is not among its results; not ledgered",
                           statement.result_ref)
            continue
        candidates.append((statement.statement, tool, statement.result_ref))
    for text, tool, result_id in candidates:
        if not any(ch.isalnum() for ch in text or ""):
            continue
        entry = _tool_entry(text, tool, result_id, _PREDICTION, producer)
        if entry is not None:
            entries.append(entry)
    return entries


def _critique_source_ref(item: Any) -> str:
    return f"agent18:statement:{item.statement_index}:{item.check}:{item.severity}:{item.origin}"


def _extract_critique(report: Any, producer: str) -> list[NewLedgerEntry]:
    """Agent 18: one `critique` entry per item. The critic adds no facts, so its counter-evidence is not ledgered."""
    entries = []
    for item in getattr(report, "items", None) or ():
        text = item.finding.strip() or f"{item.check} check, severity {item.severity}"
        if item.required_fix.strip():
            text += f" Required fix: {item.required_fix.strip()}"
        entries.append(NewLedgerEntry(kind="critique", source_ref=_critique_source_ref(item),
                                      claim_text=_clip(text, 3900), evidence_tier=_PREDICTION, produced_by=producer))
    return entries


def critique_blockers(report: Any) -> list[str]:
    """Every blocker item of an agent 18 result, as `statement <i> (<check>): <finding>`."""
    return [f"statement {item.statement_index} ({item.check}): {_clip(item.finding, _SUMMARY_CHARS)}"
            for item in getattr(report, "items", None) or () if item.severity == "blocker"]


def critique_review_items(report: Any) -> list[dict[str, Any]]:
    """Every item of an agent 18 result as a plain dict, with the text of the statement it refers to (19.13)."""
    statements = list(getattr(report, "statements", None) or ())
    items: list[dict[str, Any]] = []
    for item in getattr(report, "items", None) or ():
        index = item.statement_index
        in_range = isinstance(index, int) and 0 <= index < len(statements)
        statement = str(getattr(statements[index], "text", "") or "") if in_range else ""
        items.append({"statement_index": index, "statement": statement, "check": str(item.check),
                      "severity": str(item.severity), "finding": str(item.finding),
                      "required_fix": str(getattr(item, "required_fix", "") or ""),
                      "origin": str(getattr(item, "origin", "") or "")})
    return items


_Call = Callable[[SpecialistEnv, SpecialistTask, StepLogger], Any]
_Extract = Callable[[Any, str], list[NewLedgerEntry]]

ADAPTERS: dict[str, tuple[_Call, _Extract]] = {
    "literature_qa": (_call_literature_qa, _extract_literature_qa),
    "genomics": (_call_genomics, _extract_genomics),
    "structure": (_call_structure, _extract_structure),
    "variant": (_call_variant, _extract_variant),
    "transcripts": (_call_transcripts, _extract_transcripts),
    "singlecell": (_call_singlecell, _extract_singlecell),
    "dock": (_call_dock, _extract_dock),
    "compound": (_call_compound, _extract_compound),
    "targets": (_call_targets, _extract_targets),
    "pathways": (_call_pathways, _extract_pathways),
    "trials": (_call_trials, _extract_trials),
    "design": (_call_design, _extract_design),
    "critique": (_call_critique, _extract_critique),
}


# ------------------------------------------------------------------------------------- one call


def write_ledger(conn_factory: Callable[[], Any], run_id: str, entries: Sequence[NewLedgerEntry],
                 ran_tools: frozenset[str]) -> tuple[list[int], int]:
    """Append and verify every entry in one transaction; (ids in order, how many passed). All or nothing."""
    if not entries:
        return [], 0
    conn = conn_factory()
    try:
        ids, passed = [], 0
        for entry in entries:
            entry_id = ledger.append(conn, run_id, entry)
            passed += ledger.verify(conn, entry_id, ran_tools=ran_tools).verified
            ids.append(entry_id)
        conn.commit()
        return ids, passed
    except Exception:
        conn.rollback()
        raise
    finally:
        try:
            conn.close()
        except Exception as exc:  # noqa: BLE001 - a failed close must not undo a committed write
            logger.warning("closing the ledger connection failed: %s", type(exc).__name__)


def _summary(agent: str, report: Any, n_entries: int, n_verified: int) -> str:
    message = _clip(getattr(report, "message", ""), _SUMMARY_CHARS)
    text = f"{agent}: {getattr(report, 'status', '?')}; {n_entries} ledger entries, {n_verified} verified"
    return f"{text}. {message}" if message else text


def _protein_of(task: SpecialistTask) -> Callable[[Any], str | None] | None:
    """The CLI's gene/protein pair source for agents 6 and 10 (cmd_structure, cmd_dock); None for the rest."""
    if task.agent == "structure":
        return structure_finding_protein  # the accession each verdict measured
    if task.agent == "dock":
        return lambda _finding: task.uniprot_id  # every score is filed for the task's protein
    return None


def _curate(env: SpecialistEnv, task: SpecialistTask, report: Any) -> None:
    """Hand the report's findings to agent 4 as the CLI does; a failure is logged there, never raised.

    As in cli._curate_report: only a run whose final status is ok (cli._final_run_status) is curated, and
    agent 6 and 10 findings go only after their (HGNC id, protein) pair passes cli.check_gene_protein_pairs;
    a pair check that cannot run curates nothing (fail closed).
    """
    findings = getattr(report, "findings", None)
    if not findings or not env.curate:
        return
    run_status = _final_run_status(report)
    if run_status != "ok":
        env.step_logger.log("guard", "curate", {"findings": len(findings)},
                            output={"outcome": "skipped", "reason": f"the run ended {run_status}, not ok"})
        return

    def identity_http() -> Any:
        return _identity_http(env.deps)

    protein_of = _protein_of(task)
    if protein_of is not None:
        checked = check_gene_protein_pairs(findings, protein_of, identity_http, env.step_logger)
        if isinstance(checked, str):
            env.step_logger.log("guard", "curate", {"findings": len(findings)},
                                output={"outcome": "skipped", "reason": checked})
            return
        findings = checked[0]
        if not findings:
            return
    curate_findings(env.conn_factory, env.embedder, findings, env.step_logger, identity_http=identity_http)


def _detail(exc: BaseException) -> str:
    """`TypeName: masked detail`, or only the type name when the exception's text cannot be read."""
    try:
        detail = _safe_detail(exc)
    except Exception:  # noqa: BLE001 - a hostile __str__ must not escape run_specialist
        return type(exc).__name__
    return f"{type(exc).__name__}: {detail}"


def _task_inputs(task: SpecialistTask) -> dict[str, Any]:
    return task.model_dump(exclude_defaults=True)


def _http_lease(deps: Deps) -> Any:
    """Hold the process's HTTP clients open for one specialist (ticket T8), or nothing when there is no pool.

    The specialists share one client per source, so a specialist must not be able to finish while another
    is mid-request, nor may the pool be closed under a running one: the lease defers the close until the
    last specialist has returned. With no pool each specialist builds (and leaks) its own clients, as before.
    """
    pool = deps.http
    return nullcontext(None) if pool is None else pool.lease()


def run_specialist(env: SpecialistEnv, task: SpecialistTask) -> AgentResult:
    """Run one specialist on a checked task and ledger what it verified. Never raises for a specialist failure."""
    task = SpecialistTask.model_validate(task.model_dump())  # rule 4, even for a model built without validation
    agent: SpecialistName = task.agent
    call, extract = ADAPTERS[agent]
    memory = MemorySink()
    child = StepLogger(run_id=env.step_logger.run_id, sinks=[memory, _RelaySink(env.step_logger)])
    with _http_lease(env.deps), env.step_logger.timed("guard", f"specialist:{agent}", _task_inputs(task)) as step:
        result = _run(env, task, call, extract, child, memory)
        result = _with_usage(env, result, memory.records)
        step.set_output({"status": result.status, "ledger_ids": result.ledger_ids, "steps": result.steps,
                         "error": result.error, "usage": _usage(memory.records), "cost_usd": result.cost_usd})
    return result


def _with_usage(env: SpecialistEnv, result: AgentResult, records: Sequence[StepRecord]) -> AgentResult:
    """The result with its per-model token usage, and a cost estimate when the specialist made a model call.

    `step_usage` prices each model call on its own prompt (the shared implementation, also used by the API's
    `usage_from_steps`): pricing a model's summed tokens read a tiered price at the wrong tier and could
    overstate a specialist 5x (ticket T15). `cost_usd` stays None, never 0.0, when there was no model call
    or a model has no price -- agent 19 fails closed on an unknown cost.
    """
    counted = step_usage(records, env.deps.settings.model_prices_usd_per_mtok)
    return result.model_copy(update={"usage": counted.by_model, "cost_usd": counted.cost_usd})


def _run(env: SpecialistEnv, task: SpecialistTask, call: _Call, extract: _Extract, child: StepLogger,
         memory: MemorySink) -> AgentResult:
    agent = task.agent
    try:
        report = call(env, task, child)
    except Exception as exc:  # noqa: BLE001 - entry points return failures as a status; this is wiring failing
        logger.warning("specialist %s raised %s", agent, type(exc).__name__)
        return AgentResult(agent=agent, status="error", summary=f"{agent} could not be run",
                           steps=_llm_steps(memory.records), error=_detail(exc))
    if isinstance(report, AgentResult):
        return report
    status = str(getattr(report, "status", "error"))
    error = (_clip(getattr(report, "message", ""), _SUMMARY_CHARS) or "error") if status == "error" else None
    ids: list[int] = []
    passed = 0
    run_status = "ok" if status == "answered" else _final_run_status(report)  # "answered" is agent 2's ok
    if run_status != "ok":
        # As _curate: an error / max_steps / refused report's claims never become citable ledger entries.
        env.step_logger.log("guard", "ledger", {"agent": agent},
                            output={"outcome": "skipped", "reason": f"the run ended {run_status}, not ok"})
    else:
        try:
            entries = extract(report, agent)
            ids, passed = write_ledger(env.conn_factory, env.step_logger.run_id, entries,
                                       _ran_tools(memory.records))
        except Exception as exc:  # noqa: BLE001 - the specialist's answer stands; its entries are not recorded
            logger.warning("ledger write for %s failed: %s", agent, type(exc).__name__)
            error = f"ledger write failed ({_detail(exc)})"
    _curate(env, task, report)
    verdict = getattr(report, "verdict", None) if agent == "critique" else None
    blockers = critique_blockers(report) if agent == "critique" else []
    review_items = critique_review_items(report) if agent == "critique" else []
    return AgentResult(agent=agent, status=status, summary=_summary(agent, report, len(ids), passed),
                       ledger_ids=ids, cost_usd=None, steps=_llm_steps(memory.records), error=error,
                       verdict=verdict, blockers=blockers, review_items=review_items)


def _llm_steps(records: Sequence[StepRecord]) -> int:
    """How many model calls the specialist made."""
    return sum(1 for record in records if record.kind == "llm")
