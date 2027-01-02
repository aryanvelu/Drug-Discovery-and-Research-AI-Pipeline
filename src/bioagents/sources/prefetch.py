"""Fetch a gene's external sources before a specialist asks for them.

A report spends its first seconds deciding what to do -- a routing call, a specialist shortlist, a plan --
and during those seconds nothing is being fetched. The sources a gene question ends up needing are known
before the plan is: whatever the plan says, a question about TREM2 needs TREM2's identifiers, and almost
any gene-level task then needs Open Targets, Reactome, STRING or ChEMBL for that gene. Fetching them while
the planner is thinking moves that time off the report's critical path, and the fetch is spaced, retried
and cached exactly as the specialist's own would be -- it IS the specialist's own call, made early:

* the same client, from the same pool slot, with the same host allow-list, spacing, retries and caches;
* the same data-layer function the specialist's tool calls, with the same arguments;
* the result is thrown away. The cache entry is the product: both caches now hold the body, so the
  specialist's call answers from disk instead of from the network.

Nothing here is evidence and nothing here reaches the model. A prefetch that fails is not a failure of the
report: the specialist makes the call itself, slowly, exactly as it did before. Each job is therefore
recorded as an outcome and never raised.

Why these five. They are the gene-keyed lookups: give them a symbol and they answer. ClinicalTrials.gov
is keyed by a spelled-out disease, gnomAD and the variant normalisers by a variant, and GEO/GTEx by a
dataset -- none of which a gene symbol supplies, so none of them is prefetched here. All of them still
read and write `source_cache`, so a second question about the same gene reuses whatever the first one
fetched for itself.
"""
from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable, Sequence
from contextlib import nullcontext
from dataclasses import dataclass
from typing import Any, Final, Literal

from bioagents.sources.cache import SourceCache, current_gene

logger = logging.getLogger(__name__)

# The gene-keyed sources a prefetch warms, in the order one gene's jobs run. `identity` is first because
# the other four need the identifiers it resolves (Ensembl gene id, UniProt accession).
PREFETCH_SOURCES: Final[tuple[str, ...]] = ("identity", "opentargets", "reactome", "chembl", "string")

# At most this many genes from one question are prefetched. A question naming more is a question whose
# plan cannot run them all anyway (a report runs 2-3 specialists), and every candidate symbol costs an
# HGNC lookup whether or not it turns out to be a gene.
MAX_PREFETCH_GENES: Final = 3

PrefetchStatus = Literal["ok", "skipped", "failed"]


@dataclass(frozen=True)
class PrefetchOutcome:
    """What one (gene, source) prefetch did. `skipped` means the gene had no identifier that source needs."""

    gene: str
    source: str
    status: PrefetchStatus
    detail: str
    duration_ms: int


def _identity(clients: Any, symbol: str) -> tuple[Any, str]:
    from bioagents.genomics.ids import resolve_gene_identity

    identity = resolve_gene_identity(clients.identity, symbol)
    if identity is None:
        return None, "HGNC resolved no single gene for this term"
    return identity, f"{identity.hgnc_id} {identity.symbol}"


def _opentargets(clients: Any, identity: Any) -> str:
    from bioagents.targets.opentargets import target_profile

    if not identity.ensembl_id:
        return ""
    profile = target_profile(clients.opentargets, identity.ensembl_id)
    return "not listed by Open Targets" if profile is None else "target profile fetched"


def _reactome(clients: Any, identity: Any) -> str:
    from bioagents.pathways.reactome import pathways_for_uniprot

    if not identity.uniprot_ids:
        return ""
    pathways = pathways_for_uniprot(clients.reactome_content, identity.uniprot_ids[0])
    return f"{len(pathways)} pathway(s)"


def _chembl(clients: Any, identity: Any) -> str:
    from bioagents.compounds.chembl import target_records

    if not identity.uniprot_ids:
        return ""
    records = target_records(clients.chembl, identity.uniprot_ids[0])
    return f"{len(records)} ChEMBL target(s)"


def _string(clients: Any, identity: Any) -> str:
    from bioagents.pathways.string_db import interaction_partners, resolve_string_ids

    # max_unmapped_fraction=1.0: a symbol STRING does not know is an empty prefetch, not a refusal. The
    # specialist's own call keeps its refusal, because it is the one whose answer a reader sees.
    mapping = resolve_string_ids(clients.string, [identity.symbol], max_unmapped_fraction=1.0)
    if not mapping.string_ids:
        return "STRING does not map this symbol"
    edges = interaction_partners(clients.string, mapping.string_ids)
    return f"{len(edges)} edge(s)"


# One function per gene-keyed source, taking the clients and the resolved identity.
_JOBS: Final[dict[str, Callable[[Any, Any], str]]] = {
    "opentargets": _opentargets,
    "reactome": _reactome,
    "chembl": _chembl,
    "string": _string,
}


@dataclass
class _Clients:
    """The pooled clients one prefetch uses, built through the CLI's own helpers."""

    identity: Any
    opentargets: Any
    reactome_content: Any
    chembl: Any
    string: Any


def _build_clients(deps: Any) -> _Clients:
    """The clients from `deps`' pool: the same slots, and so the same objects, the specialists get."""
    from bioagents.cli import _chembl_http, _http_cache, _identity_http, _opentargets_http, _shared, _string_http
    from bioagents.pathways.reactome import reactome_http_client

    return _Clients(
        identity=_identity_http(deps),
        opentargets=_opentargets_http(deps),
        # The content service, not the analysis service: `pathways_for_uniprot` is a content-service call.
        # Same slot name and same cache directory the CLI uses for it.
        reactome_content=_shared(deps, "reactome_content",
                                 lambda: reactome_http_client(cache=_http_cache(deps, "reactome"))),
        chembl=_chembl_http(deps),
        string=_string_http(deps),
    )


class GenePrefetch:
    """Warms both caches for the genes a question names, on its own threads, while the report plans.

    `start` returns at once. The report never waits for it: `wait` exists for a caller that wants the
    outcomes (the benchmark, and the step log at the end of a run). One thread per gene, each fetching
    that gene's sources in order, so a gene's five jobs stay inside one host's spacing rather than
    racing each other through it.
    """

    def __init__(self, deps: Any, *, db: SourceCache | None = None,
                 clients: Any | None = None, clock: Callable[[], float] = time.monotonic) -> None:
        self._deps = deps
        self._db = db
        self._clients = clients
        self._clock = clock
        self._lock = threading.Lock()
        self._threads: list[threading.Thread] = []
        self._outcomes: list[PrefetchOutcome] = []

    @property
    def outcomes(self) -> list[PrefetchOutcome]:
        """What has finished so far, in completion order."""
        with self._lock:
            return list(self._outcomes)

    def start(self, genes: Sequence[str], *, limit: int = MAX_PREFETCH_GENES) -> tuple[str, ...]:
        """Begin prefetching each of the first `limit` distinct genes; the genes actually started.

        Never raises: a prefetch that cannot even be set up leaves the report to fetch for itself.
        """
        wanted: list[str] = []
        for raw in genes:
            symbol = (raw or "").strip()
            if symbol and symbol not in wanted:
                wanted.append(symbol)
            if len(wanted) >= max(0, limit):
                break
        if not wanted:
            return ()
        try:
            clients = self._clients if self._clients is not None else _build_clients(self._deps)
        except Exception as exc:  # noqa: BLE001 - no clients: the specialists build their own, as before
            logger.warning("gene prefetch could not build its clients (%s)", type(exc).__name__)
            return ()
        for symbol in wanted:
            thread = threading.Thread(target=self._run_gene, args=(clients, symbol), daemon=True,
                                      name=f"prefetch-{symbol}")
            thread.start()
            with self._lock:
                self._threads.append(thread)
        logger.info("prefetching sources for %s", ", ".join(wanted))
        return tuple(wanted)

    def wait(self, timeout_s: float | None = None) -> list[PrefetchOutcome]:
        """Wait up to `timeout_s` for the running prefetches, then return the outcomes so far."""
        deadline = None if timeout_s is None else self._clock() + timeout_s
        with self._lock:
            threads = list(self._threads)
        for thread in threads:
            remaining = None if deadline is None else max(0.0, deadline - self._clock())
            thread.join(remaining)
        return self.outcomes

    # ------------------------------------------------------------------------------- internals

    def _lease(self) -> Any:
        """Hold the client pool open for the length of this thread's jobs, as a specialist does.

        Without it a command that finishes while a prefetch is still fetching closes the very clients it
        is fetching through. The pool defers a close until the last lease is released, so the command
        still returns at once; only the closing waits.
        """
        pool = getattr(self._deps, "http", None)
        if pool is None:
            return nullcontext()
        try:
            return pool.lease()
        except Exception as exc:  # noqa: BLE001 - a closing pool: fetch on, a closed client is just a failure
            logger.debug("the prefetch could not lease the client pool (%s)", type(exc).__name__)
            return nullcontext()

    def _run_gene(self, clients: Any, symbol: str) -> None:
        """One gene's jobs, in `PREFETCH_SOURCES` order, on this thread. Swallows everything."""
        with self._lease(), current_gene(symbol):
            started = self._clock()
            try:
                identity, detail = _identity(clients, symbol)
            except Exception as exc:  # noqa: BLE001 - see the module docstring: a prefetch never fails a run
                self._record(symbol, "identity", "failed", type(exc).__name__, started)
                return
            if identity is None:
                self._record(symbol, "identity", "skipped", detail, started)
                return
            self._record(symbol, "identity", "ok", detail, started)
            for source, job in _JOBS.items():
                started = self._clock()
                try:
                    detail = job(clients, identity)
                except Exception as exc:  # noqa: BLE001
                    self._record(symbol, source, "failed", type(exc).__name__, started)
                    continue
                if not detail:
                    self._record(symbol, source, "skipped", "the gene has no identifier this source needs",
                                 started)
                    continue
                self._record(symbol, source, "ok", detail, started)

    def _record(self, gene: str, source: str, status: PrefetchStatus, detail: str, started: float) -> None:
        outcome = PrefetchOutcome(gene=gene, source=source, status=status, detail=detail,
                                  duration_ms=int((self._clock() - started) * 1000))
        with self._lock:
            self._outcomes.append(outcome)
        logger.debug("prefetch %s/%s: %s (%s)", gene, source, status, detail)


__all__ = ["MAX_PREFETCH_GENES", "PREFETCH_SOURCES", "GenePrefetch", "PrefetchOutcome", "PrefetchStatus"]
