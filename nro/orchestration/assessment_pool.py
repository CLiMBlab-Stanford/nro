"""Evaluate assessment snapshots in scheduler child processes.

The scheduler serves every request from threads of one Python process, so a
long assessment competes with worker check-ins for a single interpreter. This
module splits a snapshot into independent dependency components and evaluates
groups of them in child processes inside the scheduler's allocation. It also
keeps each component's result, so a retry after a registry conflict
re-evaluates only the components whose captured records changed.
"""

from __future__ import annotations

import multiprocessing
import os
import threading
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool

from nro.orchestration.assessment import AssessmentReport, AssessmentSnapshot, _fingerprint

# Smaller snapshots finish faster inline than the transport to a child costs.
MINIMUM_POOLED_WORK_ITEMS = 200
# Several groups per process balance components of uneven size.
GROUPS_PER_PROCESS = 4
# One main process and the planner's two threads keep their share of the CPUs.
RESERVED_SCHEDULER_CPUS = 3

_POOL_LOCK = threading.Lock()
_POOL: ProcessPoolExecutor | None = None
_POOL_PROCESSES = 0
_CHILD_SETUP: Callable[[], None] | None = None


def assessment_processes(cpus: int) -> int:
    """Return the child processes an allocation of cpus leaves for assessments."""
    return max(1, int(cpus) - RESERVED_SCHEDULER_CPUS)


def configure(processes: int, *, child_setup: Callable[[], None] | None = None) -> None:
    """Let assessments in this process use a pool of child processes.

    Only the scheduler calls this. Other callers evaluate inline. Children read
    the site configuration from the inherited environment; child_setup, a
    module-level function, lets tests reproduce in-process configuration.
    """
    global _POOL_PROCESSES, _CHILD_SETUP
    with _POOL_LOCK:
        _POOL_PROCESSES = max(0, int(processes))
        _CHILD_SETUP = child_setup


def shutdown() -> None:
    """Stop the child processes; later assessments evaluate inline."""
    global _POOL, _POOL_PROCESSES
    with _POOL_LOCK:
        pool, _POOL, _POOL_PROCESSES = _POOL, None, 0
    if pool is not None:
        pool.shutdown(wait=True, cancel_futures=True)


def _pool() -> ProcessPoolExecutor | None:
    global _POOL
    with _POOL_LOCK:
        if _POOL_PROCESSES < 1:
            return None
        if _POOL is None:
            # Forking a multithreaded scheduler can copy held locks into the
            # child, so children start from a fresh interpreter.
            _POOL = ProcessPoolExecutor(
                max_workers=_POOL_PROCESSES,
                mp_context=multiprocessing.get_context("spawn"),
                initializer=_initialize_child,
                initargs=(_CHILD_SETUP,),
            )
        return _POOL


def _discard(pool: ProcessPoolExecutor) -> None:
    global _POOL
    with _POOL_LOCK:
        if _POOL is pool:
            _POOL = None
    pool.shutdown(wait=False, cancel_futures=True)


def _initialize_child(child_setup: Callable[[], None] | None) -> None:
    # Children evaluate detached snapshots and must never open the registry.
    os.environ["NRO_PROCESS_ROLE"] = "worker"
    if child_setup is not None:
        child_setup()


def components(snapshot: AssessmentSnapshot) -> list[tuple[int, ...]]:
    """Return the work items of each weakly connected dependency component."""
    parent = {int(row["id"]): int(row["id"]) for row in snapshot.work_items}

    def root(item: int) -> int:
        while parent[item] != item:
            parent[item] = parent[parent[item]]
            item = parent[item]
        return item

    for edge in snapshot.dependencies:
        child, upstream = int(edge["work_item_id"]), int(edge["upstream_work_item_id"])
        if child in parent and upstream in parent:
            parent[root(child)] = root(upstream)
    groups: dict[int, list[int]] = {}
    for item in parent:
        groups.setdefault(root(item), []).append(item)
    return sorted((tuple(sorted(group)) for group in groups.values()), key=lambda g: g[0])


def restrict(snapshot: AssessmentSnapshot, work_item_ids: set[int]) -> AssessmentSnapshot:
    """Return the part of a snapshot that describes the given work items."""
    work_items = tuple(row for row in snapshot.work_items if int(row["id"]) in work_item_ids)
    lineages = {row["module_lineage_id"] for row in work_items}
    return AssessmentSnapshot(
        snapshot.bids_root,
        snapshot.control,
        work_items,
        tuple(edge for edge in snapshot.dependencies if int(edge["work_item_id"]) in work_item_ids),
        tuple(row for row in snapshot.configurations if row["id"] in lineages),
        tuple(row for row in snapshot.completions if int(row["work_item_id"]) in work_item_ids),
        tuple(row for row in snapshot.attempts if int(row["work_item_id"]) in work_item_ids),
        tuple(row for row in snapshot.mutations if int(row["work_item_id"]) in work_item_ids),
    )


def _evaluate_group(payload: dict) -> list[dict]:
    """Evaluate one group of components in a child process."""
    from nro.orchestration.manifests import evaluate_assessment

    snapshot = AssessmentSnapshot.from_dict(payload["snapshot"])
    report = evaluate_assessment(
        snapshot, compiled=payload["compiled"], recover_public=payload["recover_public"]
    )
    return list(report.updates)


def _groups(parts: list[tuple[int, ...]], count: int) -> list[list[tuple[int, ...]]]:
    """Distribute components over count groups, largest first, by work-item count."""
    groups: list[list[tuple[int, ...]]] = [[] for _ in range(max(1, count))]
    sizes = [0] * len(groups)
    for part in sorted(parts, key=len, reverse=True):
        index = sizes.index(min(sizes))
        groups[index].append(part)
        sizes[index] += len(part)
    return [group for group in groups if group]


class ComponentResults:
    """Component results kept across retries of one assessment.

    A component's result is valid only for the exact records it was computed
    from, so each result is keyed by the fingerprint of its restricted snapshot.
    """

    def __init__(self) -> None:
        """Start with no kept results."""
        self._updates: dict[str, tuple[dict, ...]] = {}

    def get(self, key: str) -> tuple[dict, ...] | None:
        """Return the kept updates for a component key, or None."""
        return self._updates.get(key)

    def put(self, key: str, updates: tuple[dict, ...]) -> None:
        """Keep the updates computed for a component key."""
        self._updates[key] = updates


def evaluate(
    snapshot: AssessmentSnapshot,
    *,
    compiled: bool,
    recover_public: bool,
    results: ComponentResults | None = None,
    inline: Callable[..., AssessmentReport] | None = None,
) -> AssessmentReport:
    """Evaluate a snapshot by component, in child processes when configured.

    Components whose records match a kept result reuse it. The merged report
    carries the fingerprint of the whole snapshot, as an inline evaluation would.
    """
    if inline is None:
        from nro.orchestration.manifests import evaluate_assessment as inline
    pool = _pool()
    if results is None and (pool is None or len(snapshot.work_items) < MINIMUM_POOLED_WORK_ITEMS):
        return inline(snapshot, compiled=compiled, recover_public=recover_public)
    keyed = []
    for part in components(snapshot):
        restricted = restrict(snapshot, set(part))
        key = _fingerprint(
            {
                "compiled": compiled,
                "recover_public": recover_public,
                "snapshot": restricted.fingerprint,
            }
        )
        keyed.append((part, restricted, key))
    updates: list[dict] = []
    pending = []
    for part, restricted, key in keyed:
        kept = None if results is None else results.get(key)
        if kept is None:
            pending.append((part, key))
        else:
            updates.extend(kept)
    if pending:
        pending_items = sum(len(part) for part, _key in pending)
        by_part = {part: key for part, key in pending}
        if pool is None or pending_items < MINIMUM_POOLED_WORK_ITEMS:
            evaluated = _evaluate_inline(snapshot, pending, compiled, recover_public, inline)
        else:
            evaluated = _evaluate_pooled(snapshot, pool, pending, compiled, recover_public)
            if evaluated is None:
                evaluated = _evaluate_inline(snapshot, pending, compiled, recover_public, inline)
        by_item = {int(update["id"]): update for update in evaluated}
        for part, key in by_part.items():
            part_updates = tuple(by_item[item] for item in part)
            if results is not None:
                results.put(key, part_updates)
            updates.extend(part_updates)
    return AssessmentReport(
        snapshot.fingerprint, tuple(sorted(updates, key=lambda update: int(update["id"])))
    )


def _evaluate_inline(snapshot, pending, compiled, recover_public, inline) -> list[dict]:
    ids = {item for part, _key in pending for item in part}
    report = inline(restrict(snapshot, ids), compiled=compiled, recover_public=recover_public)
    return list(report.updates)


def _evaluate_pooled(snapshot, pool, pending, compiled, recover_public) -> list[dict] | None:
    count = _POOL_PROCESSES * GROUPS_PER_PROCESS
    futures = [
        pool.submit(
            _evaluate_group,
            {
                "snapshot": restrict(snapshot, {item for part in group for item in part}).as_dict(),
                "compiled": compiled,
                "recover_public": recover_public,
            },
        )
        for group in _groups([part for part, _key in pending], count)
    ]
    try:
        return [update for future in futures for update in future.result()]
    except BrokenProcessPool as error:
        # A child died, for example from memory pressure. Start a new pool for
        # the next assessment and finish this one inline.
        print(f"Assessment process pool failed; evaluating inline: {error}", flush=True)
        _discard(pool)
        return None
