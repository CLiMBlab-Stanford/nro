"""Replan active work when a scheduler first runs a new release.

Requests are admitted with contracts compiled by the release that was active
at the time. When a different release takes over, demand that is still queued
or running may now have a different contract, and downstream work may be
about to run on an upstream that will be rebuilt. Before the scheduler grants
any claim, it assesses every work item with active demand or an active attempt
using its own code. ``apply_assessment`` updates changed contracts and requests
cancellation of their attempts, and stale upstreams cancel the attempts that
pinned them.

The registry records the source digest of the last completed pass, so a
scheduler restarted on the same release skips it.
"""

from __future__ import annotations

from typing import Callable

METADATA_KEY = "replanned_source_digest"


def active_work_item_ids(db) -> tuple[int, ...]:
    """Return work items with active demand, an active attempt, or a pending resource step."""
    return tuple(
        int(row[0])
        for row in db.execute(
            """SELECT work_item_id FROM request_work_items rwi
               JOIN requests r ON r.id=rwi.request_id
               WHERE rwi.demand_state IN ('active','held') AND r.state='active'
               UNION
               SELECT work_item_id FROM attempts
               WHERE state IN ('queued','running','cancel_requested')
               UNION
               SELECT work_item_id FROM resource_step_tasks
               WHERE state IN ('pending','running')
               ORDER BY 1"""
        )
    )


def _live_attempts(db) -> set[int]:
    return {
        int(row[0])
        for row in db.execute("SELECT id FROM attempts WHERE state IN ('queued','running')")
    }


def replan_for_release(
    registry,
    *,
    source_digest: str,
    progress: Callable[[str], None] | None = None,
) -> dict:
    """Assess active work under ``source_digest`` once, before claims are granted.

    Returns a summary with ``skipped`` (the digest was already replanned),
    ``assessed`` (work items assessed), ``changed`` (attempts cancelled
    because their own contract changed), ``cancelled`` (downstream attempts
    cancelled for stale upstreams), and ``held`` (requests whose demand is held
    for a plan check; see ``release_plan_check``). The digest is recorded only after
    the pass succeeds, so a failed pass runs again at the next startup.
    """
    from nro.orchestration.manifests import assess_registry

    with registry.connection() as db:
        row = db.execute("SELECT value FROM metadata WHERE key=?", (METADATA_KEY,)).fetchone()
        if row is not None and row[0] == source_digest:
            return {"skipped": True, "assessed": 0, "changed": 0, "cancelled": 0, "held": 0}
    from nro.orchestration.release_plan_check import hold_for_check

    with registry.connection(write=True) as db:
        held = hold_for_check(db, source_digest)
        ids = active_work_item_ids(db)
        live_before = _live_attempts(db)
    if ids:
        if progress is not None:
            noun = "work item" if len(ids) == 1 else "work items"
            progress(f"Replanning {len(ids):,} active {noun} for this release")
        assess_registry(registry, work_item_ids=ids, compiled=False)
    cancelled = registry.cancel_attempts_with_stale_upstreams() if ids else []
    with registry.connection(write=True) as db:
        newly_cancelled = live_before - _live_attempts(db)
        db.execute(
            "INSERT INTO metadata(key,value) VALUES (?,?) "
            "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
            (METADATA_KEY, source_digest),
        )
    return {
        "skipped": False,
        "assessed": len(ids),
        "changed": max(0, len(newly_cancelled) - len(cancelled)),
        "cancelled": len(cancelled),
        "held": len(held),
    }
