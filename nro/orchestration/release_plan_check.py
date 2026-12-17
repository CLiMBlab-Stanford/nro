"""Check active requests against the plan a new release would make.

A release can change which work items a module plans, for example which runs
it selects. Contract replanning (``release_replanning``) cannot see that,
because the items an outdated plan includes still have consistent contracts.
Left alone, they would run and publish outputs the current release would
never produce.

When a scheduler first runs a new release, it holds the active demand of each
``main`` request that an earlier release planned, before granting any claim.
It then plans the request twice with its recorded ``nro run`` arguments: once
with the request's original release and once with the current one. Both runs
use the same BIDS data, definitions, and site snapshot, so any difference comes
from the code. Demand for items that only the original release plans is
cancelled, and the rest becomes active again. Items that only the current
release plans are not added; the owner's next ``nro run`` admits them.

A check that cannot complete keeps the request's demand held and records why.
``nro run --resume`` replans held work, and the new request replaces the held
demand.

Requests admitted from a development checkout run that checkout's code and are
not checked. Requests admitted before scheduler schema 31 have no recorded
arguments and are not checked either.
"""

from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Callable

from nro.orchestration.registry_work_items import normalize_active_request_graph
from nro.orchestration.request_plans import decode_plan
from nro.orchestration.sql_values import JSON_VALUES, json_values


def record_planning(registry, request_ids, *, argv: list, checkout: Path) -> None:
    """Record the planner arguments of requests admitted from the installed release."""
    if not request_ids:
        return
    with registry.connection(write=True) as db:
        db.executemany(
            """INSERT INTO request_planning(request_id,argv_json,checkout)
               VALUES (?,?,?) ON CONFLICT(request_id) DO UPDATE SET
               argv_json=excluded.argv_json, checkout=excluded.checkout,
               plan_check='clear', plan_check_detail=NULL""",
            [
                (str(request_id), json.dumps([str(value) for value in argv]), str(checkout))
                for request_id in request_ids
            ],
        )


def hold_for_check(db, source_digest: str) -> list[str]:
    """Hold the demand of active main requests planned by another release.

    Call inside a write transaction before the scheduler grants claims. Returns
    the IDs of requests now pending a check.
    """
    pending = []
    rows = db.execute(
        """SELECT r.id, p.payload_json FROM requests r
           JOIN request_planning planning ON planning.request_id=r.id
           JOIN request_plans p ON p.request_id=r.id
           WHERE r.state='active' AND planning.plan_check!='pending'"""
    ).fetchall()
    for request_id, encoded in rows:
        payload = decode_plan(encoded)
        if payload.get("branch") != "main":
            continue
        if (payload.get("source") or {}).get("digest") == source_digest:
            continue
        pending.append(str(request_id))
    if pending:
        values = (json_values(pending),)
        db.execute(
            f"""UPDATE request_planning SET plan_check='pending', plan_check_detail=NULL
                WHERE request_id IN ({JSON_VALUES})""",
            values,
        )
        db.execute(
            f"""UPDATE request_work_items SET demand_state='held'
                WHERE demand_state='active' AND request_id IN ({JSON_VALUES})""",
            values,
        )
    return pending


def pending_requests(registry) -> list[str]:
    """Return active requests whose plan check has not finished."""
    with registry.connection() as db:
        return [
            str(row[0])
            for row in db.execute(
                """SELECT planning.request_id FROM request_planning planning
                   JOIN requests r ON r.id=planning.request_id
                   WHERE planning.plan_check='pending' AND r.state='active'
                   ORDER BY r.created_at"""
            )
        ]


def planned_keys(planned: dict) -> set[str]:
    """Return the work-item keys of every entry in a detached admission plan."""
    return {
        str(spec["key"])
        for entry in planned["entries"]
        for spec in entry["payload"]["specifications"]
    }


def check_request(
    registry,
    request_id: str,
    *,
    source,
    python: Path,
    plan: Callable[..., dict] | None = None,
    stop: threading.Event | None = None,
) -> dict:
    """Compare one request's plan under its original and the current release.

    ``source`` and ``python`` identify the current release. ``plan`` runs one
    planner child and defaults to ``planning_subprocess.execute``. Returns the
    outcome, with ``dropped`` (demand cancelled) and ``released`` (demand made
    active again), or ``error`` when the request stays held.
    """
    if plan is None:
        from nro.orchestration.planning_subprocess import execute as plan
    with registry.connection() as db:
        row = db.execute(
            """SELECT planning.argv_json, planning.checkout, p.payload_json
               FROM request_planning planning
               JOIN request_plans p ON p.request_id=planning.request_id
               WHERE planning.request_id=? AND planning.plan_check='pending'""",
            (request_id,),
        ).fetchone()
    if row is None:
        return {"request": request_id, "skipped": True}
    argv, checkout, payload = json.loads(row[0]), row[1], decode_plan(row[2])
    original = {
        "source": dict(payload["source"]),
        "site": str(payload["site"]),
        "python": str(payload["python"]),
        "checkout": str(checkout),
        "argv": list(argv),
    }
    current = {
        **original,
        "source": {"root": str(source.root), "digest": str(source.digest)},
        "python": str(python),
    }
    try:
        if not Path(original["source"]["root"]).is_dir():
            raise ValueError("the request's original release is no longer cached")
        original_keys = planned_keys(plan(original, stop=stop))
        current_plan = plan(current, stop=stop)
        dropped_keys = original_keys - planned_keys(current_plan)
    except Exception as error:  # noqa: BLE001 - any failure keeps the hold.
        detail = hold_detail(error)
        with registry.connection(write=True) as db:
            db.execute(
                """UPDATE request_planning SET plan_check='held', plan_check_detail=?
                   WHERE request_id=? AND plan_check='pending'""",
                (detail, request_id),
            )
        return {"request": request_id, "error": str(error)}
    with registry.connection(write=True) as db:
        held = {
            str(key): int(work_item_id)
            for work_item_id, key in db.execute(
                """SELECT w.id, w.work_item_key FROM request_work_items link
                   JOIN work_items w ON w.id=link.work_item_id
                   WHERE link.request_id=? AND link.demand_state='held'""",
                (request_id,),
            )
        }
        dropped = sorted(work_item_id for key, work_item_id in held.items() if key in dropped_keys)
        released = sorted(set(held.values()) - set(dropped))
        for state, ids in (("cancelled", dropped), ("active", released)):
            if ids:
                db.execute(
                    f"""UPDATE request_work_items SET demand_state=?
                        WHERE request_id=? AND demand_state='held'
                          AND work_item_id IN ({JSON_VALUES})""",
                    (state, request_id, json_values(ids)),
                )
        repin_released(
            db, released, current_plan, source=source, python=python, site=original["site"]
        )
        # Dependencies needed only by cancelled targets lose their demand too.
        normalize_active_request_graph(db)
        detail = (
            f"Cancelled {len(dropped)} work item(s) that the current release no longer plans"
            if dropped
            else None
        )
        db.execute(
            "UPDATE request_planning SET plan_check='clear', plan_check_detail=? "
            "WHERE request_id=?",
            (detail, request_id),
        )
    return {"request": request_id, "dropped": len(dropped), "released": len(released)}


def hold_detail(error: BaseException) -> str:
    """Return a one-line reason, with its remedy, for a plan check that kept a hold."""
    text = str(error)
    if "Definitions schema" in text and "unsupported" in text:
        reason = (
            "The definitions store changed schema in this release, so the original "
            "release cannot replan this request"
        )
    else:
        lines = [line.strip() for line in text.splitlines() if line.strip()]
        reason = "Plan check failed: " + (lines[-1] if lines else type(error).__name__)
    return (reason.rstrip(".") + ". Run `nro run --resume` to replan it.")[:2000]


def repin_released(
    db, work_item_ids: list[int], planned: dict, *, source, python: Path, site: str
) -> int:
    """Point released work at the current release when its plan is unchanged.

    A work item stores the command from its admission, which names the source
    snapshot that runs it. The current release planned this request in the
    check, so an item whose revision and runtime configuration match that plan
    takes the plan's command, bound to the installed source. Other items keep
    their command; a worker then refuses them until `nro run` readmits them.
    Returns the number of items re-pinned.
    """
    from nro.orchestration.compiled_request import decode_spec
    from nro.orchestration.work_item_payloads import write_work_item_payload

    if not work_item_ids:
        return 0
    specs = {
        str(spec["key"]): spec
        for entry in planned["entries"]
        for spec in entry["payload"]["specifications"]
    }
    repinned = 0
    rows = db.execute(
        f"""SELECT id, work_item_key, revision_fingerprint, runtime_config_path
            FROM work_items WHERE id IN ({JSON_VALUES})""",
        (json_values(work_item_ids),),
    ).fetchall()
    for work_item_id, key, revision, runtime_config in rows:
        encoded = specs.get(str(key))
        if encoded is None:
            continue
        try:
            spec = decode_spec(encoded)
        except (KeyError, TypeError, ValueError):
            continue
        if spec.revision_fingerprint != revision or str(spec.runtime_config) != runtime_config:
            continue
        command = source.command((str(python), *spec.command[1:]), site=Path(site))
        write_work_item_payload(db, int(work_item_id), {"command_json": json.dumps(command)})
        repinned += 1
    return repinned


def run_pending_checks(
    registry,
    *,
    source,
    python: Path,
    on_change: Callable[[], None] = lambda: None,
    stop: threading.Event | None = None,
    plan: Callable[..., dict] | None = None,
) -> list[dict]:
    """Check every pending request in admission order, signalling after each."""
    outcomes = []
    for request_id in pending_requests(registry):
        if stop is not None and stop.is_set():
            break
        outcome = check_request(
            registry, request_id, source=source, python=python, plan=plan, stop=stop
        )
        outcomes.append(outcome)
        on_change()
    return outcomes
