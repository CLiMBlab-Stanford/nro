"""Report the shared scheduler and its worker pool without contacting either.

The report reads three sources that need no registry lock and start nothing:
the controller lease in ``service/active.json``, the worker and submission
rows of the last published status snapshot, and the live Slurm queue. Any
user who can read the control directory sees the same report, whoever owns
the scheduler.
"""

from __future__ import annotations

import pwd
import time
from pathlib import Path
from typing import Any

from nro.engine.io import read_json
from nro.orchestration.control_paths import ControlPaths
from nro.orchestration.scheduler_bus import (
    LEASE_SECONDS,
    read_active,
    read_launch,
    read_launch_failures,
    read_snapshot,
    shutdown_pending,
)
from nro.orchestration.scheduler_handoff import read_handoff
from nro.orchestration.slurm_jobs import job_details

ACTIVE_WORKER_STATES = frozenset({"idle", "running", "draining", "shutdown_requested"})


def _file_owner(path: Path) -> str | None:
    try:
        uid = path.stat().st_uid
    except OSError:
        return None
    try:
        return pwd.getpwuid(uid).pw_name
    except KeyError:
        return str(uid)


def _lease(control: Path, now: float) -> dict[str, Any]:
    """Describe the controller lease, live or expired."""
    path = ControlPaths(control).service_active
    try:
        record = read_json(path)
    except FileNotFoundError:
        return {"present": False, "live": False}
    except (OSError, ValueError) as error:
        return {"present": True, "live": False, "error": str(error)}
    heartbeat = record.get("heartbeat")
    try:
        age = max(0.0, now - float(heartbeat))
    except (TypeError, ValueError):
        age = None
    return {
        "present": True,
        "live": read_active(control) is not None,
        "job_id": str(record.get("job_id") or ""),
        "host": record.get("host"),
        "pid": record.get("pid"),
        "port": record.get("port"),
        "heartbeat_age_seconds": age,
        "lease_seconds": LEASE_SECONDS,
        "file_owner": _file_owner(path),
        "reloading": record.get("reloading"),
    }


def report(control: Path, *, now: float | None = None) -> dict[str, Any]:
    """Return the scheduler, worker, and submission state visible to this user.

    ``slurm_available`` is False when the queue could not be read; Slurm
    fields are then absent rather than guessed.
    """
    now = time.time() if now is None else now
    scheduler = _lease(control, now)
    scheduler["shutdown_requested"] = shutdown_pending(control)
    scheduler["launch_failures"] = read_launch_failures(control)
    if scheduler.get("live"):
        # A renewing scheduler names its successor in the handoff record.
        launch_job = str((read_handoff(control) or {}).get("job_id") or "")
    else:
        launch_job = str((read_launch(control) or {}).get("job_id") or "")
    if launch_job and launch_job != scheduler.get("job_id"):
        scheduler["launch_job_id"] = launch_job
    try:
        snapshot = read_snapshot(control)
        snapshot_error = None
    except (OSError, ValueError) as error:
        snapshot, snapshot_error = None, str(error)
    workers = [
        dict(row)
        for row in (snapshot or {}).get("workers", [])
        if row.get("state") in ACTIVE_WORKER_STATES
    ]
    submissions = [dict(row) for row in (snapshot or {}).get("submissions", [])]
    jobs = [str(row["slurm_job_id"]) for row in (*workers, *submissions) if row.get("slurm_job_id")]
    if scheduler.get("job_id"):
        jobs.append(scheduler["job_id"])
    if scheduler.get("launch_job_id"):
        jobs.append(scheduler["launch_job_id"])
    slurm = job_details(jobs)
    if slurm is not None:
        for row in (*workers, *submissions):
            job = slurm.get(str(row.get("slurm_job_id") or ""))
            if job is not None:
                row["slurm"] = job
        if scheduler.get("job_id") in slurm:
            scheduler["slurm"] = slurm[scheduler["job_id"]]
        if scheduler.get("launch_job_id") in slurm:
            scheduler["launch_slurm"] = slurm[scheduler["launch_job_id"]]
    return {
        "scheduler": scheduler,
        "snapshot": {
            "published_at": (snapshot or {}).get("published_at"),
            "error": snapshot_error,
        },
        "workers": workers,
        "submissions": submissions,
        "slurm_available": slurm is not None,
    }


def _owner(row: dict) -> str:
    return str(row.get("user_name") or row.get("slurm", {}).get("user") or "-")


def _table(headers: tuple[str, ...], rows: list[tuple]) -> list[str]:
    cells = [
        headers,
        *[tuple("-" if value in (None, "") else str(value) for value in row) for row in rows],
    ]
    widths = [max(len(row[index]) for row in cells) for index in range(len(headers))]
    return [
        "  ".join(value.ljust(width) for value, width in zip(row, widths, strict=True)).rstrip()
        for row in cells
    ]


def render(value: dict[str, Any]) -> str:
    """Format a scheduler report for a terminal."""
    scheduler = value["scheduler"]
    job = scheduler.get("slurm", {})
    lines = []
    if scheduler.get("live"):
        owner = job.get("user") or scheduler.get("file_owner") or "unknown"
        lines.append(
            f"Scheduler: live, owned by {owner} "
            f"(job {scheduler['job_id'] or '-'}, {scheduler['host']}, pid {scheduler['pid']}, "
            f"heartbeat {scheduler['heartbeat_age_seconds']:.0f}s ago)"
        )
        reload = scheduler.get("reloading")
        if reload:
            elapsed = max(0.0, time.time() - float(reload["since"]))
            lines.append(
                f"  Reloading a new release: {reload['phase']} ({elapsed / 60:.0f} min); "
                "clients wait while its heartbeat is fresh"
            )
        if job:
            lines.append(
                f"  Slurm: {job['state']} on {job['nodes'] or '-'}, {job['cpus']} CPU(s), "
                f"{job['memory']} memory, elapsed {job['elapsed']} of {job['limit']}"
            )
    elif scheduler.get("present"):
        age = scheduler.get("heartbeat_age_seconds")
        detail = f"last heartbeat {age:.0f}s ago" if age is not None else scheduler.get("error")
        lines.append(f"Scheduler: not running (lease expired; {detail})")
    else:
        lines.append("Scheduler: not running (no controller lease)")
    launch_job = scheduler.get("launch_job_id")
    if launch_job:
        queued = scheduler.get("launch_slurm") or {}
        state = queued.get("state") or "not in the queue"
        reason = queued.get("reason")
        detail = f"{state} ({reason})" if reason and reason != "None" else state
        role = "Successor" if scheduler.get("live") else "Starting"
        lines.append(f"  {role} scheduler job {launch_job}: {detail}")
    failures = scheduler.get("launch_failures") or {}
    if failures.get("retry_at") is not None:
        retry = time.strftime("%H:%M:%S", time.localtime(failures["retry_at"]))
        lines.append(
            f"  {failures['count']} scheduler launches in a row ended before serving "
            f"(last: job {failures['job_id']}); the next launch waits until {retry}. "
            "Check the last job's log under the service directory."
        )
    if scheduler.get("shutdown_requested"):
        lines.append("  An intentional shutdown is in force; requests will not restart it.")
    published = value["snapshot"]["published_at"]
    if value["snapshot"]["error"]:
        lines.append(f"Pool snapshot unreadable: {value['snapshot']['error']}")
    elif published is None:
        lines.append("Pool snapshot: none published yet")
    else:
        lines.append(f"Pool snapshot published at {published}")
    if not value["slurm_available"]:
        lines.append("Slurm queue unavailable; showing registry state only.")

    workers = value["workers"]
    running = sum(row.get("state") == "running" for row in workers)
    lines.extend(("", f"Workers: {len(workers)} active ({running} running an attempt)"))
    if workers:
        lines.extend(
            "  " + line
            for line in _table(
                ("USER", "STATE", "JOB", "HOST", "PID", "CLASS", "MEM", "ATTEMPTS", "STARTED"),
                [
                    (
                        _owner(row),
                        row.get("state"),
                        row.get("slurm_job_id"),
                        row.get("hostname") or row.get("slurm", {}).get("nodes"),
                        row.get("pid"),
                        row.get("resource_class"),
                        f"{row['memory_gb']}G" if row.get("memory_gb") else None,
                        row.get("attempts"),
                        row.get("started_at"),
                    )
                    for row in workers
                ],
            )
        )
    submissions = value["submissions"]
    pending = sum(row.get("slurm", {}).get("state") == "PENDING" for row in submissions)
    lines.extend(
        (
            "",
            f"Submissions: {len(submissions)} not yet registered as workers"
            + (f" ({pending} pending in Slurm)" if value["slurm_available"] else ""),
        )
    )
    if submissions:
        lines.extend(
            "  " + line
            for line in _table(
                ("USER", "STATE", "JOB", "SLURM", "CLASS", "MEM", "CPUS", "REASON"),
                [
                    (
                        _owner(row),
                        row.get("state"),
                        row.get("slurm_job_id"),
                        row.get("slurm", {}).get("state"),
                        row.get("resource_class"),
                        f"{row['memory_gb']}G" if row.get("memory_gb") else None,
                        row.get("slurm", {}).get("cpus"),
                        row.get("slurm", {}).get("reason"),
                    )
                    for row in submissions
                ],
            )
        )
    return "\n".join(lines) + "\n"
