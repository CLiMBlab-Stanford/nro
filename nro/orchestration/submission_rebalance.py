"""Move long-pending workers to users whose jobs would start sooner.

Workers submitted before a higher-priority user joined the pool can sit in the
Slurm queue behind other work. Every ``REBALANCE_INTERVAL_SECONDS`` the
scheduler compares each pending worker's current Slurm priority with the
priority the same job would have if another user submitted it now.

A resubmitted job loses the age priority it has accrued, so the estimate is::

    fresh = current - age_component - fairshare_component + target_fairshare_component

A job moves only when ``fresh`` exceeds ``current`` by ``MIN_RELATIVE_GAIN``
and by ``MIN_FAIRSHARE_GAIN`` of the fairshare weight. A long wait raises the
age component and makes a move less attractive, so a moved job does not move
back. Each submission also moves at most once per ``MOVE_COOLDOWN_SECONDS``,
and a pass moves at most ``MAX_MOVES_PER_PASS`` jobs.

A move cancels the old job only while it is still pending, confirms the
cancellation, then submits the same script through the target user's agent
and records the new job on the same submission row. The worker slot is never
held twice, so the concurrency ceiling is not exceeded.
"""

from __future__ import annotations

import getpass
import subprocess
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Iterable

from nro.orchestration.submission_agents import (
    NoSubmissionAgent,
    SubmissionBroker,
    SubmissionRejected,
    run_scancel,
    valid_job_id,
)

REBALANCE_INTERVAL_SECONDS = 5 * 60.0
# Jobs younger than this are left alone; Slurm may still be placing them.
MIN_PENDING_SECONDS = 10 * 60.0
MOVE_COOLDOWN_SECONDS = 60 * 60.0
MAX_MOVES_PER_PASS = 10
MIN_RELATIVE_GAIN = 0.10
MIN_FAIRSHARE_GAIN = 0.05
# Only jobs waiting for these reasons can start sooner under another user.
MOVABLE_REASONS = frozenset({"Priority", "Resources"})


@dataclass(frozen=True)
class PendingJob:
    """One pending worker allocation as Slurm reports it."""

    submission_id: int
    job_id: str
    user: str
    script: str
    reason: str
    pending_seconds: float
    priority: int
    age: int
    fairshare: int


@dataclass(frozen=True)
class Move:
    """A decision to resubmit one pending job under another user."""

    job: PendingJob
    target: str
    expected_priority: int


def expected_priority(job: PendingJob, target_factor: float, weight: int) -> int:
    """Return the priority ``job`` would start with if ``target`` submitted it now."""
    return job.priority - job.age - job.fairshare + round(target_factor * weight)


def plan_moves(
    jobs: Iterable[PendingJob],
    factors: dict[str, float],
    *,
    weight: int,
    moved_at: dict[int, float],
    now: float,
    max_moves: int = MAX_MOVES_PER_PASS,
) -> list[Move]:
    """Choose which pending jobs to move and to whom.

    ``factors`` maps each user with a live agent to their fairshare factor in
    [0, 1]. ``moved_at`` maps submission IDs to the time they last moved.
    Jobs with the largest gain move first.
    """
    if weight <= 0 or not factors:
        return []
    candidates = []
    for job in jobs:
        if job.reason not in MOVABLE_REASONS or job.pending_seconds < MIN_PENDING_SECONDS:
            continue
        if now - moved_at.get(job.submission_id, float("-inf")) < MOVE_COOLDOWN_SECONDS:
            continue
        best = None
        for user, factor in factors.items():
            if user == job.user:
                continue
            fresh = expected_priority(job, factor, weight)
            if best is None or fresh > best[1]:
                best = (user, fresh)
        if best is None:
            continue
        user, fresh = best
        gain = fresh - job.priority
        if gain <= MIN_FAIRSHARE_GAIN * weight or gain <= MIN_RELATIVE_GAIN * max(job.priority, 1):
            continue
        candidates.append((gain, Move(job, user, fresh)))
    candidates.sort(key=lambda item: (-item[0], item[1].job.job_id))
    return [move for _gain, move in candidates[:max_moves]]


def _run(command: list[str]) -> str | None:
    try:
        result = subprocess.run(command, text=True, capture_output=True, timeout=30)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return result.stdout if result.returncode == 0 else None


def fairshare_weight() -> int:
    """Return the cluster's fairshare priority weight, or 0 if unknown."""
    output = _run(["sprio", "--weights", "--noheader", "--format", "%F"])
    for line in (output or "").splitlines():
        try:
            return int(float(line.strip()))
        except ValueError:
            continue
    return 0


def _pending_seconds(submitted: str, now: float) -> float:
    try:
        return now - datetime.fromisoformat(submitted).timestamp()
    except ValueError:
        return 0.0


def pending_jobs(submissions: list[tuple[int, str]], *, now: float) -> list[PendingJob]:
    """Describe the pending worker jobs among ``(submission_id, job_id)`` pairs."""
    by_job = {valid_job_id(job_id): int(submission_id) for submission_id, job_id in submissions}
    if not by_job:
        return []
    ids = ",".join(by_job)
    queue = _run(
        ["squeue", "--noheader", "--states=PENDING", "--jobs", ids, "--format", "%i|%u|%r|%V|%o"]
    )
    priority = _run(["sprio", "--noheader", "--jobs", ids, "--format", "%i|%Y|%A|%F"])
    if queue is None or priority is None:
        return []
    components: dict[str, tuple[int, int, int]] = {}
    for line in priority.splitlines():
        parts = [part.strip() for part in line.split("|")]
        if len(parts) != 4:
            continue
        try:
            values = (int(float(parts[1])), int(float(parts[2])), int(float(parts[3])))
        except ValueError:
            continue
        # A job queued in several partitions has one row per partition.
        if parts[0] not in components or values[0] > components[parts[0]][0]:
            components[parts[0]] = values
    jobs = []
    for line in queue.splitlines():
        parts = [part.strip() for part in line.split("|", 4)]
        if len(parts) != 5 or parts[0] not in by_job or parts[0] not in components:
            continue
        total, age, fairshare = components[parts[0]]
        jobs.append(
            PendingJob(
                submission_id=by_job[parts[0]],
                job_id=parts[0],
                user=parts[1],
                script=parts[4],
                reason=parts[2],
                pending_seconds=_pending_seconds(parts[3], now),
                priority=total,
                age=age,
                fairshare=fairshare,
            )
        )
    return jobs


def _still_queued(job_id: str) -> bool | None:
    """Return whether Slurm still lists a job as pending or running."""
    output = _run(["squeue", "--noheader", "--jobs", job_id, "--format", "%T"])
    if output is None:
        return None
    return any(state.strip() in {"PENDING", "RUNNING", "CONFIGURING"} for state in output.split())


def _cancel_pending(broker: SubmissionBroker, job: PendingJob) -> bool:
    """Cancel ``job`` only if it has not started, and confirm that it is gone."""
    me = getpass.getuser()
    if job.user == me:
        errors = run_scancel([job.job_id], pending_only=True)
    else:
        try:
            _user, result = broker.run(
                {"kind": "scancel", "job_ids": [job.job_id], "pending_only": True}, user=job.user
            )
        except (NoSubmissionAgent, SubmissionRejected):
            return False
        errors = result.get("errors") or {job.job_id: result.get("error")}
    if errors.get(job.job_id):
        return False
    for _ in range(5):
        queued = _still_queued(job.job_id)
        if queued is False:
            return True
        time.sleep(1.0)
    return False


def apply_move(registry, broker: SubmissionBroker, move: Move, *, control: Path) -> str | None:
    """Carry out one move and return the new job ID, or ``None`` if skipped."""
    from nro.orchestration.scheduler_implementation import validate_worker_script
    from nro.orchestration.submission_agents import submit

    script = Path(move.job.script)
    try:
        if Path(control).resolve() not in script.resolve().parents:
            return None
        validate_worker_script(control, script)
    except (OSError, ValueError, RuntimeError):
        return None
    if not _cancel_pending(broker, move.job):
        return None
    try:
        _user, result = broker.run({"kind": "sbatch", "script": str(script)}, user=move.target)
        if result.get("error"):
            raise SubmissionRejected(str(result["error"]))
        job_id = valid_job_id(result.get("job_id"))
    except (NoSubmissionAgent, SubmissionRejected, ValueError):
        # The old job is already gone. Keep the slot by submitting anywhere.
        try:
            job_id = submit(script)
        except (SubmissionRejected, OSError) as error:
            registry.update_submission(move.job.submission_id, state="error")
            print(f"WARNING: could not resubmit moved worker: {error}", flush=True)
            return None
    registry.update_submission(move.job.submission_id, state="submitted", slurm_job_id=job_id)
    return job_id


class Rebalancer:
    """Run rebalancing passes for one scheduler process."""

    def __init__(self, registry, broker: SubmissionBroker, *, control: Path) -> None:
        """Bind the registry, broker, and control store used by every pass."""
        self.registry = registry
        self.broker = broker
        self.control = control
        self.moved_at: dict[int, float] = {}

    def run_pass(self) -> int:
        """Move pending workers that would start sooner elsewhere; return the count."""
        if self.broker.retiring:
            return 0
        users = self.broker.live_users()
        if not users:
            return 0
        weight = fairshare_weight()
        if weight <= 0:
            return 0
        now = time.time()
        jobs = pending_jobs(self.registry.queued_worker_submissions(), now=now)
        factors = {
            user: factor for user in users if (factor := self.broker.factor(user)) is not None
        }
        moved = 0
        for move in plan_moves(jobs, factors, weight=weight, moved_at=self.moved_at, now=now):
            job_id = apply_move(self.registry, self.broker, move, control=self.control)
            if job_id is None:
                continue
            self.moved_at[move.job.submission_id] = time.time()
            moved += 1
            print(
                f"Moved pending worker {move.job.job_id} ({move.job.user}, priority "
                f"{move.job.priority}) to {move.target} as {job_id} (expected priority "
                f"{move.expected_priority})",
                flush=True,
            )
        return moved
